"""Route task messages between the Manager, Exporter and Worker Agents."""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol, TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from AIOralExamSystem.Tool.plan import PlanTool, ReportTaskResultTool
from AIOralExamSystem.Prompt.contextmanager import ContextManager
from AIOralExamSystem.taskmanager.plan_manager import PlanManager, Task


class RoleAgent(Protocol):
    agent_id: int

    async def run_task(self, task: str, context: Mapping[str, Any] | None = None) -> str: ...


class TaskExecutionRecord(TypedDict):
    result_id: str
    attempt: int
    ok: bool
    output: str | None
    error: str | None
    reason: str | None
    context: dict[str, str]


class TaskRecordBase(TypedDict):
    """Required fields in every task exchanged between roles."""

    id: str
    parent_id: str
    goal: str
    description: str
    task_type: str
    prerequisite_ids: list[str]
    subtask_ids: list[str]
    agent: str
    status: str
    results: list[TaskExecutionRecord]
    reason: str | None


class TaskRecord(TaskRecordBase, total=False):
    """Delegated tasks also carry concrete instructions and acceptance criteria."""

    task: str
    acceptance: str


class PlanerExcuteState(TypedDict, total=False):
    """Graph messages: task records plus routing and completion signals."""

    tasks: list[TaskRecord]
    decision: dict[str, Any]
    decision_count: int
    last_result_id: str | None
    verification: dict[str, Any]
    feedback: str
    ok: bool
    error: str
    final_answer: str


class PlanRuntime:
    """Private plan storage used by the graph during one run."""

    def __init__(self) -> None:
        self.plans: PlanManager | None = None
        self.task_context_prompt_id: str | None = None
        self.final_summary = ""
        self.context_manager: ContextManager | None = None
        self.manager_prompt_id: str | None = None


class PlanerExcuteGraph:
    """Invoke Agents and route their task messages through the graph."""

    def __init__(
        self,
        manager: RoleAgent,
        exporter: RoleAgent,
        worker: RoleAgent,
        *,
        verify_completion: Callable[[], Any] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        plan_printer: Callable[[str], None] = print,
        max_decisions: int = 24,
        context_store_dir: str | Path | None = None,
    ) -> None:
        if isinstance(max_decisions, bool) or not isinstance(max_decisions, int) or max_decisions < 1:
            raise ValueError("max_decisions must be positive")
        plan_tool = getattr(manager, "plan_tool", None)
        if not isinstance(plan_tool, PlanTool):
            raise ValueError("Manager must provide a plan tool")
        for name, agent in (("Exporter", exporter), ("Worker", worker)):
            if not isinstance(getattr(agent, "report_tool", None), ReportTaskResultTool):
                raise ValueError(f"{name} must provide reportTaskResult")
        self._run_lock = asyncio.Lock()
        self.manager = manager
        self.exporter = exporter
        self.worker = worker
        self.exporter_id = exporter.agent_id
        self.worker_id = worker.agent_id
        self.plan_tool = plan_tool
        self.runtime = PlanRuntime()
        self.verify_completion = verify_completion
        self.on_event = on_event
        self.plan_printer = plan_printer
        self.max_decisions = max_decisions
        self.context_store_dir = context_store_dir
        plan_tool.configure(
            manager=manager.agent_id, exporter=exporter.agent_id, worker=worker.agent_id,
            on_change=lambda reason: self._emit(type="plan_tool_used", reason=reason),
        )
        graph = StateGraph(PlanerExcuteState)
        graph.add_node("manager", self._manager_node)
        graph.add_node("exporter", self._exporter_node)
        graph.add_node("worker", self._worker_node)
        graph.add_node("finish", self._finish_node)
        graph.add_edge(START, "manager")
        graph.add_conditional_edges("manager", self._route_manager, {
            "exporter": "exporter", "worker": "worker", "finish": "finish", "stop": END,
        })
        graph.add_edge("exporter", "manager")
        graph.add_edge("worker", "manager")
        graph.add_conditional_edges("finish", self._route_finish, {
            "manager": "manager", "end": END,
        })
        self.graph = graph.compile()

    def _emit(self, **event: Any) -> None:
        if self.on_event is not None:
            self.on_event(event)

    @staticmethod
    def _manager_tasks_context(
        records: list[TaskRecord], last_result: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        """Give Manager the whole plan outline, but only the current result."""
        current_id = last_result["task_id"] if last_result is not None else None
        overview = []
        for record in records:
            item = {key: copy.deepcopy(record[key]) for key in (
                "id", "parent_id", "goal", "description", "task_type",
                "prerequisite_ids", "agent", "status", "context",
            ) if key in record}
            item["results"] = []
            if record["id"] == current_id:
                if record.get("results"):
                    item["results"] = [copy.deepcopy(record["results"][-1])]
                for key in ("task", "acceptance", "reason"):
                    if key in record:
                        item[key] = copy.deepcopy(record[key])
            overview.append(item)
        return overview

    @staticmethod
    def _executor_task_context(
        plans: PlanManager, assigned: TaskRecord,
    ) -> dict[str, Any]:
        """Build one assignment from its own data and completed prerequisites."""
        task = plans.get(assigned["id"])
        if not isinstance(task, Task):
            raise ValueError("delegation requires a Task")
        dependency_ids: list[str] = []
        seen: set[str] = set()
        current: Any = task
        while isinstance(current, Task):
            for dependency_id in current.prerequisite_ids:
                if dependency_id not in seen:
                    seen.add(dependency_id)
                    dependency_ids.append(dependency_id)
            current = plans.get(current.parent_id)

        prerequisites = []
        for dependency_id in dependency_ids:
            dependency = plans.get(dependency_id)
            if dependency.status != "完成":
                raise ValueError("task prerequisites are not complete")
            completed_results = []
            pending = [dependency]
            while pending:
                node = pending.pop()
                if node.tasks:
                    pending.extend(reversed(node.tasks))
                    continue
                latest = node.results[-1] if node.results else None
                if node.status == "完成" and latest is not None and latest.ok:
                    completed_results.append({
                        "task_id": node.plan_id,
                        "description": node.goal,
                        "output": latest.output,
                    })
            prerequisites.append({
                "task_id": dependency_id,
                "description": dependency.goal,
                "completed_results": completed_results,
            })

        item: dict[str, Any] = {
            "id": task.task_id,
            "task_type": task.task_type.value,
            "description": task.description,
            "task": assigned["task"],
            "acceptance": assigned["acceptance"],
            "context": {"prompt_id": task.context.prompt_id},
        }
        if prerequisites:
            item["prerequisites"] = prerequisites
        if assigned.get("results"):
            previous = assigned["results"][-1]
            item["previous_attempt"] = {
                key: copy.deepcopy(previous[key]) for key in (
                    "attempt", "ok", "output", "error", "reason",
                ) if key in previous
            }
        return {"tasks": [item]}

    @staticmethod
    def _parse_decision(raw: str) -> dict[str, Any]:
        text = raw.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 3 and lines[-1].strip() == "```":
                text = "\n".join(lines[1:-1])
        try:
            decision = json.loads(text)
        except (TypeError, ValueError) as exc:
            raise ValueError("Manager must return a JSON decision") from exc
        if not isinstance(decision, dict):
            raise ValueError("Manager decision must be an object")
        action = decision.get("action")
        if action in {"planTool", "uploadPlan", "deletePlan", "viewPlan"}:
            raise ValueError(
                "a Plan tool call is not a routing action; call the tool first, "
                "then return action exporter, worker or finish"
            )
        if not isinstance(action, str) or action not in {"exporter", "worker", "finish"}:
            raise ValueError(f"invalid Manager action: {action!r}")
        if "plan" in decision or "review" in decision:
            raise ValueError("Manager decision cannot contain plan or review fields")
        if action in {"exporter", "worker"}:
            for key in ("task_id", "task", "acceptance"):
                if not isinstance(decision.get(key), str) or not decision[key].strip():
                    raise ValueError(f"Manager delegation requires {key}")
        return decision

    def initial_state(
        self, goal: str, task_context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        goal = str(goal or "").strip()
        if not goal:
            raise ValueError("goal is required")
        plans = self.plan_tool.create_root(goal)
        self.runtime.plans = plans
        self.runtime.final_summary = ""
        if self.runtime.context_manager is not None:
            self.runtime.context_manager.close()
        self.runtime.context_manager = ContextManager(self.context_store_dir)
        self.runtime.manager_prompt_id = uuid4().hex
        self.runtime.task_context_prompt_id = uuid4().hex
        self.runtime.context_manager.put(
            self.runtime.task_context_prompt_id,
            {"task_context": dict(task_context or {})},
        )
        self.runtime.context_manager.put(
            self.runtime.manager_prompt_id,
            {"task_context_prompt_id": self.runtime.task_context_prompt_id, "goal": goal},
            agent_id=self.manager.agent_id,
        )
        plans.print_progress(
            owner_names={self.manager.agent_id: "Manager"},
            force=True, printer=self.plan_printer,
        )
        return {
            "tasks": [], "decision_count": 0, "last_result_id": None,
            "verification": {}, "feedback": "", "ok": False,
        }

    def flush_context(self) -> None:
        if self.runtime.context_manager is not None:
            self.runtime.context_manager.flush()

    async def _manager_node(self, state: Mapping[str, Any]) -> dict[str, Any]:
        count = state.get("decision_count", 0)
        if count >= self.max_decisions:
            message = f"Manager reached the {self.max_decisions}-decision limit"
            self._emit(type="limit_reached", error=message)
            return {"decision": {"action": "stop"}, "ok": False, "error": message}
        current_plans = self.runtime.plans
        if current_plans is None:
            raise ValueError("Plan runtime has not been initialized")
        contexts = self.runtime.context_manager
        if contexts is None or self.runtime.task_context_prompt_id is None:
            raise ValueError("Plan context has not been initialized")
        owner_names = {
            self.manager.agent_id: "Manager",
            self.exporter_id: "Exporter",
            self.worker_id: "Worker",
        }
        history = current_plans.execution_history(owner_names=owner_names)
        last_result = next(
            (entry for entry in reversed(history)
             if entry["result_id"] == state.get("last_result_id")),
            None,
        )
        if state.get("last_result_id") is not None and last_result is None:
            raise ValueError("last execution result is missing from the plan")
        context = {
            "tasks": self._manager_tasks_context(state.get("tasks", []), last_result),
            "last_result": last_result,
            "task_context": contexts.get(
                self.runtime.task_context_prompt_id
            )["task_context"],
            "verification": state.get("verification", {}),
            "feedback": state.get("feedback", ""),
            "decision_number": count + 1,
            "decision_limit": self.max_decisions,
        }
        if contexts is not None and self.runtime.manager_prompt_id is not None:
            bind = getattr(self.manager, "bind_context", None)
            if callable(bind):
                bind(contexts, prompt_id=self.runtime.manager_prompt_id)
        self._emit(type="manager_started", decision_number=count + 1, agent_id=self.manager.agent_id)
        for attempt in range(2):
            self.plan_tool.begin_turn(current_plans)
            raw = await self.manager.run_task(
                "查看 Plan 根目标；若尚无子任务，先只建一个 Exporter 宏观调查任务并派工，"
                "获取资源范围和结构等信息，收到结果后再制定详细计划。"
                "后续若有多个独立目标，用 uploadPlan 一次建立多个具体任务，"
                "不要只建一个包揽全部工作的任务；计划变化时用 deletePlan 删除未完成的后续任务，"
                "再用 uploadPlan 新建替代任务，"
                "保留已完成任务；建好任务后直接返回 JSON 派工决策，"
                "不要通过 uploadPlan 派工；每轮只派发一个任务。",
                context,
            )
            try:
                decision = self._parse_decision(raw)
                updated_plans = self.plan_tool.finalize(
                    decision["action"], decision.get("task_id"),
                )
                break
            except ValueError as exc:
                self._emit(type="manager_invalid", error=str(exc))
                if attempt:
                    raise
                context = {**context, "format_error": str(exc), "previous_output": raw[:2000]}
        prior_tasks = {item["id"]: item for item in state.get("tasks", [])}
        tasks: list[TaskRecord] = []
        cleared_task_ids = self.plan_tool.cleared_task_ids
        for item in self.plan_tool.view(updated_plans):
            record: TaskRecord = copy.deepcopy(prior_tasks.get(item["id"], {}))
            record.update(item)
            record.setdefault("results", [])
            record.setdefault("reason", None)
            if item["id"] in cleared_task_ids:
                record["results"] = []
                record["reason"] = None
                record.pop("task", None)
                record.pop("acceptance", None)
            if decision.get("task_id") == item["id"]:
                record["task"] = decision["task"]
                record["acceptance"] = decision["acceptance"]
            tasks.append(record)
        if contexts is not None:
            current_ids = {item["id"] for item in tasks}
            for removed_id, previous in prior_tasks.items():
                if removed_id not in current_ids:
                    contexts.delete(previous["context"]["prompt_id"])
            indexed_ids = {item["prompt_id"] for item in contexts.index()}
            for item in tasks:
                prompt_id = item["context"]["prompt_id"]
                if prompt_id not in indexed_ids:
                    contexts.put(
                        prompt_id, {"task": item},
                        agent_id=updated_plans.get(item["id"]).agent_id,
                        task_id=item["id"],
                    )
        next_task_id = decision.get("task_id") if decision["action"] in {"exporter", "worker"} else None
        updated_plans.print_progress(
            owner_names=owner_names,
            previous_task_id=last_result["task_id"] if last_result else None,
            next_task_id=next_task_id,
            printer=self.plan_printer,
        )
        self._emit(type="manager_decision", decision_number=count + 1, decision=decision)
        self.runtime.plans = updated_plans
        self.runtime.final_summary = str(decision.get("summary") or "")
        return {
            "tasks": tasks,
            "decision": {"action": decision["action"], "task_id": decision.get("task_id")},
            "decision_count": count + 1,
            "last_result_id": None, "feedback": "", "verification": {},
        }

    async def _execute_node(
        self, state: Mapping[str, Any], agent: RoleAgent, name: str,
    ) -> dict[str, Any]:
        task_id = state["decision"]["task_id"]
        if self.runtime.plans is None:
            raise ValueError("Plan runtime has not been initialized")
        plans = copy.deepcopy(self.runtime.plans)
        assigned = next((item for item in state["tasks"] if item["id"] == task_id), None)
        if assigned is None or assigned["agent"] != name.lower():
            raise ValueError("assigned task is missing from tasks")
        expected_type = "investigation" if name == "Exporter" else "execution"
        if assigned["task_type"] != expected_type:
            raise ValueError("assigned task type does not match the Agent")
        task_context = self._executor_task_context(plans, assigned)
        contexts = self.runtime.context_manager
        if contexts is not None:
            bind = getattr(agent, "bind_context", None)
            if callable(bind):
                bind(contexts, prompt_id=assigned["context"]["prompt_id"], task_id=task_id)
        self._emit(type="task_started", role=name, agent_id=agent.agent_id,
                   task_id=task_id, title=assigned["task"])
        report_tool = agent.report_tool
        report_tool.begin_task(plans, task_id, agent.agent_id)
        run_error: str | None = None
        try:
            await agent.run_task(
                f"只执行任务 {task_id} 的 {expected_type} 工作，按 acceptance 提供可核查结果；"
                "不要处理其他任务。完成后必须调用 reportTaskResult 汇报结果，"
                "成功填 output，失败填 error；汇报后简短结束。",
                task_context,
            )
        except Exception as exc:
            run_error = str(exc).strip() or type(exc).__name__
        finally:
            saved = report_tool.reported_result
            report_tool.end_task()
        if saved is None:
            error = run_error or "Agent ended without calling reportTaskResult"
            saved = plans.save_result(
                task_id, agent_id=agent.agent_id, ok=False,
                error=error, reason=error,
            )
        tasks = copy.deepcopy(state["tasks"])
        updated = next(item for item in tasks if item["id"] == task_id)
        updated["results"].append({
            "result_id": saved.result_id, "attempt": saved.attempt,
            "ok": saved.ok, "output": saved.output, "error": saved.error,
            "reason": saved.reason,
        })
        updated["status"] = "done" if saved.ok else "pending"
        updated["reason"] = saved.reason
        if contexts is not None:
            prompt_id = assigned["context"]["prompt_id"]
            stored = contexts.get(prompt_id)
            stored["result"] = {
                "result_id": saved.result_id, "attempt": saved.attempt,
                "ok": saved.ok, "output": saved.output, "error": saved.error,
                "reason": saved.reason,
            }
            contexts.put(prompt_id, stored, agent_id=agent.agent_id, task_id=task_id)
        self._emit(type="task_finished", **plans.execution_history(
            owner_names={agent.agent_id: name},
        )[-1])
        self.runtime.plans = plans
        return {"tasks": tasks, "last_result_id": saved.result_id}

    async def _exporter_node(self, state: Mapping[str, Any]) -> dict[str, Any]:
        return await self._execute_node(state, self.exporter, "Exporter")

    async def _worker_node(self, state: Mapping[str, Any]) -> dict[str, Any]:
        return await self._execute_node(state, self.worker, "Worker")

    async def _finish_node(self, state: Mapping[str, Any]) -> dict[str, Any]:
        if self.verify_completion is None:
            verification: dict[str, Any] = {"ok": True}
        else:
            outcome = self.verify_completion()
            if inspect.isawaitable(outcome):
                outcome = await outcome
            if not isinstance(outcome, Mapping) or not isinstance(outcome.get("ok"), bool):
                raise ValueError("verify_completion must return a mapping with boolean ok")
            verification = dict(outcome)
        self._emit(type="verification", **verification)
        if verification["ok"]:
            return {"ok": True, "verification": verification,
                    "final_answer": self.runtime.final_summary}
        return {"ok": False, "verification": verification,
                "feedback": json.dumps(verification, ensure_ascii=False, default=str)}

    @staticmethod
    def _route_manager(state: PlanerExcuteState) -> str:
        return state["decision"]["action"]

    @staticmethod
    def _route_finish(state: PlanerExcuteState) -> str:
        return "end" if state.get("ok") else "manager"

    async def run(
        self, goal: str, *, task_context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        async with self._run_lock:
            state = self.initial_state(goal, task_context)
            try:
                result = await self.graph.ainvoke(state, config={
                    "recursion_limit": self.max_decisions * 3 + 4,
                })
            finally:
                self.flush_context()
            return {
                "tasks": result["tasks"],
                "ok": result.get("ok", False),
                "verification": result.get("verification", {}),
                "reason": result.get("error") or result.get("feedback") or None,
                "final_answer": result.get("final_answer", ""),
                "context_run_id": self.runtime.context_manager.run_id if self.runtime.context_manager else None,
                "manager_prompt_id": self.runtime.manager_prompt_id,
            }

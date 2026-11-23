"""In-memory goal trees whose executable leaves retain their result history."""

from __future__ import annotations

import copy
import re
from collections.abc import Callable, Mapping
from typing import Any

from .task import ExecutionResult, Plan, PlanLevel, PlanStatus, Task, TaskType


class PlanManager:
    """Manage nested goals; only assigned leaf plans can record execution."""

    STATUS_CODES: dict[str, PlanStatus] = {
        "pending": "未完成",
        "active": "进行时",
        "done": "完成",
        "blocked": "阻塞",
    }
    STATUSES = tuple(STATUS_CODES.values())

    @classmethod
    def status_from_code(cls, code: str) -> PlanStatus:
        try:
            return cls.STATUS_CODES[code]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"invalid plan status code: {code!r}") from exc

    @classmethod
    def code_from_status(cls, status: PlanStatus) -> str:
        for code, value in cls.STATUS_CODES.items():
            if value == status:
                return code
        raise ValueError(f"invalid plan status: {status!r}")

    @classmethod
    def is_complete_code(cls, code: str) -> bool:
        return cls.status_from_code(code) == "完成"

    def __init__(self) -> None:
        self._plans: dict[str, Plan | Task] = {}
        self._roots: list[Plan] = []
        self._next_id: dict[str, int] = {}
        self._next_result_id = 1
        self._last_printed_snapshot: tuple[tuple[Any, ...], ...] | None = None

    def print_progress(
        self,
        *,
        owner_names: Mapping[int, str] | None = None,
        previous_task_id: str | None = None,
        next_task_id: str | None = None,
        force: bool = False,
        printer: Callable[[str], None] = print,
    ) -> bool:
        """Print the tree when it changes or execution passes to another task."""
        snapshot = tuple(
            (plan.plan_id, plan.goal, plan.level, plan.agent_id, plan.status,
             plan.parent_id, plan.task_type if isinstance(plan, Task) else None,
             tuple(plan.prerequisite_ids) if isinstance(plan, Task) else (),
             len(plan.results))
            for plan in self._plans.values()
        )
        changed = snapshot != self._last_printed_snapshot
        handoff = previous_task_id is not None and next_task_id is not None
        if not (force or changed or handoff):
            return False

        names = owner_names or {}
        heading = (
            "当前计划" if force and self._last_printed_snapshot is None else
            "计划更新" if changed else "任务交接"
        )
        lines = [f"[PlanManager] {heading}："]

        def append_plan(plan: Plan, depth: int) -> None:
            owner = names.get(plan.agent_id, "Agent")
            goal = " ".join(plan.goal.split())
            if depth == 0 and len(goal) > 120:
                goal = goal[:120] + "…"
            lines.append(
                f"  {'  ' * depth}{plan.plan_id} [{plan.status}] {goal} "
                f"（执行者：{owner} #{plan.agent_id}）"
            )
            for task in plan.tasks:
                append_plan(task, depth + 1)

        for root in self._roots:
            append_plan(root, 0)
        if not self._roots:
            lines.append("  （暂无任务）")

        if next_task_id is not None:
            task = self._plans[next_task_id]
            owner = names.get(task.agent_id, "Agent")
            prefix = f"{previous_task_id} 执行结束；" if previous_task_id else ""
            lines.append(
                f"[PlanManager] {prefix}下一任务 {task.plan_id}：{task.goal}；"
                f"由 {owner} #{task.agent_id} 执行"
            )
        printer("\n".join(lines))
        self._last_printed_snapshot = snapshot
        return True

    def _check_prerequisites(
        self, plan_id: str, parent_id: str | None, prerequisite_ids: list[str],
    ) -> None:
        if not isinstance(prerequisite_ids, list) or any(
            not isinstance(item, str) for item in prerequisite_ids
        ):
            raise ValueError("prerequisite_ids must be a list of task IDs")
        if len(prerequisite_ids) != len(set(prerequisite_ids)):
            raise ValueError("duplicate task prerequisites")
        ancestors = set()
        current_id = parent_id
        while current_id is not None:
            ancestors.add(current_id)
            current_id = self._plans[current_id].parent_id
        for dependency_id in prerequisite_ids:
            dependency = self._plans.get(dependency_id)
            if dependency_id == plan_id or dependency_id in ancestors:
                raise ValueError("a task cannot depend on itself or an ancestor")
            if dependency is None or dependency.parent_id is None:
                raise ValueError("prerequisites require existing non-root tasks")
            descendant_id = dependency.parent_id
            while descendant_id is not None:
                if descendant_id == plan_id:
                    raise ValueError("a task cannot depend on a descendant")
                descendant_id = self._plans[descendant_id].parent_id
            pending = [dependency_id]
            seen = set()
            while pending:
                current = pending.pop()
                if current == plan_id:
                    raise ValueError("task prerequisites cannot form a cycle")
                if current in seen:
                    continue
                seen.add(current)
                node = self._plans[current]
                if isinstance(node, Task):
                    pending.extend(node.prerequisite_ids)
                    pending.extend(node.subtask_ids)

    def prerequisites_met(self, plan_id: str) -> bool:
        task = self._plans[plan_id]
        if not isinstance(task, Task):
            return False
        while isinstance(task, Task):
            if any(self._plans[item].status != "完成" for item in task.prerequisite_ids):
                return False
            task = self._plans[task.parent_id]
        return True

    def can_dispatch(self, plan_id: str) -> bool:
        task = self._plans[plan_id]
        return (
            isinstance(task, Task) and task.is_leaf and task.status in {"未完成", "阻塞"}
            and self.prerequisites_met(plan_id)
        )

    def add(
        self,
        goal: str,
        *,
        agent_id: int,
        parent_id: str | None = None,
        level: PlanLevel | None = None,
        task_type: TaskType | str = TaskType.EXECUTION,
        prerequisite_ids: list[str] | None = None,
    ) -> Plan | Task:
        """Add a root goal or a child task, deriving its level from the parent."""
        if not isinstance(goal, str) or not goal.strip():
            raise ValueError("plan goal is required")
        if isinstance(agent_id, bool) or not isinstance(agent_id, int) or agent_id < 0:
            raise ValueError("agent_id must be a non-negative integer")
        if parent_id is None:
            expected_level = "T1"
        else:
            parent = self._plans.get(parent_id)
            if parent is None:
                raise ValueError("child tasks require an existing parent")
            if isinstance(parent, Task) and parent.status == "完成":
                raise ValueError("completed tasks cannot receive new subtasks")
            if parent.is_leaf and parent.status == "进行时":
                raise ValueError("cannot add subtasks to an active task")
            expected_level = f"T{int(parent.level[1:]) + 1}"
        if level is not None and (
            not isinstance(level, str) or
            re.fullmatch(r"T[1-9][0-9]*", level) is None or
            level != expected_level
        ):
            raise ValueError(f"plan level must match parent depth: {expected_level}")
        level = expected_level

        try:
            task_type = TaskType(task_type)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid task type: {task_type!r}") from exc
        if parent_id is None and prerequisite_ids:
            raise ValueError("root goals cannot have prerequisites")

        sequence = self._next_id.get(level, 1)
        plan_id = f"{level}-{sequence}"
        if parent_id is not None:
            self._check_prerequisites(plan_id, parent_id, prerequisite_ids or [])
        self._next_id[level] = sequence + 1
        plan = (
            Plan(plan_id, goal.strip(), level, agent_id)
            if parent_id is None else
            Task(plan_id, task_type, goal.strip(), level, agent_id,
                 parent_id=parent_id, prerequisite_ids=list(prerequisite_ids or []))
        )
        self._plans[plan_id] = plan
        if parent_id is None:
            self._roots.append(plan)
        else:
            self._plans[parent_id].tasks.append(plan)
            self.refresh_parent_statuses()
        return copy.deepcopy(plan)

    def add_task(
        self, parent_id: str, goal: str, *, agent_id: int,
        task_type: TaskType | str = TaskType.EXECUTION,
        prerequisite_ids: list[str] | None = None,
    ) -> Task:
        """Add a child Task that contributes to its parent's goal."""
        return self.add(
            goal, agent_id=agent_id, parent_id=parent_id,
            task_type=task_type, prerequisite_ids=prerequisite_ids,
        )

    def get(self, plan_id: str) -> Plan | Task:
        return copy.deepcopy(self._plans[plan_id])

    def list_plans(self) -> list[Plan]:
        return copy.deepcopy(self._roots)

    def list_all(self) -> list[Plan | Task]:
        return copy.deepcopy(list(self._plans.values()))

    def get_result(self, plan_id: str, attempt: int) -> ExecutionResult:
        """Read one execution attempt without exposing mutable internal state."""
        plan = self._plans[plan_id]
        if isinstance(attempt, bool) or not isinstance(attempt, int) or not 1 <= attempt <= len(plan.results):
            raise ValueError("unknown execution attempt")
        return copy.deepcopy(plan.results[attempt - 1])

    def execution_history(
        self, *, owner_names: Mapping[int, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Flatten result records in execution order for graph output and prompts."""
        names = owner_names or {}
        history = []
        for plan in self._plans.values():
            for result in plan.results:
                entry: dict[str, Any] = {
                    "task_id": plan.plan_id,
                    "result_id": result.result_id,
                    "attempt": result.attempt,
                    "agent_id": result.agent_id,
                    "role": names.get(result.agent_id, "Agent"),
                    "ok": result.ok,
                    "reason": result.reason,
                }
                entry["output" if result.ok else "error"] = (
                    result.output if result.ok else result.error
                )
                history.append(entry)
        history.sort(key=lambda entry: int(entry["result_id"]))
        return history

    def save_result(
        self, plan_id: str, *, agent_id: int, ok: bool,
        output: str | None = None, error: str | None = None,
        reason: str | None = None,
    ) -> ExecutionResult:
        """Append an execution attempt to an active, assigned leaf Plan."""
        plan = self._plans[plan_id]
        if plan.parent_id is None or not plan.is_leaf:
            raise ValueError("execution results require a non-root leaf plan")
        if isinstance(agent_id, bool) or not isinstance(agent_id, int) or agent_id != plan.agent_id:
            raise ValueError("execution result agent does not own the plan")
        if plan.status != "进行时":
            raise ValueError("execution results require an active plan")
        if not self.prerequisites_met(plan_id):
            raise ValueError("task prerequisites are not complete")
        if not isinstance(ok, bool):
            raise ValueError("execution result ok must be boolean")
        if ok:
            if not isinstance(output, str) or not output.strip() or error is not None:
                raise ValueError("successful execution requires output and no error")
        elif not isinstance(error, str) or not error.strip() or output is not None:
            raise ValueError("failed execution requires error and no output")
        if reason is not None and (not isinstance(reason, str) or not reason.strip()):
            raise ValueError("execution reason must be a non-empty string")

        result = ExecutionResult(
            result_id=str(self._next_result_id),
            attempt=len(plan.results) + 1,
            agent_id=agent_id,
            ok=ok,
            output=output,
            error=error,
            reason=reason.strip() if reason is not None else None,
        )
        self._next_result_id += 1
        plan.results.append(result)
        plan.status = "完成" if ok else "未完成"
        self.refresh_parent_statuses()
        return copy.deepcopy(result)

    def clear_results(self, plan_id: str) -> int:
        """Discard a leaf task's attempts and reset it for a fresh execution."""
        task = self._plans[plan_id]
        if not isinstance(task, Task) or not task.is_leaf:
            raise ValueError("only leaf tasks can clear execution results")
        if task.status in {"进行时", "完成"}:
            raise ValueError("active or completed tasks cannot clear results")
        if not task.results:
            return 0

        affected_ids = {task.task_id}
        parent_id = task.parent_id
        while parent_id is not None:
            affected_ids.add(parent_id)
            parent_id = self._plans[parent_id].parent_id
        for other in self._plans.values():
            if (isinstance(other, Task) and other.task_id not in affected_ids
                    and affected_ids.intersection(other.prerequisite_ids)
                    and (other.results or other.status in {"进行时", "完成"})):
                raise ValueError("clear dependent task results before clearing prerequisites")

        cleared_count = len(task.results)
        task.results.clear()
        task.status = "未完成"
        self.refresh_parent_statuses()
        return cleared_count

    def refresh_parent_statuses(self) -> None:
        """Aggregate each parent from its immediate tasks, deepest first."""
        for plan in reversed(list(self._plans.values())):
            if not plan.tasks:
                continue
            statuses = [task.status for task in plan.tasks]
            plan.status = (
                "完成" if all(value == "完成" for value in statuses) else
                "进行时" if any(value in {"进行时", "完成"} for value in statuses) else
                "阻塞" if all(value == "阻塞" for value in statuses) else "未完成"
            )

    def activate_task(self, plan_id: str) -> Task:
        """Mark a ready, unfinished leaf task as active for its assigned Agent."""
        task = self._plans[plan_id]
        if (not isinstance(task, Task) or not task.is_leaf or
                task.status not in {"未完成", "阻塞"} or
                not self.prerequisites_met(plan_id)):
            raise ValueError("only a ready, unfinished leaf task can be activated")
        task.status = "进行时"
        self.refresh_parent_statuses()
        return copy.deepcopy(task)

    def remove(self, plan_id: str) -> None:
        """Remove an unfinished, inactive plan and its entire task subtree."""
        plan = self._plans[plan_id]
        subtree = [plan]
        removed_ids = set()
        while subtree:
            current = subtree.pop()
            if current.status in {"进行时", "完成"}:
                raise ValueError("active or completed plans cannot be removed")
            removed_ids.add(current.plan_id)
            subtree.extend(current.tasks)
        if any(
            isinstance(other, Task) and other.plan_id not in removed_ids
            and removed_ids.intersection(other.prerequisite_ids)
            for other in self._plans.values()
        ):
            raise ValueError("remove dependent tasks or prerequisites first")
        if plan.parent_id is None:
            self._roots.remove(plan)
        else:
            self._plans[plan.parent_id].tasks.remove(plan)
        pending = [plan]
        while pending:
            current = pending.pop()
            pending.extend(current.tasks)
            self._plans.pop(current.plan_id)
        self.refresh_parent_statuses()

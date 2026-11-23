"""Manager-facing operations on a staged PlanManager tree."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict
from typing import Any, Callable, Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from AIOralExamSystem.Tool.base_tool import BaseTool
from AIOralExamSystem.taskmanager.plan_manager import Plan, PlanManager, Task, TaskType


RoleName = Literal["manager", "exporter", "worker"]
PlanAction = Literal["add", "add_many", "view", "delete", "clear_results"]


class TaskDraft(BaseModel):
    ref: str | None = Field(default=None, description="本批任务的本地名称，供后续条目用 @名称 引用")
    parent_id: str | None = Field(default=None, description="父任务 ID；省略时使用批次 parent_id，再省略则使用根目标，可用 @名称 引用")
    goal: str = Field(min_length=1, description="此任务单独可核查的目标")
    agent: RoleName = Field(description="此任务的负责人")
    task_type: TaskType | None = Field(default=None, description="调查任务 investigation 或执行任务 execution")
    prerequisite_ids: list[str] = Field(default_factory=list, description="前提任务 ID，可引用本批前面条目的 @名称")


class PlanToolInput(BaseModel):
    action: PlanAction = Field(description="计划操作：add、add_many、view、delete 或 clear_results")
    reason: str = Field(min_length=1, max_length=240, description="本次操作的简短目的或依据")
    plan_id: str | None = Field(default=None, description="查看、删除或清空结果的任务 ID；不能用于派工")
    parent_id: str | None = Field(default=None, description="新增任务的父节点 ID；add 必填")
    goal: str | None = Field(default=None, description="新增任务的目标")
    agent: RoleName | None = Field(default=None, description="新增任务的负责人")
    task_type: TaskType | None = Field(default=None, description="调查任务 investigation 或执行任务 execution")
    prerequisite_ids: list[str] | None = Field(default=None, description="派工前必须完成的任务 ID")
    items: list[TaskDraft] | None = Field(default=None, description="add_many 批量创建的任务；按顺序创建，可用 @名称 引用前面的任务")
    include_results: bool = Field(default=False, description="查看时是否包含执行结果记录")


class UploadPlanInput(BaseModel):
    reason: str = Field(min_length=1, max_length=240, description="上传这些任务的目的")
    parent_id: str | None = Field(default=None, description="本批任务的默认父任务 ID；省略时使用唯一根目标")
    items: list[TaskDraft] = Field(min_length=1, description="要新增的任务；可用 @ref 引用本批前面的任务")


class DeletePlanInput(BaseModel):
    reason: str = Field(min_length=1, max_length=240, description="删除任务或结果的原因")
    plan_id: str = Field(min_length=1, description="目标任务 ID")
    target: Literal["task", "results"] = Field(
        default="task", description="task 删除未完成任务；results 清空未完成任务的旧失败结果",
    )


class ViewPlanInput(BaseModel):
    reason: str = Field(min_length=1, max_length=240, description="查看计划的目的")
    plan_id: str | None = Field(default=None, description="指定任务 ID；省略则查看根目标")
    include_results: bool = Field(default=False, description="是否包含历史执行结果")


def plan_view(plans: PlanManager, owners: dict[str, int]) -> list[dict]:
    """Convert stored tasks to the Manager-facing flat plan format."""
    view: list[dict] = []
    for task in plans.list_all():
        if task.parent_id is None:
            continue
        agent = next((name for name, agent_id in owners.items() if agent_id == task.agent_id), None)
        if agent is None:
            raise ValueError(f"unknown Agent owner for {task.plan_id}")
        view.append({
            "id": task.plan_id, "goal": task.goal, "parent_id": task.parent_id,
            "status": PlanManager.code_from_status(task.status), "agent": agent,
            "description": task.description, "task_type": task.task_type.value,
            "prerequisite_ids": list(task.prerequisite_ids),
            "subtask_ids": task.subtask_ids,
            "context": {"prompt_id": task.context.prompt_id},
        })
    return view


class PlanTool(BaseTool):
    """Stage Plan operations until the Manager's routing decision is validated."""

    def __init__(self) -> None:
        super().__init__("planTool")
        self._owners: dict[str, int] = {}
        self._candidate: PlanManager | None = None
        self._cleared_task_ids: set[str] = set()
        self._on_change: Callable[[str], None] | None = None

        @tool("uploadPlan", args_schema=UploadPlanInput)
        async def upload_plan(
            reason: str, items: list[TaskDraft], parent_id: str | None = None,
        ) -> str | dict:
            """批量新增计划任务；只创建任务，不派工。"""
            return await self._invoke(
                "uploadPlan", action="add_many", reason=reason,
                parent_id=parent_id, items=items,
            )

        @tool("deletePlan", args_schema=DeletePlanInput)
        async def delete_plan(
            reason: str, plan_id: str, target: Literal["task", "results"] = "task",
        ) -> str | dict:
            """删除未完成任务，或清空其旧失败结果。"""
            return await self._invoke(
                "deletePlan",
                action="delete" if target == "task" else "clear_results",
                reason=reason, plan_id=plan_id,
            )

        @tool("viewPlan", args_schema=ViewPlanInput)
        async def view_plan(
            reason: str, plan_id: str | None = None, include_results: bool = False,
        ) -> str | dict:
            """查看计划树或指定任务，可选择包含执行结果。"""
            return await self._invoke(
                "viewPlan", action="view", reason=reason,
                plan_id=plan_id, include_results=include_results,
            )

        self.upload_tool = upload_plan
        self.delete_tool = delete_plan
        self.view_tool = view_plan

    async def _invoke(self, tool_name: str, **kwargs: Any) -> str | dict:
        result = await self.execute(**kwargs)
        if isinstance(result, dict) and result.get("ok") is False:
            return {**result, "tool": tool_name}
        return result

    async def _run(self, **kwargs: Any) -> str:
        return self.operate(**kwargs)

    def configure(
        self, *, manager: int, exporter: int, worker: int,
        on_change: Callable[[str], None] | None = None,
    ) -> None:
        owners = {"manager": manager, "exporter": exporter, "worker": worker}
        if len(set(owners.values())) != 3:
            raise ValueError("plan roles must have distinct Agent IDs")
        self._owners = owners
        self._on_change = on_change

    def create_root(self, goal: str) -> PlanManager:
        if not self._owners:
            raise ValueError("planTool must be configured before creating a goal")
        plans = PlanManager()
        plans.add(goal, agent_id=self._owners["manager"])
        return plans

    def begin_turn(self, current: PlanManager) -> None:
        self._candidate = copy.deepcopy(current)
        self._cleared_task_ids = set()

    @property
    def candidate(self) -> PlanManager | None:
        return copy.deepcopy(self._candidate)

    @property
    def cleared_task_ids(self) -> frozenset[str]:
        return frozenset(self._cleared_task_ids)

    def _serialize(self, plan: Plan | Task, include_results: bool) -> dict:
        item = asdict(plan)
        def annotate(node: dict) -> None:
            if "task_id" in node:
                node["plan_id"] = node.pop("task_id")
                node["goal"] = node["description"]
                node["tasks"] = node.pop("subtasks")
                node["subtask_ids"] = [child["task_id"] for child in node["tasks"]]
            node["agent"] = next(
                name for name, agent_id in self._owners.items()
                if agent_id == node["agent_id"]
            )
            node["status_code"] = PlanManager.code_from_status(node["status"])
            if "task_type" in node:
                node["task_type"] = node["task_type"].value
            if not include_results:
                node.pop("results", None)
            for child in node["tasks"]:
                annotate(child)
        annotate(item)
        return item

    def _validate_structure(self, plans: PlanManager) -> None:
        roots = plans.list_plans()
        if len(roots) != 1:
            raise ValueError("PlanerExcute requires one root goal")
        tasks = plans.list_all()
        if len(tasks) - 1 > 48:
            raise ValueError("Manager plan allows at most 48 tasks")
        for task in tasks:
            if not task.is_leaf and task.agent_id != self._owners["manager"]:
                raise ValueError("tasks with children must be owned by Manager")
            if isinstance(task, Task):
                required = (
                    TaskType.INVESTIGATION if task.agent_id == self._owners["exporter"] else
                    TaskType.EXECUTION if task.agent_id == self._owners["worker"] else None
                )
                if required is not None and task.task_type != required:
                    raise ValueError("task type must match the assigned Agent")
            if (task.parent_id is not None and task.is_leaf and
                    task.agent_id == self._owners["manager"] and task.status == "完成"):
                raise ValueError("a Manager-owned task needs children before it can be done")

    def _add_task(
        self, plans: PlanManager, *, parent_id: str, goal: str,
        agent: RoleName, task_type: TaskType | None,
        prerequisite_ids: list[str] | None,
    ) -> Task:
        expected_type = {
            "exporter": TaskType.INVESTIGATION,
            "worker": TaskType.EXECUTION,
        }.get(agent)
        selected_type = task_type or expected_type or TaskType.EXECUTION
        if expected_type is not None and selected_type != expected_type:
            raise ValueError("task type must match the assigned Agent")
        return plans.add_task(
            parent_id, goal, agent_id=self._owners[agent],
            task_type=selected_type, prerequisite_ids=prerequisite_ids,
        )

    def operate(
        self, *, action: PlanAction, reason: str,
        plan_id: str | None = None, parent_id: str | None = None,
        goal: str | None = None, agent: RoleName | None = None,
        task_type: TaskType | None = None,
        prerequisite_ids: list[str] | None = None,
        items: list[TaskDraft] | None = None,
        include_results: bool = False,
    ) -> str:
        if self._candidate is None or not self._owners:
            raise ValueError("planTool is not bound to an active Manager turn")
        payload = PlanToolInput.model_validate({
            "action": action, "reason": reason, "plan_id": plan_id,
            "parent_id": parent_id, "goal": goal, "agent": agent,
            "task_type": task_type, "prerequisite_ids": prerequisite_ids,
            "items": items,
            "include_results": include_results,
        })
        action = payload.action
        current = self._candidate
        reason = payload.reason.strip()
        if not reason:
            raise ValueError("planTool requires a reason")
        if action == "view":
            if payload.plan_id is None:
                plans = current.list_plans()
            else:
                plans = [current.get(payload.plan_id)]
            return json.dumps({
                "plans": [self._serialize(item, payload.include_results) for item in plans],
            }, ensure_ascii=False)

        updated = copy.deepcopy(current)
        response: dict = {"action": action}

        if action == "add":
            if payload.parent_id is None or payload.goal is None or payload.agent is None:
                raise ValueError(
                    "add only creates a new task and requires parent_id, goal and agent; "
                    "to dispatch an existing task, return the Manager JSON decision with "
                    "action, task_id, task and acceptance"
                )
            created = self._add_task(
                updated, parent_id=payload.parent_id, goal=payload.goal,
                agent=payload.agent, task_type=payload.task_type,
                prerequisite_ids=payload.prerequisite_ids,
            )
            response["created_id"] = created.plan_id
        elif action == "add_many":
            if not payload.items:
                raise ValueError("add_many requires a nonempty items list")
            roots = updated.list_plans()
            if len(roots) != 1:
                raise ValueError("add_many requires exactly one root goal")
            root_id = roots[0].plan_id
            references: dict[str, str] = {}
            created_ids: list[str] = []

            def resolve(value: str) -> str:
                if not value.startswith("@"):
                    return value
                if value[1:] not in references:
                    raise ValueError(f"unknown or forward task reference: {value}")
                return references[value[1:]]

            for item in payload.items:
                if item.ref is not None and (not item.ref.strip() or
                                             item.ref != item.ref.strip() or
                                             item.ref.startswith("@") or
                                             item.ref in references):
                    raise ValueError(f"invalid or duplicate task reference: {item.ref!r}")
                parent_id = item.parent_id or payload.parent_id or root_id
                created = self._add_task(
                    updated, parent_id=resolve(parent_id), goal=item.goal,
                    agent=item.agent, task_type=item.task_type,
                    prerequisite_ids=[resolve(ref) for ref in item.prerequisite_ids],
                )
                created_ids.append(created.plan_id)
                if item.ref is not None:
                    references[item.ref] = created.plan_id
            response["created_ids"] = created_ids
            response["references"] = references
        elif action == "delete":
            if payload.plan_id is None:
                raise ValueError("delete requires plan_id")
            target = updated.get(payload.plan_id)
            if target.parent_id is None:
                raise ValueError("root goal cannot be deleted")
            def descendants(plan: Plan | Task):
                yield plan
                for child in plan.tasks:
                    yield from descendants(child)
            if any(node.status in {"进行时", "完成"}
                   for node in descendants(target)):
                raise ValueError("active or completed plans cannot be deleted")
            updated.remove(payload.plan_id)
            response["deleted_id"] = payload.plan_id
        elif action == "clear_results":
            if payload.plan_id is None:
                raise ValueError("clear_results requires plan_id")
            cleared_count = updated.clear_results(payload.plan_id)
            response["cleared_id"] = payload.plan_id
            response["cleared_count"] = cleared_count
        else:
            raise ValueError(f"invalid planTool action: {action!r}")

        self._validate_structure(updated)
        self._candidate = updated
        if action == "clear_results":
            self._cleared_task_ids.add(payload.plan_id)
        response["plan"] = self.view(updated)
        if action in {"add", "add_many"}:
            response["next_step"] = "派工时直接返回 action、task_id、task、acceptance 的 JSON 决策，不要重复调用 uploadPlan。"
        if self._on_change is not None:
            self._on_change(reason)
        return json.dumps(response, ensure_ascii=False)

    def view(self, plans: PlanManager) -> list[dict]:
        return plan_view(plans, self._owners)

    def finalize(self, action: str, task_id: str | None = None) -> PlanManager:
        """Validate routing and return the staged plan for the graph to commit."""
        if self._candidate is None:
            raise ValueError("planTool has not started a Manager turn")
        updated = copy.deepcopy(self._candidate)
        tasks = updated.list_all()
        if not 1 <= len(tasks) - 1 <= 48:
            raise ValueError("Manager plan requires 1-48 tasks")
        self._validate_structure(updated)
        if action in {"exporter", "worker"}:
            selected = next((task for task in tasks if task.plan_id == task_id), None)
            expected_type = {"exporter": TaskType.INVESTIGATION,
                             "worker": TaskType.EXECUTION}[action]
            if (selected is None or not isinstance(selected, Task) or not selected.is_leaf or
                    selected.agent_id != self._owners[action] or
                    selected.task_type != expected_type or
                    not updated.prerequisites_met(task_id) or
                    selected.status not in {"未完成", "阻塞"}):
                raise ValueError("delegation must target an unfinished leaf task assigned to that Agent")
            updated.activate_task(task_id)
        elif action == "finish":
            if any(task.status != "完成" for task in tasks if task.parent_id is not None):
                raise ValueError("Manager cannot finish with unfinished plan tasks")
        else:
            raise ValueError(f"invalid Manager action: {action!r}")
        return updated

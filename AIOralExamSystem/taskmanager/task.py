"""Plan roots and typed tasks managed by PlanManager."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal
from uuid import uuid4


PlanLevel = str
PlanStatus = Literal["未完成", "进行时", "完成", "阻塞"]
TaskStatus = PlanStatus


@dataclass
class ExecutionResult:
    result_id: str
    attempt: int
    agent_id: int
    ok: bool
    output: str | None = None
    error: str | None = None
    reason: str | None = None


@dataclass
class Plan:
    """A root goal; its children are Task instances."""

    plan_id: str
    goal: str
    level: PlanLevel
    agent_id: int
    status: PlanStatus = "未完成"
    parent_id: str | None = None
    tasks: list[Task] = field(default_factory=list)
    results: list[ExecutionResult] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return not self.tasks


class TaskType(StrEnum):
    INVESTIGATION = "investigation"
    EXECUTION = "execution"


@dataclass(frozen=True)
class TaskContext:
    """Reference to the context owned by Prompt.ContextManager."""

    prompt_id: str = field(default_factory=lambda: uuid4().hex)

    @property
    def promptId(self) -> str:
        return self.prompt_id


@dataclass
class Task:
    """A task whose prerequisites and child tasks are identified explicitly."""

    task_id: str
    task_type: TaskType
    description: str
    level: PlanLevel
    agent_id: int
    status: TaskStatus = "未完成"
    prerequisite_ids: list[str] = field(default_factory=list)
    parent_id: str | None = None
    subtasks: list[Task] = field(default_factory=list)
    results: list[ExecutionResult] = field(default_factory=list)
    context: TaskContext = field(default_factory=TaskContext)

    @property
    def is_leaf(self) -> bool:
        return not self.subtasks

    @property
    def subtask_ids(self) -> list[str]:
        return [task.task_id for task in self.subtasks]

    @property
    def parent_task_id(self) -> str | None:
        return self.parent_id

    # Compatibility with callers that previously treated every node as a Plan.
    @property
    def plan_id(self) -> str:
        return self.task_id

    @property
    def goal(self) -> str:
        return self.description

    @goal.setter
    def goal(self, value: str) -> None:
        self.description = value

    @property
    def tasks(self) -> list[Task]:
        return self.subtasks

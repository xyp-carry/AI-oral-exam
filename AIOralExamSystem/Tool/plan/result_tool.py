"""Executor-only tool for reporting one assigned task attempt."""

from __future__ import annotations

import json

from langchain_core.tools import tool
from pydantic import BaseModel, Field, model_validator

from AIOralExamSystem.Tool.base_tool import BaseTool
from AIOralExamSystem.taskmanager.plan_manager import PlanManager
from AIOralExamSystem.taskmanager.task import ExecutionResult


class ReportTaskResultInput(BaseModel):
    task_id: str = Field(min_length=1, description="当前被派发的任务 ID")
    ok: bool = Field(description="任务是否成功完成")
    output: str | None = Field(default=None, min_length=1, description="成功时必填的可核查执行结果")
    error: str | None = Field(default=None, min_length=1, description="失败时必填的具体原因")
    reason: str = Field(min_length=1, max_length=240, description="本次汇报的依据")

    @model_validator(mode="after")
    def validate_outcome(self) -> "ReportTaskResultInput":
        if self.ok:
            if not str(self.output or "").strip() or self.error is not None:
                raise ValueError("successful result requires output and no error")
        elif not str(self.error or "").strip() or self.output is not None:
            raise ValueError("failed result requires error and no output")
        return self


class ReportTaskResultTool(BaseTool):
    """Bind a report to the active assignment and append it exactly once."""

    def __init__(self) -> None:
        super().__init__("reportTaskResult")
        self._plans: PlanManager | None = None
        self._task_id: str | None = None
        self._agent_id: int | None = None
        self._reported_result: ExecutionResult | None = None

        @tool("reportTaskResult", args_schema=ReportTaskResultInput)
        async def report_task_result(
            task_id: str, ok: bool, reason: str,
            output: str | None = None, error: str | None = None,
        ) -> str | dict:
            """完成当前任务时汇报一次结果；成功填 output，失败填 error。"""
            return await self.execute(
                task_id=task_id, ok=ok, reason=reason,
                output=output, error=error,
            )

        self.tool = report_task_result

    def begin_task(self, plans: PlanManager, task_id: str, agent_id: int) -> None:
        if self._plans is not None:
            raise RuntimeError("a task result report is already active")
        self._plans = plans
        self._task_id = task_id
        self._agent_id = agent_id
        self._reported_result = None

    @property
    def reported_result(self) -> ExecutionResult | None:
        return self._reported_result

    def end_task(self) -> None:
        self._plans = None
        self._task_id = None
        self._agent_id = None
        self._reported_result = None

    async def _run(
        self, *, task_id: str, ok: bool, reason: str,
        output: str | None = None, error: str | None = None,
    ) -> str:
        if self._plans is None or self._task_id is None or self._agent_id is None:
            raise ValueError("reportTaskResult requires an active assignment")
        if task_id != self._task_id:
            raise ValueError("reportTaskResult can only report the assigned task")
        if self._reported_result is not None:
            raise ValueError("the assigned task has already been reported")
        result = self._plans.save_result(
            task_id, agent_id=self._agent_id, ok=ok,
            output=output, error=error, reason=reason,
        )
        self._reported_result = result
        return json.dumps({
            "recorded": True, "task_id": task_id,
            "result_id": result.result_id, "attempt": result.attempt,
            "status": "done" if result.ok else "pending",
        }, ensure_ascii=False)

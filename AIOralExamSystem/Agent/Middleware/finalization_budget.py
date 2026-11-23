"""Track model calls, remind agents to finish, and stop at the run limit."""

from typing import Annotated, Any, Awaitable, Callable, NotRequired

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.agents.middleware.types import AgentState, PrivateStateAttr, hook_config
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.channels.untracked_value import UntrackedValue


class FinalizationBudgetState(AgentState):
    """Keep the model-call count scoped to one invocation."""

    run_model_call_count: NotRequired[Annotated[int, UntrackedValue, PrivateStateAttr]]


FINALIZATION_ACTIONS = {
    "general": (
        "必须完成当前角色规则要求的结尾任务，包括必要的工具调用、结果登记"
        "或规定格式的最终回复；不能只用文字总结代替这些操作。"
    ),
    "manager_decision": (
        "必须完成本轮决策并返回合法的 JSON：action 为 exporter、worker 或 finish；"
        "派工时填写 task_id、task、acceptance，只有满足完成条件时才能选择 finish。"
    ),
    "task_report": (
        "必须依据已完成的工作单独调用一次 reportTaskResult，使用当前 task_id；"
        "满足 acceptance 才填写 ok=true，否则填写 ok=false 和实际未完成原因。"
        "汇报后简短结束，不能只用文字答复代替登记。"
    ),
}


class FinalizationBudgetMiddleware(AgentMiddleware):
    """Remind near the limit and stop before an extra model call."""

    state_schema = FinalizationBudgetState

    def __init__(
        self,
        agent_name: str,
        max_iterations: int,
        warning_at: int,
        finalization_policy: str = "general",
        progress_callback: Callable[[str], None] | None = None,
    ):
        super().__init__()
        self.agent_name = agent_name
        if type(max_iterations) is not int or max_iterations < 10:
            raise ValueError("max_iterations must be at least 10")
        if type(warning_at) is not int or not 1 <= warning_at <= max_iterations - 2:
            raise ValueError("warning_at must be between 1 and max_iterations - 2")
        self.max_iterations = max_iterations
        self.warning_at = warning_at
        if finalization_policy not in FINALIZATION_ACTIONS:
            raise ValueError(f"unknown finalization_policy: {finalization_policy}")
        self.finalization_policy = finalization_policy
        self.progress_callback = progress_callback

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: FinalizationBudgetState, runtime: Any) -> dict | None:
        completed = int(state.get("run_model_call_count", 0) or 0)
        if completed < self.max_iterations:
            return None
        return {
            "jump_to": "end",
            "messages": [AIMessage(content=(
                f"{self.agent_name} reached the {self.max_iterations}-model-call limit"
            ))],
        }

    @hook_config(can_jump_to=["end"])
    async def abefore_model(
        self, state: FinalizationBudgetState, runtime: Any,
    ) -> dict | None:
        return self.before_model(state, runtime)

    def after_model(self, state: FinalizationBudgetState, runtime: Any) -> dict:
        return {"run_model_call_count": int(state.get("run_model_call_count", 0) or 0) + 1}

    async def aafter_model(self, state: FinalizationBudgetState, runtime: Any) -> dict:
        return self.after_model(state, runtime)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        prepared = self._prepare_request(request)
        if self.progress_callback is not None:
            self.progress_callback("started")
        response = handler(prepared)
        if self.progress_callback is not None:
            self.progress_callback("completed")
        return response

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        prepared = self._prepare_request(request)
        if self.progress_callback is not None:
            self.progress_callback("started")
        response = await handler(prepared)
        if self.progress_callback is not None:
            self.progress_callback("completed")
        return response

    def _prepare_request(self, request: ModelRequest) -> ModelRequest:
        completed = int(request.state.get("run_model_call_count", 0) or 0)
        current = completed + 1
        if current < self.warning_at:
            return request

        instruction = self._build_instruction(current)
        return request.override(
            messages=[*request.messages, HumanMessage(content=instruction)]
        )

    def _build_instruction(self, current: int) -> str:
        remaining = max(0, self.max_iterations - current)
        required_action = (
            "停止非必要的调查和扩展操作，集中完成当前任务的收尾工作。"
            f"{FINALIZATION_ACTIONS[self.finalization_policy]}"
            "无法满足完成条件时如实报告，不要声称已完成。"
        )
        if current >= self.max_iterations:
            instruction = (
                f"这是本次运行允许的最后一次模型调用"
                f"（{current}/{self.max_iterations}）。{required_action}"
            )
        else:
            ratio = self.warning_at / self.max_iterations
            instruction = (
                f"本次运行的模型调用预算已达到 {ratio:.0%}："
                f"当前第 {current}/{self.max_iterations} 次，"
                f"之后最多还剩 {remaining} 次。"
                f"{required_action}请在调用额度内完成结尾任务。"
            )
        return f"## 当前迭代预算要求\n{instruction}"




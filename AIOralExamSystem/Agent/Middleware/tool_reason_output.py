"""Display each structured tool-call reason immediately before execution."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage


TOOL_REASON_PROMPT = (
    "调用工具时，在该次工具调用的 reason 参数中填写一句简短操作目的。"
    "每次工具调用都要填写，不写详细推理；不要在消息正文输出原因标签。"
)

logger = logging.getLogger(__name__)


class ToolReasonOutputMiddleware(AgentMiddleware):
    """Read reason from the tool call itself, then emit a display event."""

    def __init__(
        self,
        on_reason: Callable[[str, str], None] | None = None,
        on_call: Callable[[str, str, dict[str, Any]], None] | None = None,
    ) -> None:
        super().__init__()
        self.on_reason = on_reason
        self.on_call = on_call

    def wrap_tool_call(self, request, handler: Callable[..., Any]) -> Any:
        missing = self._display_reason(request.tool_call)
        return missing if missing is not None else handler(request)

    async def awrap_tool_call(
        self, request, handler: Callable[..., Awaitable[Any]],
    ) -> Any:
        missing = self._display_reason(request.tool_call)
        return missing if missing is not None else await handler(request)

    def _display_reason(self, call: dict[str, Any]) -> ToolMessage | None:
        name = str(call.get("name") or "").strip()
        args = call.get("args")
        payload = dict(args) if isinstance(args, dict) else {}
        value = payload.get("reason")
        if not isinstance(value, str) or not value.strip():
            return ToolMessage(
                content="工具调用缺少非空 reason 参数；请填写本次调用的简短目的后重试。",
                tool_call_id=str(call.get("id") or ""),
                name=name,
                status="error",
            )
        reason = " ".join(value.split())[:240]
        payload.pop("reason")
        if self.on_reason is not None:
            self._notify(self.on_reason, name, reason)
        if self.on_call is not None:
            self._notify(self.on_call, name, reason, payload)
        if self.on_reason is None and self.on_call is None:
            print(f"即将调用工具 {name}，原因：{reason}", flush=True)
        return None

    @staticmethod
    def _notify(callback: Callable[..., None], *args: Any) -> None:
        try:
            callback(*args)
        except Exception:
            logger.exception("Tool reason display callback failed")

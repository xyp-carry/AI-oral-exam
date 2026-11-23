"""LangChain messages retaining model-reported usage.

AI token_count is the reported output_tokens. Other roles have no reported
per-message usage, so their token_count is None. No local token counting occurs.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeAlias

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import Field
from AIOralExamSystem.message_usage import reported_token_usage


class TrackedSystemMessage(SystemMessage):
    """System message without model-reported per-message usage."""

    token_count: int | None = Field(default=None, ge=0, strict=True)
    ignored: bool = Field(default=False, strict=True)


class TrackedHumanMessage(HumanMessage):
    """Human message without model-reported per-message usage."""

    token_count: int | None = Field(default=None, ge=0, strict=True)
    ignored: bool = Field(default=False, strict=True)


class TrackedAIMessage(AIMessage):
    """AI message retaining actual output usage and tool calls."""

    token_count: int | None = Field(default=None, ge=0, strict=True)
    ignored: bool = Field(default=False, strict=True)


class TrackedToolMessage(ToolMessage):
    """Tool result retaining its call ID; per-message usage is unknown."""

    token_count: int | None = Field(default=None, ge=0, strict=True)
    ignored: bool = Field(default=False, strict=True)


TrackedMessage: TypeAlias = (
    TrackedSystemMessage | TrackedHumanMessage | TrackedAIMessage | TrackedToolMessage
)

_MESSAGE_TYPES = {
    "system": TrackedSystemMessage,
    "human": TrackedHumanMessage,
    "ai": TrackedAIMessage,
    "tool": TrackedToolMessage,
}


def track_message(message: BaseMessage) -> TrackedMessage:
    """Copy a standard LangChain message into its tracked role-specific class."""
    message_class = _MESSAGE_TYPES.get(message.type)
    if message_class is None:
        raise TypeError(f"unsupported tracked message type: {message.type!r}")
    data = message.model_dump()
    usage = reported_token_usage(message)
    data["token_count"] = usage["output_tokens"] if usage is not None else None
    return message_class.model_validate(data)


def tracked_message_from_dict(payload: Mapping[str, Any]) -> TrackedMessage:
    """Restore tracking fields after LangChain's ``message_to_dict`` export.

    LangChain's ``messages_from_dict`` reconstructs its built-in message classes,
    so use this function when the tracked subclass must survive deserialization.
    """
    message_type = payload.get("type")
    message_class = _MESSAGE_TYPES.get(message_type)
    if message_class is None:
        raise ValueError(f"unsupported tracked message type: {message_type!r}")
    data = payload.get("data")
    if not isinstance(data, Mapping):
        raise TypeError("tracked message data must be a mapping")
    return track_message(message_class.model_validate(dict(data)))

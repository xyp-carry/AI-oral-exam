"""Mirror Agent messages into BasePrompt at model and run boundaries."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any, TYPE_CHECKING

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import (
    BaseMessage, RemoveMessage, message_to_dict, messages_from_dict,
)

if TYPE_CHECKING:
    from AIOralExamSystem.Agent.base_Agent import BaseAgent


class PromptHistorySyncMiddleware(AgentMiddleware):
    """Keep the prompt's volatile history aligned with the graph's messages."""

    def __init__(self, owner: BaseAgent) -> None:
        super().__init__()
        self.owner = owner
        self.prompt = owner.prompt_builder

    def sync_state(self, state: Mapping[str, Any]) -> None:
        """Mirror messages and their reported usage into BasePrompt."""
        messages = state.get("messages")
        if messages is None:
            return
        self.prompt.set_system_messages(messages)
        self.prompt.set_conversation_history(messages)

    def apply_updates(
        self, state: Mapping[str, Any], updates: list[BaseMessage],
    ) -> list[BaseMessage]:
        """Apply replacements and refresh the prompt's message mirror."""
        from langgraph.graph.message import add_messages

        graph_updates = [
            message if isinstance(message, RemoveMessage)
            else messages_from_dict([message_to_dict(message)])[0]
            for message in updates
        ]
        self.sync_state({
            "messages": add_messages(state["messages"], graph_updates),
        })
        return graph_updates

    def before_model(self, state: dict, runtime: Any) -> None:
        self.sync_state(state)

    async def abefore_model(self, state: dict, runtime: Any) -> dict | None:
        self.sync_state(state)
        owner = self.owner
        context = {
            "values": copy.deepcopy(state),
            "prompt": self.prompt.snapshot(),
            "task": owner._active_task,
            "extra_system_prompt": owner._active_system_prompt,
            "agent": await owner._agent_context_snapshot(),
        }
        await owner.on_before_model(context)
        updates = self.prompt.refresh_messages(
            owner._active_task, system_prompt=owner._active_system_prompt,
        )
        if not updates:
            return None
        graph_updates = self.apply_updates(state, updates)
        owner._save_prompt_context(owner._active_task)
        return {"messages": graph_updates}

    def after_model(self, state: dict, runtime: Any) -> None:
        self.sync_state(state)

    async def aafter_model(self, state: dict, runtime: Any) -> None:
        self.sync_state(state)

    def after_agent(self, state: dict, runtime: Any) -> None:
        self.sync_state(state)

    async def aafter_agent(self, state: dict, runtime: Any) -> None:
        self.sync_state(state)


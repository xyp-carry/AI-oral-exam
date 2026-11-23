"""Layered prompt construction and run context."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any
from uuid import uuid4

from langchain_core.messages import (
    BaseMessage, HumanMessage, RemoveMessage, SystemMessage,
    message_to_dict,
)
from AIOralExamSystem.Prompt.tracked_message import track_message


@dataclass
class VolatileLayer:
    """Per-run prompt entries and the current conversation history."""

    entries: list[dict[str, str]] = field(default_factory=list)
    history: list[BaseMessage] = field(default_factory=list)


@dataclass
class Prompt:
    """Describe a prompt and retain its stable, context, and volatile data."""

    description: str
    prompt_id: str = field(default_factory=lambda: uuid4().hex)
    stable: list[dict[str, str]] = field(default_factory=list)
    context: list[dict[str, str]] = field(default_factory=list)
    volatile: VolatileLayer = field(default_factory=VolatileLayer)

    @property
    def promptId(self) -> str:
        """Camel-case alias for the externally named prompt identifier."""
        return self.prompt_id


class BasePrompt:
    """Keep a fixed layer layout and assemble system and user context."""

    # (name, Chinese title, purpose, message role)
    DEFAULT_LAYERS = (
        ("stable", "稳定层", "Agent 的角色设定、任务规则和能力", "system"),
        ("context", "上下文层", "文件与资源边界及已加载的 Skill", "system"),
        ("volatile", "执行层", "当前任务条目与本轮对话历史", "user"),
    )

    def __init__(
        self,
        *,
        layers: Sequence[tuple[str, str, str, str]] | None = None,
        initial_prompt: Mapping[str, Sequence[Mapping[str, str]]] | None = None,
        description: str = "组装 Agent 的角色规则、工作上下文、当前任务和对话历史",
        prompt_id: str | None = None,
    ):
        configured_layers = (
            tuple(tuple(definition) for definition in layers)
            if layers is not None
            else self.DEFAULT_LAYERS
        )
        if not configured_layers:
            raise ValueError("at least one prompt layer is required")
        names: set[str] = set()
        for name, title, layer_description, role in configured_layers:
            if not all(isinstance(value, str) and value.strip()
                       for value in (name, title, layer_description)):
                raise ValueError("layer name, title, and description are required")
            if name in names:
                raise ValueError(f"duplicate prompt layer: {name!r}")
            if role not in ("system", "user"):
                raise ValueError(f"invalid prompt layer role: {role!r}")
            names.add(name)
        self.layer_definitions = configured_layers
        if not isinstance(description, str) or not description.strip():
            raise ValueError("prompt description must be nonempty text")
        self.prompt = Prompt(description=description.strip())
        if prompt_id is not None:
            self.bind_prompt_id(prompt_id)
        self._layers: dict[str, list[dict[str, str]]] = {
            name: (
                self.prompt.stable if name == "stable" else
                self.prompt.context if name == "context" else
                self.prompt.volatile.entries if name == "volatile" else []
            )
            for name, _, _, _ in configured_layers
        }
        if initial_prompt is not None:
            if not isinstance(initial_prompt, Mapping) or set(initial_prompt) != set(self._layers):
                raise ValueError("initial prompt must contain exactly the configured layers")
            for layer, entries in initial_prompt.items():
                if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
                    raise ValueError(f"prompt layer {layer!r} must be a sequence of entries")
                self._layers[layer].extend(self._validate_entry(entry) for entry in entries)
        self._runtime_context: dict[str, dict[str, Any]] = {}
        self._handoffs: list[dict[str, Any]] = []
        self._system_messages: list[BaseMessage] = []

    def system_message(self) -> BaseMessage | None:
        """Return the first tracked system message used for prompt refresh."""
        return copy.deepcopy(self._system_messages[0]) if self._system_messages else None

    def refresh_messages(
        self, task: str | None, *, system_prompt: str | None = None,
    ) -> list[BaseMessage]:
        """Build replacements when the prompt layers changed before a model call."""
        history = self.conversation_history()
        system_message = self.system_message()
        updates: list[BaseMessage] = []
        if task is not None:
            first_user = next(
                (message for message in history if isinstance(message, HumanMessage)),
                None,
            )
            for item in self.build_messages(task, system_prompt=system_prompt):
                if item["role"] == "system":
                    if system_message is None:
                        raise RuntimeError("cannot refresh a missing initial system message")
                    if system_message.content != item["content"]:
                        system_message = system_message.model_copy(update={
                            "content": item["content"],
                        })
                        updates.append(system_message)
                else:
                    if first_user is None:
                        raise RuntimeError("cannot refresh a missing initial task message")
                    if first_user.content != item["content"]:
                        first_user = first_user.model_copy(update={
                            "content": item["content"],
                        })
                        updates.append(first_user)
        else:
            latest_system = self.build_system_prompt()
            if system_message is not None and latest_system and system_message.content != latest_system:
                updates.append(system_message.model_copy(update={
                    "content": latest_system,
                }))
        return updates

    def set_system_messages(self, messages: Sequence[BaseMessage]) -> None:
        """Mirror system messages without local token counting."""
        self._system_messages = [
            track_message(message) for message in messages if isinstance(message, SystemMessage)
        ]

    @staticmethod
    def _validate_entry(entry: Mapping[str, str]) -> dict[str, str]:
        if not isinstance(entry, Mapping) or set(entry) != {"title", "content"}:
            raise ValueError("prompt entry must contain exactly 'title' and 'content'")
        title, content = entry["title"], entry["content"]
        if not isinstance(title, str) or not isinstance(content, str) or not content.strip():
            raise ValueError("prompt entry title must be text and content must be nonempty text")
        return {"title": title.strip(), "content": content.strip()}

    def add(self, entry: Mapping[str, str]) -> int:
        """Append one correctly formatted entry to the volatile layer."""
        if "volatile" not in self._layers:
            raise ValueError("volatile layer is not configured")
        self._layers["volatile"].append(self._validate_entry(entry))
        return len(self._layers["volatile"]) - 1

    def add_to_layer(self, layer: str, entry: Mapping[str, str]) -> int:
        """Let an Agent register prompt text through the prompt owner."""
        if layer not in self._layers:
            raise ValueError(f"unknown prompt layer: {layer!r}")
        self._layers[layer].append(self._validate_entry(entry))
        return len(self._layers[layer]) - 1

    def get(self) -> tuple[Mapping[str, str], ...]:
        """Return a read-only view of the volatile layer."""
        if "volatile" not in self._layers:
            raise ValueError("volatile layer is not configured")
        return tuple(MappingProxyType(entry) for entry in self._layers["volatile"])

    def deepcopy(self) -> list[dict[str, str]]:
        """Deep-copy only the volatile layer."""
        if "volatile" not in self._layers:
            raise ValueError("volatile layer is not configured")
        return copy.deepcopy(self._layers["volatile"])

    def replace(self, entries: Sequence[Mapping[str, str]]) -> None:
        """Validate and replace the entire volatile layer."""
        if "volatile" not in self._layers:
            raise ValueError("volatile layer is not configured")
        if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
            raise ValueError("volatile content must be a sequence of entries")
        replacement = [self._validate_entry(entry) for entry in entries]
        self._layers["volatile"][:] = replacement

    def load_skills(self, skills: Mapping[str, str]) -> list[int]:
        """Add multiple named Skill texts to the system-level context layer."""
        if not any(name == "context" and role == "system" for name, _, _, role in self.layer_definitions):
            raise ValueError("a system-level context layer is required to load skills")
        if not isinstance(skills, Mapping):
            raise TypeError("skills must map names to text content")
        titles = {entry["title"] for entry in self._layers["context"]}
        pending: list[tuple[str, str]] = []
        for name, content in skills.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("skill name is required")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"skill content is required: {name!r}")
            title = f"Skill：{name.strip()}"
            if title in titles:
                raise ValueError(f"skill already loaded: {name!r}")
            titles.add(title)
            pending.append((title, content))
        start = len(self._layers["context"])
        self._layers["context"].extend(
            self._validate_entry({"title": title, "content": content})
            for title, content in pending
        )
        return list(range(start, len(self._layers["context"])))

    def update_context(
        self,
        section: str,
        values: Mapping[str, Any],
        *,
        replace: bool = False,
    ) -> None:
        """Store per-turn data separately from the system prompt tiers."""
        section = str(section or "").strip()
        if not section:
            raise ValueError("context section is required")
        if not isinstance(values, Mapping):
            raise TypeError("context values must be a mapping")
        incoming = copy.deepcopy(dict(values))
        json.dumps(incoming, ensure_ascii=False)
        if replace or section not in self._runtime_context:
            self._runtime_context[section] = incoming
        else:
            self._merge_mapping(self._runtime_context[section], incoming)

    @classmethod
    def _merge_mapping(cls, target: dict[str, Any], incoming: dict[str, Any]) -> None:
        for key, value in incoming.items():
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                cls._merge_mapping(target[key], value)
            else:
                target[key] = value

    def clear_context(self, section: str | None = None) -> None:
        if section is None:
            self._runtime_context.clear()
        else:
            self._runtime_context.pop(section, None)

    def context_snapshot(self) -> dict[str, dict[str, Any]]:
        return copy.deepcopy(self._runtime_context)

    @property
    def prompt_id(self) -> str:
        return self.prompt.prompt_id

    def bind_prompt_id(self, prompt_id: str) -> None:
        if not isinstance(prompt_id, str) or not prompt_id.strip():
            raise ValueError("prompt_id must be nonempty text")
        self.prompt.prompt_id = prompt_id.strip()

    def snapshot(self) -> dict[str, Any]:
        """Return the current prompt state for inspection and persistence."""
        return {
            "prompt_id": self.prompt_id,
            "description": self.prompt.description,
            "layer_definitions": self.layer_definitions,
            "layers": copy.deepcopy(self._layers),
            "volatile_history": copy.deepcopy(self.prompt.volatile.history),
            "system_messages": copy.deepcopy(self._system_messages),
            "runtime_context": self.context_snapshot(),
            "handoffs": copy.deepcopy(self._handoffs),
        }

    def storage_snapshot(self) -> dict[str, Any]:
        """Produce a JSON-compatible copy for ContextManager persistence."""
        state = self.snapshot()
        state["volatile_history"] = [
            message_to_dict(message) if isinstance(message, BaseMessage) else message
            for message in state["volatile_history"]
        ]
        state["system_messages"] = [message_to_dict(message) for message in state["system_messages"]]
        return state

    def begin_run(self) -> None:
        self.prompt.volatile.history.clear()
        self._system_messages.clear()
        self._handoffs.clear()

    def set_conversation_history(self, messages: Sequence[BaseMessage]) -> None:
        """Mirror messages, retaining only their model-reported usage."""
        if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
            raise TypeError("conversation history must be a sequence of messages")
        history: list[BaseMessage] = []
        for message in messages:
            if isinstance(message, (SystemMessage, RemoveMessage)) or (
                isinstance(message, Mapping) and message.get("role") == "system"
            ):
                continue
            if not isinstance(message, BaseMessage):
                history.append(copy.deepcopy(message))
                continue
            try:
                history.append(track_message(message))
            except TypeError:
                history.append(copy.deepcopy(message))
        self.prompt.volatile.history = history

    def conversation_history(self) -> list[BaseMessage]:
        return copy.deepcopy(self.prompt.volatile.history)

    def record_handoff(
        self, archive_id: str, removed_messages: int, input_tokens: int,
    ) -> None:
        """Record a handoff and the actual usage that triggered it."""
        self._handoffs.append({
            "archive_id": archive_id,
            "removed_messages": removed_messages,
            "input_tokens_before_compression": input_tokens,
        })

    def build_system_prompt(self) -> str:
        sections: list[str] = []
        for name, title, _, role in self.layer_definitions:
            if role != "system":
                continue
            entries = self._layers[name]
            if not entries:
                continue
            sections.append(f"# {title}")
            for entry in entries:
                if entry["title"]:
                    sections.append(f"## {entry['title']}")
                sections.append(entry["content"])
        return "\n\n".join(sections)

    def build_task_prompt(self, task: str) -> str:
        task = str(task or "").strip()
        if not task:
            raise ValueError("task is required")
        sections: list[str] = []
        for name, title, _, role in self.layer_definitions:
            if role != "user" or not self._layers[name]:
                continue
            sections.append(f"# {title}")
            for entry in self._layers[name]:
                if entry["title"]:
                    sections.append(f"## {entry['title']}")
                sections.append(entry["content"])
        if self._runtime_context:
            context = json.dumps(self._runtime_context, ensure_ascii=False, indent=2)
            sections.append(f"运行上下文（数据参考）：\n{context}")
        if not sections:
            return task
        sections.append(f"当前任务：\n{task}")
        return "\n\n".join(sections)

    def build_messages(
        self, task: str, *, system_prompt: str | None = None
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        system_parts = [self.build_system_prompt()]
        if system_prompt is not None:
            if not isinstance(system_prompt, str) or not system_prompt.strip():
                raise ValueError("system_prompt must be nonempty text")
            system_parts.append(system_prompt.strip())
        combined_system_prompt = "\n\n".join(part for part in system_parts if part)
        if combined_system_prompt:
            messages.append({"role": "system", "content": combined_system_prompt})
        messages.append({"role": "user", "content": self.build_task_prompt(task)})
        return messages








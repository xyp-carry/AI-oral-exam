from AIOralExamSystem.utils.base_object import BaseObject
from langchain_openai import ChatOpenAI

from loguru import logger

from langchain_core.messages import AIMessage, BaseMessage, RemoveMessage
from langchain_core.messages.utils import convert_to_messages
from langchain_core.tools import BaseTool
from langchain_core.agents import AgentAction, AgentFinish
from typing import Any, Callable, List
import inspect
from abc import abstractmethod
from langchain.agents import create_agent
from langchain_core.callbacks.base import BaseCallbackHandler
import asyncio
import copy
import json
import math
from uuid import uuid4
from AIOralExamSystem.Prompt.base_prompt import BasePrompt
from AIOralExamSystem.Prompt.contextmanager import ContextManager
from AIOralExamSystem.Agent.Middleware import (
    FinalizationBudgetMiddleware,
    PromptHistorySyncMiddleware, PromptCompressionMiddleware,
    ToolReasonOutputMiddleware, TOOL_REASON_PROMPT,
)
from AIOralExamSystem.Agent.tool_reason_registration import add_tool_call_reason


class ToolPrintHandler(BaseCallbackHandler):
    """打印工具调用的名称、输入参数和返回结果。"""

    def on_tool_start(self, serialized, input_str, **kwargs):
        serialized = serialized or {}
        print(f"\n>>> 正在调用工具: {serialized.get('name', '')}")
        print(f">>> 输入参数: {input_str}")

    def on_tool_end(self, output, **kwargs):
        print(f">>> 工具返回结果: {output}")
        print(">>> 工具调用结束\n")

class ToolNameHandler(BaseCallbackHandler):
    """Report only the name of each tool when its execution starts."""

    def __init__(self, callback: Callable[[str], None]):
        self.callback = callback

    def on_tool_start(self, serialized, input_str, **kwargs):
        name = str((serialized or {}).get("name") or kwargs.get("name") or "").strip()
        if name:
            self.callback(name)


class BaseAgent(BaseObject):
    def __init__(
        self,
        name: str,
        model_settings: dict,
        thinking: bool = False,
        response_format: bool = False,
        temperature: float = 0.0,
        top_p: float = 1,
        show_tool_io: bool | None = None,
        tool_event_callback: Callable[[str], None] | None = None,
        model_round_callback: Callable[[str], None] | None = None,
        show_tool_reasons: bool = False,
        tool_reason_callback: Callable[[str, str], None] | None = None,
        tool_input_callback: Callable[[str, str, dict[str, Any]], None] | None = None,
        max_model_calls: int = 40,
        finish_warning_at: int | None = None,
        finalization_policy: str = "general",
    ):
        super().__init__()
        if type(max_model_calls) is not int or max_model_calls < 10:
            raise ValueError("max_model_calls must be at least 10")
        if finish_warning_at is None:
            finish_warning_at = math.ceil(max_model_calls * 0.8)
        if (type(finish_warning_at) is not int
                or not 1 <= finish_warning_at <= max_model_calls - 2):
            raise ValueError("finish_warning_at must be between 1 and max_model_calls - 2")
        self.max_model_calls = max_model_calls
        self.finish_warning_at = finish_warning_at
        self.finalization_policy = finalization_policy
        self.agent_id: int = self.id
        self._name = name
        self._model_round_callback = model_round_callback
        self._show_tool_reasons = show_tool_reasons
        self._tool_reason_callback = tool_reason_callback
        self._tool_input_callback = tool_input_callback
        self.prompt_builder = getattr(self, "prompt_builder", None) or BasePrompt()
        if show_tool_reasons:
            self.prompt_builder.add_to_layer("context", {
                "title": "工具调用原因", "content": TOOL_REASON_PROMPT,
            })
        self._context_manager: ContextManager | None = None
        self._context_task_id: str | None = None
        self._prompt_run_lock = asyncio.Lock()
        self.last_run_context: dict | None = None
        self._active_task: str | None = None
        self._active_system_prompt: str | None = None
        self._run_message_callback: Callable | None = None
        raw_tools = self.get_tools()
        self._raw_tools = raw_tools
        self.tools: List[BaseTool] = (
            [add_tool_call_reason(item) for item in raw_tools]
            if show_tool_reasons else raw_tools
        )
        if self.tools:
            tool_names = [t.name for t in self.tools]
            logger.info(f"[{self.__class__.__name__}] registered {len(self.tools)} tools: {tool_names}")
        else:
            logger.warning(f"[{self.__class__.__name__}] registered no tools")
        if model_settings.get("model_name"):
            model_name = model_settings["model_name"]
        else:
            raise ValueError("model_name is required")
        
        if model_settings.get("model_url"):
            url = model_settings["model_url"]
        else:
            raise ValueError("model_url is required")
        
        if model_settings.get("model_api_key"):
            api_key = model_settings["model_api_key"]
        else:
            raise ValueError("model_api_key is required")
        model_params = {}
        configured_thinking = model_settings.get("thinking")
        if isinstance(configured_thinking, dict):
            model_params["thinking"] = configured_thinking
        elif not thinking:
            model_params["thinking"] = {"type": "disabled"}
        if model_settings.get("reasoning_effort"):
            model_params["reasoning_effort"] = model_settings["reasoning_effort"]
        if response_format:
            model_params["response_format"] = {"type": "json_object"}
        
        self.model = self.init_model(model_name, url, api_key, temperature, top_p, model_params)
    
        if self.get_response_format():
            self.model.with_structured_output(self.get_response_format())
        logger.info(f"model {model_name} init success")
        middlewares = self._build_middlewares()
        self.agent = create_agent(
            self.model,
            tools=self.tools,
            middleware=middlewares,
            # response_format=self.get_response_format(),
        )
        callbacks = []
        if show_tool_io is True:
            callbacks.append(ToolPrintHandler())
        if tool_event_callback is not None:
            callbacks.append(ToolNameHandler(tool_event_callback))
        self._agent_callbacks = callbacks
        logger.info(f"agent {self._name} init success")

    

    async def run(self, **kwargs):
        try:
            ret = self.execute(**kwargs)

            if inspect.isasyncgen(ret):
                return self._wrap_async_generator(ret)

            if inspect.isawaitable(ret):
                res = await ret
            else:
                res = ret
            return res

        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error(f"agent {self._name} run failed")
            return self._build_error_response(exc)

    async def _wrap_async_generator(self, agen):
        try:
            async for chunk in agen:
                yield chunk
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error(f"agent {self._name} stream failed")
            yield self._build_error_stream_chunk(exc)

    def _build_error_response(self, exc: Exception) -> dict:
        payload = self._build_error_payload(exc)
        return {
            "messages": [AIMessage(content=json.dumps(payload, ensure_ascii=False))],
            "agent_error": payload,
        }

    def _build_error_stream_chunk(self, exc: Exception) -> dict:
        payload = self._build_error_payload(exc)
        return {
            "model": {
                "messages": [AIMessage(content=json.dumps(payload, ensure_ascii=False))],
            },
            "agent_error": payload,
        }

    def _build_error_payload(self, exc: Exception) -> dict:
        return {
            "ok": False,
            "agent": self._name,
            "error_type": self._classify_exception(exc),
            "error_class": exc.__class__.__name__,
            "error_message": str(exc),
        }

    def _classify_exception(self, exc: Exception) -> str:
        if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
            return "timeout"

        class_name = exc.__class__.__name__.lower()
        module_name = exc.__class__.__module__.lower()
        text = f"{module_name}.{class_name}"

        if "rate" in text and "limit" in text:
            return "rate_limit"
        if any(keyword in text for keyword in ("auth", "permission", "unauthorized", "forbidden")):
            return "auth_error"
        if any(keyword in text for keyword in ("connection", "network", "http", "api", "openai", "request")):
            return "model_request_error"
        if "json" in text or "parse" in text or "validation" in text:
            return "response_parse_error"
        return "unexpected_error"

    @abstractmethod
    async def execute(self, **kwargs) -> str:
        pass

    def init_model(self, model_name: str, url: str, api_key: str, temperature: float, top_p: float, extra_body: dict):
        return ChatOpenAI(
            openai_api_base=url,
            openai_api_key=api_key,
            model=model_name,
            temperature=temperature,
            top_p=top_p,
            extra_body= extra_body
        )
    
    def _build_middlewares(self):
        middlewares = [
            FinalizationBudgetMiddleware(
                agent_name=self._name,
                max_iterations=self.max_model_calls,
                warning_at=self.finish_warning_at,
                finalization_policy=self.finalization_policy,
                progress_callback=self._model_round_callback,
            ),
        ]
        if self._show_tool_reasons:
            middlewares.append(ToolReasonOutputMiddleware(
                on_reason=self._tool_reason_callback,
                on_call=self._tool_input_callback,
            ))
        middlewares.extend(self._additional_middlewares())
        self._prompt_history_sync = PromptHistorySyncMiddleware(self)
        middlewares.append(self._prompt_history_sync)
        middlewares.append(PromptCompressionMiddleware(self, self._prompt_history_sync))
        return middlewares

    def _additional_middlewares(self):
        return []

    def build_prompt_messages(
        self, task: str, *, system_prompt: str | None = None
    ) -> list[dict[str, str]]:
        return self.prompt_builder.build_messages(task, system_prompt=system_prompt)

    def bind_context(
        self, manager: ContextManager, *, prompt_id: str, task_id: str | None = None,
    ) -> None:
        """Associate this invocation's prompt with one run-scoped context record."""
        if not isinstance(self.prompt_builder, BasePrompt):
            raise TypeError("context binding requires BasePrompt")
        self.prompt_builder.bind_prompt_id(prompt_id)
        self._context_manager = manager
        self._context_task_id = task_id

    def _save_prompt_context(self, task: str | None) -> None:
        if self._context_manager is None or not isinstance(self.prompt_builder, BasePrompt):
            return
        self._context_manager.put(
            self.prompt_builder.prompt_id,
            {"prompt": self.prompt_builder.storage_snapshot(), "task": task},
            agent_id=self.agent_id,
            task_id=self._context_task_id,
        )

    async def ainvoke_prompt(
        self, task: str, *, system_prompt: str | None = None,
        config: dict | None = None,
        token_callback: Callable | None = None,
        message_callback: Callable | None = None,
    ) -> dict:
        """Run a task in one Agent invocation."""
        return await self.ainvoke_managed(
            None, task=task, system_prompt=system_prompt, config=config,
            token_callback=token_callback, message_callback=message_callback,
        )

    async def ainvoke_managed(
        self, messages: list | None, *, task: str | None = None,
        system_prompt: str | None = None, config: dict | None = None,
        token_callback: Callable | None = None,
        message_callback: Callable | None = None,
    ) -> dict:
        """Invoke the Agent once; middleware updates context before model calls."""
        run_config = dict(config or {})
        async with self._prompt_run_lock:
            if self._agent_callbacks:
                run_config["callbacks"] = [
                    *(run_config.get("callbacks") or []), *self._agent_callbacks,
                ]
            self.prompt_builder.begin_run()
            self._active_task = task
            self._active_system_prompt = system_prompt
            if messages is None:
                if task is None:
                    raise ValueError("task is required when messages are not supplied")
                messages = self.build_prompt_messages(task, system_prompt=system_prompt)
            messages = convert_to_messages(messages)
            messages = [
                message if message.id else message.model_copy(update={"id": str(uuid4())})
                for message in messages
            ]
            self._run_message_callback = message_callback
            try:
                result = await self._invoke_agent_once(
                    {"messages": messages}, run_config, token_callback, message_callback,
                )
            finally:
                self._run_message_callback = None
                self._save_prompt_context(task)
            self.last_run_context = {
                "values": copy.deepcopy(result),
                "prompt": self.prompt_builder.snapshot(),
                "task": task,
                "extra_system_prompt": system_prompt,
                "agent": await self._agent_context_snapshot(),
            }
            return result

    async def _invoke_agent_once(
        self, value, config: dict, token_callback: Callable | None,
        message_callback: Callable | None = None,
    ):
        if token_callback is None and message_callback is None:
            return await self.agent.ainvoke(value, config=config)
        if message_callback is not None and isinstance(value, dict):
            for message in value.get("messages") or []:
                message_callback(message)
        result = None
        modes = []
        if token_callback is not None:
            modes.append("messages")
        if message_callback is not None:
            modes.append("updates")
        modes.append("values")
        async for mode, payload in self.agent.astream(
            value, config=config, stream_mode=modes,
        ):
            if mode == "messages" and token_callback is not None:
                token, metadata = payload
                token_callback(token, metadata)
            elif mode == "updates" and message_callback is not None:
                if not isinstance(payload, dict):
                    continue
                for update in payload.values():
                    if not isinstance(update, dict):
                        continue
                    messages = update.get("messages") or []
                    if not isinstance(messages, (list, tuple)):
                        messages = [messages]
                    for message in messages:
                        if isinstance(message, BaseMessage) and not isinstance(message, RemoveMessage):
                            message_callback(message)
            elif mode == "values":
                result = payload
        if result is None:
            raise RuntimeError("Agent stream returned no state")
        return result

    async def _agent_context_snapshot(self) -> dict:
        """Subclasses can expose execution state held outside the graph."""
        return {
            "name": self._name,
            "source": getattr(self, "source", None),
        }

    async def on_before_model(self, context: dict) -> None:
        """Allow subclasses to refresh prompt context before each model call."""
        return None

    def update_prompt_context(
        self,
        section: str,
        values: dict,
        *,
        replace: bool = False,
    ) -> None:
        self.prompt_builder.update_context(section, values, replace=replace)

    def get_tools(self):
        return []
    
    def get_response_format(self):
        return None



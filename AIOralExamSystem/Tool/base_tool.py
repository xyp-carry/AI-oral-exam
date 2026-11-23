from __future__ import annotations

import asyncio
from abc import abstractmethod
from asyncio import iscoroutinefunction
from typing import TYPE_CHECKING, Any, Optional

from AIOralExamSystem.utils.base_object import BaseObject

if TYPE_CHECKING:
    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel


DEFAULT_TOOL_TIMEOUT_SECONDS = 60


class BaseTool(BaseObject):
    """Base class for project tools."""

    args_schema: type[BaseModel] | None = None
    description: str = ""

    def __init__(
        self,
        name: str,
        *,
        args_schema: type[BaseModel] | None = None,
        description: str | None = None,
    ):
        super().__init__()
        self._name = name
        if args_schema is not None:
            self.args_schema = args_schema
        if description is not None:
            self.description = description
        self._approval_result: Optional[bool] = None
        self._error_msg: str = ""
        self.timeout_seconds = DEFAULT_TOOL_TIMEOUT_SECONDS

    def to_langchain_tool(self) -> StructuredTool:
        """Expose this tool's existing execute path as a LangChain tool."""
        from langchain_core.tools import StructuredTool
        from pydantic import BaseModel

        if not isinstance(self.args_schema, type) or not issubclass(
            self.args_schema, BaseModel
        ):
            raise ValueError(f"tool [{self.name}] must define a Pydantic args_schema")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError(f"tool [{self.name}] must define a description")

        return StructuredTool.from_function(
            coroutine=self.execute,
            name=self.name,
            description=self.description,
            args_schema=self.args_schema,
            infer_schema=False,
        )

    async def execute(self, *args, **kwargs) -> Any:
        try:
            return await asyncio.wait_for(
                self._execute_run(*args, **kwargs),
                timeout=self.timeout_seconds,
            )
        except asyncio.TimeoutError:
            return self._build_timeout_response()
        except Exception as exc:
            return self._build_execution_error_response(exc)

    async def _execute_run(self, *args, **kwargs) -> Any:
        run_method = self._run
        if iscoroutinefunction(run_method):
            return await run_method(*args, **kwargs)

        return await asyncio.to_thread(run_method, *args, **kwargs)

    def _build_timeout_response(self) -> dict:
        message = f"tool execution timed out after {self.timeout_seconds} seconds"
        return {
            "ok": False,
            "flag": "TOOL_EXECUTION_TIMEOUT",
            "error_type": "timeout",
            "tool": self.name,
            "timeout_seconds": self.timeout_seconds,
            "message": message,
            "error_message": message,
        }

    def _build_execution_error_response(self, exc: Exception) -> dict:
        message = f"{exc.__class__.__name__}: {exc}"
        return {
            "ok": False,
            "flag": "TOOL_EXECUTION_FAILED",
            "error_type": "execution_error",
            "tool": self.name,
            "exception_type": exc.__class__.__name__,
            "message": message,
            "error_message": message,
        }

    @abstractmethod
    def _run(self, *args, **kwargs) -> Any:
        """
        Subclasses implement the real tool logic.

        Use async def _run for async IO tools, or def _run for sync tools that
        should run in a worker thread.
        """
        raise NotImplementedError(f"tool [{self.name}] must implement _run")


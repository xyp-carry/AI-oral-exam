"""Add a display-only reason argument to LangChain tools at registration."""

from __future__ import annotations

from typing import Annotated

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field, StringConstraints, create_model


ReasonText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=240),
]


def add_tool_call_reason(tool: BaseTool) -> BaseTool:
    """Expose a required reason without passing it to the original tool."""
    schema = tool.args_schema
    if not isinstance(schema, type) or not issubclass(schema, BaseModel):
        raise ValueError(f"tool [{tool.name}] needs a Pydantic args_schema for tool reasons")
    if "reason" in schema.model_fields:
        return tool

    public_schema = create_model(
        f"{schema.__name__}WithReason",
        __base__=schema,
        reason=(ReasonText, Field(description="本次调用工具的简短目的；只写一句操作目的。")),
    )

    async def invoke_original(**kwargs):
        kwargs.pop("reason")
        return await tool.ainvoke(kwargs)

    return StructuredTool.from_function(
        name=tool.name,
        description=tool.description,
        args_schema=public_schema,
        coroutine=invoke_original,
        infer_schema=False,
        return_direct=tool.return_direct,
        tags=tool.tags,
        metadata=tool.metadata,
        handle_tool_error=tool.handle_tool_error,
        handle_validation_error=tool.handle_validation_error,
    )

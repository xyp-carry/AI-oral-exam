"""Agent-facing wrappers for the project-scoped filesystem operations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from AIOralExamSystem.Tool.base_tool import BaseTool
from AIOralExamSystem.Tool.files.project_fs import (
    FileToolError, ProjectFiles, PROJECT_ROOT, MAX_LINES, MAX_READ_BYTES,
)


FILESYSTEM_TOOL_DESCRIPTIONS = {
    "inspect_file": (
        "查看授权文件的大小、行数、结构及首中尾少量带行号样例；不返回全文。"
        "超过8MiB及压缩包、可执行文件等特殊文件只返回元信息；普通文件最多扫描8MiB。"
        "scan_complete表示是否覆盖全文；表格返回推断表头和行数。"
        "长文件、逐帧数据、日志先用此工具；概览不能证明全文没有异常。"
    ),
    "read_file": (
        "按字节范围读取授权目录内的文件。path 指定文件；offset 从 0 开始，"
        f"length 为正数、单次最多 {MAX_READ_BYTES} 字节；"
        "mode=text 返回文本，mode=binary 返回 Base64 编码内容；"
        "超过8MiB及压缩包、可执行文件等特殊文件禁止内容读取。"
        "长文件应先使用inspect_file查看概览，再按具体问题读取片段。"
    ),
    "read_lines": (
        "按行号读取授权目录内的文本文件并返回行号。start_line 从 1 开始，"
        f"end_line 包含末行；单次最多 {MAX_LINES} 行、{MAX_READ_BYTES} 字节。"
        "长文件先用inspect_file；先搜索定位，避免连续翻页。"
    ),
    "search_files": (
        "在授权目录内按文本或正则搜索文件内容，返回匹配行、行号和上下文。"
        "pattern 是查询内容；path 指定文件或目录；regex 控制正则，"
        "file_globs 过滤文件；context 为 0–5，max_matches 为 1–1000，"
        "timeout_seconds 为 1–30 秒。留意结果中的 truncated。"
    ),
    "file_info": (
        "读取授权目录内指定 path 的元信息：类型、大小、修改时间、权限，"
        "若为符号链接还返回链接目标。"
    ),
    "read_head": (
        "读取授权目录内文本文件的前 n 行并返回行号；"
        f"n 为 1–{MAX_LINES}，输出最多 {MAX_READ_BYTES} 字节。"
    ),
    "read_tail": (
        "读取授权目录内文本文件的后 n 行并返回行号；"
        f"n 为 1–{MAX_LINES}，输出最多 {MAX_READ_BYTES} 字节。"
    ),
    "tree": (
        "查看授权目录，固定只展开一层，每页最多100条，offset从0开始。"
        "每个文件夹显示直属文件夹、代码文件、文本文件和其他条目数量；不是整棵子树总计。"
        "文本分类包括说明、日志、CSV及配置，其他包括二进制和符号链接。"
        "根路径只出现一次，树中名称相对于该路径；需要深入时拼接子目录名再次调用。"
        "truncated=true时按next_offset翻页；跳过.git，不递归进入符号链接。"
    ),
}


class InspectFileInput(BaseModel):
    path: str = Field(min_length=1, description="要概览的文件的完整绝对路径，须位于授权目录内")


class ReadFileInput(BaseModel):
    path: str = Field(min_length=1, description="文件的完整绝对路径，须位于授权目录内")
    offset: int = Field(default=0, ge=0, description="起始字节偏移，从 0 开始")
    length: int | None = Field(default=None, ge=1, le=MAX_READ_BYTES, description="要读取的字节数；单次最多返回 1 MiB")
    mode: Literal["text", "binary"] = Field(default="text", description="文本或 Base64 二进制模式")


class ReadLinesInput(BaseModel):
    path: str = Field(min_length=1, description="文件的完整绝对路径，须位于授权目录内")
    start_line: int = Field(default=1, ge=1, description="起始行号，从 1 开始")
    end_line: int | None = Field(default=None, ge=1, description="结束行号，包含该行")

    @model_validator(mode="after")
    def validate_range(self) -> "ReadLinesInput":
        if self.end_line is not None and self.end_line < self.start_line:
            raise ValueError("end_line must be greater than or equal to start_line")
        return self


class SearchFilesInput(BaseModel):
    pattern: str = Field(min_length=1, description="要搜索的文本或正则表达式")
    path: str = Field(min_length=1, description="文件或目录的完整绝对路径，须位于授权目录内")
    regex: bool = Field(default=False, description="是否按正则表达式搜索")
    context: int = Field(default=0, ge=0, le=5, description="匹配行前后的上下文行数，0 到 5")
    case_sensitive: bool = Field(default=False, description="是否区分大小写")
    file_globs: list[str] = Field(default_factory=list, description="可选的文件 glob 过滤")
    max_matches: int = Field(default=200, ge=1, le=1000, description="最多返回 1000 条匹配")
    timeout_seconds: int = Field(default=10, ge=1, le=30, description="搜索命令超时，最多 30 秒")


class FileInfoInput(BaseModel):
    path: str = Field(min_length=1, description="要查看元信息的完整绝对路径，须位于授权目录内")


class ReadHeadInput(BaseModel):
    path: str = Field(min_length=1, description="文本文件的完整绝对路径，须位于授权目录内")
    n: int = Field(default=10, ge=1, le=MAX_LINES, description="读取前 N 行，最多 1000 行")


class ReadTailInput(BaseModel):
    path: str = Field(min_length=1, description="文本文件的完整绝对路径，须位于授权目录内")
    n: int = Field(default=10, ge=1, le=MAX_LINES, description="读取后 N 行，最多 1000 行")


class TreeInput(BaseModel):
    path: str = Field(min_length=1, description="目录的完整绝对路径，须位于授权目录内")
    offset: int = Field(default=0, ge=0, description="当前目录的分页偏移，每页固定100条；下一页使用next_offset")


class ProjectFileTool(BaseTool):
    """A thin BaseTool adapter; the operation name is fixed by the caller."""

    OPERATIONS = frozenset(FILESYSTEM_TOOL_DESCRIPTIONS)

    def __init__(
        self, name: str, operation: str,
        scope_root: str | Path | None = None,
        project_root: str | Path | None = None,
    ):
        super().__init__(name)
        if operation not in self.OPERATIONS:
            raise ValueError(f"unsupported filesystem operation: {operation}")
        self.operation = operation
        self.scope_root = scope_root
        self.project_root = project_root
        self.description = FILESYSTEM_TOOL_DESCRIPTIONS[operation]

    def _run(self, **kwargs) -> str:
        try:
            files = ProjectFiles(root=self.project_root or PROJECT_ROOT, scope=self.scope_root)
            data = getattr(files, self.operation)(**kwargs)
            payload = {
                "ok": True,
                "tool": self.operation,
                "path": data.get("path"),
                "data": data,
                "truncated": bool(data.get("truncated", False)),
            }
            if self.operation == "tree":
                payload.pop("path")
        except FileToolError as exc:
            payload = {
                "ok": False,
                "tool": self.operation,
                "error_type": exc.code,
                "error_message": str(exc),
                "data": {},
                "truncated": False,
            }
        except OSError as exc:
            payload = {
                "ok": False,
                "tool": self.operation,
                "error_type": "FILESYSTEM_ERROR",
                "error_message": str(exc),
                "data": {},
                "truncated": False,
            }
        return json.dumps(payload, ensure_ascii=False)


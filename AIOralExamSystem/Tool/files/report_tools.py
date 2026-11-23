"""Report tools whose target is bound by the current exam, not chosen by the model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field, model_validator

from AIOralExamSystem.Agent.scope_binding import ScopeBinding
from AIOralExamSystem.Tool.base_tool import BaseTool
from AIOralExamSystem.Tool.files.documentoutput import RewriteTool, TextReplacement
from AIOralExamSystem.report_template import FIELD_PATTERN, ReportTemplate


class ReportRuntime(Protocol):
    scope_binding: ScopeBinding
    report_write_count: int
    report_template: ReportTemplate


class ReadReportInput(BaseModel):
    start_line: int = Field(default=1, ge=1, description="起始行号，从 1 开始。")
    end_line: int | None = Field(default=None, ge=1, description="结束行号，包含该行；不填则从起始行读取最多 120 行。")

    @model_validator(mode="after")
    def validate_range(self) -> "ReadReportInput":
        if self.end_line is not None and (
            self.end_line < self.start_line or self.end_line - self.start_line >= 120
        ):
            raise ValueError("read_report accepts at most 120 ordered lines")
        return self


class RewriteReportInput(BaseModel):
    replacements: list[TextReplacement] = Field(
        min_length=1,
        description="要执行的 old_text/new_text 替换列表。"
    )


class ReportFieldValue(BaseModel):
    name: str = Field(min_length=1, description="报告模板中的字段名，例如 git_evolution。")
    value: str = Field(description="要写入该字段的内容；表格字段可使用多行 Markdown 数据行。")


class FillReportFieldsInput(BaseModel):
    fields: list[ReportFieldValue] = Field(min_length=1, description="按字段名填写报告的列表。")


class CheckReportInput(BaseModel):
    pass


def _bound_report_file(binding: ScopeBinding) -> tuple[Path | None, str | None]:
    if binding.report_path is None:
        return None, json.dumps({"ok": False, "flag": "REPORT_NOT_BOUND"}, ensure_ascii=False)
    path = binding.report_file()
    if path is None:
        return None, json.dumps({
            "ok": False, "flag": "REPORT_PATH_CHANGED",
            "message": "报告路径不存在或已发生重定向。",
        }, ensure_ascii=False)
    return path, None


class ReadReportTool(BaseTool):
    args_schema = ReadReportInput
    description = "读取已绑定的 Markdown 报告；行号从 1 开始，省略 end_line 时从 start_line 读取最多 120 行。"

    def __init__(self, runtime: ReportRuntime):
        super().__init__("read_report")
        self.binding = runtime.scope_binding

    def _run(self, start_line: int = 1, end_line: int | None = None) -> str:
        path, error = _bound_report_file(self.binding)
        if error:
            return error
        if end_line is None:
            end_line = start_line + 119
        if start_line < 1 or end_line < start_line or end_line - start_line >= 120:
            return json.dumps({
                "ok": False, "flag": "INVALID_LINE_RANGE",
                "message": "一次最多读取 120 行，行号从 1 开始。",
            }, ensure_ascii=False)
        lines = path.read_text(encoding="utf-8").splitlines()
        excerpt = [
            f"{index + 1}: {line}"
            for index, line in enumerate(lines)
            if start_line <= index + 1 <= end_line
        ]
        return json.dumps({
            "ok": True, "file_path": str(path),
            "total_lines": len(lines), "content": "\n".join(excerpt),
        }, ensure_ascii=False)


class ReportRewriteTool(RewriteTool):
    args_schema = RewriteReportInput

    def __init__(self, runtime: ReportRuntime):
        super().__init__("rewriteDocument")
        self.runtime = runtime
        self.binding = runtime.scope_binding
        self.description = (
            "仅修改已绑定的报告文件；传入 old_text/new_text 替换列表，无需传路径。"
        )

    def _run(self, replacements: list[TextReplacement]) -> str:
        path, error = _bound_report_file(self.binding)
        if error:
            return error
        report_text = path.read_text(encoding="utf-8")
        placeholders = {}
        for match in FIELD_PATTERN.finditer(report_text):
            name = match.group(1).split("|", 1)[0].strip()
            placeholders.setdefault(name, []).append(match.group(0))
        resolved = []
        for replacement in replacements:
            spec = replacement if isinstance(replacement, TextReplacement) else TextReplacement(**replacement)
            old_text = spec.old_text
            if old_text not in report_text:
                fields = list(FIELD_PATTERN.finditer(old_text))
                if len(fields) == 1:
                    name = fields[0].group(1).split("|", 1)[0].strip()
                    actual = placeholders.get(name, [])
                    if len(actual) == 1:
                        candidate = old_text.replace(fields[0].group(0), actual[0], 1)
                        if candidate in report_text:
                            old_text = candidate
            resolved.append(TextReplacement(old_text=old_text, new_text=spec.new_text))
        raw = super()._run(file_path=str(path), replacements=resolved)
        data = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(data, dict):
            return json.dumps({
                "ok": False, "flag": "INVALID_REWRITE_RESULT",
            }, ensure_ascii=False)
        if data.get("ok"):
            self.runtime.report_write_count += 1
            return json.dumps({
                "ok": True, "flag": "REPORT_UPDATED",
                "file_path": str(path),
                "replacement_count": data.get("replacement_count"),
                "replaced_count": data.get("replaced_count"),
            }, ensure_ascii=False)
        return json.dumps(data, ensure_ascii=False)

    def _resolve_file_path(self, file_path: str) -> Path | None:
        bound = self.binding.report_path
        requested = Path(file_path)
        if bound is None or requested != bound or requested.is_symlink():
            return None
        try:
            resolved = requested.resolve(strict=True)
        except OSError:
            return None
        return resolved if resolved == bound and resolved.is_file() else None


class FillReportFieldsTool(RewriteTool):
    args_schema = FillReportFieldsInput
    description = (
        "按字段名填写已绑定的报告。传入 fields=[{name, value}, ...]，"
        "不要传 [FIELD:...] 占位符或整行原文；返回逐字段状态和 remaining_fields。"
    )

    def __init__(self, runtime: ReportRuntime):
        super().__init__("fill_report_fields")
        self.runtime = runtime
        self.binding = runtime.scope_binding
        self.description = type(self).description

    def _run(self, fields: list[ReportFieldValue]) -> str:
        path, error = _bound_report_file(self.binding)
        if error:
            return error
        original = path.read_text(encoding="utf-8")
        available: dict[str, list[str]] = {}
        for match in FIELD_PATTERN.finditer(original):
            name = match.group(1).split("|", 1)[0].strip()
            available.setdefault(name, []).append(match.group(0))

        report = original
        results = []
        seen = set()
        template_fields = self.runtime.report_template.fields
        for raw in fields:
            spec = raw if isinstance(raw, ReportFieldValue) else ReportFieldValue(**raw)
            name = spec.name.strip()
            value = spec.value.strip()
            if name in seen:
                status = "DUPLICATE_FIELD"
            elif name not in template_fields:
                status = "UNKNOWN_FIELD"
            elif not value:
                status = "EMPTY_VALUE"
            elif FIELD_PATTERN.search(value):
                status = "VALUE_CONTAINS_PLACEHOLDER"
            elif template_fields[name].choices and value not in template_fields[name].choices:
                status = "INVALID_CHOICE"
            elif len(available.get(name, [])) > 1:
                status = "AMBIGUOUS_FIELD"
            elif not available.get(name):
                status = "ALREADY_FILLED"
            else:
                report = report.replace(available[name][0], value, 1)
                status = "UPDATED"
            seen.add(name)
            item = {"name": name, "status": status}
            if status == "INVALID_CHOICE":
                item["choices"] = list(template_fields[name].choices)
            results.append(item)

        updated_count = sum(item["status"] == "UPDATED" for item in results)
        if updated_count:
            self._write_text(path, report)
            self.runtime.report_write_count += 1
        remaining = ReportTemplate.remaining_fields(report)
        errors = [item for item in results if item["status"] not in {"UPDATED", "ALREADY_FILLED"}]
        return json.dumps({
            "ok": not errors,
            "flag": "REPORT_FIELDS_PARTIAL" if errors else "REPORT_FIELDS_UPDATED",
            "file_path": str(path),
            "updated_count": updated_count,
            "results": results,
            "remaining_fields": remaining,
        }, ensure_ascii=False)


class CheckReportTool(BaseTool):
    args_schema = CheckReportInput
    description = "检查报告中仍未填写的 FIELD 占位符；修改后调用。"

    def __init__(self, runtime: ReportRuntime):
        super().__init__("check_report")
        self.runtime = runtime
        self.binding = runtime.scope_binding

    def _run(self) -> str:
        path, error = _bound_report_file(self.binding)
        if error:
            return error
        remaining = ReportTemplate.remaining_fields(path.read_text(encoding="utf-8"))
        return json.dumps({
            "ok": True, "file_path": str(path),
            "write_count": self.runtime.report_write_count,
            "remaining_count": len(remaining),
            "remaining_fields": remaining,
        }, ensure_ascii=False)

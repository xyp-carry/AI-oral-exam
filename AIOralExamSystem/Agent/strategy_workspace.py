"""Shared, scoped tools controlled by the strategy workflow's Agents."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from AIOralExamSystem.Agent.ToolOperator import ToolOperator
from AIOralExamSystem.Agent.scope_binding import ScopeBinding
from AIOralExamSystem.Tool.git.git_tool import GitRepositoryTool
from AIOralExamSystem.report_template import ReportTemplate


class StrategyWorkspace(ToolOperator):
    """Bind download and file roots; Agents supply Git command inputs."""

    def __init__(
        self, *, template_path: Path, output_root: Path,
        test_exam_root: Path | None = None,
    ) -> None:
        self.branch_info: dict | None = None
        self._remote_branch_cache: dict[str, dict] = {}
        self.active_branch: str | None = None
        self.active_root: Path | None = None
        self.active_repo_url: str | None = None

        self.template_path = Path(template_path).resolve(strict=True)
        self.template = ReportTemplate({"modules": [{
            "module_key": "analysis_report", "sort_order": 0,
            "template_body": self.template_path.read_text(encoding="utf-8"),
        }]})
        self.report_template = self.template
        self.output_root = Path(output_root).resolve()
        self.report_path = self.output_root / "AIreport" / "report.md"
        self.report_write_count = 0

        cache_tool = GitRepositoryTool("strategy_repository_scope")
        project_root = cache_tool._default_storage_root().resolve()
        self.user_id = "strategy-analysis"
        self.course_id = "standalone"
        self.exam_id = uuid.uuid4().hex
        if test_exam_root is None:
            self.exam_root = (
                project_root / "Gitrepositorys"
                / cache_tool._safe_path_part(self.user_id)
                / cache_tool._safe_path_part(self.course_id)
                / cache_tool._safe_path_part(self.exam_id)
            ).resolve()
            self.exam_root.relative_to(project_root)
        else:
            self.exam_root = Path(test_exam_root).resolve(strict=True)
            if not self.exam_root.is_dir():
                raise ValueError("test_exam_root must be an existing directory")
        self.exam_root.mkdir(parents=True, exist_ok=True)
        self.scope_binding = ScopeBinding(
            user_id=self.user_id, course_id=self.course_id,
            exam_id=self.exam_id, exam_root=self.exam_root,
            report_path=self.report_path,
        )

        file_tools, report_tools = self.build_file_tools()
        git_tools = self.build_git_tools()
        self._tools = {item.name: item for item in [*file_tools, *report_tools, *git_tools]}
        self._tools.update({item.name: item for item in self._build_strategy_tools()})

    @staticmethod
    def _json(payload: dict[str, Any]) -> str:
        return json.dumps(payload, ensure_ascii=False)

    def update_prompt_context(self, _section: str, _values: dict[str, Any]) -> None:
        """The strategy roles receive fresh workspace state on each graph turn."""

    def _file_scope(self) -> Path | None:
        """File tools see every fetched branch under this bound exam directory."""
        return self._exam_scope()

    def _file_project_root(self) -> Path:
        return self.exam_root

    def _build_strategy_tools(self):
        @tool(description="读取已绑定的 Markdown 报告模板及其待填写字段，不创建报告。")
        def read_template() -> str:
            return self._json({
                "template": self.template.initial_report(),
                "fields": list(self.template.fields),
            })

        @tool(description="根据已绑定模板创建本次分析报告；若已存在则保留当前内容。")
        def prepare_report() -> str:
            if self.report_path.is_symlink():
                return self._json({"ok": False, "error": "report path is a symlink"})
            if not self.report_path.is_file():
                self.output_root.mkdir(parents=True, exist_ok=True)
                created = self.template.write_report(
                    self.template.initial_report(), self.output_root,
                )
                if created != self.report_path:
                    raise ValueError("report path does not match the bound workspace")
            return self._json({
                "ok": True, "report_path": str(self.report_path),
                "remaining_fields": self.template.remaining_fields(
                    self.report_path.read_text(encoding="utf-8")
                ),
            })

        return [read_template, prepare_report]

    def tools(self, *names: str):
        return [self._tools[name] for name in names]

    def verify_completion(self) -> dict[str, Any]:
        if self._scope() is None:
            return {"ok": False, "error": "repository has not been fetched"}
        if not self.report_path.is_file() or self.report_path.is_symlink():
            return {"ok": False, "report_path": str(self.report_path),
                    "error": "report has not been created"}
        remaining = self.template.remaining_fields(
            self.report_path.read_text(encoding="utf-8")
        )
        return {"ok": not remaining, "remaining_fields": remaining,
                "report_path": str(self.report_path)}

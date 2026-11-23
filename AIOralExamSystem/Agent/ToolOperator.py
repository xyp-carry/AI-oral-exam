"""Scoped tool groups used by AnalysisAgent."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
from pathlib import Path

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from AIOralExamSystem.Graph.dag_task import DagTaskInput, DagTaskRunner, SharedDagContext
from AIOralExamSystem.Tool.files.filesystem_tools import (
    FILESYSTEM_TOOL_DESCRIPTIONS,
    FileInfoInput,
    InspectFileInput,
    ProjectFileTool,
    ReadFileInput,
    ReadHeadInput,
    ReadLinesInput,
    ReadTailInput,
    SearchFilesInput,
    TreeInput,
)
from AIOralExamSystem.Tool.files.info_search_tool import (
    FileReadTool,
    FileReadToolInput,
    InfoSearchTool,
    InfoSearchToolInput,
)
from AIOralExamSystem.Tool.files.folder_tool import FolderStatsTool
from AIOralExamSystem.Tool.files.report_tools import (
    CheckReportTool,
    FillReportFieldsTool,
    ReadReportTool,
)
from AIOralExamSystem.Tool.git.git_tool import (
    GitRemoteBranchesTool,
    GitRepositoryTool,
)


MAX_AGENT_FILE_RESULT_CHARS = 32_000


class DownloadGitInput(BaseModel):
    repo_url: str = Field(min_length=1, description="必填；当前任务提供的 Git 仓库地址。")
    branch: str = Field(min_length=1, description="必填；明确的远程分支名。可先用 git_remote_branches 查询。")

    @field_validator("repo_url", "branch")
    @classmethod
    def require_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("repo_url and branch must not be blank")
        return normalized


class GitRemoteBranchesInput(BaseModel):
    repo_url: str = Field(min_length=1, description="要查询分支的远端 Git 仓库地址。")


class GitHistoryInput(BaseModel):
    repository_root: str = Field(description="download_git 返回的仓库绝对路径。")
    since: str | None = Field(default=None, description="可选的起始时间，例如 2025-09-01T00:00:00+08:00。")
    max_count: int = Field(default=100, ge=1, le=200, description="最多返回的提交数，范围 1 到 200。")


class AOralQuestion(BaseModel):
    model_config = ConfigDict(extra="allow")

    dimension: str = Field(min_length=1, description="评分维度")
    Question: str = Field(min_length=1, description="口试问题")
    standard_answer: str = Field(min_length=1, description="参考答案或要点")

    @field_validator("dimension", "Question", "standard_answer")
    @classmethod
    def require_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("question fields must not be blank")
        return normalized


class COralQuestion(BaseModel):
    model_config = ConfigDict(extra="allow")

    module_name: str = Field(min_length=1, description="核心模块名称")
    question: str = Field(min_length=1, description="口试问题")
    Answer: str = Field(min_length=1, description="参考答案或要点")
    aspect: str = Field(min_length=1, description="考察方面")
    source: list[dict] | dict = Field(description="文件和行号等证据来源")

    @field_validator("module_name", "question", "Answer", "aspect")
    @classmethod
    def require_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("question fields must not be blank")
        return normalized


class RecordOralQuestionsInput(BaseModel):
    questions: list[AOralQuestion | COralQuestion] = Field(
        min_length=1, max_length=20,
        description="口试问题列表。A 类问题包含 dimension、Question、standard_answer；"
                    "C 类问题包含 module_name、question、Answer、aspect、source。"
    )


class ToolOperator:
    """Mixin that builds tools using AnalysisAgent's bound scope and run state."""

    def _scope(self) -> Path | None:
        return self.scope_binding.repository_directory(self.active_root)

    def _file_scope(self) -> Path | None:
        """File queries stay inside the initially bound exam root."""
        return self._exam_scope()

    def _file_project_root(self) -> Path | None:
        """Optional trusted filesystem root for test-bound workspaces."""
        return None

    def _repository_target_root(
        self, repo_url: str, branch: str, cache_tool: GitRepositoryTool,
    ) -> Path:
        """Keep each remote and branch under the initial download root."""
        root = self._exam_scope()
        if root is None:
            raise ValueError("download root is unavailable")
        suffix = hashlib.sha256(repo_url.encode("utf-8")).hexdigest()[:12]
        return root / f"{cache_tool._safe_path_part(branch)}_{suffix}"

    def _exam_scope(self) -> Path | None:
        return self.scope_binding.exam_directory()

    async def _file(self, operation: str, **kwargs) -> str:
        root = self._file_scope()
        if root is None:
            return self._json({
                "ok": False,
                "flag": "FILE_ROOT_UNAVAILABLE",
                "message": "初始文件根目录不可用。",
            })
        result = await ProjectFileTool(
            f"analysis_{operation}",
            operation=operation,
            scope_root=root,
            project_root=self._file_project_root(),
        ).execute(**kwargs)
        rendered = result if isinstance(result, str) else self._json(result)
        if len(rendered) > MAX_AGENT_FILE_RESULT_CHARS:
            return self._json({
                "ok": False,
                "tool": operation,
                "flag": "FILE_RESULT_TOO_LARGE",
                "message": "文件结果过大；请先用 inspect_file 或 file_info，随后缩小读取范围。二进制文件只需核对元信息。",
                "result_chars": len(rendered),
                "max_result_chars": MAX_AGENT_FILE_RESULT_CHARS,
            })
        return rendered

    async def _remote_branches(self, repo_url: str) -> dict:
        repo_url = str(repo_url or "").strip()
        if not repo_url:
            return {
                "ok": False,
                "flag": "REPOSITORY_URL_REQUIRED",
                "message": "请提供 repo_url。",
            }
        cached = self._remote_branch_cache.get(repo_url)
        if cached is not None:
            return cached
        branch_tool = GitRemoteBranchesTool("analysis_git_remote_branches")
        branch_tool.timeout_seconds = 120
        result = await branch_tool.execute(repo_url=repo_url)
        data = json.loads(result) if isinstance(result, str) else result
        if isinstance(data, dict) and data.get("ok"):
            self._remote_branch_cache[repo_url] = data
            self.branch_info = data
            self.update_prompt_context(
                "repository",
                {
                    "branch_count": data.get("branch_count"),
                    "default_branch": data.get("default_branch"),
                },
            )
        return data

    def build_file_tools(self):
        """Return repository and exam file tools, plus optional report tools."""
        @tool(args_schema=InspectFileInput, description=FILESYSTEM_TOOL_DESCRIPTIONS["inspect_file"])
        async def inspect_file(path: str) -> str:
            return await self._file("inspect_file", path=path)

        @tool(args_schema=ReadFileInput, description=FILESYSTEM_TOOL_DESCRIPTIONS["read_file"])
        async def read_file(
            path: str, offset: int = 0, length: int | None = None,
            mode: str = "text",
        ) -> str:
            return await self._file(
                "read_file", path=path, offset=offset, length=length, mode=mode,
            )

        @tool(args_schema=ReadLinesInput, description=FILESYSTEM_TOOL_DESCRIPTIONS["read_lines"])
        async def read_lines(
            path: str, start_line: int = 1, end_line: int | None = None,
        ) -> str:
            return await self._file(
                "read_lines", path=path, start_line=start_line, end_line=end_line,
            )

        @tool(args_schema=SearchFilesInput, description=FILESYSTEM_TOOL_DESCRIPTIONS["search_files"])
        async def search_files(
            pattern: str, path: str, regex: bool = False,
            context: int = 0, case_sensitive: bool = False,
            file_globs: list[str] | None = None, max_matches: int = 200,
            timeout_seconds: int = 10,
        ) -> str:
            return await self._file(
                "search_files", pattern=pattern, path=path, regex=regex,
                context=context, case_sensitive=case_sensitive,
                file_globs=file_globs or [], max_matches=max_matches,
                timeout_seconds=timeout_seconds,
            )

        @tool(args_schema=FileInfoInput, description=FILESYSTEM_TOOL_DESCRIPTIONS["file_info"])
        async def file_info(path: str) -> str:
            return await self._file("file_info", path=path)

        @tool(args_schema=ReadHeadInput, description=FILESYSTEM_TOOL_DESCRIPTIONS["read_head"])
        async def read_head(path: str, n: int = 10) -> str:
            return await self._file("read_head", path=path, n=n)

        @tool(args_schema=ReadTailInput, description=FILESYSTEM_TOOL_DESCRIPTIONS["read_tail"])
        async def read_tail(path: str, n: int = 10) -> str:
            return await self._file("read_tail", path=path, n=n)

        @tool(args_schema=TreeInput, description=FILESYSTEM_TOOL_DESCRIPTIONS["tree"])
        async def tree(path: str, offset: int = 0) -> str:
            return await self._file("tree", path=path, offset=offset)

        infoSearch = InfoSearchTool(
            "infoSearch",
            allowed_scope=self._exam_scope,
            args_schema=InfoSearchToolInput,
        ).to_langchain_tool()

        readFile = FileReadTool(
            "readFile",
            allowed_scope=self._exam_scope,
            args_schema=FileReadToolInput,
            project_root_provider=self._file_project_root,
        ).to_langchain_tool()

        folder_stats = FolderStatsTool(
            "folder_stats", allowed_scope=self._exam_scope,
        ).to_langchain_tool()

        report_tools = []
        if self.report_path is not None:
            report_tools = [
                ReadReportTool(self).to_langchain_tool(),
                FillReportFieldsTool(self).to_langchain_tool(),
                CheckReportTool(self).to_langchain_tool(),
            ]

        return ([
            inspect_file, read_file, read_lines, search_files,
            file_info, read_head, read_tail, tree,
            infoSearch, readFile, folder_stats,
        ], report_tools)

    def build_git_tools(self):
        """Expose three fixed Git operations instead of arbitrary Git arguments."""
        @tool(
            "git_remote_branches",
            args_schema=GitRemoteBranchesInput,
            description="查看远端 Git 仓库的分支列表、分支总数和默认分支；不下载仓库。",
        )
        async def git_remote_branches(repo_url: str) -> str:
            return self._json(await self._remote_branches(repo_url))

        @tool(
            "download_git",
            args_schema=DownloadGitInput,
            description=(
                "按必填 repo_url 和 branch 下载 Git 仓库。下载目录由服务端固定；"
                "返回 repository_root。未知分支时先用 git_remote_branches 查询远端。"
            ),
        )
        async def download_git(repo_url: str, branch: str) -> str:
            return await self._git_clone(repo_url, branch)

        @tool(
            "git_history",
            args_schema=GitHistoryInput,
            description=(
                "读取已下载仓库当前分支的提交更新日志，返回哈希、时间、作者和标题。"
                "可指定起始时间和最多 200 条；repository_root 必须来自 download_git。"
            ),
        )
        async def git_history(
            repository_root: str, since: str | None = None, max_count: int = 100,
        ) -> str:
            return await self._git_history(repository_root, since, max_count)

        return [git_remote_branches, download_git, git_history]

    async def _git_clone(self, repo_url: str, branch: str) -> str:
        repo_url = str(repo_url or "").strip()
        selected = str(branch or "").strip()
        if not repo_url or not selected:
            return self._json({
                "ok": False, "flag": "DOWNLOAD_INPUT_REQUIRED",
                "message": "下载 Git 仓库必须同时提供 repo_url 和 branch。",
            })
        info = await self._remote_branches(repo_url)
        if not info.get("ok"):
            return self._json(info)
        if selected not in info.get("branches", []):
            return self._json({
                "ok": False, "flag": "BRANCH_NOT_FOUND",
                "message": "指定分支不在远程分支列表中。",
                "branches": info.get("branches", []),
            })
        cache_tool = GitRepositoryTool("download_git_clone")
        cache_tool.timeout_seconds = 300
        target_root = self._repository_target_root(repo_url, selected, cache_tool)
        result = await cache_tool.execute(
            repo_url=repo_url,
            user_uuid=self.user_id,
            course_id=self.course_id,
            exam_id=self.exam_id,
            git_branch=selected,
            branch=selected,
            reload=False,
            target_root=str(target_root),
        )
        data = json.loads(result) if isinstance(result, str) else result
        if not isinstance(data, dict) or data.get("mode") != "stored_repository":
            message = (
                data.get("error") or data.get("error_message") or data.get("message")
                if isinstance(data, dict) else None
            )
            return self._json({
                "ok": False, "flag": "GIT_REPOSITORY_FAILED",
                "message": message or "获取仓库失败",
            })
        expected = target_root.resolve()
        actual = Path(str(data.get("repository_root") or "")).resolve()
        if actual != expected or not actual.is_dir():
            return self._json({
                "ok": False, "flag": "REPOSITORY_SCOPE_MISMATCH",
                "message": "仓库目录与当前用户、课程、考试范围不匹配。",
            })
        exam_root = self._exam_scope()
        if exam_root is None or actual.parent != exam_root:
            return self._json({
                "ok": False, "flag": "REPOSITORY_SCOPE_MISMATCH",
                "message": "仓库不在当前考试目录的分支目录下。",
            })
        self.active_root = actual
        self.active_branch = str(data.get("branch") or selected)
        self.active_repo_url = repo_url
        self.update_prompt_context(
            "repository",
            {
                "active_branch": self.active_branch,
            },
        )
        return self._json({
            "ok": True,
            "flag": "GIT_REPOSITORY_READY",
            "exam_root": str(exam_root),
            "repository_root": str(actual),
            "repo_url": repo_url,
            "branch": self.active_branch,
            "branch_count": info.get("branch_count"),
            "default_branch": info.get("default_branch"),
            "cached": bool(data.get("cached")),
        })

    def _validated_git_repository(self, repository_root: str) -> tuple[Path | None, dict | None]:
        if not str(repository_root or "").strip() or not Path(str(repository_root)).is_absolute():
            return None, {
                "ok": False, "flag": "ABSOLUTE_PATH_REQUIRED",
                "message": "repository_root 必须是下载仓库的完整绝对路径。",
            }
        root = self.scope_binding.git_repository_directory(repository_root)
        if root is None:
            return None, {
                "ok": False, "flag": "GIT_REPOSITORY_PATH_INVALID",
                "message": "repository_root 必须是当前下载根目录下已获取仓库的绝对路径。",
            }
        cache_tool = GitRepositoryTool("git_history_scope")
        manifest_path = cache_tool._repo_manifest_path(root)
        try:
            manifest = (
                json.loads(manifest_path.read_text(encoding="utf-8"))
                if not manifest_path.is_symlink() else None
            )
        except (OSError, ValueError):
            manifest = None
        if not isinstance(manifest, dict) or any((
            not manifest.get("repo_url"),
            manifest.get("user_uuid") != self.user_id,
            manifest.get("course_id") != self.course_id,
            manifest.get("exam_id") != self.exam_id,
            manifest.get("source_type") != "git",
            Path(str(manifest.get("repository_root") or "")).resolve() != root,
            not manifest.get("git_branch"),
            self._repository_target_root(
                str(manifest.get("repo_url") or ""),
                str(manifest.get("git_branch") or ""),
                cache_tool,
            ).resolve() != root,
        )):
            return None, {
                "ok": False, "flag": "REPOSITORY_SCOPE_MISMATCH",
                "message": "repository_root 未对应当前考试中已下载的仓库。",
            }
        return root, None

    async def _git_history(
        self, repository_root: str, since: str | None, max_count: int,
    ) -> str:
        root, error = self._validated_git_repository(repository_root)
        if error is not None:
            return self._json(error)
        assert root is not None
        command = [
            "git", "--no-pager", "-c", "core.fsmonitor=false",
            "-C", str(root), "log", f"--max-count={max_count}",
            "--date=iso-strict", "--pretty=format:%H%x1f%h%x1f%aI%x1f%an%x1f%s",
        ]
        if since is not None and since.strip():
            command.append(f"--since={since.strip()}")
        environment = {
            key: value for key, value in os.environ.items()
            if not key.startswith("GIT_")
        }
        environment.update({
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_OPTIONAL_LOCKS": "0",
            "GIT_PAGER": "cat",
        })
        try:
            result = await asyncio.to_thread(
                subprocess.run, command, cwd=root, env=environment,
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=30, check=False,
            )
        except subprocess.TimeoutExpired:
            return self._json({
                "ok": False, "flag": "GIT_HISTORY_TIMEOUT",
                "message": "读取 Git 更新日志超过 30 秒。",
            })
        except OSError as exc:
            return self._json({
                "ok": False, "flag": "GIT_HISTORY_FAILED",
                "message": str(exc),
            })
        if result.returncode != 0:
            return self._json({
                "ok": False, "flag": "GIT_HISTORY_FAILED",
                "repository_root": str(root), "exit_code": result.returncode,
                "message": result.stderr[:2000],
            })
        commits = []
        for line in result.stdout.splitlines():
            parts = line.split("\x1f", 4)
            if len(parts) == 5:
                commits.append({
                    "commit_hash": parts[0], "short_hash": parts[1],
                    "date": parts[2], "author": parts[3], "subject": parts[4],
                })
        return self._json({
            "ok": True, "flag": "GIT_HISTORY_READY",
            "repository_root": str(root),
            "since": since, "max_count": max_count, "commits": commits,
        })

    def build_task_tools(self):
        """Return the DAG tool; its registered tools are read when invoked."""
        @tool(
            args_schema=DagTaskInput,
            description="规划并执行有依赖关系的任务；所有步骤共享可分层压缩的上下文。",
        )
        async def run_dag_task(task: str) -> str:
            if self._dag_context is None:
                self._dag_context = SharedDagContext(
                    task,
                    context_manager=getattr(self, "_context_store", None),
                )
            runner = DagTaskRunner(
                model_settings=self.dag_model_settings,
                tools=self._raw_tools,
                context=self._dag_context,
                scope_description=lambda: self._json({
                    "active_root": bool(self._scope()),
                    "active_branch": self.active_branch,
                    "report_bound": self.scope_binding.report_path is not None,
                }),
            )
            try:
                result = await runner.run(task)
            except Exception as exc:
                result = {
                    "ok": False,
                    "flag": "DAG_TASK_FAILED",
                    "message": f"{type(exc).__name__}: {exc}",
                    "context": await self._dag_context.snapshot(),
                    "step_results": await self._dag_context.result_previews(),
                }
            return self._json(result)

        return [run_dag_task]

    def build_question_tools(self):
        """Return the tool that records generated oral questions."""
        @tool(
            args_schema=RecordOralQuestionsInput,
            description="记录基于当前仓库证据生成的口试问题；A 类按评分维度，C 类按核心模块。",
        )
        async def record_oral_questions(questions: list[dict]) -> str:
            if self._scope() is None:
                return self._json({
                    "ok": False, "flag": "REPOSITORY_NOT_READY",
                    "message": "请先选择并获取仓库分支。",
                })
            normalized = [
                item.model_dump() if isinstance(item, BaseModel) else item
                for item in questions
            ]
            valid = [
                dict(item) for item in normalized
                if isinstance(item, dict)
                and str(item.get("Question") or item.get("question") or "").strip()
            ]
            if not valid:
                return self._json({
                    "ok": False, "flag": "NO_VALID_QUESTIONS",
                    "message": "至少需要一道非空问题。",
                })
            self.oral_questions = valid[:20]
            return self._json({
                "ok": True, "flag": "ORAL_QUESTIONS_RECORDED",
                "question_count": len(self.oral_questions),
            })

        return [record_oral_questions]

    def get_tools(self):
        """Preserve the tool order exposed before the groups were extracted."""
        file_tools, report_tools = self.build_file_tools()
        return [
            *file_tools, *self.build_git_tools(),
            *self.build_task_tools(), *self.build_question_tools(),
            *report_tools,
        ]

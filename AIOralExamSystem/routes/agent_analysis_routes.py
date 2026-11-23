"""Scoped background repository analysis with optional question generation."""

from __future__ import annotations

import asyncio
import copy
import json
import re
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, HTTPException
from loguru import logger
from pydantic import BaseModel, ConfigDict

from AIOralExamSystem.Agent.AnalysisAgent import AnalysisAgent
from AIOralExamSystem.Exam.Examdata.analysis_document_repository import (
    get_analysis_document,
    get_analysis_document_metadata,
    save_analysis_document,
)
from AIOralExamSystem.Exam.Examdata import get_exam_item_by_id
from AIOralExamSystem.Exam.Examdata.exam_repository import (
    get_exam_session_by_exam_id,
    update_exam_session_repository_url,
)
from AIOralExamSystem.Exam.Examdata.judge_config_repository import (
    get_exam_judge_config_by_exam_item,
)
from AIOralExamSystem.Exam.Examdata.report_template_repository import (
    get_exam_report_template,
)
from AIOralExamSystem.Tool.git.git_tool import GitRepositoryTool
from AIOralExamSystem.report_template import ReportTemplate
from AIOralExamSystem.Prompt.tracked_message import track_message
from AIOralExamSystem.Exam.analysis_questions import (
    _extract_a_questions_from_report_result,
    _extract_c_core_module_questions_from_report_result,
    _save_a_questions_to_preset_questions,
    _save_c_core_module_questions_to_preset_questions,
)
from Authentication.auth import get_current_user
from LLM.token_usage_summary import summarize_token_usage


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_TEMPLATE_PATH = _PROJECT_ROOT / "AIOralExamSystem" / "template" / "neihe_report_template.json"
_ANALYSIS_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="agent-analysis")
_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()
_RESTARTING_EXAMS: set[str] = set()
_MAX_PENDING_JOBS = 8
_JOB_RETENTION_SECONDS = 24 * 60 * 60
_REPORT_TIMEOUT_SECONDS = 900
_QUESTIONS_TIMEOUT_SECONDS = 300


def reserve_exam_restart(exam_id: str) -> None:
    """Block new local analysis jobs while an exam attempt is replaced."""
    with _JOBS_LOCK:
        if exam_id in _RESTARTING_EXAMS or any(
            job["exam_id"] == exam_id and job["status"] in {"queued", "running"}
            for job in _JOBS.values()
        ):
            raise ValueError("EXAM_ANALYSIS_IN_PROGRESS")
        _RESTARTING_EXAMS.add(exam_id)


def release_exam_restart(exam_id: str) -> None:
    with _JOBS_LOCK:
        _RESTARTING_EXAMS.discard(exam_id)


class AgentAnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str
    exam_id: str
    course_id: str
    generate_questions: bool = True


def _model_settings_for_role(config: dict, role: str = "main_judger") -> dict:
    agent_config = config.get(role)
    settings = agent_config.get("runtime_model_settings") if isinstance(agent_config, dict) else None
    if not isinstance(settings, dict):
        raise RuntimeError(f"该考试项目没有配置 {role} 模型")
    missing = [
        name for name in ("model_name", "model_url", "model_api_key")
        if not settings.get(name)
    ]
    if missing:
        raise RuntimeError(f"{role} 模型缺少配置字段：" + ", ".join(missing))
    return dict(settings)


async def _report_template_for_exam_item(exam_item_id: str) -> ReportTemplate:
    configured_template = await get_exam_report_template(exam_item_id)
    if configured_template.get("configured"):
        return ReportTemplate(configured_template)
    return ReportTemplate.from_file(_TEMPLATE_PATH)


def _prune_jobs(now: float) -> None:
    for analysis_id, job in list(_JOBS.items()):
        if job["status"] in {"completed", "failed"} and now - job["updated_at"] > _JOB_RETENTION_SECONDS:
            _JOBS.pop(analysis_id, None)


def _set_job(analysis_id: str, **changes) -> None:
    with _JOBS_LOCK:
        job = _JOBS[analysis_id]
        job.update(changes)
        job["updated_at"] = time.time()


def _record_model_round(analysis_id: str, event: str) -> None:
    with _JOBS_LOCK:
        job = _JOBS[analysis_id]
        if event == "started":
            job["current_round"] = job["completed_rounds"] + 1
            job["current_tool"] = None
            job["current_tool_reason"] = None
        elif event == "completed":
            job["completed_rounds"] += 1
            job["current_round"] = None
        job["updated_at"] = time.time()


def _clean_document_title(value: str) -> str | None:
    title = re.sub(r"\s+", " ", value).strip(" #*_`\"'“”")
    if not title or title.startswith("[FIELD:"):
        return None
    if title.lower() in {"none", "null", "n/a", "unknown"}:
        return None
    if title.startswith(("未发现", "未提供", "无法确认", "暂无", "未知", "不详")):
        return None
    return title[:255]


def _analysis_document_title(agent_answer: str, markdown: str) -> str:
    for source, pattern in (
        (agent_answer, r"(?m)^\s*(?:[-*]\s*)?(?:标题|作品名称|项目名称)\s*[:：]\s*(.+?)\s*$"),
        (markdown, r"(?m)^\s*(?:[-*]\s*)?(?:作品名称|项目名称)\s*[:：]\s*(.+?)\s*$"),
    ):
        match = re.search(pattern, source)
        if match:
            title = _clean_document_title(match.group(1))
            if title:
                return title
    for match in re.finditer(r"(?m)^#{1,3}\s+(.+?)\s*$", markdown):
        title = _clean_document_title(match.group(1))
        if title and not re.match(r"^[0-9一二三四五六七八九十]+[、.．\s]", title):
            return title
    return "已上传的作业文档"


def _as_c_question_result(questions: list[dict], question_count: int) -> dict:
    candidates: dict[str, list[dict]] = {}
    seen_questions: set[str] = set()
    for item in questions:
        module_name = str(item.get("module_name") or item.get("dimension") or "").strip()
        question = str(item.get("question") or item.get("Question") or "").strip()
        key = question.casefold()
        if not module_name or not question or key in seen_questions:
            continue
        seen_questions.add(key)
        candidates.setdefault(module_name, []).append(item)

    selected: list[tuple[str, dict]] = []
    for module_name, items in candidates.items():
        selected.append((module_name, items[0]))
        if len(selected) >= question_count:
            break
    if len(selected) < question_count:
        for module_name, items in candidates.items():
            for item in items[1:]:
                selected.append((module_name, item))
                if len(selected) >= question_count:
                    break
            if len(selected) >= question_count:
                break

    by_module: dict[str, dict] = {}
    for module_name, item in selected:
        by_module.setdefault(module_name, {
            "ok": True,
            "module_name": module_name,
            "questions": [],
        })["questions"].append(item)
    return _extract_c_core_module_questions_from_report_result(
        {"core_module_questions": by_module}
    )


async def _execute_analysis(job: dict, record_message, record_phase_result) -> dict:
    analysis_id = job["analysis_id"]
    user_id = job["user_id"]
    course_id = job["course_id"]
    exam_id = job["exam_id"]
    exam_item_id = job["exam_item_id"]
    repository_url = job["url"]
    exam_type = job["exam_type"]
    generate_questions = job["generate_questions"]

    config = await get_exam_judge_config_by_exam_item(exam_item_id, include_api_key=True)
    if not isinstance(config, dict):
        raise RuntimeError("该考试项目没有可用的数据库模型配置")
    model_settings = _model_settings_for_role(
        config, "report_judger" if exam_type == "C" else "main_judger",
    )
    exam_item = await get_exam_item_by_id(exam_item_id)
    if not isinstance(exam_item, dict):
        raise RuntimeError("考试项目不存在，无法读取 AI 解析生成题数")
    question_count = exam_item.get("analysis_question_count") if generate_questions else None
    if generate_questions and (
        isinstance(question_count, bool) or not isinstance(question_count, int) or not 1 <= question_count <= 5
    ):
        raise RuntimeError("考试项目的 AI 解析生成题数必须在 1 到 5 之间")
    _set_job(analysis_id, requested_question_count=question_count)
    dimensions = exam_item.get("dimension_names") if isinstance(exam_item, dict) else []
    dimensions = [str(value).strip() for value in dimensions if str(value).strip()] if isinstance(dimensions, list) else []

    template = await _report_template_for_exam_item(exam_item_id)
    report_dir = _PROJECT_ROOT / "AIreport" / "analysis_jobs" / job["analysis_id"]
    report_path = template.write_report(template.initial_report(), report_dir)
    agent = AnalysisAgent(
        model_settings=model_settings,
        user_id=user_id,
        course_id=course_id,
        exam_id=exam_id,
        repository_url=repository_url,
        report_path=report_path,
        report_template=template,
        exam_type=exam_type,
        question_count=question_count,
        dimensions=dimensions,
        generate_questions=generate_questions,
        tool_event_callback=lambda name: _set_job(analysis_id, current_tool=name),
        show_tool_reasons=True,
        tool_reason_callback=lambda name, reason: _set_job(
            analysis_id, current_tool=name, current_tool_reason=reason,
        ),
        model_round_callback=lambda event: _record_model_round(analysis_id, event),
    )
    try:
        _set_job(analysis_id, stage="report", current_tool=None, current_tool_reason=None)
        result = await asyncio.wait_for(
            agent.run(
                message_callback=lambda message: record_message("report", message),
            ),
            timeout=_REPORT_TIMEOUT_SECONDS,
        )
        record_phase_result("report", result)
        if not isinstance(result, dict) or result.get("agent_error"):
            raise RuntimeError(f"Agent 分析失败：{result}")

        report_text = await asyncio.to_thread(report_path.read_text, encoding="utf-8")
        remaining = template.remaining_fields(report_text)
        report_complete = (
            bool(result.get("repository_root"))
            and bool(result.get("branch"))
            and int(agent.report_write_count or 0) > 0
            and not remaining
        )
        if not report_complete:
            raise RuntimeError(f"报告尚未完成；报告路径：{report_path}；剩余字段：{remaining}")

        if generate_questions:
            _set_job(analysis_id, stage="questions", current_tool=None, current_tool_reason=None)
            question_result_from_agent = await asyncio.wait_for(
                agent.run(
                    continue_previous=True,
                    message_callback=lambda message: record_message("questions", message),
                ),
                timeout=_QUESTIONS_TIMEOUT_SECONDS,
            )
            record_phase_result("questions", question_result_from_agent)
            if not isinstance(question_result_from_agent, dict) or question_result_from_agent.get("agent_error"):
                raise RuntimeError(f"Agent 生成口试问题失败：{question_result_from_agent}")
    finally:
        await agent.cleanup()

    _set_job(analysis_id, stage="saving", current_round=None, current_tool=None, current_tool_reason=None)
    question_result = None
    preset_result = None
    saved_question_count = 0
    question_generation_status = "skipped"
    if generate_questions:
        if exam_type == "C":
            question_result = _as_c_question_result(agent.oral_questions, question_count)
            preset_result = await _save_c_core_module_questions_to_preset_questions(
                course_id, exam_item_id, user_id, question_result
            )
        else:
            question_result = _extract_a_questions_from_report_result(
                {"questions": agent.oral_questions}
            )
            question_result["questions"] = question_result["questions"][:question_count]
            question_result["question_count"] = len(question_result["questions"])
            preset_result = await _save_a_questions_to_preset_questions(
                course_id, exam_item_id, user_id, question_result
            )
        if not preset_result.get("ok"):
            raise RuntimeError(f"口试问题保存失败：{preset_result}")
        saved_question_count = int(preset_result.get("saved_count") or 0)
        question_generation_status = (
            "complete" if saved_question_count >= question_count
            else "partial" if saved_question_count else "empty"
        )

    updated = await update_exam_session_repository_url(
        user_id=user_id,
        course_id=course_id,
        exam_id=exam_id,
        repository_url=repository_url,
    )
    if not updated:
        raise RuntimeError("考试会话不存在，无法保存仓库地址")
    final_markdown = await asyncio.to_thread(report_path.read_text, encoding="utf-8")
    document_title = _analysis_document_title(str(result.get("answer") or ""), final_markdown)
    await save_analysis_document(
        user_id=user_id,
        course_id=course_id,
        exam_id=exam_id,
        analysis_id=analysis_id,
        title=document_title,
        markdown_content=final_markdown,
    )
    return {
        "report_path": str(report_path),
        "document_title": document_title,
        "report_complete": True,
        "repository_root": result.get("repository_root"),
        "branch": result.get("branch"),
        "answer": result.get("answer"),
        "question_count": question_result["question_count"] if question_result else 0,
        "requested_question_count": question_count,
        "saved_question_count": saved_question_count,
        "question_generation_status": question_generation_status,
        "generate_questions": generate_questions,
        "question_result": question_result,
        "preset_question_result": preset_result,
    }


def _run_job(analysis_id: str) -> None:
    _set_job(analysis_id, status="running", stage="preparing")
    with _JOBS_LOCK:
        job = dict(_JOBS[analysis_id])
    report_dir = _PROJECT_ROOT / "AIreport" / "analysis_jobs" / analysis_id
    error_traceback = None
    try:
        report_dir.mkdir(parents=True, exist_ok=True)
        seen_message_ids: set[str] = set()
        with (report_dir / "events.jsonl").open("w", encoding="utf-8") as events:
            def record_message(stage, message) -> None:
                message_id = getattr(message, "id", None)
                if message_id and message_id in seen_message_ids:
                    return
                if message_id:
                    seen_message_ids.add(message_id)
                event = {
                    "time": datetime.now(timezone.utc).isoformat(),
                    "stage": stage,
                    "type": "message",
                    "message": track_message(message).model_dump(mode="json"),
                }
                events.write(json.dumps(event, ensure_ascii=False) + "\n")
                events.flush()

            def record_phase_result(stage, value) -> None:
                event = {
                    "time": datetime.now(timezone.utc).isoformat(),
                    "stage": stage,
                    "type": "phase_result",
                    "result": value,
                }
                events.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
                events.flush()

            result = asyncio.run(_execute_analysis(job, record_message, record_phase_result))
    except Exception as exc:
        error_traceback = traceback.format_exc()
        logger.exception("AnalysisAgent analysis failed: {}", analysis_id)
        _set_job(analysis_id, status="failed", stage="failed", current_round=None, current_tool=None, current_tool_reason=None, error=str(exc))
    else:
        _set_job(analysis_id, status="completed", stage="completed", current_round=None, current_tool=None, current_tool_reason=None, result=result)
    finally:
        with _JOBS_LOCK:
            finished_job = dict(_JOBS[analysis_id])
        if report_dir.is_dir():
            saved_report = report_dir / "AIreport" / "report.md"
            run_result = {
                "analysis_id": analysis_id,
                "status": finished_job["status"],
                "stage": finished_job["stage"],
                "completed_rounds": finished_job["completed_rounds"],
                "requested_question_count": finished_job["requested_question_count"],
                "generate_questions": finished_job["generate_questions"],
                "result": finished_job["result"],
                "error": finished_job["error"],
                "traceback": error_traceback,
                "report_path": str(saved_report) if saved_report.is_file() else None,
                "finished_at": datetime.now(timezone.utc).isoformat(),
            }
            try:
                run_result["token_usage"] = summarize_token_usage(report_dir / "events.jsonl")
            except (OSError, ValueError) as exc:
                logger.exception("Failed to summarize analysis token usage: {}", analysis_id)
                run_result["token_usage"] = None
                run_result["token_usage_error"] = str(exc)
            try:
                temporary = report_dir / ".result.json.tmp"
                temporary.write_text(
                    json.dumps(run_result, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8",
                )
                temporary.replace(report_dir / "result.json")
            except OSError:
                logger.exception("Failed to save analysis run result: {}", analysis_id)


def register_agent_analysis_routes(app, args) -> None:
    @app.post("/Agent/analysis", status_code=202)
    async def start_agent_analysis(
        request: AgentAnalysisRequest,
        current_user: dict = Depends(get_current_user),
    ):
        user_id = str(current_user.get("uuid") or "").strip()
        repository_url = request.url.strip()
        if not user_id:
            raise HTTPException(status_code=401, detail="用户身份信息无效")
        if not repository_url:
            raise HTTPException(status_code=422, detail="url 不能为空")
        try:
            GitRepositoryTool("analysis_url_validator")._resolve_repository_url(repository_url)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        exam_id = request.exam_id.strip()
        course_id = request.course_id.strip()
        if not exam_id or not course_id:
            raise HTTPException(status_code=422, detail="exam_id 和 course_id 不能为空")
        session = await get_exam_session_by_exam_id(exam_id)
        if (
            not session
            or str(session.get("user_id") or "") != user_id
            or str(session.get("course_id") or "") != course_id
        ):
            raise HTTPException(status_code=404, detail="当前用户的考试会话不存在")
        if session.get("exam_completed"):
            raise HTTPException(status_code=409, detail="考试已完成，不能重新解析仓库")
        if not session.get("need_code_repository"):
            raise HTTPException(status_code=422, detail="该考试未启用代码仓库")
        analysis_id = str(uuid.uuid4())
        now = time.time()
        job = {
            "analysis_id": analysis_id,
            "user_id": user_id,
            "course_id": str(session["course_id"]),
            "exam_id": str(session["exam_id"]),
            "exam_item_id": str(session["exam_item_id"]),
            "exam_type": str(session.get("exam_type") or "A").upper(),
            "url": repository_url,
            "generate_questions": request.generate_questions,
            "status": "queued",
            "stage": "queued",
            "current_round": None,
            "completed_rounds": 0,
            "requested_question_count": None,
            "current_tool": None,
            "current_tool_reason": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": now,
            "result": None,
            "error": None,
        }
        with _JOBS_LOCK:
            _prune_jobs(now)
            if job["exam_id"] in _RESTARTING_EXAMS:
                raise HTTPException(status_code=409, detail="考试正在重置，请稍后重试")
            pending = [item for item in _JOBS.values() if item["status"] in {"queued", "running"}]
            if any(item["exam_id"] == job["exam_id"] for item in pending):
                raise HTTPException(status_code=409, detail="该考试已有正在进行的分析")
            if len(pending) >= _MAX_PENDING_JOBS:
                raise HTTPException(status_code=503, detail="分析任务已满，请稍后重试")
            _JOBS[analysis_id] = job
        try:
            _ANALYSIS_EXECUTOR.submit(_run_job, analysis_id)
        except RuntimeError as exc:
            with _JOBS_LOCK:
                _JOBS.pop(analysis_id, None)
            raise HTTPException(status_code=503, detail="分析线程暂不可用") from exc
        return {
            "analysis_id": analysis_id,
            "status": "queued",
            "generate_questions": request.generate_questions,
        }

    @app.get("/Agent/analysis/{analysis_id}")
    async def get_agent_analysis(
        analysis_id: str,
        current_user: dict = Depends(get_current_user),
    ):
        user_id = str(current_user.get("uuid") or "").strip()
        with _JOBS_LOCK:
            job = _JOBS.get(analysis_id)
            if job is None or job["user_id"] != user_id:
                raise HTTPException(status_code=404, detail="分析任务不存在")
            snapshot = copy.deepcopy(job)
        snapshot.pop("user_id", None)
        snapshot.pop("url", None)
        return snapshot


    @app.get("/Agent/analysis/exams/{exam_id}/progress")
    async def get_agent_analysis_progress(
        exam_id: str,
        course_id: str,
        current_user: dict = Depends(get_current_user),
    ):
        user_id = str(current_user.get("uuid") or "").strip()
        with _JOBS_LOCK:
            matching_jobs = (
                job for job in _JOBS.values()
                if job["user_id"] == user_id
                and job["course_id"] == course_id
                and job["exam_id"] == exam_id
            )
            job = max(matching_jobs, key=lambda item: item["created_at"], default=None)
            progress = (
                {
                    "exam_id": exam_id,
                    "course_id": course_id,
                    "status": job["status"],
                    "stage": job["stage"],
                    "current_round": job["current_round"],
                    "completed_rounds": job["completed_rounds"],
                    "requested_question_count": job.get("requested_question_count"),
                    "generate_questions": job["generate_questions"],
                    "current_tool": job["current_tool"],
                    "current_tool_reason": job.get("current_tool_reason"),
                    "updated_at": job["updated_at"],
                    "error": job["error"],
                }
                if job is not None else None
            )
            result = copy.deepcopy(job.get("result")) if job is not None else None
        document = await get_analysis_document_metadata(user_id, course_id, exam_id)
        if progress is None:
            if document is None:
                raise HTTPException(status_code=404, detail="分析任务和解析文档均不存在")
            progress = {
                "exam_id": exam_id,
                "course_id": course_id,
                "status": "completed",
                "stage": "completed",
                "current_round": None,
                "completed_rounds": None,
                "requested_question_count": None,
                "generate_questions": None,
                "current_tool": None,
                "current_tool_reason": None,
                "updated_at": document["updated_at"],
                "error": None,
            }
        progress["title"] = document["title"] if document is not None else None
        progress["saved_question_count"] = result.get("saved_question_count") if isinstance(result, dict) else None
        progress["question_generation_status"] = result.get("question_generation_status") if isinstance(result, dict) else None
        return progress

    @app.get("/Agent/analysis/exams/{exam_id}/document")
    async def get_agent_analysis_document(
        exam_id: str,
        course_id: str,
        current_user: dict = Depends(get_current_user),
    ):
        user_id = str(current_user.get("uuid") or "").strip()
        document = await get_analysis_document(user_id, course_id, exam_id)
        if document is None:
            raise HTTPException(status_code=404, detail="解析文档不存在")
        document.pop("user_id")
        return document

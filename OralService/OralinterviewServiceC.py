import asyncio
from copy import deepcopy
from html import escape
from typing import Any, Dict, Mapping, Optional

from loguru import logger
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InputTransportMessageFrame,
    LLMTextFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
    TTSSpeakFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pathlib import Path

from AIOralExamSystem.Exam.Examdata import (
    get_exam_judge_config_by_exam_id,
    get_exam_session_by_exam_id,
    get_exam_item_by_id,
    list_ai_preset_questions_by_exam_item_and_user,
)
from AIOralExamSystem.Exam.QAmanager import QAmanager
from AIOralExamSystem.Graph.ExamC import ExamCFlow
from AIOralExamSystem.message.session import ExamMessageSession
from AIOralExamSystem.Exam.CFinalReview import CFinalReviewService
from AIOralExamSystem.Exam.Examdata.final_review_repository import get_final_review
from AIOralExamSystem.Exam.Examdata.c_score_repository import initialize_c_score_limits
from OralService.CAnswerBoundaryProcessor import CAnswerEventFrame
from AIOralExamSystem.Exam.exam_runtime import LocalExamArchive

class InterviewServiceC(FrameProcessor):
    """Run the C-mode exam session and publish its output."""

    MODE = "C"

    SENTENCE_END_MARKS = ("。", ".")

    def __init__(
        self,
        exam_id: Optional[str] = None,
        startup_error: Optional[Dict[str, object]] = None,
    ):
        super().__init__()
        self.mode = self.MODE
        self.exam_id = str(exam_id or "").strip()
        self.startup_error = startup_error
        self.exam_graph_init_lock = asyncio.Lock()
        self.exam_graph: Optional[ExamMessageSession] = None
        self.exam_output_task: Optional[asyncio.Task] = None
        self.followup_poll_task: Optional[asyncio.Task] = None
        self.current_question_id = ""
        self.startup_failed = False
        self.final_review_service = None
        self.pending_final_review = None
        self.final_review_ready = False
        self.final_review_task: Optional[asyncio.Task] = None
        self.terminal_sent = False
        self.exam_user_id = ""
        self.archive = LocalExamArchive(self.exam_id, self.mode)
        self.close_callback = None
        self.finish_callback = None
        self.closing = False
        self.cancel_reason = None
        self.cancel_detail = ""
        self.cancel_ack = asyncio.Event()
        self.cancel_event_id = None
        self.cancel_ack_timeout = 1.0
        self.answer_boundary = None
        self.stt_service = None
        self.tts_processor = None
        self.deferred_terminal = None
        self.final_review_result = None
        self.persistence_tasks = set()
        self._cleanup_lock = asyncio.Lock()
        self._cancel_snapshot = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame):
            if self.startup_error:
                await self.push_frame(frame, direction)
                self.startup_failed = True
                message = str(
                    self.startup_error.get("message")
                    or "考试启动失败，请联系老师或稍后重试。"
                )
                await self.push_exam_event(
                    {
                        "type": "error",
                        "error": str(self.startup_error.get("code") or "EXAM_STARTUP_ERROR"),
                        "detail": message,
                    }
                )
                await self.push_frame(LLMTextFrame(escape(message)), FrameDirection.DOWNSTREAM)
                await self.push_frame(EndFrame(), FrameDirection.DOWNSTREAM)
                return
            await self.ensure_exam_graph()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, InputTransportMessageFrame):
            handled = await self.handle_input_message(frame)
            if handled:
                return

        if isinstance(frame, CAnswerEventFrame):
            await self.handle_answer_event(frame)
            return

        if isinstance(frame, EndFrame):
            await self.close_exam_graph()

        await self.push_frame(frame, direction)

    async def handle_input_message(self, frame: InputTransportMessageFrame) -> bool:
        message = frame.message or {}
        event_type = str(message.get("type") or message.get("message") or "").strip()
        if event_type == "cancelled_ack":
            data = message.get("data") if isinstance(message.get("data"), Mapping) else message
            if (self.cancel_event_id and data.get("event_id") == self.cancel_event_id
                    and data.get("exam_id") == self.exam_id):
                self.cancel_ack.set()
            return True
        if self.closing:
            return True
        if event_type == "finish":
            await self.ensure_exam_graph()
            if self.exam_graph is not None:
                await self.exam_graph.handle_message({"type": "finish"})
            return True
        if self.pending_final_review is not None:
            return True
        return False

    async def handle_answer_event(self, frame: CAnswerEventFrame) -> None:
        if self.closing or self.startup_failed or self.pending_final_review is not None or self.final_review_ready:
            return
        if frame.kind == "error":
            await self.push_exam_event({
                "type": "error", "error": frame.error, "question_id": frame.question_id,
            })
            return
        if self.exam_graph is None or self.exam_graph.closed:
            return
        if not frame.question_id or frame.question_id != self.current_question_id:
            return
        if frame.kind in {"answer_chunk", "answer_end"}:
            await self.exam_graph.handle_message({
                "type": frame.kind,
                "question_id": frame.question_id,
                "text": frame.text,
                "reason": frame.reason,
                "answer_duration_seconds": frame.answer_duration_seconds,
            })
        elif frame.kind == "confirmation_required":
            await self.push_exam_event({
                "type": "answer_finish_confirmation_required",
                "question_id": frame.question_id,
                "idle_timeout_secs": frame.idle_timeout_secs,
                "message": "你是否已经回答完毕？",
            })

    async def send_answer_control(self, kind: str, question_id: str = "") -> None:
        ack = asyncio.get_running_loop().create_future()
        await self.push_frame(
            CAnswerEventFrame(kind=kind, question_id=question_id, ack=ack),
            FrameDirection.UPSTREAM,
        )
        await asyncio.wait_for(ack, timeout=10.0)

    async def ensure_exam_graph(self) -> None:
        async with self.exam_graph_init_lock:
            if self.exam_graph is not None or self.startup_failed or self.final_review_ready:
                return
            try:
                if not self.exam_id:
                    raise RuntimeError("EXAM_ID_REQUIRED")
                exam_session = await get_exam_session_by_exam_id(self.exam_id)
                if not exam_session:
                    raise RuntimeError("EXAM_SESSION_NOT_FOUND")
                course_id = str(exam_session.get("course_id") or "").strip()
                exam_item_id = str(exam_session.get("exam_item_id") or "").strip()
                user_id = str(exam_session.get("user_id") or "").strip()
                if not course_id or not exam_item_id or not user_id:
                    raise RuntimeError("EXAM_SESSION_CONTEXT_INCOMPLETE")
                self.exam_user_id = user_id
                saved_review = await get_final_review(self.exam_id)
                if saved_review is not None:
                    self.final_review_ready = True
                    await self.push_exam_event({"type": "final_review_ready", "exam_id": self.exam_id})
                    terminal = "finished" if saved_review["review"].get("status") == "finished" else "closed"
                    await self.handle_exam_event({"type": terminal, "exam_id": self.exam_id})
                    return
                flow, self.final_review_service = await self.build_exam_flow(
                    course_id, exam_item_id, user_id
                )
                flow.failure_callback = self.on_flow_failure
                flow.record_event = self.archive.record
                self.exam_graph = ExamMessageSession(
                    flow=flow, exam_id=self.exam_id, observer=self.archive.record,
                )
                await self.exam_graph.start()
                self.exam_output_task = asyncio.create_task(self.consume_exam_output())
                await self.exam_graph.handle_message({"type": "start"})
            except Exception as exc:
                self.startup_failed = True
                logger.error(f"{self.mode}-mode interview startup failed")
                await self.push_exam_event(
                    {
                        "type": "error",
                        "error": f"{self.mode}_MODE_STARTUP_FAILED",
                        "detail": str(exc),
                    }
                )
                message = f"{self.mode}模式口试启动失败，请联系老师或稍后重试。"
                await self.speak_exam_text(message)
                await self.push_frame(EndFrame(), FrameDirection.DOWNSTREAM)

    async def build_exam_flow(
        self, course_id: str, exam_item_id: str, user_id: str,
    ):
        root_questions = await list_ai_preset_questions_by_exam_item_and_user(
            course_id, exam_item_id, user_id,
        )
        exam_item = await get_exam_item_by_id(exam_item_id)
        max_probe_turns = await initialize_c_score_limits(
            self.exam_id, user_id, int(exam_item.get("c_max_probe_turns") or 2),
            len(root_questions),
        )
        judge_config = await get_exam_judge_config_by_exam_id(self.exam_id)
        model_settings = self.extract_model_settings(judge_config)
        if not model_settings.get("model_name"):
            raise RuntimeError("C_MODE_MODEL_CONFIG_REQUIRED")
        manager = QAmanager(root_questions, exam_id=self.exam_id)
        flow = ExamCFlow(
            manager, model_settings=model_settings, exam_id=self.exam_id,
            user_id=user_id, exam_item_id=exam_item_id,
            max_probe_turns=max_probe_turns,
        )
        review_service = CFinalReviewService(
            model_settings, mode="C", qa_manager=manager,
        )
        return flow, review_service

    async def consume_exam_output(self) -> None:
        try:
            while self.exam_graph is not None and not self.closing:
                event = await self.exam_graph.output_queue.get()
                await self.handle_exam_event(dict(event or {}))
                if self.terminal_sent or self.closing:
                    return
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.exception("Exam output consumer failed")
            self.request_cancel("QUESTION_OUTPUT_FAILED", str(exc))

    async def handle_exam_event(self, event: Dict[str, Any]) -> None:
        if self.closing:
            return
        event_type = self._event_type(event)
        if event_type in {"followup_generation_error", "question_evaluation_error"}:
            self.on_flow_failure(event)
            return
        if event_type in {"finished", "closed"} and self.pending_final_review is not None:
            self.deferred_terminal = dict(event)
            return
        if event_type == "final_review":
            await self.publish_final_review(event)
            return
        if event_type in {"finished", "closed"}:
            if self.terminal_sent:
                return
            self.terminal_sent = True
            await self.send_answer_control("stop")
        if event_type in {"question", "generated_question_ready"}:
            question = event.get("question") if isinstance(event.get("question"), Mapping) else {}
            self.current_question_id = str(question.get("question_id") or "")
            await self.send_answer_control("question_start", self.current_question_id)
        await self.push_exam_event(event)
        if event_type == "question":
            await self.speak_question(question)
            return
        if event_type == "generated_question_ready":
            self._cancel(self.followup_poll_task)
            self.followup_poll_task = None
            await self.speak_question(question)
            return
        if event_type in {"followup_generation_started", "followup_generation_pending"}:
            self.start_followup_polling()
            return
        if event_type in {"question_probe_completed", "closed", "finished"}:
            self._cancel(self.followup_poll_task)
            self.followup_poll_task = None
        if event_type in {"closed", "finished"}:
            if self.finish_callback is not None:
                await self.finish_callback()
            else:
                await self.push_frame(EndFrame(), FrameDirection.DOWNSTREAM)
            if self.exam_output_task is not asyncio.current_task():
                self._cancel(self.exam_output_task)

    async def publish_final_review(self, event):
        if self.final_review_ready:
            return
        if self.final_review_task is not None and not self.final_review_task.done():
            return
        self.pending_final_review = deepcopy(event)
        # Preserve answer buffers until the archive has captured them.
        if self.answer_boundary is not None:
            self.answer_boundary.active = False
            self.answer_boundary.cancel_answer_idle_timer()
        if self.stt_service is not None:
            self.stt_service.accepting_audio = False
        await self.persist_local_snapshot()
        self._cancel(self.followup_poll_task)
        self.followup_poll_task = None
        self.final_review_task = asyncio.create_task(
            self.generate_final_review_background(dict(event or {}))
        )
        self.final_review_task.add_done_callback(self.final_review_task_done)

    async def generate_final_review_background(self, event):
        try:
            review = event["review"]
            if self.final_review_service is None:
                raise RuntimeError("FINAL_REVIEW_SERVICE_NOT_CONFIGURED")
            self.final_review_result = await self.final_review_service.generate(
                self.exam_id,
                review,
            )
        except Exception as exc:
            logger.exception("Exam final review generation failed")
            self.request_cancel("FINAL_REVIEW_FAILED", str(exc))
            return
        if self.closing:
            return
        await self.persist_local_snapshot()
        try:
            await self.persist_final_review()
        except Exception as exc:
            self.request_cancel("QUESTION_OUTPUT_FAILED", str(exc))
            return
        self.pending_final_review = None
        terminal = self.deferred_terminal or {
            "type": "finished" if review.get("status") == "finished" else "closed",
            "exam_id": self.exam_id, "exam_completed": review.get("status") == "finished",
        }
        try:
            await self.handle_exam_event(terminal)
        except Exception as exc:
            self.request_cancel("QUESTION_OUTPUT_FAILED", str(exc))

    async def persist_final_review(self):
        """Persistence errors remain retryable and never cancel an exam."""
        try:
            await self.final_review_service.persist(self.exam_id, self.exam_user_id)
        except Exception as exc:
            self.archive.record("save_error", {"target": "final_review", "error": str(exc)})
            await self.persist_local_snapshot()
            task = asyncio.create_task(self.retry_final_review_save())
            self.persistence_tasks.add(task)
            task.add_done_callback(self.persistence_tasks.discard)
            return
        self.final_review_ready = True
        await self.push_exam_event({"type": "final_review_ready", "exam_id": self.exam_id})

    async def retry_final_review_save(self):
        for delay in (1, 3):
            await asyncio.sleep(delay)
            try:
                await self.final_review_service.persist(self.exam_id, self.exam_user_id)
                self.final_review_ready = True
                return
            except Exception as exc:
                self.archive.record("save_error", {"target": "final_review", "error": str(exc)})
        await self.persist_local_snapshot()

    def final_review_task_done(self, task):
        if not task.cancelled() and task.exception() is not None:
            self.request_cancel("QUESTION_OUTPUT_FAILED" if self.final_review_result is not None
                                else "FINAL_REVIEW_FAILED", str(task.exception()))
        if self.final_review_task is task:
            self.final_review_task = None

    def start_followup_polling(self) -> None:
        if self.followup_poll_task and not self.followup_poll_task.done():
            return
        self.followup_poll_task = asyncio.create_task(self.poll_generated_question())

    async def poll_generated_question(self) -> None:
        try:
            while self.exam_graph is not None and not self.exam_graph.closed:
                await asyncio.sleep(0.5)
                await self.exam_graph.handle_message({"type": "poll_generated_question"})
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.exception("Exam generated-question polling failed")
            self.request_cancel("FOLLOWUP_GENERATION_FAILED", str(exc))

    def on_flow_failure(self, event):
        self.archive.record("failure", event)
        reason = ("FOLLOWUP_GENERATION_FAILED" if event.get("type") == "followup_generation_error"
                  else "QUESTION_EVALUATION_FAILED")
        self.request_cancel(reason, str(event.get("error") or reason))

    def request_cancel(self, reason, detail=""):
        if self.closing:
            return
        self.closing = True
        self.cancel_reason = reason
        self.cancel_detail = detail
        if self.close_callback is not None:
            self.close_callback(reason, detail)
        else:
            logger.error("Exam close callback is not bound: {}", self.exam_id)

    def local_snapshot(self):
        if self._cancel_snapshot is not None:
            return deepcopy(self._cancel_snapshot)
        session = self.exam_graph
        if session is None and self.archive.last_snapshot is not None:
            snapshot = deepcopy(self.archive.last_snapshot)
            snapshot.update({"final_review": deepcopy(self.final_review_result),
                             "status": "closed" if self.closing else
                                       "finished" if self.terminal_sent else snapshot.get("status")})
            return snapshot
        flow = session.flow if session is not None else None
        manager = getattr(flow, "qa_manager", None)
        answers = getattr(manager, "_answers_by_id", {})
        boundary = self.answer_boundary
        stt = getattr(self.stt_service, "streaming_stt", None)
        transcriptions = []
        for task in getattr(stt, "pending_transcriptions", []):
            if task.done() and not task.cancelled():
                transcriptions.append({"error": str(task.exception())} if task.exception() is not None
                                      else {"result": task.result()})
        return {
            "status": "closed" if self.closing else "finalizing" if self.pending_final_review else
                      "finished" if self.terminal_sent else "running",
            "reason": self.cancel_reason, "detail": self.cancel_detail,
            "user_id": self.exam_user_id, "current_question_id": self.current_question_id,
            "flow": deepcopy(flow.state) if flow is not None else None,
            "questions": deepcopy(getattr(manager, "_questions_by_id", {})),
            "answers": {key: answer.snapshot() for key, answer in answers.items()},
            "judgement_history": deepcopy(getattr(flow, "judgement_history", [])),
            "record": deepcopy(getattr(flow, "exam_record", {})) if isinstance(
                getattr(flow, "exam_record", None), dict) else
                flow.exam_record.snapshot() if flow is not None else None,
            "answer_buffer": {key: deepcopy(getattr(boundary, key, None)) for key in (
                "current_question_id", "answer_buffer", "answer_full_text", "answer_finished",
                "has_answer_text", "answer_sources", "question_started_at", "answer_started_at")},
            "transcripts": deepcopy(getattr(self.stt_service, "history", [])),
            "pending_transcription_results": transcriptions,
            "pending_final_review": deepcopy(self.pending_final_review),
            "final_review": deepcopy(self.final_review_result),
            "final_review_response": deepcopy(getattr(self.final_review_service, "last_response", None)),
        }

    async def persist_local_snapshot(self):
        try:
            snapshot = self.local_snapshot()
            return await asyncio.to_thread(self.archive.save, snapshot)
        except Exception:
            logger.exception("Exam snapshot could not be saved; exam control is unchanged")
            return False

    async def prepare_cancel(self, reason, detail=""):
        self.closing = True
        self.cancel_reason = reason
        self.cancel_detail = detail
        if self.stt_service is not None:
            self.stt_service.accepting_audio = False
        if self.answer_boundary is not None:
            self.answer_boundary.active = False
            self.answer_boundary.cancel_answer_idle_timer()
        # Stop mutations while retaining the flow and its unsent answer buffers.
        if self.exam_graph is not None:
            await self.exam_graph.aclose()
            flow = self.exam_graph.flow
            flow.exam_state.status = "closed"
            if isinstance(flow.exam_record, dict):
                flow.exam_record.update({"status": "closed", "close_reason": reason})
                flow._save_exam_record()
            else:
                flow.exam_record.status = "closed"
                flow.exam_record.save()
        await self.stop_background_tasks()
        if self.tts_processor is not None:
            await self.tts_processor.freeze_for_cancel()
        self.archive.record("cancelled", {"reason": reason, "detail": detail})
        snapshot_complete = True
        try:
            self._cancel_snapshot = self.local_snapshot()
        except Exception as exc:
            snapshot_complete = False
            self.archive.record("save_error", {"target": "snapshot", "error": str(exc)})
            self._cancel_snapshot = {
                "status": "closed", "reason": reason, "detail": detail, "snapshot_error": str(exc),
                "previous_state": deepcopy(self.archive.last_snapshot),
                "answer_buffer": getattr(self.answer_boundary, "answer_buffer", ""),
                "answer_full_text": getattr(self.answer_boundary, "answer_full_text", ""),
            }
        saved = await self.persist_local_snapshot()
        saved = saved and snapshot_complete
        self.cancel_event_id = self.archive.attempt_id
        messages = {
            "FOLLOWUP_GENERATION_FAILED": "追问生成失败，考试已取消。",
            "QUESTION_OUTPUT_FAILED": "题目输出异常，考试已取消。",
            "QUESTION_EVALUATION_FAILED": "单题评价失败，考试已取消。",
            "FINAL_REVIEW_FAILED": "总评生成失败，考试已取消。",
            "USER_CANCELLED": "考试已取消。",
        }
        event = {"type": "cancelled", "exam_id": self.exam_id, "event_id": self.cancel_event_id,
                 "reason": reason, "message": messages.get(reason, "考试已取消。"),
                 "exam_completed": False, "record_saved": saved}
        self.archive.record("output", event)
        try:
            await asyncio.wait_for(self.push_frame(
                OutputTransportMessageUrgentFrame(message={
                    "type": "c-exam-event", "mode": self.mode, "data": event,
                }), FrameDirection.DOWNSTREAM), timeout=self.cancel_ack_timeout)
            await asyncio.wait_for(self.cancel_ack.wait(), timeout=self.cancel_ack_timeout)
        except Exception:
            logger.warning("Exam cancellation delivery was not acknowledged: {}", self.exam_id)

    async def stop_background_tasks(self):
        flow = self.exam_graph.flow if self.exam_graph is not None else None
        tasks = [self.followup_poll_task, self.exam_output_task, self.final_review_task,
                 *getattr(flow, "pending_question_tasks", {}).values()]
        if self.stt_service is not None:
            tasks.extend(self.stt_service.streaming_stt.pending_transcriptions)
        pending = [task for task in tasks if task is not None and task is not asyncio.current_task()]
        for task in pending:
            self._cancel(task)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def cleanup_after_cancel(self):
        async with self._cleanup_lock:
            await self.stop_background_tasks()
            if self.exam_graph is not None:
                await self.exam_graph.aclose()
            if self.answer_boundary is not None:
                await self.answer_boundary.stop()

    async def push_exam_event(self, event: Mapping[str, Any]) -> None:
        if self.mode == "C":
            event_type = self._event_type(event)
            if event_type == "answer_received":
                return
            if event_type == "judgement_error":
                logger.warning(
                    "C 模式回答修正失败，前端不会收到 userSpeakByAI: question_id={}, error={}",
                    event.get("question_id"), event.get("error") or "JUDGING_FAILED",
                )
                return
            if event_type == "judgement_update":
                result = event.get("result") or {}
                text = str(result.get("fixed_text") or result.get("corrected_text") or "").strip()
                if text:
                    await self.push_frame(
                        OutputTransportMessageFrame(message={"type": "userSpeakByAI", "text": text}),
                        FrameDirection.DOWNSTREAM,
                    )
                    logger.debug(
                        "C 模式修正文字已提交传输: question_id={}, chars={}",
                        event.get("question_id"), len(text),
                    )
                else:
                    logger.warning(
                        "C 模式回答修正结果没有文字，未发送 userSpeakByAI: question_id={}",
                        event.get("question_id"),
                    )
                return
        event = self.public_exam_event(event)
        if event is None:
            return
        await self.push_frame(
            OutputTransportMessageFrame(
                message={"type": "c-exam-event", "mode": self.mode, "data": dict(event or {})}
            ),
            FrameDirection.DOWNSTREAM,
        )

    @staticmethod
    def public_exam_event(event):
        event_type = str(event.get("type") or "")
        if event_type in {"final_review", "judgement_update", "judgement_error", "probe_score_update",
                          "followup_prefetch_started", "followup_generation_started"}:
            return None
        fields = {
            "question": ("type", "question"),
            "generated_question_ready": ("type", "question", "source_question_id"),
            "root_question_completed": ("type", "root_question_id", "question_id"),
            "question_probe_completed": ("type", "question_id"),
            "final_review_ready": ("type", "exam_id"),
            "final_review_error": ("type", "exam_id", "error", "retryable"),
            "finished": ("type", "exam_completed", "exam_id"),
            "closed": ("type", "exam_completed", "exam_id"),
        }
        private_fields = {"result", "judgement", "probe_score", "probe_score_history", "score_delta",
                          "selection_reason", "followup_kind", "generation_focus",
                          "answer_signals", "exam_record_path", "html", "review"}
        public = {key: event[key] for key in fields.get(event_type, event.keys())
                  if key in event and key not in private_fields}
        if isinstance(public.get("question"), Mapping):
            public["question"] = {key: value for key, value in public["question"].items() if key in {
                "question_id", "root_question_id", "parent_question_id", "content", "question_content",
                "question_blocks", "code_fragments", "chain_depth", "root_index",
                "question_dimension", "score",
            }}
            if public["question"].get("parent_question_id"):
                public["question"].pop("question_dimension", None)
                public["question"].pop("score", None)
        return public

    async def speak_exam_text(self, text: str) -> None:
        text = str(text or "").strip()
        if not text:
            return
        await self.push_frame(LLMTextFrame(escape(text)), FrameDirection.DOWNSTREAM)
        await self.push_frame(TTSSpeakFrame(text), FrameDirection.DOWNSTREAM)

    async def speak_question(self, question: Mapping[str, Any]) -> None:
        speech_content = self.render_question_speech(question)
        if speech_content:
            await self.push_frame(TTSSpeakFrame(speech_content), FrameDirection.DOWNSTREAM)
        logger.info("开始流式输出")
        try:
            await self.stream_question_display(question)
        finally:
            logger.info("结束流式输出")

    async def stream_question_display(self, question: Mapping[str, Any]) -> None:
        content = self.get_question_content(question)
        code_fragments = self.get_question_code_fragments(question)
        question_blocks = self.get_question_blocks(question) or [
            {"type": "text", "content": content}
        ]
        fragments = {
            str(fragment.get("id", "")): fragment
            for fragment in code_fragments
            if isinstance(fragment, dict) and fragment.get("id") is not None
        }
        sent_any = False
        for block in question_blocks:
            if not isinstance(block, dict):
                continue
            block_type = str(block.get("type", "")).strip()
            if block_type == "text":
                block_content = str(block.get("content", "")).strip()
                if not block_content:
                    continue
                await self.push_question_display_separator(sent_any)
                await self.stream_question_text_block(block_content)
                sent_any = True
                continue
            if block_type == "code":
                fragment = fragments.get(str(block.get("fragment_id", "")))
                if not fragment:
                    continue
                await self.push_question_display_separator(sent_any)
                await self.push_frame(
                    LLMTextFrame(self.render_code_fragment_html(fragment)),
                    FrameDirection.DOWNSTREAM,
                )
                sent_any = True

        if not sent_any and content:
            await self.stream_question_text_block(content)

    async def stream_question_text_block(self, text: str) -> None:
        await self.push_frame(LLMTextFrame("<p>"), FrameDirection.DOWNSTREAM)
        for chunk in self.iter_question_display_chunks(text):
            await self.push_frame(LLMTextFrame(escape(chunk)), FrameDirection.DOWNSTREAM)
            await self.sleep_question_display(chunk)
        await self.push_frame(LLMTextFrame("</p>"), FrameDirection.DOWNSTREAM)

    async def push_question_display_separator(self, sent_any: bool) -> None:
        if sent_any:
            await self.push_frame(LLMTextFrame("\n"), FrameDirection.DOWNSTREAM)

    async def sleep_question_display(self, text: str) -> None:
        visible_chars = len(str(text or "").strip())
        if visible_chars <= 0:
            return
        await asyncio.sleep(visible_chars / 20.0)

    @staticmethod
    def iter_question_display_chunks(text: str):
        chunk_chars = 4
        text = str(text or "")
        for index in range(0, len(text), chunk_chars):
            yield text[index : index + chunk_chars]

    def render_question_html(self, question) -> str:
        content = self.get_question_content(question)
        code_fragments = self.get_question_code_fragments(question)
        question_blocks = self.get_question_blocks(question) or [
            {"type": "text", "content": content}
        ]
        fragments = {
            str(fragment.get("id", "")): fragment
            for fragment in code_fragments
            if isinstance(fragment, dict) and fragment.get("id") is not None
        }
        parts = []
        for block in question_blocks:
            if not isinstance(block, dict):
                continue
            block_type = str(block.get("type", "")).strip()
            if block_type == "text":
                block_content = str(block.get("content", "")).strip()
                if block_content:
                    parts.append(f"<p>{escape(block_content)}</p>")
            elif block_type == "code":
                fragment = fragments.get(str(block.get("fragment_id", "")))
                if fragment:
                    parts.append(self.render_code_fragment_html(fragment))

        if not parts and content:
            parts.append(f"<p>{escape(content)}</p>")
        return "\n".join(parts)

    def render_question_speech(self, question) -> str:
        content = self.get_question_content(question)
        question_blocks = self.get_question_blocks(question) or [
            {"type": "text", "content": content}
        ]
        texts = []
        for block in question_blocks:
            if not isinstance(block, dict):
                continue
            if str(block.get("type", "")).strip() != "text":
                continue
            block_content = str(block.get("content", "")).strip()
            if block_content:
                texts.append(block_content)
        if not texts and content:
            texts.append(content)
        return "\n".join(texts)

    def render_code_fragment_html(self, fragment: Dict[str, object]) -> str:
        relative_path = str(fragment.get("relative_path", "")).strip()
        start_line = fragment.get("start_line", "")
        end_line = fragment.get("end_line", "")
        language = str(fragment.get("language") or self.guess_language(relative_path) or "text")
        source = self.format_fragment_source(relative_path, start_line, end_line)
        title = str(fragment.get("title") or source or relative_path or "code")
        code = self.get_fragment_code(fragment)
        language_attr = escape(language, quote=True)
        source_attr = escape(source, quote=True)
        return (
            f'<figure class="code-fragment" data-language="{language_attr}" '
            f'data-source="{source_attr}">'
            f"<figcaption>{escape(title)}</figcaption>"
            f'<pre><code class="language-{language_attr}">{escape(code)}</code></pre>'
            f"</figure>"
        )

    @staticmethod
    def get_question_content(question) -> str:
        if isinstance(question, dict):
            return str(
                question.get("question_content")
                or question.get("content")
                or question.get("question")
                or ""
            )
        return str(
            getattr(question, "content", None)
            or getattr(question, "question_content", None)
            or question
            or ""
        )

    @staticmethod
    def get_question_blocks(question) -> list[Dict[str, object]]:
        if isinstance(question, dict):
            blocks = question.get("question_blocks") or []
        else:
            blocks = getattr(question, "question_blocks", []) or []
        return blocks if isinstance(blocks, list) else []

    @staticmethod
    def get_question_code_fragments(question) -> list[Dict[str, object]]:
        if isinstance(question, dict):
            fragments = question.get("code_fragments") or []
        else:
            fragments = getattr(question, "code_fragments", []) or []
        return fragments if isinstance(fragments, list) else []

    @staticmethod
    def get_fragment_code(fragment: Dict[str, object]) -> str:
        return str(
            fragment.get("code")
            or fragment.get("content")
            or fragment.get("text")
            or ""
        )

    @staticmethod
    def format_fragment_source(relative_path: str, start_line, end_line) -> str:
        source = str(relative_path or "").strip()
        start = str(start_line or "").strip()
        end = str(end_line or "").strip()
        if start and end:
            return f"{source}:{start}-{end}" if source else f"{start}-{end}"
        if start:
            return f"{source}:{start}" if source else start
        return source

    @staticmethod
    def guess_language(relative_path: str) -> str:
        suffix = Path(str(relative_path or "")).suffix.lower().lstrip(".")
        return {
            "py": "python",
            "js": "javascript",
            "ts": "typescript",
            "tsx": "tsx",
            "jsx": "jsx",
            "java": "java",
            "cpp": "cpp",
            "cc": "cpp",
            "cxx": "cpp",
            "c": "c",
            "h": "c",
            "hpp": "cpp",
            "rs": "rust",
            "go": "go",
            "php": "php",
            "rb": "ruby",
            "cs": "csharp",
            "sql": "sql",
            "json": "json",
            "md": "markdown",
            "yaml": "yaml",
            "yml": "yaml",
            "html": "html",
            "css": "css",
        }.get(suffix, suffix or "text")

    async def close_exam_graph(self) -> None:
        await self.persist_local_snapshot()
        await self.send_answer_control("stop")
        self._cancel(self.followup_poll_task)
        self.followup_poll_task = None
        session = self.exam_graph
        if session is not None:
            try:
                if not session.closed:
                    await session.handle_message({"type": "stop"})
                    await asyncio.sleep(0)
                await session.aclose()
            except Exception:
                logger.error("C-mode session close failed")
        self._cancel(self.exam_output_task)
        self.exam_output_task = None
        self.exam_graph = None

    @staticmethod
    def extract_model_settings(judge_config: Any) -> Dict[str, Any]:
        return InterviewServiceC.extract_role_model_settings(
            judge_config, "report_judger",
        )

    @staticmethod
    def extract_role_model_settings(judge_config: Any, role: str) -> Dict[str, Any]:
        if not isinstance(judge_config, Mapping):
            return {}
        agent_config = judge_config.get(role)
        if isinstance(agent_config, Mapping):
            runtime = agent_config.get("runtime_model_settings")
            if isinstance(runtime, Mapping) and runtime.get("model_name"):
                return dict(runtime)
        return {}

    @classmethod
    def last_sentence_end_index(cls, text: str) -> int:
        return max((str(text or "").rfind(mark) for mark in cls.SENTENCE_END_MARKS), default=-1)

    @staticmethod
    def _question_text(question: Mapping[str, Any]) -> str:
        for key in ("content", "question_content", "question", "text"):
            value = question.get(key) if isinstance(question, Mapping) else None
            if isinstance(value, list):
                text = "\n".join(str(item) for item in value).strip()
                if text:
                    return text
            if value:
                return str(value).strip()
        return ""

    @staticmethod
    def _event_type(event: Mapping[str, Any]) -> str:
        return str((event or {}).get("type") or "").strip().lower()

    @staticmethod
    def _cancel(task):
        if task and not task.done():
            task.cancel()


VoiceLogger = InterviewServiceC

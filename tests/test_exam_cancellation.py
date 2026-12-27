"""Lifecycle tests; external Pipecat/model/database boundaries are mocked.

Run: python -m unittest discover -s tests -v
"""
import asyncio
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from AIOralExamSystem.Exam.exam_runtime import ExamCloseController, LocalExamArchive
from AIOralExamSystem.Exam.exam_pipeline_registry import ExamPipelineRegistry
from AIOralExamSystem.Exam.QAmanager import QAmanager
from AIOralExamSystem.Exam.BQuestionManager import BQuestionManager
from AIOralExamSystem.message.session import ExamMessageSession

ROOT = Path(__file__).resolve().parents[1]


def module(name, **values):
    result = types.ModuleType(name)
    result.__dict__.update(values)
    return result


def load(name, relative, stubs):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    result = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {**stubs, name: result}):
        spec.loader.exec_module(result)
    return result


@dataclass
class Frame:
    pass


@dataclass
class MessageFrame(Frame):
    message: dict


class FrameDirection(Enum):
    DOWNSTREAM = 1
    UPSTREAM = 2


class FrameProcessor:
    async def process_frame(self, frame, direction):
        pass

    async def push_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
        pass


class Runner:
    def __init__(self, *args, **kwargs):
        self.configured = True

    async def run(self, *args, **kwargs):
        return {"status": "error", "error": "MODEL_UNAVAILABLE", "result": {}}


AGENT_STUBS = {
    f"AIOralExamSystem.Agent.{name}": module(name, **{runner: Runner})
    for name, runner in (("CAnswerJudgementAgent", "CAnswerJudgementRunner"),
                         ("CQuestionEvaluationAgent", "CQuestionEvaluationRunner"),
                         ("CFollowupQuestionAgent", "CFollowupQuestionRunner"))
}
FRAMES = module("frames", Frame=Frame, ControlFrame=Frame,
                UninterruptibleFrame=type("UninterruptibleFrame", (), {}),
                EndFrame=type("EndFrame", (Frame,), {}), StartFrame=type("StartFrame", (Frame,), {}),
                InputTransportMessageFrame=MessageFrame, OutputTransportMessageFrame=MessageFrame,
                OutputTransportMessageUrgentFrame=MessageFrame, LLMContextFrame=Frame,
                LLMTextFrame=MessageFrame, TTSSpeakFrame=MessageFrame)
PIPE_STUBS = {"loguru": module("loguru", logger=Mock()), "pipecat.frames.frames": FRAMES,
              "pipecat.processors.frame_processor": module("processor", FrameProcessor=FrameProcessor,
                                                          FrameDirection=FrameDirection)}
BOUNDARY = load("test_boundary", "OralService/CAnswerBoundaryProcessor.py", PIPE_STUBS)
CFLOW = load("test_c_flow", "AIOralExamSystem/Graph/ExamC.py", AGENT_STUBS)
BFLOW = load("test_b_flow", "AIOralExamSystem/Graph/ExamB.py", AGENT_STUBS)
SERVICE = load("test_interviewer", "OralService/OralinterviewServiceC.py", {
    **PIPE_STUBS, "AIOralExamSystem.Graph.ExamC": CFLOW,
    "AIOralExamSystem.Exam.Examdata": module("db", **{name: AsyncMock() for name in (
        "get_exam_judge_config_by_exam_id", "get_exam_session_by_exam_id", "get_exam_item_by_id",
        "list_ai_preset_questions_by_exam_item_and_user")}),
    "AIOralExamSystem.Exam.CFinalReview": module("review", CFinalReviewService=object),
    "AIOralExamSystem.Exam.Examdata.final_review_repository": module("review_db", get_final_review=AsyncMock()),
    "AIOralExamSystem.Exam.Examdata.c_score_repository": module("score_db", initialize_c_score_limits=AsyncMock()),
    "OralService.CAnswerBoundaryProcessor": BOUNDARY,
})
REVIEW = load("test_review", "AIOralExamSystem/Exam/CFinalReview.py", {
    "AIOralExamSystem.Agent.General_Agent": module("general", GeneralAgent=type("GeneralAgent", (), {})),
    "AIOralExamSystem.Exam.Examdata.final_review_repository": module("review_db", claim_final_review=Mock()),
    "AIOralExamSystem.Exam.Examdata.c_question_repository": module("question_db", save_c_exam_questions=AsyncMock()),
})
STT = load("test_stt", "stt/local_stt.py", {"loguru": PIPE_STUBS["loguru"]})


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def archive(self):
        return LocalExamArchive("exam", "C", self.root / "primary", self.root / "fallback")

    def test_complete_archive_and_raw_audio(self):
        archive = self.archive()
        archive.record("input", {"text": "原始回答"})
        archive.record("judgement", {"fixed_text": "修正回答"})
        archive.record_audio(b"\x01\x00" * 20, 16000, 1)
        archive.record_audio(b"\x02\x00" * 10, 32000, 1, "tts")
        self.assertTrue(archive.save({"answer_buffer": "尚未提交"}))
        data = json.loads((archive.directory / "snapshot.json").read_text(encoding="utf-8"))
        self.assertEqual(data["state"]["answer_buffer"], "尚未提交")
        self.assertEqual(len(data["audio_files"]), 2)
        rows = (archive.directory / "events.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(row)["sequence"] for row in rows], [1, 2])

    def test_primary_save_failure_uses_fallback(self):
        archive = self.archive()
        archive.directory.parent.mkdir(parents=True)
        archive.directory.write_text("not a directory")
        with self.assertLogs(level="ERROR"):
            archive.record("input", {"text": "answer"})
            self.assertTrue(archive.save({"status": "running"}))
        self.assertTrue((archive.fallback / "snapshot.json").exists())

    def test_both_paths_fail_without_control_exception_and_can_retry(self):
        archive = self.archive()
        with patch.object(Path, "mkdir", side_effect=OSError("disk full")), self.assertLogs(level="ERROR"):
            archive.record("input", {"text": "answer"})
            archive.record_audio(b"\x00\x00", 16000, 1)
            self.assertFalse(archive.save({"status": "running"}))
        self.assertEqual(len(archive.events), 1)
        self.assertEqual(sum(map(len, archive.pending_audio.values())), 2)
        self.assertTrue(archive.save(archive.last_snapshot))

    def test_attempts_do_not_overwrite(self):
        self.assertNotEqual(self.archive().directory, self.archive().directory)


class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_close_is_once_and_ordered(self):
        calls = []

        async def prepare(reason, detail):
            calls.append("save-and-notify")
            await asyncio.sleep(0)

        task = types.SimpleNamespace(cancel=AsyncMock(side_effect=lambda **kw: calls.append("cancel")),
                                     cleanup=AsyncMock(side_effect=lambda: calls.append("cleanup")))
        controller = ExamCloseController(task, prepare, AsyncMock())
        await asyncio.gather(controller.close(), controller.close("OTHER_REASON"))
        self.assertEqual(calls, ["save-and-notify", "cancel", "cleanup"])

    async def test_prepare_and_cancel_failure_still_clean_up(self):
        task = types.SimpleNamespace(cancel=AsyncMock(side_effect=RuntimeError("transport failed")),
                                     cleanup=AsyncMock())
        cleanup = AsyncMock()
        controller = ExamCloseController(task, AsyncMock(side_effect=OSError("disk full")), cleanup)
        with self.assertLogs(level="ERROR"):
            await controller.close()
        task.cleanup.assert_awaited_once()
        cleanup.assert_awaited_once()

    async def test_registry_close_is_scoped_to_user(self):
        registry = ExamPipelineRegistry()
        first, second = AsyncMock(), AsyncMock()
        for key, user, callback in (("one", "u1", first), ("two", "u2", second)):
            registry.register(key, "exam", user)
            registry.bind_close_handler(key, callback)
        await registry.close_for_user("u1")
        first.assert_awaited_once()
        second.assert_not_awaited()
        registry.unregister("one")
        await registry.close_for_user("u1")
        first.assert_awaited_once()


class InterviewTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.service = SERVICE.InterviewServiceC("exam")
        self.service.archive = LocalExamArchive("exam", "C", Path(self.temp.name) / "primary",
                                               Path(self.temp.name) / "fallback")
        self.service.cancel_ack_timeout = .01
        self.service.answer_boundary = BOUNDARY.CAnswerBoundaryProcessor()
        self.service.answer_boundary.answer_buffer = "未提交片段"
        self.service.answer_boundary.answer_full_text = "完整回答原文"
        self.service.close_callback = Mock()

    async def test_evaluation_and_generation_errors_close_without_retry(self):
        for kind, reason in (("question_evaluation_error", "QUESTION_EVALUATION_FAILED"),
                             ("followup_generation_error", "FOLLOWUP_GENERATION_FAILED")):
            self.service.closing = False
            self.service.send_answer_control = AsyncMock()
            await self.service.handle_exam_event({"type": kind, "error": "failed"})
            self.service.close_callback.assert_called_with(reason, "failed")
            self.service.send_answer_control.assert_not_awaited()

    async def test_output_consumer_failure_closes(self):
        self.service.exam_graph = types.SimpleNamespace(output_queue=asyncio.Queue())
        self.service.exam_graph.output_queue.put_nowait({"type": "question"})
        self.service.handle_exam_event = AsyncMock(side_effect=RuntimeError("output failed"))
        await self.service.consume_exam_output()
        self.service.close_callback.assert_called_once_with("QUESTION_OUTPUT_FAILED", "output failed")

    async def test_notification_saved_before_cleanup_and_matching_ack(self):
        sent = []

        async def push(frame, direction):
            payload = frame.message["data"]
            data = json.loads((self.service.archive.directory / "snapshot.json").read_text(encoding="utf-8"))
            self.assertEqual(data["state"]["answer_buffer"]["answer_buffer"], "未提交片段")
            sent.append(payload)
            await self.service.handle_input_message(MessageFrame({"type": "cancelled_ack", "data": {
                "exam_id": "exam", "event_id": payload["event_id"]}}))

        self.service.push_frame = push
        task = types.SimpleNamespace(cancel=AsyncMock(), cleanup=AsyncMock())
        controller = ExamCloseController(task, self.service.prepare_cancel, self.service.cleanup_after_cancel)
        await controller.close("QUESTION_EVALUATION_FAILED", "bad json")
        self.assertTrue(sent[0]["record_saved"])
        self.assertTrue(self.service.cancel_ack.is_set())
        task.cancel.assert_awaited_once_with(reason="QUESTION_EVALUATION_FAILED")
        self.assertEqual(self.service.answer_boundary.answer_buffer, "")
        await self.service.persist_local_snapshot()
        data = json.loads((self.service.archive.directory / "snapshot.json").read_text(encoding="utf-8"))
        self.assertEqual(data["state"]["answer_buffer"]["answer_full_text"], "完整回答原文")

    async def test_no_ack_or_disconnected_output_still_closes(self):
        for broken in (False, True):
            self.service.push_frame = AsyncMock(side_effect=OSError("disconnected") if broken else None)
            task = types.SimpleNamespace(cancel=AsyncMock(), cleanup=AsyncMock())
            controller = ExamCloseController(task, self.service.prepare_cancel, self.service.cleanup_after_cancel)
            await asyncio.wait_for(controller.close(), timeout=1)
            task.cancel.assert_awaited_once()
            task.cleanup.assert_awaited_once()

    async def test_save_failure_reports_false_but_still_closes(self):
        self.service.persist_local_snapshot = AsyncMock(return_value=False)
        self.service.push_frame = AsyncMock()
        task = types.SimpleNamespace(cancel=AsyncMock(), cleanup=AsyncMock())
        await ExamCloseController(task, self.service.prepare_cancel,
                                  self.service.cleanup_after_cancel).close("FINAL_REVIEW_FAILED")
        self.assertFalse(self.service.push_frame.call_args.args[0].message["data"]["record_saved"])
        task.cancel.assert_awaited_once()

    async def test_save_failure_alone_does_not_cancel(self):
        with patch.object(self.service.archive, "save", side_effect=OSError("disk full")):
            self.assertFalse(await self.service.persist_local_snapshot())
        self.assertFalse(self.service.closing)
        self.service.close_callback.assert_not_called()

    async def test_broken_snapshot_still_sends_cancelled(self):
        self.service.local_snapshot = Mock(side_effect=ValueError("bad runtime state"))
        self.service.push_frame = AsyncMock()
        task = types.SimpleNamespace(cancel=AsyncMock(), cleanup=AsyncMock())
        await ExamCloseController(task, self.service.prepare_cancel,
                                  self.service.cleanup_after_cancel).close("QUESTION_OUTPUT_FAILED")
        payload = self.service.push_frame.call_args.args[0].message["data"]
        self.assertEqual(payload["type"], "cancelled")
        self.assertFalse(payload["record_saved"])
        task.cancel.assert_awaited_once()

    async def test_final_review_failure_cancels(self):
        self.service.final_review_service = types.SimpleNamespace(
            generate=AsyncMock(side_effect=RuntimeError("invalid review")))
        await self.service.generate_final_review_background({"review": {}})
        self.service.close_callback.assert_called_once_with("FINAL_REVIEW_FAILED", "invalid review")

    async def test_terminal_waits_for_review_generation(self):
        self.service.pending_final_review = {"review": {}}
        self.service.push_frame = AsyncMock()
        await self.service.handle_exam_event({"type": "finished"})
        self.service.push_frame.assert_not_awaited()
        self.assertFalse(self.service.terminal_sent)

    async def test_review_save_failure_is_not_generation_failure(self):
        self.service.pending_final_review = {"review": {"status": "finished"}}
        self.service.final_review_service = types.SimpleNamespace(
            generate=AsyncMock(return_value={"html": "report"}),
            persist=AsyncMock(side_effect=OSError("database unavailable")))
        self.service.retry_final_review_save = AsyncMock()
        self.service.handle_exam_event = AsyncMock()
        await self.service.generate_final_review_background(self.service.pending_final_review)
        await asyncio.gather(*self.service.persistence_tasks)
        self.service.close_callback.assert_not_called()
        self.service.handle_exam_event.assert_awaited_once()

    async def test_wrong_ack_is_ignored(self):
        self.service.cancel_event_id = "current"
        await self.service.handle_input_message(MessageFrame({"type": "cancelled_ack", "data": {
            "exam_id": "exam", "event_id": "stale"}}))
        self.assertFalse(self.service.cancel_ack.is_set())

    async def test_cancellation_archives_real_flow_before_clearing(self):
        flow = CFLOW.ExamCFlow(QAmanager([{"preset_question_id": "q", "question_content": "问题",
                                         "standard_answer": "答案"}]))
        flow._start_prefetched_followups = Mock(return_value=[])
        await flow.run({"type": "start"})
        await flow.run({"type": "answer_chunk", "text": "已提交原文"})
        self.service.exam_graph = ExamMessageSession(flow, "exam", observer=self.service.archive.record)
        self.service.push_frame = AsyncMock()
        task = types.SimpleNamespace(cancel=AsyncMock(), cleanup=AsyncMock())
        await ExamCloseController(task, self.service.prepare_cancel,
                                  self.service.cleanup_after_cancel).close("QUESTION_OUTPUT_FAILED")
        data = json.loads((self.service.archive.directory / "snapshot.json").read_text(encoding="utf-8"))
        self.assertEqual(data["state"]["questions"]["q"]["standard_answer"], "答案")
        self.assertEqual(data["state"]["answers"]["q"]["text"], "已提交原文")
        self.assertEqual(data["state"]["record"]["status"], "closed")
        self.assertTrue(self.service.push_frame.call_args.args[0].message["data"]["record_saved"])


class FlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_scheduled_prefetch_failure_notifies_without_polling(self):
        flow = CFLOW.ExamCFlow(QAmanager([{"preset_question_id": "q", "question_content": "问题",
                                         "standard_answer": "答案"}]))
        flow.failure_callback = Mock()
        await flow.run({"type": "start"})
        self.assertTrue(flow.pending_question_tasks)
        await asyncio.gather(*flow.pending_question_tasks.values())
        await asyncio.sleep(0)
        self.assertTrue(flow.failure_callback.called)

    async def test_prefetch_failure_notifies_without_polling(self):
        flow = CFLOW.ExamCFlow(QAmanager())
        flow.failure_callback = Mock()
        task = asyncio.create_task(Runner().run())
        await task
        flow._generation_completed(task, {"generation_id": "candidate"})
        self.assertEqual(flow.failure_callback.call_args.args[0]["type"], "followup_generation_error")

    async def test_expected_prefetch_cancellation_is_not_failure(self):
        flow = CFLOW.ExamCFlow(QAmanager())
        flow.failure_callback = Mock()
        task = asyncio.create_task(asyncio.sleep(10))
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        flow._generation_completed(task, {})
        flow.failure_callback.assert_not_called()

    async def test_b_evaluation_failure_preserves_answer_without_retry(self):
        flow = BFLOW.ExamBFlow(BQuestionManager([{"question_id": "q", "question_content": "问题",
            "standard_answer": "答案", "question_dimension": "知识", "score": 10}]))
        flow.exam_record.save = Mock()
        await flow.run({"type": "start"})
        await flow.run({"type": "answer_chunk", "text": "原始回答"})
        messages = await flow.run({"type": "answer_end"})
        failure = next(item for item in messages if item["type"] == "question_evaluation_error")
        self.assertFalse(failure["retryable"])
        self.assertTrue(flow.answer_finished)
        self.assertIn("原始回答", flow.answer_snapshot["text"])

    async def test_c_evaluation_failure_does_not_reopen_answer(self):
        flow = CFLOW.ExamCFlow(QAmanager([{"preset_question_id": "q", "question_content": "问题",
                                         "standard_answer": "答案"}]))
        flow._save_exam_record = Mock()
        flow._start_prefetched_followups = Mock(return_value=[])
        await flow.run({"type": "start"})
        await flow.run({"type": "answer_chunk", "text": "原始回答"})
        messages = await flow.run({"type": "answer_end"})
        failure = next(item for item in messages if item["type"] == "question_evaluation_error")
        self.assertFalse(failure["retryable"])
        self.assertTrue(flow.exam_state.answer_finished)

    async def test_review_generation_does_not_require_database(self):
        agent = types.SimpleNamespace(execute=AsyncMock(return_value={"html": "<p>总评内容</p>"}))
        service = REVIEW.CFinalReviewService(agent=agent, claim=Mock(side_effect=OSError("database unavailable")))
        review = {"question_reviews": [], "scores": {"total": 1, "max_total": 2}, "status": "finished"}
        self.assertIn("总评内容", (await service.generate("exam", review))["html"])
        with self.assertRaises(OSError):
            await service.persist("exam", "user")
        await service.generate("exam", review)
        agent.execute.assert_awaited_once()

    async def test_session_journals_queued_unprocessed_answers(self):
        observer = Mock()
        session = ExamMessageSession(types.SimpleNamespace(run=AsyncMock(return_value=[])),
                                     exam_id="exam", observer=observer)
        await session.start()
        await session.handle_message({"type": "answer_chunk", "text": "accepted"})
        await session.aclose()
        observer.assert_any_call("input", {"type": "answer_chunk", "text": "accepted"})

    async def test_stt_recording_failure_preserves_audio_and_continues(self):
        stt = STT.LocalStreamingSTTService(save_audio_segments=True)
        stt.recording_started = True
        stt.recording_audio.extend(b"\x01\x00")
        with patch.object(STT, "store_audio", side_effect=OSError("disk full")):
            self.assertIsNone(stt._save_recording_audio(16000, 1, "speech_end"))
        self.assertEqual(stt.recording_audio, b"\x01\x00")


if __name__ == "__main__":
    unittest.main()

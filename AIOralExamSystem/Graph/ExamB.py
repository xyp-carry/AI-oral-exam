"""B-mode single-answer evaluation and root-question progression."""

from __future__ import annotations

import asyncio
import math
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from AIOralExamSystem.Exam.BQuestionManager import BQuestionManager
from AIOralExamSystem.Agent.CAnswerJudgementAgent import CAnswerJudgementRunner
from AIOralExamSystem.Agent.CQuestionEvaluationAgent import CQuestionEvaluationRunner
from AIOralExamSystem.Graph.agent_response import question_value
from AIOralExamSystem.Graph.ExamRecordStore import CExamRecordStore


class BExamRecordStore(CExamRecordStore):
    """Keep B-mode records in the existing exam-record format."""

    def snapshot(self) -> Dict[str, Any]:
        snapshot = super().snapshot()
        snapshot["mode"] = "B"
        return snapshot


class ExamBFlow:
    """Own B-mode question state; evaluate only a completed answer."""

    def __init__(
        self, qa_manager: BQuestionManager, answer_judger: Optional[Any] = None,
        model_settings: Optional[Mapping[str, Any]] = None,
        exam_id: str = "",
        user_id: str = "", exam_item_id: str = "",
        question_evaluator: Optional[Any] = None, max_probe_turns: int = 2,
        mode: str = "B",
    ) -> None:
        if mode != "B":
            raise ValueError("EXAM_MODE_INVALID")
        if isinstance(max_probe_turns, bool) or not isinstance(max_probe_turns, int) or not 1 <= max_probe_turns <= 20:
            raise ValueError("B_MAX_PROBE_TURNS_INVALID")
        self.mode = "B"
        self.qa_manager = qa_manager
        self.exam_id = str(exam_id or "")
        self.user_id = str(user_id or "")
        self.exam_item_id = str(exam_item_id or "")
        self.exam_state = qa_manager.exam_state
        self.exam_state.exam_id = self.exam_id
        self.judgement_runner = CAnswerJudgementRunner(answer_judger, model_settings)
        self.question_evaluation_runner = CQuestionEvaluationRunner(question_evaluator, model_settings)
        self.exam_record = BExamRecordStore(
            exam_id=self.exam_id, user_id=self.user_id, exam_item_id=self.exam_item_id,
            output_dir=Path(__file__).resolve().parents[2] / "exam_records" / "b_mode",
        )
        self.max_probe_turns = max_probe_turns
        self.probe_initial_score = 2 * max_probe_turns
        self.probe_max_score = 4 * max_probe_turns
        self.probe_score = self.probe_initial_score
        self.probe_turn_count = 0
        self.exam_state.max_probe_turns = max_probe_turns
        self.exam_state.probe_score = self.probe_score
        self.probe_score_history: List[Dict[str, Any]] = []
        self.answer_question_id = ""
        self.answer_segments: List[str] = []
        self.corrected_answer_segments: List[str] = []
        self.answer_version = 0
        self.answer_finished = False
        self.latest_judgement: Optional[Dict[str, Any]] = None
        self.question_answers: Dict[str, Dict[str, Any]] = {}
        self.question_evaluations: Dict[str, Dict[str, Any]] = {}
        self.question_evaluation_errors: List[Dict[str, Any]] = []
        self.completed_root_reviews: List[Dict[str, Any]] = []

    async def run(self, event: Dict[str, Any]) -> List[Dict[str, Any]]:
        event = dict(event or {})
        kind = str(event.get("type") or "").strip().lower()
        if kind == "start":
            return self._start()
        if kind == "answer_chunk":
            return self._receive_chunk(event)
        if kind in {"answer_end", "judge_request"}:
            return await self._finish_answer(event)
        if kind in {"finish", "stop"}:
            self.exam_state.status = "closed"
            review_event = self._final_review_message(kind) if kind == "finish" else None
            self._finish_exam_record("closed", kind, review_event["review"] if review_event else None)
            messages = [review_event] if review_event else []
            messages.append({
                "type": "closed", "exam_completed": self.qa_manager.selection_complete,
                "exam_record_path": self.exam_record_path,
            })
            return messages
        return [{"type": "waiting", "reason": "unknown_event"}]

    def _start(self) -> List[Dict[str, Any]]:
        if self.qa_manager.current_question is not None:
            return [{"type": "waiting", "reason": "already_started"}]
        question = self.qa_manager.start()
        if question is None:
            return [{"type": "error", "error": "QUESTION_QUEUE_REQUIRED"}]
        self._reset_probe()
        self._reset_answer(str(question.get("question_id") or ""))
        self.exam_record.start_question(question)
        return [{"type": "question", "question": question}]

    def _active_question(self, event: Mapping[str, Any]) -> tuple[Optional[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
        question = self.qa_manager.current_question
        if question is None:
            return None, [{"type": "waiting", "reason": "no_active_question"}]
        current_id = str(question.get("question_id") or "")
        supplied_id = str(event.get("question_id") or "")
        if supplied_id and supplied_id != current_id:
            return None, [{"type": "error", "error": "QUESTION_ID_NOT_CURRENT"}]
        if self.answer_finished:
            return None, [{"type": "error", "error": "ANSWER_ALREADY_FINISHED"}]
        return question, None

    def _receive_chunk(self, event: Mapping[str, Any]) -> List[Dict[str, Any]]:
        question, error = self._active_question(event)
        if error is not None:
            return error
        text = str(event.get("text", event.get("answer")) or "").strip()
        if not text:
            return [{"type": "error", "error": "ANSWER_CHUNK_REQUIRED"}]
        # Keep fragments for the final answer. No judgement, scoring, record write,
        # or public event happens here.
        self.answer_segments.append(text)
        return []

    async def _finish_answer(self, event: Mapping[str, Any]) -> List[Dict[str, Any]]:
        question, error = self._active_question(event)
        if error is not None:
            return error
        question_id = str(question.get("question_id") or "")
        text = str(event.get("text", event.get("answer")) or "").strip()
        if text:
            self.answer_segments.append(text)
        self._set_reported_answer_duration(event)
        self.answer_version += 1
        self.answer_finished = True
        self.exam_state.answer_version = self.answer_version
        self.exam_state.answer_finished = True
        self.corrected_answer_segments = list(self.answer_segments)
        answer = self.answer_snapshot
        self.qa_manager.update_answer_duration(
            question_id, answer["answer_duration_seconds"]
        )
        self.question_answers[question_id] = deepcopy(answer)
        self.qa_manager.update_answer(question_id, answer)
        messages = [{"type": "answer_received", "question_id": question_id, "answer": answer}]

        judgement: Dict[str, Any] = {"result": {}}
        if self.answer_text:
            try:
                judgement = await asyncio.wait_for(
                    self.judgement_runner.run(question, answer, self.answer_text), timeout=7.0,
                )
            except asyncio.TimeoutError:
                judgement = {"status": "error", "error": "ANSWER_JUDGEMENT_TIMEOUT", "result": {}}
            if judgement.get("status") == "done":
                fixed = str((judgement.get("result") or {}).get("fixed_text") or "").strip()
                if fixed:
                    self.corrected_answer_segments = [fixed]
                    answer = self.answer_snapshot
                    self.question_answers[question_id] = deepcopy(answer)
                    self.qa_manager.update_answer(question_id, answer)
                self.qa_manager.record_judgement(question, answer, judgement)
            self.latest_judgement = deepcopy(judgement)
            self.exam_record.append_judgement(question_id, judgement)
            messages.append({
                "type": "judgement_update" if judgement.get("status") == "done" else "judgement_error",
                "question_id": question_id,
                "answer": answer,
                "result": deepcopy(judgement.get("result") or {}),
                "error": str(judgement.get("error") or ""),
            })

        evaluation = await self._evaluate(question, self.answer_snapshot)
        if evaluation.get("status") != "done":
            self.question_evaluation_errors.append({"question_id": question_id, **evaluation})
            self.qa_manager.update_evaluation(question_id, evaluation)
            return messages + [{
                "type": "question_evaluation_error", "question_id": question_id,
                "error": evaluation.get("error") or "QUESTION_EVALUATION_FAILED",
                "retryable": False,
            }]
        self.question_evaluations[question_id] = deepcopy(evaluation)
        self.qa_manager.update_evaluation(question_id, evaluation)
        messages.append(self._apply_probe_score(question_id, evaluation))
        correctness = str((evaluation.get("result") or {}).get("correctness") or "").lower()
        completion_reason = {
            "correct": "answered_correctly",
            "partially_correct": "answered_partially_correctly",
            "incorrect": "answered_incorrectly",
            "missing": "no_answer_key_point",
            "unclear": "answer_unclear",
        }[correctness]
        messages.extend(self._complete_root(question_id, completion_reason))
        return messages

    async def _evaluate(self, question: Mapping[str, Any], answer: Mapping[str, Any]) -> Dict[str, Any]:
        question_id = str(question.get("question_id") or "")
        if not self.answer_text:
            return {"status": "done", "question_id": question_id,
                    "answer_version": self.answer_version,
                    "result": {"correctness": "missing", "reason": "未提供回答"}}
        if not self.question_evaluation_runner.configured:
            return {"status": "error", "error": "QUESTION_EVALUATOR_NOT_CONFIGURED"}
        try:
            result = await asyncio.wait_for(self.question_evaluation_runner.run(question, answer), timeout=30)
        except asyncio.TimeoutError:
            return {"status": "error", "error": "QUESTION_EVALUATION_TIMEOUT"}
        except Exception as exc:
            return {"status": "error", "error": str(exc) or "QUESTION_EVALUATION_FAILED"}
        if not isinstance(result, Mapping):
            return {"status": "error", "error": "QUESTION_EVALUATION_INVALID"}
        correctness = str((result.get("result") or {}).get("correctness") or "").lower()
        if result.get("status") == "done" and correctness not in {
            "correct", "partially_correct", "incorrect", "missing", "unclear",
        }:
            return {"status": "error", "error": "QUESTION_EVALUATION_INVALID"}
        return result

    def _apply_probe_score(self, question_id: str, evaluation: Mapping[str, Any]) -> Dict[str, Any]:
        result = evaluation.get("result") or {}
        route = str(result.get("correctness") or "").lower()
        if route == "unclear":
            route = "missing"
        rule_delta = {"correct": 2, "partially_correct": 1, "incorrect": -2, "missing": -2}[route]
        before = self.probe_score
        if route == "correct" and self.probe_turn_count == 0:
            self.probe_score = self.probe_max_score
        else:
            self.probe_score = max(0, min(self.probe_max_score, before + rule_delta))
        record = {
            "question_id": question_id, "answer_version": evaluation.get("answer_version"),
            "route": route, "score_reason": result.get("reason") or route,
            "delta": self.probe_score - before, "rule_delta": rule_delta,
            "score_before": before, "score_after": self.probe_score,
        }
        self.probe_score_history.append(record)
        self.exam_state.probe_score = self.probe_score
        return {"type": "probe_score_update", **record}

    def _complete_root(self, question_id: str, reason: str) -> List[Dict[str, Any]]:
        score = self.probe_score
        score_history = deepcopy(self.probe_score_history)
        self.exam_record.mark_question_completed(question_id, reason)
        root_id = self.qa_manager.complete_current_root(reason)
        self.completed_root_reviews.append({
            "root_question_id": root_id, "question_id": question_id,
            "probe_score": score, "probe_score_history": score_history,
            "reason": reason,
        })
        messages = [{
            "type": "question_probe_completed", "question_id": question_id,
            "probe_score": score, "probe_turn_count": self.probe_turn_count,
            "max_probe_turns": self.max_probe_turns, "reason": reason,
        }, {
            "type": "root_question_completed", "root_question_id": root_id,
            "question_id": question_id, "probe_score": score,
            "probe_score_history": score_history, "reason": reason,
        }]
        next_question = self.qa_manager.next_root()
        if next_question is None:
            final_event = self._final_review_message("all_root_questions_completed")
            self._finish_exam_record("finished", "all_root_questions_completed", final_event["review"])
            messages.extend([final_event, {
                "type": "finished", "exam_completed": self.qa_manager.selection_complete,
                "reason": "all_root_questions_completed", "exam_record_path": self.exam_record_path,
            }])
            return messages
        self._reset_probe()
        self._reset_answer(str(next_question.get("question_id") or ""))
        self.exam_record.start_question(next_question)
        messages.append({"type": "question", "question": next_question})
        return messages

    def _reset_probe(self) -> None:
        self.probe_score = self.probe_initial_score
        self.probe_turn_count = 0
        self.exam_state.probe_score = self.probe_score
        self.exam_state.probe_turn_count = 0
        self.probe_score_history = []

    def _set_reported_answer_duration(self, event: Mapping[str, Any]) -> None:
        raw = event.get("answer_duration_seconds")
        if raw is None or isinstance(raw, bool):
            return
        try:
            duration = float(raw)
        except (TypeError, ValueError):
            return
        if math.isfinite(duration) and duration >= 0:
            self._reported_answer_duration_seconds = duration

    def _reset_answer(self, question_id: str) -> None:
        self.answer_question_id = question_id
        self.answer_segments = []
        self.corrected_answer_segments = []
        self.answer_version = 0
        self.answer_finished = False
        self.exam_state.answer_version = 0
        self.exam_state.answer_finished = False
        self._question_started_at = time.monotonic()
        self._reported_answer_duration_seconds = None
        self.latest_judgement = None

    @property
    def answer_text(self) -> str:
        return "\n".join(self.answer_segments)

    @property
    def corrected_answer_text(self) -> str:
        return "\n".join(self.corrected_answer_segments)

    @property
    def answer_snapshot(self) -> Dict[str, Any]:
        return {
            "question_id": self.answer_question_id, "text": self.answer_text,
            "corrected_text": self.corrected_answer_text,
            "segments": list(self.answer_segments), "version": self.answer_version,
            "finished": self.answer_finished,
            "answer_duration_seconds": (
                self._reported_answer_duration_seconds
                if self.answer_finished and self._reported_answer_duration_seconds is not None
                else max(0.0, time.monotonic() - self._question_started_at)
                if self.answer_finished and hasattr(self, "_question_started_at")
                else None
            ),
        }

    @property
    def exam_record_path(self) -> str:
        return str(self.exam_record.output_path)

    def _root_max_score(self, root: Mapping[str, Any]) -> float:
        score = self._float_value(root.get("score"))
        if score <= 0:
            raise ValueError("B_PRESET_QUESTION_SCORE_INVALID")
        return score

    def _root_earned_score(self, root: Mapping[str, Any], probe_score: Any) -> float:
        score = max(0.0, min(self.probe_max_score, self._float_value(probe_score)))
        return self._root_max_score(root) * score / self.probe_max_score

    def _root_final_evaluation(self, root, score, reason, score_history=None) -> Dict[str, Any]:
        root_id = str(root["question_id"])
        chain = [root, *self.qa_manager.question_chains.get(root_id, [])]
        question_chain = []
        student_answers = []
        for question in chain:
            question_id = str(question.get("question_id") or "")
            answer = self.question_answers.get(question_id) or {}
            student_answer = str(answer.get("corrected_text") or answer.get("text") or "").strip()
            if student_answer:
                student_answers.append(student_answer)
            evaluation = self.question_evaluations.get(question_id) or {}
            error = next((item for item in reversed(self.question_evaluation_errors)
                          if item.get("question_id") == question_id), {})
            question_chain.append({
                "question_id": question_id, "root_question_id": root_id,
                "parent_question_id": question.get("parent_question_id"),
                "chain_depth": int(question.get("chain_depth") or 0),
                "question_reason": str(question.get("question_reason") or ""),
                "answer_duration_seconds": answer.get("answer_duration_seconds"),
                "question": question_value(question, ("question_content", "content", "question", "text")),
                "standard_answer": question_value(question, ("standard_answer", "reference_answer", "answer_key", "correct_answer")),
                "student_answer": student_answer, "answer_version": int(answer.get("version") or 0),
                "question_evaluation_status": "done" if evaluation else "error" if error else "not_started",
                "question_evaluation": deepcopy(evaluation.get("result") or {}),
                "question_evaluation_error": str(error.get("error") or ""),
            })
        return {
            "root_question_id": root_id,
            "question": question_value(root, ("question_content", "content", "question", "text")),
            "standard_answer": question_value(root, ("standard_answer", "reference_answer", "answer_key", "correct_answer")),
            "student_answer": "\n\n".join(student_answers), "question_chain": question_chain,
            "status": str(root.get("status") or "pending"),
            "score": self._root_earned_score(root, score), "max_score": self._root_max_score(root),
            "dimension": str(root.get("question_dimension") or "").strip(),
            "score_history": deepcopy(score_history or []),
            "question_count": 0 if root.get("status") == "pending" else len(question_chain),
            "followup_count": len(chain) - 1, "completion_reason": reason,
        }

    def _build_final_review(self, reason: str) -> Dict[str, Any]:
        dimensions: Dict[str, float] = {}
        maximums: Dict[str, float] = {}
        summaries = []
        question_reviews = []
        completed = {str(item["root_question_id"]): item for item in self.completed_root_reviews}
        for root in self.qa_manager.roots:
            root_id = str(root.get("question_id") or "")
            dimension = str(root.get("question_dimension") or "").strip()
            if not dimension:
                raise ValueError("B_PRESET_QUESTION_DIMENSION_REQUIRED")
            completion = completed.get(root_id, {})
            active_score = self.probe_score if root_id == self.qa_manager.current_root_id and self.probe_score_history else 0
            score = completion.get("probe_score", active_score)
            history = completion.get("probe_score_history") or (
                self.probe_score_history if root_id == self.qa_manager.current_root_id else []
            )
            review = self._root_final_evaluation(root, score, reason, history)
            question_reviews.append(review)
            dimensions[dimension] = dimensions.get(dimension, 0.0) + review["score"]
            maximums[dimension] = maximums.get(dimension, 0.0) + review["max_score"]
            summaries.append({"dimension": dimension,
                              "summary": f"{review['question']}。状态：{review['status']}。"})
        return {
            "mode": "B", "status": "finished" if self.qa_manager.selection_complete else "partial",
            "reason": reason, "overall_summary": f"B模式口试共 {len(self.qa_manager.roots)} 道根题。",
            "dimension_summaries": summaries, "question_reviews": question_reviews,
            "strengths": [], "weaknesses": [], "suggestions": [],
            "scores": {"dimensions": dimensions, "max_dimensions": maximums,
                       "total": sum(dimensions.values()), "max_total": sum(maximums.values())},
            "scoring": {"version": 2, "max_probe_turns": self.max_probe_turns,
                        "initial_score": self.probe_initial_score,
                        "max_root_score": self.probe_max_score,
                        "policy": "preset_question_scaled_probe"},
            "stats": {"judged": len(self.qa_manager.judgement_history)},
            "exam_record_path": self.exam_record_path,
        }

    def _final_review_message(self, reason: str) -> Dict[str, Any]:
        return {"type": "final_review", "mode": "B", "review": self._build_final_review(reason)}

    def _finish_exam_record(self, status: str, reason: str, review: Optional[Mapping[str, Any]]) -> None:
        self.exam_record.finish_exam(
            status=status, reason=reason,
            probe={"score": self.probe_score, "initial_score": self.probe_initial_score,
                   "turn_count": self.probe_turn_count, "max_turns": self.max_probe_turns,
                   "score_history": deepcopy(self.probe_score_history)},
            final_review=review,
        )

    @property
    def state(self) -> Dict[str, Any]:
        return {
            "answer": self.answer_snapshot, "latest_judgement": deepcopy(self.latest_judgement),
            "question_answers": deepcopy(self.question_answers),
            "question_evaluations": deepcopy(self.question_evaluations),
            "question_evaluation_errors": deepcopy(self.question_evaluation_errors),
            "question_state": self.qa_manager.snapshot(),
            "exam_record": self.exam_record.snapshot(),
            "probe": {"score": self.probe_score, "initial_score": self.probe_initial_score,
                      "turn_count": self.probe_turn_count, "max_turns": self.max_probe_turns,
                      "score_history": deepcopy(self.probe_score_history)},
        }

    @staticmethod
    def _float_value(value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

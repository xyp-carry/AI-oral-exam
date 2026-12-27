import asyncio
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from AIOralExamSystem.Agent.CAnswerJudgementAgent import CAnswerJudgementRunner
from AIOralExamSystem.Agent.CFollowupQuestionAgent import CFollowupQuestionRunner
from AIOralExamSystem.Agent.CQuestionEvaluationAgent import CQuestionEvaluationRunner
from AIOralExamSystem.Exam.QAmanager import QAmanager
from AIOralExamSystem.Exam.exam_runtime import safe_write_json
from AIOralExamSystem.Graph.agent_response import question_value


class ExamCFlow:
    """Receive answer input, judge it, and select one prepared follow-up question."""

    EVENT_START = "start"
    EVENT_ANSWER_CHUNK = "answer_chunk"
    EVENT_ANSWER_END = "answer_end"
    EVENT_JUDGE_REQUEST = "judge_request"
    EVENT_POLL_GENERATED_QUESTION = "poll_generated_question"
    EVENT_FINISH = "finish"
    EVENT_STOP = "stop"

    FOLLOWUP_KIND_MISSING_CORE = "missing_core"
    FOLLOWUP_KIND_KEYWORD_DEEPEN = "keyword_deepen"
    FOLLOWUP_KIND_SERIOUS_ERROR = "serious_error"
    FOLLOWUP_KIND_KEYWORD_HINT = "keyword_hint"

    def __init__(
        self,
        qa_manager: QAmanager,
        answer_judger: Optional[Any] = None,
        model_settings: Optional[Mapping[str, Any]] = None,
        followup_generator: Optional[Any] = None,
        exam_id: str = "",
        user_id: str = "",
        exam_item_id: str = "",
        question_evaluator: Optional[Any] = None,
        max_probe_turns: int = 2,
    ):
        self.qa_manager = qa_manager
        self.qa_manager.configure_answer_judgement(
            CAnswerJudgementRunner(answer_judger, model_settings)
        )
        self.qa_manager.configure_followup_generation(
            CFollowupQuestionRunner(followup_generator, model_settings)
        )
        self.qa_manager.configure_question_evaluation(
            CQuestionEvaluationRunner(
                question_evaluator=question_evaluator,
                model_settings=model_settings,
            )
        )
        self.exam_id = str(exam_id or "")
        self.user_id = str(user_id or "")
        self.exam_item_id = str(exam_item_id or "")
        self.exam_record = {
            "exam_id": self.exam_id,
            "user_id": self.user_id,
            "exam_item_id": self.exam_item_id,
            "mode": "C",
            "status": "running",
            "records": [],
        }
        record_name = "".join(
            char if char.isalnum() or char in {"-", "_"} else "_"
            for char in self.exam_id
        ).strip("_")
        self.exam_record_path = (
            Path(__file__).resolve().parents[2] / "exam_records" / "c_mode" / f"{record_name}.json"
            if record_name else None
        )
        self.exam_state = qa_manager.exam_state
        self.exam_state.exam_id = self.exam_id
        self.latest_judgement: Optional[Dict[str, Any]] = None
        if isinstance(max_probe_turns, bool) or not isinstance(max_probe_turns, int) or not 1 <= max_probe_turns <= 20:
            raise ValueError("C_MAX_PROBE_TURNS_INVALID")
        self.exam_state.max_probe_turns = max_probe_turns
        self.probe_initial_score = 2 * max_probe_turns
        self.probe_max_score = 4 * max_probe_turns
        self.exam_state.probe_score = self.probe_initial_score
        self.exam_state.probe_turn_count = 0
        self.probe_score_history: List[Dict[str, Any]] = []
        self.scored_question_ids: set[str] = set()
        self.last_followup_kind = "none"
        self.last_followup_focus = ""
        self.question_generation_seq = 0
        self.pending_question_tasks: Dict[str, asyncio.Task] = {}
        self.pending_question_meta: Dict[str, Dict[str, Any]] = {}
        self.ready_question_meta: Dict[str, Dict[str, Any]] = {}
        self.generation_errors: List[Dict[str, Any]] = []
        self.completed_root_reviews: List[Dict[str, Any]] = []
        self.judgement_history: List[Dict[str, Any]] = []
        self.question_evaluation_errors: List[Dict[str, Any]] = []
        self.answer_trace: List[Dict[str, Any]] = []
        self.answer_signals = self._new_answer_signals()

    @property
    def _current_question(self) -> Optional[Dict[str, Any]]:
        question_id = self.exam_state.current_question_id
        return self.qa_manager.question_view(question_id) if question_id else None

    @property
    def _root_questions(self) -> List[Dict[str, Any]]:
        views = self.qa_manager.question_views()
        return [views[question_id] for question_id in self.exam_state.root_question_ids]

    @property
    def _question_chains(self) -> Dict[str, List[Dict[str, Any]]]:
        return self.qa_manager.question_chains()

    def _start_next_root_question(self) -> Optional[Dict[str, Any]]:
        question = self.qa_manager.next_root_question()
        if question is None:
            return None
        question_id = str(self.qa_manager.activate_question(question["question_id"])["question_id"])
        active_question = self.qa_manager.question_view(question_id)
        self._record_active_question(active_question)
        return active_question

    def _record_active_question(self, question: Mapping[str, Any]) -> None:
        self.exam_record["records"].append({
            "question_id": question["question_id"],
            "parent_question_id": question.get("parent_question_id"),
            "question_content": question["question_content"],
            "standard_answer": question.get("standard_answer", ""),
            "pre_generated_questions": [],
        })
        self._save_exam_record()

    def _record_prepared_question(
        self, source_question_id: str, generation_id: str,
        followup_kind: str, question: Mapping[str, Any],
    ) -> None:
        for record in reversed(self.exam_record["records"]):
            if record["question_id"] == source_question_id:
                record["pre_generated_questions"].append({
                    "generation_id": generation_id,
                    "followup_kind": followup_kind,
                    "question_content": question["question_content"],
                    "standard_answer": question.get("standard_answer", ""),
                    "reason": question.get("question_reason", ""),
                })
                self._save_exam_record()
                return

    def _record_selected_question(self, source_question_id: str, generation_id: str) -> None:
        for record in reversed(self.exam_record["records"]):
            if record["question_id"] == source_question_id:
                record["selected_generation_id"] = generation_id
                self._save_exam_record()
                return

    def _save_exam_record(self) -> None:
        if self.exam_record_path is None:
            return
        safe_write_json(self.exam_record_path, self.exam_record)

    async def run(self, event: Dict[str, Any]) -> List[Dict[str, Any]]:
        self._collect_finished_generation_tasks()
        event = dict(event or {})
        event_type = self._event_type(event)
        if event_type == self.EVENT_START:
            return self._start()
        if event_type == self.EVENT_ANSWER_CHUNK:
            return await self._receive_answer(event, finished=False)
        if event_type in {self.EVENT_ANSWER_END, self.EVENT_JUDGE_REQUEST}:
            return await self._receive_answer(event, finished=True)
        if event_type == self.EVENT_POLL_GENERATED_QUESTION:
            return self._poll_generated_question()
        if event_type in {self.EVENT_FINISH, self.EVENT_STOP}:
            self.exam_state.status = "closed"
            self.exam_record["status"] = "closed"
            self._save_exam_record()
            final_review_event = (
                self._final_review_message(event_type)
                if event_type == self.EVENT_FINISH
                else None
            )
            messages = []
            if final_review_event is not None:
                messages.append(final_review_event)
            messages.append({
                "type": "closed",
                "exam_completed": self.qa_manager.selection_complete,
                "pending_generation_ids": self._pending_generation_ids(),
            })
            return messages
        return [{"type": "waiting", "reason": "unknown_event"}]

    def _start(self) -> List[Dict[str, Any]]:
        if self._current_question is not None:
            return [{"type": "waiting", "reason": "already_started"}]
        question = self._start_next_root_question()
        if question is None:
            return [{"type": "error", "error": "QUESTION_QUEUE_REQUIRED"}]
        self._reset_probe_state()
        self._reset_judgement_context()
        messages = [{"type": "question", "question": question}]
        messages.extend(self._start_prefetched_followups(question))
        return messages

    async def _receive_answer(
        self,
        event: Dict[str, Any],
        finished: bool,
    ) -> List[Dict[str, Any]]:
        question = self._current_question
        if question is None:
            return [{"type": "waiting", "reason": "no_active_question"}]

        current_id = str(question.get("question_id") or "")
        supplied_id = str(event.get("question_id") or "")
        if supplied_id and supplied_id != current_id:
            return [{"type": "error", "error": "QUESTION_ID_NOT_CURRENT"}]
        if self.exam_state.answer_finished:
            return [{"type": "error", "error": "ANSWER_ALREADY_FINISHED"}]

        input_text = str(event.get("text", event.get("answer")) or "").strip()
        if finished:
            if input_text:
                return [{"type": "error", "error": "ANSWER_END_TEXT_NOT_ALLOWED"}]
            answer = self.qa_manager.finish_answer(
                current_id, duration_seconds=event.get("answer_duration_seconds"),
            )
        else:
            if not input_text:
                return [{"type": "error", "error": "ANSWER_CHUNK_REQUIRED"}]
            answer = self.qa_manager.append_answer(current_id, input_text)
        messages = [{
            "type": "answer_received",
            "question_id": current_id,
            "answer": answer,
        }]

        root_completed = False
        judgement = None
        if input_text:
            judgement = await self.qa_manager.judge_answer(
                question_id=current_id,
                answer=answer,
                input_text=input_text,
                timeout_secs=7.0,
            )

            answer = self.qa_manager.apply_answer_correction(
                current_id, answer["segments"], judgement,
            )
            if judgement.get("status") == "done":
                self._update_answer_signals(current_id, judgement)
                self.judgement_history.append({
                    "root_question_id": self.exam_state.active_root_question_id,
                    "question": deepcopy(dict(question)),
                    "answer": deepcopy(dict(answer)),
                    "judgement": deepcopy(dict(judgement)),
                })
            elif judgement.get("error") == "ANSWER_JUDGEMENT_TIMEOUT":
                self._mark_core_point_timeout(current_id)
            self.latest_judgement = deepcopy(judgement)
            messages.extend(self._build_judgement_outputs(current_id, answer, judgement))
            if self._should_start_serious_error_generation(judgement):
                generation_message = self._start_followup_generation(
                    question=question,
                    answer=answer,
                    judgement=judgement,
                    input_text=input_text,
                    followup_kind=self.FOLLOWUP_KIND_SERIOUS_ERROR,
                    event_type="followup_prefetch_started",
                )
                if generation_message is not None:
                    messages.append(generation_message)

        if finished:
            evaluation = await self._evaluate_completed_answer(
                question, self.qa_manager.get_current_answer_state()
            )
            if evaluation.get("status") != "done":
                return messages + [{
                    "type": "question_evaluation_error",
                    "question_id": current_id,
                    "error": evaluation.get("error") or "QUESTION_EVALUATION_FAILED",
                    "retryable": False,
                }]
            messages.append(self._apply_probe_score(current_id, evaluation))
            evaluation["result"]["score"] = float(self.exam_state.probe_score)
            evaluation["result"]["score_kind"] = "probe_score_after"
            self.qa_manager.record_evaluation(
                current_id, evaluation.get("result") or {},
                score=self.exam_state.probe_score, status="done",
            )
            keyword_hint = self._is_keyword_hint_answer(evaluation.get("result") or {})
            completion_message = self._probe_completion_message(
                current_id, allow_keyword_hint=keyword_hint,
            )
            if completion_message is not None:
                messages.append(completion_message)
                messages.extend(
                    self._complete_current_root_after_probe(
                        current_id,
                        str(completion_message.get("reason") or "probe_completed"),
                    )
                )
                root_completed = True
            if not root_completed:
                messages.extend(self._generation_status_messages(current_id))
        return messages

    async def _evaluate_completed_answer(self, question, answer):
        question_id = str(question.get("question_id") or "")
        if question_id in self.scored_question_ids:
            stored = self.qa_manager.get_question(question_id) or {}
            return {
                "question_id": question_id,
                "status": "done",
                "result": deepcopy(stored.get("question_evaluation_json") or {}),
            }
        try:
            result = await self.qa_manager.evaluate_answer(question_id, answer)
        except Exception as exc:
            result = {"status": "error", "error": str(exc) or "QUESTION_EVALUATION_FAILED"}
        if not isinstance(result, Mapping):
            result = {"status": "error", "error": "QUESTION_EVALUATION_INVALID"}
        if result.get("status") == "done":
            self.question_evaluation_errors = [
                item for item in self.question_evaluation_errors
                if str(item.get("question_id") or "") != question_id
            ]
        else:
            self.question_evaluation_errors.append({"question_id": question_id, **result})
        return result

    def _mark_core_point_timeout(self, question_id: str) -> None:
        self.answer_signals["has_core_missing"] = True
        self.answer_signals["latest_route"] = "core_point_missing"
        self.answer_signals["latest_focus"] = self.answer_signals.get(
            "missing_focus",
            "标准答案核心要点",
        )
        self.answer_trace.append({
            "question_id": question_id,
            "route": "core_point_missing",
            "focus": self.answer_signals["latest_focus"],
            "answer_type": "core_point_missing",
            "matched_core_points": [],
            "core_point_focus": "",
            "has_fundamental_error": False,
            "fundamental_error_points": [],
        })

    def _apply_probe_score(self, question_id: str, evaluation: Mapping[str, Any]) -> Dict[str, Any]:
        if question_id in self.scored_question_ids:
            raise ValueError("QUESTION_ALREADY_SCORED")
        result = evaluation.get("result") or {}
        route = str(result["correctness"]).lower()
        if route == "unclear":
            route = "missing"
        delta = {"correct": 2, "partially_correct": 1,
                 "incorrect": -2, "missing": -2}[route]
        before = self.exam_state.probe_score
        self.exam_state.probe_score = max(0, min(self.probe_max_score, before + delta))
        self.scored_question_ids.add(question_id)
        record = {
            "question_id": question_id,
            "route": route,
            "score_reason": result.get("reason") or route,
            "delta": self.exam_state.probe_score - before,
            "rule_delta": delta,
            "score_before": before,
            "score_after": self.exam_state.probe_score,
        }
        self.probe_score_history.append(record)
        return {
            "type": "probe_score_update",
            **record,
        }

    def _update_answer_signals(
        self,
        question_id: str,
        judgement: Mapping[str, Any],
    ) -> None:
        result = judgement.get("result") if isinstance(judgement, Mapping) else {}
        if not isinstance(result, Mapping):
            return
        route = str(result.get("judgement_route") or "unknown")
        answer_type = str(result.get("answer_type") or "unclear")
        focus = str(
            result.get("generation_focus")
            or result.get("core_point_focus")
            or ""
        )
        matched_core_points = self._text_list(result.get("matched_core_points"))
        fundamental_error_points = self._text_list(
            result.get("fundamental_error_points")
        )
        core_point_hit = answer_type == "core_point_hit"
        has_fundamental_error = self._truthy(result.get("has_fundamental_error"))
        trace = {
            "question_id": question_id,
            "route": route,
            "focus": focus,
            "answer_type": answer_type,
            "matched_core_points": matched_core_points,
            "core_point_focus": str(result.get("core_point_focus") or ""),
            "has_fundamental_error": has_fundamental_error,
            "fundamental_error_points": fundamental_error_points,
        }
        self.answer_trace.append(trace)

        if has_fundamental_error:
            self.answer_signals["has_fundamental_error"] = True
            self.answer_signals["fundamental_error_resolved"] = False
            self.answer_signals["fundamental_error_focus"] = self._first_text(
                fundamental_error_points,
                focus,
                default="明显错误常识",
            )
        elif core_point_hit:
            self.answer_signals["core_point_hit_seen"] = True
            self.answer_signals["core_point_focus"] = self._first_text(
                result.get("core_point_focus"),
                matched_core_points,
                focus,
                default=self.answer_signals.get("core_point_focus", ""),
            )
            if self.answer_signals.get("has_fundamental_error"):
                self.answer_signals["fundamental_error_resolved"] = True
        else:
            self.answer_signals["has_core_missing"] = True
            self.answer_signals["missing_focus"] = self._first_text(
                focus,
                default=self.answer_signals.get("missing_focus", "标准答案核心要点"),
            )
        self.answer_signals["latest_route"] = route
        self.answer_signals["latest_focus"] = focus

    def _should_start_serious_error_generation(self, judgement: Mapping[str, Any]) -> bool:
        if judgement.get("status") != "done":
            return False
        result = judgement.get("result")
        if not isinstance(result, Mapping):
            return False
        if not self._truthy(result.get("has_fundamental_error")):
            return False
        current_id = str((self._current_question or {}).get("question_id") or "")
        return not self._candidate_generation_exists(
            current_id,
            self.FOLLOWUP_KIND_SERIOUS_ERROR,
        )

    def _probe_completion_message(
        self,
        question_id: str,
        allow_keyword_hint: bool = False,
    ) -> Optional[Dict[str, Any]]:
        if self.exam_state.probe_score <= 0 and not (
            allow_keyword_hint
            and self.exam_state.probe_turn_count < self.exam_state.max_probe_turns
        ):
            return self._probe_completed_message(question_id, "score_zero")
        if self.exam_state.probe_score >= self.probe_max_score:
            return self._probe_completed_message(question_id, "score_maximum")
        if self.exam_state.probe_turn_count >= self.exam_state.max_probe_turns:
            return self._probe_completed_message(question_id, "max_probe_turns_reached")
        return None

    def _is_keyword_hint_answer(self, result: Mapping[str, Any]) -> bool:
        if str(result.get("answer_type") or "") != "unable_to_answer":
            return False
        if str(result.get("correctness") or "") != "missing":
            return False
        return not any(
            trace.get("answer_type") == "core_point_hit"
            or trace.get("has_fundamental_error")
            for trace in self.answer_trace
        )

    def _probe_completed_message(
        self,
        question_id: str,
        reason: str,
    ) -> Dict[str, Any]:
        return {
            "type": "question_probe_completed",
            "question_id": question_id,
            "probe_score": self.exam_state.probe_score,
            "probe_turn_count": self.exam_state.probe_turn_count,
            "max_probe_turns": self.exam_state.max_probe_turns,
            "reason": reason,
        }

    def _complete_current_root_after_probe(
        self,
        question_id: str,
        reason: str,
    ) -> List[Dict[str, Any]]:
        score = self.exam_state.probe_score
        score_history = deepcopy(self.probe_score_history)
        root_id = self.qa_manager.complete_current_root()
        self._cancel_generations_for_source(question_id)
        root_review = {
            "root_question_id": root_id,
            "question_id": question_id,
            "probe_score": score,
            "probe_score_history": score_history,
            "reason": reason,
        }
        self.completed_root_reviews.append(root_review)
        messages: List[Dict[str, Any]] = [{
            "type": "root_question_completed",
            "root_question_id": root_id,
            "question_id": question_id,
            "probe_score": score,
            "probe_score_history": score_history,
            "reason": reason,
        }]

        next_question = self._start_next_root_question()
        if next_question is None:
            self.exam_record["status"] = "finished"
            self._save_exam_record()
            final_review_event = self._final_review_message("all_root_questions_completed")
            messages.append(final_review_event)
            messages.append({
                "type": "finished",
                "exam_completed": self.qa_manager.selection_complete,
                "reason": "all_root_questions_completed",
            })
            return messages

        self._reset_probe_state()
        self._reset_judgement_context()
        messages.append({"type": "question", "question": next_question})
        messages.extend(self._start_prefetched_followups(next_question))
        return messages

    def _final_review_message(self, reason: str) -> Dict[str, Any]:
        review = self._build_final_review(reason)
        return {
            "type": "final_review",
            "mode": "C",
            "review": review,
        }

    def _root_max_score(self, root: Mapping[str, Any]) -> float:
        return self.probe_max_score

    def _root_earned_score(self, root: Mapping[str, Any], probe_score: Any) -> float:
        return max(0.0, min(self.probe_max_score, self._float_value(probe_score)))

    def _root_final_evaluation(
        self, root, score, reason, score_history=None, chain=None,
    ):
        root_id = str(root["question_id"])
        if chain is None:
            chain = self._question_chains.get(root_id, [])
        chain_questions = [root] + list(chain)
        question_chain = []
        student_answers = []

        for question in chain_questions:
            question_id = str(question.get("question_id") or "")
            student_answer = str(question.get("student_answer") or "").strip()
            if student_answer:
                student_answers.append(student_answer)
            evaluation = deepcopy(question.get("question_evaluation_json") or {})
            error = next(
                (
                    item
                    for item in reversed(self.question_evaluation_errors)
                    if str(item.get("question_id") or "") == question_id
                ),
                {},
            )
            evaluation_status = str(
                question.get("question_evaluation_status")
                or ("error" if error else "not_started")
            )
            question_chain.append({
                "question_id": question_id,
                "root_question_id": root_id,
                "parent_question_id": question.get("parent_question_id"),
                "chain_depth": int(question.get("chain_depth") or 0),
                "question_reason": str(question.get("question_reason") or ""),
                "answer_duration_seconds": question.get("answer_duration_seconds"),
                "question": question_value(
                    question,
                    ("question_content", "content", "question", "text"),
                ),
                "standard_answer": question_value(
                    question,
                    (
                        "standard_answer",
                        "reference_answer",
                        "answer_key",
                        "correct_answer",
                    ),
                ),
                "student_answer": student_answer,
                "question_evaluation_status": evaluation_status,
                "question_evaluation": evaluation,
                "question_evaluation_error": str(error.get("error") or ""),
            })

        return {
            "root_question_id": root_id,
            "question": question_value(
                root,
                ("question_content", "content", "question", "text"),
            ),
            "standard_answer": question_value(
                root,
                (
                    "standard_answer",
                    "reference_answer",
                    "answer_key",
                    "correct_answer",
                ),
            ),
            "student_answer": "\n\n".join(student_answers),
            "question_chain": question_chain,
            "status": str(root.get("status") or "pending"),
            "score": self._root_earned_score(root, score),
            "max_score": self._root_max_score(root),
            "dimension": "",
            "score_history": deepcopy(score_history or []),
            "question_count": 0 if root.get("status") == "pending" else len(question_chain),
            "followup_count": len(chain),
            "completion_reason": reason,
        }

    def _build_final_review(self, reason: str) -> Dict[str, Any]:
        views = self.qa_manager.question_views()
        roots = [views[root_id] for root_id in self.exam_state.root_question_ids]
        chains = self.qa_manager.question_chains(views)
        history = deepcopy(self.judgement_history)
        history_by_root: Dict[str, List[Dict[str, Any]]] = {}
        for item in history:
            root_id = str(item.get("root_question_id") or "")
            history_by_root.setdefault(root_id, []).append(item)
        completed_by_root = {
            str(item.get("root_question_id") or ""): dict(item)
            for item in self.completed_root_reviews
            if isinstance(item, Mapping)
        }
        all_stats = self._judgement_stats(history)
        dimension_scores: Dict[str, float] = {}
        dimension_summaries: List[Dict[str, Any]] = []
        question_reviews = []

        for index, root in enumerate(roots, start=1):
            label = f"根题 {index}"
            root_id = str(root.get("question_id") or "")
            root_stats = self._judgement_stats(history_by_root.get(root_id, []))
            completion = completed_by_root.get(root_id, {})
            active_score = (
                self.exam_state.probe_score
                if root_id == self.exam_state.active_root_question_id and self.probe_score_history
                else 0
            )
            score = max(0.0, self._float_value(completion.get("probe_score"), active_score))
            score_history = (
                completion.get("probe_score_history")
                or (self.probe_score_history if root_id == self.exam_state.active_root_question_id else [])
            )
            question_review = self._root_final_evaluation(
                root, score, str(completion.get("reason") or reason),
                score_history, chains[root_id],
            )
            question_reviews.append(question_review)
            dimension_scores[label] = score
            question_text = question_value(
                root,
                ("question_content", "content", "question", "text"),
            )
            status = str(root.get("status") or "pending")
            summary = (
                f"{question_text}。状态：{status}；"
                f"判断 {root_stats['judged']} 次，"
                f"命中核心点 {root_stats['core_hits']} 次，"
                f"核心点缺失 {root_stats['core_missing']} 次，"
                f"严重错误 {root_stats['fundamental_errors']} 次。"
            )
            dimension_summaries.append({
                "dimension": label,
                "summary": summary,
            })

        completed_count = sum(1 for root in roots if root.get("status") == "completed")
        total_score = sum(dimension_scores.values())
        max_dimensions = {f"根题 {index}": self.probe_max_score
                          for index in range(1, len(roots) + 1)}
        max_total = sum(max_dimensions.values())
        overall_summary = (
            f"C模式口试已生成最终评审：共 {len(roots)} 道根题，"
            f"完成 {completed_count} 道；累计判断 {all_stats['judged']} 次，"
            f"命中核心点 {all_stats['core_hits']} 次，"
            f"严重错误 {all_stats['fundamental_errors']} 次。"
        )

        strengths = []
        if all_stats["core_hits"] > 0:
            strengths.append(f"学生共有 {all_stats['core_hits']} 次明确命中参考答案核心观点。")
        if completed_count == len(roots) and roots:
            strengths.append("已完成全部根题及对应追问链。")
        if not strengths:
            strengths.append("已完成可用回答片段的实时判断和记录。")

        weaknesses = []
        if all_stats["core_missing"] > 0:
            weaknesses.append(f"有 {all_stats['core_missing']} 次回答未明确覆盖核心观点。")
        if all_stats["fundamental_errors"] > 0:
            weaknesses.append(f"检测到 {all_stats['fundamental_errors']} 次严重错误或事实性偏差。")
        if completed_count < len(roots):
            weaknesses.append("仍有根题未自然完成，本次评审基于当前已收集回答。")

        suggestions = [
            "复盘未命中核心点的题目，补充关键概念、条件和推理链。",
            "针对严重错误点进行专项澄清，避免后续回答沿错误理解展开。",
        ]

        return {
            "mode": "C",
            "status": "finished" if self.qa_manager.selection_complete else "partial",
            "reason": reason,
            "overall_summary": overall_summary,
            "dimension_summaries": dimension_summaries,
            "question_reviews": question_reviews,
            "strengths": strengths,
            "weaknesses": weaknesses,
            "suggestions": suggestions,
            "scores": {
                "dimensions": dimension_scores,
                "max_dimensions": max_dimensions,
                "total": total_score,
                "max_total": max_total,
            },
            "scoring": {"version": 2, "max_probe_turns": self.exam_state.max_probe_turns,
                        "initial_score": self.probe_initial_score,
                        "max_root_score": self.probe_max_score,
                        "policy": "probe"},
            "stats": all_stats,
        }

    def _judgement_stats(self, history: List[Dict[str, Any]]) -> Dict[str, int]:
        stats = {
            "judged": 0,
            "core_hits": 0,
            "core_missing": 0,
            "fundamental_errors": 0,
        }
        for item in history or []:
            if not isinstance(item, Mapping):
                continue
            judgement = item.get("judgement")
            if not isinstance(judgement, Mapping):
                continue
            result = judgement.get("result")
            if not isinstance(result, Mapping):
                continue
            stats["judged"] += 1
            if self._truthy(result.get("has_fundamental_error")):
                stats["fundamental_errors"] += 1
            elif result.get("answer_type") == "core_point_hit":
                stats["core_hits"] += 1
            else:
                stats["core_missing"] += 1
        return stats

    @staticmethod
    def _float_value(value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _generation_focus_for_followup(
        self,
        result: Mapping[str, Any],
        followup_kind: str,
    ) -> str:
        if followup_kind == self.FOLLOWUP_KIND_SERIOUS_ERROR:
            return self._first_text(
                result.get("fundamental_error_points"),
                result.get("generation_focus"),
                result.get("core_point_focus"),
                default="明显错误常识",
            )
        if followup_kind == self.FOLLOWUP_KIND_KEYWORD_DEEPEN:
            return self._first_text(
                result.get("core_point_focus"),
                result.get("matched_core_points"),
                result.get("generation_focus"),
                default="正确核心观点",
            )
        if followup_kind == self.FOLLOWUP_KIND_KEYWORD_HINT:
            return "参考答案中的一个关键术语"
        return self._first_text(
            result.get("generation_focus"),
            result.get("core_point_focus"),
            default="标准答案核心要点",
        )

    @staticmethod
    def _text_list(value: Any) -> List[str]:
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        text = str(value or "").strip()
        return [text] if text else []

    @staticmethod
    def _first_text(*values: Any, default: str = "") -> str:
        for value in values:
            if isinstance(value, list):
                for item in value:
                    text = str(item or "").strip()
                    if text:
                        return text
                continue
            text = str(value or "").strip()
            if text:
                return text
        return default

    def _build_judgement_outputs(
        self,
        question_id: str,
        answer: Dict[str, Any],
        judgement: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        if judgement.get("status") == "done":
            return [{
                "type": "judgement_update",
                "question_id": question_id,
                "answer": answer,
                "job_id": judgement.get("job_id"),
                "result": deepcopy(judgement.get("result") or {}),
                "answer_signals": deepcopy(self.answer_signals),
            }]
        return [{
            "type": "judgement_error",
            "question_id": question_id,
            "finished": self.exam_state.answer_finished,
            "job_id": judgement.get("job_id"),
            "error": str(judgement.get("error") or "JUDGING_FAILED"),
        }]

    def _start_prefetched_followups(self, question: Mapping[str, Any]) -> List[Dict[str, Any]]:
        if self.exam_state.probe_turn_count >= self.exam_state.max_probe_turns:
            return []
        if not self.qa_manager.followup_generator_configured:
            return []
        messages: List[Dict[str, Any]] = []
        for followup_kind in (
            self.FOLLOWUP_KIND_MISSING_CORE,
            self.FOLLOWUP_KIND_KEYWORD_DEEPEN,
            self.FOLLOWUP_KIND_KEYWORD_HINT,
        ):
            generation_message = self._start_followup_generation(
                question=question,
                answer=self.qa_manager.get_current_answer_state(),
                judgement=self._prefetch_judgement(followup_kind),
                input_text="",
                followup_kind=followup_kind,
                event_type="followup_prefetch_started",
            )
            if generation_message is not None:
                messages.append(generation_message)
        return messages

    def _prefetch_judgement(self, followup_kind: str) -> Dict[str, Any]:
        if followup_kind == self.FOLLOWUP_KIND_KEYWORD_HINT:
            route = "core_point_missing"
            focus = "参考答案中的一个关键术语"
            answer_type = "unable_to_answer"
        elif followup_kind == self.FOLLOWUP_KIND_KEYWORD_DEEPEN:
            route = "core_point_hit"
            focus = "参考答案核心观点"
            answer_type = "core_point_hit"
        else:
            route = "core_point_missing"
            focus = "标准答案核心要点"
            answer_type = "core_point_missing"
        result = {
            "answer_type": answer_type,
            "matched_core_points": [],
            "core_point_focus": focus if answer_type == "core_point_hit" else "",
            "has_fundamental_error": False,
            "fundamental_error_points": [],
            "judgement_route": route,
            "generation_focus": focus,
            "followup_kind": followup_kind,
        }
        return {
            "type": "c_judgement_result",
            "job_id": f"c_prefetch_{followup_kind}",
            "finished": False,
            "status": "done",
            "error": "",
            "result": result,
        }

    def _start_followup_generation(
        self,
        question: Mapping[str, Any],
        answer: Mapping[str, Any],
        judgement: Mapping[str, Any],
        input_text: str,
        followup_kind: str,
        event_type: str = "followup_generation_started",
    ) -> Optional[Dict[str, Any]]:
        source_question_id = str(question.get("question_id") or "")
        if self.exam_state.probe_turn_count >= self.exam_state.max_probe_turns:
            return None
        if self._candidate_generation_exists(source_question_id, followup_kind):
            return None
        if not self.qa_manager.followup_generator_configured:
            return {
                "type": "followup_generation_error",
                "question_id": source_question_id,
                "followup_kind": followup_kind,
                "error": "QUESTION_GENERATOR_NOT_CONFIGURED",
            }

        normalized_judgement = deepcopy(dict(judgement or {}))
        result = normalized_judgement.get("result")
        if not isinstance(result, dict):
            result = {}
            normalized_judgement["result"] = result
        result["followup_kind"] = followup_kind
        if followup_kind == self.FOLLOWUP_KIND_SERIOUS_ERROR:
            result["has_fundamental_error"] = True
        generation_focus = self._generation_focus_for_followup(result, followup_kind)
        result["generation_focus"] = generation_focus

        self.question_generation_seq += 1
        generation_id = f"c_followup_{followup_kind}_{self.question_generation_seq:08d}"
        task = asyncio.create_task(
            self._generate_followup(
                generation_id=generation_id,
                question_id=source_question_id,
                answer=dict(answer),
                judgement=normalized_judgement,
                input_text=input_text,
            )
        )
        meta = {
            "generation_id": generation_id,
            "source_question_id": source_question_id,
            "generation_focus": generation_focus,
            "followup_kind": followup_kind,
        }

        self.pending_question_tasks[generation_id] = task
        self.pending_question_meta[generation_id] = meta
        task.add_done_callback(lambda completed: self._generation_completed(completed, meta))
        return {
            "type": event_type,
            **meta,
            "question_id": source_question_id,
        }

    async def _generate_followup(self, **kwargs):
        try:
            return await asyncio.wait_for(self.qa_manager.generate_followup(**kwargs), timeout=60.0)
        except asyncio.TimeoutError:
            return {"status": "error", "error": "FOLLOWUP_GENERATION_TIMEOUT"}

    def _generation_completed(self, task, meta):
        if task.cancelled():
            return
        try:
            result = task.result()
        except Exception as exc:
            result = {"status": "error", "error": str(exc)}
        observer = getattr(self, "record_event", None)
        if observer is not None:
            observer("generation_result", {**meta, "result": result})
        if (not isinstance(result, Mapping) or result.get("status") != "done"
                or not isinstance(result.get("question"), Mapping)):
            callback = getattr(self, "failure_callback", None)
            if callback is not None:
                callback({"type": "followup_generation_error", **meta,
                          "error": result.get("error", "GENERATED_QUESTION_REQUIRED")
                          if isinstance(result, Mapping) else "INVALID_GENERATION_RESULT"})

    def _record_generation_error(self, result):
        self.generation_errors.append(result)
        callback = getattr(self, "failure_callback", None)
        if callback is not None:
            callback({"type": "followup_generation_error", **result})

    def _candidate_generation_exists(self, source_question_id: str, followup_kind: str) -> bool:
        for meta in self.pending_question_meta.values():
            if (
                str(meta.get("source_question_id") or "") == str(source_question_id)
                and meta.get("followup_kind") == followup_kind
            ):
                return True
        for result in self.ready_question_meta.values():
            if (
                str(result.get("source_question_id") or "") == str(source_question_id)
                and result.get("followup_kind") == followup_kind
            ):
                return True
        for result in self.generation_errors:
            if (
                str(result.get("source_question_id") or "") == str(source_question_id)
                and result.get("followup_kind") == followup_kind
            ):
                return True
        return False

    def _collect_finished_generation_tasks(self) -> None:
        for generation_id, task in list(self.pending_question_tasks.items()):
            if not task.done():
                continue
            self.pending_question_tasks.pop(generation_id, None)
            meta = self.pending_question_meta.pop(generation_id, {})
            try:
                result = task.result()
            except asyncio.CancelledError:
                continue
            except Exception as exc:
                result = {"status": "error", "error": str(exc)}
            result = (
                dict(result) if isinstance(result, Mapping)
                else {"status": "error", "error": "INVALID_GENERATION_RESULT"}
            )
            result.update({key: value for key, value in meta.items() if key not in result})
            result["generation_id"] = generation_id
            if result.get("status") != "done":
                self._record_generation_error(result)
                continue

            raw_question = result.pop("question", None)
            source_id = str(result.get("source_question_id") or "")
            kind = str(result.get("followup_kind") or "")
            if not isinstance(raw_question, Mapping):
                result.update(status="error", error="GENERATED_QUESTION_REQUIRED")
                self._record_generation_error(result)
                continue
            if (
                source_id != self.exam_state.current_question_id
                or kind not in (
                    self.FOLLOWUP_KIND_MISSING_CORE,
                    self.FOLLOWUP_KIND_KEYWORD_DEEPEN,
                    self.FOLLOWUP_KIND_SERIOUS_ERROR,
                    self.FOLLOWUP_KIND_KEYWORD_HINT,
                )
            ):
                continue
            question = dict(raw_question)
            question["question_id"] = generation_id
            question["parent_question_id"] = source_id
            question["question_reason"] = str(
                question.get("question_reason")
                or result.get("question_reason")
                or self._selection_reason(kind)
            )
            try:
                saved = self.qa_manager.add_prepared_question(kind, question)
            except ValueError as exc:
                result.update(status="error", error=str(exc))
                self._record_generation_error(result)
                continue
            result["question_reason"] = saved["question_reason"]
            self._record_prepared_question(source_id, generation_id, kind, saved)
            self.ready_question_meta[generation_id] = result

    def _generation_status_messages(self, source_question_id: str) -> List[Dict[str, Any]]:
        self._collect_finished_generation_tasks()
        selected_kind = self._select_followup_kind()
        if not selected_kind:
            return []
        ready_messages = self._pop_ready_generated_question(source_question_id, selected_kind)
        if ready_messages:
            return ready_messages
        error_messages = self._pop_generation_errors(source_question_id, selected_kind)
        if error_messages:
            return error_messages
        pending_ids = self._pending_generation_ids(source_question_id, selected_kind)
        if pending_ids:
            return [{
                "type": "followup_generation_pending",
                "question_id": source_question_id,
                "pending_generation_ids": pending_ids,
                "followup_kind": selected_kind,
                "selection_reason": self._selection_reason(selected_kind),
            }]
        if not self.qa_manager.followup_generator_configured:
            return [{
                "type": "followup_generation_error",
                "question_id": source_question_id,
                "followup_kind": selected_kind,
                "error": "QUESTION_GENERATOR_NOT_CONFIGURED",
            }]
        return [{
            "type": "followup_generation_error",
            "question_id": source_question_id,
            "followup_kind": selected_kind,
            "error": "SELECTED_FOLLOWUP_NOT_AVAILABLE",
        }]

    def _poll_generated_question(self) -> List[Dict[str, Any]]:
        question = self._current_question
        if question is None:
            return [{"type": "waiting", "reason": "no_active_question"}]
        current_id = str(question.get("question_id") or "")
        if not self.exam_state.answer_finished:
            pending_ids = self._pending_generation_ids(current_id)
            if pending_ids:
                return [{
                    "type": "followup_generation_pending",
                    "question_id": current_id,
                    "pending_generation_ids": pending_ids,
                    "reason": "answer_not_finished",
                }]
            return [{"type": "waiting", "reason": "answer_not_finished"}]
        messages = self._generation_status_messages(current_id)
        if messages:
            return messages
        return [{"type": "waiting", "reason": "no_generated_question"}]

    def _select_followup_kind(self) -> str:
        current_id = str((self._current_question or {}).get("question_id") or "")
        question = self.qa_manager.get_question(current_id) or {}
        evaluation = question.get("question_evaluation_json") or {}
        correctness = str(evaluation.get("correctness") or "").lower()
        if self._is_keyword_hint_answer(evaluation):
            return self.FOLLOWUP_KIND_KEYWORD_HINT
        if (
            self.answer_signals.get("has_fundamental_error")
            and not self.answer_signals.get("fundamental_error_resolved")
        ):
            return self.FOLLOWUP_KIND_SERIOUS_ERROR
        if correctness in {"incorrect", "missing", "unclear"}:
            return self.FOLLOWUP_KIND_MISSING_CORE
        if correctness in {"correct", "partially_correct"}:
            return self.FOLLOWUP_KIND_KEYWORD_DEEPEN
        if not self.answer_signals.get("core_point_hit_seen"):
            return self.FOLLOWUP_KIND_MISSING_CORE
        return self.FOLLOWUP_KIND_KEYWORD_DEEPEN

    def _selection_reason(self, followup_kind: str) -> str:
        if followup_kind == self.FOLLOWUP_KIND_KEYWORD_HINT:
            return "unable_to_answer_keyword_hint"
        if followup_kind == self.FOLLOWUP_KIND_SERIOUS_ERROR:
            return "serious_error"
        if followup_kind == self.FOLLOWUP_KIND_MISSING_CORE:
            return "core_point_missing"
        if followup_kind == self.FOLLOWUP_KIND_KEYWORD_DEEPEN:
            return "core_point_hit_without_fundamental_error"
        return "unknown"

    def _pop_ready_generated_question(
        self,
        source_question_id: str,
        followup_kind: str,
    ) -> List[Dict[str, Any]]:
        current_id = str(self.exam_state.current_question_id or "")
        if not current_id or current_id != str(source_question_id or ""):
            return []
        candidate = self.qa_manager.get_prepared_questions().get(followup_kind)
        candidate_id = candidate.get("question_id") if candidate else None
        result = self.ready_question_meta.get(str(candidate_id or ""))
        if result is None:
            self._drop_stale_generated_questions(current_id)
            return []
        question_reason = str(result.get("question_reason") or self._selection_reason(followup_kind))
        try:
            question = self.qa_manager.activate_question(str(candidate_id))
            question = self.qa_manager.question_view(str(question["question_id"]))
        except Exception as exc:
            self.ready_question_meta.pop(str(candidate_id or ""), None)
            return [{
                "type": "followup_generation_error",
                "generation_id": result.get("generation_id"),
                "question_id": current_id,
                "followup_kind": followup_kind,
                "error": str(exc),
            }]
        self.ready_question_meta.pop(str(candidate_id or ""), None)
        self._record_selected_question(current_id, str(candidate_id))
        self._record_active_question(question)
        payload = result.get("payload") if isinstance(result.get("payload"), Mapping) else {}
        self._cancel_generations_for_source(current_id, keep_generation_id=str(result.get("generation_id") or ""))
        self.last_followup_kind = str(
            payload.get("followup_kind")
            or result.get("followup_kind")
            or followup_kind
            or "none"
        )
        self.last_followup_focus = str(
            payload.get("generation_focus")
            or result.get("generation_focus")
            or question_reason
            or ""
        )
        self._reset_judgement_context()
        messages = [{
            "type": "generated_question_ready",
            "generation_id": result.get("generation_id"),
            "source_question_id": current_id,
            "question_reason": question_reason,
            "followup_kind": followup_kind,
            "selection_reason": self._selection_reason(followup_kind),
            "probe_turn_count": self.exam_state.probe_turn_count,
            "max_probe_turns": self.exam_state.max_probe_turns,
            "probe_limit_reached": self.exam_state.probe_turn_count >= self.exam_state.max_probe_turns,
            "question": question,
            "result": deepcopy(result.get("result") or {}),
        }]
        messages.extend(self._start_prefetched_followups(question))
        return messages

    def _pop_generation_errors(
        self,
        source_question_id: str,
        followup_kind: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        messages: List[Dict[str, Any]] = []
        remaining: List[Dict[str, Any]] = []
        for result in self.generation_errors:
            result_source_id = str(
                result.get("source_question_id")
                or (result.get("payload") or {}).get("source_question_id")
                or ""
            )
            result_kind = result.get("followup_kind")
            if result_source_id == str(source_question_id or "") and (
                followup_kind is None or result_kind == followup_kind
            ):
                messages.append({
                    "type": "followup_generation_error",
                    "generation_id": result.get("generation_id"),
                    "question_id": result_source_id,
                    "followup_kind": result_kind,
                    "error": str(result.get("error") or "QUESTION_GENERATION_FAILED"),
                })
            else:
                remaining.append(result)
        self.generation_errors = remaining
        return messages

    def _drop_stale_generated_questions(self, current_question_id: str) -> None:
        self.ready_question_meta = {
            question_id: result
            for question_id, result in self.ready_question_meta.items()
            if str(result.get("source_question_id") or "") == current_question_id
        }

    def _cancel_generations_for_source(
        self,
        source_question_id: str,
        keep_generation_id: str = "",
    ) -> None:
        for generation_id, meta in list(self.pending_question_meta.items()):
            if str(meta.get("source_question_id") or "") != str(source_question_id or ""):
                continue
            if keep_generation_id and generation_id == keep_generation_id:
                continue
            task = self.pending_question_tasks.pop(generation_id, None)
            self.pending_question_meta.pop(generation_id, None)
            if task and not task.done():
                task.cancel()
        self.ready_question_meta = {
            question_id: result
            for question_id, result in self.ready_question_meta.items()
            if str(result.get("source_question_id") or "") != str(source_question_id or "")
            or (keep_generation_id and question_id == keep_generation_id)
        }
        self.generation_errors = [
            result
            for result in self.generation_errors
            if str(result.get("source_question_id") or "") != str(source_question_id or "")
        ]

    def _pending_generation_ids(
        self,
        source_question_id: Optional[str] = None,
        followup_kind: Optional[str] = None,
    ) -> List[str]:
        if source_question_id is None and followup_kind is None:
            return list(self.pending_question_tasks.keys())
        return [
            generation_id
            for generation_id, meta in self.pending_question_meta.items()
            if (source_question_id is None or str(meta.get("source_question_id") or "") == str(source_question_id))
            and (followup_kind is None or meta.get("followup_kind") == followup_kind)
        ]

    def _new_answer_signals(self) -> Dict[str, Any]:
        return {
            "has_fundamental_error": False,
            "fundamental_error_resolved": False,
            "fundamental_error_focus": "",
            "core_point_hit_seen": False,
            "core_point_focus": "",
            "has_core_missing": False,
            "missing_focus": "标准答案核心要点",
            "latest_route": "none",
            "latest_focus": "",
        }

    def _reset_probe_state(self) -> None:
        self.exam_state.probe_score = self.probe_initial_score
        self.exam_state.probe_turn_count = 0
        self.probe_score_history = []
        self.scored_question_ids = set()
        self.last_followup_kind = "none"
        self.last_followup_focus = ""

    def _reset_judgement_context(self) -> None:
        self.latest_judgement = None
        self.answer_trace = []
        self.answer_signals = self._new_answer_signals()

    @property
    def state(self) -> Dict[str, Any]:
        return {
            "answer": self.qa_manager.get_current_answer_state(),
            "latest_judgement": deepcopy(self.latest_judgement),
            "answer_trace": deepcopy(self.answer_trace),
            "answer_signals": deepcopy(self.answer_signals),
            "question_answers": {
                question_id: {
                    "text": question.get("student_answer") or "",
                    "corrected_text": question.get("student_answer") or "",
                    "segments": list(question.get("answer_segments") or []),
                    "answer_duration_seconds": question.get("answer_duration_seconds"),
                }
                for question_id in self.exam_state.asked_question_ids
                if (question := self.qa_manager.get_question(question_id)) is not None
            },
            "question_evaluations": {
                question_id: {
                    "status": question.get("question_evaluation_status"),
                    "result": question.get("question_evaluation_json") or {},
                }
                for question_id in self.exam_state.asked_question_ids
                if (question := self.qa_manager.get_question(question_id)) is not None
                and question.get("question_evaluation_status")
            },
            "question_evaluation_errors": deepcopy(self.question_evaluation_errors),
            "question_state": self.qa_manager.question_snapshot(len(self.judgement_history)),
            "pending_question_generations": deepcopy(
                list(self.pending_question_meta.values())
            ),
            "generated_question_buffer": deepcopy(list(self.ready_question_meta.values())),
            "generation_errors": deepcopy(self.generation_errors),
            "probe": {
                "score": self.exam_state.probe_score,
                "initial_score": self.probe_initial_score,
                "turn_count": self.exam_state.probe_turn_count,
                "max_turns": self.exam_state.max_probe_turns,
                "score_history": deepcopy(self.probe_score_history),
                "last_followup_kind": self.last_followup_kind,
                "last_followup_focus": self.last_followup_focus,
            },
        }

    @staticmethod
    def _event_type(event: Dict[str, Any]) -> str:
        return str(event.get("type") or "").strip().lower()

    @staticmethod
    def _truthy(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value != 0
        return str(value or "").strip().lower() in {"1", "true", "yes", "y"}

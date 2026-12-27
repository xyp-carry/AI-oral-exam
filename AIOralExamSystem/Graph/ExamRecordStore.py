"""Shared JSON record storage for oral exam modes."""

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from AIOralExamSystem.Graph.agent_response import question_value
from AIOralExamSystem.Exam.exam_runtime import safe_write_json


class CExamRecordStore:
    """Keep a compact JSON record of one C-mode follow-up exam."""

    def __init__(
        self,
        exam_id: str = "",
        user_id: str = "",
        exam_item_id: str = "",
        output_dir: Optional[Path] = None,
    ):
        self.exam_id = str(exam_id or "")
        self.user_id = str(user_id or "")
        self.exam_item_id = str(exam_item_id or "")
        self.status = "running"
        self.final_review: Dict[str, Any] = {}
        self.records: List[Dict[str, Any]] = []
        self._record_index: Dict[str, int] = {}
        repo_root = Path(__file__).resolve().parents[2]
        self.output_dir = Path(output_dir or repo_root / "exam_records" / "c_mode")
        self.output_path = self.output_dir / f"{self._safe_name(self.exam_id or 'unknown')}.json"

    def start_question(
        self,
        question: Mapping[str, Any],
        probe_turn_count: int = 0,
        source_generation: Optional[Mapping[str, Any]] = None,
    ) -> None:
        question_id = self._question_id(question)
        if not question_id:
            return
        existing = self._find_record(question_id)
        if existing is not None:
            existing["question"] = self._question_summary(question)
            self.save()
            return
        record = {
            "_question_id": question_id,
            "question": self._question_summary(question),
            "pre_generated_questions": [],
            "answer_fragments": [],
            "next_question": {},
        }
        self._record_index[question_id] = len(self.records)
        self.records.append(record)
        self.save()

    def update_answer(self, question_id: str, answer: Mapping[str, Any]) -> None:
        record = self._find_record(question_id)
        if record is not None:
            record["answer"] = deepcopy(dict(answer))
            self.save()

    def append_judgement(self, question_id: str, judgement: Mapping[str, Any]) -> None:
        record = self._find_record(question_id)
        if record is None:
            return
        result = judgement.get("result") if isinstance(judgement, Mapping) else {}
        if not isinstance(result, Mapping):
            result = {}
        payload = judgement.get("payload") if isinstance(judgement, Mapping) else {}
        if not isinstance(payload, Mapping):
            payload = {}
        fragment = {
            "text": str(payload.get("input_text") or ""),
            "fixed_text": str(result.get("fixed_text") or result.get("corrected_text") or ""),
            "has_error": self._truthy(result.get("has_fundamental_error")),
            "hit_core_point": result.get("answer_type") == "core_point_hit",
            "matched_core_points": self._text_list(result.get("matched_core_points")),
        }
        record.setdefault("answer_fragments", []).append(fragment)
        self.save()

    def mark_generation_started(self, source_question_id: str, meta: Mapping[str, Any]) -> None:
        self._upsert_generation(source_question_id, meta, {})

    def mark_generation_finished(self, source_question_id: str, generation: Mapping[str, Any]) -> None:
        self._upsert_generation(
            source_question_id,
            generation,
            {"question": self._question_summary(generation.get("question") or {})},
        )

    def mark_generation_selected(
        self,
        source_question_id: str,
        generation_id: str,
        next_question: Mapping[str, Any],
    ) -> None:
        record = self._find_record(source_question_id)
        if record is None:
            return
        record["next_question"] = self._question_summary(next_question)
        self.save()

    def mark_question_completed(self, question_id: str, reason: str = "") -> None:
        return

    def finish_exam(
        self,
        status: str = "finished",
        reason: str = "",
        probe: Optional[Mapping[str, Any]] = None,
        final_review: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.status = str(status or "finished")
        if final_review:
            self.final_review = deepcopy(dict(final_review))
        self.save()

    def snapshot(self) -> Dict[str, Any]:
        return {
            "exam_id": self.exam_id,
            "exam_item_id": self.exam_item_id,
            "user_id": self.user_id,
            "mode": "C",
            "status": self.status,
            "final_review": deepcopy(self.final_review),
            "records": [self._public_record(record) for record in self.records],
        }

    def save(self) -> None:
        safe_write_json(self.output_path, self.snapshot())

    def _upsert_generation(
        self,
        source_question_id: str,
        generation: Mapping[str, Any],
        updates: Mapping[str, Any],
    ) -> None:
        record = self._find_record(source_question_id)
        if record is None:
            return
        generation_id = str(generation.get("generation_id") or "")
        if not generation_id:
            return
        generated_questions = record.setdefault("pre_generated_questions", [])
        target = None
        for existing in generated_questions:
            if str(existing.get("_generation_id") or "") == generation_id:
                target = existing
                break
        if target is None:
            target = {"_generation_id": generation_id, "question": {}}
            generated_questions.append(target)
        target.update(deepcopy(dict(updates or {})))
        self.save()

    def _find_record(self, question_id: str) -> Optional[Dict[str, Any]]:
        index = self._record_index.get(str(question_id or ""))
        if index is None or index < 0 or index >= len(self.records):
            return None
        return self.records[index]

    def _public_record(self, record: Mapping[str, Any]) -> Dict[str, Any]:
        pre_generated_questions = []
        for item in record.get("pre_generated_questions") or []:
            if not isinstance(item, Mapping):
                continue
            question = item.get("question") if isinstance(item.get("question"), Mapping) else {}
            if question.get("question_content") or question.get("standard_answer"):
                pre_generated_questions.append(deepcopy(dict(question)))
        public = {
            "question": deepcopy(dict(record.get("question") or {})),
            "pre_generated_questions": pre_generated_questions,
            "answer_fragments": deepcopy(list(record.get("answer_fragments") or [])),
            "next_question": deepcopy(dict(record.get("next_question") or {})),
        }
        if "answer" in record:
            public["answer"] = deepcopy(record["answer"])
        if not public["next_question"]:
            public.pop("next_question")
        return public

    @staticmethod
    def _question_id(question: Any) -> str:
        if not isinstance(question, Mapping):
            return ""
        return str(question.get("question_id") or "")

    @staticmethod
    def _question_summary(question: Any) -> Dict[str, Any]:
        if not isinstance(question, Mapping):
            return {}
        return {
            "question_content": question_value(
                question,
                ("question_content", "content", "question", "text"),
            ),
            "standard_answer": question_value(
                question,
                ("standard_answer", "reference_answer", "answer_key", "correct_answer"),
            ),
        }

    @staticmethod
    def _safe_name(value: str) -> str:
        safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)
        return safe.strip("_") or "unknown"

    @staticmethod
    def _truthy(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value != 0
        return str(value or "").strip().lower() in {"1", "true", "yes", "y"}

    @staticmethod
    def _text_list(value: Any) -> List[str]:
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        text = str(value or "").strip()
        return [text] if text else []


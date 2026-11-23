"""Compatibility question manager for the existing B-mode flow."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, Iterable, List, Mapping, Optional

from AIOralExamSystem.Exam.question_models import ExamQuestion, ExamState, FollowupKind


Question = Dict[str, Any]
_QUESTION_FIELDS = frozenset(ExamQuestion.__annotations__)
_DERIVED_FIELDS = frozenset({
    "root_question_id", "root_index", "root_order", "followup_order",
    "chain_depth", "status", "completion_reason", "relation",
})


class BQuestionManager:
    """Store questions and advance through the ordered root IDs."""

    def __init__(
        self,
        root_questions: Optional[Iterable[Mapping[str, Any]]] = None,
        exam_id: str = "",
    ):
        self.exam_state = ExamState(exam_id=str(exam_id or ""))
        self._questions_by_id: Dict[str, ExamQuestion] = {}
        self._display_fields_by_id: Dict[str, Question] = {}
        self._root_status: Dict[str, str] = {}
        self._completion_reasons: Dict[str, str] = {}
        self.judgement_history: List[Dict[str, Any]] = []

        for index, raw_question in enumerate(root_questions or [], start=1):
            question_id = self._register(
                raw_question,
                fallback_id=f"root_{index:03d}",
                parent_question_id=None,
                question_reason=str(raw_question.get("question_reason") or "预设主题目"),
            )
            if question_id in self._root_status:
                raise ValueError("DUPLICATE_ROOT_QUESTION_ID")
            self.exam_state.root_question_ids.append(question_id)
            self._root_status[question_id] = "pending"

    @property
    def current_root_id(self) -> Optional[str]:
        return self.exam_state.active_root_question_id

    @property
    def current_question(self) -> Optional[Question]:
        question_id = self.exam_state.current_question_id
        return self.question_by_id(question_id) if question_id else None

    @property
    def roots(self) -> List[Question]:
        return [self._project(question_id) for question_id in self.exam_state.root_question_ids]

    @property
    def question_chains(self) -> Dict[str, List[Question]]:
        result: Dict[str, List[Question]] = {
            root_id: [] for root_id in self.exam_state.root_question_ids
        }
        for question_id in self.exam_state.asked_question_ids:
            if question_id in result:
                continue
            root_id, _ = self._root_and_depth(question_id)
            if root_id in result:
                result[root_id].append(self._project(question_id))
        return result

    def question_by_id(self, question_id: str) -> Optional[Question]:
        question_id = str(question_id or "")
        return self._project(question_id) if question_id in self._questions_by_id else None

    def set_prepared_question(
        self, kind: FollowupKind, question: Mapping[str, Any],
    ) -> None:
        if kind not in self.exam_state.prepared_next_question_ids:
            raise ValueError("FOLLOWUP_KIND_INVALID")
        supplied_id = str(question.get("question_id") or "")
        if supplied_id in self.exam_state.root_question_ids or supplied_id in self.exam_state.asked_question_ids:
            raise ValueError("DUPLICATE_QUESTION_ID")
        question_id = self._register(
            question,
            fallback_id="",
            parent_question_id=str(question.get("parent_question_id") or ""),
            question_reason=str(question.get("question_reason") or ""),
        )
        self.exam_state.prepared_next_question_ids[kind] = question_id

    def update_answer_duration(self, question_id: str, seconds: float) -> None:
        question = self._questions_by_id.get(str(question_id or ""))
        if question is not None:
            question["answer_duration_seconds"] = max(0.0, float(seconds))

    def update_answer(self, question_id: str, answer: Mapping[str, Any]) -> None:
        question = self._questions_by_id.get(str(question_id or ""))
        if question is not None:
            question["student_answer"] = str(
                answer.get("corrected_text") or answer.get("text") or ""
            )

    def update_evaluation(
        self, question_id: str, evaluation: Mapping[str, Any],
    ) -> None:
        question = self._questions_by_id.get(str(question_id or ""))
        if question is not None:
            status = str(evaluation.get("status") or "not_started")
            question["question_evaluation_status"] = status
            question["question_evaluation_json"] = (
                deepcopy(dict(evaluation.get("result") or {}))
                if status == "done" else None
            )

    def start(self) -> Optional[Question]:
        if self.current_question is not None:
            return self.current_question
        return self.next_root()

    def resolve_question(self, question_id: Optional[str] = None) -> Optional[Question]:
        current = self.current_question
        if current is None:
            return None
        if question_id and str(question_id) != str(current["question_id"]):
            raise ValueError("QUESTION_ID_NOT_CURRENT")
        return current

    def add_generated_question(
        self,
        parent_question_id: str,
        raw_question: Mapping[str, Any],
        question_reason: str = "",
    ) -> Question:
        root_id = self.current_root_id
        current_id = self.exam_state.current_question_id
        if root_id is None or current_id is None:
            raise ValueError("NO_ACTIVE_ROOT")
        if str(parent_question_id or "") != current_id:
            raise ValueError("PARENT_QUESTION_NOT_CURRENT")
        followup_number = len(self.question_chains[root_id]) + 1
        supplied_id = str(raw_question.get("question_id") or "")
        if supplied_id in self.exam_state.root_question_ids or supplied_id in self.exam_state.asked_question_ids:
            raise ValueError("DUPLICATE_QUESTION_ID")
        question_id = self._register(
            raw_question,
            fallback_id=f"{root_id}_followup_{followup_number:03d}",
            parent_question_id=current_id,
            question_reason=str(
                question_reason or raw_question.get("question_reason") or ""
            ),
        )
        if question_id in self.exam_state.asked_question_ids:
            raise ValueError("DUPLICATE_QUESTION_ID")
        self.exam_state.current_question_id = question_id
        self.exam_state.asked_question_ids.append(question_id)
        self._clear_prepared()
        return self._project(question_id)

    def record_judgement(
        self,
        question: Mapping[str, Any],
        answer: Mapping[str, Any],
        judgement: Mapping[str, Any],
    ) -> None:
        self.judgement_history.append({
            "root_question_id": self.current_root_id,
            "question": deepcopy(dict(question or {})),
            "answer": deepcopy(dict(answer or {})),
            "judgement": deepcopy(dict(judgement or {})),
        })

    def complete_current_root(self, reason: str) -> Optional[str]:
        root_id = self.current_root_id
        if root_id is None:
            return None
        self._root_status[root_id] = "completed"
        self._completion_reasons[root_id] = str(reason or "")
        self.exam_state.current_question_id = None
        self.exam_state.active_root_question_id = None
        self._clear_prepared()
        if not self.has_pending_root:
            self.exam_state.status = "finished"
        return root_id

    def next_root(self) -> Optional[Question]:
        if self.current_question is not None:
            return self.current_question
        for root_id in self.exam_state.root_question_ids:
            if self._root_status[root_id] == "pending":
                self._root_status[root_id] = "active"
                self.exam_state.active_root_question_id = root_id
                self.exam_state.current_question_id = root_id
                self.exam_state.asked_question_ids.append(root_id)
                self.exam_state.status = "running"
                return self._project(root_id)
        return None

    @property
    def has_pending_root(self) -> bool:
        return any(status == "pending" for status in self._root_status.values())

    @property
    def selection_complete(self) -> bool:
        return self.current_root_id is None and not self.has_pending_root

    def root_by_id(self, root_id: str) -> Optional[Question]:
        root_id = str(root_id or "")
        return self._project(root_id) if root_id in self._root_status else None

    def chain_snapshot(self) -> List[Question]:
        root_id = self.current_root_id
        if root_id is None:
            return []
        return [self._project(root_id), *self.question_chains[root_id]]

    def snapshot(self) -> Dict[str, Any]:
        return {
            "roots": self.roots,
            "question_chains": self.question_chains,
            "current_question": self.current_question,
            "current_root_id": self.current_root_id,
            "has_pending_root": self.has_pending_root,
            "selection_complete": self.selection_complete,
            "judgement_count": len(self.judgement_history),
            "exam_state": self.exam_state.snapshot(),
        }

    def _clear_prepared(self) -> None:
        self.exam_state.prepared_next_question_ids = {
            kind: None for kind in self.exam_state.prepared_next_question_ids
        }

    def _register(
        self,
        raw_question: Mapping[str, Any],
        *,
        fallback_id: str,
        parent_question_id: Optional[str],
        question_reason: str,
    ) -> str:
        raw = dict(raw_question or {})
        question_id = str(
            raw.get("question_id")
            or raw.get("id")
            or raw.get("preset_question_id")
            or fallback_id
        )
        if not question_id:
            raise ValueError("QUESTION_ID_REQUIRED")
        data: ExamQuestion = {
            key: deepcopy(value) for key, value in raw.items()
            if key in _QUESTION_FIELDS
        }
        data["question_id"] = question_id
        data["question_content"] = question_content(raw)
        data["parent_question_id"] = parent_question_id
        data["question_reason"] = question_reason
        self._questions_by_id[question_id] = data
        self._display_fields_by_id[question_id] = {
            key: deepcopy(value) for key, value in raw.items()
            if key not in _QUESTION_FIELDS and key not in _DERIVED_FIELDS
        }
        return question_id

    def _root_and_depth(self, question_id: str) -> tuple[str, int]:
        seen = set()
        depth = 0
        current_id = question_id
        while current_id not in self._root_status:
            if current_id in seen:
                raise ValueError("QUESTION_PARENT_CYCLE")
            seen.add(current_id)
            question = self._questions_by_id.get(current_id)
            parent_id = str((question or {}).get("parent_question_id") or "")
            if not parent_id or parent_id not in self._questions_by_id:
                raise ValueError("QUESTION_PARENT_NOT_FOUND")
            current_id = parent_id
            depth += 1
        return current_id, depth

    def _project(self, question_id: str) -> Question:
        data = self._questions_by_id[question_id]
        root_id, depth = self._root_and_depth(question_id)
        root_index = self.exam_state.root_question_ids.index(root_id) + 1
        if depth == 0:
            status = self._root_status[root_id]
            followup_order = 0
        else:
            status = (
                "active" if question_id == self.exam_state.current_question_id
                else "completed" if question_id in self.exam_state.asked_question_ids
                else "pending"
            )
            asked_followups = [
                asked_id for asked_id in self.exam_state.asked_question_ids
                if asked_id not in self._root_status
                and self._root_and_depth(asked_id)[0] == root_id
            ]
            followup_order = (
                asked_followups.index(question_id) + 1
                if question_id in asked_followups else 0
            )
        projected = deepcopy(self._display_fields_by_id.get(question_id, {}))
        projected.update(deepcopy(dict(data)))
        projected.update({
            "content": data.get("question_content", ""),
            "root_question_id": root_id,
            "root_index": root_index,
            "chain_depth": depth,
            "followup_order": followup_order,
            "status": status,
        })
        if depth == 0 and root_id in self._completion_reasons:
            projected["completion_reason"] = self._completion_reasons[root_id]
        return projected


def question_content(question: Mapping[str, Any]) -> str:
    for key in ("content", "question_content", "question", "text"):
        value = question.get(key)
        if isinstance(value, list):
            text = "\n".join(str(item) for item in value).strip()
            if text:
                return text
        if value:
            return str(value).strip()
    return ""

"""B-mode interview setup using the shared interview transport behavior."""

import math
from typing import Mapping

from AIOralExamSystem.Exam.Examdata import (
    get_exam_item_by_id,
    get_exam_judge_config_by_exam_id,
    list_preset_questions_by_exam_item,
)
from AIOralExamSystem.Exam.CFinalReview import CFinalReviewService
from OralService.OralinterviewServiceC import InterviewServiceC


class InterviewServiceB(InterviewServiceC):
    """Configure the B-mode question manager and exam flow."""

    MODE = "B"

    async def build_exam_flow(
        self, course_id: str, exam_item_id: str, user_id: str,
    ):
        from AIOralExamSystem.Exam.BQuestionManager import BQuestionManager
        from AIOralExamSystem.Graph.ExamB import ExamBFlow

        root_questions = await list_preset_questions_by_exam_item(
            course_id, exam_item_id,
        )
        for question in root_questions:
            try:
                score = float(question.get("score") or 0)
            except (TypeError, ValueError) as exc:
                raise RuntimeError("B_MODE_PRESET_QUESTION_INVALID") from exc
            if (
                not str(question.get("question_dimension") or "").strip()
                or not str(question.get("question_content") or "").strip()
                or not str(question.get("standard_answer") or "").strip()
                or not math.isfinite(score) or score <= 0
            ):
                raise RuntimeError("B_MODE_PRESET_QUESTION_INVALID")
        if not root_questions:
            raise RuntimeError("B_MODE_PRESET_QUESTIONS_REQUIRED")
        if not await get_exam_item_by_id(exam_item_id):
            raise RuntimeError("EXAM_ITEM_NOT_FOUND")

        judge_config = await get_exam_judge_config_by_exam_id(self.exam_id)
        scorers = (
            judge_config.get("scorers")
            if isinstance(judge_config, Mapping) else None
        )
        model_settings = (
            self.extract_role_model_settings({"scorer": scorers[0]}, "scorer")
            if isinstance(scorers, list) and scorers else {}
        )
        review_settings = self.extract_role_model_settings(
            judge_config, "main_judger",
        )
        if not model_settings.get("model_name") or not review_settings.get("model_name"):
            raise RuntimeError("B_MODE_MODEL_CONFIG_REQUIRED")

        manager = BQuestionManager(root_questions, exam_id=self.exam_id)
        flow = ExamBFlow(
            manager, model_settings=model_settings, exam_id=self.exam_id,
            user_id=user_id, exam_item_id=exam_item_id,
            max_probe_turns=2, mode="B",
        )
        review_service = CFinalReviewService(review_settings, mode="B")
        return flow, review_service

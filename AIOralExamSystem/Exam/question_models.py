"""Compatibility imports for question types now defined in QAmanager."""

from AIOralExamSystem.Exam.QAmanager import (
    ExamQuestion,
    ExamState,
    ExamStatus,
    FollowupKind,
)

__all__ = ["ExamQuestion", "ExamState", "ExamStatus", "FollowupKind"]

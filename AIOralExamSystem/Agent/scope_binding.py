"""Server-bound filesystem scope for AnalysisAgent tools."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ScopeBinding:
    user_id: str
    course_id: str
    exam_id: str
    exam_root: Path
    report_path: Path | None = None

    def exam_directory(self) -> Path | None:
        root = self.exam_root.resolve()
        return root if root == self.exam_root and root.is_dir() else None

    def repository_directory(self, active_root: Path | None) -> Path | None:
        if active_root is None:
            return None
        root = active_root.resolve()
        try:
            root.relative_to(self.exam_root)
        except ValueError:
            return None
        return root if root.is_dir() else None

    def git_repository_directory(self, path: str) -> Path | None:
        """Validate an absolute fetched branch directory within this exam."""
        exam_root = self.exam_directory()
        raw = Path(str(path or ""))
        if exam_root is None or not raw.is_absolute():
            return None
        candidate = Path(os.path.abspath(str(raw)))
        if candidate.parent != exam_root or candidate.is_symlink() or not candidate.is_dir():
            return None
        root = candidate.resolve()
        if root.parent != exam_root:
            return None
        git_dir = root / ".git"
        return root if git_dir.is_dir() and not git_dir.is_symlink() else None

    def report_file(self) -> Path | None:
        path = self.report_path
        if path is None or path.is_symlink() or not path.is_file():
            return None
        return path if path.resolve() == path else None

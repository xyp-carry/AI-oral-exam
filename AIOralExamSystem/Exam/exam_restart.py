"""Clean oral-exam runtime artifacts without removing preparation data."""

from __future__ import annotations

import asyncio
import re
import shutil
from pathlib import Path
from uuid import UUID


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SAFE_PART = re.compile(r"^[A-Za-z0-9._-]+$")


def _remove_scoped(root: Path, part: str) -> None:
    part = str(part or "").strip()
    if part in {"", ".", ".."} or not _SAFE_PART.fullmatch(part):
        raise ValueError("EXAM_CLEANUP_PATH_INVALID")
    root = root.resolve(strict=False)
    path = root / part
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _cleanup_exam_attempt_sync(attempt: dict) -> list[dict]:
    exam_id = str(UUID(str(attempt["exam_id"])))
    errors: list[dict] = []
    targets = [
        (PROJECT_ROOT / "exam_records" / "b_mode", f"{exam_id}.json"),
        (PROJECT_ROOT / "exam_records" / "c_mode", f"{exam_id}.json"),
        (PROJECT_ROOT / "exam_records" / "b_mode" / "tts", exam_id),
        (PROJECT_ROOT / "exam_records" / "c_mode" / "tts", exam_id),
    ]
    for root, name in targets:
        try:
            _remove_scoped(root, name)
        except (OSError, ValueError) as exc:
            errors.append({"target": str(root / name), "error": str(exc)})
    return errors


async def cleanup_exam_attempt(attempt: dict) -> list[dict]:
    return await asyncio.to_thread(_cleanup_exam_attempt_sync, attempt)

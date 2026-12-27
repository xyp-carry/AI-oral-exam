"""Local exam evidence and the shared cancel/cleanup lifecycle."""

from __future__ import annotations

import asyncio
import json
import logging
import tempfile
import threading
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path


logger = logging.getLogger(__name__)


def safe_write_json(path: Path, payload) -> bool:
    """A persistence error must never become an exam-control error."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
        return True
    except Exception:
        logger.exception("Exam record could not be saved: %s", path)
        return False


class LocalExamArchive:
    """Keep events in memory and on disk, independently of database availability."""

    def __init__(self, exam_id, mode, root=None, fallback_root=None):
        self.attempt_id = uuid.uuid4().hex
        safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in exam_id) or "unknown"
        relative = Path(f"{mode.lower()}_mode") / safe_id / self.attempt_id
        self.directory = Path(root or Path(__file__).resolve().parents[2] / "exam_records") / relative
        self.fallback = Path(fallback_root or Path(tempfile.gettempdir()) / "oral_exam_records") / relative
        self.exam_id = exam_id
        self.mode = mode
        self.events = []
        self.audio_files = {}
        self.pending_audio = {}
        self.save_errors = []
        self.last_snapshot = None
        self._journal_counts = {}
        self._lock = threading.RLock()

    def record(self, kind, data):
        with self._lock:
            event = {"sequence": len(self.events) + 1, "time": datetime.now(timezone.utc).isoformat(),
                     "kind": kind, "data": deepcopy(data)}
            self.events.append(event)
            for directory in (self.directory, self.fallback):
                try:
                    directory.mkdir(parents=True, exist_ok=True)
                    path = directory / "events.jsonl"
                    written = self._journal_counts.get(str(path), 0)
                    pending = "".join(json.dumps(item, ensure_ascii=False, default=str) + "\n"
                                      for item in self.events[written:]).encode("utf-8")
                    with path.open("ab") as stream:
                        offset = stream.tell()
                        try:
                            stream.write(pending)
                            stream.flush()
                        except Exception:
                            stream.truncate(offset)
                            raise
                    self._journal_counts[str(path)] = len(self.events)
                    return
                except Exception as exc:
                    self.save_errors.append(str(exc))
            logger.error("Exam event journal unavailable; retaining events in memory: %s", self.exam_id)

    def record_audio(self, audio, sample_rate, channels, source="input"):
        """Archive received PCM before STT, including audio not yet transcribed."""
        key = f"{source}_{int(sample_rate)}hz_{int(channels)}ch_s16le.pcm"
        with self._lock:
            buffered = self.pending_audio.setdefault(key, bytearray())
            buffered.extend(audio)
            self._flush_audio(key, sample_rate, channels)

    def _flush_audio(self, key, sample_rate, channels):
        buffered = self.pending_audio[key]
        if not buffered:
            return
        metadata = self.audio_files.setdefault(key, {"sample_rate": sample_rate, "channels": channels,
                                                    "sample_width": 2, "paths": [], "segments": []})
        for directory in (self.directory, self.fallback):
            try:
                path = directory / "audio" / key
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("ab") as stream:
                    offset = stream.tell()
                    try:
                        stream.write(buffered)
                        stream.flush()
                    except Exception:
                        stream.truncate(offset)
                        raise
                if str(path) not in metadata["paths"]:
                    metadata["paths"].append(str(path))
                segments = metadata["segments"]
                if segments and segments[-1]["path"] == str(path) and (
                        segments[-1]["offset"] + segments[-1]["length"] == offset):
                    segments[-1]["length"] += len(buffered)
                else:
                    segments.append({"path": str(path), "offset": offset, "length": len(buffered)})
                buffered.clear()
                return
            except Exception as exc:
                self.save_errors.append(str(exc))

    def save(self, state):
        with self._lock:
            for key, metadata in self.audio_files.items():
                self._flush_audio(key, metadata["sample_rate"], metadata["channels"])
            self.last_snapshot = deepcopy(state)
            payload = {"version": 1, "exam_id": self.exam_id, "mode": self.mode,
                       "attempt_id": self.attempt_id, "events": deepcopy(self.events),
                       "state": self.last_snapshot, "audio_files": deepcopy(self.audio_files),
                       "pending_audio_bytes": {key: len(value) for key, value in self.pending_audio.items()},
                       "save_errors": list(self.save_errors)}
            saved = False
            for directory in (self.directory, self.fallback):
                if safe_write_json(directory / "snapshot.json", payload):
                    saved = True
                    break
            return saved and not any(self.pending_audio.values())


class ExamCloseController:
    """Run close outside pipeline workers so cancellation cannot cancel its caller."""

    def __init__(self, task, prepare, cleanup):
        self.task = task
        self.prepare = prepare
        self.cleanup = cleanup
        self.close_task = None

    def request_close(self, reason="USER_CANCELLED", detail=""):
        if self.close_task is None:
            self.close_task = asyncio.create_task(self._close(reason, detail))
        return self.close_task

    async def close(self, reason="USER_CANCELLED", detail=""):
        await asyncio.shield(self.request_close(reason, detail))

    async def _close(self, reason, detail):
        try:
            await self.prepare(reason, detail)
        except Exception:
            logger.exception("Exam close preparation failed")
        try:
            await self.task.cancel(reason=reason)
        except Exception:
            logger.exception("Exam task cancellation failed")
        finally:
            try:
                await self.task.cleanup()
            except Exception:
                logger.exception("Exam pipeline cleanup failed")
            finally:
                try:
                    await self.cleanup()
                except Exception:
                    logger.exception("Exam session cleanup failed")

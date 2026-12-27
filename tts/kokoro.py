"""Kokoro v1.1-zh with an isolated ONNX runtime for LocalTTSBackend."""

from __future__ import annotations

import os
import re
import threading
from concurrent.futures.process import BrokenProcessPool
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from loguru import logger

from .types import AudioPayload, TTSRequest

if TYPE_CHECKING:
    from loky import ProcessPoolExecutor


MODEL_KEY = "kokoro-v1.1-zh"
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "models/tts/kokoro-multi-lang-v1_1"
FILES = ("model.onnx", "voices.bin", "tokens.txt", "lexicon-us-en.txt", "lexicon-zh.txt")
_load_lock = threading.Lock()
_workers: dict[str, ProcessPoolExecutor] = {}
# Only accessed inside each single-device child process.
_engine = None


def model_dir() -> Path:
    return Path(os.getenv("TTS_MODEL_DIR") or DEFAULT_DIR).expanduser()


def local_tts_available() -> bool:
    root = model_dir()
    return (
        find_spec("sherpa_onnx") is not None
        and find_spec("loky") is not None
        and all((root / name).is_file() for name in FILES)
    )


def _cuda_available() -> bool:
    # sherpa-onnx bundles its own runtime, independent of Python's onnxruntime.
    if "+cuda" not in version("sherpa-onnx"):
        return False
    import torch

    return torch.cuda.is_available()


def _initialize(root: Path, device: str) -> None:
    global _engine
    if device == "cuda":
        import torch  # Preload CUDA and cuDNN libraries in this process.
    import sherpa_onnx as sherpa

    config = sherpa.OfflineTtsConfig(
        model=sherpa.OfflineTtsModelConfig(
            kokoro=sherpa.OfflineTtsKokoroModelConfig(
                model=str(root / "model.onnx"),
                voices=str(root / "voices.bin"),
                tokens=str(root / "tokens.txt"),
                lexicon=f"{root / 'lexicon-us-en.txt'},{root / 'lexicon-zh.txt'}",
            ),
            provider=device,
            num_threads=2,
        ),
    )
    if not config.validate():
        raise RuntimeError("Invalid Kokoro model configuration")
    engine = sherpa.OfflineTts(config)
    logger.info("Loaded Kokoro v1.1-zh with provider={}", device)
    _engine = engine


def _generate(text: str, sid: int, speed: float) -> bytes:
    audio = _engine.generate(text=text, sid=sid, speed=speed)
    samples = np.asarray(audio.samples, dtype=np.float32)
    return np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()


def _check_model() -> None:
    if _engine.sample_rate != 24000 or _engine.num_speakers != 103:
        raise RuntimeError("Expected the Kokoro v1.1-zh model with 103 speakers at 24 kHz")


def _load_engine(root: Path, device: str) -> ProcessPoolExecutor:
    from loky import ProcessPoolExecutor

    # Loading sherpa's CUDA runtime beside STT's onnxruntime can crash Python.
    # loky starts a fresh interpreter without importing the exam entry point.
    if device not in _workers:
        worker = ProcessPoolExecutor(max_workers=1, initializer=_initialize, initargs=(root, device))
        try:
            worker.submit(_check_model).result(timeout=60)
        except Exception:
            worker.shutdown(wait=False, kill_workers=True)
            raise
        _workers[device] = worker
    return _workers[device]


def _get_engine(device: str):
    if device not in ("auto", "cuda", "cpu"):
        raise ValueError("TTS device must be auto, cuda or cpu")
    if not local_tts_available():
        raise RuntimeError("Local TTS requires loky, sherpa-onnx and Kokoro v1.1-zh. See tts/README.md")
    # Serialize cache misses so simultaneous exams share one copy per device.
    with _load_lock:
        if device != "cpu" and _cuda_available():
            try:
                return _load_engine(model_dir(), "cuda")
            except Exception:
                if device == "cuda":
                    raise
                logger.exception("Kokoro CUDA initialization failed, using CPU")
        elif device == "cuda":
            raise RuntimeError("CUDA TTS requires a CUDA build of sherpa-onnx and an available GPU")
        return _load_engine(model_dir(), "cpu")


class KokoroSynthesizer:
    def __init__(self, settings):
        self.sid = int(settings.get("speaker", settings.get("voice_id", "58")))
        rate = settings.get("speech_rate", 0)
        if not 0 <= self.sid <= 102 or type(rate) is not int or not -50 <= rate <= 100:
            raise ValueError("Invalid Kokoro speaker or speech_rate")
        if int(settings.get("sample_rate", 24000)) != 24000:
            raise ValueError("Kokoro source sample_rate must be 24000")
        self.speed = 1.0 + rate / 100
        self.device = settings.get("device", "auto")
        self.worker = _get_engine(self.device)

    def __call__(self, request: TTSRequest):
        sid = self.sid if request.voice_id is None else int(request.voice_id)
        if not 0 <= sid <= 102:
            raise ValueError("Invalid Kokoro voice_id")
        # Yield at sentence boundaries so Pipecat can start before the full turn finishes.
        for sentence in re.split(r"(?<=[。！？!?；;])|(?<=\.)\s+|\n+", request.text):
            sentence = sentence.strip()
            for start in range(0, len(sentence), 120):
                part = sentence[start:start + 120]
                try:
                    pcm = self.worker.submit(_generate, part, sid, self.speed).result(timeout=60)
                except BrokenProcessPool:
                    with _load_lock:
                        for key, worker in list(_workers.items()):
                            if worker is self.worker:
                                del _workers[key]
                    self.worker = _get_engine("cpu" if self.device == "auto" else self.device)
                    pcm = self.worker.submit(_generate, part, sid, self.speed).result(timeout=60)
                if pcm:
                    yield AudioPayload(pcm, "pcm_s16le", 24000, 1)

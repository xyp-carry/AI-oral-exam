"""Run python -m tts.test from the project root to check the exam audio path."""

import argparse
import asyncio
import os
import time
import uuid
from pathlib import Path

from .factory import create_tts_backend
from .normalize import AudioNormalizer
from .processor import TTSFrameProcessor
from .types import TTSRequest


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["local", "volcengine", "minimax"], default="local")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=os.getenv("TTS_DEVICE") or "auto")
    parser.add_argument("--speaker")
    parser.add_argument("--text", default="你好，请介绍一下你的项目。")
    parser.add_argument("--output", type=Path, default=Path(f"tts_{uuid.uuid4().hex}.wav"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    settings = {"provider": args.provider, "device": args.device}
    if args.speaker:
        settings["voice_id"] = args.speaker
    backend = create_tts_backend(settings)
    normalizer = AudioNormalizer(sample_rate=32000)
    pcm = bytearray()
    start = time.monotonic()
    try:
        async for payload in backend.synthesize(TTSRequest(args.text)):
            for chunk in normalizer.normalize(payload):
                pcm.extend(chunk.audio)
    finally:
        await backend.close()
    if not pcm:
        raise RuntimeError("TTS returned no audio")
    elapsed = time.monotonic() - start
    TTSFrameProcessor._write_recording(args.output, bytes(pcm), 32000)
    print(f"{args.output} | {len(pcm) / 64000:.2f}s of 32 kHz mono PCM16 in {elapsed:.3f}s")


if __name__ == "__main__":
    asyncio.run(main())

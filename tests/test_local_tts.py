import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from fastapi import HTTPException

from tts import AudioNormalizer, TTSRequest, VolcengineHTTPStreamingBackend
from tts.factory import create_tts_backend, create_tts_backend_from_binding
from tts import kokoro
from tts.kokoro import MODEL_KEY, _get_engine, model_dir


class LocalTTSTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine = Mock()
        self.engine.generate.return_value = SimpleNamespace(
            samples=np.full(960, 0.5, dtype=np.float32), sample_rate=24000
        )
        self.enterContext(patch.object(kokoro, "_engine", self.engine))
        worker = Mock()
        worker.submit.side_effect = lambda fn, *args: Mock(result=lambda timeout: fn(*args))
        self.load = self.enterContext(patch("tts.kokoro._get_engine", return_value=worker))

    async def test_default_and_transport(self):
        with patch.dict(os.environ, {"TTS_DEVICE": ""}):
            backend = create_tts_backend_from_binding(None)
        self.load.assert_called_once_with("auto")
        payloads = [p async for p in backend.synthesize(TTSRequest("你好。请回答！"))]
        self.assertEqual(len(payloads), 2)
        self.engine.generate.assert_called_with(text="请回答！", sid=58, speed=1.0)
        for payload in payloads:
            self.assertEqual((payload.encoding, payload.sample_rate, payload.channels), ("pcm_s16le", 24000, 1))
            chunk, = AudioNormalizer(sample_rate=32000).normalize(payload)
            self.assertEqual((chunk.sample_rate, chunk.channels, len(chunk.audio)), (32000, 1, 2560))
        await backend.close()

    async def test_explicit_local_binding_and_overrides(self):
        binding = {
            "model": {"model_type": "tts", "provider": "local", "provider_model_key": MODEL_KEY,
                      "params": {"speaker": "3", "device": "cpu"}},
            "model_settings": {"speech_rate": 20},
        }
        backend = create_tts_backend_from_binding(binding)
        self.load.assert_called_once_with("cpu")
        self.assertTrue([p async for p in backend.synthesize(TTSRequest("测试"))])
        self.engine.generate.assert_called_once_with(text="测试", sid=3, speed=1.2)
        await backend.close()

    async def test_bound_api_keeps_priority_and_requires_key(self):
        model = {"model_type": "tts", "provider": "volcengine"}
        with self.assertRaisesRegex(ValueError, "TTS_MODEL_API_KEY_REQUIRED"):
            create_tts_backend_from_binding({"model": model})
        backend = create_tts_backend_from_binding({"model": dict(model, model_api_key="test")})
        self.assertIsInstance(backend, VolcengineHTTPStreamingBackend)
        self.load.assert_not_called()
        await backend.close()

    async def test_injected_local_synthesizer(self):
        backend = create_tts_backend(
            {"provider": "local", "sample_rate": 16000},
            local_synthesizer=lambda _: np.zeros(160, dtype=np.float32),
        )
        payload, = [p async for p in backend.synthesize(TTSRequest("你好"))]
        self.assertEqual((payload.encoding, payload.sample_rate), ("pcm_f32le", 16000))
        self.load.assert_not_called()

    def test_device_selection(self):
        with (
            patch("tts.kokoro.local_tts_available", return_value=True),
            patch("tts.kokoro._cuda_available", return_value=False) as available,
            patch("tts.kokoro._load_engine") as load,
        ):
            _get_engine("auto")
            load.assert_called_once_with(model_dir(), "cpu")
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                _get_engine("cuda")
            available.return_value = True
            _get_engine("auto")
            load.assert_called_with(model_dir(), "cuda")
            _get_engine("cpu")
            load.assert_called_with(model_dir(), "cpu")

    def test_readiness_checks_local_files_only_when_unbound(self):
        from AIOralExamSystem.Exam.Examdata.exam_lifecycle_repository import _readiness

        state = dict(
            exam_item_id="item", course_id="course", version=1, item_type="A",
            exam_item_name="Exam", status="active", dimension_scores={"d": 10},
            total_score=10, exam_available_valid_times=60,
            enable_report_analysis=False, use_preset_questions=False,
        )
        connection = Mock()
        roles = [(role, 0, "chat", "active", "owner") for role in ("scorer", "main_judger")]
        connection.execute.return_value.fetchall.return_value = roles
        with patch("tts.kokoro.local_tts_available", return_value=True) as available:
            self.assertTrue(_readiness(connection, state, "owner")["ready"])
            available.return_value = False
            self.assertEqual(_readiness(connection, state, "owner")["missing"], ["TTS_MODEL_REQUIRED"])
            roles.append(("tts", 0, "tts", "active", "owner"))
            self.assertTrue(_readiness(connection, state, "owner")["ready"])
            self.assertEqual(available.call_count, 2)

    async def test_existing_model_test_format(self):
        # Authentication normally connects to MySQL on import.
        with patch.dict(sys.modules, {"Authentication.auth": Mock()}):
            from LLM.url import ModelTestRequest, build_model_config, test_model_response

        req = ModelTestRequest(provider="local", provider_model_key=MODEL_KEY, model_type="tts")
        config = build_model_config(req)
        self.assertEqual(config["model_api_key"], "")
        result = await test_model_response(config)
        self.assertEqual((result["success"], result["audio_chunks"], result["audio_bytes"]), (True, 1, 1920))
        with self.assertRaises(HTTPException):
            build_model_config(req.model_copy(update={"params": {"speaker": "103"}}))
        with self.assertRaises(HTTPException):
            build_model_config(ModelTestRequest(provider="volcengine", provider_model_key="seed-tts-2.0", model_type="tts"))

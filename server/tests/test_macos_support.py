import sys
import threading
from concurrent.futures import ThreadPoolExecutor
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

SERVER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER_DIR))

import asr_server


class BackendSelectionTests(unittest.TestCase):
    def test_apple_silicon_auto_selects_mlx(self):
        self.assertEqual(asr_server.select_qwen_backend({}, "darwin", "arm64"), "mlx")

    def test_intel_mac_auto_selects_pytorch(self):
        self.assertEqual(asr_server.select_qwen_backend({}, "darwin", "x86_64"), "pytorch")

    def test_windows_auto_selects_pytorch(self):
        self.assertEqual(asr_server.select_qwen_backend({}, "win32", "AMD64"), "pytorch")

    def test_explicit_backend_is_preserved(self):
        self.assertEqual(asr_server.select_qwen_backend({"qwen_backend": "pytorch"}, "darwin", "arm64"), "pytorch")
        self.assertEqual(asr_server.select_qwen_backend({"qwen_backend": "mlx"}, "darwin", "arm64"), "mlx")

    def test_unknown_backend_fails_early(self):
        with self.assertRaisesRegex(ValueError, "未知 qwen_backend"):
            asr_server.select_qwen_backend({"qwen_backend": "cuda"})

    def test_remote_mlx_model_id_is_not_rewritten_as_local_path(self):
        factory = Mock()
        with patch.object(asr_server, "MLXQwenCorrector", factory):
            asr_server.create_corrector({
                "qwen_backend": "mlx",
                "mlx_model": "mlx-community/Qwen3-ASR-1.7B-bf16",
                "context": "课堂",
            })
        factory.assert_called_once_with("mlx-community/Qwen3-ASR-1.7B-bf16", "课堂", int8=True)

    def test_local_mlx_model_path_is_resolved_from_project_root(self):
        factory = Mock()
        with patch.object(asr_server, "MLXQwenCorrector", factory):
            asr_server.create_corrector({
                "qwen_backend": "mlx",
                "mlx_model": "server/models/Qwen3-ASR-MLX",
            })
        expected = str((asr_server.ROOT.parent / "server/models/Qwen3-ASR-MLX").resolve())
        self.assertEqual(factory.call_args.args[0], expected)


class MLXCorrectorTests(unittest.TestCase):
    def test_mlx_load_and_inference_share_a_single_thread(self):
        threads = []

        class ThreadBoundModel:
            @classmethod
            def from_pretrained(cls, path):
                threads.append(threading.current_thread())
                return cls()

            def transcribe(self, audio, **kwargs):
                threads.append(threading.current_thread())
                return SimpleNamespace(text="校正")

        with patch.dict(sys.modules, {"qwen3_asr_mlx": SimpleNamespace(Qwen3ASR=ThreadBoundModel)}):
            corrector = asr_server.MLXQwenCorrector("model", "")
            self.addCleanup(corrector.executor.shutdown)
            with ThreadPoolExecutor(max_workers=3) as clients:
                calls = [clients.submit(corrector.correct, asr_server.Session(), bytes(16000))
                         for _ in range(6)]
                self.assertEqual([call.result(timeout=5) for call in calls], ["校正"] * 6)
        self.assertEqual(len(threads), 7)
        self.assertEqual(len(set(threads)), 1)
        self.assertIsNot(threads[0], threading.current_thread())

    def test_pcm_is_normalized_and_context_is_forwarded(self):
        calls = {}

        class FakeQwen3ASR:
            @classmethod
            def from_pretrained(cls, model_path):
                calls["model_path"] = model_path
                return cls()

            def transcribe(self, audio, language, context, max_tokens):
                calls["audio"] = audio
                calls["language"] = language
                calls["context"] = context
                calls["max_tokens"] = max_tokens
                return SimpleNamespace(text="  校正文字  ")

        fake_module = SimpleNamespace(Qwen3ASR=FakeQwen3ASR)
        with patch.dict(sys.modules, {"qwen3_asr_mlx": fake_module}):
            corrector = asr_server.MLXQwenCorrector("model", "基础上下文")
            self.addCleanup(corrector.executor.shutdown)
            session = asr_server.Session(final_text="前一段")
            pcm = (np.full(8000, 16384, dtype="<i2")).tobytes()
            result = corrector.correct(session, pcm)

        self.assertEqual(result, "校正文字")
        self.assertEqual(calls["model_path"], "model")
        self.assertIsNone(calls["language"])
        self.assertEqual(calls["max_tokens"], 128)
        self.assertIn("基础上下文", calls["context"])
        self.assertEqual(calls["context"], "基础上下文")
        self.assertEqual(calls["audio"].dtype, np.float32)
        np.testing.assert_allclose(calls["audio"], 0.5)
        corrector.correct(session, pcm * 40)
        self.assertEqual(calls["max_tokens"], 256)

    def test_prompt_echo_falls_back_to_draft(self):
        model = Mock()
        model.transcribe.return_value = SimpleNamespace(text="中文课堂。准确转写老师原话。")
        module = SimpleNamespace(Qwen3ASR=Mock(from_pretrained=Mock(return_value=model)))
        with patch.dict(sys.modules, {"qwen3_asr_mlx": module}):
            corrector = asr_server.MLXQwenCorrector("model", "中文课堂，准确转写老师原话")
            self.addCleanup(corrector.executor.shutdown)
            self.assertEqual(corrector.correct(asr_server.Session(), bytes(16000)), "")

    def test_short_audio_skips_inference(self):
        model = Mock()
        with patch.dict(sys.modules, {"qwen3_asr_mlx": SimpleNamespace(Qwen3ASR=Mock(from_pretrained=Mock(return_value=model)))}):
            corrector = asr_server.MLXQwenCorrector("model", "上下文")
        result = corrector.correct(asr_server.Session(), np.zeros(1000, dtype="<i2").tobytes())
        self.assertEqual(result, "")
        model.transcribe.assert_not_called()


if __name__ == "__main__":
    unittest.main()

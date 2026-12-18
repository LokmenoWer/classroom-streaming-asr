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
        with patch.object(asr_server, "MLXQwenCorrector") as factory:
            asr_server.create_corrector({
                "qwen_backend": "mlx",
                "mlx_model": "mlx-community/Qwen3-ASR-1.7B-bf16",
                "context": "课堂",
            })
        factory.assert_called_once_with("mlx-community/Qwen3-ASR-1.7B-bf16", "课堂", int8=True)

    def test_local_mlx_model_path_is_resolved_from_project_root(self):
        with patch.object(asr_server, "MLXQwenCorrector") as factory:
            asr_server.create_corrector({
                "qwen_backend": "mlx",
                "mlx_model": "server/models/Qwen3-ASR-MLX",
            })
        expected = str((asr_server.ROOT.parent / "server/models/Qwen3-ASR-MLX").resolve())
        self.assertEqual(factory.call_args.args[0], expected)

    def test_windows_keeps_cuda_and_auto_detects_language(self):
        torch, qwen = Mock(), Mock()
        torch.cuda.is_available.return_value = True
        model = qwen.Qwen3ASRModel.from_pretrained.return_value
        model.transcribe.return_value = [SimpleNamespace(text=" English ")]
        with patch.dict(sys.modules, torch=torch, qwen_asr=qwen), patch.object(sys, "platform", "win32"):
            corrector = asr_server.create_corrector({"context": "课堂"})
            self.assertEqual(corrector.device, "cuda:0")
            self.assertEqual(corrector.correct(asr_server.Session(final_text="上文"), bytes(16000)), "English")
        self.assertIsNone(model.transcribe.call_args.kwargs["language"])
        self.assertIn("上文", model.transcribe.call_args.kwargs["context"])


class MLXCorrectorTests(unittest.TestCase):
    def make_corrector(self, context="", loader=None):
        self.model = Mock()
        module = Mock()
        factory = module.Qwen3ASR.from_pretrained
        factory.return_value = self.model
        factory.side_effect = loader
        with patch.dict(sys.modules, qwen3_asr_mlx=module):
            corrector = asr_server.MLXQwenCorrector("model", context)
        self.addCleanup(corrector.executor.shutdown)
        factory.assert_called_once_with("model")
        return corrector

    def test_mlx_load_and_inference_share_a_single_thread(self):
        threads = []

        def load(path):
            threads.append(threading.current_thread())
            return self.model

        def transcribe(*args, **kwargs):
            threads.append(threading.current_thread())
            return SimpleNamespace(text="校正")

        corrector = self.make_corrector(loader=load)
        self.model.transcribe.side_effect = transcribe
        with ThreadPoolExecutor(max_workers=3) as clients:
            calls = [clients.submit(corrector.correct, asr_server.Session(), bytes(16000))
                     for _ in range(6)]
            self.assertEqual([call.result(timeout=5) for call in calls], ["校正"] * 6)
        self.assertEqual(len(threads), 7)
        self.assertEqual(len(set(threads)), 1)
        self.assertIsNot(threads[0], threading.current_thread())

    def test_pcm_is_normalized_and_context_is_forwarded(self):
        corrector = self.make_corrector("基础上下文")
        self.model.transcribe.return_value = SimpleNamespace(text="  校正文字  ")
        session = asr_server.Session(final_text="前一段")
        pcm = np.full(8000, 16384, dtype="<i2").tobytes()
        self.assertEqual(corrector.correct(session, pcm), "校正文字")
        args, kwargs = self.model.transcribe.call_args
        self.assertEqual(kwargs, dict(language=None, max_tokens=128, context="基础上下文"))
        self.assertEqual(args[0].dtype, np.float32)
        np.testing.assert_allclose(args[0], 0.5)
        corrector.correct(session, pcm * 40)
        self.assertEqual(self.model.transcribe.call_args.kwargs["max_tokens"], 256)

    def test_prompt_echo_falls_back_to_draft(self):
        corrector = self.make_corrector("中文课堂，准确转写老师原话")
        self.model.transcribe.return_value = SimpleNamespace(text="中文课堂。准确转写老师原话。")
        self.assertEqual(corrector.correct(asr_server.Session(), bytes(16000)), "")

    def test_short_audio_skips_inference(self):
        corrector = self.make_corrector()
        self.assertEqual(corrector.correct(asr_server.Session(), bytes(2000)), "")
        self.model.transcribe.assert_not_called()


if __name__ == "__main__":
    unittest.main()

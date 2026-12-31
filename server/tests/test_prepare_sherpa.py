"""Test the CPU-only installer without network access or model dependencies."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import prepare_sherpa as installer


class PrepareSherpaTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.config = self.root / "config.json"
        (self.root / "config.example.json").write_text(
            '{"host":"0.0.0.0","token":"placeholder","port":14514,"qwen_backend":"pytorch",'
            '"streaming_backend":"funasr","context":"lesson"}',
            encoding="utf-8",
        )
        self.output = self.enterContext(patch.object(sys, "stdout", io.StringIO()))
        self.load = self.enterContext(patch.object(installer, "SherpaRecognizer"))
        self.download = self.enterContext(patch.object(installer, "urlopen"))

    def test_presets_download_pinned_files_once_and_verify_existing_cache(self):
        for name, preset in installer.PRESETS.items():
            with self.subTest(name=name):
                self.assertEqual(len(preset.files), 4)
                self.assertEqual(len(preset.revision), 40)
                files = {key: hashlib.sha256(key.encode()).hexdigest() for key in preset.files}
                self.download.reset_mock()
                self.download.side_effect = [io.BytesIO(key.encode()) for key in files]
                target = self.root / "server/models" / Path(preset.repo).name
                with patch.dict(preset.files, files):
                    installer.prepare(self.root, preset=name)
                    settings = self.load.call_args.args[0]
                    self.assertEqual(settings["model"], str(target))
                    parts = ("encoder", "decoder", "joiner", "tokens")
                    self.assertEqual({settings[f"sherpa_{p}"] for p in parts}, set(files))
                    self.assertEqual("int8" in settings["sherpa_decoder"], name == "zh")
                    installer.prepare(self.root, preset=name)
                    self.assertEqual([call.args[0] for call in self.download.call_args_list], [
                        f"https://huggingface.co/{preset.repo}/resolve/{preset.revision}/{key}" for key in files
                    ])
                    tokens = target / "tokens.txt"
                    tokens.write_bytes(b"modified")
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        installer.prepare(self.root, preset=name)
                    self.assertEqual(tokens.read_bytes(), b"modified")

    def test_bad_download_leaves_no_model_or_config(self):
        self.download.side_effect = lambda *a, **kw: io.BytesIO(b"wrong")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            installer.prepare(self.root)
        self.assertEqual(list((self.root / "server/models").iterdir()), [])
        self.load.assert_not_called()
        self.assertFalse(self.config.exists())

    def test_offline_config_uses_loopback_and_keeps_existing_credentials_private(self):
        model = self.root / "流式模型"
        model.mkdir()
        installer.prepare(self.root, model)
        raw = self.config.read_bytes()
        config = json.loads(raw)
        self.assertEqual(config["host"], "127.0.0.1")
        self.assertEqual(config["serverUrl"], "ws://127.0.0.1:14514/ws")
        self.assertNotEqual(config["token"], "placeholder")
        self.assertEqual(config["context"], "lesson")
        if os.name != "nt":
            self.assertEqual(self.config.stat().st_mode & 0o077, 0)
        self.assertEqual(config["streaming_backend"], "sherpa-onnx")
        self.assertEqual(config["streaming_device"], "cpu")
        self.assertEqual(config["qwen_backend"], "none")
        self.assertEqual(config["draft_threads"], 1)
        self.assertEqual(config["sherpa_model_type"], "transducer")
        for kind in ("paraformer", "zipformer2_ctc"):
            installer.prepare(self.root, model, kind)
            self.assertEqual(self.load.call_args.args[0]["sherpa_model_type"], kind)
            self.assertIn(kind, self.output.getvalue())
        self.download.assert_not_called()
        self.assertEqual(self.config.read_bytes(), raw)
        self.assertNotIn(config["token"], self.output.getvalue())

    def test_existing_config_is_preserved_without_reading_the_template(self):
        original = b'{"host":"10.0.0.2","token":"do-not-print-token","streaming_backend":"funasr"}'
        self.config.write_bytes(original)
        (self.root / "config.example.json").unlink()
        installer.prepare(self.root, self.root)
        self.assertEqual(self.config.read_bytes(), original)
        output = self.output.getvalue()
        self.assertNotIn("do-not-print-token", output)
        self.assertNotIn("10.0.0.2", output)
        self.assertIn('"streaming_backend": "sherpa-onnx"', output)
        self.assertIn('"qwen_backend": "none"', output)

    def test_custom_models_require_local_directory_and_successful_load(self):
        with self.assertRaisesRegex(ValueError, "--model"):
            installer.prepare(self.root, model_type="paraformer")
        with self.assertRaisesRegex(ValueError, "目录"):
            installer.prepare(self.root, self.root / "missing")
        self.load.assert_not_called()
        self.load.side_effect = RuntimeError("load failed")
        with self.assertRaisesRegex(RuntimeError, "load failed"):
            installer.prepare(self.root, self.root)
        self.download.assert_not_called()
        self.assertFalse(self.config.exists())

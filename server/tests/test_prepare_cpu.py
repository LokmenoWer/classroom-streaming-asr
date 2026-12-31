"""Exercise CPU deployment without downloading, installing or loading a model."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import prepare_cpu as cpu


class PrepareCpuTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.target = self.root / "tools/speech"
        blob = io.BytesIO()
        with zipfile.ZipFile(blob, "w") as archive:
            for name in ("speech.exe", "ggml.dll", "ggml-base.dll", "ggml-cpu-x64.dll"):
                archive.writestr(name, b"placeholder")
        self.blob = blob.getvalue()

    def test_windows_archive_retains_cpu_dlls_and_does_not_download_twice(self):
        entry = ("windows-x64-vulkan", hashlib.sha256(self.blob).hexdigest())
        with (patch.dict(cpu.ARCHIVES, {("win32", "amd64"): entry}),
              patch.object(cpu, "urlopen", return_value=io.BytesIO(self.blob)) as download):
            binary = cpu.install_speech(self.target, "win32", "AMD64")
            self.assertEqual(binary.name, "speech.exe")
            self.assertTrue((binary.parent / "ggml-cpu-x64.dll").is_file())
            self.assertEqual(cpu.install_speech(self.target, "win32", "AMD64"), binary)
            download.assert_called_once()

    def test_wrong_archive_is_not_installed(self):
        with patch.object(cpu, "urlopen", return_value=io.BytesIO(self.blob)):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                cpu.install_speech(self.target, "linux", "x86_64")
        self.assertFalse(self.target.exists())

    def test_cpu_config_preserves_existing_credentials_and_never_prints_them(self):
        settings = cpu.prepare("speech.cpp", self.root / "模型.gguf", self.target / "speech.exe")
        self.assertEqual(settings["qwen_device"], "cpu")
        self.assertEqual(settings["streaming_device"], "cpu")
        self.assertTrue(1 <= settings["qwen_threads"] <= 4)
        (self.root / "config.example.json").write_text('{"token":"placeholder","port":14514}')
        out = io.StringIO()
        with patch.object(sys, "stdout", out):
            cpu.configure(self.root, settings)
            path = self.root / "config.json"
            initial = path.read_bytes()
            cfg = json.loads(initial)
            self.assertNotEqual(cfg["token"], "placeholder")
            self.assertEqual(cfg["port"], 14514)
            self.assertEqual(cfg["qwen_model"], settings["qwen_model"])
            cpu.configure(self.root, dict(settings, draft_threads=6))
            self.assertEqual(path.read_bytes(), initial)
            self.assertNotIn(cfg["token"], out.getvalue())

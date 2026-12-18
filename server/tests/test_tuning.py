import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tuning

asr = tuning.asr


class TuningTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "config.json"
        self.backup = self.path.with_suffix(".bak")
        self.original = {"token": "private", "port": 1234, "draft_ms": 480, "context": "测试"}
        self.path.write_text(json.dumps(self.original), encoding="utf-8")

    def run_update(self, values=None, expected=None):
        tuning.update(values, expected, self.path, self.backup)
        return json.loads(self.path.read_text(encoding="utf-8"))

    def test_apply_restore_does_not_copy_token_or_revert_other_edits(self):
        applied = self.run_update(tuning.DEFAULTS, self.original)
        self.assertEqual(applied["draft_ms"], 300)
        self.assertEqual(applied["token"], "private")
        self.assertNotIn("private", self.backup.read_text())
        applied["port"] = 5432
        self.path.write_text(json.dumps(applied))
        self.assertEqual(self.run_update(), dict(self.original, port=5432))

    def test_stale_update_and_stale_restore_are_refused(self):
        with self.assertRaises(ValueError):
            self.run_update(tuning.DEFAULTS, {})
        self.run_update(tuning.DEFAULTS, self.original)
        self.path.write_text(json.dumps(self.original))
        with self.assertRaises(ValueError):
            self.run_update()

    def test_multiple_windows_preserve_audio(self):
        for ms in asr.DRAFT_WINDOWS:
            buffer = asr.AudioBuffer({"draft_ms": ms})
            data = bytes(ms*32-2)
            self.assertFalse(list(buffer.feed(data)))
            self.assertEqual(list(buffer.feed(b"xy")), [(data + b"xy", None)])

    def test_rejects_silent_or_short_sample(self):
        for n in (1000, 160000):
            with wave.open(str(self.path), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", ""))
                f.writeframes(bytes(n*2))
            with self.assertRaises(ValueError):
                tuning.sample(self.path)

    def test_selects_stable_profile_and_rejects_overload(self):
        rows = [dict(ms=300, p95=410, threads=4, match=0.9, first=600),
                dict(ms=360, p95=100, threads=2, match=0.85, first=460),
                dict(ms=300, p95=50, threads=1, match=0.4, first=350)]
        rms = np.tile([0.005, 0.03], 500)
        choice = tuning.recommend(rows, rms, 1.2)
        self.assertEqual((choice["draft_ms"], choice["draft_threads"]), (360, 2))
        self.assertGreaterEqual(choice["min_segment_seconds"], 10)
        self.assertGreaterEqual(choice["max_segment_seconds"], 20)
        self.assertGreaterEqual(choice["silence_seconds"], 0.55)
        for candidates, elapsed in [(rows, 8), (rows[:1], 1), ([dict(rows[0], match=0)], 1)]:
            with self.assertRaises(ValueError):
                tuning.recommend(candidates, rms, elapsed)


class ReloadTests(unittest.IsolatedAsyncioTestCase):
    async def test_new_threads_loaded_only_when_idle(self):
        app = object.__new__(asr.AsrServer)
        app.config = {"model": "local", "draft_ms": 300, "draft_threads": 1}
        app.clients = 1
        app.recognizer = Mock(device="cpu")
        with patch.object(asr, "CONFIG_PATH") as path, patch.object(
            asr, "load_config", return_value={"draft_ms": 480, "draft_threads": 2}
        ), patch.object(asr, "StreamingRecognizer") as factory:
            path.is_file.return_value = True
            await app.reload_tuning()
            factory.assert_not_called()
            self.assertEqual(app.config["draft_ms"], 300)
            app.clients = 0
            await app.reload_tuning()
            await app.reload_tuning()
            factory.assert_called_once_with("local", "cpu", 2)
            self.assertEqual(app.config["draft_ms"], 480)

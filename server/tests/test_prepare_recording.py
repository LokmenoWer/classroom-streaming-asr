"""Check local audio import with generated signals only."""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import prepare_recording as importer


class RecordingImportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "讲课 & 讨论.wav"
        self.output = self.root / "review" / "test01.wav"
        self.signal = np.arange(32_001, dtype="<i2")
        sf.write(self.source, self.signal, 16_000, format="WAVEX", subtype="PCM_16")

    def test_streamed_pcm_and_source_are_preserved(self):
        raw = self.source.read_bytes()
        with patch.object(importer, "BLOCK", 997):
            result = importer.prepare(self.source, self.output)
        self.assertEqual(self.source.read_bytes(), raw)
        self.assertEqual(result["source_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(result["samples"], len(self.signal))
        self.assertEqual(result["pcm_sha256"], hashlib.sha256(self.signal.tobytes()).hexdigest())
        with wave.open(str(self.output), "rb") as reader:
            self.assertEqual(reader.getparams()[:4], (1, 2, 16_000, len(self.signal)))
            self.assertEqual(reader.readframes(len(self.signal)), self.signal.tobytes())
        if os.name == "posix":
            self.assertFalse(self.output.stat().st_mode & 0o077)

    def test_never_overwrite_an_existing_file(self):
        before = self.source.read_bytes()
        with self.assertRaises(FileExistsError):
            importer.prepare(self.source, self.source)
        self.assertEqual(self.source.read_bytes(), before)

    def test_partial_output_and_mutated_source_are_not_published(self):
        for duration in (float("nan"), 20.0, 0.0):
            with self.subTest(duration=duration):
                with patch.object(importer, "_decode", return_value=(self.source, duration)):
                    with self.assertRaises(ValueError):
                        importer.prepare(self.source, self.output)
                self.assertFalse(self.output.exists())
        with patch.object(importer, "_file_digest", side_effect=["old", "changed"]):
            with self.assertRaisesRegex(ValueError, "changed"):
                importer.prepare(self.source, self.output)
        self.assertEqual(list(self.output.parent.iterdir()), [])

    @unittest.skipUnless(sys.platform == "darwin" and shutil.which("afconvert"), "macOS only")
    def test_voice_memo_roundtrip_uses_all_channels(self):
        samples = np.arange(48000 * 2)
        tone = np.rint(4000 * np.sin(samples * 2 * np.pi * 440 / 48000)).astype(np.int16)
        for channels in (1, 2):
            with self.subTest(channels=channels):
                data = tone if channels == 1 else np.column_stack((tone * 0, tone))
                sf.write(self.source, data, 48_000, subtype="PCM_16")
                memo = self.root / f"课堂 & 讲义 {channels}.m4a"
                output = self.root / f"{channels}.wav"
                subprocess.run(["/usr/bin/afconvert", str(self.source), str(memo),
                                "-f", "m4af", "-d", "aac", "-b", "64000"], check=True)
                importer.prepare(memo, output)
                with wave.open(str(output), "rb") as reader:
                    self.assertEqual(reader.getparams()[:4], (1, 2, 16_000, 32_000))
                    self.assertGreater(np.frombuffer(reader.readframes(32_000), dtype="<i2").std(), 500)


if __name__ == "__main__":
    unittest.main()

"""Use small local fixtures. No network requests in the installer tests."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import acoustic_model as model
import prepare_acoustic_model as installer


class InstallationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.src = self.base / "local"
        self.src.mkdir()
        self.dest = self.base / "models" / "SenseVoiceSmall"
        fixtures = {"weights": b"fixture", "licence": b"example"}
        for name, data in fixtures.items():
            (self.src / name).write_bytes(data)
        hashes = {name: hashlib.sha256(data).hexdigest() for name, data in fixtures.items()}
        self.enterContext(patch.dict(model.FILES, hashes, clear=True))

    def test_verified_install_is_idempotent_and_preserves_others(self):
        with patch.object(installer, "download") as download:
            installer.install(self.dest, self.src)
            (self.dest / "note").write_bytes(b"keep")
            (self.src / "weights").write_bytes(b"no longer valid")
            installer.install(self.dest)
            download.assert_not_called()
        self.assertEqual((self.dest / "weights").read_bytes(), b"fixture")
        self.assertEqual((self.dest / "note").read_bytes(), b"keep")

    def test_partial_or_invalid_download_is_never_published(self):
        with patch.object(installer, "download", side_effect=lambda name, p: p.write_bytes(b"bad")):
            with self.assertRaises(ValueError):
                installer.install(self.dest)
        self.assertEqual(list(self.dest.parent.iterdir()), [])
        (self.src / "weights").unlink()
        with self.assertRaises(FileNotFoundError):
            installer.install(self.dest, self.src)
        self.assertFalse(self.dest.exists())

    def test_invalid_existing_directory_is_not_replaced(self):
        self.dest.mkdir(parents=True)
        (self.dest / "weights").write_bytes(b"keep")
        with self.assertRaises(ValueError):
            installer.install(self.dest, self.src)
        self.assertEqual((self.dest / "weights").read_bytes(), b"keep")

    def test_read_only_cache_uses_sibling_without_changing_permissions(self):
        self.dest.parent.mkdir()
        with patch.dict(os.environ, MODELSCOPE_CACHE=str(self.dest.parent)), \
             patch.object(model.os, "access", return_value=False):
            self.assertEqual(model.model_folder(), self.base / "models-local" / self.dest.name)
            self.dest.mkdir()
            self.assertEqual(model.model_folder(), self.dest)


if __name__ == "__main__":
    unittest.main()

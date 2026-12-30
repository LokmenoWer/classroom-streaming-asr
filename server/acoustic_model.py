"""Verified local files for the optional Mandarin frame recognizer."""
import hashlib
import os
from pathlib import Path

REVISION = "26eee0565f24dce3224a5f37285ce634de652ef2"
VOCAB = "chn_jpn_yue_eng_ko_spectok.bpe.model"
FILES = {
    "MODEL_LICENSE.md": "43e61671aac902b3b60ca4f86f66c0e2b682f1326140ff3a7a7f602b184d8f91",
    "am.mvn": "29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5",
    VOCAB: "aa87f86064c3730d799ddf7af3c04659151102cba548bce325cf06ba4da4e6a8",
    "config.yaml": "f71e239ba36705564b5bf2d2ffd07eece07b8e3f2bbf6d2c99d8df856339ac19",
    "configuration.json": "02810a7f8e9e8aee10370a265f7e799728ce25b4c00cdbf4602b303ee395a38e",
    "model.pt": "833ca2dcfdf8ec91bd4f31cfac36d6124e0c459074d5e909aec9cabe6204a3ea",
}


def model_folder() -> Path:
    cache = Path(os.getenv("MODELSCOPE_CACHE") or Path(__file__).resolve().parent / "models")
    target = cache / "SenseVoiceSmall"
    if cache.name == "models" and not target.exists():
        # Some older installations use a read-only system cache.
        local = cache.with_name("models-local") / target.name
        if local.exists() or (cache.is_dir() and not os.access(cache, os.W_OK)):
            return local
    return target


def verify_model(folder: Path) -> None:
    for name, sha256 in FILES.items():
        with (folder / name).open("rb") as f:
            digest = hashlib.file_digest(f, "sha256")
        if digest.hexdigest() != sha256:
            raise ValueError(f"SenseVoiceSmall 校验失败，文件 {name}")

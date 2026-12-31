"""Install a streaming Zipformer or reuse a local sherpa-onnx model."""
import argparse
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import secrets
import shutil
import sys
import tempfile
from typing import NamedTuple
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server.sherpa_recognizer import MODEL_TYPES, SherpaRecognizer

ROOT = Path(__file__).resolve().parents[1]


class Preset(NamedTuple):
    repo: str
    revision: str
    files: dict[str, str]


PRESETS = {
    "zh": Preset(
        "csukuangfj/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23",
        "204ad334e2e683fd295359930cc16fc0432a23ac",
        {
            "encoder-epoch-99-avg-1.int8.onnx": "1c556ea57cec304e55ec4b72e52c1cc098bb01476ed7d90f3de939fe126487b1",
            "decoder-epoch-99-avg-1.int8.onnx": "22f123bb8cba9b38974b3df18a3f45e7081f4985ebb2e075d9f21f618c468bbf",
            "joiner-epoch-99-avg-1.int8.onnx": "a7cf9d82757bdcf786059454495a9ca95e4bd7347f72473fc08d794475c36169",
            "tokens.txt": "8b294db9045d6e5f94647f4c1eec1af4da143a75053c399611444b378ff966ac",
        },
    ),
    "zh-en": Preset(
        "csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20",
        "98590b7ed6443e77b714204da2757d75e1a642f4",
        {
            "encoder-epoch-99-avg-1.int8.onnx": "8fa764187a261844f859d7143ebaa563af5d10adfece4c18a8f414c88cba2a9b",
            # The upstream INT8 recipe keeps this decoder in FP32. The INT8
            # decoder produced repeated syllables in Mandarin in streaming mode.
            "decoder-epoch-99-avg-1.onnx": "2e3b5ec371f8899ee6acd829fd753ba45772df57a91bdf37cde3136354e7db7d",
            "joiner-epoch-99-avg-1.int8.onnx": "1ed689c5ed19dbaa725d9d191bb4822b5f4855a39e1ffd28cbc1f340d25b2ee0",
            "tokens.txt": "a8e0e4ec53810e433789b54a5c0134a7eaa2ffca595a6334d54c00da858841d3",
        },
    ),
}


def verify_model(folder, preset):
    for name, expected in preset.files.items():
        with (folder / name).open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != expected:
                raise ValueError(f"{folder / name} 的 SHA-256 校验失败")


def install_model(target, preset):
    """Never merge a partial download into an existing model directory."""
    if target.exists() or target.is_symlink():
        verify_model(target, preset)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir()
        for name in preset.files:
            print(f"正在下载 {name}", flush=True)
            url = f"https://huggingface.co/{preset.repo}/resolve/{preset.revision}/{name}"
            with urlopen(url, timeout=120) as response, (stage / name).open("xb") as out:
                shutil.copyfileobj(response, out)
        verify_model(stage, preset)
        if target.exists() or target.is_symlink():
            verify_model(target, preset)
            return
        stage.rename(target)


def configure(root, settings):
    path = root / "config.json"
    if path.exists() or path.is_symlink():
        print("保留已有 config.json。请合并以下字段，移除旧模型的文件名设置并重启服务。")
        print(json.dumps(settings, ensure_ascii=False, indent=2))
        return

    config = json.loads((root / "config.example.json").read_text(encoding="utf-8"))
    config.update(settings, host="127.0.0.1", token=secrets.token_urlsafe(24),
                  serverUrl=f"ws://127.0.0.1:{config['port']}/ws")
    with open(path, "x", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)) as out:
        json.dump(config, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print("已创建 config.json 和随机令牌，默认仅监听本机。若要从手机连接，请设置 host 和 serverUrl。")


def prepare(root, model=None, model_type="transducer", preset="zh"):
    settings = dict(streaming_backend="sherpa-onnx", streaming_device="cpu", draft_threads=1,
                    qwen_backend="none", sherpa_model_type=model_type)
    if model is None:
        if model_type != "transducer":
            raise ValueError(f"{model_type} 需要用 --model 指定本地模型目录")
        selected = PRESETS[preset]
        model = root / "server/models" / Path(selected.repo).name
        install_model(model, selected)
        # A cache may also contain full-precision or custom files. Use only
        # the specific files that passed the preset's checksum verification.
        for name in selected.files:
            part = Path(name).stem.split("-")[0]
            settings[f"sherpa_{part}"] = name
    elif not model.is_dir():
        raise ValueError(f"找不到本地模型目录：{model}")

    settings["model"] = str(model.resolve())
    SherpaRecognizer(settings)
    configure(root, settings)


def main():
    parser = argparse.ArgumentParser(description="准备纯 CPU 的本地流式识别，无需 PyTorch 或 Qwen")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--model", type=Path, help="使用本地 sherpa-onnx 模型目录，跳过下载")
    options.add_argument("--preset", choices=PRESETS, default="zh", help="下载中文 14M（默认）或中英双语模型")
    parser.add_argument("--model-type", choices=MODEL_TYPES, default="transducer", help="本地模型类型")
    args = parser.parse_args()
    try:
        prepare(ROOT, args.model, args.model_type, args.preset)
    except (OSError, HTTPException, ImportError, ValueError, RuntimeError) as exc:
        parser.error(f"准备失败，未替换已有配置。{exc}")


if __name__ == "__main__":
    main()

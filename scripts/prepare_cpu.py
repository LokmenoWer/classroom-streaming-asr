"""Prepare CPU correction on a server without changing an existing configuration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import secrets
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.20.3"
# SHA-256 of upstream release archives, including the runtime DLLs on Windows.
ARCHIVES = {
    ("win32", "amd64"): ("windows-x64-vulkan", "e4e7c6d9d8e4d136f0dd5227088a5bcbe2f360810c33c42697c047a409d72089"),
    ("linux", "x86_64"): ("linux-x64-cpu", "db12102b1eda51fb257ff3e69117c6247299a7d5a5aaf323a35a2ec7097ae775"),
    ("darwin", "arm64"): ("macos-arm64-metal", "5e572f8b8fa0c000ada1bebea43a8afb4155fc99d570368375d26d4fe4d8ed22"),
}


def install_speech(target, system, machine):
    package = ARCHIVES.get((system, machine.lower()))
    if not package:
        raise ValueError("该平台没有预设的 speech.cpp 发行包，请使用 --worker 指定本地程序")
    binary = "speech.exe" if system == "win32" else "speech"
    if (target / binary).is_file():
        return target / binary
    if target.exists():
        raise ValueError(f"{target} 已存在但缺少 {binary}，请检查安装目录")
    flavor, expected = package
    url = f"https://github.com/nyosegawa/speech.cpp/releases/download/v{VERSION}/speech-{VERSION}-{flavor}.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        archive, stage = Path(tmp) / "speech.zip", Path(tmp) / "speech"
        print(f"正在下载 speech.cpp {VERSION} ({flavor})", flush=True)
        with urlopen(url, timeout=120) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
        with archive.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != expected:
                raise ValueError("speech.cpp 发行包 SHA-256 校验失败")
        with zipfile.ZipFile(archive) as package:
            # The Windows executable loads a CPU-specific DLL beside it.
            package.extractall(stage)
        (stage / binary).chmod(0o755)
        stage.rename(target)
    return target / binary


def prepare(backend, model, worker):
    if backend == "speech.cpp":
        worker = worker or install_speech(ROOT / "tools/speech", sys.platform, platform.machine())
        if not model:
            # The pinned CLI verifies the model against its own catalog and
            # can resume interrupted downloads. It prints the local path.
            path = subprocess.check_output([worker, "pull", "qwen3-asr-0.6b"], encoding="utf-8")
            model = Path(path.strip())
    else:
        if not worker:
            if sys.platform not in ("darwin", "linux"):
                raise ValueError("antirez 构建脚本只支持 Linux 和 macOS。Windows 请使用 speech.cpp")
            worker = ROOT / "tools/qwen_asr_worker"
            if not worker.exists():
                subprocess.run(["bash", ROOT / "scripts/build_qwen_worker.sh"], check=True)
        if not model:
            model = ROOT / "server/models-local/Qwen3-ASR-0.6B"
            subprocess.run([Path(sys.executable).with_name("modelscope"), "download", "--model",
                            "Qwen/Qwen3-ASR-0.6B", "--local_dir", model], check=True)

    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return dict(qwen_backend=backend, qwen_device="cpu", streaming_device="cpu",
                qwen_model=str(model.resolve()), qwen_worker=str(worker.resolve()),
                qwen_threads=max(1, min(4, cpus - 1)), draft_threads=1)


def configure(root, settings):
    path = root / "config.json"
    if path.exists():
        print("保留已有 config.json。如需启用，请合并以下字段并重启服务。")
        print(json.dumps(settings, ensure_ascii=False, indent=2))
        return
    config = json.loads((root / "config.example.json").read_text(encoding="utf-8"))
    config.update(settings, token=secrets.token_urlsafe(24), serverUrl="ws://127.0.0.1:14514/ws")
    with open(path, "x", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("已创建 config.json 和随机令牌，请设置手机可访问的 serverUrl。")


def main():
    parser = argparse.ArgumentParser(description="准备本地 CPU 校正模型，保留已有 config.json")
    parser.add_argument("--backend", choices=["speech.cpp", "antirez"], default="speech.cpp")
    parser.add_argument("--model", type=Path, help="复用本地 GGUF 文件或 antirez 的原版模型目录")
    parser.add_argument("--worker", type=Path, help="复用本地 speech 程序或已编译的 qwen_asr_worker")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    from server.asr_server import close_corrector, create_corrector

    try:
        settings = prepare(args.backend, args.model, args.worker)
        corrector = create_corrector(settings)
        close_corrector(corrector)
        configure(ROOT, settings)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        parser.error(f"准备失败，未替换已有配置。{exc}")


if __name__ == "__main__":
    main()

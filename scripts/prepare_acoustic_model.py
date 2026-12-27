"""Install or check the optional SenseVoiceSmall files. No audio input."""
import argparse
import os
from pathlib import Path
import shutil
import ssl
import sys
import tempfile
from urllib.request import HTTPRedirectHandler, HTTPSHandler, build_opener

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from acoustic_model import FILES, REVISION, model_folder, verify_model


class _HTTPSOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise ValueError("拒绝非 HTTPS 重定向")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(name, dest):
    base = "https://huggingface.co/FunAudioLLM/SenseVoiceSmall/resolve"
    client = build_opener(HTTPSHandler(context=ssl.create_default_context()), _HTTPSOnly())
    with client.open(f"{base}/{REVISION}/{name}", timeout=120) as response, dest.open("xb") as out:
        shutil.copyfileobj(response, out, length=1024 * 1024)


def install(target: Path, source: Path | None = None):
    """Publish only a fully verified directory. Leave existing files intact."""
    if target.exists() or target.is_symlink():
        verify_model(target)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".sensevoice-") as tmp:
        staging = Path(tmp) / "model"
        staging.mkdir(mode=0o700)
        for name in FILES:
            path = staging / name
            if source is None:
                print(f"正在下载 {name}", flush=True)
                download(name, path)
            else:
                shutil.copyfile(source / name, path)
        verify_model(staging)
        if target.exists() or target.is_symlink():
            verify_model(target)
            return
        os.rename(staging, target)


def main():
    parser = argparse.ArgumentParser(description="为 Apple Silicon 本地校正准备可选逐帧模型")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--check", action="store_true", help="仅校验本地文件")
    options.add_argument("--source", type=Path, help="从已有的本地模型目录安装，跳过下载")
    args = parser.parse_args()
    target = model_folder()
    try:
        if args.check:
            verify_model(target)
        else:
            install(target, args.source)
    except (ValueError, OSError) as e:
        parser.error(f"未完成安装或校验。请检查文件和目录权限。{e}")
    print(f"已校验 {target}  {REVISION}")


if __name__ == "__main__":
    main()

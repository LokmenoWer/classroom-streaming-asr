"""Exercise the PR's unmodified CPU backends with public, checksummed assets."""
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import wave

import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
WORK = ROOT / "tools"
OUT = WORK / "results"
OUT.mkdir(exist_ok=True, parents=True)
OFFICIAL = WORK / "Qwen3-ASR-0.6B"
GGUF = WORK / "Qwen3-ASR-0.6B-Q8_0.gguf"
BASE = "https://huggingface.co/Qwen/Qwen3-ASR-0.6B/resolve/5eb144179a02acc5e5ba31e748d22b0cf3e303b0/"
SPEECH = "https://huggingface.co/sakasegawa/Qwen3-ASR-0.6B-GGUF/resolve/e6744a19008a6296a361d58868077101e85d210b/"
SAMPLES = [
    ("https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-ASR-Repo/asr_zh.wav",
     "46dbc998c9d1d48111267c40741dd3200f2e5bcf4075f8c4c97f4451160dce50"),
    ("https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_zh.wav",
     "a1bd32dc78493c123f9625a66deee562aed2895f53fbc39f2cca3be7e6f4f20f"),
]
CLIPS = [WORK / name for name in ("qwen.wav", "funasr.wav", "joined.wav")]


def download(url, target, digest=None):
    target.parent.mkdir(exist_ok=True, parents=True)
    if not target.is_file():
        temp = target.with_suffix(target.suffix + ".part")
        subprocess.run(["curl", "-fsSL", "--retry", "4", "--retry-all-errors", "--connect-timeout", "20",
                        "--max-time", "420", "-o", temp, url], check=True)
        temp.replace(target)
    with target.open("rb") as src:
        actual = hashlib.file_digest(src, "sha256").hexdigest()
    if digest and actual != digest:
        raise ValueError(f"Checksum mismatch: {target} ({actual})")
    print(target.name, target.stat().st_size, actual)


def save(name, data):
    text = json.dumps(data, indent=2)
    (OUT / (name + ".json")).write_text(text + "\n", encoding="utf-8")
    print(text)


def summary(text):
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            print(text, file=f)


def setup():
    from scripts.benchmark_cpu import read_pcm
    if os.name == "nt":
        cpu = subprocess.check_output(["powershell", "-NoProfile", "-Command",
                                       "(Get-CimInstance Win32_Processor)[0].Name"], text=True).strip()
    elif sys.platform == "darwin":
        cpu = platform.machine()
    else:
        cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                   if line.startswith("model name"))
    save("environment", dict(platform=platform.platform(), cpu=cpu, vcpus=os.cpu_count(),
                             ram_bytes=psutil.virtual_memory().total, python=platform.python_version()))
    for (url, sha), target in zip(SAMPLES, CLIPS):
        download(url, target, sha)
    with wave.open(str(CLIPS[2]), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        for path in CLIPS[:2]:
            f.writeframes(read_pcm(path, 15)[0])
    summary(f"### {platform.system()} · {cpu} · {os.cpu_count()} logical CPUs\n\n"
            "Qwen3-ASR 0.6B, 4 threads. Three rounds of two Mandarin WAVs and their concatenation. "
            "Peak RSS sums Python and its worker at each sample, including load and warmup.")


def weights():
    for name in ["config.json", "generation_config.json", "preprocessor_config.json", "tokenizer_config.json",
                 "chat_template.json", "merges.txt", "vocab.json"]:
        download(BASE + name, OFFICIAL / name)
    download(BASE + "model.safetensors", OFFICIAL / "model.safetensors",
             "79d6cbd4c98c7bbffe9db2edac07f56cd6637d0d5944b27f6c2b8353840323ea")


def paraformer():
    prefix = "https://huggingface.co/funasr/paraformer-zh-streaming/resolve/fd2af606b37d7fb8b3b8a218c5be5b07b53ef6ba/"
    for name, sha in {
        "am.mvn": "29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5",
        "config.yaml": "35e6bf41f8c7eaf9a0f787af7fdc8fc5ed75fa8009ade7d3c2f3ef5bce20c648",
        "configuration.json": "1aae0f45e3e503f52512eee4798d241611a44cc732a7a91d2e2d2f65dd9755be",
        "model.pt": "4fdfb48ed4471777c9a511e96a2acae17f77cac9d709cc756634622769192a64",
        "seg_dict": "59a2ef803a3f1648ad03a2e1480db1c1ee0c0d7dc4ef4dbd16cea33944329022",
        "tokens.json": "2b20c2b12572d682afff84ce1c8d560f67b8b32a4c1f21567411d141ed352127",
    }.items():
        download(prefix + name, WORK / "paraformer" / name, sha)


def measure(name):
    service = name.startswith("service-")
    backend = name.removeprefix("service-")
    from scripts.prepare_cpu import install_speech
    config = json.loads((ROOT / "config.example.json").read_text(encoding="utf-8"))
    config.update(qwen_backend=backend, qwen_device="cpu", qwen_model=str(OFFICIAL), qwen_timeout_seconds=120)
    if backend == "speech.cpp":
        worker = install_speech(WORK / "speech", sys.platform, platform.machine())
        download(SPEECH + GGUF.name, GGUF, "416e10c15b4a3d9002bd337d18fc450233fdf68502b6e10d1379d2789838afd0")
        config.update(qwen_model=str(GGUF), qwen_worker=str(worker))
    cfg = WORK / "bench.json"
    cfg.write_text(json.dumps(config), encoding="utf-8")
    cmd = [sys.executable, ROOT / "scripts/benchmark_cpu.py", "--threads", "4", "--config", cfg, *(CLIPS * 3)]
    if service:
        cmd = [sys.executable, Path(__file__).with_name("service.py"), cfg, CLIPS[2]]
    peak, samples = 0, 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, encoding="utf-8") as p:
        root = psutil.Process(p.pid)
        while p.poll() is None:
            try:
                rss = root.memory_info().rss + sum(c.memory_info().rss for c in root.children())
                peak = max(peak, rss)
                samples += 1
            except psutil.NoSuchProcess:
                pass
            time.sleep(.02)
        raw = p.stdout.read()
        if p.returncode:
            raise RuntimeError(f"Benchmark exited with status {p.returncode}")
    result = json.loads(raw)
    if result["device"].lower() != "cpu":
        raise ValueError(result)
    if not service:
        times = result["clip_sec"]
        if len(times) != 9:
            raise ValueError(result)
        result["round_seconds"] = [round(sum(times[i:i+3]), 3) for i in range(0, 9, 3)]
    result.update(peak_rss_bytes=peak, rss_samples=samples,
                  median_round_seconds=statistics.median(result["round_seconds"]))
    save(name, result)
    summary(f"**{name}** · {result['audio_sec']}s audio · {result['inference_sec']}s inference · "
            f"RTF {result['rtf']} · {peak / 2**20:.0f} MiB peak · {result['load_sec']}s load")


if __name__ == "__main__":
    task = sys.argv[1]
    if task == "setup":
        setup()
    elif task == "paraformer":
        paraformer()
    elif task == "weights":
        weights()
    else:
        measure(task)

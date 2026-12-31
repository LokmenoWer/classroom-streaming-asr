"""Time only Qwen correction on a CPU, without printing any transcript."""
import argparse
import json
from pathlib import Path
import sys
import time
from contextlib import redirect_stdout

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def benchmark(config, files, warmup, threads):
    from server import asr_server as asr
    from server.eval_harness import _read_wav_pcm16_slice

    cfg = dict(config, qwen_device="cpu", qwen_threads=threads)
    backend = asr.select_qwen_backend(cfg)
    if backend in ("mlx", "none"):
        raise ValueError("CPU 测速请指定 antirez、speech.cpp 或 pytorch 后端")
    if backend == "pytorch":
        import torch
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
    start = time.perf_counter()
    corrector = asr.create_corrector(cfg)
    try:
        load = time.perf_counter() - start
        pcm, _ = _read_wav_pcm16_slice(warmup or files[0], duration_sec=3)
        corrector.correct(None, pcm)
        durations, times = [], []
        for path in files:
            pcm, seconds = _read_wav_pcm16_slice(path, duration_sec=15)
            if seconds < 0.25:
                raise ValueError("录音过短")
            start = time.perf_counter()
            text = corrector.correct(None, pcm)
            elapsed = time.perf_counter() - start
            if not text.strip():
                raise ValueError("校正结果为空，请检查模型并使用清晰的人声录音")
            durations.append(seconds)
            times.append(elapsed)
        return dict(backend=backend, device=corrector.device, threads=threads, load_sec=round(load, 3),
                    audio_sec=round(sum(durations), 3), inference_sec=round(sum(times), 3),
                    rtf=round(sum(times) / sum(durations), 4), clip_sec=[round(t, 3) for t in times])
    finally:
        asr.close_corrector(corrector)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--threads", type=int, choices=range(1, 17), default=4)
    parser.add_argument("--warmup", type=Path, help="Use the first 3 seconds of a separate WAV to warm up")
    parser.add_argument("wav", type=Path, nargs="+", help="Use the first 15 seconds of each 16 kHz PCM16 WAV")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        result = benchmark(json.loads(args.config.read_text(encoding="utf-8")), args.wav, args.warmup, args.threads)
    print(json.dumps(result, indent=2))

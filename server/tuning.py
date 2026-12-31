"""Local calibration worker. Only tuning keys ever leave the worker."""
import difflib
import gc
import http.client
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

if __package__:
    from . import asr_server as asr
else:
    import asr_server as asr
import numpy as np

DEFAULTS = dict(asr.SEGMENT_DEFAULTS, draft_ms=300, draft_threads=asr.DEFAULT_THREADS)
BACKUP = asr.CONFIG_PATH.with_name(".asr-tuning-backup.json")


def settings(config):
    return {k: config.get(k, v) for k, v in DEFAULTS.items()}


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def update(values=None, expected=None, path=asr.CONFIG_PATH, backup=BACKUP):
    config = json.loads(path.read_text(encoding="utf-8"))
    if expected is not None and config != expected:
        raise ValueError("配置已被其他程序修改，请重新检测。")
    if values is None:
        record = json.loads(backup.read_text(encoding="utf-8"))
        if settings(config) != record["applied"]:
            raise ValueError("调优参数已有新变化，未覆盖当前设置。")
        values = record["previous"]
    else:
        if set(values) != set(DEFAULTS):
            raise ValueError("推荐参数不完整。")
        previous = {k: config[k] for k in DEFAULTS if k in config}
        if settings(config) == values:
            return
        atomic_write(backup, dict(previous=previous, applied=values))
    for key in DEFAULTS:
        if key in values:
            config[key] = values[key]
        else:
            config.pop(key, None)
    atomic_write(path, config)


def sample(path):
    import soundfile as sf
    with sf.SoundFile(path) as f:
        data = f.read(f.samplerate * 45, dtype="float32", always_2d=True).mean(axis=1)
        if f.samplerate != 16000:
            from scipy.signal import resample_poly
            data = resample_poly(data, 16000, f.samplerate)
    if len(data) < 115200 or not np.isfinite(data).all():
        raise ValueError("请选择至少 7.2 秒的有效语音 WAV。")
    frames = data[:len(data)//160*160].reshape(-1, 160)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    if np.percentile(rms, 95) < 0.003:
        raise ValueError("录音音量太低，请换一段清晰的人声。")
    energy = np.convolve(np.minimum(rms, np.percentile(rms, 80)), np.ones(720), "valid")
    start = int(energy.argmax()) * 160
    pcm = np.clip(data[start:start+115200]*32768, -32768, 32767).astype("<i2").tobytes()
    return pcm, rms


def clean(text):
    return re.sub(r"[\W_]", "", text).lower()


def recommend(rows, rms, seconds):
    best_match = max(r["match"] for r in rows)
    if best_match < 0.25:
        raise ValueError("草稿与校正结果差异过大，请换一段清晰的中文讲话录音。")
    usable = [r for r in rows if r["match"] >= best_match - 0.10
              and r["p95"] < r["ms"] and r["first"] < 7700]
    if not usable or seconds >= 7.2:
        raise ValueError("当前负载下无法稳定跟上实时语音，请关闭占用算力的程序后再试。")
    # Prefer low first-output and tail latency. Penalize profiles near saturation.
    def score(r):
        busy = r["p95"] / r["ms"]
        return r["first"] + r["p95"] + 0.5*r["ms"] + max(0, busy-0.6)*3000
    winner = min(usable, key=score)
    floor, voice = np.percentile(rms, [10, 80])
    threshold = float(np.clip(min(floor*2.4, voice*0.45), 0.003, 0.024))
    # Estimate short gaps from the same 10 ms frames used by the server.
    edges = np.diff(np.r_[0, (rms < threshold).astype(int), 0])
    gaps = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    gaps = gaps[(gaps >= 15) & (gaps <= 80)]
    quiet = float(np.clip(np.percentile(gaps, 75)*0.015 if gaps.size else 0.65, 0.55, 0.85))
    defaults = asr.SEGMENT_DEFAULTS
    return dict(draft_ms=winner["ms"], draft_threads=winner["threads"],
                min_segment_seconds=round(min(12.0, max(defaults["min_segment_seconds"], seconds*1.7)), 1),
                max_segment_seconds=round(min(22.0, max(defaults["max_segment_seconds"], seconds*3.5)), 1),
                silence_seconds=round(quiet, 2), silence_threshold=round(threshold, 4))


def event(**fields):
    print("ASR_RESULT " + json.dumps(fields, ensure_ascii=True), flush=True)


def check_idle(cfg):
    # No token or audio is sent. An offline service is fine for calibration.
    conn = http.client.HTTPConnection("127.0.0.1", cfg.get("port", 14514), timeout=0.8)
    try:
        conn.request("GET", "/health")
        response = conn.getresponse()
        if response.status == 200 and json.loads(response.read(4096)).get("clients", 0):
            raise RuntimeError("有客户端正在连接，请在转写结束并断开后再检测。")
    except (OSError, http.client.HTTPException, json.JSONDecodeError):
        pass
    finally:
        conn.close()


def benchmark(path, report=event):
    os.environ.update(HF_HUB_OFFLINE="1", MODELSCOPE_OFFLINE="1")
    cfg = asr.load_config()
    check_idle(cfg)
    if cfg.get("streaming_backend", "funasr").lower() != "funasr" or cfg.get("qwen_backend") == "none":
        raise ValueError("自动调优需要 Paraformer 和校正模型。轻量模式请使用 scripts/benchmark_live_asr.py 测速。")
    pcm, rms = sample(path)
    model = asr.local_draft_model(cfg["model"])
    if not model:
        raise ValueError("未找到本地 Paraformer 模型，请先按 README 准备模型或启动一次服务。")
    report(progress=8, status="正在加载本机校正模型")
    import torch
    selected = asr.select_qwen_backend(cfg)
    if selected == "mlx":
        from huggingface_hub import snapshot_download
        repo = cfg.get("mlx_model", asr.MLX_MODEL)
        if not Path(repo).exists():
            cfg["mlx_model"] = snapshot_download(repo, local_files_only=True)
    elif selected == "pytorch" and cfg.get("qwen_device", "cuda:0").startswith("cuda") and torch.cuda.is_available():
        device = cfg.get("qwen_device", "cuda:0")
        if torch.cuda.mem_get_info(device)[0] < 4 * 1024**3:
            raise ValueError("空闲显存不足 4 GB，请在录音结束后关闭服务再测。")
    torch.set_num_threads(cfg.get("draft_threads", asr.DEFAULT_THREADS))
    corrector = asr.create_corrector(cfg)
    try:
        backend = corrector.device
        if selected == "pytorch" and backend.startswith("cuda"):
            backend += " · " + torch.cuda.get_device_name(corrector.device)
        report(progress=16, status="测量 7.2 秒语音的校正时间", backend=backend)
        corrector.correct(asr.Session(), pcm[:32000])
        start = time.perf_counter()
        reference = clean(corrector.correct(asr.Session(), pcm))
        elapsed = time.perf_counter() - start
    finally:
        asr.close_corrector(corrector)
    del corrector
    gc.collect()
    if len(reference) < 5:
        raise ValueError("校正模型未识别到足够的语音，请换一段中文讲话。")
    report(progress=23, correction=round(elapsed, 2), status="准备草稿测速")
    rows = []
    device = cfg.get("streaming_device", "cpu")
    threads = {cfg.get("draft_threads", asr.DEFAULT_THREADS)}
    if device == "cpu":
        threads.update(min(n, os.cpu_count() or 1) for n in (1, 2, 4))
    for n in sorted(threads):
        check_idle(cfg)
        recognizer = asr.StreamingRecognizer(model, device, n)
        for ms in asr.DRAFT_WINDOWS:
            report(progress=24+int(72*len(rows)/(len(threads)*len(asr.DRAFT_WINDOWS))),
                  status=f"草稿测速 · {n} 线程 / {ms} ms")
            session = asr.Session(audio=asr.AudioBuffer({"draft_ms": ms}))
            recognizer.recognize(session, pcm[:session.audio.stride])
            session.cache.clear()
            times, text, first = [], "", None
            for block, segment in session.audio.feed(pcm, final=True):
                start = time.perf_counter()
                part = recognizer.recognize(session, block, segment is not None)
                text += part
                if segment is None:
                    times.append((time.perf_counter() - start) * 1000)
                    if part and first is None:
                        first = round(len(times) * ms + times[-1])
            match = difflib.SequenceMatcher(None, clean(text), reference).ratio()
            row = dict(ms=ms, threads=n, p95=round(float(np.percentile(times, 95))),
                       first=first or 7700, match=round(match, 3))
            rows.append(row)
            report(row=row)
        del recognizer
        gc.collect()
    check_idle(cfg)
    report(progress=100, status="检测完成", result=recommend(rows, rms, elapsed))


if __name__ == "__main__":
    try:
        benchmark(sys.argv[1])
    except Exception as exc:
        event(error=str(exc)[:300])
        sys.exit(1)

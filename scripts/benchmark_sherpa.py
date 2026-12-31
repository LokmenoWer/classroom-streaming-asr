"""Check a local Sherpa WebSocket server with a mono 16 kHz PCM16 WAV."""
import argparse
import asyncio
import json
import multiprocessing
import secrets
import sys
import tempfile
import time
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

ROOT = Path(__file__).resolve().parents[1]
RATE = 16000


async def replay(uri, source, directory, paced):
    with wave.open(str(source), "rb") as wav:
        if (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) != (RATE, 2, 1):
            raise ValueError("Expected a mono 16 kHz PCM16 WAV")
        pcm = wav.readframes(wav.getnframes())
    if not pcm:
        raise ValueError("Empty audio")
    duration = len(pcm) / (RATE * 2)
    async with connect(uri, max_size=16 << 20) as ws:
        await ws.send(json.dumps(dict(type="start", sample_rate=RATE, channels=1)))
        if json.loads(await ws.recv())["type"] != "ready":
            raise ValueError("Server not ready")
        start = time.perf_counter()

        async def send():
            for pos in range(0, len(pcm), 3200):
                packet = pcm[pos:pos + 3200]
                if paced:
                    deadline = start + (pos + len(packet)) / (RATE * 2)
                    await asyncio.sleep(max(0, deadline - time.perf_counter()))
                await ws.send(packet)
            sent = time.perf_counter()
            await ws.send('{"type":"stop"}')
            return sent

        first = None
        async with asyncio.TaskGroup() as group:
            sender = group.create_task(send())
            while True:
                msg = json.loads(await asyncio.wait_for(ws.recv(), 120))
                now = time.perf_counter()
                if msg["type"] == "error":
                    raise RuntimeError("Recognition failed")
                if msg["type"] == "text" and msg["stage"] == "draft" and msg["draft_text"] and first is None:
                    first = now
                if msg["type"] == "done":
                    break
    stem = directory / msg["recording"]
    text = msg["transcript"]
    if not text.strip() or stem.with_suffix(".txt").read_text(encoding="utf-8") != text:
        raise ValueError("Empty or inconsistent transcript")
    with wave.open(str(stem.with_suffix(".wav")), "rb") as saved:
        if saved.readframes(saved.getnframes()) != pcm:
            raise ValueError("Saved audio mismatch")
    result = dict(audio_sec=duration, wall_sec=round(now - start, 4), chars=len(text))
    if paced:
        result.update(first_draft_ms=None if first is None else round(1000 * (first - start), 1),
                      stop_ms=round(1000 * (now - sender.result()), 1))
    else:
        result.update(rtf=round((now - start) / duration, 5))
    return result


def run_client(uri, source, directory, paced):
    return asyncio.run(replay(uri, source, directory, paced))


async def benchmark(args):
    # Spawn the client separately so it never inherits the loaded model or
    # contributes its audio buffers to the measured server's peak RSS.
    sys.path.insert(0, str(ROOT / "server"))
    import asr_server

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if cfg.get("streaming_backend") != "sherpa-onnx" or cfg.get("qwen_backend") != "none":
        raise ValueError("Select sherpa-onnx and disable Qwen for this benchmark")
    cfg.update(host="127.0.0.1", port=0, token=secrets.token_hex(24))
    original = asr_server.RECORDINGS
    with tempfile.TemporaryDirectory() as temp, ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        directory = Path(temp)
        asr_server.RECORDINGS = directory
        try:
            app = asr_server.AsrServer(cfg)
            async with serve(app.handle, "127.0.0.1", 0) as listener:
                port = listener.sockets[0].getsockname()[1]
                uri = f"ws://127.0.0.1:{port}/ws?token={cfg['token']}"

                async def trial(source, paced=False):
                    return await asyncio.get_running_loop().run_in_executor(
                        pool, run_client, uri, source, directory, paced)

                await trial(args.warmup or args.wav)
                trials = [await trial(args.wav) for _ in range(3)]
                report = dict(unpaced=trials, live=await trial(args.wav, True))
                if sys.platform in ("linux", "darwin"):
                    import resource

                    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    report["server_peak_rss_mib"] = round(peak / (1024 if sys.platform == "linux" else 1024**2), 1)
                return report
        finally:
            asr_server.RECORDINGS = original


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--warmup", type=Path, help="Optional shorter warm-up WAV")
    print(json.dumps(asyncio.run(benchmark(parser.parse_args())), indent=2))

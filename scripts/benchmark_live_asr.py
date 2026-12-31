"""Replay PCM16 WAV over a disposable local V2 connection, at recording speed by default.

Text is opt-in. --include-text records the saved document and
--include-first-pass records the first visible correction of each span.
--include-drafts retains every changed draft, including superseded words.
Model loading, the handshake and post-run file validation are outside the timer.
"""
import argparse
import asyncio
import hashlib
import json
import math
import os
import secrets
import statistics
import struct
import sys
import tempfile
import time
import wave
from contextlib import redirect_stdout
from pathlib import Path

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

ROOT = Path(__file__).resolve().parents[1]
RATE = 16_000
BLOCK = RATE // 10


def _distribution(seconds):
    if not seconds:
        return {"count": 0}
    ms = sorted(x * 1_000 for x in seconds)
    return {
        "count": len(ms),
        "mean": round(statistics.mean(ms), 3),
        "median": round(statistics.median(ms), 3),
        "p95": round(ms[math.ceil(0.95 * len(ms)) - 1], 3),
        "p99": round(ms[math.ceil(0.99 * len(ms)) - 1], 3),
        "max": round(ms[-1], 3),
    }


def _validate(wav):
    if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
        raise ValueError("Expected a mono, 16 kHz, 16-bit PCM WAV")
    if not wav.getnframes():
        raise ValueError("Empty recording")


def _verify_files(directory, session, samples, digest, text):
    if (directory / f"{session}.txt").read_text(encoding="utf-8") != text:
        raise ValueError("The saved text differs from the final document")
    with wave.open(str(directory / f"{session}.wav"), "rb") as wav:
        _validate(wav)
        saved = hashlib.sha256()
        while chunk := wav.readframes(10 * RATE):
            saved.update(chunk)
        if wav.getnframes() != samples or saved.digest() != digest.digest():
            raise ValueError("The saved audio differs from the transmitted PCM")


def _update_digest(digest, seg):
    """Compare visible updates independently of patch grouping, IDs and timings."""
    data = seg["text"].encode("utf-8")
    digest.update(struct.pack("<QQI", seg.get("sample_start", 0), seg["sample_end"], len(data)))
    digest.update(data)


class _Timeline:
    """Time drafts, first corrections, last revisions and explicit finalization."""

    def __init__(self, version, *, include_first_pass=False, include_drafts=False):
        self.version = version
        self.segments = []
        self.patches = 0
        self.sent = []
        self.drafts = []
        self.corrections = []
        self.refreshes = []
        self.draft_ends = []
        self.correction_ends = []
        self.visible_drafts = hashlib.sha256()
        self.visible_corrections = hashlib.sha256()
        self.first_pass = [] if include_first_pass else None
        self.draft_updates = [] if include_drafts else None
        self.refresh_updates = [] if include_drafts else None
        self._last_text = {}
        self._corrected = set()
        self.last_revisions = {}
        self.finalizations = {}
        self.first_at = None

    def apply(self, patch, at):
        start = patch["replace_from_index"]
        end = start + patch["replace_delete_count"]
        if patch["base_version"] != self.version or not 0 <= start <= end <= len(self.segments):
            raise ValueError("V2 patch does not apply to the current document")
        self.version = patch["doc_version"]
        retained = {s["id"] for s in patch["segments"]}
        for old in self.segments[start:end]:
            if old["id"] not in retained:
                self._last_text.pop(old["id"], None)
                self.last_revisions.pop(old["id"], None)
                self.finalizations.pop(old["id"], None)
        self.segments[start:end] = patch["segments"]
        self.patches += 1
        for seg in patch["segments"]:
            key, state, text = seg["id"], seg["state"], seg["text"]
            previous = self._last_text.get(key)
            self._last_text[key] = text
            corrected = state in {"provisional", "suspect", "finalized"}
            speech = seg.get("kind", "speech") == "speech"
            if not speech or not corrected or not text or not seg["sample_end"]:
                self.last_revisions.pop(key, None)
                self.finalizations.pop(key, None)
            # Pause and gap markers can carry printable labels and a time
            # span. They are not recognition events.
            if not speech or not text or not seg["sample_end"]:
                continue
            # A segment can end in the middle of a packet, including the last short one.
            index = (seg["sample_end"] - 1) // BLOCK
            if not 0 <= index < len(self.sent):
                raise ValueError("Patch refers to unsent audio")
            delay = at - self.sent[index]
            if state == "draft" and text != previous:
                self.drafts.append(delay)
                self.draft_ends.append(seg["sample_end"])
                _update_digest(self.visible_drafts, seg)
                if self.draft_updates is not None:
                    self.draft_updates.append([seg.get("sample_start", 0), seg["sample_end"], text])
                if self.first_at is None:
                    self.first_at = at
            if state == "pending_correction" and previous and text != previous:
                self.refreshes.append((seg["sample_end"], delay))
                if self.refresh_updates is not None:
                    self.refresh_updates.append([seg.get("sample_start", 0), seg["sample_end"], text])
            if corrected and key not in self._corrected:
                self.corrections.append(delay)
                self.correction_ends.append(seg["sample_end"])
                _update_digest(self.visible_corrections, seg)
                if self.first_pass is not None:
                    self.first_pass.append([seg.get("sample_start", 0), seg["sample_end"], text])
                self._corrected.add(key)
            if corrected:
                # Metadata-only patches do not postpone the last visible change.
                # A moved cut changes the audio span, even for identical text.
                span = (seg.get("sample_start", 0), seg["sample_end"])
                last = self.last_revisions.get(key)
                if not last or span != last[:2] or text != previous:
                    self.last_revisions[key] = (*span, delay)
                    self.finalizations.pop(key, None)
                if state == "finalized":
                    self.finalizations.setdefault(key, (*span, delay))
                else:
                    self.finalizations.pop(key, None)

    def final_delays(self):
        """Return only surviving speech spans. Saving need not finalize all of them."""
        return {
            name: [(end, delay) for _, end, delay in sorted(records.values())]
            for name, records in (
                ("last_revision_ms", self.last_revisions), ("finalized_ms", self.finalizations),
            )
        }

    def events(self):
        """Export audio offsets and observed delays only, with no speech or text."""
        rows = {
            "draft_ms": zip(self.draft_ends, self.drafts, strict=True),
            "correction_ms": zip(self.correction_ends, self.corrections, strict=True),
            "refresh_ms": self.refreshes,
            **self.final_delays(),
        }
        return {k: [[end, round(sec * 1_000, 3)] for end, sec in pairs] for k, pairs in rows.items()}

    def finish(self, done, samples):
        if (not done["saved"] or not done["complete"] or done["issues"]
                or samples != done["acked_audio_samples"] or samples != done["recognized_samples"]):
            raise ValueError("Incomplete save or unconfirmed audio")
        if (done["doc_version"] != self.version
                or any(s["state"] == "pending_correction" for s in self.segments)
                or done["transcript"] != "".join(s["text"] for s in self.segments)):
            raise ValueError("The client document does not match the final transcript")
        return done["transcript"]


async def replay(ws, wav, directory, *, include_text=False, include_events=False, include_first_pass=False,
                 include_drafts=False, unpaced=False):
    _validate(wav)
    session = "bench_" + secrets.token_hex(8)
    await ws.send(json.dumps(dict(
        type="start", protocol_version=2, lecture_id=session, sample_rate=RATE,
        channels=1, encoding="pcm16", compact_text=True, report_progress=True,
    )))
    ready = json.loads(await asyncio.wait_for(ws.recv(), 60))
    if ready["type"] != "ready" or ready["protocol_version"] != 2:
        raise ValueError("Server did not accept protocol V2")
    trace = _Timeline(ready["doc_version"], include_first_pass=include_first_pass,
                      include_drafts=include_drafts)
    pcm = hashlib.sha256()
    samples = wav.getnframes()
    lag = []
    clock = time.perf_counter
    begin = clock()

    async def send_audio():
        for offset in range(0, samples, BLOCK):
            n = min(BLOCK, samples - offset)
            chunk = wav.readframes(n)
            if len(chunk) != 2 * n:
                raise ValueError("Truncated WAV data")
            pcm.update(chunk)
            deadline = begin + (offset + n) / RATE
            if not unpaced:
                await asyncio.sleep(max(0, deadline - clock()))
            trace.sent.append(clock())
            if not unpaced:
                lag.append(trace.sent[-1] - deadline)
            await ws.send(struct.pack("<4sQ", b"ASR2", offset) + chunk)
            if (offset + n) % (180 * RATE) == 0:
                print(f"Sent {(offset + n) // RATE} s, {len(trace.drafts)} draft updates", file=sys.stderr)
        saved_at = clock()
        await ws.send(json.dumps(dict(type="save", lecture_id=session, final_audio_samples=samples)))
        return saved_at

    async with asyncio.TaskGroup() as tasks:
        sender = tasks.create_task(send_audio())
        while True:
            message = json.loads(await asyncio.wait_for(ws.recv(), 120))
            at = clock()
            if message["type"] == "doc_patch":
                trace.apply(message, at)
            elif message["type"] == "error":
                raise ValueError(f"Server error: {message.get('code')}")
            elif message["type"] == "done":
                text = trace.finish(message, samples)
                break

    _verify_files(directory, session, samples, pcm, text)
    report = {
        "duration_sec": samples / RATE, "samples": samples, "patches": trace.patches,
        "pcm_sha256": pcm.hexdigest(), "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "visible_drafts_sha256": trace.visible_drafts.hexdigest(),
        "first_corrections_sha256": trace.visible_corrections.hexdigest(),
        "wall_sec": round(at - begin, 4), "save_ms": round((at - sender.result()) * 1_000, 3),
        "first_draft_ms": None if trace.first_at is None else round((trace.first_at - begin) * 1_000, 3),
        "send_lag_ms": _distribution(lag), "draft_ms": _distribution(trace.drafts),
        "correction_ms": _distribution(trace.corrections),
        "refresh_ms": _distribution([delay for _, delay in trace.refreshes]),
        **{k: _distribution([v for _, v in rows]) for k, rows in trace.final_delays().items()},
    }
    if unpaced:
        # Backlog timings aren't live caption latencies. Keep only throughput
        # and checks of the resulting recording and document in this mode.
        report = {k: v for k, v in report.items() if not k.endswith("_ms")}
        report.update(unpaced=True, rtf=round((at - begin) * RATE / samples, 5))
    if include_text:
        report["rendered_text"] = text
    if include_drafts:
        report["draft_updates"] = trace.draft_updates
        report["refresh_updates"] = trace.refresh_updates
    if include_first_pass:
        report["first_pass"] = trace.first_pass
    if include_events and not unpaced:
        report["events"] = trace.events()
    return report


async def run(server, config, source, *, include_text=False, include_events=False, include_first_pass=False,
              include_drafts=False, unpaced=False):
    # All writes are directed to an isolated directory. Never use a configured
    # endpoint, port or credential, including when testing an older checkout.
    config = dict(config, token=secrets.token_hex(24), host="127.0.0.1", port=0)
    original = server.RECORDINGS, server.CONFIG_PATH
    with tempfile.TemporaryDirectory() as tmp, wave.open(str(source), "rb") as wav:
        _validate(wav)
        server.RECORDINGS, server.CONFIG_PATH = Path(tmp), Path(tmp) / "config.json"
        app = None
        try:
            start = time.perf_counter()
            app = server.AsrServer(config)
            startup_ms = round((time.perf_counter() - start) * 1_000, 3)
            async with serve(app.handle, "127.0.0.1", 0, ping_interval=None) as listener:
                port = listener.sockets[0].getsockname()[1]
                uri = f"ws://127.0.0.1:{port}/ws?token={config['token']}"
                async with connect(uri, max_queue=512, max_size=16 << 20, ping_interval=None) as ws:
                    report = await replay(
                        ws, wav, Path(tmp), include_text=include_text, include_events=include_events,
                        include_first_pass=include_first_pass, include_drafts=include_drafts, unpaced=unpaced,
                    )
                    report["startup_ms"] = startup_ms
                    return report
        finally:
            server.RECORDINGS, server.CONFIG_PATH = original
            corrector = getattr(app, "corrector", None)
            close = getattr(corrector, "close", None)
            if callable(close):
                close()
            elif getattr(corrector, "executor", None) is not None:
                # Earlier server snapshots had just one MLX worker.
                corrector.executor.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-dir", type=Path, default=ROOT / "server")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--unpaced", action="store_true", help="Send without waiting to measure V2 throughput")
    parser.add_argument("--include-text", action="store_true", help="Include private text for compare_asr.py")
    parser.add_argument("--include-drafts", action="store_true",
                        help="Include all private draft updates for scoring, even superseded hypotheses")
    parser.add_argument("--include-first-pass", action="store_true",
                        help="Include private first corrections and spans for compare_asr.py --first-pass")
    parser.add_argument("--include-events", action="store_true",
                        help="Include [sample_end, latency_ms] pairs for timing comparisons")
    args = parser.parse_args()
    if args.unpaced and args.include_events:
        parser.error("--include-events requires real-time playback")
    if not (args.server_dir / "asr_server.py").is_file():
        parser.error("Expected a V2 server source directory")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    os.environ.setdefault("MODELSCOPE_CACHE", str(ROOT / "server" / "models"))
    sys.path.insert(0, str(args.server_dir.resolve()))
    with redirect_stdout(sys.stderr):
        import asr_server

        result = asyncio.run(run(asr_server, config, args.wav, include_text=args.include_text,
                                 include_events=args.include_events, include_first_pass=args.include_first_pass,
                                 include_drafts=args.include_drafts, unpaced=args.unpaced))
    # This CLI runs the client and the server together in a fresh process.
    # The high-water mark covers model startup but excludes separate workers.
    if sys.platform in ("linux", "darwin"):
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result["process_peak_rss_mib"] = round(peak / (1024 if sys.platform == "linux" else 1024**2), 2)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

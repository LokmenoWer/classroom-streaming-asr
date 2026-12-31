"""Time sequential offline replay with both production models resident."""
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def replay(config, path):
    from scripts.benchmark_cpu import read_pcm
    from server import asr_server as asr

    config.update(model=str(ROOT / "tools/paraformer"), draft_threads=1, qwen_threads=3)
    pcm, seconds = read_pcm(path, 15)
    start = time.perf_counter()
    server = asr.AsrServer(config)
    try:
        load = time.perf_counter() - start
        rounds = []
        for _ in range(4):  # warmup, then three independent replays
            session = asr.Session()
            start = time.perf_counter()
            chunk = 2 * 7680
            for i in range(0, len(pcm), chunk):
                session.draft_text += server.recognizer.recognize(session, pcm[i:i+chunk])
            session.draft_text += server.recognizer.recognize(session, bytes(16000), True)
            middle = time.perf_counter()
            text = server.corrector.correct(pcm, draft=session.draft_text)
            end = time.perf_counter()
            if not session.draft_text.strip() or not text.strip():
                raise ValueError("Empty draft or correction")
            rounds.append((middle - start, end - middle))
        draft = sum(x for x, y in rounds[1:])
        correction = sum(y for x, y in rounds[1:])
        return dict(backend=config["qwen_backend"], device=server.corrector.device, load_sec=round(load, 3),
                    threads="1+3", audio_sec=round(3 * seconds, 3), inference_sec=round(draft + correction, 3),
                    draft_sec=round(draft, 3), correction_sec=round(correction, 3),
                    rtf=round((draft + correction) / (3 * seconds), 4),
                    round_seconds=[round(x + y, 3) for x, y in rounds[1:]])
    finally:
        asr.close_corrector(server.corrector)


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        result = replay(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), Path(sys.argv[2]))
    print(json.dumps(result))

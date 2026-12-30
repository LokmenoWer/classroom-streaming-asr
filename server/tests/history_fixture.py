"""Loopback-only classroom library for client integration and UI tests."""
import argparse
import asyncio
from pathlib import Path
import sys
from unittest.mock import patch

from websockets.asyncio.server import serve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import asr_server as asr  # noqa: E402
from document import DocSegment, LectureDocument  # noqa: E402
from history import HistoryStore  # noqa: E402
from storage import _wav_header, atomic_write_json  # noqa: E402


def seed(folder: Path) -> None:
    fixtures = [
        ("lec_gear", "机械设计基础 · 齿轮传动", True, [
            "今天讲齿轮的几何参数。请在图上标出分度圆、齿顶圆和齿根圆。",
            "在同一个圆上，相邻两齿的对应点之间，沿圆弧量出的距离叫齿距。",
            "课后练习先标尺寸，再写计算过程。记得注明模数和齿数。",
        ]),
        ("lec_history", "中国近现代史 · 课堂讨论", False, [
            "请大家先看看这一页的时间线。", "", "下次课我们继续讨论这个问题。",
        ]),
        ("lec_health", "营养与健康", False, [
            "今天的任务是读懂食品包装背面的营养成分表。", "比较的时候还要注意单位。", "请大家记下这个例子。",
        ]),
        ("lec_design", "设计方法与案例分析", False, [
            "先记录问题发生的场景，再观察使用者的行为。", "请大家画一张草图。", "我们下节课展示设计。",
        ]),
    ]
    for i, (ident, title, starred, texts) in enumerate(fixtures):
        doc = LectureDocument(ident)
        step = 16_000 * 12
        for j, text in enumerate(texts):
            doc.segments.append(DocSegment(id=f"seg_{j+1:04d}", text=text,
                                            state="finalized" if text else "suspect", failed=not text,
                                            sample_start=j * step, sample_end=(j+1) * step))
        doc._record_version_snapshot()
        n = step * len(texts)
        failed = [s.id for s in doc.segments if s.failed]
        data = dict(protocol_version=2, lecture_id=ident, state="saved", processed_samples=n,
                    acked_audio_samples=n, created_at_ms=1798591200000 - 86400000 * i, document=doc.to_dict(),
                    failed_segments=failed, final_complete=not failed,
                    final_issues=["failed_segments:1", f"uncovered_audio:{step}"] if failed else [])
        atomic_write_json(folder / (ident + ".state.json"), data)
        (folder / (ident + ".txt")).write_text(doc.rendered_text(), encoding="utf-8")
        # Repeated low, deterministic test samples, never a live microphone.
        (folder / (ident + ".wav")).write_bytes(_wav_header(n * 2) + bytes((3, 0, 253, 255)) * (n // 2))
        store = HistoryStore(folder)
        common = dict(type="history", protocol_version=2, lecture_id=ident)
        rev = store.handle(dict(common, op="read"))["item"]["revision"]
        store.handle(dict(common, op="update", changes=dict(title=title, starred=starred), revision=rev))


async def run(folder: Path, lifetime: int) -> None:
    folder.mkdir(exist_ok=True, parents=True)
    if any(folder.iterdir()):
        raise SystemExit("Use an empty test directory")
    seed(folder)
    asr.RECORDINGS = folder
    asr.CONFIG_PATH = folder / "unused.json"
    with patch.object(asr, "StreamingRecognizer"), patch.object(asr, "create_corrector"):
        app = asr.AsrServer(dict(model="local", token="library-test-only"))
    app.recognizer.recognize.return_value = "实时草稿"
    app.recognizer.device = app.corrector.device = app.corrector.backend = "fixture"
    app.corrector.correct.return_value = "这是联调录音。"
    async with serve(app.handle, "127.0.0.1", 0, process_request=app.health_request) as listener:
        (folder / "port").write_text(str(listener.sockets[0].getsockname()[1]))
        await asyncio.sleep(lifetime)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--lifetime", type=int, default=60)
    args = parser.parse_args()
    asyncio.run(run(args.folder, args.lifetime))

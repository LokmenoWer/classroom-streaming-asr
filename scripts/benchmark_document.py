"""Benchmark V2 document operations in temporary storage without loading ASR models."""
import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-dir", type=Path, default=Path(__file__).resolve().parents[1] / "server")
    parser.add_argument("--segments", type=int, default=180)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--transcript", type=Path, help="Optional local UTF-8 text, split into equal-sized segments.")
    args = parser.parse_args()
    if args.segments < 2 or args.repeat < 1:
        parser.error("Need at least 2 segments and 1 repetition.")
    sys.path.insert(0, str(args.server_dir))
    from document import LectureDocument
    from storage import LectureStorage

    doc = LectureDocument("benchmark")
    source = args.transcript.read_text(encoding="utf-8") if args.transcript else None
    if source is not None and len(source) < args.segments:
        parser.error("Need at least one character per segment.")
    for i in range(args.segments):
        if source is None:
            text = (f"第{i + 1}题。先看这个函数的倒数，注意自变量的取值范围。"
                    "我们画出图像，分别讨论两个区间上的变化情况，然后代入条件，"
                    "最后再用另一种方法检查计算结果。")
        else:
            start = len(source) * i // args.segments
            end = len(source) * (i + 1) // args.segments
            text = source[start:end]
        doc.update_draft(doc.next_seg_id(), i * 240000, (i + 1) * 240000, text)
    # Keep the edited phrase outside the changing last draft, even for two segments.
    middle = min(args.segments // 2, args.segments - 2)
    offset = sum(len(seg.text) for seg in doc.segments[:middle])
    if source is None:
        target = doc.rendered_text().index("倒数", offset)
        old, new = "倒数", "导数"
    else:
        segment = doc.segments[middle].text
        target = offset + len(segment) // 2
        old = source[target:target + min(2, offset + len(segment) - target)]
        new = "修订" if old != "修订" else "校正"
    last = doc.segments[-1]
    draft_times = []
    for i in range(200):
        base = doc.doc_version
        start = time.perf_counter_ns()
        doc.update_draft(last.id, last.sample_start, last.sample_end + 4800, f"下一题第{i}步")
        draft_times.append(time.perf_counter_ns() - start)

    rendered = doc.rendered_text()
    end = target + len(old)
    op = dict(start=target, end=end, old_text=old, new_text=new,
              left_context=rendered[max(0, target - 8):target], right_context=rendered[end:end + 8])
    expected = rendered[:target] + new + rendered[end:]
    rollback = doc.snapshot_for_rollback()
    edits, saves = [], []
    with tempfile.TemporaryDirectory() as tmp:
        store = LectureStorage(Path(tmp), "benchmark")
        for _ in range(args.repeat):
            doc.restore_from_rollback(rollback)
            start = time.perf_counter_ns()
            status, _ = doc.apply_client_edit("correction", base, [op])
            edits.append(time.perf_counter_ns() - start)
            assert status == "applied" and doc.rendered_text() == expected
            start = time.perf_counter_ns()
            store.save_state({"document": doc.to_dict()}, doc.rendered_text())
            saves.append(time.perf_counter_ns() - start)
        state_bytes = store.state_path.stat().st_size
        assert LectureDocument.from_dict(store.load_state()["document"]).rendered_text() == expected
        store.close()

    print(json.dumps({
        "source": "local" if source is not None else "synthetic",
        "segments": args.segments, "characters": len(rendered), "repeat": args.repeat,
        "draft_median_us": statistics.median(draft_times) / 1000,
        "late_edit_median_ms": statistics.median(edits) / 1e6,
        "save_median_ms": statistics.median(saves) / 1e6, "state_bytes": state_bytes,
    }, indent=2))


if __name__ == "__main__":
    main()

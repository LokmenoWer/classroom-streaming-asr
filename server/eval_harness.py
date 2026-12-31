"""Measure transcript errors and sentence boundaries, or replay local audio."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
import wave
from bisect import bisect_left
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from rapidfuzz.distance import Levenshtein

if __package__:
    from .audio import AudioBuffer, SAMPLE_RATE, SegmentCutInfo
    from .corrector_engine import CorrectorEngine, stitch_overlap_texts
    from .document import LectureDocument
    from .semantic import (
        _ends_with_abbreviation,
        assess_completeness,
        check_term_risk,
        decide_boundary,
        decide_pause_continuation,
        extract_domain_terms,
        split_sentences_preserve_open_tail,
    )
else:
    from audio import AudioBuffer, SAMPLE_RATE, SegmentCutInfo
    from corrector_engine import CorrectorEngine, stitch_overlap_texts
    from document import LectureDocument
    from semantic import (
        _ends_with_abbreviation,
        assess_completeness,
        check_term_risk,
        decide_boundary,
        decide_pause_continuation,
        extract_domain_terms,
        split_sentences_preserve_open_tail,
    )


@dataclass
class BoundaryEvalStats:
    ref_boundaries: int = 0
    hyp_boundaries: int = 0
    false_splits: int = 0
    missed_splits: int = 0

    @property
    def false_split_rate(self) -> float:
        return self.false_splits / max(1, self.hyp_boundaries)

    @property
    def missed_split_rate(self) -> float:
        return self.missed_splits / max(1, self.ref_boundaries)


@dataclass
class EvalMetrics:
    reference_chars: int | None = None
    character_errors: int | None = None
    cer: float | None = None
    false_splits: int = 0
    false_split_rate: float = 0.0
    missed_splits: int = 0
    missed_split_rate: float = 0.0
    correct_fixes: int = 0
    wrong_fixes: int = 0
    slices: dict[str, dict[str, Any]] = field(default_factory=dict)
    first_token_latency_p50_ms: float | None = None
    first_token_latency_p95_ms: float | None = None
    time_to_finalization_p50_ms: float | None = None
    time_to_finalization_p95_ms: float | None = None
    latency_measured: bool = False
    oscillations_per_span: dict[str, int] = field(default_factory=dict)
    total_oscillations: int = 0
    offline_catchup_ms: float = 0.0
    scenarios_passed: int = 0
    scenarios_total: int = 0
    scenario_results: list[dict[str, Any]] = field(default_factory=list)


def _norm_char_positions(text: str) -> tuple[str, dict[int, str]]:
    """Map normalized character boundary index -> terminal punctuation marker if present.

    Ignores decimal points (3.14), ellipses (...), and common abbreviations (e.g., Dr., Fig.).
    """
    chars: list[str] = []
    markers: dict[int, str] = {}
    length = len(text)
    for idx, ch in enumerate(text):
        if ch.isalnum() or ch in "+-%=×÷±<>≥≤≠*/^":
            chars.extend(ch.lower())
        elif ch in "−％":
            chars.append("-" if ch == "−" else "%")
        elif ch == ".":
            prev_ch = text[idx - 1] if idx > 0 else ""
            next_ch = text[idx + 1] if idx + 1 < length else ""
            if next_ch.isdigit() and prev_ch != ".":
                chars.append(ch)
                continue
            if prev_ch == "." or next_ch == ".":
                continue
            if _ends_with_abbreviation(text[max(0, idx - 12):idx + 1]):
                continue
            markers[len(chars)] = "TERM"
        elif ch in "。！？!?\n":
            pos = len(chars)
            markers[pos] = "\n" if ch == "\n" else "TERM"
    return "".join(chars), markers


def _evaluate_single_boundary(reference: str, hypothesis: str) -> BoundaryEvalStats:
    ref_norm, ref_markers = _norm_char_positions(reference)
    hyp_norm, hyp_markers = _norm_char_positions(hypothesis)

    # Project markers only along aligned characters. Missing sentences
    # must still count as misses, including a completely empty hypothesis.
    if ref_norm == hyp_norm:
        matched = len(ref_markers.keys() & hyp_markers.keys())
    else:
        matched = 0
        for tag, r1, r2, h1, _ in Levenshtein.opcodes(ref_norm, hyp_norm):
            if tag in ("equal", "replace"):
                matched += sum(
                    pos in ref_markers and h1 + pos - r1 in hyp_markers
                    for pos in range(r1 + 1, r2 + 1)
                )
    false_splits = len(hyp_markers) - matched
    missed_splits = len(ref_markers) - matched
    return BoundaryEvalStats(
        ref_boundaries=len(ref_markers),
        hyp_boundaries=len(hyp_markers),
        false_splits=false_splits,
        missed_splits=missed_splits,
    )


def evaluate_boundaries(reference: str | Sequence[str], hypothesis: str) -> BoundaryEvalStats:
    """Measure false splits (误断) and missed splits (漏断) preserving punctuation.

    Accepts either a single reference string or a sequence of acceptable reference variants,
    selecting the variant that minimizes (false_splits + missed_splits).
    """
    if isinstance(reference, str):
        return _evaluate_single_boundary(reference, hypothesis)
    variants = list(reference)
    if not variants:
        raise ValueError("reference variants must not be empty")
    candidates = [_evaluate_single_boundary(ref, hypothesis) for ref in variants]
    return min(candidates, key=lambda s: (s.false_splits + s.missed_splits, s.false_splits, s.missed_splits))


def _character_metrics(reference: str, hypothesis: str) -> dict[str, int | float | None]:
    """Exact normalized character error rate, including insertions and deletions."""
    ref, _ = _norm_char_positions(reference)
    hyp, _ = _norm_char_positions(hypothesis)
    errors = Levenshtein.distance(ref, hyp)
    return {
        "reference_chars": len(ref),
        "character_errors": errors,
        "cer": errors / len(ref) if ref else None,
    }


def evaluate_word_fixes(
    reference: str, draft: str, corrected: str
) -> tuple[int, int]:
    """Count correct fixes (改对) vs wrong fixes (误改) by evaluating each change hunk independently."""
    ref_n, _ = _norm_char_positions(reference)
    drf_n, _ = _norm_char_positions(draft)
    cor_n, _ = _norm_char_positions(corrected)
    if drf_n == cor_n:
        return 0, 0

    drf_ref_opcodes = Levenshtein.opcodes(drf_n, ref_n).as_list()
    ends = [op[2] for op in drf_ref_opcodes]

    def _project_to_ref(d1: int, d2: int) -> str:
        r_start: int | None = None
        r_end: int | None = None
        for i in range(bisect_left(ends, d1), len(drf_ref_opcodes)):
            tag, i1, i2, j1, j2 = drf_ref_opcodes[i]
            if i1 > d2:
                break
            if d1 == d2:
                if tag != "equal":
                    return ref_n[j1:j2]
                continue
            if i2 <= d1 or i1 >= d2:
                continue
            if tag == "equal" or (i2 - i1) == (j2 - j1):
                cand_s = j1 + (max(d1, i1) - i1)
                cand_e = j1 + (min(d2, i2) - i1)
            else:
                cand_s = j1
                cand_e = j2
            r_start = cand_s if r_start is None else min(r_start, cand_s)
            r_end = cand_e if r_end is None else max(r_end, cand_e)
        if r_start is None or r_end is None:
            return ""
        return ref_n[r_start:r_end]

    correct_fixes = 0
    wrong_fixes = 0
    for tag, d1, d2, c1, c2 in Levenshtein.opcodes(drf_n, cor_n):
        if tag == "equal":
            continue
        d_span = drf_n[d1:d2]
        c_span = cor_n[c1:c2]
        r_span = _project_to_ref(d1, d2)
        if Levenshtein.distance(c_span, r_span) < Levenshtein.distance(d_span, r_span):
            correct_fixes += 1
        else:
            wrong_fixes += 1
    return correct_fixes, wrong_fixes


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return round(float(np.percentile(values, q)), 2)


async def _run_synthetic_async() -> EvalMetrics:
    results: list[dict[str, Any]] = []
    first_token_latencies: list[float] = []
    finalization_latencies: list[float] = []
    oscillations: dict[str, int] = {}
    total_false_splits = 0
    total_missed_splits = 0
    total_ref_bounds = 0
    total_hyp_bounds = 0
    total_correct_fixes = 0
    total_wrong_fixes = 0

    slices: dict[str, dict[str, Any]] = {
        "numbers": {"passed": 0, "total": 0},
        "negation": {"passed": 0, "total": 0},
        "domain_terms": {"passed": 0, "total": 0},
        "real_repetition": {"passed": 0, "total": 0},
        "long_sentences": {"passed": 0, "total": 0},
    }

    # --- Scenario 1: Edit while listening (user corrects 倒数 -> 导数 during Qwen refine) ---
    doc1 = LectureDocument()
    doc1.update_draft("seg_0001", 0, SAMPLE_RATE * 4, "求这个函数的倒数")
    # Simulate user editing draft while Qwen is running.
    edit_status, _ = doc1.apply_client_edit(
        "fix1", doc1.doc_version,
        [{"start": 6, "end": 8, "old_text": "倒数", "new_text": "导数"}],
    )

    async def qwen1(pcm: bytes, hint: str | None) -> tuple[str, bool, bool]:
        if hint and ("切线" in hint or "斜率" in hint):
            return "求这个函数的导数。", False, False
        return "求这个函数的倒数。", False, False

    eng1 = CorrectorEngine(doc1, qwen1, lambda s, e: bytes((e - s) * 2))
    await eng1.on_segment_cut(
        "seg_0001", bytes(SAMPLE_RATE * 8), "求这个函数的倒数",
        SegmentCutInfo(0, SAMPLE_RATE * 4, "silence", 0.7, True, 0.8),
    )
    doc1.update_draft("seg_0002", SAMPLE_RATE * 4, SAMPLE_RATE * 8, "也就是切线的斜率")

    async def qwen1_seg2(pcm: bytes, hint: str | None) -> tuple[str, bool, bool]:
        if len(pcm) == SAMPLE_RATE * 8 and hint and "切线" in hint:
            return "求这个函数的导数。", False, False
        return "也就是切线的斜率。", False, False

    eng1.correct_fn = qwen1_seg2
    await eng1.on_segment_cut(
        "seg_0002", bytes(SAMPLE_RATE * 8), "也就是切线的斜率",
        SegmentCutInfo(SAMPLE_RATE * 4, SAMPLE_RATE * 8, "silence", 0.7, True, 0.8),
    )
    await eng1.drain()
    oscillations.update({f"s1:{k}": v for k, v in eng1.oscillation_counts.items()})

    s1_text = doc1.rendered_text()
    s1_ok = edit_status == "applied" and "导数" in s1_text and "倒数" not in s1_text
    cf, wf = evaluate_word_fixes("求这个函数的导数。也就是切线的斜率。", "求这个函数的倒数。也就是切线的斜率。", s1_text)
    total_correct_fixes += cf
    total_wrong_fixes += wf
    slices["domain_terms"]["total"] += 1
    slices["domain_terms"]["passed"] += int(s1_ok)
    results.append({"scenario": "edit_while_listening", "passed": s1_ok, "text": s1_text})

    # --- Scenario 2: Same opening, two continuations ---
    d_cont = decide_boundary("我们先看这个函数。", "的图像")
    d_split = decide_boundary("我们先看这个函数", "它有两个零点")
    joined_ref = "我们先看这个函数的图像。"
    split_ref = "我们先看这个函数。它有两个零点。"
    joined_hyp = (d_cont.merged_text or "") + "。" if d_cont.action == "continue_join" else "我们先看这个函数。的图像。"
    split_hyp = "我们先看这个函数。它有两个零点。" if d_split.action == "new_sentence" and d_split.insert_period else "我们先看这个函数它有两个零点。"
    b1 = evaluate_boundaries(joined_ref, joined_hyp)
    b2 = evaluate_boundaries(split_ref, split_hyp)
    total_false_splits += b1.false_splits + b2.false_splits
    total_missed_splits += b1.missed_splits + b2.missed_splits
    total_ref_bounds += b1.ref_boundaries + b2.ref_boundaries
    total_hyp_bounds += b1.hyp_boundaries + b2.hyp_boundaries
    s2_ok = d_cont.action == "continue_join" and d_cont.retract_period and d_split.action == "new_sentence" and d_split.insert_period
    results.append({
        "scenario": "same_opening_two_continuations",
        "passed": s2_ok,
        "continue_action": d_cont.action,
        "split_action": d_split.action,
    })

    # --- Scenario 3: Long silence blackboard pause ---
    doc3 = LectureDocument()
    doc3.update_draft("seg_0001", 0, SAMPLE_RATE * 4, "函数在零点的值是3")
    doc3.update_draft("seg_0002", SAMPLE_RATE * 4, SAMPLE_RATE * 7, "第一个条件是")

    async def qwen3(pcm: bytes, hint: str | None) -> tuple[str, bool, bool]:
        if len(pcm) == SAMPLE_RATE * 8:
            return "函数在零点的值是3。", False, False
        return "第一个条件是。", False, False

    eng3 = CorrectorEngine(doc3, qwen3, lambda s, e: bytes((e - s) * 2))
    await eng3.on_segment_cut(
        "seg_0001", bytes(SAMPLE_RATE * 8), "函数在零点的值是3",
        SegmentCutInfo(0, SAMPLE_RATE * 4, "silence", 0.7, True, 0.75),
    )
    await eng3.on_segment_cut(
        "seg_0002", bytes(SAMPLE_RATE * 6), "第一个条件是",
        SegmentCutInfo(SAMPLE_RATE * 4, SAMPLE_RATE * 7, "silence", 0.8, True, 0.65),
    )
    vp_before = doc3.get_segment("seg_0001").valid_passes
    await eng3.on_long_silence(16.0)
    s3_seg1 = doc3.get_segment("seg_0001")
    s3_seg2 = doc3.get_segment("seg_0002")
    s3_ok = (
        s3_seg1.state == "finalized"
        and s3_seg1.valid_passes == vp_before
        and s3_seg2.state != "finalized"
        and not s3_seg2.text.endswith("。")
        and check_term_risk(s3_seg1.text).has_number
    )
    slices["numbers"]["total"] += 1
    slices["numbers"]["passed"] += int("3" in s3_seg1.text)
    results.append({"scenario": "long_silence_blackboard_pause", "passed": s3_ok, "text": doc3.rendered_text()})

    # --- Scenario 4: Manual pause continuation / topic shift / user edit ---
    p_merge = decide_pause_continuation("如果这个函数", "在零点连续，那么它有界。")
    p_shift = decide_pause_continuation("如果这个函数", "接下来我们看第二题。")
    p_user = decide_pause_continuation("如果这个函数", "在零点连续，那么它有界。", user_closed_boundary=True)
    # Negation slice check.
    neg_risk = check_term_risk("这个结论不是唯一的")
    cleft_ok = assess_completeness("这是正确的").status == "complete" and assess_completeness("这不是正确的").status == "complete"
    slices["negation"]["total"] += 1
    slices["negation"]["passed"] += int(neg_risk.has_negation and cleft_ok)
    s4_ok = p_merge.merge and (not p_shift.merge) and (not p_user.merge) and neg_risk.has_negation
    results.append({
        "scenario": "manual_pause_continuation_shift_user_edit",
        "passed": s4_ok,
        "merge": p_merge.merge,
        "shift": p_shift.merge,
        "user_closed": p_user.merge,
    })

    # --- Scenario 5: Offline edit + pause + resume + duplicate-ack + real repetition + long sentence ---
    catchup_start = time.perf_counter()
    # Real repetition preservation in disjoint audio.
    rep_chunk_ok = stitch_overlap_texts("今天强调这个很重要，这个很重要。", "下面继续讲第二点。") == "今天强调这个很重要，这个很重要。下面继续讲第二点。"
    slices["real_repetition"]["total"] += 1
    slices["real_repetition"]["passed"] += int(rep_chunk_ok)

    # Long sentence (>20s) chunking & overlap stitching check.
    doc5 = LectureDocument()
    long_samples = SAMPLE_RATE * 32  # 32s > 20s max_relisten_seconds
    doc5.update_draft("seg_0001", 0, long_samples, "第一部分介绍函数连续性，第二部分证明介值定理")
    chunk_calls: list[int] = []

    async def qwen5(pcm: bytes, hint: str | None) -> tuple[str, bool, bool]:
        chunk_calls.append(len(pcm))
        if len(chunk_calls) == 1:
            return "第一部分介绍函数连续性，第二部分证明", False, False
        return "第二部分证明介值定理。", False, False

    eng5 = CorrectorEngine(doc5, qwen5, lambda s, e: bytes((e - s) * 2), config={"max_relisten_seconds": 20.0, "relisten_overlap_seconds": 2.5})
    long_res, _, long_failed = await eng5._transcribe_span(0, long_samples, None)
    long_ok = (not long_failed) and len(chunk_calls) >= 2 and long_res.count("第二部分证明") == 1 and "介值定理" in long_res
    slices["long_sentences"]["total"] += 1
    slices["long_sentences"]["passed"] += int(long_ok)

    # Pause barrier respected.
    doc5.record_pause_marker("pause1", SAMPLE_RATE * 10, "manual")
    barrier_blocked = eng5._crosses_barrier(SAMPLE_RATE * 8, SAMPLE_RATE * 12)
    catchup_ms = (time.perf_counter() - catchup_start) * 1000.0
    s5_ok = rep_chunk_ok and long_ok and barrier_blocked
    results.append({
        "scenario": "offline_edit_pause_resume_long_repetition",
        "passed": s5_ok,
        "chunk_calls": len(chunk_calls),
        "long_stitched": long_res,
        "barrier_blocked": barrier_blocked,
    })

    passed_count = sum(1 for r in results if r["passed"])
    return EvalMetrics(
        false_splits=total_false_splits,
        false_split_rate=round(total_false_splits / max(1, total_hyp_bounds), 4),
        missed_splits=total_missed_splits,
        missed_split_rate=round(total_missed_splits / max(1, total_ref_bounds), 4),
        correct_fixes=total_correct_fixes,
        wrong_fixes=total_wrong_fixes,
        slices=slices,
        first_token_latency_p50_ms=_pct(first_token_latencies, 50),
        first_token_latency_p95_ms=_pct(first_token_latencies, 95),
        time_to_finalization_p50_ms=_pct(finalization_latencies, 50),
        time_to_finalization_p95_ms=_pct(finalization_latencies, 95),
        latency_measured=bool(first_token_latencies or finalization_latencies),
        oscillations_per_span=oscillations,
        total_oscillations=sum(oscillations.values()),
        offline_catchup_ms=round(catchup_ms, 3),
        scenarios_passed=passed_count,
        scenarios_total=len(results),
        scenario_results=results,
    )


def run_synthetic_benchmark() -> EvalMetrics:
    """Run the built-in deterministic 5-scenario classroom benchmark."""
    return asyncio.run(_run_synthetic_async())


def _check_wav(wf: wave.Wave_read) -> None:
    if wf.getsampwidth() != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sampwidth={wf.getsampwidth()}")
    if wf.getframerate() != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE}Hz WAV, got {wf.getframerate()}Hz")


def _read_mono(wf: wave.Wave_read, frames: int) -> bytes:
    raw = wf.readframes(frames)
    channels = wf.getnchannels()
    if channels == 1:
        return raw
    return np.frombuffer(raw, dtype="<i2").reshape(-1, channels)[:, 0].tobytes()


def _count_segments(wav_path: Path) -> int:
    # Bound both the input and float32 energy buffers for full-length lectures.
    buf = AudioBuffer()
    count = 0
    with wave.open(str(wav_path), "rb") as wf:
        _check_wav(wf)
        while pcm := _read_mono(wf, SAMPLE_RATE):
            count += sum(seg is not None for _, seg in buf.feed(pcm))
    return count + sum(seg is not None for _, seg in buf.feed(b"", final=True))


def evaluate_wav_and_reference(
    wav_path: Path,
    ref_path: Path,
    hyp_path: Path | None = None,
    *,
    hypothesis_text: str | None = None,
) -> EvalMetrics:
    """Evaluate a local WAV file against a reference transcript and explicit hypothesis."""
    if hypothesis_text is not None:
        hypothesis = hypothesis_text
    elif hyp_path is not None and hyp_path.is_file():
        hypothesis = hyp_path.read_text(encoding="utf-8")
    else:
        raise ValueError("Missing hypothesis: provide an existing hyp_path or explicit hypothesis_text.")
    reference = ref_path.read_text(encoding="utf-8")
    segment_count = _count_segments(wav_path)
    bstats = evaluate_boundaries(reference, hypothesis)
    chars = _character_metrics(reference, hypothesis)
    boundaries_exact = bstats.false_splits == 0 and bstats.missed_splits == 0
    passed = boundaries_exact and chars["character_errors"] == 0
    domain_terms = extract_domain_terms(reference)
    risk = check_term_risk(reference, domain_terms)
    sentences = split_sentences_preserve_open_tail(reference)
    return EvalMetrics(
        **chars,
        false_splits=bstats.false_splits,
        false_split_rate=round(bstats.false_split_rate, 4),
        missed_splits=bstats.missed_splits,
        missed_split_rate=round(bstats.missed_split_rate, 4),
        slices={
            "numbers": {"present": risk.has_number},
            "negation": {"present": risk.has_negation},
            "domain_terms": {"count": len(domain_terms)},
            "segments": {"count": segment_count},
            "sentences": {"count": len(sentences)},
        },
        scenarios_passed=int(passed),
        scenarios_total=1,
        scenario_results=[{
            "scenario": "wav_reference",
            "wav": str(wav_path),
            "segments_cut": segment_count,
            "boundaries_exact": boundaries_exact,
            "passed": passed,
        }],
    )


def _read_wav_pcm16_slice(
    wav_path: Path,
    *,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
) -> tuple[bytes, float]:
    """Read a mono 16kHz PCM16 slice from a WAV file, returning (pcm_bytes, actual_duration_sec)."""
    with wave.open(str(wav_path), "rb") as wf:
        _check_wav(wf)
        framerate = wf.getframerate()
        total_frames = wf.getnframes()
        start_frame = max(0, min(total_frames, int(round(start_sec * framerate))))
        if duration_sec is not None and duration_sec > 0:
            end_frame = min(total_frames, start_frame + int(round(duration_sec * framerate)))
        else:
            end_frame = total_frames
        wf.setpos(start_frame)
        raw = _read_mono(wf, max(0, end_frame - start_frame))
    actual_dur = len(raw) / (2 * SAMPLE_RATE)
    return raw, actual_dur


async def _run_real_wav_async(
    wav_path: Path,
    *,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Replay a WAV slice through the configured streaming and correction backends."""
    import os
    from types import SimpleNamespace

    if __package__:
        from . import asr_server
        from .audio import FRAME_BYTES
    else:
        import asr_server
        from audio import FRAME_BYTES

    pcm, actual_duration_sec = _read_wav_pcm16_slice(
        wav_path, start_sec=start_sec, duration_sec=duration_sec
    )
    if not pcm:
        raise ValueError(f"Empty WAV slice from {wav_path} (start_sec={start_sec}, duration_sec={duration_sec})")

    root_dir = Path(__file__).resolve().parent
    os.environ.setdefault("MODELSCOPE_CACHE", str(root_dir / "models"))
    config = (
        asr_server.load_config() if config_path is None
        else json.loads(config_path.read_text(encoding="utf-8"))
    )

    doc = LectureDocument(lecture_id=f"eval_{wav_path.stem}")
    buf = AudioBuffer(config)
    draft_session = SimpleNamespace(cache={}, audio=buf, final_text="")

    qwen_calls: list[dict[str, Any]] = []
    draft_latencies_ms: list[float] = []
    draft_digest = hashlib.sha256()

    async def _timed_correct_fn(
        chunk_pcm: bytes, context_hint: str | None = None, *,
        draft_text: str = "", boundary_text: str = "",
    ) -> tuple[str, bool, bool]:
        t0 = time.perf_counter()
        try:
            if boundary_text:
                text, is_echo, failed = await corrector.verify_boundary_async(chunk_pcm, boundary_text)
            elif draft_text:
                text, is_echo, failed = await corrector.verify_draft_async(chunk_pcm, draft_text)
            elif hasattr(corrector, "correct_with_status_async"):
                text, is_echo = await corrector.correct_with_status_async(
                    chunk_pcm, context_hint=context_hint
                )
                failed = False
            else:
                text = await asyncio.to_thread(corrector.correct, draft_session, chunk_pcm, context_hint)
                is_echo = False
                failed = False
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            qwen_calls.append({
                "audio_sec": round(len(chunk_pcm) / (2 * SAMPLE_RATE), 2),
                "elapsed_ms": round(elapsed_ms, 2),
                "context_hint": context_hint,
                "failed": True,
                "is_echo": False,
                "error": str(exc),
            })
            return "", False, True
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        qwen_calls.append({
            "audio_sec": round(len(chunk_pcm) / (2 * SAMPLE_RATE), 2),
            "elapsed_ms": round(elapsed_ms, 2),
            "context_hint": context_hint,
            "failed": failed,
            "is_echo": bool(is_echo),
            "text_preview": (text or "")[:60],
        })
        return text, bool(is_echo), failed

    def _read_audio_fn(s_start: int, s_end: int) -> bytes:
        b_start = max(0, int(s_start) * 2)
        b_end = min(len(pcm), int(s_end) * 2)
        if b_end <= b_start:
            return b""
        return pcm[b_start:b_end]

    async def _timed_read_context(chunk_pcm, left, right, fraction):
        # Group the additional check with the original segment, including
        # rejected reads. It runs before the first correction is displayed.
        started = time.perf_counter()
        try:
            return await corrector.read_context_async(chunk_pcm, left, right, fraction)
        finally:
            qwen_calls[-1]["elapsed_ms"] += (time.perf_counter() - started) * 1000

    async def _timed_verify_draft(chunk_pcm, draft_text):
        return await _timed_correct_fn(chunk_pcm, draft_text=draft_text)

    async def _timed_verify_boundary(chunk_pcm, boundary_text):
        return await _timed_correct_fn(chunk_pcm, boundary_text=boundary_text)

    corrector = asr_server.create_corrector(config)
    try:
        recognizer = asr_server.create_recognizer(config)
        engine = None if corrector is None else CorrectorEngine(
            document=doc,
            correct_fn=_timed_correct_fn,
            read_audio_fn=_read_audio_fn,
            config=config,
            read_context_fn=_timed_read_context if hasattr(corrector, "read_context_async") else None,
            verify_draft_fn=_timed_verify_draft if hasattr(corrector, "verify_draft_async") else None,
            verify_boundary_fn=(
                _timed_verify_boundary if hasattr(corrector, "verify_boundary_async") else None
            ),
        )

        current_seg_id: str | None = None
        current_draft_text = ""
        packet_bytes = FRAME_BYTES * 10  # 100 ms packets

        long_silence_fired = False
        replay_start = time.perf_counter()
        for offset in range(0, len(pcm), packet_bytes):
            packet = pcm[offset:offset + packet_bytes]
            is_last = offset + packet_bytes >= len(pcm)
            for draft_pcm, seg_pcm in buf.feed(packet, final=is_last):
                cut_info = buf.last_cut_info if seg_pcm is not None else None
                t_d = time.perf_counter()
                piece = await asyncio.to_thread(
                    recognizer.recognize, draft_session, draft_pcm, seg_pcm is not None
                )
                draft_latencies_ms.append((time.perf_counter() - t_d) * 1000.0)
                # Include empty results, flush markers and block boundaries. Two
                # identical final texts can have very different live drafts.
                encoded = piece.encode("utf-8")
                draft_digest.update(len(draft_pcm).to_bytes(4, "little"))
                draft_digest.update(b"\x01" if seg_pcm is not None else b"\x00")
                draft_digest.update(len(encoded).to_bytes(4, "little"))
                draft_digest.update(encoded)
                updated = asr_server._next_draft(recognizer, current_draft_text, piece)
                if updated != current_draft_text or cut_info is not None:
                    if current_seg_id is None:
                        current_seg_id = doc.next_seg_id()
                    current_draft_text = updated
                    doc.update_draft(
                        current_seg_id,
                        cut_info.sample_start if cut_info else buf.segment_start_sample,
                        cut_info.sample_end if cut_info else buf.total_samples,
                        current_draft_text,
                    )
                if cut_info is not None:
                    draft_session.cache.clear()
                    if engine is None:
                        asr_server.finalize_draft(doc, current_seg_id, current_draft_text, cut_info.sample_end)
                    else:
                        doc.mark_pending_correction(current_seg_id, cut_info.sample_end)
                        await engine.on_segment_cut(current_seg_id, seg_pcm, current_draft_text, cut_info)
                        await engine.drain()
                    current_seg_id = None
                    current_draft_text = ""
                if engine is None:
                    continue
                quiet = buf.continuous_quiet_seconds
                if quiet >= engine.long_silence_seconds and not long_silence_fired:
                    await engine.on_long_silence(quiet, cutoff_sample=buf.total_samples)
                long_silence_fired = quiet >= engine.long_silence_seconds

        # Snapshot unfinalized window duration BEFORE on_save_finalize().
        speech_before_save = [s for s in doc.segments if s.kind == "speech"]
        unfinalized_before_save = [s for s in speech_before_save if s.state != "finalized"]
        if unfinalized_before_save:
            unfin_window_sec = round(
                (max(s.sample_end for s in unfinalized_before_save)
                 - min(s.sample_start for s in unfinalized_before_save)) / SAMPLE_RATE,
                2,
            )
        else:
            unfin_window_sec = 0.0

        failed_ids = await engine.on_save_finalize() if engine is not None else []
        replay_sec = time.perf_counter() - replay_start
    finally:
        asr_server.close_corrector(corrector, wait=False)

    speech_segs = [s for s in doc.segments if s.kind == "speech"]
    uncertain_segs = [s for s in speech_segs if s.uncertain]
    total_qwen_ms = sum(c["elapsed_ms"] for c in qwen_calls)
    revisions = list(engine.boundary_revisions) if engine is not None else []
    period_retractions = sum(1 for r in revisions if r.get("retracted_period"))
    rendered = doc.rendered_text()
    stuck_pending = [s.id for s in speech_segs if s.state == "pending_correction"]
    return {
        "wav_path": str(wav_path),
        "pcm_sha256": hashlib.sha256(pcm).hexdigest(),
        "draft_sha256": draft_digest.hexdigest(),
        "replay_sec": round(replay_sec, 4),
        "start_sec": start_sec,
        "duration_sec": round(actual_duration_sec, 2),
        "segments_total": len(speech_segs),
        "qwen_calls": len(qwen_calls),
        "qwen_calls_per_100s": round(len(qwen_calls) * 100.0 / max(1.0, actual_duration_sec), 2),
        "qwen_total_sec": round(total_qwen_ms / 1000.0, 2),
        "qwen_avg_ms": round(total_qwen_ms / max(1, len(qwen_calls)), 1),
        "draft_recognize_count": len(draft_latencies_ms),
        "draft_avg_ms": round(float(np.mean(draft_latencies_ms)), 1) if draft_latencies_ms else 0.0,
        "draft_p95_ms": _pct(draft_latencies_ms, 95),
        "boundary_revisions": revisions,
        "period_retractions": period_retractions,
        "uncertain_count": len(uncertain_segs),
        "uncertain_ratio": round(len(uncertain_segs) / max(1, len(speech_segs)), 4),
        "failed_count": len(failed_ids),
        "failed_segments": failed_ids,
        "stuck_pending_segments": stuck_pending,
        "unfinalized_window_sec": unfin_window_sec,
        "context_hints_used": [c["context_hint"] for c in qwen_calls if c.get("context_hint")],
        "hallucination_qintangge_count": rendered.count("亲堂哥"),
        "segments": [
            {
                "id": s.id,
                "start_sec": round(s.sample_start / SAMPLE_RATE, 2),
                "end_sec": round(s.sample_end / SAMPLE_RATE, 2),
                "state": s.state,
                "uncertain": s.uncertain,
                "failed": s.failed,
                "text": s.text,
            }
            for s in speech_segs
        ],
        "rendered_text": rendered,
    }


def run_real_wav_benchmark(
    wav_path: Path,
    *,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Replay a WAV slice using the server config or a separate JSON file."""
    return asyncio.run(_run_real_wav_async(
        wav_path, start_sec=start_sec, duration_sec=duration_sec, config_path=config_path
    ))


def _format_cer(chars: dict) -> str:
    rate = f"{chars['cer']:.2%}" if chars["cer"] is not None else "N/A"
    return f"CER: {rate} ({chars['character_errors']} errors, {chars['reference_chars']} reference characters)"


def _format_real_wav_report(report: dict[str, Any]) -> str:
    lines = [
        f"Real WAV: {report['wav_path']} (start={report['start_sec']}s, dur={report['duration_sec']}s)",
        f"Segments: total={report['segments_total']}, uncertain={report['uncertain_count']} ({report['uncertain_ratio']:.1%}), "
        f"failed={report['failed_count']} {report['failed_segments']}, stuck_pending={report['stuck_pending_segments']}",
        f"Qwen: calls={report['qwen_calls']} ({report['qwen_calls_per_100s']}/100s), "
        f"total={report['qwen_total_sec']}s, avg={report['qwen_avg_ms']}ms",
        f"Draft recognize: count={report['draft_recognize_count']}, avg={report['draft_avg_ms']}ms, p95={report['draft_p95_ms']}ms",
        f"Unfinalized window before save: {report['unfinalized_window_sec']}s",
        f"Boundary revisions: {len(report['boundary_revisions'])} (period_retractions={report['period_retractions']})",
        f"Context hints used: {report['context_hints_used']}",
        f"Hallucination check ('亲堂哥'): {report['hallucination_qintangge_count']}",
    ]
    if "character_errors" in report:
        lines.append(_format_cer(report))
        lines.append(f"Boundaries: false_splits={report['false_splits']}, missed_splits={report['missed_splits']}")
    for rev in report["boundary_revisions"]:
        retract_tag = " [RETRACT_PERIOD]" if rev.get("retracted_period") else ""
        lines.append(
            f"  REV {rev['prev_id']}|{rev['next_id']} ({rev['mode']}{retract_tag}):\n"
            f"    BEFORE: {rev['before_prev']} || {rev['before_next']}\n"
            f"    AFTER:  {rev['after_prev']} || {rev['after_next']}"
        )
    lines.append("Transcript segments:")
    for seg in report["segments"]:
        flags = []
        if seg["uncertain"]:
            flags.append("UNCERTAIN")
        if seg["failed"]:
            flags.append("FAILED")
        flag_str = f" [{','.join(flags)}]" if flags else ""
        lines.append(f"  {seg['id']} [{seg['start_sec']:.2f}-{seg['end_sec']:.2f}s] ({seg['state']}{flag_str}): {seg['text']}")
    return "\n".join(lines)


def _format_report(metrics: EvalMetrics) -> str:
    if metrics.latency_measured:
        ft_p50 = f"{metrics.first_token_latency_p50_ms}ms" if metrics.first_token_latency_p50_ms is not None else "N/A"
        ft_p95 = f"{metrics.first_token_latency_p95_ms}ms" if metrics.first_token_latency_p95_ms is not None else "N/A"
        fin_p50 = f"{metrics.time_to_finalization_p50_ms}ms" if metrics.time_to_finalization_p50_ms is not None else "N/A"
        fin_p95 = f"{metrics.time_to_finalization_p95_ms}ms" if metrics.time_to_finalization_p95_ms is not None else "N/A"
        latency_line = f"Latency: first_token p50={ft_p50} p95={ft_p95} | finalization p50={fin_p50} p95={fin_p95}"
    else:
        latency_line = "Latency: not measured"
    lines = [
        f"Scenarios: {metrics.scenarios_passed}/{metrics.scenarios_total} passed",
        f"Boundaries: false_splits={metrics.false_splits} (rate={metrics.false_split_rate:.2%}), "
        f"missed_splits={metrics.missed_splits} (rate={metrics.missed_split_rate:.2%})",
        f"Word fixes: correct={metrics.correct_fixes}, wrong={metrics.wrong_fixes}",
        latency_line,
        f"Oscillations: total={metrics.total_oscillations}, per_span={metrics.oscillations_per_span}",
        f"Offline catch-up: {metrics.offline_catchup_ms}ms",
        f"Slices: {json.dumps(metrics.slices, ensure_ascii=False)}",
    ]
    if metrics.character_errors is not None:
        lines.insert(1, _format_cer(asdict(metrics)))
    for item in metrics.scenario_results:
        status = "PASS" if item.get("passed", item.get("boundaries_exact")) else "FAIL"
        lines.append(f"  [{status}] {item['scenario']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate classroom streaming ASR quality (punctuation-preserving).")
    parser.add_argument("--synthetic", action="store_true", help="Run built-in 5-scenario synthetic benchmark.")
    parser.add_argument("--real-wav", type=Path, help="Replay 16kHz PCM16 WAV using the configured streaming and correction backends.")
    parser.add_argument("--config", type=Path, metavar="PATH", help="Use a separate server JSON configuration for --real-wav.")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Start offset in seconds for --real-wav.")
    parser.add_argument("--duration-sec", type=float, default=None, help="Duration in seconds for --real-wav.")
    parser.add_argument("--wav", type=Path, help="Local 16kHz mono PCM16 WAV file.")
    parser.add_argument("--ref", type=Path, help="Reference transcript text file (with punctuation).")
    parser.add_argument("--hyp", type=Path, help="Hypothesis transcript text file, required with --wav.")
    parser.add_argument("--json", action="store_true", help="Output metrics as JSON.")
    args = parser.parse_args(argv)

    if args.config and not args.real_wav:
        parser.error("--config requires --real-wav.")
    if args.real_wav and (args.hyp or args.wav or args.synthetic):
        parser.error("--real-wav can be paired with --ref, not --hyp, --wav or --synthetic.")
    if args.real_wav:
        # Model loaders (notably FunASR) print banners to standard output.
        # Keep stdout machine-readable for --json and pipeline consumers.
        with redirect_stdout(sys.stderr):
            report = run_real_wav_benchmark(
                args.real_wav,
                start_sec=args.start_sec,
                duration_sec=args.duration_sec,
                config_path=args.config,
            )
        if args.ref:
            reference = args.ref.read_text(encoding="utf-8")
            hypothesis = report["rendered_text"]
            report.update(_character_metrics(reference, hypothesis))
            report.update(asdict(evaluate_boundaries(reference, hypothesis)))
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(_format_real_wav_report(report))
        return 0 if report["failed_count"] == 0 and not report["stuck_pending_segments"] else 1

    if args.wav and args.ref and args.hyp:
        metrics = evaluate_wav_and_reference(args.wav, args.ref, args.hyp)
    elif not (args.wav or args.ref or args.hyp):
        metrics = run_synthetic_benchmark()
    else:
        parser.error("Provide --wav, --ref and --hyp together, or use --synthetic.")
        return 2

    if args.json:
        print(json.dumps(asdict(metrics), ensure_ascii=False, indent=2))
    else:
        print(_format_report(metrics))
    return 0 if metrics.scenarios_passed == metrics.scenarios_total else 1


if __name__ == "__main__":
    sys.exit(main())

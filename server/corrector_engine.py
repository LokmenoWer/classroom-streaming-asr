"""Stateful asynchronous ASR correction, relistening, and dynamic finalization engine."""
from __future__ import annotations

import asyncio
import logging
import re
from collections import Counter, OrderedDict
from typing import Any, Awaitable, Callable, NamedTuple

if __package__:
    from .asr_evidence import (
        _term_span,
        _homophone_span,
        _preserves_terms,
        _hunk_corroborated_by_draft,
        _recurring_spelling,
        _recover_draft_fillers,
        _recover_relisten_omission,
        _repeat_at_cut,
        _retain_spoken_particle,
    )
    from .audio import AudioReview, SAMPLE_RATE, SegmentCutInfo, quiet_split
    from .semantic import (
        _NEGATION_RISK_RE,
        _NUMBER_RISK_RE,
        assess_completeness,
        boundaries_equivalent,
        check_term_risk,
        decide_boundary,
        decide_pause_continuation,
        extract_configured_domain_terms,
        extract_domain_terms,
        has_high_risk_word_diff,
        normalize_words,
        normalize_words_with_offsets,
        patch_boundary_from_relisten,
        retract_internal_false_periods,
        split_complete_prefix_and_open_tail,
        strip_provisional_period,
        words_equivalent,
    )
    from .transcript_format import format_transcript
else:
    from asr_evidence import (
        _term_span,
        _homophone_span,
        _preserves_terms,
        _hunk_corroborated_by_draft,
        _recurring_spelling,
        _recover_draft_fillers,
        _recover_relisten_omission,
        _repeat_at_cut,
        _retain_spoken_particle,
    )
    from audio import AudioReview, SAMPLE_RATE, SegmentCutInfo, quiet_split
    from semantic import (
        _NEGATION_RISK_RE,
        _NUMBER_RISK_RE,
        assess_completeness,
        boundaries_equivalent,
        check_term_risk,
        decide_boundary,
        decide_pause_continuation,
        extract_configured_domain_terms,
        extract_domain_terms,
        has_high_risk_word_diff,
        normalize_words,
        normalize_words_with_offsets,
        patch_boundary_from_relisten,
        retract_internal_false_periods,
        split_complete_prefix_and_open_tail,
        strip_provisional_period,
        words_equivalent,
    )
    from transcript_format import format_transcript

log = logging.getLogger("classroom-asr.corrector")

ENGINE_DEFAULTS: dict[str, Any] = {
    "long_silence_seconds": 15.0,
    "max_relisten_seconds": 20.0,
    "relisten_overlap_seconds": 2.5,
    "max_relisten_per_segment": 3,
    "boundary_overlap_seconds": 1.5,
    "boundary_window_half_seconds": 4.0,
    "boundary_short_pause_threshold": 0.85,
    "min_unfinalized_window_seconds": 35.0,
    "max_unfinalized_window_seconds": 90.0,
    "context_hint_chars": 240,
}

# Expected term, contextual cues, and potentially confusable transcriptions.
# Cues trigger re-listening and constrain which model-proposed change is supported.
# They never replace words directly in the transcript.
_CONTEXT_TRIGGER_CLUSTERS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("导数", ("切线", "斜率", "求导", "微分", "极值", "拐点", "可导", "导函数", "单调区间", "导数"), ("倒数", "导数")),
    ("倒数", ("分数", "乘积", "互为", "分子", "分母", "倒数"), ("导数", "倒数")),
    ("极限", ("极限", "趋于", "无穷", "收敛", "发散"), ("极值", "急限", "积分")),
    ("积分", ("积分", "原函数", "面积", "牛顿", "莱布尼茨"), ("极值", "几分")),
    ("定积分", ("积分", "原函数", "面积", "牛顿", "莱布尼茨"), ("定极分",)),
    ("幂", ("幂函数", "指数", "幂级数", "乘方"), ("密", "幂")),
    ("方程", ("方程", "求解", "根", "未知数"), ("放程", "方城")),
    ("矩阵", ("矩阵", "行列式", "特征值", "逆矩阵"), ("巨阵", "具阵")),
    ("概率", ("概率", "随机", "分布", "方差", "期望"), ("概论", "盖率")),
    ("期望", ("概率", "随机", "分布", "方差", "期望"), ("期忘",)),
    ("向量", ("向量", "内积", "外积", "正交", "模长"), ("相量", "响量")),
    ("区间", ("区间", "开区间", "闭区间", "端点"), ("曲间", "区建")),
    ("线程", ("线程", "并发", "锁", "死锁", "多线程"), ("限程", "现成", "并法")),
    ("进程", ("进程", "地址空间", "调度", "Fork"), ("进城", "近程")),
    ("异步", ("异步", "协程", "await", "async", "回调"), ("异部", "一步")),
    ("回调", ("异步", "协程", "await", "async", "回调"), ("会调",)),
    ("递归", ("递归", "基线条件", "调用栈"), ("递规", "地规")),
    ("指针", ("指针", "地址", "解引用", "内存"), ("纸针", "只针")),
    ("哈希", ("哈希", "散列", "冲突", "Hash"), ("哈西", "哈系")),
    ("梯度", ("梯度", "下降", "反向传播", "损失函数"), ("提度", "体度")),
    ("正则", ("正则", "过拟合", "惩罚项", "L1", "L2"), ("正折", "整则")),
)

_ASCII_ALNUM_END_RE = re.compile(r"[A-Za-z0-9]$")
_ASCII_ALNUM_START_RE = re.compile(r"^[A-Za-z0-9]")


def _is_empty_or_punct_only(text: str | None) -> bool:
    if not text or not text.strip():
        return True
    return not any(c.isalnum() for c in text)


def _raw_asr_text(seg: Any) -> str:
    """Return raw ASR text (never user-merged display text) for apply_asr_update."""
    if seg is None:
        return ""
    if hasattr(seg, "last_asr_text"):
        last_asr = getattr(seg, "last_asr_text")
        if isinstance(last_asr, str) and (last_asr != "" or getattr(seg, "user_edits", None)):
            return last_asr
    return seg.text or ""


class _CorrectionTarget(NamedTuple):
    """Snapshot of the ASR input while inference yields to document changes."""

    start: int
    end: int
    raw: str
    version: int

    @classmethod
    def of(cls, segment):
        return cls(segment.sample_start, segment.sample_end, _raw_asr_text(segment), segment.asr_version)

    def needs_retry(self, segment) -> bool:
        """Only retry a failed segment that still matches the snapshot taken at save."""
        return (segment is not None and segment.kind == "speech" and segment.failed
                and not segment.edit_conflict and segment.state != "finalized"
                and self == _CorrectionTarget.of(segment))

    def accepts(self, segment) -> bool:
        if segment is None or segment.kind != "speech" or segment.state == "finalized":
            return False
        if (segment.sample_start, segment.sample_end, _raw_asr_text(segment)) != self[:3]:
            return False
        # A client edit increments the version while the same ASR draft
        # is pending. Allow the document to merge the original pass only.
        return segment.asr_version == self.version or (
            segment.state == "pending_correction" and bool(segment.user_edits)
        )


def _join_texts(left: str, right: str) -> str:
    left_s = left.rstrip()
    right_s = right.lstrip()
    if not left_s:
        return right_s
    if not right_s:
        return left_s
    if _ASCII_ALNUM_END_RE.search(left_s) and _ASCII_ALNUM_START_RE.match(right_s):
        return f"{left_s} {right_s}"
    return f"{left_s}{right_s}"


def stitch_overlap_texts(left_text: str, right_text: str, *, max_anchor: int = 40) -> str:
    """Stitch two overlapping audio chunk transcripts by deduplicating ONLY the shared boundary anchor.

    Genuine repeated phrases inside disjoint spans are strictly preserved.
    """
    left = (left_text or "").rstrip()
    right = (right_text or "").lstrip()
    if not left:
        return right
    if not right:
        return left

    left_norm, left_map = normalize_words_with_offsets(left)
    right_norm, right_map = normalize_words_with_offsets(right)
    if not left_norm or not right_norm:
        return _join_texts(left, right)

    # Search only near the tail of left and head of right (bounded overlap region).
    search_limit = min(len(left_norm), len(right_norm), max_anchor)
    best: tuple[int, int, int] | None = None  # (match_len, left_trim_norm_idx, right_cut_norm_idx)

    # Exact suffix-prefix match first (strongest signal).
    for k in range(search_limit, 1, -1):
        if left_norm[-k:] == right_norm[:k]:
            best = (k, len(left_norm) - k, k)
            break

    # Tolerate up to 3 trailing/leading clipped chars at chunk cut boundaries.
    if best is None:
        left_tail_start = max(0, len(left_norm) - max_anchor)
        right_head_end = min(len(right_norm), max_anchor)
        for left_skip in range(0, min(4, len(left_norm) - left_tail_start)):
            l_end = len(left_norm) - left_skip
            for right_skip in range(0, min(4, right_head_end)):
                max_k = min(l_end - left_tail_start, right_head_end - right_skip, max_anchor)
                for k in range(max_k, 2, -1):
                    if left_norm[l_end - k:l_end] == right_norm[right_skip:right_skip + k]:
                        if best is None or k > best[0]:
                            best = (k, l_end, right_skip + k)
                        break

    if best is None:
        return _join_texts(left, right)

    _, left_trim_norm_idx, right_cut_norm_idx = best
    if left_trim_norm_idx < len(left_norm):
        left_cut_char = left_map[left_trim_norm_idx]
        left_kept = left[:left_cut_char].rstrip()
        if right_cut_norm_idx >= len(right_norm):
            return left
        # If exact suffix-prefix match, keep left's prefix + right starting at match
        # (preferring right's version inside the overlap or left's cleanly without duplication).
        right_tail = right[right_map[right_cut_norm_idx - 1] + 1:]
        # Keep full matched region from right so punctuation inside the overlap stays intact.
        if left_trim_norm_idx == len(left_norm) - best[0]:
            return _join_texts(left_kept, right)
        return _join_texts(left[:left_map[left_trim_norm_idx - 1] + 1], right_tail)

    if right_cut_norm_idx >= len(right_norm):
        return left
    right_tail = right[right_map[right_cut_norm_idx - 1] + 1:]
    return _join_texts(left, right_tail)


def _safe_format(text: str) -> tuple[str, bool]:
    try:
        formatted = format_transcript(text)
        return formatted, True
    except Exception as exc:
        log.warning("format_transcript failed: %s", exc)
        return text, False


def _ensure_period(text: str) -> str:
    stripped = (text or "").rstrip()
    if not stripped:
        return ""
    if stripped[-1] in "。！？.!?":
        return stripped
    # Use Chinese period if the text contains CJK characters, else ASCII period.
    if any("\u4e00" <= ch <= "\u9fff" for ch in stripped):
        return f"{stripped}。"
    return f"{stripped}."


def _has_terminal_punct(text: str) -> bool:
    stripped = (text or "").rstrip()
    while stripped and stripped[-1] in "”’\"'）)】]」』":
        stripped = stripped[:-1].rstrip()
    return bool(stripped and stripped[-1] in "。！？.!?")


_MATH_OPERATOR_RE = re.compile(r"[+\-−×÷*/=<>≤≥≠±^]")
_SIGN_VARIANTS = str.maketrans({"负": "-", "−": "-", "％": "%"})


def _extract_number_tokens(text: str) -> list[str]:
    # Keep order: swapping the numerator and denominator changes the answer.
    return [token.translate(_SIGN_VARIANTS) for token in _NUMBER_RISK_RE.findall(text)]


def _is_truncated_edge(draft_norm: str, candidate: str) -> bool:
    """A short verbatim prefix/suffix shouldn't replace a full spoken segment.

    Only block an exact, anchored collapse. A repetitive or unrelated draft
    isn't reliable enough to veto a shorter transcription.
    """
    if len(draft_norm) < 12:
        return False
    fragment = normalize_words(candidate)
    if not 4 <= len(fragment) < 0.45 * len(draft_norm):
        return False
    if draft_norm.startswith(fragment):
        missing = draft_norm[len(fragment):]
    elif draft_norm.endswith(fragment):
        missing = draft_norm[:-len(fragment)]
    else:
        return False
    return len(missing) >= 8 and len(set(missing)) >= 6 and fragment not in missing


def _whole_segment_candidate(raw: str, draft_norm: str, benign_short: bool) -> tuple[str, bool]:
    """Apply the same coverage check on the first pass and on save retry.

    The boolean distinguishes a formatting failure from an empty answer.
    Empty answers may be benign on very short, nearly silent tails.
    """
    if not raw:
        return "", True
    text, ok = _safe_format(raw)
    if not ok or _is_empty_or_punct_only(text):
        return "", ok
    if not benign_short and _is_truncated_edge(draft_norm, text):
        return "", True
    return text.strip(), True


def _has_high_risk_disagreement(
    draft_text: str,
    qwen_text: str,
    configured_domain_terms: list[str],
) -> tuple[bool, tuple[str, ...]]:
    """Return (True, reasons) ONLY on high-risk token disagreement or severe truncation."""
    if _is_empty_or_punct_only(draft_text):
        return False, ()
    # Qwen's candidate has already gone through the same formatter.
    draft_text, _ = _safe_format(draft_text)
    draft_norm = normalize_words(draft_text)
    qwen_norm = normalize_words(qwen_text)
    if not draft_norm or draft_norm == qwen_norm:
        return False, ()

    reasons: list[str] = []
    # Severe truncation guard.
    if len(draft_norm) >= 12 and len(qwen_norm) < len(draft_norm) * 0.45:
        reasons.append("severe_truncation")

    draft_nums = _extract_number_tokens(draft_text)
    qwen_nums = _extract_number_tokens(qwen_text)
    if draft_nums != qwen_nums:
        reasons.append("number_mismatch")
    elif _MATH_OPERATOR_RE.findall(draft_text) != _MATH_OPERATOR_RE.findall(qwen_text):
        reasons.append("operator_mismatch")

    # Both sentences can still contain a negation when one clause loses its own.
    if _NEGATION_RISK_RE.findall(draft_text) != _NEGATION_RISK_RE.findall(qwen_text):
        reasons.append("negation_flip")

    if configured_domain_terms:
        draft_risk = check_term_risk(draft_text, configured_domain_terms)
        qwen_risk = check_term_risk(qwen_text, configured_domain_terms)
        if draft_risk.domain_terms != qwen_risk.domain_terms:
            reasons.append("domain_term_mismatch")

    return bool(reasons), tuple(reasons)


def _user_edits_straddle_split(seg: Any, split_pos: int) -> bool:
    """Return True if segment is user-edited with patches that may straddle split_pos."""
    if getattr(seg, "user_edited", False):
        return True
    edits = getattr(seg, "user_edits", None)
    if not edits:
        return False
    for ed in edits:
        if isinstance(ed, dict):
            start_hint = ed.get("start_hint")
            end_hint = ed.get("end_hint")
            new_text = str(ed.get("new_text", ""))
        else:
            start_hint = getattr(ed, "start_hint", None)
            end_hint = getattr(ed, "end_hint", None)
            new_text = str(getattr(ed, "new_text", ""))
        if start_hint is None or end_hint is None:
            return True
        try:
            s_idx = int(start_hint)
            e_idx = int(end_hint)
        except (TypeError, ValueError):
            return True
        if s_idx == 0 and e_idx == 0:
            return True
        if s_idx < split_pos < e_idx:
            return True
        if s_idx < split_pos and s_idx + len(new_text) > split_pos:
            return True
    return False


def _apply_boundary_punct_only(
    old_prev: str,
    old_next: str,
    proposed_prev: str,
    proposed_next: str,
    *,
    relisten_decision: Any = None,
) -> tuple[str, str]:
    """Keep existing words from old_prev/old_next while applying only boundary punctuation changes."""
    out_prev = old_prev.rstrip()
    out_next = old_next.lstrip()
    out_prev_has_term = _has_terminal_punct(out_prev)

    if relisten_decision is not None:
        action = getattr(relisten_decision, "action", "")
        reason = getattr(relisten_decision, "reason", "")
        if action == "continue_join":
            if getattr(relisten_decision, "retract_period", False) and out_prev.endswith(("。", ".")):
                out_prev = strip_provisional_period(out_prev)
            return out_prev, out_next
        if reason == "relisten_split":
            if getattr(relisten_decision, "insert_period", False) and not out_prev_has_term:
                out_prev = _ensure_period(out_prev)
            return out_prev, out_next
        # If relisten_decision didn't resolve via relisten anchors, fall through to
        # inspect proposed_prev's period retraction (while never appending comma after ”).

    prop_prev = proposed_prev.rstrip()
    had_period = out_prev.endswith(("。", "."))
    prop_has_term = _has_terminal_punct(prop_prev)
    if had_period and not prop_has_term:
        out_prev = strip_provisional_period(out_prev)
        if prop_prev and prop_prev[-1] in "，,;；":
            out_prev = f"{out_prev}{prop_prev[-1]}"
    elif prop_has_term and not out_prev_has_term:
        out_prev = f"{out_prev}{prop_prev[-1]}"
    elif prop_prev and prop_prev[-1] in "，,;；" and not had_period and not out_prev_has_term:
        if not out_prev.endswith(("，", ",", ";", "；")):
            out_prev = f"{out_prev}{prop_prev[-1]}"
    return out_prev, out_next


def _collect_context_cue_terms(
    earlier_text: str,
    new_text: str,
    matched_configured_terms: list[str],
    *,
    max_chars: int = 30,
) -> str:
    """Build a short (<= 30 chars) cue-term hint for safe context-triggered relisten."""
    cues_out: list[str] = []
    seen: set[str] = set()

    def _add(term: str):
        clean = term.strip()
        if not clean or len(clean) > 12:
            return
        key = clean.lower() if clean.isascii() else clean
        if key not in seen:
            seen.add(key)
            cues_out.append(clean)

    for _, cues, confusables in _CONTEXT_TRIGGER_CLUSTERS:
        if any(cue in new_text for cue in cues) and any(conf in earlier_text for conf in confusables):
            for cue in cues:
                if cue in new_text:
                    _add(cue)
    for term in matched_configured_terms:
        _add(term)

    if not cues_out:
        return ""
    chosen: list[str] = []
    total = 0
    for term in cues_out:
        sep = 1 if chosen else 0
        if total + sep + len(term) > max_chars:
            break
        chosen.append(term)
        total += sep + len(term)
    return "、".join(chosen)


def _context_supports_change(old: str, new: str, cues: str) -> bool:
    """Allow a cue-backed homophone correction, never an unrelated rewrite.

    The model must supply the new term. Check that the rest of the utterance
    was retained, including names, negations, numbers and arithmetic signs.
    """
    before, after = normalize_words(old), normalize_words(new)
    for target, triggers, confusables in _CONTEXT_TRIGGER_CLUSTERS:
        if not any(cue in cues for cue in triggers):
            continue
        for term in confusables:
            start = before.find(term)
            while start >= 0:
                suffix = before[start + len(term):]
                if after == before[:start] + target + suffix:
                    return True
                start = before.find(term, start + 1)
    return False


class CorrectorEngine:
    """Orchestrates Qwen correction, cross-boundary & context re-listening, and finalization."""

    def __init__(
        self,
        document: Any,
        correct_fn: Callable[[bytes, str | None], Awaitable[tuple[str, bool, bool]]],
        read_audio_fn: Callable[[int, int], bytes],
        config: dict[str, Any] | None = None,
        on_patch: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        *,
        read_context_fn: Callable[[bytes, str, str, float], Awaitable[str]] | None = None,
        verify_draft_fn: Callable[[bytes, str], Awaitable[tuple[str, bool, bool]]] | None = None,
        verify_boundary_fn: Callable[[bytes, str], Awaitable[tuple[str, bool, bool]]] | None = None,
        review_empty_fn: Callable[[bytes], Awaitable[AudioReview | None]] | None = None,
    ):
        raw_cfg = config or {}
        cfg = ENGINE_DEFAULTS | raw_cfg
        self.document = document
        self.correct_fn = correct_fn
        speech_cpp = cfg.get("qwen_backend", "auto").lower() == "speech.cpp"
        speculative = cfg.get("speech_cpp_speculative" if speech_cpp else "mlx_speculative", True)
        self.read_context_fn = read_context_fn if speculative else None
        self.verify_draft_fn = verify_draft_fn if speculative else None
        self.verify_boundary_fn = verify_boundary_fn if speculative else None
        self.review_empty_fn = review_empty_fn
        self.verified_background: list[tuple[int, int]] = []
        self.read_audio_fn = read_audio_fn
        self.on_patch = on_patch
        self.long_silence_seconds = float(cfg["long_silence_seconds"])
        self.max_relisten_seconds = float(cfg["max_relisten_seconds"])
        self.relisten_overlap_seconds = float(cfg["relisten_overlap_seconds"])
        self.max_relisten_per_segment = int(cfg["max_relisten_per_segment"])
        self.boundary_overlap_seconds = float(cfg["boundary_overlap_seconds"])
        self.boundary_window_half_seconds = float(cfg["boundary_window_half_seconds"])
        self.boundary_short_pause_threshold = float(cfg["boundary_short_pause_threshold"])
        raw_min_window = float(cfg["min_unfinalized_window_seconds"])
        max_seg_cfg = raw_cfg.get("max_segment_seconds")
        if (
            "min_unfinalized_window_seconds" not in raw_cfg
            and max_seg_cfg is not None
            and float(max_seg_cfg) < 5.0
        ):
            self.min_unfinalized_window_seconds = min(
                raw_min_window, max(1.0, 2.0 * float(max_seg_cfg))
            )
        else:
            self.min_unfinalized_window_seconds = raw_min_window
        self.max_unfinalized_window_seconds = float(cfg["max_unfinalized_window_seconds"])
        self.context_hint_chars = int(cfg["context_hint_chars"])

        # Coalesce duplicate spans without maintaining a second FIFO of keys.
        self._pending_jobs: OrderedDict[tuple[str, ...], dict[str, Any]] = OrderedDict()

        self._draft_texts: dict[str, str] = {}
        self._last_qwen_texts: dict[str, str] = {}
        self._word_history: dict[str, list[str]] = {}
        self._word_text_map: dict[str, dict[str, str]] = {}
        self._boundary_stable: dict[str, bool] = {}
        self._boundary_resolved_by_relisten: set[str] = set()
        self._cut_infos: dict[str, SegmentCutInfo] = {}
        self._after_barrier: set[str] = set()
        self._paused_pre_seg_id: str | None = None
        self._configured_domain_terms: list[str] = []
        self._configured_domain_keys: set[str] = set()
        self._register_configured_terms(raw_cfg)
        self._oscillation_counts: dict[str, int] = {}
        self._failed_segments: set[str] = set()
        self._deferred_high_risk_ids: set[str] = set()
        self._attempted_qwen_calls: set[tuple[int, int, str | None]] = set()
        self._latest_sample_end: int = 0
        self.boundary_revisions: list[dict[str, Any]] = []
        self._closed: bool = False

    def get_pause_state(self) -> dict[str, Any]:
        return {"paused_pre_seg_id": self._paused_pre_seg_id}

    def restore_pause_state(self, state: dict[str, Any] | str | None) -> None:
        if state is None:
            self._paused_pre_seg_id = None
        elif isinstance(state, str):
            self._paused_pre_seg_id = state.strip() or None
        elif isinstance(state, dict):
            raw = state.get("paused_pre_seg_id")
            self._paused_pre_seg_id = str(raw).strip() if raw else None
        else:
            self._paused_pre_seg_id = None

    def has_pending_pause_continuation(self) -> bool:
        return self._paused_pre_seg_id is not None

    @property
    def oscillation_counts(self) -> dict[str, int]:
        return dict(self._oscillation_counts)

    @property
    def pending_job_count(self) -> int:
        return len(self._pending_jobs)

    async def _emit_patch(self, patch: dict[str, Any] | None):
        if patch is not None and self.on_patch is not None:
            await self.on_patch(patch)

    def _record_word_candidate(self, seg_id: str, text: str):
        if _is_empty_or_punct_only(text):
            return
        norm = normalize_words(text)
        if not norm:
            return
        self._word_text_map.setdefault(seg_id, {})[norm] = text
        history = self._word_history.setdefault(seg_id, [])
        if history and history[-1] == norm:
            return
        # Detect A -> B -> A oscillation.
        if len(history) >= 2 and norm in history[:-1]:
            self._oscillation_counts[seg_id] = self._oscillation_counts.get(seg_id, 0) + 1
        history.append(norm)

    def _best_supported_text(self, seg_id: str, current_text: str) -> str:
        history = self._word_history.get(seg_id, [])
        if not history:
            return current_text
        counts = Counter(history)
        top_count = max(counts.values())
        cur_norm = normalize_words(current_text)
        if counts.get(cur_norm, 0) == top_count:
            return current_text
        # Pick the most recent candidate tied for highest frequency.
        text_map = self._word_text_map.get(seg_id, {})
        for norm in reversed(history):
            if counts[norm] == top_count and norm in text_map:
                return text_map[norm]
        return self._last_qwen_texts.get(seg_id) or current_text

    def _register_configured_terms(self, raw_cfg: dict[str, Any]):
        cfg_terms: list[str] = []
        if isinstance(raw_cfg.get("domain_terms"), (list, tuple)):
            cfg_terms.extend(str(t).strip() for t in raw_cfg["domain_terms"] if str(t).strip())
        ctx_str = raw_cfg.get("context")
        if isinstance(ctx_str, str) and ctx_str.strip():
            cfg_terms.extend(extract_configured_domain_terms(ctx_str))
        for term in cfg_terms:
            key = normalize_words(term)
            if key and key not in self._configured_domain_keys:
                self._configured_domain_keys.add(key)
                self._configured_domain_terms.append(term)

    def _effective_unfinalized_window(self, seg: Any) -> float:
        is_high_risk = (
            bool(seg.uncertain)
            or seg.state == "suspect"
            or check_term_risk(seg.text, self._configured_domain_terms).has_risk
        )
        if is_high_risk:
            return self.max_unfinalized_window_seconds
        return self.min_unfinalized_window_seconds

    async def _finalize_aged_segments(self):
        if self._closed or self._latest_sample_end <= 0:
            return
        for seg in list(self.document.unfinalized_segments()):
            if seg.kind != "speech" or seg.state not in ("provisional", "suspect"):
                continue
            age_sec = (self._latest_sample_end - int(seg.sample_end)) / SAMPLE_RATE
            if age_sec >= self._effective_unfinalized_window(seg):
                if not seg.user_touched_boundary and not seg.edit_conflict and not seg.failed:
                    seg_asr = _raw_asr_text(seg)
                    cleaned = retract_internal_false_periods(seg_asr)
                    if cleaned != seg_asr:
                        p_clean = self.document.apply_asr_update(
                            [seg.id],
                            [{
                                "id": seg.id,
                                "text": cleaned,
                                "state": seg.state,
                                "sample_start": seg.sample_start,
                                "sample_end": seg.sample_end,
                                "uncertain": seg.uncertain,
                                "relisten_count": seg.relisten_count,
                                "valid_passes": seg.valid_passes,
                                "failed": seg.failed,
                            }],
                            expected_asr_versions={seg.id: seg.asr_version},
                        )
                        await self._emit_patch(p_clean)
                await self._try_finalize_segment(
                    seg.id,
                    allow_uncertain_cap=True,
                    allow_aged_uncertain=(age_sec >= self.max_unfinalized_window_seconds),
                )

    def _barrier_offsets(self) -> list[int]:
        offsets: list[int] = []
        for marker in getattr(self.document, "pause_markers", ()):
            offsets.append(int(marker.sample_offset))
        for gap in getattr(self.document, "audio_gaps", ()):
            offsets.append(int(gap.sample_offset))
        offsets.sort()
        return offsets

    def _crosses_barrier(self, sample_start: int, sample_end: int) -> bool:
        for offset in self._barrier_offsets():
            if sample_start < offset < sample_end:
                return True
        return False

    def _segments_separated_by_barrier(self, seg_a: Any, seg_b: Any) -> bool:
        a_end = int(seg_a.sample_end)
        b_start = int(seg_b.sample_start)
        if b_start < a_end:
            return False
        for offset in self._barrier_offsets():
            if a_end <= offset <= b_start:
                return True
        return False

    def _clamp_window_to_barriers(
        self, core_start: int, core_end: int, win_start: int, win_end: int
    ) -> tuple[int, int]:
        win_start = max(0, win_start)
        for offset in self._barrier_offsets():
            if offset <= core_start and offset > win_start:
                win_start = offset
            elif offset >= core_end and offset < win_end:
                win_end = offset
        win_start = min(win_start, core_start)
        win_end = max(win_end, core_end)
        return win_start, win_end

    def _build_context_hint(
        self, exclude_seg_ids: set[str], extra_context: str = ""
    ) -> str | None:
        parts: list[str] = []
        if extra_context and extra_context.strip():
            parts.append(extra_context.strip())
        # Include short domain terms (excluding terms that are verbatim duplicates of excluded span).
        excluded_text = " ".join(
            (seg.text or "")
            for sid in exclude_seg_ids
            if (seg := self.document.get_segment(sid)) is not None
        )
        excluded_norm = normalize_words(excluded_text)

        def _safe_piece(piece: str) -> bool:
            norm = normalize_words(piece)
            if not norm:
                return False
            if excluded_norm and len(norm) >= 6 and norm in excluded_norm:
                return False
            if excluded_norm and len(excluded_norm) >= 6 and excluded_norm in norm:
                return False
            return True

        filtered_extra: list[str] = []
        for p in parts:
            if _safe_piece(p):
                filtered_extra.append(p)
            else:
                # If a raw later sentence overlaps the target segment's text,
                # forward only its non-overlapping domain terms instead.
                for term in extract_domain_terms(p):
                    if _safe_piece(term) and term not in filtered_extra:
                        filtered_extra.append(term)
        hints: list[str] = list(filtered_extra)

        terms_for_hint = [
            t for t in self._configured_domain_terms[-12:]
            if _safe_piece(t) and t not in " ".join(hints)
        ]
        if terms_for_hint:
            hints.append("、".join(terms_for_hint))

        if not hints:
            return None
        joined = "；".join(hints)
        if len(joined) > self.context_hint_chars:
            joined = joined[-self.context_hint_chars:]
        return joined or None

    async def _call_qwen_detailed(
        self, pcm: bytes, context_hint: str | None = None, *,
        draft_text: str = "", boundary_text: str = "",
    ) -> tuple[str, bool, bool, bool]:
        """Call correct_fn safely and return (text, is_echo, failed, hard_failure)."""
        try:
            if self.verify_boundary_fn and boundary_text and context_hint is None:
                text, is_echo, failed = await self.verify_boundary_fn(pcm, boundary_text)
            elif self.verify_draft_fn and draft_text and context_hint is None:
                text, is_echo, failed = await self.verify_draft_fn(pcm, draft_text)
            else:
                text, is_echo, failed = await self.correct_fn(pcm, context_hint)
        except Exception as exc:
            log.warning("Qwen correction raised: %s", exc)
            return "", False, True, True
        if failed:
            return "", bool(is_echo), True, True
        if is_echo or _is_empty_or_punct_only(text):
            return "", bool(is_echo), True, False
        return text.strip(), False, False, False

    async def _call_qwen(
        self, pcm: bytes, context_hint: str | None = None
    ) -> tuple[str, bool, bool]:
        """Call correct_fn safely and return (text, is_echo, failed)."""
        text, is_echo, failed, _ = await self._call_qwen_detailed(pcm, context_hint)
        return text, is_echo, failed

    async def _transcribe_span(
        self, sample_start: int, sample_end: int, context_hint: str | None, *,
        boundary_text: str = "",
    ) -> tuple[str, bool, bool]:
        """Transcribe an audio span, chunking with overlap if duration exceeds max_relisten_seconds."""
        if sample_end <= sample_start:
            return "", False, True
        if self._crosses_barrier(sample_start, sample_end):
            return "", False, True

        max_samples = int(self.max_relisten_seconds * SAMPLE_RATE)
        overlap_samples = min(
            int(self.relisten_overlap_seconds * SAMPLE_RATE),
            max(SAMPLE_RATE // 2, max_samples // 4),
        )
        duration_samples = sample_end - sample_start

        if duration_samples <= max_samples:
            try:
                pcm = self.read_audio_fn(sample_start, sample_end)
            except Exception as exc:
                log.warning("read_audio_fn failed for %d..%d: %s", sample_start, sample_end, exc)
                return "", False, True
            if not pcm:
                return "", False, True
            text, echo, failed, _ = await self._call_qwen_detailed(
                pcm, context_hint, boundary_text=boundary_text
            )
            return text, echo, failed

        step = max(SAMPLE_RATE, max_samples - overlap_samples)
        chunks: list[str] = []
        cursor = sample_start
        while cursor < sample_end:
            chunk_end = min(sample_end, cursor + max_samples)
            if self._crosses_barrier(cursor, chunk_end):
                return "", False, True
            try:
                pcm = self.read_audio_fn(cursor, chunk_end)
            except Exception as exc:
                log.warning("read_audio_fn failed for chunk %d..%d: %s", cursor, chunk_end, exc)
                return "", False, True
            if not pcm:
                return "", False, True
            text, is_echo, failed = await self._call_qwen(pcm, context_hint)
            if failed or is_echo or _is_empty_or_punct_only(text):
                return "", is_echo, True
            chunks.append(text)
            if chunk_end >= sample_end:
                break
            cursor += step

        stitched = chunks[0]
        for nxt in chunks[1:]:
            stitched = stitch_overlap_texts(stitched, nxt)
        return stitched, False, False

    def _enqueue_relisten(
        self,
        seg_ids: list[str],
        *,
        reason: str,
        extra_context: str = "",
        context_triggered: bool = False,
        window_override: tuple[int, int] | None = None,
        context_next_seg_id: str | None = None,
    ):
        if self._closed or not seg_ids:
            return
        key = tuple(seg_ids)
        segs = [self.document.get_segment(sid) for sid in seg_ids]
        if any(s is None or s.state == "finalized" or s.kind != "speech" for s in segs):
            return
        # Never enqueue a multi-segment span that crosses a PauseMarker or AudioGap.
        if len(segs) > 1:
            for prev_s, next_s in zip(segs, segs[1:]):
                if self._segments_separated_by_barrier(prev_s, next_s):
                    return
        if self._crosses_barrier(int(segs[0].sample_start), int(segs[-1].sample_end)):
            return
        if window_override is not None and self._crosses_barrier(window_override[0], window_override[1]):
            return

        # Respect retry cap on non-incomplete segments.
        if all(
            s.relisten_count >= self.max_relisten_per_segment
            and assess_completeness(s.text).status == "complete"
            for s in segs
        ):
            return

        expected = {s.id: int(s.asr_version) for s in segs}
        existing = self._pending_jobs.get(key)
        if existing is not None:
            # Coalesce duplicate pending jobs for the same span, keeping latest context.
            existing["reason"] = reason
            if extra_context:
                existing["extra_context"] = extra_context
            if window_override is not None:
                existing["window_override"] = window_override
            if context_next_seg_id is not None:
                existing["context_next_seg_id"] = context_next_seg_id
            existing["expected_asr_versions"] = expected
            existing["context_triggered"] = existing["context_triggered"] or context_triggered
            return

        self._pending_jobs[key] = {
            "seg_ids": list(seg_ids),
            "reason": reason,
            "extra_context": extra_context,
            "expected_asr_versions": expected,
            "context_triggered": context_triggered,
            "window_override": window_override,
            "context_next_seg_id": context_next_seg_id,
        }

    def _has_pending_job_covering(self, seg_id: str) -> bool:
        return any(seg_id in key for key in self._pending_jobs)

    def _recent_agreements(self, seg):
        """Yield unedited speech from the same uninterrupted recording only."""
        if seg.id in self._after_barrier:
            return
        floor = max((v for v in self._barrier_offsets() if v <= seg.sample_start), default=0)
        left = 20
        for other in reversed(self.document.segments):
            if other.id == seg.id or other.sample_end > seg.sample_start:
                continue
            if not left or other.sample_start < floor:
                break
            left -= 1
            if (other.kind == "speech" and other.valid_passes and not other.failed
                    and not other.user_edits and not other.user_touched_boundary
                    and not other.edit_conflict and not other.uncertain):
                draft = self._draft_texts.get(other.id)
                if draft:
                    yield _raw_asr_text(other), draft
            if other.id in self._after_barrier:
                break

    def _previous_unfinalized_speech(self, seg_id: str) -> Any | None:
        # Skipping a finalized segment or paragraph break here would let an
        # unrelated pair consume each other's audio. Most cuts are at the tail.
        segments = self.document.segments
        for index in range(len(segments) - 1, 0, -1):
            if segments[index].id == seg_id:
                prev = segments[index - 1]
                return prev if prev.kind == "speech" and prev.state != "finalized" else None
        return None

    def _can_finalize(
        self,
        seg: Any,
        *,
        allow_uncertain_cap: bool = False,
        allow_aged_uncertain: bool = False,
    ) -> bool:
        if seg is None or seg.kind != "speech" or seg.state == "finalized":
            return False
        if seg.failed or seg.edit_conflict:
            return False
        if _is_empty_or_punct_only(seg.text):
            return False
        if self._has_pending_job_covering(seg.id):
            return False
        comp = assess_completeness(seg.text)
        if comp.status == "incomplete":
            return False
        if comp.status == "ambiguous" and seg.id not in self._boundary_resolved_by_relisten:
            return False
        if not self._boundary_stable.get(seg.id, False):
            return False
        word_stable = (
            seg.valid_passes >= 2
            or (seg.valid_passes >= 1 and not seg.uncertain and seg.state != "suspect")
        )
        if word_stable:
            return True
        if allow_uncertain_cap and seg.relisten_count >= self.max_relisten_per_segment:
            return True
        if allow_aged_uncertain and seg.valid_passes >= 1:
            return True
        return False

    async def _try_finalize_segment(
        self,
        seg_id: str,
        *,
        allow_uncertain_cap: bool = False,
        allow_aged_uncertain: bool = False,
    ) -> bool:
        seg = self.document.get_segment(seg_id)
        if not self._can_finalize(
            seg,
            allow_uncertain_cap=allow_uncertain_cap,
            allow_aged_uncertain=allow_aged_uncertain,
        ):
            return False
        if (
            allow_uncertain_cap
            and seg.relisten_count >= self.max_relisten_per_segment
            and seg.state == "suspect"
        ):
            best = self._best_supported_text(seg.id, _raw_asr_text(seg))
            patch = self.document.apply_asr_update(
                [seg.id],
                [{
                    "id": seg.id,
                    "text": best,
                    "state": "finalized",
                    "sample_start": seg.sample_start,
                    "sample_end": seg.sample_end,
                    "uncertain": True,
                    "relisten_count": seg.relisten_count,
                    "valid_passes": seg.valid_passes,
                    "failed": seg.failed,
                }],
                expected_asr_versions={seg.id: seg.asr_version},
            )
            await self._emit_patch(patch)
            return patch is not None
        patch = self.document.finalize_segments([seg.id])
        await self._emit_patch(patch)
        return patch is not None

    def _context_triggers_segment(self, earlier_seg: Any, new_text: str, matched_terms: list[str]) -> bool:
        if earlier_seg.state == "finalized" or earlier_seg.kind != "speech":
            return False
        if earlier_seg.edit_conflict or _is_empty_or_punct_only(earlier_seg.text):
            return False
        if earlier_seg.relisten_count >= self.max_relisten_per_segment:
            return False

        earlier_text = earlier_seg.text
        # 1. Related concept cluster / homophone cue check.
        for _, cues, confusables in _CONTEXT_TRIGGER_CLUSTERS:
            if any(cue in new_text for cue in cues) and any(conf in earlier_text for conf in confusables):
                # Trigger when the earlier term isn't already identical to a dominant cue word
                # or when a contrasting homophone appears in the earlier segment.
                if any(conf in earlier_text and conf not in new_text for conf in confusables):
                    return True
                if any(cue in new_text and cue not in earlier_text for cue in cues):
                    return True

        # A configured term heard later can resolve a draft/Qwen dispute.
        # Unrelated numbers and negations alone do not justify a term hint.
        if matched_terms and (earlier_seg.state == "suspect" or earlier_seg.uncertain):
            draft = self._draft_texts.get(earlier_seg.id, "")
            return (
                check_term_risk(draft, matched_terms).domain_terms
                != check_term_risk(earlier_text, matched_terms).domain_terms
            )
        return False

    async def _handle_post_pause_continuation(
        self, pre_seg_id: str, post_seg_id: str, post_text: str
    ) -> bool:
        pre_seg = self.document.get_segment(pre_seg_id)
        post_seg = self.document.get_segment(post_seg_id)
        if pre_seg is None or post_seg is None or pre_seg.state == "finalized":
            return False

        user_closed = bool(
            pre_seg.user_touched_boundary
            or _is_empty_or_punct_only(pre_seg.text)
            or pre_seg.text.rstrip(" \t\r").endswith(("。", "！", "？", ".", "!", "?", "\n"))
        )
        decision = decide_pause_continuation(
            pre_seg.text, post_text, user_closed_boundary=user_closed
        )
        pause_offset = int(pre_seg.sample_end)
        for marker in reversed(getattr(self.document, "pause_markers", ())):
            if int(marker.sample_offset) <= int(post_seg.sample_start):
                pause_offset = int(marker.sample_offset)
                break

        if decision.merge:
            pre_asr = _raw_asr_text(pre_seg)
            post_asr = _raw_asr_text(post_seg)
            merged_text = _join_texts(strip_provisional_period(pre_asr), post_asr)
            comp = assess_completeness(merged_text)
            if comp.should_withhold_period:
                merged_text = strip_provisional_period(merged_text)
            patch = self.document.apply_asr_update(
                [pre_seg.id, post_seg.id],
                [{
                    "id": pre_seg.id,
                    "text": merged_text,
                    "state": "provisional",
                    "sample_start": pre_seg.sample_start,
                    "sample_end": post_seg.sample_end,
                    "uncertain": bool(pre_seg.uncertain or post_seg.uncertain),
                    "relisten_count": max(pre_seg.relisten_count, post_seg.relisten_count),
                    "valid_passes": max(1, min(pre_seg.valid_passes, post_seg.valid_passes)),
                    "failed": bool(pre_seg.failed or post_seg.failed),
                }],
                expected_asr_versions={
                    pre_seg.id: pre_seg.asr_version,
                    post_seg.id: post_seg.asr_version,
                },
            )
            self._boundary_stable[pre_seg.id] = False
            self._record_word_candidate(pre_seg.id, merged_text)
            await self._emit_patch(patch)
            return True

        # Not a clear continuation -> freeze pre-pause text as-is and insert paragraph break.
        if (
            not pre_seg.edit_conflict
            and not pre_seg.failed
            and not _is_empty_or_punct_only(pre_seg.text)
        ):
            fin_patch = self.document.finalize_segments([pre_seg.id])
            await self._emit_patch(fin_patch)
        brk_patch = self.document.insert_paragraph_break(pre_seg.id, pause_offset)
        await self._emit_patch(brk_patch)
        return False

    async def _review_first_pass(self, seg, pcm: bytes, text: str, draft: str):
        """Return the current segment and text, or discard a stale result."""
        if seg.user_edits or seg.user_touched_boundary or seg.edit_conflict:
            return seg, text

        original_text = text
        history = tuple(self._recent_agreements(seg))
        keys = self._configured_domain_keys
        if self.read_context_fn and 8 * SAMPLE_RATE < len(pcm) // 2 <= 30 * SAMPLE_RATE:
            span = (_term_span(text, draft, history, keys)
                    or _homophone_span(text, draft, history, keys))
            if span:
                target = _CorrectionTarget.of(seg)
                try:
                    heard = await self.read_context_fn(pcm, *span.context(text))
                except Exception:
                    log.exception("复听术语失败，保留原文")
                    heard = ""
                # The reader yields to the live document. Never use the
                # result or add draft words after an edit during the read.
                seg = self.document.get_segment(seg.id)
                if self._closed or not target.accepts(seg):
                    return None
                if seg.user_edits or seg.user_touched_boundary or seg.edit_conflict:
                    return seg, text
                if history != tuple(self._recent_agreements(seg)):
                    return seg, text
                text = span.apply(text, heard)

        text = _recurring_spelling(text, draft, history, keys)
        text = _recover_draft_fillers(text, draft)
        return seg, text if _preserves_terms(original_text, text, keys) else original_text

    async def on_segment_cut(
        self,
        seg_id: str,
        pcm: bytes,
        draft_text: str,
        cut_info: SegmentCutInfo,
        *,
        after_pause_marker: bool = False,
        after_audio_gap: bool = False,
    ):
        if self._closed:
            return
        seg = self.document.get_segment(seg_id)
        if seg is None or seg.state == "finalized":
            return

        self._cut_infos[seg_id] = cut_info
        self._draft_texts[seg_id] = draft_text or ""
        self._latest_sample_end = max(self._latest_sample_end, int(seg.sample_end))
        if after_pause_marker or after_audio_gap:
            self._after_barrier.add(seg_id)

        # Pure silence cut with no speech and empty draft: finalize empty segment cleanly
        # so it never stays stuck in pending_correction.
        if not cut_info.had_speech and _is_empty_or_punct_only(draft_text):
            self._failed_segments.discard(seg_id)
            patch = self.document.apply_asr_update(
                [seg_id],
                [{
                    "id": seg_id,
                    "text": "",
                    "state": "finalized",
                    "sample_start": seg.sample_start,
                    "sample_end": seg.sample_end,
                    "uncertain": False,
                    "relisten_count": seg.relisten_count,
                    "valid_passes": seg.valid_passes,
                    "failed": False,
                }],
                expected_asr_versions={seg_id: seg.asr_version},
            )
            await self._emit_patch(patch)
            await self._finalize_aged_segments()
            return

        seg_asr = _raw_asr_text(seg)
        prev_valid_text = seg_asr if not _is_empty_or_punct_only(seg_asr) else (draft_text or "")
        duration_sec = (
            len(pcm) / (2 * SAMPLE_RATE)
            if pcm
            else max(0.0, (int(seg.sample_end) - int(seg.sample_start)) / SAMPLE_RATE)
        )
        draft_norm = normalize_words(draft_text or "")
        is_benign_short_clip = (
            duration_sec < 1.2
            or not cut_info.had_speech
            or (cut_info.speech_ratio < 0.15 and len(draft_norm) <= 3)
        )

        # First-pass Qwen ALWAYS runs with clean context (context_hint=None).
        first_call_key = (int(seg.sample_start), int(seg.sample_end), None)
        self._attempted_qwen_calls.add(first_call_key)
        target = _CorrectionTarget.of(seg)
        raw_qwen, is_echo, failed, raised_exc = await self._call_qwen_detailed(
            pcm, None, draft_text=draft_text
        )

        seg = self.document.get_segment(seg_id)
        if self._closed or not target.accepts(seg):
            return

        candidate, format_ok = _whole_segment_candidate(
            "" if failed or is_echo else raw_qwen, draft_norm, is_benign_short_clip
        )
        if not candidate:
            benign = is_benign_short_clip and format_ok and not raised_exc
            if benign:
                self._failed_segments.discard(seg_id)
            else:
                self._failed_segments.add(seg_id)
            if not format_ok and _is_empty_or_punct_only(prev_valid_text):
                prev_valid_text = raw_qwen
            patch = self.document.apply_asr_update(
                [seg_id],
                [{
                    "id": seg_id,
                    "text": prev_valid_text,
                    "state": "provisional" if benign else "suspect",
                    "sample_start": seg.sample_start,
                    "sample_end": seg.sample_end,
                    "uncertain": not benign or not _is_empty_or_punct_only(prev_valid_text),
                    "relisten_count": seg.relisten_count,
                    "valid_passes": seg.valid_passes,
                    "failed": not benign,
                }],
                expected_asr_versions={seg_id: seg.asr_version},
            )
            await self._emit_patch(patch)
            if benign:
                await self._finalize_aged_segments()
            return

        if not is_benign_short_clip:
            review = await self._review_first_pass(seg, pcm, candidate, draft_text)
            if review is None:
                return
            seg, candidate = review

        # Retract false internal periods before assessing completeness (unless user touched boundary/conflict).
        if not seg.user_touched_boundary and not seg.edit_conflict:
            candidate = retract_internal_false_periods(candidate)

        # Conservative punctuation on incomplete / ambiguous cuts.
        comp = assess_completeness(candidate)
        if comp.should_withhold_period:
            candidate = strip_provisional_period(candidate)

        self._failed_segments.discard(seg_id)
        self._last_qwen_texts[seg_id] = candidate
        self._record_word_candidate(seg_id, draft_text)
        self._record_word_candidate(seg_id, candidate)

        matched_cfg_terms = (
            list(check_term_risk(candidate, self._configured_domain_terms).domain_terms)
            if self._configured_domain_terms else []
        )
        word_dispute, _ = _has_high_risk_disagreement(
            draft_text, candidate, self._configured_domain_terms
        )

        new_state = "suspect" if word_dispute else "provisional"
        new_uncertain = bool(word_dispute)
        new_valid_passes = seg.valid_passes + 1

        patch = self.document.apply_asr_update(
            [seg_id],
            [{
                "id": seg_id,
                "text": candidate,
                "state": new_state,
                "sample_start": seg.sample_start,
                "sample_end": seg.sample_end,
                "uncertain": new_uncertain,
                "relisten_count": seg.relisten_count,
                "valid_passes": new_valid_passes,
                "failed": False,
            }],
            expected_asr_versions={seg_id: seg.asr_version},
        )
        await self._emit_patch(patch)
        self._boundary_stable[seg_id] = False

        # Re-read segment after document update (may include merged user edits).
        seg = self.document.get_segment(seg_id)
        if seg is None or seg.state == "finalized":
            return

        # Handle post-pause smart continuation before cross-boundary audio relistening.
        # Only consume _paused_pre_seg_id when a substantive post-pause speech segment arrives.
        if after_pause_marker and self._paused_pre_seg_id is not None and not _is_empty_or_punct_only(seg.text):
            pre_id = self._paused_pre_seg_id
            self._paused_pre_seg_id = None
            merged = await self._handle_post_pause_continuation(pre_id, seg_id, seg.text)
            if merged:
                await self._finalize_aged_segments()
                return

        # 1. Safe retroactive context-triggered relisten on earlier unfinalized segments.
        # NEVER pass full raw sentences into MLX Qwen; only short matched cue terms (<= 30 chars).
        retro_triggered_ids: set[str] = set()
        for earlier in self.document.unfinalized_segments():
            if (
                earlier.id == seg_id or earlier.kind != "speech"
                or earlier.sample_end > seg.sample_start
                or self._segments_separated_by_barrier(earlier, seg)
            ):
                continue
            if self._context_triggers_segment(earlier, seg.text, matched_cfg_terms):
                cue_hint = _collect_context_cue_terms(earlier.text, seg.text, matched_cfg_terms)
                if not cue_hint:
                    continue
                retro_triggered_ids.add(earlier.id)
                self._boundary_stable[earlier.id] = False
                self._enqueue_relisten(
                    [earlier.id],
                    reason="context_domain_term",
                    extra_context=cue_hint,
                    context_triggered=True,
                )

        # 2. Focused cross-boundary check with immediately preceding unfinalized segment.
        prev_seg = None
        if not after_pause_marker and not after_audio_gap:
            cand_prev = self._previous_unfinalized_speech(seg_id)
            if cand_prev is not None and not self._segments_separated_by_barrier(cand_prev, seg):
                prev_seg = cand_prev

        if prev_seg is not None and prev_seg.id not in retro_triggered_ids:
            prev_comp = assess_completeness(prev_seg.text)
            prev_cut = self._cut_infos.get(prev_seg.id)
            pause_sec = prev_cut.trailing_silence_sec if prev_cut else 0.0
            decision = decide_boundary(prev_seg.text, seg.text, pause_seconds=pause_sec)
            prev_tail_stripped = prev_seg.text.rstrip()
            cut_adjacent_punct = (
                prev_tail_stripped.endswith(("。", ".", "？", "?"))
                and pause_sec < self.boundary_short_pause_threshold
            )

            protected = (
                decision.reason in ("prev_hard_terminal", "classroom_turn")
                or prev_seg.user_touched_boundary or prev_seg.edit_conflict or seg.edit_conflict
            )
            if protected:
                # Don't turn a skipped boundary job into a longer, overlapping
                # deferred job. Later term cues can still trigger a clean pass.
                self._deferred_high_risk_ids.discard(prev_seg.id)
            should_relisten_boundary = not protected and (
                (prev_cut is not None and prev_cut.cut_reason == "max_duration")
                or (prev_cut is not None and prev_cut.trailing_silence_sec < self.boundary_short_pause_threshold)
                or prev_comp.status in ("incomplete", "ambiguous")
                or decision.action in ("continue_join", "wait")
                or cut_adjacent_punct
            )
            if should_relisten_boundary:
                self._boundary_stable[prev_seg.id] = False
                self._enqueue_relisten(
                    [prev_seg.id, seg_id],
                    reason=f"boundary_{decision.action}",
                    extra_context="",
                )
            elif decision.action == "new_sentence":
                prev_asr = _raw_asr_text(prev_seg)
                if (
                    decision.insert_period
                    and not prev_seg.edit_conflict
                    and not prev_seg.user_touched_boundary
                    and not _has_terminal_punct(prev_seg.text)
                    and not _has_terminal_punct(prev_asr)
                ):
                    upd_text = _ensure_period(prev_asr)
                    p = self.document.apply_asr_update(
                        [prev_seg.id],
                        [{
                            "id": prev_seg.id,
                            "text": upd_text,
                            "state": prev_seg.state,
                            "sample_start": prev_seg.sample_start,
                            "sample_end": prev_seg.sample_end,
                            "uncertain": prev_seg.uncertain,
                            "relisten_count": prev_seg.relisten_count,
                            "valid_passes": prev_seg.valid_passes,
                            "failed": prev_seg.failed,
                        }],
                        expected_asr_versions={prev_seg.id: prev_seg.asr_version},
                    )
                    await self._emit_patch(p)
                self._boundary_stable[prev_seg.id] = True

        # 3. Deferred context-backed relisten for earlier high-risk disputed segments.
        # Whenever a substantive subsequent speech segment arrives, give earlier flagged
        # segments an expanded audio window (and/or cue hint) so we never re-run the exact
        # same (start, end, None) input with no new evidence.
        if self._deferred_high_risk_ids and not _is_empty_or_punct_only(seg.text):
            for flagged_id in list(self._deferred_high_risk_ids):
                if flagged_id == seg_id:
                    continue
                flagged = self.document.get_segment(flagged_id)
                if (
                    flagged is None
                    or flagged.state == "finalized"
                    or flagged.kind != "speech"
                    or flagged.edit_conflict
                ):
                    self._deferred_high_risk_ids.discard(flagged_id)
                    continue
                if flagged.relisten_count >= self.max_relisten_per_segment:
                    self._deferred_high_risk_ids.discard(flagged_id)
                    continue
                if flagged_id in retro_triggered_ids or self._has_pending_job_covering(flagged_id):
                    continue
                if self._segments_separated_by_barrier(flagged, seg):
                    continue
                cue_hint = _collect_context_cue_terms(flagged.text, seg.text, matched_cfg_terms)
                is_adjacent = prev_seg is not None and prev_seg.id == flagged_id
                exp_start = int(flagged.sample_start)
                exp_end = (
                    min(int(seg.sample_end), int(flagged.sample_end) + 3 * SAMPLE_RATE)
                    if is_adjacent
                    else int(flagged.sample_end)
                )
                if is_adjacent:
                    exp_start, exp_end = self._clamp_window_to_barriers(
                        int(flagged.sample_start), int(flagged.sample_end), exp_start, exp_end
                    )
                has_new_audio = is_adjacent and exp_end > int(flagged.sample_end)
                if not has_new_audio and not cue_hint:
                    continue
                self._enqueue_relisten(
                    [flagged_id],
                    reason="deferred_high_risk",
                    extra_context=cue_hint,
                    context_triggered=bool(cue_hint),
                    window_override=(exp_start, exp_end) if has_new_audio else None,
                    context_next_seg_id=seg_id if has_new_audio else None,
                )

        if word_dispute:
            self._deferred_high_risk_ids.add(seg_id)

        # 4. Dynamic retention horizon finalization sweep.
        await self._finalize_aged_segments()

    async def _execute_relisten_job(self, job: dict[str, Any]):
        if self._closed:
            return
        seg_ids: list[str] = job["seg_ids"]
        segs = [self.document.get_segment(sid) for sid in seg_ids]
        if any(s is None or s.state == "finalized" or s.kind != "speech" for s in segs):
            return
        # Do not apply evidence collected for a different version of a span.
        expected = job["expected_asr_versions"]
        for s in segs:
            if s.id in expected and s.asr_version != expected[s.id]:
                return

        # Barrier guard.
        if len(segs) > 1:
            for prev_s, next_s in zip(segs, segs[1:]):
                if self._segments_separated_by_barrier(prev_s, next_s):
                    return

        core_start = int(segs[0].sample_start)
        core_end = int(segs[-1].sample_end)
        if self._crosses_barrier(core_start, core_end):
            return

        window_override: tuple[int, int] | None = job.get("window_override")
        if len(segs) > 1:
            # Focused [cut - half, cut + half] boundary relisten with clean context (context_hint=None).
            prev_seg, next_seg = segs[0], segs[-1]
            cut_sample = (
                int(prev_seg.sample_end)
                if int(prev_seg.sample_end) >= int(next_seg.sample_start)
                else (int(prev_seg.sample_end) + int(next_seg.sample_start)) // 2
            )
            half_samples = int(self.boundary_window_half_seconds * SAMPLE_RATE)
            win_start = max(int(prev_seg.sample_start), cut_sample - half_samples)
            win_end = min(int(next_seg.sample_end), cut_sample + half_samples)
            win_start, win_end = self._clamp_window_to_barriers(
                win_start, win_end, win_start, win_end
            )
            context_hint = None
        elif window_override is not None:
            win_start, win_end = self._clamp_window_to_barriers(
                core_start, core_end, int(window_override[0]), int(window_override[1])
            )
            extra_ctx = job.get("extra_context", "")
            context_hint = (
                self._build_context_hint(set(seg_ids), extra_context=extra_ctx)
                if extra_ctx
                else None
            )
        else:
            win_start, win_end = self._clamp_window_to_barriers(
                core_start, core_end, core_start, core_end
            )
            context_hint = self._build_context_hint(
                set(seg_ids), extra_context=job.get("extra_context", "")
            )

        call_key = (win_start, win_end, context_hint)
        if call_key in self._attempted_qwen_calls:
            return
        self._attempted_qwen_calls.add(call_key)
        if len(segs) == 1 and (job.get("reason") == "deferred_high_risk" or job.get("context_triggered")):
            self._deferred_high_risk_ids.discard(segs[0].id)
        # A clean boundary pass can verify its own earlier ASR output.
        # Never propose user text, failed segments or an expanded context.
        boundary_text = ""
        if self.verify_boundary_fn and len(segs) == 2 and not any(
            s.user_edits or s.user_touched_boundary or s.edit_conflict or s.failed for s in segs
        ):
            left, right = map(_raw_asr_text, segs)
            if left and right:
                boundary_text = left + right
        raw_text, is_echo, failed = await self._transcribe_span(
            win_start, win_end, context_hint, boundary_text=boundary_text
        )

        # Inference yields to incoming edits, saves, audio gaps and other jobs.
        segs = [self.document.get_segment(sid) for sid in seg_ids]
        if self._closed or self._crosses_barrier(win_start, win_end) or any(
            s is None or s.state == "finalized" or s.kind != "speech"
            or s.asr_version != expected.get(s.id) or s.edit_conflict
            for s in segs
        ):
            return
        if len(segs) > 1 and segs[0].user_touched_boundary:
            return

        # A failed attempt is not a valid pass.
        if failed or is_echo:
            for s in segs:
                if s.failed:
                    continue
                self._failed_segments.add(s.id)
                patch = self.document.apply_asr_update(
                    [s.id],
                    [{
                        "id": s.id,
                        "text": _raw_asr_text(s),
                        "state": "suspect",
                        "sample_start": s.sample_start,
                        "sample_end": s.sample_end,
                        "uncertain": True,
                        "relisten_count": s.relisten_count + 1,
                        "valid_passes": s.valid_passes,
                        "failed": True,
                    }],
                    expected_asr_versions={s.id: s.asr_version},
                )
                await self._emit_patch(patch)
            return

        formatted, fmt_ok = _safe_format(raw_text)
        if not fmt_ok or _is_empty_or_punct_only(formatted):
            for s in segs:
                self._failed_segments.add(s.id)
                patch = self.document.apply_asr_update(
                    [s.id],
                    [{
                        "id": s.id,
                        "text": _raw_asr_text(s),
                        "state": "suspect",
                        "sample_start": s.sample_start,
                        "sample_end": s.sample_end,
                        "uncertain": True,
                        "relisten_count": s.relisten_count + 1,
                        "valid_passes": s.valid_passes,
                        "failed": True,
                    }],
                    expected_asr_versions={s.id: s.asr_version},
                )
                await self._emit_patch(patch)
            return

        relisten_text = formatted.strip()

        if len(segs) == 1:
            seg = segs[0]
            prev_text = _raw_asr_text(seg)
            # If this single-segment relisten used an expanded window overlapping the next segment,
            # extract only the portion belonging to `seg` and avoid overwriting with `next_seg`'s text.
            if win_end > int(seg.sample_end):
                ctx_next_id = job.get("context_next_seg_id")
                ctx_next_seg = self.document.get_segment(ctx_next_id) if ctx_next_id else None
                ctx_next_asr = _raw_asr_text(ctx_next_seg) if ctx_next_seg is not None else ""
                aligned = None
                if ctx_next_seg is not None and not _is_empty_or_punct_only(ctx_next_asr):
                    aligned = patch_boundary_from_relisten(prev_text, ctx_next_asr, relisten_text)
                if aligned is None:
                    # Expanded window failed to anchor against adjacent next segment; keep existing text.
                    patch_keep = self.document.apply_asr_update(
                        [seg.id],
                        [{
                            "id": seg.id,
                            "text": prev_text,
                            "state": "suspect",
                            "sample_start": seg.sample_start,
                            "sample_end": seg.sample_end,
                            "uncertain": True,
                            "relisten_count": seg.relisten_count + 1,
                            "valid_passes": seg.valid_passes,
                            "failed": False,
                        }],
                        expected_asr_versions={seg.id: seg.asr_version},
                    )
                    await self._emit_patch(patch_keep)
                    return
                relisten_text = aligned[0]
                prev_norm_len = len(normalize_words(prev_text))
                rel_norm_len = len(normalize_words(relisten_text))
                expanded_too_long = prev_norm_len > 0 and rel_norm_len > max(
                    int(prev_norm_len * 1.4), prev_norm_len + 6
                )
                truncated_too_short = prev_norm_len >= 8 and rel_norm_len < int(prev_norm_len * 0.80)
                if expanded_too_long or truncated_too_short:
                    patch_keep = self.document.apply_asr_update(
                        [seg.id],
                        [{
                            "id": seg.id,
                            "text": prev_text,
                            "state": "suspect",
                            "sample_start": seg.sample_start,
                            "sample_end": seg.sample_end,
                            "uncertain": True,
                            "relisten_count": seg.relisten_count + 1,
                            "valid_passes": seg.valid_passes,
                            "failed": False,
                        }],
                        expected_asr_versions={seg.id: seg.asr_version},
                    )
                    await self._emit_patch(patch_keep)
                    return

            if not seg.user_touched_boundary and not seg.edit_conflict:
                relisten_text = retract_internal_false_periods(relisten_text)
            comp = assess_completeness(relisten_text)
            if comp.should_withhold_period:
                relisten_text = strip_provisional_period(relisten_text)

            words_same = words_equivalent(prev_text, relisten_text)
            bounds_same = boundaries_equivalent(prev_text, relisten_text)
            new_relisten = seg.relisten_count + 1
            self._record_word_candidate(seg.id, relisten_text)
            self._last_qwen_texts[seg.id] = relisten_text
            self._failed_segments.discard(seg.id)

            if words_same:
                new_valid_passes = seg.valid_passes + 1
                new_uncertain = False if bounds_same else seg.uncertain
                new_state = "provisional" if not new_uncertain else "suspect"
                chosen_text = relisten_text
            else:
                new_uncertain = True
                new_state = "suspect"
                supported = (
                    not has_high_risk_word_diff(prev_text, relisten_text)
                    or _hunk_corroborated_by_draft(
                        prev_text, relisten_text, self._draft_texts.get(seg.id, "")
                    )
                    or self._word_history.get(seg.id, []).count(normalize_words(relisten_text)) >= 2
                    or (
                        job.get("context_triggered")
                        and _context_supports_change(prev_text, relisten_text, job.get("extra_context", ""))
                    )
                )
                if not supported:
                    chosen_text = prev_text
                    new_valid_passes = seg.valid_passes
                    self._last_qwen_texts[seg.id] = prev_text
                else:
                    new_valid_passes = 1
                    chosen_text = relisten_text
                    if new_relisten >= self.max_relisten_per_segment and comp.status == "complete":
                        chosen_text = self._best_supported_text(seg.id, relisten_text)

            patch = self.document.apply_asr_update(
                [seg.id],
                [{
                    "id": seg.id,
                    "text": chosen_text,
                    "state": new_state,
                    "sample_start": seg.sample_start,
                    "sample_end": seg.sample_end,
                    "uncertain": new_uncertain,
                    "relisten_count": new_relisten,
                    "valid_passes": new_valid_passes,
                    "failed": False,
                }],
                expected_asr_versions={seg.id: seg.asr_version},
            )
            await self._emit_patch(patch)

            if job.get("context_triggered") and words_same:
                self._boundary_stable[seg.id] = comp.status == "complete"
            if words_same and comp.status == "complete" and self._boundary_stable.get(seg.id, False):
                await self._finalize_aged_segments()
            elif (
                not words_same
                and new_relisten < self.max_relisten_per_segment
                and not self._has_pending_job_covering(seg.id)
                and (win_start, win_end, None) not in self._attempted_qwen_calls
            ):
                # Only re-listen when the audio+hint pair hasn't already been attempted.
                self._enqueue_relisten([seg.id], reason="unstable_relisten")
            elif new_relisten >= self.max_relisten_per_segment and comp.status == "complete":
                if self._boundary_stable.get(seg.id, False):
                    await self._finalize_aged_segments()
            return

        # Multi-segment (focused cross-boundary) relisten.
        prev_seg, next_seg = segs[0], segs[-1]
        self._deferred_high_risk_ids.discard(prev_seg.id)
        prev_asr = _raw_asr_text(prev_seg)
        next_asr = _raw_asr_text(next_seg)
        prev_cut = self._cut_infos.get(prev_seg.id)
        pause_sec = prev_cut.trailing_silence_sec if prev_cut else 0.0
        total_dur_sec = (int(next_seg.sample_end) - int(prev_seg.sample_start)) / SAMPLE_RATE
        decision = decide_boundary(
            prev_asr,
            next_asr,
            pause_seconds=pause_sec,
            relisten_joined_text=relisten_text,
        )
        for s in segs:
            self._failed_segments.discard(s.id)

        prev_covered_full = (
            win_start <= int(prev_seg.sample_start) and win_end >= int(prev_seg.sample_end)
        )
        next_covered_full = (
            win_start <= int(next_seg.sample_start) and win_end >= int(next_seg.sample_end)
        )

        # A focused window can cover only the middle 8 s of a 12 s pair.
        # Never replace both segments wholesale unless every word is accounted
        # for. Partial or disputed observations go through the anchored patch.
        if (
            total_dur_sec <= 12.0 and decision.reason == "relisten_continuous"
            and prev_covered_full and next_covered_full
            and words_equivalent(prev_asr + next_asr, relisten_text)
        ):
            had_period = prev_asr.rstrip().endswith(("。", "."))
            merged_text = decision.merged_text or relisten_text
            comp = assess_completeness(merged_text)
            if comp.should_withhold_period:
                merged_text = strip_provisional_period(merged_text)
            new_relisten = max(s.relisten_count for s in segs) + 1
            uncertain = any(s.uncertain for s in segs)
            patch = self.document.apply_asr_update(
                [s.id for s in segs],
                [{
                    "id": prev_seg.id,
                    "text": merged_text,
                    "state": "suspect" if uncertain else "provisional",
                    "sample_start": prev_seg.sample_start,
                    "sample_end": next_seg.sample_end,
                    "uncertain": uncertain,
                    "relisten_count": new_relisten,
                    "valid_passes": min(s.valid_passes for s in segs) + 1,
                    "failed": False,
                }],
                expected_asr_versions={s.id: s.asr_version for s in segs},
            )
            if patch is None:
                return
            # The previous candidates covered only the left segment. They can
            # no longer be used as evidence for replacing the whole pair.
            self._draft_texts[prev_seg.id] = "".join(self._draft_texts.get(s.id, "") for s in segs)
            self._word_history.pop(prev_seg.id, None)
            self._word_text_map.pop(prev_seg.id, None)
            self._record_word_candidate(prev_seg.id, merged_text)
            self._last_qwen_texts[prev_seg.id] = merged_text
            self._boundary_stable[prev_seg.id] = False
            await self._emit_patch(patch)
            self.boundary_revisions.append({
                "prev_id": prev_seg.id,
                "next_id": next_seg.id,
                "mode": "merge_1unit",
                "before_prev": prev_asr,
                "before_next": next_asr,
                "after_prev": merged_text,
                "after_next": "",
                "relisten_text": relisten_text,
                "retracted_period": had_period,
                "changed": True,
            })
            return

        # Surgical 2-unit boundary patch (keeps segments bounded while moving cut / retracting false periods).
        patch_res = patch_boundary_from_relisten(prev_asr, next_asr, relisten_text)
        if patch_res is not None:
            new_prev, new_next, changed = patch_res
            allow_recovery = not any(
                s.user_edits or s.user_touched_boundary or s.edit_conflict or s.failed for s in segs
            )
            draft_left = self._draft_texts.get(prev_seg.id, "")
            draft_right = self._draft_texts.get(next_seg.id, "")
            draft_comb = draft_left + draft_right
            if changed and not prev_seg.edit_conflict and not next_seg.edit_conflict:
                next_comp = assess_completeness(new_next)
                if next_comp.should_withhold_period:
                    new_next = strip_provisional_period(new_next)

                old_comb = prev_asr + next_asr
                if allow_recovery:
                    new_prev, new_next = _retain_spoken_particle(old_comb, new_prev, new_next, draft_comb)
                new_comb = new_prev + new_next
                word_diff_risk = has_high_risk_word_diff(old_comb, new_comb)
                word_change_blocked = False
                if word_diff_risk:
                    corroborated = _hunk_corroborated_by_draft(
                        old_comb, new_comb, draft_comb, cut=len(normalize_words(prev_asr))
                    )
                    if not corroborated and allow_recovery:
                        corroborated = _repeat_at_cut(
                            prev_asr, next_asr, new_prev, new_next, relisten_text,
                            draft_left, draft_right,
                        )
                    if not corroborated:
                        # Check prior pass history corroboration.
                        prev_hist = self._word_history.get(prev_seg.id, [])
                        next_hist = self._word_history.get(next_seg.id, [])
                        new_prev_norm = normalize_words(new_prev)
                        new_next_norm = normalize_words(new_next)
                        prev_seen = prev_hist.count(new_prev_norm) >= 1 and not words_equivalent(prev_asr, new_prev)
                        next_seen = next_hist.count(new_next_norm) >= 1 and not words_equivalent(next_asr, new_next)
                        corroborated = (
                            (prev_seen or words_equivalent(prev_asr, new_prev))
                            and (next_seen or words_equivalent(next_asr, new_next))
                            and (prev_seen or next_seen)
                        )
                    if not corroborated:
                        new_prev, new_next = _apply_boundary_punct_only(
                            prev_asr, next_asr, new_prev, new_next, relisten_decision=decision
                        )
                        word_change_blocked = True

                if allow_recovery and words_equivalent(old_comb, new_prev + new_next):
                    new_prev, new_next = _recover_relisten_omission(
                        new_prev, new_next, relisten_text, draft_comb,
                        protected=self._configured_domain_keys,
                    )

                had_period = prev_asr.rstrip().endswith(("。", "."))
                new_prev_stripped = new_prev.rstrip()
                old_period_count = prev_asr.count("。") + next_asr.count("。")
                new_period_count = new_prev.count("。") + new_next.count("。")
                retracted_period = (
                    (had_period and not new_prev_stripped.endswith(("。", ".")))
                    or (new_period_count < old_period_count)
                )
                prev_uncertain = bool(prev_seg.uncertain) or word_change_blocked
                next_uncertain = bool(next_seg.uncertain) or word_change_blocked
                prev_vp_inc = 1 if (prev_covered_full and not prev_uncertain and not word_change_blocked) else 0
                next_vp_inc = 1 if (next_covered_full and not next_uncertain and not word_change_blocked) else 0
                unit_prev = {
                    "id": prev_seg.id,
                    "text": new_prev,
                    "state": "suspect" if prev_uncertain else "provisional",
                    "sample_start": prev_seg.sample_start,
                    "sample_end": prev_seg.sample_end,
                    "uncertain": prev_uncertain,
                    "relisten_count": prev_seg.relisten_count + 1,
                    "valid_passes": prev_seg.valid_passes + prev_vp_inc,
                    "failed": False,
                }
                unit_next = {
                    "id": next_seg.id,
                    "text": new_next,
                    "state": "suspect" if next_uncertain else "provisional",
                    "sample_start": next_seg.sample_start,
                    "sample_end": next_seg.sample_end,
                    "uncertain": next_uncertain,
                    "relisten_count": next_seg.relisten_count + 1,
                    "valid_passes": next_seg.valid_passes + next_vp_inc,
                    "failed": False,
                }
                p_upd = self.document.apply_asr_update(
                    [prev_seg.id, next_seg.id],
                    [unit_prev, unit_next],
                    expected_asr_versions={
                        prev_seg.id: prev_seg.asr_version,
                        next_seg.id: next_seg.asr_version,
                    },
                )
                await self._emit_patch(p_upd)
                self._last_qwen_texts[prev_seg.id] = new_prev
                self._last_qwen_texts[next_seg.id] = new_next
                self.boundary_revisions.append({
                    "prev_id": prev_seg.id,
                    "next_id": next_seg.id,
                    "mode": "patch_2unit",
                    "before_prev": prev_asr,
                    "before_next": next_asr,
                    "after_prev": new_prev,
                    "after_next": new_next,
                    "relisten_text": relisten_text,
                    "retracted_period": retracted_period,
                    "word_change_blocked": word_change_blocked,
                    "changed": True,
                })
                new_prev_comp = assess_completeness(new_prev)
                can_confirm = (
                    new_prev_comp.status == "complete"
                    or (new_prev_comp.status == "ambiguous" and _has_terminal_punct(new_prev))
                )
                if new_prev_comp.status == "ambiguous" and _has_terminal_punct(new_prev):
                    self._boundary_resolved_by_relisten.add(prev_seg.id)
                self._boundary_stable[prev_seg.id] = can_confirm
                await self._finalize_aged_segments()
                return

            # The cut can be correct while the tail of the preceding
            # segment is missing a spoken particle. No second-segment edit
            # or confirmation credit is appropriate in this case.
            if allow_recovery and draft_comb and any(c in relisten_text for c in "啊哦"):
                restored, _ = _recover_relisten_omission(
                    prev_asr, next_asr, relisten_text, draft_comb,
                    protected=self._configured_domain_keys, fragments=False,
                )
                if restored != prev_asr and not has_high_risk_word_diff(prev_asr, restored):
                    prev_asr = restored
                    self._last_qwen_texts[prev_seg.id] = restored

            # Boundary confirmed unchanged.
            prev_comp = assess_completeness(prev_asr)
            prev_uncertain = bool(prev_seg.uncertain)
            prev_vp_inc = 1 if (prev_covered_full and not prev_uncertain) else 0
            p_confirm = self.document.apply_asr_update(
                [prev_seg.id],
                [{
                    "id": prev_seg.id,
                    "text": prev_asr,
                    "state": "suspect" if prev_uncertain else "provisional",
                    "sample_start": prev_seg.sample_start,
                    "sample_end": prev_seg.sample_end,
                    "uncertain": prev_uncertain,
                    "relisten_count": prev_seg.relisten_count + 1,
                    "valid_passes": prev_seg.valid_passes + prev_vp_inc,
                    "failed": False,
                }],
                expected_asr_versions={prev_seg.id: prev_seg.asr_version},
            )
            await self._emit_patch(p_confirm)
            can_confirm_amb = (
                prev_comp.status == "ambiguous" and _has_terminal_punct(prev_asr)
            )
            if can_confirm_amb:
                self._boundary_resolved_by_relisten.add(prev_seg.id)
            self._boundary_stable[prev_seg.id] = (
                prev_comp.status == "complete" or can_confirm_amb
            )
            await self._finalize_aged_segments()
            return

        # Fallback when anchors could not be aligned in relisten_text.
        # NEVER increment valid_passes on anchor-alignment fallback!
        new_relisten = max(s.relisten_count for s in segs) + 1
        prev_text_out = prev_asr
        if (
            decision.action == "new_sentence"
            and decision.insert_period
            and not prev_seg.edit_conflict
            and not prev_seg.user_touched_boundary
            and not _has_terminal_punct(prev_text_out)
        ):
            prev_text_out = _ensure_period(prev_text_out)
        prev_comp = assess_completeness(prev_text_out)
        prev_uncertain = bool(prev_seg.uncertain)
        p1 = self.document.apply_asr_update(
            [prev_seg.id],
            [{
                "id": prev_seg.id,
                "text": prev_text_out,
                "state": "suspect" if prev_uncertain else "provisional",
                "sample_start": prev_seg.sample_start,
                "sample_end": prev_seg.sample_end,
                "uncertain": prev_uncertain,
                "relisten_count": new_relisten,
                "valid_passes": prev_seg.valid_passes,
                "failed": False,
            }],
            expected_asr_versions={prev_seg.id: prev_seg.asr_version},
        )
        await self._emit_patch(p1)
        can_confirm_ambiguous = (
            decision.reason == "relisten_split"
            and prev_comp.status == "ambiguous"
            and _has_terminal_punct(prev_text_out)
        )
        if can_confirm_ambiguous:
            self._boundary_resolved_by_relisten.add(prev_seg.id)
        self._boundary_stable[prev_seg.id] = (
            prev_comp.status == "complete" or can_confirm_ambiguous
        )
        await self._finalize_aged_segments()

    async def drain(self):
        """Execute all coalesced pending relisten jobs until the queue empties."""
        if self._closed:
            self._pending_jobs.clear()
            return
        # Hard guard against unexpected runaway enqueue loops.
        max_steps = max(20, len(self.document.unfinalized_segments()) * (self.max_relisten_per_segment + 2))
        steps = 0
        while self._pending_jobs and steps < max_steps and not self._closed:
            steps += 1
            _, job = self._pending_jobs.popitem(last=False)
            await self._execute_relisten_job(job)

    async def on_long_silence(self, continuous_quiet_sec: float, cutoff_sample: int | None = None):
        """Finalize semantically complete unfinalized clauses on sustained classroom silence.

        Skips draft/pending_correction segments and segments extending beyond cutoff_sample.
        Retracts internal false periods, splits complete prefixes from open tails, and NEVER
        increments valid_passes.
        """
        if self._closed or continuous_quiet_sec < self.long_silence_seconds:
            return
        to_finalize: list[str] = []
        for seg in list(self.document.unfinalized_segments()):
            if seg.state not in ("provisional", "suspect"):
                continue
            if cutoff_sample is not None and int(seg.sample_end) > int(cutoff_sample):
                continue
            if seg.kind != "speech" or seg.failed or seg.edit_conflict:
                continue
            if _is_empty_or_punct_only(seg.text):
                continue

            if not seg.user_touched_boundary and not seg.edit_conflict:
                seg_asr = _raw_asr_text(seg)
                cleaned = retract_internal_false_periods(seg_asr)
                if cleaned != seg_asr:
                    p_clean = self.document.apply_asr_update(
                        [seg.id],
                        [{
                            "id": seg.id,
                            "text": cleaned,
                            "state": seg.state,
                            "sample_start": seg.sample_start,
                            "sample_end": seg.sample_end,
                            "uncertain": seg.uncertain,
                            "relisten_count": seg.relisten_count,
                            "valid_passes": seg.valid_passes,
                            "failed": False,
                        }],
                        expected_asr_versions={seg.id: seg.asr_version},
                    )
                    await self._emit_patch(p_clean)
                    seg = self.document.get_segment(seg.id)
                    if (
                        seg is None
                        or seg.state not in ("provisional", "suspect")
                        or seg.failed
                        or seg.edit_conflict
                    ):
                        continue

            comp = assess_completeness(seg.text)
            if comp.status == "complete":
                # Keep uncertain=True as-is if disputed; do NOT increment valid_passes.
                to_finalize.append(seg.id)
                continue

            seg_asr = _raw_asr_text(seg)
            split_res = split_complete_prefix_and_open_tail(seg_asr)
            if split_res is not None:
                prefix, open_tail = split_res
                split_pos = seg_asr.find(open_tail, len(prefix))
                if split_pos < 0:
                    split_pos = len(prefix)
                if not _user_edits_straddle_split(seg, split_pos):
                    seg_start = int(seg.sample_start)
                    seg_end = int(seg.sample_end)
                    total_samples = seg_end - seg_start
                    split_sample = seg_start + int(total_samples * len(prefix) / max(1, len(seg_asr)))
                    if total_samples >= 2:
                        split_sample = max(seg_start + 1, min(seg_end - 1, split_sample))
                    prefix_unit = {
                        "id": seg.id,
                        "text": prefix,
                        "state": "finalized",
                        "sample_start": seg_start,
                        "sample_end": split_sample,
                        "uncertain": bool(seg.uncertain),
                        "relisten_count": int(seg.relisten_count),
                        "valid_passes": int(seg.valid_passes),
                        "failed": False,
                    }
                    tail_unit = {
                        "id": None,
                        "text": open_tail,
                        "state": seg.state,
                        "sample_start": split_sample,
                        "sample_end": seg_end,
                        "uncertain": bool(seg.uncertain),
                        "relisten_count": int(seg.relisten_count),
                        "valid_passes": int(seg.valid_passes),
                        "failed": False,
                    }
                    p_split = self.document.apply_asr_update(
                        [seg.id],
                        [prefix_unit, tail_unit],
                        expected_asr_versions={seg.id: seg.asr_version},
                    )
                    await self._emit_patch(p_split)
                    if p_split is not None and self._paused_pre_seg_id == seg.id:
                        segs_out = p_split.get("segments") or []
                        if len(segs_out) >= 2 and segs_out[1].get("id"):
                            self._paused_pre_seg_id = str(segs_out[1]["id"])
        if to_finalize:
            patch = self.document.finalize_segments(to_finalize)
            await self._emit_patch(patch)

    async def on_pause_boundary(self, sample_offset: int, reason: str):
        """Handle manual/system pause boundary without hallucinating words or merging across pause."""
        if self._closed:
            return
        candidates = [
            s for s in self.document.unfinalized_segments()
            if s.kind == "speech" and int(s.sample_end) <= int(sample_offset)
        ]
        if not candidates:
            self._paused_pre_seg_id = None
            return

        last_seg = candidates[-1]
        earlier_complete = [
            s.id for s in candidates[:-1]
            if not s.failed and not s.edit_conflict
            and not _is_empty_or_punct_only(s.text)
            and assess_completeness(s.text).status == "complete"
        ]
        if earlier_complete:
            patch = self.document.finalize_segments(earlier_complete)
            await self._emit_patch(patch)

        last_seg = self.document.get_segment(last_seg.id)
        if last_seg is None or last_seg.state == "finalized":
            self._paused_pre_seg_id = None
            return

        if (
            last_seg.user_touched_boundary
            or _is_empty_or_punct_only(last_seg.text)
            or last_seg.text.rstrip(" \t\r").endswith(("。", "！", "？", ".", "!", "?", "\n"))
        ):
            self._paused_pre_seg_id = None
            if not last_seg.failed and not last_seg.edit_conflict and not _is_empty_or_punct_only(last_seg.text):
                patch = self.document.finalize_segments([last_seg.id])
                await self._emit_patch(patch)
            brk = self.document.insert_paragraph_break(last_seg.id, int(sample_offset))
            await self._emit_patch(brk)
            return

        comp = assess_completeness(last_seg.text)
        if comp.status == "incomplete" and not last_seg.failed and not last_seg.edit_conflict:
            # Keep open without forcing a period; next post-pause segment decides merge vs break.
            self._paused_pre_seg_id = last_seg.id
            return

        # Complete or ambiguous pre-pause clause: finalize complete as-is (do not force period on ambiguous)
        # and insert paragraph break unless it is explicitly incomplete.
        self._paused_pre_seg_id = None
        if comp.status == "complete" and not last_seg.failed and not last_seg.edit_conflict:
            patch = self.document.finalize_segments([last_seg.id])
            await self._emit_patch(patch)
            brk = self.document.insert_paragraph_break(last_seg.id, int(sample_offset))
            await self._emit_patch(brk)
        elif not last_seg.failed and not last_seg.edit_conflict:
            # Ambiguous -> never merge across pause; freeze as-is and break paragraph.
            patch = self.document.finalize_segments([last_seg.id])
            await self._emit_patch(patch)
            brk = self.document.insert_paragraph_break(last_seg.id, int(sample_offset))
            await self._emit_patch(brk)

    async def on_audio_gap(self, sample_offset: int, duration_ms: int, reason: str):
        """Record barrier effect of an audio gap: never relisten or merge across it."""
        if self._paused_pre_seg_id is not None:
            pre_seg = self.document.get_segment(self._paused_pre_seg_id)
            if pre_seg is not None and int(pre_seg.sample_end) <= int(sample_offset):
                self._paused_pre_seg_id = None
        # Cancel any queued relisten job that would cross the gap.
        for key, job in list(self._pending_jobs.items()):
            segs = [self.document.get_segment(sid) for sid in job["seg_ids"]]
            if any(s is None for s in segs) or segs[0].sample_start < sample_offset < segs[-1].sample_end:
                del self._pending_jobs[key]

    async def _review_failed_cut(self, sid, target, pcm, draft) -> AudioReview | None:
        """An independent read must corroborate any recovery after the ordinary retry."""
        def current():
            seg = self.document.get_segment(sid)
            return (not self._closed and target.needs_retry(seg) and not seg.user_edits
                    and not seg.user_touched_boundary and not seg.valid_passes)

        if not self.review_empty_fn or not current() or self._crosses_barrier(target.start, target.end):
            return None
        review = await self.review_empty_fn(pcm)
        if review is None or not current():
            return None
        if review.non_speech:
            return review if not (draft.strip() or target.raw.strip() or review.words) else None
        if not review.words:
            return None
        if draft.strip() or target.raw.strip():
            # Never replace a conflicting draft with the independent model's guess.
            existing = target.raw or draft
            if normalize_words(existing) == review.words == normalize_words(draft or existing):
                return AudioReview(words=existing)
            return None

        # Two whole-window calls gave no text. Change the window, not the
        # prompt. Require both halves and exact agreement on all spoken words.
        cut = quiet_split(pcm)
        if cut is None:
            return None
        parts = []
        for piece in (pcm[:cut], pcm[cut:]):
            text, echo, failed, _ = await self._call_qwen_detailed(piece, None)
            if not current() or failed or echo or not text:
                return None
            parts.append(text)
        joined = _join_texts(*parts)
        return AudioReview(words=joined) if normalize_words(joined) == review.words else None

    async def on_save_finalize(self) -> list[str]:
        """Retry failed cuts, review unresolved blanks and report remaining failures."""
        if not self._closed:
            to_retry = [
                (seg.id, _CorrectionTarget.of(seg)) for seg in self.document.unfinalized_segments()
                if seg.kind == "speech" and seg.failed and not seg.edit_conflict
            ]
            # Bound extra work for a long recording with many failed cuts.
            review_budget = 5.0
            for sid, target in to_retry:
                # A previous retry may have yielded to an edit or another save.
                if self._closed or not target.needs_retry(self.document.get_segment(sid)):
                    continue
                try:
                    pcm = self.read_audio_fn(int(target.start), int(target.end))
                except Exception as exc:
                    log.warning("Save retry read_audio_fn failed for %s: %s", sid, exc)
                    continue
                if not pcm or len(pcm) != 2 * (target.end - target.start):
                    continue
                raw_qwen, is_echo, failed, raised_exc = await self._call_qwen_detailed(pcm, None)
                seg_now = self.document.get_segment(sid)
                if self._closed or not target.needs_retry(seg_now):
                    continue
                cut_info = self._cut_infos.get(seg_now.id)
                duration_sec = len(pcm) / (2 * SAMPLE_RATE)
                draft_text = self._draft_texts.get(seg_now.id, _raw_asr_text(seg_now))
                draft_norm = normalize_words(draft_text or "")
                is_benign_short = (
                    duration_sec < 1.2
                    or (cut_info is not None and not cut_info.had_speech)
                    or (cut_info is not None and cut_info.speech_ratio < 0.15 and len(draft_norm) <= 3)
                )
                candidate, format_ok = _whole_segment_candidate(
                    "" if failed or is_echo else raw_qwen, draft_norm, is_benign_short
                )
                background = False
                if (self.review_empty_fn and not raw_qwen and not is_echo and not raised_exc
                        and not is_benign_short and review_budget > 0):
                    started = asyncio.get_running_loop().time()
                    try:
                        async with asyncio.timeout(min(3.0, review_budget)):
                            review = await self._review_failed_cut(sid, target, pcm, draft_text)
                    except Exception as exc:
                        log.warning("空段复核未完成 (%s, %s)，保留失败提示", sid, type(exc).__name__)
                        review = None
                    finally:
                        review_budget -= asyncio.get_running_loop().time() - started
                    seg_now = self.document.get_segment(sid)
                    if self._closed or not target.needs_retry(seg_now):
                        continue
                    if review is not None:
                        background = review.non_speech
                        if review.words:
                            candidate, format_ok = _whole_segment_candidate(review.words, draft_norm, False)
                        if background or candidate:
                            log.info("空段复核 %s [%d,%d) %s", sid, target.start, target.end,
                                     "确认非语音" if background else "交叉验证通过")
                if not candidate:
                    if background or (is_benign_short and format_ok and not raised_exc):
                        self._failed_segments.discard(seg_now.id)
                        seg_now_asr = _raw_asr_text(seg_now)
                        p_benign = self.document.apply_asr_update(
                            [seg_now.id],
                            [{
                                "id": seg_now.id,
                                "text": seg_now_asr,
                                "state": "finalized" if background else "provisional",
                                "sample_start": seg_now.sample_start,
                                "sample_end": seg_now.sample_end,
                                "uncertain": bool(seg_now_asr and not _is_empty_or_punct_only(seg_now_asr)),
                                "relisten_count": seg_now.relisten_count + 1,
                                "valid_passes": seg_now.valid_passes,
                                "failed": False,
                            }],
                            expected_asr_versions={seg_now.id: seg_now.asr_version},
                        )
                        if background and p_benign is not None:
                            self.verified_background.append((target.start, target.end))
                        await self._emit_patch(p_benign)
                    continue
                comp = assess_completeness(candidate)
                if comp.should_withhold_period:
                    candidate = strip_provisional_period(candidate)
                self._failed_segments.discard(seg_now.id)
                self._last_qwen_texts[seg_now.id] = candidate
                p_ok = self.document.apply_asr_update(
                    [seg_now.id],
                    [{
                        "id": seg_now.id,
                        "text": candidate,
                        "state": "provisional",
                        "sample_start": seg_now.sample_start,
                        "sample_end": seg_now.sample_end,
                        "uncertain": False,
                        "relisten_count": seg_now.relisten_count + 1,
                        "valid_passes": seg_now.valid_passes + 1,
                        "failed": False,
                    }],
                    expected_asr_versions={seg_now.id: seg_now.asr_version},
                )
                await self._emit_patch(p_ok)

        self._closed = True
        self._pending_jobs.clear()
        self._paused_pre_seg_id = None

        failed_ids: list[str] = []
        complete_ids: list[str] = []

        for seg in self.document.unfinalized_segments():
            if seg.kind != "speech":
                continue
            if seg.failed:
                if seg.id not in failed_ids:
                    failed_ids.append(seg.id)
                continue
            if seg.edit_conflict:
                continue
            if _is_empty_or_punct_only(seg.text):
                continue
            comp = assess_completeness(seg.text)
            if comp.status == "complete":
                complete_ids.append(seg.id)

        for sid in sorted(self._failed_segments):
            s = self.document.get_segment(sid)
            if s is not None and s.failed and sid not in failed_ids:
                failed_ids.append(sid)

        if complete_ids:
            patch = self.document.finalize_segments(complete_ids, force_save=True)
            await self._emit_patch(patch)

        return failed_ids

"""Versioned lecture document with 3-way anchor merge and deletion tombstones.

All client edit indices (`start`, `end`) are 0-based Unicode code point indices
(Python native `str` indices) into `rendered_text()` at `base_version`.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Iterable

TERMINAL_PUNCTUATION = frozenset("。！？.!?")
VALID_STATES = frozenset({"draft", "pending_correction", "provisional", "suspect", "finalized"})
VALID_KINDS = frozenset({"speech", "break"})
MAX_HISTORY_VERSIONS = 200
PERSISTED_HISTORY_VERSIONS = 25
CONTEXT_WINDOW = 16
# id, audio start/end, Unicode start/end, displayed text, kind
HistoryEntry = tuple[str, int, int, int, int, str, str]


@dataclass
class UserEditPatch:
    old_text: str
    new_text: str
    left_context: str = ""
    right_context: str = ""
    start_hint: int = 0
    end_hint: int = 0
    is_deletion: bool = False
    edit_id: str = ""

    def __post_init__(self):
        if self.old_text and not self.new_text:
            self.is_deletion = True

    def to_dict(self) -> dict:
        return {
            "old_text": self.old_text,
            "new_text": self.new_text,
            "left_context": self.left_context,
            "right_context": self.right_context,
            "start_hint": self.start_hint,
            "end_hint": self.end_hint,
            "is_deletion": self.is_deletion,
            "edit_id": self.edit_id,
        }

    @classmethod
    def from_dict(cls, data: dict) -> UserEditPatch:
        return cls(
            old_text=str(data.get("old_text", "")),
            new_text=str(data.get("new_text", "")),
            left_context=str(data.get("left_context", "")),
            right_context=str(data.get("right_context", "")),
            start_hint=int(data.get("start_hint", 0)),
            end_hint=int(data.get("end_hint", 0)),
            is_deletion=bool(data.get("is_deletion", False)),
            edit_id=str(data.get("edit_id", "")),
        )


@dataclass
class DocSegment:
    id: str
    text: str
    state: str = "draft"
    kind: str = "speech"
    sample_start: int = 0
    sample_end: int = 0
    asr_version: int = 1
    uncertain: bool = False
    edit_conflict: bool = False
    user_touched_boundary: bool = False
    relisten_count: int = 0
    valid_passes: int = 0
    failed: bool = False
    user_edits: list[UserEditPatch] = field(default_factory=list)
    last_asr_text: str = ""

    def __post_init__(self):
        if self.state not in VALID_STATES:
            raise ValueError(f"Invalid segment state: {self.state}")
        if self.kind not in VALID_KINDS:
            raise ValueError(f"Invalid segment kind: {self.kind}")
        if not self.last_asr_text and not self.user_edits and self.kind == "speech":
            self.last_asr_text = self.text

    def to_wire_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "state": self.state,
            "kind": self.kind,
            "sample_start": self.sample_start,
            "sample_end": self.sample_end,
            "asr_version": self.asr_version,
            "uncertain": bool(self.uncertain),
        }

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "state": self.state,
            "kind": self.kind,
            "sample_start": self.sample_start,
            "sample_end": self.sample_end,
            "asr_version": self.asr_version,
            "uncertain": bool(self.uncertain),
            "edit_conflict": bool(self.edit_conflict),
            "user_touched_boundary": bool(self.user_touched_boundary),
            "relisten_count": int(self.relisten_count),
            "valid_passes": int(self.valid_passes),
            "failed": bool(self.failed),
            "user_edits": [e.to_dict() for e in self.user_edits],
            "last_asr_text": self.last_asr_text,
        }

    @classmethod
    def from_dict(cls, data: dict) -> DocSegment:
        edits = [UserEditPatch.from_dict(e) for e in data.get("user_edits", [])]
        seg = cls(
            id=str(data["id"]),
            text=str(data.get("text", "")),
            state=str(data.get("state", "draft")),
            kind=str(data.get("kind", "speech")),
            sample_start=int(data.get("sample_start", 0)),
            sample_end=int(data.get("sample_end", 0)),
            asr_version=int(data.get("asr_version", 1)),
            uncertain=bool(data.get("uncertain", False)),
            edit_conflict=bool(data.get("edit_conflict", False)),
            user_touched_boundary=bool(data.get("user_touched_boundary", False)),
            relisten_count=int(data.get("relisten_count", 0)),
            valid_passes=int(data.get("valid_passes", 0)),
            failed=bool(data.get("failed", False)),
            user_edits=edits,
            last_asr_text=str(data.get("last_asr_text", data.get("text", ""))),
        )
        # Preserve explicitly empty last_asr_text when restored from dict.
        if "last_asr_text" in data:
            seg.last_asr_text = str(data["last_asr_text"])
        return seg


@dataclass
class PauseMarker:
    event_id: str
    sample_offset: int
    reason: str = "manual"

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "sample_offset": int(self.sample_offset),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict) -> PauseMarker:
        return cls(
            event_id=str(data["event_id"]),
            sample_offset=int(data.get("sample_offset", 0)),
            reason=str(data.get("reason", "manual")),
        )


@dataclass
class AudioGap:
    event_id: str
    sample_offset: int
    duration_ms: int
    reason: str = "interrupted"

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "sample_offset": int(self.sample_offset),
            "duration_ms": int(self.duration_ms),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict) -> AudioGap:
        return cls(
            event_id=str(data["event_id"]),
            sample_offset=int(data.get("sample_offset", 0)),
            duration_ms=int(data.get("duration_ms", 0)),
            reason=str(data.get("reason", "interrupted")),
        )


def _common_suffix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    count = 0
    while count < limit and a[-1 - count] == b[-1 - count]:
        count += 1
    return count


def _common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    count = 0
    while count < limit and a[count] == b[count]:
        count += 1
    return count


def _find_all(haystack: str, needle: str, start: int = 0, end: int | None = None) -> list[int]:
    if not needle:
        return []
    positions = []
    while True:
        idx = haystack.find(needle, start, end)
        if idx == -1:
            break
        positions.append(idx)
        start = idx + 1
    return positions


def _strip_trailing_punct(text: str) -> str:
    return text.rstrip(" \t\r\n。！？.!?，,；;：:、")


def _synthesize_patches(old_text: str, user_text: str) -> list[UserEditPatch]:
    matcher = SequenceMatcher(None, old_text, user_text, autojunk=False)
    patches = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        patches.append(
            UserEditPatch(
                old_text=old_text[i1:i2],
                new_text=user_text[j1:j2],
                left_context=old_text[max(0, i1 - CONTEXT_WINDOW):i1],
                right_context=old_text[i2:i2 + CONTEXT_WINDOW],
                start_hint=i1,
                end_hint=i2,
            )
        )
    return patches


def _map_old_span_to_new(
    opcodes: list[tuple[str, int, int, int, int]],
    old_start: int,
    old_end: int,
) -> tuple[int, int, bool]:
    """Map [old_start, old_end) through old->new opcodes.

    Returns (new_start, new_end, exact_equal).
    """
    if old_start == old_end:
        for tag, i1, i2, j1, j2 in opcodes:
            if tag == "equal" and i1 <= old_start <= i2:
                pos = j1 + (old_start - i1)
                return pos, pos, True
            if i1 <= old_start <= i2:
                return j1, j2, False
        return (opcodes[-1][4], opcodes[-1][4], False) if opcodes else (0, 0, False)

    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal" and i1 <= old_start and old_end <= i2:
            return j1 + (old_start - i1), j1 + (old_end - i1), True

    # Partial or replaced overlap: take bounding range across overlapping opcodes.
    new_starts = []
    new_ends = []
    for tag, i1, i2, j1, j2 in opcodes:
        if i2 <= old_start or i1 >= old_end:
            continue
        if tag == "equal":
            ns = j1 + max(0, old_start - i1)
            ne = j1 + min(i2, old_end) - i1
            new_starts.append(ns)
            new_ends.append(ne)
        else:
            new_starts.append(j1)
            new_ends.append(j2)
    if new_starts and new_ends:
        return min(new_starts), max(new_ends), False
    return 0, 0, False


def _context_match_lengths(
    working: str,
    start: int,
    end: int,
    left_ctx: str,
    right_ctx: str,
) -> tuple[int, int]:
    """Return `(left_match_len, right_match_len)` immediately flanking `[start, end)`."""
    left_len = 0
    if left_ctx:
        actual_left = working[max(0, start - len(left_ctx)):start]
        left_len = _common_suffix_len(actual_left, left_ctx)
    right_len = 0
    if right_ctx:
        actual_right = working[end:end + len(right_ctx)]
        right_len = _common_prefix_len(actual_right, right_ctx)
    return left_len, right_len


def _score_candidate(
    working: str,
    start: int,
    end: int,
    left_ctx: str,
    right_ctx: str,
) -> tuple[int, int, int, int]:
    """Score a candidate match span by exact/partial left & right context."""
    actual_left = working[max(0, start - max(len(left_ctx), 1)):start]
    actual_right = working[end:end + max(len(right_ctx), 1)]

    left_full = 0
    left_len = 0
    if left_ctx:
        left_len = _common_suffix_len(actual_left, left_ctx)
        left_full = 1 if left_len == len(left_ctx) else 0
    elif start == 0:
        left_full = 1

    right_full = 0
    right_len = 0
    if right_ctx:
        right_len = _common_prefix_len(actual_right, right_ctx)
        right_full = 1 if right_len == len(right_ctx) else 0
    elif end == len(working):
        right_full = 1

    return (left_full + right_full, left_len + right_len, left_full, right_full)


def _unambiguous_trailing_suffix(old_asr: str, user_text: str, new_asr: str) -> str:
    """Extract unambiguous new trailing ASR text appended past old_asr."""
    if not old_asr:
        return new_asr if new_asr and not user_text.endswith(new_asr) else ""
    opcodes = SequenceMatcher(None, old_asr, new_asr, autojunk=False).get_opcodes()
    if not opcodes:
        return ""
    last_tag, i1, i2, j1, j2 = opcodes[-1]
    if last_tag == "insert" and i1 == len(old_asr) and j2 > j1:
        suffix = new_asr[j1:j2]
        if suffix and not user_text.endswith(suffix):
            return suffix
    # Also handle case where old_asr ended cleanly with a matching anchor before new suffix.
    if len(opcodes) >= 2 and last_tag == "replace" and i1 == i2 and j2 > j1:
        suffix = new_asr[j1:j2]
        if suffix and not user_text.endswith(suffix):
            return suffix
    # Check if old_asr without trailing punctuation is a prefix of new_asr.
    stripped_old = _strip_trailing_punct(old_asr)
    if stripped_old and new_asr.startswith(stripped_old):
        tail = new_asr[len(stripped_old):]
        old_tail = old_asr[len(stripped_old):]
        if old_tail and tail.startswith(old_tail):
            tail = tail[len(old_tail):]
        if tail and _strip_trailing_punct(tail) and not user_text.endswith(tail):
            # Only return if tail adds real content beyond old_asr.
            return tail
    return ""


def _resolve_span_with_context(
    working: str,
    patch: UserEditPatch,
    mapped_span: tuple[int, int, bool],
    old_asr: str,
) -> tuple[int, int] | str:
    """Locate patch.old_text in working.

    Returns (start, end), "noop" (already applied / dropped by ASR), or "conflict".
    """
    needle = patch.old_text
    m_start, m_end, m_exact = mapped_span

    # If the exact deleted span in old_asr was already deleted in working (m_start == m_end
    # with non-exact mapping), never hunt for a different surviving occurrence to delete again.
    if patch.is_deletion and old_asr and not m_exact and m_start == m_end:
        return "noop"

    candidates = _find_all(working, needle)

    if not candidates:
        # Check if new_asr already converged to the user's replacement text.
        if patch.new_text:
            new_cands = _find_all(working, patch.new_text)
            if new_cands:
                if len(new_cands) == 1:
                    if not (patch.left_context or patch.right_context):
                        return "noop"
                    sc = _score_candidate(
                        working,
                        new_cands[0],
                        new_cands[0] + len(patch.new_text),
                        patch.left_context,
                        patch.right_context,
                    )
                    if sc[0] > 0 or sc[1] > 0:
                        return "noop"
                else:
                    for pos in new_cands:
                        if (pos == m_start and m_start != m_end) or _score_candidate(
                            working, pos, pos + len(patch.new_text), patch.left_context, patch.right_context
                        )[0] == 2:
                            return "noop"
        # Check if ASR itself dropped the deleted text.
        if patch.is_deletion and m_start == m_end and old_asr:
            return "noop"
        return "conflict"

    # Score every occurrence by context match.
    scored = [
        (_score_candidate(working, pos, pos + len(needle), patch.left_context, patch.right_context), pos)
        for pos in candidates
    ]
    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_pos = scored[0]

    # Strict context requirement if both contexts were provided and there is zero overlap
    # and we don't have an exact 3-way opcode alignment confirming the span.
    has_ctx = bool(patch.left_context or patch.right_context)
    exact_mapped_match = (
        m_exact
        and m_start < m_end
        and working[m_start:m_end] == needle
    )

    if len(candidates) == 1:
        pos = candidates[0]
        if exact_mapped_match and pos == m_start:
            return pos, pos + len(needle)
        if not has_ctx:
            return pos, pos + len(needle)
        # Accept single candidate if it has any matching context or old_asr didn't conflict.
        if best_score[0] > 0 or best_score[1] > 0:
            return pos, pos + len(needle)
        return "conflict"

    # Multiple candidates: require a strictly unique best context score OR exact 3-way mapping
    # provided no other candidate ties for full context match.
    second_score = scored[1][0]
    if best_score > second_score:
        # Still guard against weak tie-break when neither side matched full context and
        # no character overlapped.
        if has_ctx and best_score[0] == 0 and best_score[1] == 0:
            if exact_mapped_match:
                return m_start, m_end
            return "conflict"
        # If there are two candidates with identical exact left+right context, best_score == second_score
        # so we only reach here when one strictly beats the other.
        return best_pos, best_pos + len(needle)

    # Tie between top candidates.
    # If exact 3-way alignment maps directly to one of the tied candidates AND the user's
    # left/right context didn't match multiple full occurrences in a brand-new duplicated string,
    # trust exact alignment only when old_asr and new_asr share the whole context around the tie.
    tied_positions = [pos for sc, pos in scored if sc == best_score]
    if exact_mapped_match and m_start in tied_positions:
        # Check whether the exact tie is due to new_asr duplicating the context!
        if not (patch.left_context and patch.right_context and best_score[0] == 2):
            return m_start, m_end
        # Even with both contexts matching, if old_asr == new_asr (identical length & text),
        # the tie only happens if old_asr itself had duplicate context around start_hint.
        if old_asr == working:
            return m_start, m_end

    return "conflict"


def _resolve_insert_position(
    working: str,
    patch: UserEditPatch,
    mapped_span: tuple[int, int, bool],
    old_asr: str,
) -> int | str:
    """Locate insertion point for a pure insertion patch (old_text == "")."""
    m_start, m_end, m_exact = mapped_span
    has_ctx = bool(patch.left_context or patch.right_context)

    if not has_ctx:
        if m_exact:
            return m_start
        if len(working) == 0:
            return 0
        return "conflict"

    # Check if new_text is already present at a matching position.
    if patch.new_text:
        for pos in _find_all(working, patch.new_text):
            sc = _score_candidate(working, pos, pos + len(patch.new_text), patch.left_context, patch.right_context)
            if sc[0] == 2:
                return "noop"

    # Candidate positions: every index matching left_context suffix or right_context prefix.
    scored = []
    for pos in range(len(working) + 1):
        sc = _score_candidate(working, pos, pos, patch.left_context, patch.right_context)
        if sc[0] > 0 or sc[1] > 0:
            scored.append((sc, pos))

    if not scored:
        if m_exact:
            return m_start
        return "conflict"

    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_pos = scored[0]
    tied = [pos for sc, pos in scored if sc == best_score]
    if len(tied) == 1:
        return best_pos
    if m_exact and m_start in tied:
        if old_asr == working or not (patch.left_context and patch.right_context and best_score[0] == 2):
            return m_start
    return "conflict"


def _compute_hunk_mapping(
    old_asr: str,
    working: str,
    patch_start: int,
    patch_end: int,
) -> tuple[int, int, int, int, int]:
    """Compute minimal aligned hunk in `working` for `[patch_start, patch_end)` in `old_asr`.

    Returns `(old_h_start, old_h_end, new_h_start, new_h_end, equal_outside_chars)`.
    """
    opcodes = SequenceMatcher(None, old_asr, working, autojunk=False).get_opcodes()
    m_start, m_end, _ = _map_old_span_to_new(opcodes, patch_start, patch_end)
    equal_outside = 0
    old_starts: list[int] = []
    old_ends: list[int] = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            if i1 < patch_start:
                equal_outside += min(i2, patch_start) - i1
            if i2 > patch_end:
                equal_outside += i2 - max(i1, patch_end)
        if i2 <= patch_start or i1 >= patch_end:
            continue
        old_starts.append(max(i1, patch_start) if tag == "equal" else i1)
        old_ends.append(min(i2, patch_end) if tag == "equal" else i2)
    old_h_start = min(old_starts) if old_starts else patch_start
    old_h_end = max(old_ends) if old_ends else patch_end
    return old_h_start, old_h_end, m_start, m_end, equal_outside


def _locate_patch_in_old_asr(old_asr: str, patch: UserEditPatch) -> tuple[int, int]:
    """Resolve a patch's coordinates in `old_asr`, honoring `start_hint`/`end_hint`."""
    if not patch.old_text:
        pos = max(0, min(len(old_asr), patch.start_hint))
        return pos, pos
    if (
        0 <= patch.start_hint <= patch.end_hint <= len(old_asr)
        and old_asr[patch.start_hint:patch.end_hint] == patch.old_text
    ):
        return patch.start_hint, patch.end_hint
    candidates = _find_all(old_asr, patch.old_text)
    if len(candidates) == 1:
        pos = candidates[0]
        return pos, pos + len(patch.old_text)
    if candidates:
        scored = [
            (_score_candidate(old_asr, pos, pos + len(patch.old_text), patch.left_context, patch.right_context), pos)
            for pos in candidates
        ]
        scored.sort(key=lambda item: (item[0], -abs(item[1] - patch.start_hint)), reverse=True)
        pos = scored[0][1]
        return pos, pos + len(patch.old_text)
    s = max(0, min(len(old_asr), patch.start_hint))
    e = max(s, min(len(old_asr), patch.end_hint))
    return s, e


def merge_asr_with_user_edits(
    old_asr: str,
    user_text: str,
    new_asr: str,
    user_edits: list[UserEditPatch] | None = None,
) -> tuple[str, bool]:
    """Merge late/refined ASR output with user edits using 3-way anchor alignment.

    When a patch conflicts with an ASR rewrite inside an otherwise-aligned segment,
    isolates ONLY that patch's minimal hunk in `new_asr` so clean ASR corrections
    outside the conflicted hunk and other non-conflicting patches are preserved.

    Returns `(merged_text, conflict)`.
    """
    edits = list(user_edits) if user_edits else []
    if not edits:
        if user_text == old_asr:
            return new_asr, False
        edits = _synthesize_patches(old_asr, user_text)
        if not edits:
            return new_asr, False

    if new_asr == old_asr:
        return user_text, False

    # Caller echoed back the already-merged user text (e.g. metadata/punctuation update):
    # never re-apply deletion tombstones onto surviving repeated words.
    if new_asr == user_text:
        return user_text, False

    # Segment-wide deletion tombstone: never restore deleted content.
    if user_text == "" and old_asr != "":
        if not new_asr:
            return "", False
        stripped_old = _strip_trailing_punct(old_asr)
        stripped_new = _strip_trailing_punct(new_asr)
        if stripped_old == stripped_new:
            return "", False
        if stripped_old and new_asr.startswith(stripped_old):
            tail = new_asr[len(stripped_old):]
            old_tail = old_asr[len(stripped_old):]
            if old_tail and tail.startswith(old_tail):
                tail = tail[len(old_tail):]
            return (tail if _strip_trailing_punct(tail) else ""), False
        return "", True

    opcodes = SequenceMatcher(None, old_asr, new_asr, autojunk=False).get_opcodes()
    working = new_asr
    conflict = False
    # Collect resolved (start, end, replacement) spans in `new_asr` coordinates so
    # multiple patches (including isolated minimal-hunk conflicts) compose cleanly.
    replacements: list[tuple[int, int, str]] = []
    unresolvable = False

    for patch in edits:
        p_old_start, p_old_end = _locate_patch_in_old_asr(old_asr, patch)
        mapped = _map_old_span_to_new(opcodes, p_old_start, p_old_end)
        if patch.old_text:
            resolved = _resolve_span_with_context(working, patch, mapped, old_asr)
            if resolved == "noop":
                continue
            if resolved == "conflict":
                conflict = True
                candidates = _find_all(working, patch.old_text)
                if len(candidates) >= 2:
                    # Ambiguous duplicate context across new_asr: keep user_text + suffix.
                    unresolvable = True
                    break
                _, _, h_start, h_end, equal_outside = _compute_hunk_mapping(
                    old_asr, working, p_old_start, p_old_end
                )
                hunk_len = h_end - h_start
                max_hunk = max(len(patch.old_text) * 3, len(patch.new_text) * 3, 12)
                if (
                    equal_outside >= 2
                    and hunk_len <= max_hunk
                    and not (h_start == 0 and h_end == len(working))
                ):
                    replacements.append((h_start, h_end, patch.new_text))
                    continue
                unresolvable = True
                break
            start, end = resolved
            replacements.append((start, end, patch.new_text))
        else:
            pos = _resolve_insert_position(working, patch, mapped, old_asr)
            if pos == "noop":
                continue
            if pos == "conflict":
                conflict = True
                _, _, h_start, h_end, equal_outside = _compute_hunk_mapping(
                    old_asr, working, p_old_start, p_old_end
                )
                if equal_outside >= 2 and (h_end - h_start) <= max(len(patch.new_text) * 2, 8):
                    replacements.append((h_start, h_start, patch.new_text))
                    continue
                unresolvable = True
                break
            replacements.append((pos, pos, patch.new_text))

    if unresolvable:
        suffix = _unambiguous_trailing_suffix(old_asr, user_text, new_asr)
        return user_text + suffix, True

    if not replacements:
        return working, conflict

    # Apply replacements right-to-left; detect unexpected overlaps safely.
    replacements.sort(key=lambda item: (item[0], item[1]), reverse=True)
    prev_start = len(working) + 1
    for start, end, new_txt in replacements:
        if end > prev_start:
            suffix = _unambiguous_trailing_suffix(old_asr, user_text, new_asr)
            return user_text + suffix, True
        working = working[:start] + new_txt + working[end:]
        prev_start = start

    return working, conflict


def _detect_user_touched_boundary(before_seg_text: str, start: int, end: int, new_text: str) -> bool:
    """Detect whether a user edit intentionally closed or trimmed a segment boundary."""
    stripped_len = len(before_seg_text.rstrip())
    # Inserting terminal punctuation or newline at/near the end of the segment.
    if end >= stripped_len:
        if any(ch in TERMINAL_PUNCTUATION or ch == "\n" for ch in new_text):
            return True
    # Deleting trailing text of the segment (or clearing the segment entirely).
    if before_seg_text and end >= stripped_len and end > start:
        deleted = before_seg_text[start:end]
        if len(new_text.strip()) < len(deleted.strip()):
            return True
    return False


class LectureDocument:
    """Versioned sequence of segments with atomic doc_patch generation and edit replay."""

    def __init__(self, lecture_id: str = "", max_history: int = MAX_HISTORY_VERSIONS):
        self.lecture_id = lecture_id
        self.max_history = max_history
        self.doc_version: int = 0
        self.segments: list[DocSegment] = []
        self.pause_markers: list[PauseMarker] = []
        self.audio_gaps: list[AudioGap] = []
        self.applied_edit_ids: list[str] = []
        self._applied_edit_id_set: set[str] = set()
        self.completed_event_ids: list[str] = []
        self._completed_event_id_set: set[str] = set()
        self.pending_edits: list[dict] = []
        self._unacked_edit_ids: list[str] = []
        self._seq_counter: int = 0
        self._version_texts: dict[int, str] = {0: ""}
        self._version_history: dict[int, tuple[HistoryEntry, ...]] = {0: ()}
        self._version_order: deque[int] = deque([0])

    # ------------------------------------------------------------------
    # Queries & serialization
    # ------------------------------------------------------------------

    def allocate_segment_id(self) -> str:
        return self._next_seg_id()

    def next_seg_id(self) -> str:
        return self._next_seg_id()

    def _next_seg_id(self) -> str:
        existing = {s.id for s in self.segments}
        while True:
            self._seq_counter += 1
            candidate = f"seg_{self._seq_counter:04d}"
            if candidate not in existing:
                return candidate

    def _build_version_history_entry(self, first_changed: int = 0) -> tuple[HistoryEntry, ...]:
        # The prefix is immutable. Only a changed segment and its successors
        # can have new text, sample ranges or character offsets.
        prefix = self._version_history.get(self.doc_version, ())[:first_changed]
        entries = list(prefix)
        cursor = prefix[-1][4] if prefix else 0
        for seg in self.segments[len(prefix):]:
            end = cursor + len(seg.text)
            entries.append((
                seg.id,
                int(seg.sample_start),
                int(seg.sample_end),
                cursor,
                end,
                seg.text,
                seg.kind,
            ))
            cursor = end
        return tuple(entries)

    def _record_version_snapshot(self, first_changed: int = 0):
        entries = self._build_version_history_entry(first_changed)
        self.doc_version += 1
        self._version_history[self.doc_version] = entries
        self._version_order.append(self.doc_version)
        while len(self._version_order) > self.max_history:
            old_ver = self._version_order.popleft()
            self._version_texts.pop(old_ver, None)
            self._version_history.pop(old_ver, None)

    def _version_text(self, version: int) -> str | None:
        # Most draft versions are never used as edit bases.
        if version not in self._version_texts and version in self._version_history:
            self._version_texts[version] = "".join(e[5] for e in self._version_history[version])
        return self._version_texts.get(version)

    def snapshot_for_rollback(self) -> dict:
        """Capture full in-memory state (including bounded version history) for atomic rollback."""
        return {
            "data": self.to_dict(include_history=False),
            "version_texts": dict(self._version_texts),
            "version_history": self._version_history.copy(),
            "version_order": list(self._version_order),
            "unacked_edit_ids": list(self._unacked_edit_ids),
        }

    def restore_from_rollback(self, snapshot: dict) -> None:
        """Restore in-memory document state from a prior `snapshot_for_rollback()`."""
        restored = LectureDocument.from_dict(snapshot["data"])
        self.lecture_id = restored.lecture_id
        self.doc_version = restored.doc_version
        self._seq_counter = restored._seq_counter
        self.segments = restored.segments
        self.pause_markers = restored.pause_markers
        self.audio_gaps = restored.audio_gaps
        self.applied_edit_ids = restored.applied_edit_ids
        self._applied_edit_id_set = restored._applied_edit_id_set
        self.completed_event_ids = restored.completed_event_ids
        self._completed_event_id_set = restored._completed_event_id_set
        self.pending_edits = restored.pending_edits
        self._version_texts = dict(snapshot["version_texts"])
        self._version_history = snapshot["version_history"].copy()
        self._version_order = deque(snapshot["version_order"])
        self._unacked_edit_ids = list(snapshot["unacked_edit_ids"])

    def _record_applied_edit_id(self, edit_id: str):
        if edit_id and edit_id not in self._applied_edit_id_set:
            self._applied_edit_id_set.add(edit_id)
            self.applied_edit_ids.append(edit_id)
            self._unacked_edit_ids.append(edit_id)

    def _drain_unacked_edit_ids(self, extra: Iterable[str] = ()) -> list[str]:
        seen = set()
        result = []
        for eid in list(self._unacked_edit_ids) + list(extra):
            if eid and eid not in seen:
                seen.add(eid)
                result.append(eid)
        self._unacked_edit_ids.clear()
        return result

    def rendered_text(self) -> str:
        return "".join(seg.text for seg in self.segments)

    def get_segment(self, seg_id: str) -> DocSegment | None:
        for seg in self.segments:
            if seg.id == seg_id:
                return seg
        return None

    def _index_of(self, seg_id: str) -> int:
        if self.segments and self.segments[-1].id == seg_id:
            return len(self.segments) - 1
        for idx, seg in enumerate(self.segments):
            if seg.id == seg_id:
                return idx
        return -1

    def unfinalized_segments(self) -> list[DocSegment]:
        return [seg for seg in self.segments if seg.kind == "speech" and seg.state != "finalized"]

    def snapshot_dict(
        self,
        acked_audio_samples: int = 0,
        recognized_samples: int = 0,
        acked_edit_ids: Iterable[str] = (),
    ) -> dict:
        ids = self._drain_unacked_edit_ids(acked_edit_ids)
        return {
            "doc_version": self.doc_version,
            "acked_audio_samples": int(acked_audio_samples),
            "recognized_samples": int(recognized_samples),
            "acked_edit_ids": ids,
            "segments": [seg.to_wire_dict() for seg in self.segments],
            "transcript": self.rendered_text(),
        }

    def _make_patch(
        self,
        base_version: int,
        replace_from_index: int,
        replace_delete_count: int,
        new_segments: list[DocSegment],
        acked_edit_ids: Iterable[str] = (),
    ) -> dict:
        return {
            "base_version": base_version,
            "doc_version": self.doc_version,
            "acked_edit_ids": self._drain_unacked_edit_ids(acked_edit_ids),
            "replace_from_index": replace_from_index,
            "replace_delete_count": replace_delete_count,
            "segments": [seg.to_wire_dict() for seg in new_segments],
        }

    def _segment_spans(self) -> list[tuple[int, int, int]]:
        """Return (segment_index, start_cp, end_cp) for every segment."""
        spans = []
        cursor = 0
        for idx, seg in enumerate(self.segments):
            end = cursor + len(seg.text)
            spans.append((idx, cursor, end))
            cursor = end
        return spans

    # ------------------------------------------------------------------
    # ASR & lifecycle mutations
    # ------------------------------------------------------------------

    def update_draft(
        self,
        seg_id: str,
        sample_start: int,
        sample_end: int,
        new_draft_text: str,
    ) -> dict | None:
        idx = self._index_of(seg_id)
        base_ver = self.doc_version
        pre_seg_count = len(self.segments)
        if idx == -1:
            seg = DocSegment(
                id=seg_id,
                text=new_draft_text,
                state="draft",
                kind="speech",
                sample_start=sample_start,
                sample_end=sample_end,
                asr_version=1,
                last_asr_text=new_draft_text,
            )
            self._bump_seq_for_id(seg_id)
            self.segments.append(seg)
            self._record_version_snapshot(pre_seg_count)
            patch = self._make_patch(base_ver, len(self.segments) - 1, 0, [seg])
            return self._retry_pending_edits_and_merge_patch(patch, base_ver, pre_seg_count)

        seg = self.segments[idx]
        if seg.state == "finalized" or seg.kind == "break":
            return None

        changed = False
        if sample_end != seg.sample_end or sample_start != seg.sample_start:
            seg.sample_start = sample_start
            seg.sample_end = sample_end
            changed = True

        if seg.user_edits or seg.text != seg.last_asr_text:
            merged, conflict = merge_asr_with_user_edits(
                seg.last_asr_text, seg.text, new_draft_text, seg.user_edits
            )
            if merged != seg.text or conflict != seg.edit_conflict:
                seg.text = merged
                seg.edit_conflict = seg.edit_conflict or conflict
                changed = True
            seg.last_asr_text = new_draft_text
        else:
            if new_draft_text != seg.text:
                seg.text = new_draft_text
                seg.last_asr_text = new_draft_text
                changed = True

        if not changed:
            return None
        seg.asr_version += 1
        self._record_version_snapshot(idx)
        patch = self._make_patch(base_ver, idx, 1, [seg])
        return self._retry_pending_edits_and_merge_patch(patch, base_ver, pre_seg_count)

    def _bump_seq_for_id(self, seg_id: str):
        if seg_id.startswith("seg_"):
            try:
                num = int(seg_id[4:])
                if num > self._seq_counter:
                    self._seq_counter = num
            except ValueError:
                pass

    def mark_pending_correction(self, seg_id: str, sample_end: int) -> dict | None:
        idx = self._index_of(seg_id)
        if idx == -1:
            return None
        seg = self.segments[idx]
        if seg.state == "finalized" or seg.kind == "break":
            return None
        if seg.state == "pending_correction" and seg.sample_end == sample_end:
            return None
        base_ver = self.doc_version
        seg.state = "pending_correction"
        seg.sample_end = sample_end
        seg.asr_version += 1
        self._record_version_snapshot(idx)
        return self._make_patch(base_ver, idx, 1, [seg])

    def apply_asr_update(
        self,
        seg_ids: list[str],
        new_units: list[dict],
        *,
        expected_asr_versions: dict[str, int] | None = None,
    ) -> dict | None:
        if not seg_ids or not new_units:
            return None

        indices = []
        target_segs: list[DocSegment] = []
        for sid in seg_ids:
            idx = self._index_of(sid)
            if idx == -1:
                return None
            seg = self.segments[idx]
            if seg.state == "finalized" or seg.kind == "break":
                return None
            indices.append(idx)
            target_segs.append(seg)

        # Ensure contiguous range without crossing paragraph breaks.
        first_idx = min(indices)
        last_idx = max(indices)
        if indices != list(range(first_idx, last_idx + 1)):
            for i in range(first_idx, last_idx + 1):
                if self.segments[i].kind == "break":
                    return None
            return None

        if expected_asr_versions:
            for sid, expected_ver in expected_asr_versions.items():
                seg = self.get_segment(sid)
                if seg is None or seg.asr_version != expected_ver:
                    return None

        base_ver = self.doc_version
        pre_seg_count = len(self.segments)
        has_user_edits = any(
            seg.user_edits or seg.text != seg.last_asr_text for seg in target_segs
        )
        next_asr_ver = max(seg.asr_version for seg in target_segs) + 1
        any_touched_boundary = any(seg.user_touched_boundary for seg in target_segs)

        replacement: list[DocSegment] = []
        if len(new_units) == len(target_segs) and (len(target_segs) == 1 or not has_user_edits):
            for seg, unit in zip(target_segs, new_units):
                new_asr_text = str(unit.get("text", ""))
                if (
                    (seg.user_edits or seg.text != seg.last_asr_text)
                    and new_asr_text == seg.text
                    and seg.text != seg.last_asr_text
                ):
                    # Defense-in-depth: caller echoed merged display text for a metadata update.
                    new_asr_text = seg.last_asr_text
                unit_state = str(unit.get("state", seg.state))
                if unit_state not in VALID_STATES:
                    unit_state = seg.state
                conflict = seg.edit_conflict
                if seg.user_edits or seg.text != seg.last_asr_text:
                    merged_text, merge_conflict = merge_asr_with_user_edits(
                        seg.last_asr_text, seg.text, new_asr_text, seg.user_edits
                    )
                    conflict = conflict or merge_conflict
                else:
                    merged_text = new_asr_text
                failed = bool(unit.get("failed", seg.failed))
                if unit_state == "finalized" and (conflict or failed):
                    unit_state = "suspect"
                updated = DocSegment(
                    id=seg.id,
                    text=merged_text,
                    state=unit_state,
                    kind="speech",
                    sample_start=int(unit.get("sample_start", seg.sample_start)),
                    sample_end=int(unit.get("sample_end", seg.sample_end)),
                    asr_version=seg.asr_version + 1,
                    uncertain=bool(unit.get("uncertain", seg.uncertain)) or conflict,
                    edit_conflict=conflict,
                    user_touched_boundary=seg.user_touched_boundary,
                    relisten_count=int(unit.get("relisten_count", seg.relisten_count)),
                    valid_passes=int(unit.get("valid_passes", seg.valid_passes)),
                    failed=failed,
                    user_edits=list(seg.user_edits),
                    last_asr_text=new_asr_text,
                )
                replacement.append(updated)
        else:
            # Multi-segment merge, split, or surgical N-to-N boundary update with user edits.
            same_count = len(new_units) == len(target_segs)
            effective_new_unit_texts: list[str] = []
            for idx_u, unit in enumerate(new_units):
                raw_unit_text = str(unit.get("text", ""))
                if same_count:
                    base_seg = target_segs[idx_u]
                    if (
                        (base_seg.user_edits or base_seg.text != base_seg.last_asr_text)
                        and raw_unit_text == base_seg.text
                        and base_seg.text != base_seg.last_asr_text
                    ):
                        # Defense-in-depth: caller echoed merged display text.
                        raw_unit_text = base_seg.last_asr_text
                effective_new_unit_texts.append(raw_unit_text)
            combined_old_asr = "".join(seg.last_asr_text for seg in target_segs)
            combined_user_text = "".join(seg.text for seg in target_segs)
            combined_new_asr = "".join(effective_new_unit_texts)
            combined_edits: list[UserEditPatch] = []
            offset = 0
            for seg in target_segs:
                for edit in seg.user_edits:
                    combined_edits.append(
                        UserEditPatch(
                            old_text=edit.old_text,
                            new_text=edit.new_text,
                            left_context=edit.left_context,
                            right_context=edit.right_context,
                            start_hint=edit.start_hint + offset,
                            end_hint=edit.end_hint + offset,
                            is_deletion=edit.is_deletion,
                            edit_id=edit.edit_id,
                        )
                    )
                offset += len(seg.last_asr_text)

            base_conflict = any(seg.edit_conflict for seg in target_segs)
            if has_user_edits:
                merged_all, merge_conflict = merge_asr_with_user_edits(
                    combined_old_asr, combined_user_text, combined_new_asr, combined_edits
                )
                conflict = base_conflict or merge_conflict
            else:
                merged_all = combined_new_asr
                conflict = base_conflict

            # Distribute merged text back across new_units.
            unit_texts = _distribute_merged_text(
                merged_all, effective_new_unit_texts, conflict
            )
            for idx_u, unit in enumerate(new_units):
                base_seg = target_segs[idx_u] if same_count else None
                raw_uid = unit.get("id")
                if raw_uid:
                    uid = str(raw_uid)
                elif base_seg is not None:
                    uid = base_seg.id
                elif idx_u == 0:
                    uid = target_segs[0].id
                else:
                    uid = self._next_seg_id()
                self._bump_seq_for_id(uid)
                default_state = base_seg.state if base_seg else "provisional"
                unit_state = str(unit.get("state", default_state))
                if unit_state not in VALID_STATES:
                    unit_state = default_state
                failed = bool(unit.get("failed", base_seg.failed if base_seg else False))
                unit_conflict = conflict if idx_u == 0 or len(new_units) == 1 else False
                if unit_state == "finalized" and (unit_conflict or failed):
                    unit_state = "suspect"
                new_asr_unit = effective_new_unit_texts[idx_u]
                if base_seg is not None and new_asr_unit == base_seg.last_asr_text and unit_texts[idx_u] == base_seg.text:
                    preserved_edits = list(base_seg.user_edits)
                elif has_user_edits and unit_texts[idx_u] != new_asr_unit:
                    preserved_edits = _synthesize_patches(new_asr_unit, unit_texts[idx_u])
                else:
                    preserved_edits = []
                replacement.append(
                    DocSegment(
                        id=uid,
                        text=unit_texts[idx_u],
                        state=unit_state,
                        kind="speech",
                        sample_start=int(unit.get("sample_start", base_seg.sample_start if base_seg else target_segs[0].sample_start)),
                        sample_end=int(unit.get("sample_end", base_seg.sample_end if base_seg else target_segs[-1].sample_end)),
                        asr_version=(base_seg.asr_version + 1) if base_seg else next_asr_ver,
                        uncertain=bool(unit.get("uncertain", base_seg.uncertain if base_seg else False)) or unit_conflict,
                        edit_conflict=unit_conflict,
                        user_touched_boundary=(
                            base_seg.user_touched_boundary
                            if base_seg is not None
                            else (any_touched_boundary if idx_u == len(new_units) - 1 else False)
                        ),
                        relisten_count=int(
                            unit.get(
                                "relisten_count",
                                base_seg.relisten_count if base_seg else max(s.relisten_count for s in target_segs),
                            )
                        ),
                        valid_passes=int(
                            unit.get(
                                "valid_passes",
                                base_seg.valid_passes if base_seg else max(s.valid_passes for s in target_segs),
                            )
                        ),
                        failed=failed,
                        user_edits=preserved_edits,
                        last_asr_text=new_asr_unit,
                    )
                )

        self.segments[first_idx:last_idx + 1] = replacement
        self._record_version_snapshot(first_idx)
        patch = self._make_patch(base_ver, first_idx, len(target_segs), replacement)
        return self._retry_pending_edits_and_merge_patch(patch, base_ver, pre_seg_count)

    def finalize_segments(self, seg_ids: list[str], *, force_save: bool = False) -> dict | None:
        changed_indices = []
        for sid in seg_ids:
            idx = self._index_of(sid)
            if idx == -1:
                continue
            seg = self.segments[idx]
            if seg.kind == "break" or seg.state == "finalized":
                continue
            if not force_save and (seg.edit_conflict or seg.failed):
                continue
            seg.state = "finalized"
            seg.asr_version += 1
            changed_indices.append(idx)

        if not changed_indices:
            return None

        base_ver = self.doc_version
        first = min(changed_indices)
        self._record_version_snapshot(first)
        last = max(changed_indices)
        return self._make_patch(base_ver, first, last - first + 1, self.segments[first:last + 1])

    def insert_paragraph_break(self, after_seg_id: str | None, sample_offset: int) -> dict | None:
        if after_seg_id is None:
            insert_at = 0
        else:
            idx = self._index_of(after_seg_id)
            if idx == -1:
                insert_at = len(self.segments)
            else:
                insert_at = idx + 1

        # Avoid duplicate consecutive breaks.
        if insert_at > 0 and self.segments[insert_at - 1].kind == "break":
            return None
        if insert_at < len(self.segments) and self.segments[insert_at].kind == "break":
            return None

        base_ver = self.doc_version
        brk = DocSegment(
            id=self._next_seg_id(),
            text="\n",
            state="finalized",
            kind="break",
            sample_start=int(sample_offset),
            sample_end=int(sample_offset),
            asr_version=1,
            last_asr_text="\n",
        )
        self.segments.insert(insert_at, brk)
        self._record_version_snapshot(insert_at)
        return self._make_patch(base_ver, insert_at, 0, [brk])

    def record_pause_marker(self, event_id: str, sample_offset: int, reason: str = "manual") -> PauseMarker:
        for existing in self.pause_markers:
            if existing.event_id == event_id:
                return existing
        marker = PauseMarker(event_id=event_id, sample_offset=int(sample_offset), reason=reason)
        self.pause_markers.append(marker)
        if event_id and event_id not in self._completed_event_id_set:
            self._completed_event_id_set.add(event_id)
            self.completed_event_ids.append(event_id)
        return marker

    def record_audio_gap(
        self, event_id: str, sample_offset: int, duration_ms: int, reason: str = "interrupted"
    ) -> AudioGap:
        for existing in self.audio_gaps:
            if existing.event_id == event_id:
                return existing
        gap = AudioGap(
            event_id=event_id,
            sample_offset=int(sample_offset),
            duration_ms=int(duration_ms),
            reason=reason,
        )
        self.audio_gaps.append(gap)
        if event_id and event_id not in self._completed_event_id_set:
            self._completed_event_id_set.add(event_id)
            self.completed_event_ids.append(event_id)
        return gap

    def record_event_id(self, event_id: str) -> bool:
        """Record an arbitrary completed event ID. Returns False if duplicate."""
        if not event_id:
            return True
        if event_id in self._completed_event_id_set:
            return False
        self._completed_event_id_set.add(event_id)
        self.completed_event_ids.append(event_id)
        return True

    # ------------------------------------------------------------------
    # Client edits (idempotent, version-mapped, deferred retry)
    # ------------------------------------------------------------------

    def revise_saved_segment(self, segment_id: str, text: str, edit_id: str) -> None:
        """Edit one exact segment of a saved, revision-checked document.

        Adjacent silent/failed segments can all have the same character
        offset. Keep the edit bound to its original audio and preserve all
        recognition, gap and conflict evidence, even for an empty segment.
        """
        index = self._index_of(segment_id)
        if index < 0 or self.segments[index].kind != "speech":
            raise ValueError("unknown speech segment")
        segment = self.segments[index]
        if segment.text == text:
            return
        segment.user_edits.append(UserEditPatch(
            segment.text, text, end_hint=len(segment.last_asr_text), edit_id=edit_id,
        ))
        segment.text = text
        segment.user_touched_boundary = True
        segment.asr_version += 1
        self._record_applied_edit_id(edit_id)
        self._record_version_snapshot(index)

    def apply_client_edit(
        self, edit_id: str, base_version: int, ops: list[dict]
    ) -> tuple[str, dict | None]:
        """Apply a client edit atomically.

        Returns `(status, patch_or_none)` where status is one of:
        `"applied"`, `"duplicate"`, `"deferred"`, `"conflict_kept_user"`, `"conflict"`.
        """
        if edit_id and edit_id in self._applied_edit_id_set:
            return "duplicate", None

        status, patch, defer_meta = self._try_apply_edit_ops(edit_id, base_version, ops)
        if status == "deferred":
            # Avoid queuing duplicate deferred edits with the same edit_id.
            if not any(item.get("edit_id") == edit_id for item in self.pending_edits):
                pending_entry: dict = {
                    "edit_id": edit_id,
                    "base_version": int(base_version),
                    "ops": list(ops),
                }
                if defer_meta.get("scope_seg_ids"):
                    pending_entry["scope_seg_ids"] = list(defer_meta["scope_seg_ids"])
                if defer_meta.get("scope_sample_range") is not None:
                    pending_entry["scope_sample_range"] = list(defer_meta["scope_sample_range"])
                self.pending_edits.append(pending_entry)
            return "deferred", None

        self._record_applied_edit_id(edit_id)
        if patch is not None:
            patch["acked_edit_ids"] = self._drain_unacked_edit_ids([edit_id])
        return status, patch

    def _infer_op_scope(
        self,
        base_version: int,
        op: dict,
        scope_seg_ids: list[str] | None = None,
        scope_sample_range: tuple[int, int] | None = None,
    ) -> tuple[list[str], tuple[int, int] | None, list[HistoryEntry], bool]:
        """Infer original segment/sample scope for an op.

        Returns `(orig_seg_ids, orig_sample_range, orig_entries, has_reliable_scope)`.
        """
        raw_start = int(op.get("start", 0))
        raw_end = int(op.get("end", raw_start))
        old_text = str(op.get("old_text", ""))

        # Explicit op-level or persisted pending-edit scope.
        explicit_ids: list[str] = []
        if op.get("segment_id"):
            explicit_ids.append(str(op["segment_id"]))
        elif scope_seg_ids:
            explicit_ids = [str(s) for s in scope_seg_ids if s]

        explicit_range: tuple[int, int] | None = None
        if "sample_start" in op and "sample_end" in op:
            explicit_range = (int(op["sample_start"]), int(op["sample_end"]))
        elif scope_sample_range is not None:
            explicit_range = (int(scope_sample_range[0]), int(scope_sample_range[1]))

        hist = self._version_history.get(base_version)
        base_text = self._version_text(base_version)
        if hist is None:
            if explicit_ids or explicit_range is not None:
                return explicit_ids, explicit_range, [], True
            return [], None, [], False

        if base_text is not None and old_text:
            # Verify the client's old_text actually existed at base_version[raw_start:raw_end].
            # If it did NOT (e.g. client refers to text not yet arrived at base_version),
            # do not bind a false segment scope from unrelated base text.
            in_bounds = 0 <= raw_start <= raw_end <= len(base_text)
            if not (in_bounds and base_text[raw_start:raw_end] == old_text):
                if explicit_ids or explicit_range is not None:
                    return explicit_ids, explicit_range, [], True
                return [], None, [], False

        if raw_start == raw_end:
            entries = [e for e in hist if e[3] <= raw_start <= e[4]]
            speech_entries = [e for e in entries if e[6] == "speech"]
            if speech_entries:
                entries = [speech_entries[0]]
            elif entries:
                entries = [entries[0]]
        else:
            entries = [e for e in hist if e[3] < raw_end and e[4] > raw_start]

        if not entries:
            if explicit_ids or explicit_range is not None:
                return explicit_ids, explicit_range, [], True
            return [], None, [], False

        seg_ids = list(explicit_ids) if explicit_ids else [e[0] for e in entries]
        if explicit_range is not None:
            s_range = explicit_range
        else:
            s_range = (min(e[1] for e in entries), max(e[2] for e in entries))
        return seg_ids, s_range, entries, True

    def _scoped_current_segments(
        self,
        orig_seg_ids: list[str],
        orig_sample_range: tuple[int, int] | None,
    ) -> list[tuple[int, int, int, DocSegment]]:
        spans = self._segment_spans()
        scoped: list[tuple[int, int, int, DocSegment]] = []
        id_set = set(orig_seg_ids)
        s_lo, s_hi = orig_sample_range if orig_sample_range is not None else (None, None)
        for seg_idx, cp_s, cp_e in spans:
            seg = self.segments[seg_idx]
            if seg.id in id_set:
                scoped.append((seg_idx, cp_s, cp_e, seg))
            elif s_lo is not None and s_hi is not None:
                if s_hi > s_lo and seg.sample_end > s_lo and seg.sample_start < s_hi:
                    scoped.append((seg_idx, cp_s, cp_e, seg))
                elif s_hi == s_lo and seg.sample_start <= s_lo <= seg.sample_end:
                    scoped.append((seg_idx, cp_s, cp_e, seg))
        return scoped

    def _try_apply_edit_ops(
        self,
        edit_id: str,
        base_version: int,
        ops: list[dict],
        *,
        scope_seg_ids: list[str] | None = None,
        scope_sample_range: tuple[int, int] | None = None,
    ) -> tuple[str, dict | None, dict]:
        if not ops:
            return "applied", None, {}

        # If client is ahead of server document, defer until missing text arrives.
        if base_version > self.doc_version:
            defer_meta: dict = {}
            if scope_seg_ids:
                defer_meta["scope_seg_ids"] = list(scope_seg_ids)
            if scope_sample_range is not None:
                defer_meta["scope_sample_range"] = list(scope_sample_range)
            return "deferred", None, defer_meta

        doc_base_ver = self.doc_version
        initial_segment_count = len(self.segments)
        current_text = self.rendered_text()
        base_text = self._version_text(base_version)

        # Resolve every op against the current document first (all-or-nothing / defer).
        resolved_ops: list[tuple[int, int, str, str, str, str, bool]] = []
        conflict_kept_user = False
        unanchored_conflict = False
        conflict_seg_ids: list[str] = []

        for op in ops:
            raw_start = int(op.get("start", 0))
            raw_end = int(op.get("end", raw_start))
            old_text = str(op.get("old_text", ""))
            new_text = str(op.get("new_text", ""))
            left_ctx = str(op.get("left_context", ""))
            right_ctx = str(op.get("right_context", ""))

            loc = self._locate_client_op(
                current_text,
                base_version,
                base_text,
                op,
                raw_start,
                raw_end,
                old_text,
                new_text,
                left_ctx,
                right_ctx,
                scope_seg_ids=scope_seg_ids,
                scope_sample_range=scope_sample_range,
            )
            if isinstance(loc, tuple) and loc[0] == "deferred":
                return "deferred", None, loc[1]
            if loc == "deferred":
                return "deferred", None, {}
            if loc == "noop":
                continue
            if isinstance(loc, tuple) and loc[0] == "conflict_kept_user":
                _, start, end = loc
                conflict_kept_user = True
                resolved_ops.append((start, end, old_text, new_text, left_ctx, right_ctx, True))
                continue
            if isinstance(loc, tuple) and loc[0] == "conflict":
                unanchored_conflict = True
                conflict_seg_ids.extend(loc[1])
                continue
            if loc == "conflict":
                unanchored_conflict = True
                continue
            start, end = loc
            resolved_ops.append((start, end, old_text, new_text, left_ctx, right_ctx, False))

        # Mark edit_conflict on scoped segments even for terminal unanchored conflict.
        touched_indices: set[int] = set()
        if unanchored_conflict and conflict_seg_ids:
            for sid in conflict_seg_ids:
                s_idx = self._index_of(sid)
                if s_idx != -1 and self.segments[s_idx].kind == "speech":
                    seg = self.segments[s_idx]
                    if not seg.edit_conflict:
                        seg.edit_conflict = True
                        seg.uncertain = True
                        seg.asr_version += 1
                        touched_indices.add(s_idx)

        if not resolved_ops:
            final_status = (
                "conflict" if unanchored_conflict
                else ("conflict_kept_user" if conflict_kept_user else "applied")
            )
            if touched_indices:
                first = min(touched_indices)
                last = max(touched_indices)
                self._record_version_snapshot(first)
                patch = self._make_patch(
                    doc_base_ver, first, last - first + 1, self.segments[first:last + 1], acked_edit_ids=[edit_id]
                )
                return final_status, patch, {}
            return final_status, None, {}

        # Apply from right to left so earlier offsets remain exact.
        resolved_ops.sort(key=lambda item: (item[0], item[1]), reverse=True)

        for start, end, old_text, new_text, left_ctx, right_ctx, op_conflict in resolved_ops:
            spans = self._segment_spans()
            if not spans:
                # Document is currently empty: create a speech segment to hold user text
                # only if it's a pure insertion.
                if start == 0 and end == 0 and new_text:
                    seg = DocSegment(
                        id=self._next_seg_id(),
                        text=new_text,
                        state="provisional",
                        kind="speech",
                        sample_start=0,
                        sample_end=0,
                        asr_version=1,
                        user_edits=[UserEditPatch("", new_text, "", "", 0, 0, edit_id=edit_id)],
                        last_asr_text="",
                    )
                    self.segments.append(seg)
                    touched_indices.add(0)
                    continue
                return "deferred", None, {}

            # Find overlapping segments (inclusive boundary handling for pure inserts).
            affected: list[tuple[int, int, int]] = []
            if start == end:
                # Prefer speech segment containing/ending at `start`.
                for seg_idx, s_start, s_end in spans:
                    if s_start <= start <= s_end:
                        if self.segments[seg_idx].kind == "speech" or not affected:
                            affected = [(seg_idx, s_start, s_end)]
                            if self.segments[seg_idx].kind == "speech":
                                break
                if not affected:
                    affected = [spans[-1]]
            else:
                for seg_idx, s_start, s_end in spans:
                    if s_end <= start or s_start >= end:
                        continue
                    affected.append((seg_idx, s_start, s_end))

            if not affected:
                return "deferred", None, {}

            for pos_i, (seg_idx, s_start, s_end) in enumerate(affected):
                seg = self.segments[seg_idx]
                local_start = max(0, start - s_start)
                local_end = min(len(seg.text), end - s_start)
                before_text = seg.text
                replacement = new_text if pos_i == 0 else ""

                # Compute segment-local context before mutation.
                seg_left = before_text[max(0, local_start - CONTEXT_WINDOW):local_start]
                seg_right = before_text[local_end:local_end + CONTEXT_WINDOW]
                seg_old = before_text[local_start:local_end]

                seg.text = before_text[:local_start] + replacement + before_text[local_end:]
                if _detect_user_touched_boundary(before_text, local_start, local_end, replacement):
                    seg.user_touched_boundary = True

                # Convert hint roughly to last_asr_text coordinates if no prior edits.
                hint_start = local_start
                hint_end = local_end
                if not seg.user_edits and seg.last_asr_text == before_text:
                    hint_start, hint_end = local_start, local_end
                elif seg.last_asr_text != before_text:
                    mapped = _map_old_span_to_new(
                        SequenceMatcher(None, before_text, seg.last_asr_text, autojunk=False).get_opcodes(),
                        local_start,
                        local_end,
                    )
                    hint_start, hint_end = mapped[0], mapped[1]

                seg.user_edits.append(
                    UserEditPatch(
                        old_text=seg_old,
                        new_text=replacement,
                        left_context=seg_left or left_ctx,
                        right_context=seg_right or right_ctx,
                        start_hint=hint_start,
                        end_hint=hint_end,
                        edit_id=edit_id,
                    )
                )
                if op_conflict:
                    seg.edit_conflict = True
                    seg.uncertain = True
                seg.asr_version += 1
                touched_indices.add(seg_idx)

        first = min(touched_indices)
        last = max(touched_indices)
        self._record_version_snapshot(first)
        # A user may type a title before the first draft arrives. The client
        # has no segment to delete in that case.
        delete_count = last - first + 1 if initial_segment_count else 0
        patch = self._make_patch(
            doc_base_ver, first, delete_count, self.segments[first:last + 1], acked_edit_ids=[edit_id]
        )
        final_status = (
            "conflict" if unanchored_conflict
            else ("conflict_kept_user" if conflict_kept_user else "applied")
        )
        return final_status, patch, {}

    def _locate_scoped_hunk(
        self,
        orig_seg_text: str,
        cur_seg_text: str,
        orig_local_start: int,
        orig_local_end: int,
        old_text: str,
        new_text: str,
        left_ctx: str,
        right_ctx: str,
    ) -> tuple[int, int] | None:
        """Try context-anchored minimal hunk mapping inside a single rewritten segment."""
        if not cur_seg_text:
            return None

        eff_left = left_ctx or orig_seg_text[max(0, orig_local_start - CONTEXT_WINDOW):orig_local_start]
        eff_right = right_ctx or orig_seg_text[orig_local_end:orig_local_end + CONTEXT_WINDOW]
        max_hunk = max(len(old_text) + 2, len(old_text) * 2 + 1, 4)

        # 1. Prefer direct left+right context bracket anchoring so SequenceMatcher can never
        #    latch onto a duplicate character elsewhere in the segment (e.g. "5" in "打开第5章").
        if eff_left and eff_right:
            left_ends: list[tuple[int, int]] = []  # (matched_len, end_idx)
            for l_len in range(len(eff_left), 0, -1):
                sub = eff_left[-l_len:]
                pos_list = _find_all(cur_seg_text, sub)
                if pos_list:
                    left_ends = [(l_len, p + l_len) for p in pos_list]
                    break
            right_starts: list[tuple[int, int]] = []  # (matched_len, start_idx)
            for r_len in range(len(eff_right), 0, -1):
                sub = eff_right[:r_len]
                pos_list = _find_all(cur_seg_text, sub)
                if pos_list:
                    right_starts = [(r_len, p) for p in pos_list]
                    break
            bracket_cands: list[tuple[tuple[int, int, int], int, int]] = []
            for l_len, l_end in left_ends:
                for r_len, r_start in right_starts:
                    if r_start < l_end:
                        continue
                    gap_len = r_start - l_end
                    if old_text and (gap_len == 0 or gap_len > max_hunk):
                        continue
                    if l_end == 0 and r_start == len(cur_seg_text):
                        continue
                    bracket_cands.append(((l_len + r_len, -abs(gap_len - len(old_text)), -abs(l_end - orig_local_start)), l_end, r_start))
            if bracket_cands:
                bracket_cands.sort(key=lambda item: item[0], reverse=True)
                if len(bracket_cands) == 1 or bracket_cands[0][0] > bracket_cands[1][0]:
                    return bracket_cands[0][1], bracket_cands[0][2]

        # 2. Fallback to SequenceMatcher opcode mapping with anchor & context verification.
        opcodes = SequenceMatcher(None, orig_seg_text, cur_seg_text, autojunk=False).get_opcodes()
        m_start, m_end, _ = _map_old_span_to_new(opcodes, orig_local_start, orig_local_end)
        if m_end <= m_start:
            if old_text:
                return None
        equal_outside = 0
        for tag, i1, i2, j1, j2 in opcodes:
            if tag == "equal":
                if i1 < orig_local_start:
                    equal_outside += min(i2, orig_local_start) - i1
                if i2 > orig_local_end:
                    equal_outside += i2 - max(i1, orig_local_end)

        if equal_outside < 1:
            return None
        hunk_len = m_end - m_start
        if old_text and hunk_len > max_hunk:
            return None
        if m_start == 0 and m_end == len(cur_seg_text):
            return None

        if eff_left or eff_right:
            l_match, r_match = _context_match_lengths(cur_seg_text, m_start, m_end, eff_left, eff_right)
            if eff_left and eff_right:
                if l_match == 0 or r_match == 0:
                    return None
            elif l_match == 0 and r_match == 0:
                return None

        return m_start, m_end

    def _locate_client_op(
        self,
        current_text: str,
        base_version: int,
        base_text: str | None,
        op: dict,
        raw_start: int,
        raw_end: int,
        old_text: str,
        new_text: str,
        left_ctx: str,
        right_ctx: str,
        *,
        scope_seg_ids: list[str] | None = None,
        scope_sample_range: tuple[int, int] | None = None,
    ) -> tuple | str:
        orig_seg_ids, orig_sample_range, orig_entries, has_scope = self._infer_op_scope(
            base_version, op, scope_seg_ids=scope_seg_ids, scope_sample_range=scope_sample_range
        )

        # ---- Scoped path (strictly bound to orig_seg_ids / orig_sample_range) ----
        if has_scope:
            scoped = self._scoped_current_segments(orig_seg_ids, orig_sample_range)
            if not scoped:
                max_doc_sample = max((s.sample_end for s in self.segments), default=0)
                if orig_sample_range is not None and orig_sample_range[0] >= max_doc_sample and len(self.segments) == 0:
                    return ("deferred", {"scope_seg_ids": orig_seg_ids, "scope_sample_range": orig_sample_range})
                if orig_sample_range is not None and orig_sample_range[0] > max_doc_sample:
                    return ("deferred", {"scope_seg_ids": orig_seg_ids, "scope_sample_range": orig_sample_range})
                # Target segment was deleted or merged away beyond current scope: terminal conflict.
                return ("conflict", orig_seg_ids)

            # Restrict all candidate positions STRICTLY inside scoped segments.
            scoped_ranges = [(cp_s, cp_e, seg) for _, cp_s, cp_e, seg in scoped]
            scoped_seg_indices = {seg_idx for seg_idx, _, _, _ in scoped}

            # Build effective context from client op + version history entry if single segment.
            eff_left = left_ctx
            eff_right = right_ctx
            single_orig = orig_entries[0] if len(orig_entries) == 1 else None
            if single_orig is not None:
                o_id, _, _, o_cp_s, _, o_text, _ = single_orig
                o_local_s = max(0, raw_start - o_cp_s)
                o_local_e = min(len(o_text), raw_end - o_cp_s)
                if not eff_left:
                    eff_left = o_text[max(0, o_local_s - CONTEXT_WINDOW):o_local_s]
                if not eff_right:
                    eff_right = o_text[o_local_e:o_local_e + CONTEXT_WINDOW]

            def _in_scoped(pos: int, end: int) -> bool:
                # Single scoped segment match.
                for cp_s, cp_e, _ in scoped_ranges:
                    if pos >= cp_s and end <= cp_e:
                        return True
                # Allow cross-segment match ONLY across strictly contiguous scoped segments.
                if len(scoped) > 1:
                    start_seg = None
                    end_seg = None
                    for s_idx, cp_s, cp_e, _ in scoped:
                        if cp_s <= pos <= cp_e and (start_seg is None or pos < cp_e):
                            start_seg = s_idx
                        if cp_s <= end <= cp_e and (end_seg is None or end > cp_s):
                            end_seg = s_idx
                    if start_seg is not None and end_seg is not None and start_seg <= end_seg:
                        return all(k in scoped_seg_indices for k in range(start_seg, end_seg + 1))
                return False

            def mapped_span() -> tuple[int, int, bool]:
                # Only align the original selection's segments, and only on a
                # miss. Repeated words elsewhere in a lecture must not pull a
                # character edit into another sentence.
                if not orig_entries or base_text is None or base_text == current_text:
                    return 0, 0, False
                old_offset = orig_entries[0][3]
                new_offset = scoped_ranges[0][0]
                before = base_text[old_offset:orig_entries[-1][4]]
                after = current_text[new_offset:scoped_ranges[-1][1]]
                start, end = raw_start - old_offset, raw_end - old_offset
                if before != after:
                    codes = SequenceMatcher(None, before, after, autojunk=False).get_opcodes()
                    start, end, exact = _map_old_span_to_new(codes, start, end)
                    if not exact:
                        return 0, 0, False
                return new_offset + start, new_offset + end, True

            # 1. Exact direct hit inside the scoped segment(s) at original/mapped offset.
            if old_text:
                if (
                    0 <= raw_start <= raw_end <= len(current_text)
                    and current_text[raw_start:raw_end] == old_text
                    and _in_scoped(raw_start, raw_end)
                ):
                    if not (eff_left or eff_right) or base_text == current_text:
                        return raw_start, raw_end
                    l_match, r_match = _context_match_lengths(current_text, raw_start, raw_end, eff_left, eff_right)
                    if eff_left and eff_right:
                        if l_match > 0 and r_match > 0:
                            return raw_start, raw_end
                    elif l_match > 0 or r_match > 0:
                        return raw_start, raw_end

                m_start, m_end, m_exact = mapped_span()
                if m_exact and current_text[m_start:m_end] == old_text and _in_scoped(m_start, m_end):
                    if not (eff_left or eff_right):
                        return m_start, m_end
                    l_match, r_match = _context_match_lengths(current_text, m_start, m_end, eff_left, eff_right)
                    if eff_left and eff_right:
                        if l_match > 0 and r_match > 0:
                            return m_start, m_end
                    elif l_match > 0 or r_match > 0:
                        return m_start, m_end

                # 2. Context-verified exact match of old_text STRICTLY inside scoped segments.
                scoped_cands: list[tuple[tuple[int, int, int, int], int]] = []
                for pos in _find_all(current_text, old_text, scoped_ranges[0][0], scoped_ranges[-1][1]):
                    if not _in_scoped(pos, pos + len(old_text)):
                        continue
                    sc = _score_candidate(current_text, pos, pos + len(old_text), eff_left, eff_right)
                    scoped_cands.append((sc, pos))

                relocated_one_sided_pos: int | None = None
                if scoped_cands:
                    scoped_cands.sort(key=lambda item: item[0], reverse=True)
                    best_sc, best_pos = scoped_cands[0]
                    has_ctx = bool(eff_left or eff_right)
                    unique_best = len(scoped_cands) == 1 or best_sc > scoped_cands[1][0]
                    if not unique_best:
                        # Ambiguous duplicates inside scoped segment itself -> terminal conflict.
                        return ("conflict", [s.id for _, _, s in scoped_ranges if s.kind == "speech"])
                    if not has_ctx:
                        return best_pos, best_pos + len(old_text)
                    l_match, r_match = _context_match_lengths(
                        current_text, best_pos, best_pos + len(old_text), eff_left, eff_right
                    )
                    if eff_left and eff_right:
                        if l_match > 0 and r_match > 0:
                            return best_pos, best_pos + len(old_text)
                        # One-sided or zero-sided match when BOTH sides were provided:
                        # prefer minimal hunk anchoring at the original clause (Step 3) first.
                        if max(l_match, r_match) >= 2:
                            relocated_one_sided_pos = best_pos
                    elif l_match > 0 or r_match > 0:
                        return best_pos, best_pos + len(old_text)

                # 3. old_text rewritten inside the scoped segment: try minimal hunk mapping!
                if single_orig is not None:
                    o_id, _, _, o_cp_s, _, o_text, _ = single_orig
                    o_local_s = max(0, raw_start - o_cp_s)
                    o_local_e = min(len(o_text), raw_end - o_cp_s)
                    target_scoped = [
                        (cp_s, cp_e, seg) for cp_s, cp_e, seg in scoped_ranges if seg.id == o_id
                    ] or [scoped_ranges[0]]
                    cp_s, cp_e, seg = target_scoped[0]
                    hunk = self._locate_scoped_hunk(
                        o_text, seg.text, o_local_s, o_local_e, old_text, new_text, eff_left, eff_right
                    )
                    if hunk is not None:
                        h_s, h_e = hunk
                        return ("conflict_kept_user", cp_s + h_s, cp_s + h_e)

                if relocated_one_sided_pos is not None:
                    return relocated_one_sided_pos, relocated_one_sided_pos + len(old_text)

                # Scoped segment exists but rewritten beyond safe anchoring -> terminal conflict!
                return ("conflict", [s.id for _, _, s in scoped_ranges if s.kind == "speech"])

            # Pure insertion inside scoped segment.
            if (
                0 <= raw_start <= len(current_text)
                and _in_scoped(raw_start, raw_start)
            ):
                if not eff_left and not eff_right:
                    return raw_start, raw_start
                sc = _score_candidate(current_text, raw_start, raw_start, eff_left, eff_right)
                if sc[0] > 0 or (sc[1] > 0 and base_text == current_text):
                    return raw_start, raw_start
            m_start, _, m_exact = mapped_span()
            if m_exact and _in_scoped(m_start, m_start):
                return m_start, m_start
            # Context-anchored insert strictly within scoped segment(s).
            ins_cands: list[tuple[tuple[int, int, int, int], int]] = []
            for cp_s, cp_e, _ in scoped_ranges:
                for pos in range(cp_s, cp_e + 1):
                    sc = _score_candidate(current_text, pos, pos, eff_left, eff_right)
                    if sc[0] > 0 or sc[1] > 0:
                        ins_cands.append((sc, pos))
            if ins_cands:
                ins_cands.sort(key=lambda item: item[0], reverse=True)
                if len(ins_cands) == 1 or ins_cands[0][0] > ins_cands[1][0]:
                    return ins_cands[0][1], ins_cands[0][1]
            return ("conflict", [s.id for _, _, s in scoped_ranges if s.kind == "speech"])

        # ---- Unscoped fallback (evicted history or future/early edit before segment exists) ----
        # Direct hit on current rendered text (common fast path).
        if 0 <= raw_start <= raw_end <= len(current_text):
            if old_text:
                # Without the base version an unchanged offset is weak
                # evidence. Rank all duplicates using the client's context.
                if base_text is not None and current_text[raw_start:raw_end] == old_text:
                    return raw_start, raw_end
            else:
                if not left_ctx and not right_ctx:
                    return raw_start, raw_end
                sc = _score_candidate(current_text, raw_start, raw_start, left_ctx, right_ctx)
                if sc[0] > 0 or (sc[1] > 0 and base_text == current_text):
                    return raw_start, raw_start

        # Fallback: context-anchored search in current text.
        patch = UserEditPatch(old_text=old_text, new_text="", left_context=left_ctx, right_context=right_ctx)
        if old_text:
            candidates = _find_all(current_text, old_text)
            if not candidates:
                # Target text doesn't exist yet -> defer if client expects later draft/ASR.
                return "deferred"
            scored = [
                (_score_candidate(current_text, pos, pos + len(old_text), left_ctx, right_ctx), pos)
                for pos in candidates
            ]
            scored.sort(key=lambda item: item[0], reverse=True)
            if len(scored) == 1:
                if (left_ctx or right_ctx) and scored[0][0][0] == 0 and scored[0][0][1] == 0:
                    return "conflict"
                return scored[0][1], scored[0][1] + len(old_text)
            if scored[0][0] > scored[1][0]:
                return scored[0][1], scored[0][1] + len(old_text)
            return "conflict"

        # Pure insertion fallback via context.
        if not current_text and raw_start > 0:
            return "deferred"
        pos = _resolve_insert_position(
            current_text,
            patch,
            (raw_start, raw_end, False),
            base_text or "",
        )
        if pos == "conflict":
            return "deferred" if (left_ctx or right_ctx) else "conflict"
        if pos == "noop":
            return "noop"
        return pos, pos

    def _retry_pending_edits_and_merge_patch(
        self, base_patch: dict, pre_version: int, pre_seg_count: int
    ) -> dict:
        if not self.pending_edits:
            return base_patch
        remaining = []
        applied_any = False
        for item in self.pending_edits:
            eid = item["edit_id"]
            if eid in self._applied_edit_id_set:
                continue
            scope_ids = item.get("scope_seg_ids")
            raw_range = item.get("scope_sample_range")
            scope_range = (int(raw_range[0]), int(raw_range[1])) if raw_range and len(raw_range) == 2 else None
            status, _, _ = self._try_apply_edit_ops(
                eid,
                item["base_version"],
                item["ops"],
                scope_seg_ids=list(scope_ids) if scope_ids else None,
                scope_sample_range=scope_range,
            )
            if status == "deferred":
                remaining.append(item)
            else:
                self._record_applied_edit_id(eid)
                applied_any = True
        self.pending_edits = remaining
        if not applied_any:
            return base_patch
        # Emit a clean patch anchored to the exact pre-mutation segment count so
        # clients can slice segments[0:pre_seg_count] safely without index drift.
        return self._make_patch(pre_version, 0, pre_seg_count, self.segments)

    def to_dict(self, *, include_history: bool = True) -> dict:
        # Keep a complete current version in the original on-disk format.
        # Walk backwards to encode each older version against its successor.
        # Appending a draft usually changes just the final entry.
        history = {}
        previous = []
        if include_history and self._version_order:
            recent = list(self._version_order)[-PERSISTED_HISTORY_VERSIONS:]
            newer = self._version_history[recent[-1]]
            history[str(recent[-1])] = [list(entry) for entry in newer]
            for version in reversed(recent[:-1]):
                older = self._version_history[version]
                shared = 0
                for old, new in zip(older, newer):
                    if old != new:
                        break
                    shared += 1
                previous.append([version, shared, [list(entry) for entry in older[shared:]]])
                newer = older
        return {
            "lecture_id": self.lecture_id,
            "doc_version": self.doc_version,
            "seq_counter": self._seq_counter,
            "segments": [seg.to_dict() for seg in self.segments],
            "pause_markers": [m.to_dict() for m in self.pause_markers],
            "audio_gaps": [g.to_dict() for g in self.audio_gaps],
            "applied_edit_ids": list(self.applied_edit_ids),
            "completed_event_ids": list(self.completed_event_ids),
            "pending_edits": list(self.pending_edits),
            "version_history": history,
            "previous_versions": previous,
        }

    @classmethod
    def from_dict(cls, data: dict) -> LectureDocument:
        doc = cls(lecture_id=str(data.get("lecture_id", "")))
        doc.doc_version = int(data.get("doc_version", 0))
        doc._seq_counter = int(data.get("seq_counter", 0))
        doc.segments = [DocSegment.from_dict(s) for s in data.get("segments", [])]
        doc.pause_markers = [PauseMarker.from_dict(m) for m in data.get("pause_markers", [])]
        doc.audio_gaps = [AudioGap.from_dict(g) for g in data.get("audio_gaps", [])]
        doc.applied_edit_ids = list(data.get("applied_edit_ids", []))
        doc._applied_edit_id_set = set(doc.applied_edit_ids)
        doc.completed_event_ids = list(data.get("completed_event_ids", []))
        doc._completed_event_id_set = set(doc.completed_event_ids)
        doc.pending_edits = list(data.get("pending_edits", []))
        doc._version_texts = {}
        doc._version_history = {}

        def parse_entries(entries) -> tuple[HistoryEntry, ...]:
            return tuple(
                (str(e[0]), int(e[1]), int(e[2]), int(e[3]), int(e[4]), str(e[5]), str(e[6]))
                for e in entries if isinstance(e, (list, tuple)) and len(e) >= 7
            )

        # Legacy snapshots contain a full list per version.
        raw_hist = data.get("version_history")
        if isinstance(raw_hist, dict):
            for key, entries in raw_hist.items():
                try:
                    version = int(key)
                except (TypeError, ValueError):
                    continue
                if isinstance(entries, list):
                    doc._version_history[version] = parse_entries(entries)
        if doc.doc_version not in doc._version_history:
            doc._version_history[doc.doc_version] = doc._build_version_history_entry()
        newer = doc._version_history[doc.doc_version]
        for version, shared, suffix in data.get("previous_versions", []):
            if not 0 <= shared <= len(newer):
                raise ValueError("Invalid history prefix length")
            newer = newer[:shared] + parse_entries(suffix)
            doc._version_history[int(version)] = newer
        doc._version_order = deque(sorted(doc._version_history))
        return doc


def _distribute_merged_text(
    merged_all: str,
    new_unit_texts: list[str],
    conflict: bool,
) -> list[str]:
    """Split merged_all across len(new_unit_texts) slots without losing/duplicating text."""
    n = len(new_unit_texts)
    if n == 1:
        return [merged_all]
    combined_new = "".join(new_unit_texts)
    if merged_all == combined_new:
        return list(new_unit_texts)
    if conflict:
        return [merged_all] + [""] * (n - 1)

    opcodes = SequenceMatcher(None, combined_new, merged_all, autojunk=False).get_opcodes()
    boundaries = [0]
    cursor = 0
    for text in new_unit_texts[:-1]:
        cursor += len(text)
        mapped_pos, _, _ = _map_old_span_to_new(opcodes, cursor, cursor)
        mapped_pos = max(boundaries[-1], min(len(merged_all), mapped_pos))
        boundaries.append(mapped_pos)
    boundaries.append(len(merged_all))
    return [merged_all[boundaries[i]:boundaries[i + 1]] for i in range(n)]

"""Reconcile streaming text and acoustic passes without changing document state."""
import re
from collections import Counter
from typing import NamedTuple
from difflib import SequenceMatcher

if __package__:
    from .semantic import (
        SPOKEN_FILLERS,
        _ANY_NUMERAL_RE,
        _MODIFIER_RISK,
        _NEGATION_RISK_RE,
        has_high_risk_word_diff,
        normalize_words,
        normalize_words_with_offsets,
    )
else:
    from semantic import (
        SPOKEN_FILLERS,
        _ANY_NUMERAL_RE,
        _MODIFIER_RISK,
        _NEGATION_RISK_RE,
        has_high_risk_word_diff,
        normalize_words,
        normalize_words_with_offsets,
    )


def _preserves_terms(original: str, updated: str, keys) -> bool:
    """An optional edit must not remove a configured spelling, even inside a phrase."""
    if not keys or updated == original:
        return True
    before, after = normalize_words(original), normalize_words(updated)
    return not any(before.count(key) > after.count(key) for key in keys)


def _hunk_corroborated_by_draft(
    old_comb: str, new_comb: str, draft_comb: str, *, cut: int | None = None
) -> bool:
    """True if every normalized non-equal hunk in old_comb->new_comb matches draft_comb."""
    old_norm = normalize_words(old_comb)
    new_norm = normalize_words(new_comb)
    draft_norm = normalize_words(draft_comb)
    if old_norm == new_norm or new_norm == draft_norm:
        return True
    if not draft_norm or old_norm == draft_norm:
        return False

    draft_opcodes = SequenceMatcher(None, old_norm, draft_norm, autojunk=False).get_opcodes()

    # Either copy of an adjacent duplicate can be aligned as the deleted
    # one. Check the actual cut independently of that arbitrary tie break.
    # The draft may also miss the next syllable. Keep the rest of the
    # focused transcript intact and require the draft to resume immediately.
    if (cut is not None and 3 <= cut <= len(old_norm) - 4
            and old_norm[cut] == old_norm[cut - 1]
            and old_norm[cut - 2] != old_norm[cut] != old_norm[cut + 1]
            and re.fullmatch(r"[\u4e00-\u9fff]", old_norm[cut])
            and not _ANY_NUMERAL_RE.search(old_norm[cut])
            and new_norm == old_norm[:cut] + old_norm[cut + 1:]
            and _NEGATION_RISK_RE.findall(old_norm) == _NEGATION_RISK_RE.findall(new_norm)):
        for tag, a1, a2, b1, _ in draft_opcodes:
            if (tag == "delete" and a1 == cut and a2 == cut + 2 and b1 >= 3
                    and old_norm[cut - 3:cut] == draft_norm[b1 - 3:b1]
                    and draft_norm[b1:b1 + 1] == old_norm[a2:a2 + 1]):
                return True

    def _draft_span(i1: int, i2: int) -> str | None:
        if i1 == i2:
            for d_tag, a1, a2, b1, b2 in draft_opcodes:
                # An insertion shares its start with the *end* of a preceding
                # equal span. Only an actual insertion there supports the edit.
                if d_tag == "insert" and a1 == i1:
                    return draft_norm[b1:b2]
            return None
        d_start: int | None = None
        d_end: int | None = None
        for d_tag, a1, a2, b1, b2 in draft_opcodes:
            if a2 <= i1 or a1 >= i2:
                continue
            if d_tag == "equal":
                s_off = max(i1, a1) - a1
                e_off = min(i2, a2) - a1
                cand_s = b1 + s_off
                cand_e = b1 + e_off
            elif i1 <= a1 and a2 <= i2:
                cand_s = b1
                cand_e = b2
            else:
                # One matching letter inside a larger, conflicting draft
                # replacement is not evidence for changing just that letter.
                return None
            d_start = cand_s if d_start is None else min(d_start, cand_s)
            d_end = cand_e if d_end is None else max(d_end, cand_e)
        if d_start is None or d_end is None:
            return None
        return draft_norm[d_start:d_end]

    for tag, i1, i2, j1, j2 in SequenceMatcher(None, old_norm, new_norm, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        proposed = new_norm[j1:j2]
        supported = _draft_span(i1, i2)
        if proposed == supported:
            # A focused window has less context than the original pass.
            # Don't shorten a recurring term on the strength of one short
            # rendition if the streaming draft also used the long form.
            if cut is not None and i2 - i1 > len(proposed):
                term = old_norm[max(0, i2 - 3):i2]
                if (len(term) == 3 and term.isalpha() and term in draft_norm
                        and old_norm.count(term) >= 3 and new_norm.count(term) < old_norm.count(term)):
                    return False
            continue
        # The first streaming chunk can double a syllable at the cut.
        # Only a focused relisten may resolve it, and only at that exact cut.
        if not (
            tag == "insert" and i1 == cut and len(proposed) == 1
            and supported == proposed * 2 and re.fullmatch(r"[\u4e00-\u9fff]", proposed)
            and new_norm == old_norm[:i1] + proposed + old_norm[i1:]
            and 3 <= i1 <= len(old_norm) - 3 and proposed not in old_norm[i1-1:i1+1]
            and not _ANY_NUMERAL_RE.search(proposed)
            and _NEGATION_RISK_RE.findall(old_norm) == _NEGATION_RISK_RE.findall(new_norm)
        ):
            return False
        anchor = old_norm[i1-3:i1] + supported + old_norm[i1:i1+1]
        if draft_norm.find(anchor) < 0 or draft_norm.find(anchor) != draft_norm.rfind(anchor):
            return False
    return True


def _repeat_at_cut(
    prev: str, following: str, new_prev: str, new_following: str,
    heard: str, prev_draft: str, next_draft: str,
) -> bool:
    """Confirm a misheard onset when the speaker repeats a long phrase at a cut."""
    left, old, new = map(normalize_words, (prev, following, new_following))
    if left != normalize_words(new_prev) or old == new or len(old) != len(new):
        return False
    if old[2:] != new[2:] or min(len(left), len(new)) < 8:
        return False
    if (_ANY_NUMERAL_RE.search(old[:2] + new[:2])
            or _NEGATION_RISK_RE.findall(left + old) != _NEGATION_RISK_RE.findall(left + new)):
        return False
    # Left ASR, left draft and both halves of the focused window must
    # contain the same phrase. The right draft must also contain its tail.
    phrase = new[:8]
    if phrase not in left or not re.fullmatch(r"[\u4e00-\u9fff]{8}", phrase):
        return False
    repeated = normalize_words(heard)
    a, b = normalize_words(prev_draft), normalize_words(next_draft)
    for size in range(8, min(len(left), len(new), len(repeated) // 2) + 1):
        term = new[:size]
        if left.endswith(term) and term * 2 in repeated and term in a:
            break
    else:
        return False
    if (len(set(term[2:])) < 4 or not b.startswith(term[-5:], size - 5) or old[:size] in b
            or not re.fullmatch(r"[\u4e00-\u9fff]{2}", b[:2])):
        return False

    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError:
        return False
    # Both onsets must agree across the first pass, draft and relisten.
    # At least one complete syllable must also agree apart from tone.
    forms = old[:2], new[:2], b[:2]
    initials = [lazy_pinyin(s, style=Style.INITIALS) for s in forms]
    if not all(initials[0]) or not initials[0] == initials[1] == initials[2]:
        return False
    syllables = [lazy_pinyin(s, style=Style.NORMAL) for s in forms]
    return any(len(set(column)) == 1 for column in zip(*syllables))


class _Reading(NamedTuple):
    text: str
    words: str
    positions: list[int]

    @classmethod
    def of(cls, text: str):
        return cls(text, *normalize_words_with_offsets(text))

    def between(self, start: int, stop: int) -> str:
        """Include any punctuation between the flanking matched characters."""
        return self.text[self.positions[start - 1] + 1:self.positions[stop]]


def _draft_brackets_gap(words: str, i: int, j: int, draft: str) -> bool:
    """Find both flanks in order in one short passage of the live draft."""
    left, right = words[max(0, i - 8):i], words[j:j + 8]
    for pos in range(len(draft) - 3):
        if draft[pos:pos + 2] in left and any(
            draft[k:k + 2] in right
            for k in range(pos + 2, min(pos + 20, len(draft) - 1))
        ):
            return True
    return False


def _cut_fragments(words: str, focused: str, blocks, cut: int, draft: str):
    """Find short, unambiguous gaps inside a long, continuous agreement at a cut."""
    for left, right in zip(blocks, blocks[1:]):
        i, j = left.a + left.size, right.a
        u, v = left.b + left.size, right.b
        # A longer prefix can make SequenceMatcher attach the first of
        # two identical syllables to the left. Canonicalize that single
        # ambiguity before testing the same anchors on both sides.
        if (i == j == cut and v == u + 1 and left.size >= 4 and right.size
                and words[i - 1] == focused[u] and words[i] != focused[u]):
            i, j, u, v = i - 1, j - 1, u - 1, v - 1
            left = left._replace(size=left.size - 1)
            right = right._replace(a=j, b=v, size=right.size + 1)
        anchor = min(left.size, right.size)
        if (not i <= cut <= j + 4 or anchor < 2 or left.size + right.size < 24
                or not 1 <= v - u <= 2 or j - i > v - u):
            continue
        old, new = words[i:j], focused[u:v]
        if (not re.fullmatch(r"[\u4e00-\u9fff]+", old + new)
                or _NEGATION_RISK_RE.search(old + new) or _ANY_NUMERAL_RE.search(old + new)
                or _MODIFIER_RISK.search(old + new)
                or not re.fullmatch(r"[\u4e00-\u9fff]{2}", words[i - 1] + words[j])
                or any(c in "吗吧呀嘛呢儿第几" for c in new)):
            continue
        before = words[left.a:j + right.size]
        after = focused[left.b:v + right.size]
        if (words.find(before) != words.rfind(before) or focused.find(after) != focused.rfind(after)
                or words[i - 2:j + 2] in draft or not _draft_brackets_gap(words, i, j, draft)):
            continue

        if old:
            # Replacing a split compound needs an earlier, complete occurrence
            # in BOTH readings. Its unchanged suffix must be in the live draft.
            if not (i + 1 == cut == j - 1 and anchor >= 8):
                continue
            term = focused[u:v + 2]
            if (term not in words[left.a:i] or focused.count(term) != 2 or old in draft
                    or term[2:] not in draft or len(set(term)) < 3):
                continue
        elif any(c in SPOKEN_FILLERS for c in new):
            if i != cut or new not in ("啊", "哦") or anchor < 4:
                continue
        elif new[0] == words[i - 1] or new[-1] == words[i]:
            # Repetition is especially easy to hallucinate. Require the exact
            # following phrase in the draft and the cut between both copies.
            if (i + 1 != cut or new != words[i] or new == words[i - 1]
                    or right.size < 12 or left.size < 3 or words[i:i + 6] not in draft):
                continue
        elif anchor < 8:
            # A single disagreement in the next few words can break a long
            # anchor. Preserve that disagreement, requiring the clause to resume.
            if (i != cut or len(new) != 2 or left.size < 18 or j + 12 > len(words)
                    or v + 12 > len(focused)
                    or sum(a != b for a, b in zip(words[j:j + 12], focused[v:v + 12])) > 1):
                continue
        elif len(new) == 1 and anchor < 12:
            continue
        yield i, j, u, v


def _recover_cut_fragment(
    original: _Reading, heard: _Reading, blocks, cut: int, split: int, draft: str,
) -> tuple[str, str] | None:
    """Patch just one fragment. Leave unrelated words and sentence boundaries intact."""
    if not draft or len(draft) > 512 or len(heard.words) < 25:
        return None
    words = original.words
    matches = list(_cut_fragments(words, heard.words, blocks, cut, draft))
    if len(matches) != 1:
        return None
    i, j, u, v = matches[0]
    new = heard.words[u:v]
    a, b = original.positions[i - 1] + 1, original.positions[j]
    old = original.between(i, j)
    patch = heard.between(u, v)
    if i == j:
        if old not in ("", "，", ",") or b > split:
            return None
        if new in ("啊", "哦"):
            if patch not in ("，" + new + "，", "," + new + ","):
                return None
        elif patch != old + new:
            return None
        # Do not add signs, qualifiers or units around quantities.
        if (_ANY_NUMERAL_RE.search(words[i - 1])
                or (_ANY_NUMERAL_RE.search(words[i]) and not (
                    new in ("他", "她", "它") and words.startswith("一个", i)
                ))):
            return None
        result = original.text[:a] + patch + original.text[b:split], original.text[split:]
    else:
        if (patch != new or not a < split < b
                or not re.fullmatch(r"[\u4e00-\u9fff][，,]?[\u4e00-\u9fff]", old)):
            return None
        result = original.text[:a] + new[0], new[1] + original.text[b:]
    changed = normalize_words("".join(result))
    if (_NEGATION_RISK_RE.findall(words) != _NEGATION_RISK_RE.findall(changed)
            or _MODIFIER_RISK.findall(words) != _MODIFIER_RISK.findall(changed)
            or _ANY_NUMERAL_RE.findall(words) != _ANY_NUMERAL_RE.findall(changed)):
        return None
    return result


def _recover_relisten_omission(
    prev: str, following: str, heard: str, draft: str, *, protected=(),
    fragments: bool = True,
) -> tuple[str, str]:
    """Keep one missing syllable independently of other disputed boundary edits."""
    original = prev + following
    first, second = _Reading.of(original), _Reading.of(heard)
    words, offsets = first.words, first.positions
    focused, heard_at = second.words, second.positions
    cut = len(normalize_words(prev))
    if not 0 < cut < len(words) or not focused or max(len(words), len(focused)) > 512:
        return prev, following

    blocks = SequenceMatcher(None, words, focused, autojunk=False).get_matching_blocks()
    stream = normalize_words(draft)
    proposals = []
    for left, right in zip(blocks, blocks[1:]):
        pivot = right.a
        if (not right.size or left.a + left.size != pivot
                or left.b + left.size + 1 != right.b):
            continue
        # Discard ambiguous alignments, repeated syllables and sentence edges.
        if left.size + right.size < 12:
            continue
        char = focused[right.b - 1]
        context = words[left.a:pivot + right.size]
        if (char in words[pivot - 1:pivot + 1] or char in "儿几第吗吧嘛呢呀"
                or not re.fullmatch(r"[\u4e00-\u9fff]{3}", words[pivot - 1] + char + words[pivot])
                or words.find(context) != words.rfind(context)):
            continue
        # Prefer agreement across both ASR systems. For a missing draft
        # syllable require a longer, uninterrupted match on both sides.
        local = words[pivot - 1] + char + words[pivot:pivot + 2]
        shorter = words[pivot - 2:pivot + 2]
        if len(shorter) != 4 or shorter in stream:
            continue
        supported = len(local) == 4 and local in stream and stream.find(local) == stream.rfind(local)
        spans_cut = left.a < cut < pivot + right.size
        if not spans_cut and not (supported and abs(pivot - cut) <= 4):
            continue
        pos = offsets[pivot - 1] + 1
        separator = original[pos:offsets[pivot]]
        if separator not in ("", "，", ","):
            continue
        if char in SPOKEN_FILLERS:
            # A short pass can recover a clipped interjection before a
            # clause break. Require the draft to corroborate that same
            # particle, even if the draft misheard one adjacent phrase.
            j = heard_at[right.b - 1]
            if (min(left.size, right.size) < 3 or not spans_cut or not separator
                    or j != heard_at[right.b - 2] + 1
                    or heard[j + 1:heard_at[right.b]] not in _CLAUSE_PUNCT
                    or not _particle_supported(focused, right.b - 1, stream)):
                continue
        elif not supported and (min(left.size, right.size) < 3 or left.size + right.size < 20):
            continue
        after = words[:pivot] + char + words[pivot:]
        if (_ANY_NUMERAL_RE.search(words[pivot - 1:pivot + 1] + char)
                or _MODIFIER_RISK.findall(words) != _MODIFIER_RISK.findall(after)
                or _NEGATION_RISK_RE.findall(words) != _NEGATION_RISK_RE.findall(after)):
            continue
        proposals.append((pos, char))

    if len(proposals) == 1:
        pos, char = proposals[0]
        if pos <= len(prev):
            result = prev[:pos] + char + prev[pos:], following
        else:
            pos -= len(prev)
            result = prev, following[:pos] + char + following[pos:]
    elif not proposals and fragments:
        result = _recover_cut_fragment(first, second, blocks, cut, len(prev), stream)
    else:
        return prev, following
    if not result or not _preserves_terms(original, "".join(result), protected):
        return prev, following
    return result


_CLAUSE_PUNCT = ("，", ",", "。", "？", "！")


def _particle_supported(spoken: str, i: int, draft: str) -> bool:
    if (spoken[i] not in "啊哦" or i < 3 or i + 3 >= len(spoken)
            or spoken[i - 1] in SPOKEN_FILLERS or spoken[i + 1] in SPOKEN_FILLERS):
        return False
    return any(
        re.fullmatch(r"[一-鿿]{4}", span)
        and draft.find(span) >= 0 and draft.find(span) == draft.rfind(span)
        and spoken.find(span) == spoken.rfind(span)
        for span in (spoken[i - 3:i + 1], spoken[i:i + 4])
    )


def _retain_spoken_particle(
    previous: str, left: str, right: str, draft: str,
) -> tuple[str, str]:
    """A short relisten can change a comma to a stop and lose the preceding particle."""
    revised = left + right
    if not draft or not any(c in previous for c in "啊哦"):
        return left, right
    before, first = normalize_words_with_offsets(previous)
    after, second = normalize_words_with_offsets(revised)
    if len(before) != len(after) + 1 or len(before) > 512:
        return left, right
    i = next((i for i, (a, b) in enumerate(zip(before, after)) if a != b), len(after))
    if before[i + 1:] != after[i:]:
        return left, right
    # Only preserve an existing utterance. A matching fragment must have
    # a unique position in both recognizers, even when the segment cut moved.
    source = normalize_words(draft)
    if not _particle_supported(before, i, source):
        return left, right
    if after[i - 2:i + 2] in source or has_high_risk_word_diff(previous, revised):
        return left, right
    pos = second[i - 1] + 1
    if (first[i] != first[i - 1] + 1
            or previous[first[i] + 1:first[i + 1]] not in _CLAUSE_PUNCT
            or revised[pos:second[i]] not in _CLAUSE_PUNCT):
        return left, right
    if pos <= len(left):
        return left[:pos] + before[i] + left[pos:], right
    pos -= len(left)
    return left, right[:pos] + before[i] + right[pos:]


def _recover_draft_fillers(candidate: str, draft: str) -> str:
    """Keep isolated spoken hesitations between two unambiguous matching spans.

    The streaming recognizer often doubles a syllable at a chunk boundary.
    Never copy arbitrary draft-only text, repeated sounds, or a segment edge.
    """
    if not draft or not any(ch in draft for ch in SPOKEN_FILLERS):
        return candidate
    words, positions = normalize_words_with_offsets(candidate)
    source = normalize_words(draft)
    if words == source or max(len(words), len(source)) > 512:
        return candidate

    ops = SequenceMatcher(None, words, source, autojunk=False).get_opcodes()
    result = candidate
    # Right to left so insertions do not displace the original offsets.
    for i in range(len(ops) - 2, 0, -1):
        op, pos, _, start, end = ops[i]
        if op != "insert" or end - start != 1 or source[start] not in SPOKEN_FILLERS:
            continue
        if any(tag != "equal" or b - a < 2 for tag, a, b, _, _ in (ops[i - 1], ops[i + 1])):
            continue
        anchor = words[pos-2:pos+2]
        spoken = source[start-2:end+2]
        if not re.fullmatch(r"[\u4e00-\u9fff]{4}", anchor) or any(c in SPOKEN_FILLERS for c in anchor[1:3]):
            continue
        if words.find(anchor) != words.rfind(anchor) or source.find(spoken) != source.rfind(spoken):
            continue
        if spoken in words or anchor in source:
            continue
        left, right = positions[pos-1] + 1, positions[pos]
        separator = candidate[left:right]
        if separator not in ("", "，", ",", "。"):
            continue
        char = source[start]
        if char in "啊哦":
            # Sentence particles belong before the existing punctuation.
            if separator != "。":
                continue
            result = result[:left] + char + result[left:]
        else:
            pause = separator or "，"
            result = result[:left] + pause + char + "，" + result[right:]
    return candidate if has_high_risk_word_diff(candidate, result) else result


def _recurring_spelling(text: str, draft: str, earlier, protected=()) -> str:
    """Resolve one two-syllable homophone with evidence from this recording.

    The draft must supply the entire spelling at a unique matching prefix.
    Both recognizers must have agreed on it in two previous segments, once
    together with the next two characters. Never apply a global replacement.
    """
    if not draft or max(len(text), len(draft)) > 512:
        return text
    words, pos = normalize_words_with_offsets(text)
    source, at = normalize_words_with_offsets(draft)
    if words == source:
        return text
    history = None
    patch = None
    blocks = SequenceMatcher(None, words, source, autojunk=False).get_matching_blocks()
    for left, right in zip(blocks, blocks[1:]):
        i, j = left.a + left.size, left.b + left.size
        if (left.size < 4 or not right.size or not 2 <= right.a - i <= 6
                or right.a - i != right.b - j or i + 4 > len(words)):
            continue
        old, new = words[i:i + 2], source[j:j + 2]
        context = words[i + 2:i + 4]
        if (old in source or new in words
                or words.find(old) != words.rfind(old) or source.find(new) != source.rfind(new)
                or any(old in term and term in words for term in protected)
                or any(x == y for x, y in zip(old, new))
                or not re.fullmatch(r"[一-鿿]{6}", old + new + context)
                or _ANY_NUMERAL_RE.search(old + new)
                or any(c in SPOKEN_FILLERS for c in old + new)
                or pos[i + 3] != pos[i] + 3 or at[j + 1] != at[j] + 1):
            continue
        prefix = words[i - 4:i]
        if (words.find(prefix) != words.rfind(prefix)
                or source.find(prefix) != source.rfind(prefix)):
            continue
        if history is None:
            history = list(earlier)
        prior = [(a, b) for a, b in history if new in a and new in b]
        phrase = new + context
        if (len(prior) < 2 or not any(phrase in a and phrase in b for a, b in prior)
                or any(old in a or old in b for a, b in history)):
            continue
        try:
            from pypinyin import Style, lazy_pinyin
        except ImportError:
            return text
        if lazy_pinyin(old, style=Style.NORMAL) != lazy_pinyin(new, style=Style.NORMAL):
            continue
        changed = words[:i] + new + words[i + 2:]
        if (_NEGATION_RISK_RE.findall(words) != _NEGATION_RISK_RE.findall(changed)
                or _ANY_NUMERAL_RE.findall(words) != _ANY_NUMERAL_RE.findall(changed)):
            continue
        if patch is not None:
            return text
        patch = text[:pos[i]] + new + text[pos[i] + 2:]
    return patch or text


class TermCheck(NamedTuple):
    """A local disagreement. Keep the possible answer separate from the decoder."""

    start: int
    word: int
    stop: int
    expected: str

    def context(self, text: str) -> tuple[str, str, float]:
        center = (self.start + self.stop) / (2 * len(text))
        return text[:self.start], text[self.stop:self.stop + 3], center

    def apply(self, text: str, heard: str) -> str:
        if not isinstance(heard, str) or not heard:
            return text
        before = text[self.start:self.word]
        suffix = self.expected + text[self.stop:self.stop + 3]
        # Preserve the clause break and two following syllables. A final
        # subword may contain up to three more characters beyond the anchor.
        match = re.fullmatch(r"([一-鿿]{2,4})" + re.escape(suffix) + r"[一-鿿]{0,3}", heard)
        if not match or not _same_lead(before, match[1]):
            return text
        revised = text[:self.start] + match[1] + self.expected + text[self.stop:]
        for marker in (_NEGATION_RISK_RE, _ANY_NUMERAL_RE):
            if marker.findall(text) != marker.findall(revised):
                return text
        return revised


def _ordinary_word(word: str) -> bool:
    return (not _ANY_NUMERAL_RE.search(word) and not _NEGATION_RISK_RE.search(word)
            and not any(c in SPOKEN_FILLERS for c in word))


def _same_lead(before: str, heard: str) -> bool:
    if before == heard:
        return True
    # A short linking syllable can be attached to the wrong token. Never
    # remove an arbitrary content word or allow a new syllable here.
    if (len(heard) != 2 or heard[0] != before[0] or heard[0] == heard[1]
            or before[2:] not in ("", "与", "和", "的") or not _ordinary_word(heard)):
        return False
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError:
        return False
    initials = lazy_pinyin(before[1] + heard[1], style=Style.INITIALS)
    return len(initials) == 2 and bool(initials[0]) and initials[0] == initials[1]


def _recent_terms(history):
    """Two distinct prior segments must support the term and its onset."""
    counts = Counter()
    for speech, draft in history:
        counts.update({s[i:i + 4] for s in re.findall("[一-鿿]{4,}", speech)
                       for i in range(len(s) - 3) if s[i:i + 2] in draft})
    return [word for word, n in counts.items()
            if n >= 2 and len(set(word)) >= 3 and _ordinary_word(word)]


def _shared_lead(text: str, at: int, source: str, peer: int) -> int | None:
    """The matching bigram must be just before the dispute in both passes."""
    for start in range(at - 2, max(at - 5, 1), -1):
        lead = text[start:at]
        anchor = lead[:2]
        if (not re.fullmatch("[一-鿿]{4,6}", text[start - 2:at]) or not _ordinary_word(lead)
                or text.find(anchor) != text.rfind(anchor)):
            continue
        pos = source.find(anchor)
        if pos >= 0 and pos == source.rfind(anchor) and 2 <= peer - pos <= 4:
            return start
    return None


def _term_span(text: str, draft: str, earlier, protected=()) -> TermCheck | None:
    """Check rare four-syllable disagreements ending at a clause break.

    Both ASR systems must have heard the same syllables but disagreed on
    spelling. A similar earlier term only warrants a check of the audio.
    """
    if not (10 <= len(text) <= 512 and 8 <= len(draft) <= 512):
        return None
    history = list(earlier)
    if len(history) < 2:
        return None
    source = normalize_words(draft)
    terms = None
    found = None
    for match in re.finditer(r"([一-鿿]{6,})[，。！？](?=[一-鿿]{2})", text):
        stop = match.end(1)
        at, old = stop - 4, text[stop - 4:stop]
        if (not _ordinary_word(old) or old in source or text.find(old) != text.rfind(old)
                or any(key in match[1] for key in protected)
                or any(old in a or old in b for a, b in history)):
            continue
        if terms is None:
            terms = _recent_terms(history)
            if not terms:
                return None
            try:
                from pypinyin import lazy_pinyin
            except ImportError:
                return None
        pos = len(normalize_words(text[:at]))
        sound = lazy_pinyin(old)
        if len(sound) != 4 or len(sound[-1]) < 2:
            continue
        peers = []
        for j in range(max(0, pos - 6), min(len(source) - 3, pos + 7)):
            other = source[j:j + 4]
            if (1 <= sum(a == b for a, b in zip(old, other)) <= 2
                    and re.fullmatch("[一-鿿]{4}", other) and _ordinary_word(other)
                    and lazy_pinyin(other) == sound):
                peers.append(j)
        if len(peers) != 1:
            continue
        start = _shared_lead(text, at, source, peers[0])
        if start is None:
            continue
        for term in terms:
            if term in text or any(a == b for a, b in zip(term, old)):
                continue
            expected = lazy_pinyin(term)
            if (len(expected) == 4 and expected[:3] == sound[:3]
                    and expected[-1][:2] == sound[-1][:2]):
                if found is not None:
                    return None
                found = TermCheck(start, at, stop, term)
    return found


class HomophoneCheck(NamedTuple):
    """A third spelling to verify between two short anchors, without prompting."""

    start: int
    expected: str

    def context(self, text: str):
        pos = self.start
        return text[pos - 2:pos], text[pos + 2:pos + 4], pos / len(text)

    def apply(self, text: str, heard: str):
        if heard != self.expected:
            return text
        return text[:self.start] + self.expected + text[self.start + 2:]


def _previous_spelling(a, b, history):
    """Find one earlier resolution of the same confusion before a shared suffix."""
    candidates = set()
    for final, draft in history:
        if a in final or b in final:
            return None
        where = draft.find(a)
        if where < 0 or where != draft.rfind(a):
            continue
        suffix = draft[where + 2:where + 4]
        if not re.fullmatch("[一-鿿]{2}", suffix) or not _ordinary_word(suffix):
            continue
        for match in re.finditer(a[0] + "[一-鿿]" + suffix, final):
            candidates.add(match[0][:2])
    if len(candidates) != 1:
        return None
    candidate = candidates.pop()
    if not _ordinary_word(candidate) or _MODIFIER_RISK.search(candidate):
        return None
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError:
        return None
    sounds = [lazy_pinyin(word, style=Style.TONE3) for word in (a, b, candidate)]
    if len(sounds[0]) == 2 and sounds[0] == sounds[1] == sounds[2]:
        return candidate
    return None


def _homophone_span(text: str, draft: str, earlier, protected=()) -> HomophoneCheck | None:
    """Check one isolated homophone. Both spellings here must disagree with history."""
    if not earlier or not (8 <= len(text) <= 512 and 8 <= len(draft) <= 512):
        return None
    found = None
    words, pos = normalize_words_with_offsets(text)
    source, raw = normalize_words_with_offsets(draft)
    blocks = SequenceMatcher(None, words, source, autojunk=False).get_matching_blocks()
    for left, right in zip(blocks, blocks[1:]):
        i, j = left.a + left.size, left.b + left.size
        if (left.size < 3 or not right.size or right.a != i + 1 or right.b != j + 1
                or i + 2 >= len(words) or pos[i + 2] != pos[i - 3] + 5 or raw[j] != raw[j - 1] + 1):
            continue
        a, b = words[i - 1:i + 1], source[j - 1:j + 1]
        if (a in source or b in words or words.count(a) != 1 or source.count(b) != 1
                or not re.fullmatch("[一-鿿]{8}", words[i - 3:i + 3] + b)
                or not _ordinary_word(a + b) or _MODIFIER_RISK.search(a + b)):
            continue
        value = _previous_spelling(a, b, earlier)
        if not value:
            continue
        revised = words[:i - 1] + value + words[i + 1:]
        if (any(words.count(k) != revised.count(k) for k in protected)
                or any(p.findall(words) != p.findall(revised)
                       for p in (_NEGATION_RISK_RE, _ANY_NUMERAL_RE, _MODIFIER_RISK))):
            continue
        if found:
            return None
        found = HomophoneCheck(pos[i - 1], value)
    return found

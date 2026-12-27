"""Find a single gap worth checking. Only confirmed Qwen history is used as left context."""
import re
from difflib import SequenceMatcher
from typing import Callable, NamedTuple

if __package__:
    from .audio import SAMPLE_RATE
    from .semantic import _ANY_NUMERAL_RE, _NEGATION_RISK_RE, normalize_words, normalize_words_with_offsets
else:
    from audio import SAMPLE_RATE
    from semantic import _ANY_NUMERAL_RE, _NEGATION_RISK_RE, normalize_words, normalize_words_with_offsets


_HAN = re.compile(r"[\u4e00-\u9fff]+")


class _Gap(NamedTuple):
    at: int
    left: str
    right: str
    extra: str
    center: int


def _unique(source: str, fragment: str) -> bool:
    start = source.find(fragment)
    return start >= 0 and start == source.rfind(fragment)


def _candidates(words: str, draft: str, samples: int):
    blocks = SequenceMatcher(None, words, draft, autojunk=False).get_matching_blocks()
    for a, b in zip(blocks, blocks[1:]):
        i, j = a.a + a.size, a.b + a.size
        if (i != b.a or not 2 <= b.b - j <= 6 or min(a.size, b.size) < 2
                or a.size + b.size < 6):
            continue
        left = words[max(a.a, i - 4):i]
        right = words[i:i + min(b.size, 5)]
        extra = draft[j:b.b]
        old, new = left + right, left + extra + right
        if (not _HAN.fullmatch(new) or len(set(extra)) < 2 or extra in left or extra in right
                or _NEGATION_RISK_RE.search(extra) or _ANY_NUMERAL_RE.search(extra)
                or _ANY_NUMERAL_RE.search(left[-1] + right[0])
                or old in draft or new in words or not _unique(words, old) or not _unique(draft, new)):
            continue
        center = round((j + b.b) * samples / (2 * len(draft)))
        yield _Gap(i, left, right, extra, center)


def _runner(gap: _Gap, tokenizer, tokens, choices) -> tuple[int, str, int] | None:
    """The original decoder must already have offered the missing onset."""
    for i, (best, other, margin) in enumerate(choices):
        if not 0 <= margin <= 2 or tokens[i] != best:
            continue
        primary = tokenizer.decode([best])
        rival = tokenizer.decode([other])
        if not _HAN.fullmatch(primary) or not _HAN.fullmatch(rival):
            continue
        n = 0
        while n < min(len(primary), len(rival)) and primary[n] == rival[n]:
            n += 1
        onset = rival[n:]
        if (not onset or not primary[n:] or not gap.right.startswith(primary[n:])
                or (n and len(primary[n:]) != 1)):
            continue
        # At a chunk edge the draft can repeat the previous syllable
        # instead of hearing the new onset. Demand longer anchors there.
        if onset not in gap.extra and not (
            not n and len(gap.left) == 4 and len(gap.right) >= 4
            and len(gap.extra) >= 4 and gap.extra[0] == gap.left[-1]
        ):
            continue
        # A different correction earlier in the segment can shift offsets.
        # Check the local phrase rather than relying on the old token index.
        context = tokenizer.decode(tokens[max(0, i - 8):i]) + primary[:n]
        if normalize_words(context).endswith(gap.left):
            return i, onset, n
    return None


def _patch(gap: _Gap, heard: str, text: str, offsets: list[int], onset: str, skip: int) -> str | None:
    words, pos = normalize_words_with_offsets(heard)
    i, left, right, extra, _ = gap
    if not _unique(words, left):
        return None
    start = words.index(left) + len(left)
    anchor = right[skip:]
    if len(anchor) < 2 or not _unique(words, anchor):
        return None
    stop = words.index(anchor)
    insert = words[start:stop]
    if (not skip < len(insert) <= len(extra) or not _HAN.fullmatch(insert)
            or not insert.startswith(onset)
            or insert[0] == left[-1] or insert[-1] == anchor[0]):
        return None
    if insert not in extra:
        # The local reads must agree with the original runner-up and
        # the first full syllable after a duplicated syllable in the draft.
        if (skip or not extra.startswith(left[-1]) or len(insert) < 3
                or len(extra) != len(insert) + 1 or not insert.startswith(onset + extra[1])
                or len(left) < 4 or len(anchor) < 4):
            return None
    # Inside an uninterrupted phrase, accept only a longer self-repeat
    # transcribed by both passes, including its repeated onset.
    if skip and (insert != extra or insert[0] != anchor[0] or len(anchor) < 4
                 or offsets[i - 1] + 2 != offsets[i + 1]):
        return None
    if _NEGATION_RISK_RE.search(left[-1] + insert + anchor[0]) or _ANY_NUMERAL_RE.search(insert):
        return None
    s, e = pos[start], pos[stop - 1] + 1
    if (heard[s:e] != insert or heard[e:pos[stop]] not in ("", "，", ",")
            or heard[pos[start - 1] + 1:s] not in ("", "，", ",", "。", "？", "！")):
        return None
    if not skip and text[offsets[i - 1] + 1:offsets[i]] not in ("，", ",", "。", "？", "！"):
        return None
    changed = text[:offsets[i]] + heard[s:pos[stop]] + text[offsets[i + skip]:]
    old, new = normalize_words(text), normalize_words(changed)
    if (_ANY_NUMERAL_RE.findall(old) != _ANY_NUMERAL_RE.findall(new)
            or _NEGATION_RISK_RE.findall(old) != _NEGATION_RISK_RE.findall(new)):
        return None
    return changed


_LocalRead = Callable[[int, int, list[int], str, tuple[int, ...]], tuple[str, tuple[int, ...]]]


def verify_gap(
    text: str, draft: str, samples: int, listen: _LocalRead,
    tokenizer, tokens, choices,
) -> str:
    """Require two local readings to agree. Never pass a draft phrase to the reader."""
    if samples <= 8 * SAMPLE_RATE or not draft or max(len(text), len(draft)) > 512:
        return text
    words, offsets = normalize_words_with_offsets(text)
    source = normalize_words(draft)
    if source == words:
        return text
    gaps = list(_candidates(words, source, samples))
    if len(gaps) != 1:
        return text
    gap, = gaps
    match = _runner(gap, tokenizer, tokens, choices)
    if not match:
        return text
    at, onset, shared = match
    if not shared and text[offsets[gap.at - 1] + 1:offsets[gap.at]] not in ("，", ",", "。", "？", "！"):
        return text
    # A self-repair may replace one character of the following token.
    anchor = gap.right[1:] if shared else gap.right
    if len(anchor) < 2:
        return text
    candidate = None
    checked = ()
    for seconds in (5, 6):
        width = seconds * SAMPLE_RATE
        lo = max(0, min(samples - width, gap.center - width // 2))
        # Limit history to about half a window of earlier Qwen tokens.
        prefix = tokens[max(0, at - seconds * 3 // 2):at]
        heard, checked = listen(lo, lo + width, prefix, anchor, checked)
        proposed = _patch(gap, heard, text, offsets, onset, int(bool(shared)))
        if not proposed or (candidate and proposed != candidate):
            return text
        candidate = proposed
    return candidate or text

"""Check one ambiguous Mandarin token against two rates of the same audio."""
import math
import re
from typing import NamedTuple

if __package__:
    from .semantic import SPOKEN_FILLERS, _ANY_NUMERAL_RE, _NEGATION_RISK_RE
else:
    from semantic import SPOKEN_FILLERS, _ANY_NUMERAL_RE, _NEGATION_RISK_RE


_HAN = re.compile(r"[\u4e00-\u9fff]{1,4}")


class _Margins(NamedTuple):
    original_max: float
    probe_min: float
    total_min: float


# Margins compare the same two token logits. Never use a spelling or
# pronunciation match alone to construct a word the model didn't propose.
_LIMITS = {
    "insert": _Margins(0.5, 2.0, 4.0),
    "extend": _Margins(2.5, 1.5, 3.0),
    "infix": _Margins(0.5, 0.0, 0.5),
    "particle": _Margins(2.0, 0.0, 1.0),
    "substitute": _Margins(1.75, 0.5, 3.0),
    "retokenize": _Margins(4.0, 1.5, 5.0),
    "anchored": _Margins(2.0, 0.5, 3.0),
    "repeated": _Margins(1.5, 2.0, 5.0),
}
_MAX_GAP = max(limit.original_max for limit in _LIMITS.values())


def _same_syllable(a: str, b: str) -> bool:
    if a == b:
        return True
    # Older installations without the optional dictionary need an exact match.
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError:
        return False
    return lazy_pinyin(a, style=Style.TONE3) == lazy_pinyin(b, style=Style.TONE3)


def _unique(phrase: str, text: str) -> bool:
    pos = text.find(phrase)
    return pos >= 0 and pos == text.rfind(phrase)


def _repeated_onset(left, right, old, alt, draft):
    """Check a duplicated draft token and its surrounding syllables."""
    if (len(left) < 2 or len(right) < 4 or len(old) != 1 or len(alt) != 2
            or not alt.startswith(old) or alt[-1] in (old, right[0])
            or old == left[-1] or not _HAN.fullmatch(right[:4])):
        return False
    anchor = left[-1] + old + alt + right[0]
    if (not _unique(anchor, draft) or left[-1] + old + right[:2] in draft
            or left[-1] + alt + right[:2] in draft):
        return False
    k = draft.index(anchor)
    observed = draft[k - 1:k + len(anchor) + 3] if k else ""
    if not re.fullmatch(r"[一-鿿]{9}", observed):
        return False
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError:
        return False
    # Both adjacent characters already agree literally. Require the outer
    # syllable on the left and at least two of the next three to agree.
    expected = left[-2:] + old + alt + right[:4]
    a = lazy_pinyin(expected, style=Style.NORMAL)
    b = lazy_pinyin(observed, style=Style.NORMAL)
    return a[:6] == b[:6] and sum(x == y for x, y in zip(a[6:], b[6:])) >= 2


def _kind(
    old: str, other: str, gap: float, left: str, right: str, draft: str, next_word: str = "",
) -> str | None:
    if not 0 <= gap <= _MAX_GAP or len(left) < 2 or len(right) < 2:
        return None
    if not all(_HAN.fullmatch(s) for s in (other, left[-2:], right[:2])):
        return None
    if old == other or left.endswith(other) or right.startswith(other):
        return None

    if old in ("？", "！", "。") and other in ("啊", "哦"):
        # Require a unique match across the sentence boundary, including
        # four characters of the following phrase. Keep the punctuation.
        if len(right) < 4 or not _HAN.fullmatch(right[:4]) or left[-1] in SPOKEN_FILLERS:
            return None
        anchor = left[-1] + other + right[:4]
        if (gap <= _LIMITS["particle"].original_max and _unique(anchor, draft)
                and left[-1] + right[:4] not in draft):
            return "particle"
        return None

    if (not _HAN.fullmatch(old) or any(c in SPOKEN_FILLERS + "儿几第吗吧嘛呢呀" for c in old + other)
            or _ANY_NUMERAL_RE.search(old + other)
            or _NEGATION_RISK_RE.search(old) or _NEGATION_RISK_RE.search(other)):
        return None

    before = left[-2:] + old + right[:2]
    after = left[-2:] + other + right[:2]
    if len(other) == 1 and other not in old and gap <= _LIMITS["insert"].original_max:
        kind = "insert"
        after = left[-2:] + other + old + right[:2]
    elif len(other) == len(old) + 1 and other.endswith(old) and other[0] != left[-1]:
        if len(old) == 1:
            # A single retained character does not anchor the word alone.
            # Require a close second choice and one unambiguous draft match
            # that also covers three characters of the following phrase.
            if (gap > _LIMITS["insert"].original_max or len(right) < 3
                    or not _unique(left[-1] + other + right[:3], draft)
                    or left[-1] + old + right[:3] in draft):
                return None
        kind = "extend"
    elif (gap <= _LIMITS["repeated"].original_max
          and _repeated_onset(left, right, old, other, draft)):
        kind = "repeated"
    elif (len(other) == len(old) + 1 and other.startswith(old)
          and other[-1] not in (old[-1], right[0])
          and _unique(after, draft) and before not in draft):
        # A trailing syllable must also appear in the streaming draft
        # between matching words, before either acoustic check is run.
        kind = "extend"
    elif (gap <= _LIMITS["infix"].original_max and len(other) == len(old) + 2
          and other.startswith(old) and len(next_word) == 1 and right.startswith(next_word)
          and len(right) >= 3 and other[-2] not in (old[-1], other[-1], next_word)
          and _same_syllable(other[-1], next_word)):
        # Two original tokens become one. Retain the initial characters
        # and the final syllable (including tone) on either side of the gap.
        kind = "infix"
        before += right[2]
        after = left[-2:] + other + right[1:3]
    elif (len(old) == len(other) and len(left) >= 3 and len(right) >= 3
          and _unique(left[-3:] + other + right[:3], draft) and before not in draft
          and ((len(old) == 2 and gap <= 0.5 and old[0] != other[0] and old[1] != other[1]
                and _same_syllable(old[1], other[1]))
               or (len(old) == 1 and not _same_syllable(old, other)))):
        # Stronger anchors for a whole two-syllable near-tie or an
        # acoustically distinct single syllable, even with a very small gap.
        kind = "anchored"
    elif (len(old) == len(other) and sum(a != b for a, b in zip(old, other)) == 1
          and _unique(after, draft) and before not in draft):
        kind = "substitute"
    elif (len(old) >= 3 and len(other) == len(old) - 1 and old[:-2] == other[:-1]
          and old[-2] != other[-1] and len(right) >= 3
          and _unique(other + old[-1] + right[:3], draft) and old + right[:3] not in draft):
        # The next predicted token must carry over the entire untouched tail.
        kind = "retokenize"
        after = left[-2:] + other + old[-1] + right[:2]
    else:
        return None
    if kind in ("insert", "extend", "infix", "repeated") and _ANY_NUMERAL_RE.search(left[-1]):
        return None
    if (gap > _LIMITS[kind].original_max
            or _NEGATION_RISK_RE.findall(before) != _NEGATION_RISK_RE.findall(after)
            or _ANY_NUMERAL_RE.findall(before) != _ANY_NUMERAL_RE.findall(after)):
        return None
    return kind


def _words(s):
    return "".join(c.lower() for c in s if c.isalnum())


def _confirm(score, prefix, best, other, limits):
    following = None
    total = 0.0
    for ratio in (0.95, 1.08):
        chosen, next_id, margin = score(ratio, prefix, best, other)
        if not math.isfinite(margin) or margin < limits.probe_min:
            return None
        # A tie can pass only for a constrained completion. The other
        # probe must then supply the entire positive margin.
        if chosen != other and not (chosen == best and margin == 0):
            return None
        if following is not None and following != next_id:
            return None
        following = next_id
        total += margin
    return following if total >= limits.total_min else None


def confirm_one(
    tokenizer, tokens, start, draft, choices, score, *, local_score=None, supports_insertion=None,
):
    """Retain the original sequence on disagreement. Bound work to two probes."""
    for i in range(start + 1, len(tokens) - 1):
        best, other, gap = choices[i]
        # An earlier word extension was already checked against the draft.
        if tokens[i] != best or not 0 <= gap <= _MAX_GAP:
            continue
        old, alt = tokenizer.decode([best]), tokenizer.decode([other])
        next_word = tokenizer.decode([tokens[i + 1]])
        left = _words(tokenizer.decode(tokens[start:i]))
        right = _words(tokenizer.decode(tokens[i + 1:]))
        kind = _kind(old, alt, gap, left, right, draft, next_word)
        if kind is None:
            continue
        if kind in ("infix", "retokenize") and tokens[i + 1] != choices[i + 1][0]:
            continue
        if (kind == "insert" and supports_insertion is not None and alt + old not in draft
                and not supports_insertion(i, other, best)):
            return tokens
        # Only tightly anchored, multi-character alternatives have enough
        # context to use a crop. Keep the entire span for isolated syllables.
        localized = (kind == "repeated" or kind == "anchored" and len(alt) == 2
                     or kind == "extend" and len(old) == 1 and alt.endswith(old))
        probe = local_score if localized and local_score is not None else score
        following = _confirm(probe, tokens[:i], best, other, _LIMITS[kind])
        if following is None:
            return tokens

        if kind in ("insert", "particle"):
            if following != best:
                return tokens
            return tokens[:i] + [other] + tokens[i:]
        if kind == "infix":
            if i + 2 >= len(tokens) or following != tokens[i + 2]:
                return tokens
            return tokens[:i] + [other] + tokens[i + 2:]
        if kind == "retokenize":
            if not _HAN.fullmatch(next_word) or tokenizer.decode([following]) != old[-1] + next_word:
                return tokens
            return tokens[:i] + [other, following] + tokens[i + 2:]
        if following != tokens[i + 1]:
            # Keep the existing comma if both views predict the next
            # lexical token directly. Never skip a word in this check.
            skipped_comma = (
                kind == "anchored" and next_word in ("，", ",")
                and i + 2 < len(tokens) and following == tokens[i + 2]
                and _HAN.fullmatch(tokenizer.decode([following]))
            )
            added_punct = (
                (kind == "substitute" or kind == "anchored" and len(old) == 1
                 and gap <= _LIMITS["substitute"].original_max)
                and tokenizer.decode([following]) in ("，", "。")
            )
            if not (skipped_comma or added_punct):
                return tokens
        return tokens[:i] + [other] + tokens[i + 1:]
    return tokens

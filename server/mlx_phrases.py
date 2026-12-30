"""Local verification of compact phrases with conflicting token boundaries."""
import re
from typing import NamedTuple

if __package__:
    from .audio import SAMPLE_RATE
    from .mlx_window import letters, resample
    from .semantic import SPOKEN_FILLERS, _ANY_NUMERAL_RE, _MODIFIER_RISK, _NEGATION_RISK_RE
else:
    from audio import SAMPLE_RATE
    from mlx_window import letters, resample
    from semantic import SPOKEN_FILLERS, _ANY_NUMERAL_RE, _MODIFIER_RISK, _NEGATION_RISK_RE

_LETTER = re.compile(r"[一-鿿]")
_QUOTED = re.compile(r"“([一-鿿]{4,8})”(，|。|？|！)?")
_STOPS = ("，", "。", "！", "？")


class _Phrase(NamedTuple):
    start: int
    end: int
    old: str
    target: str  # closing punctuation for a quote, otherwise the proposed ending


def _quote(parts, choices, draft):
    """A quoted word fragmented into several uncertain single-character tokens."""
    for i, before in enumerate(parts[:-5]):
        if before != "“" or len(letters("".join(parts[:i]))) < 2:
            continue
        j = i + 1
        while j < len(parts) and _LETTER.fullmatch(parts[j]) and 0 <= choices[j][2] <= 3:
            j += 1
        if (not 4 <= j - i - 1 <= 7 or j >= len(parts)
                or not re.fullmatch("”[，。！？]?", parts[j])):
            continue
        old = "".join(parts[i + 1:j])
        if (old in draft or len(set(old)) < 4 or letters("".join(parts)).count(old) != 1 or _ANY_NUMERAL_RE.search(old)
                or _NEGATION_RISK_RE.search(old)):
            continue
        yield _Phrase(i, j + 1, old, parts[j])


def _read_quoted(w, tokens, choices, span):
    """Do not prompt the reader with the disputed word, including its spelling."""
    tk = w.tokenizer
    i, j, old, end = span
    prefix = tokens[max(0, i - 9):i]
    start = letters(tk.decode(tokens[:i - len(prefix)]))
    total = len(letters(tk.decode(tokens)))
    lo = round(len(start) * w.audio.size / max(1, total))
    if lo + 6 * SAMPLE_RATE > w.audio.size:
        return tokens
    rival = tk.decode([choices[i + 1][1]])
    if not _LETTER.fullmatch(rival) or rival == old[0]:
        return tokens
    check = ()
    for seconds in (5, 6):
        audio = resample(w.audio[lo:lo + seconds * SAMPLE_RATE], 1.1)
        _, check = w.read_until(
            audio, prefix, lambda s: s.endswith(end), check, limit=8, first_min=0.75,
        )
        if not check:
            return tokens
    candidate = tk.decode(list(check))
    match = _QUOTED.fullmatch(candidate)
    if not match or not candidate.endswith(end):
        return tokens
    word = match[1]
    if (not word.startswith(rival) or not len(old) <= len(word) <= len(old) + 1
            or len(set(word)) < 4 or _ANY_NUMERAL_RE.search(word)
            or _NEGATION_RISK_RE.search(word) or word in letters(w.context)):
        return tokens
    # A majority of positions must already have appeared among the original
    # top two, including both characters at the onset of the quote.
    support = [
        char in (tk.decode([best]), tk.decode([second]))
        for char, (best, second, _) in zip(word, choices[i + 1:j - 1])
    ]
    if not all(support[:2]) or sum(support) * 2 <= len(old):
        return tokens
    return tokens[:i] + list(check) + tokens[j:]


def _ending(parts, choices, draft, tokenizer):
    """Two tokenizations disagree on the end of a colloquial phrase."""
    for i in range(1, len(parts) - 4):
        if (not 0 <= choices[i][2] <= 0.5 or parts[i + 3] not in _STOPS
                or not all(_LETTER.fullmatch(p) for p in parts[i:i + 3])):
            continue
        old = "".join(parts[i:i + 3])
        other = tokenizer.decode([choices[i][1]])
        if len(other) != 2 or other != old[0] + old[2]:
            continue
        particle = tokenizer.decode([choices[i + 2][1]])
        if particle not in ("嘛", "吧", "啊", "呀") or not 0 <= choices[i + 2][2] <= 4:
            continue
        left, right = letters("".join(parts[:i]))[-3:], letters("".join(parts[i + 4:]))[:3]
        anchor = left + old[0]
        if (len(left) != 3 or len(right) != 3 or draft.count(anchor) != 1
                or letters("".join(parts)).count(left + old + right) != 1):
            continue
        at = draft.index(anchor) + len(left)
        alt = draft[at:at + 3]
        if (len(alt) != 3 or alt[-1] != particle or alt[1] in old
                or not _LETTER.fullmatch(alt[1]) or not draft.startswith(right, at + 3)
                or left + old in draft or alt in letters("".join(parts))
                or _ANY_NUMERAL_RE.search(old[1:] + alt[1:])
                or _NEGATION_RISK_RE.search(old + alt)):
            continue
        # As in full-word verification, nothing may change a spoken number
        # or a classifier. Only accept the conversational modifier 一点.
        if _ANY_NUMERAL_RE.search(old) and (alt[:2] != "一点" or _ANY_NUMERAL_RE.search(left[-1])):
            continue
        yield _Phrase(i, i + 3, old, alt)


def _read_ending(w, tokens, span):
    tk = w.tokenizer
    i, j, old, alt = span
    left = letters(tk.decode(tokens[:i]))
    right = letters(tk.decode(tokens[j + 1:]))[:3]
    separator = tk.decode([tokens[j]])
    if not left or len(right) != 3:
        return tokens
    prefix = tokens[max(0, i - 9):i]
    s = w.audio.size
    center = round((len(left) + len(old) / 2) * s / max(1, len(letters(tk.decode(tokens)))))
    lo = min(s - 6 * SAMPLE_RATE, max(0, center - 3 * SAMPLE_RATE))
    check = ()
    for rate in (0.95, 1.08):
        view = resample(w.audio[lo:lo + 6 * SAMPLE_RATE], rate)
        _, check = w.read_until(
            view, prefix, lambda x: right in letters(x), check,
            limit=6, first_min=2., rest_min=1.,
        )
        if not check or not tk.decode(list(check)).startswith(alt + separator + right):
            return tokens
    replacement = tk.encode(alt)
    if tk.decode(replacement) != alt or not replacement or tuple(replacement) != check[:len(replacement)]:
        return tokens
    return tokens[:i] + replacement + tokens[j:]


class _Syllable(NamedTuple):
    at: int
    insert: bool
    # Each view has a duration, stretch factor and minimum logit gap.
    probes: tuple[tuple[int, float, float], ...]
    successor_min: float


def _paired_term(parts, i, alt):
    """Require both parallel terms to have been heard together before."""
    join = parts[i + 1]
    peer = parts[i + 2]
    if (join not in ("和", "与", "或", "及") or not re.fullmatch("[一-鿿]{2,4}", peer)
            or not peer.endswith(alt[-1]) or peer == alt):
        return False
    previous = letters("".join(parts[:i]))
    return re.search(alt + join + "[一-鿿]{0,3}" + peer, previous) is not None


def _proposal(parts, i, alt, gap):
    old = parts[i]
    if (gap <= 1.5 and (
        (old in _STOPS and alt in ("啊", "哦"))
        or (old in ("啊", "哦") and alt in ("的", "了") and parts[i + 1] in ("。", "！", "？"))
    )):
        # A sentence particle must predict the original punctuation or
        # the original particle afterwards. No token may be discarded.
        return _Syllable(i, True, ((6, 0.95, 2.0), (6, 1.0, 0.5)), 1.0)
    if (len(alt) != len(old) + 1 or not 1 <= len(old) <= 4
            or not re.fullmatch("[一-鿿]+", alt)
            or not (alt.startswith(old) or alt.endswith(old))):
        return None
    extra = alt[-1] if alt.startswith(old) else alt[0]
    if (gap <= 0.5 and extra in ("的", "个") and re.fullmatch("[一-鿿]+", parts[i + 1])):
        # Two lengths of slowed audio for a weak unstressed syllable.
        return _Syllable(i, False, ((5, 1.15, 1.0), (7, 1.12, 2.0)), 2.0)
    if len(old) >= 2 and alt.startswith(old) and _paired_term(parts, i, alt):
        return _Syllable(i, False, ((6, 0.95, 2.0), (6, 1.08, 2.0)), 2.0)
    return None


def _syllables(parts, choices, tokenizer, draft="", context=""):
    """Consider one extra syllable already proposed by the first pass."""
    for i in range(1, len(parts) - 2):
        _, runner, gap = choices[i]
        if not 0 <= gap <= 3:
            continue
        old, alt = parts[i], tokenizer.decode([runner])
        candidate = _proposal(parts, i, alt, gap)
        if candidate is None:
            continue
        left = letters("".join(parts[:i]))
        right = letters("".join(parts[i + 1:]))
        if (len(left) < 2 or len(right) < 2 or not re.fullmatch("[一-鿿]+", left[-2:] + right[:2])
                or left[-1] in SPOKEN_FILLERS or right[0] in SPOKEN_FILLERS
                or _MODIFIER_RISK.search(alt) or _NEGATION_RISK_RE.search(old + alt)
                or _ANY_NUMERAL_RE.search(left[-1] + old + alt + right[0])):
            continue
        if old == "。" and left[-2:] + alt + right[:2] in draft:
            # Isolated draft fillers already have a check at finalization.
            continue
        prefix = candidate.insert or alt.endswith(old)
        extra = alt[0] if prefix else alt[-1]
        if extra in old or extra == (left[-1] if prefix else right[0]):
            continue
        before = left[-4:] + letters(old) + right[:4]
        after = left[-4:] + alt + (letters(old) if candidate.insert else "") + right[:4]
        if any(rule.findall(before) != rule.findall(after)
               for rule in (_NEGATION_RISK_RE, _ANY_NUMERAL_RE, _MODIFIER_RISK)):
            continue
        # Do not split a spelling supplied in the prompt.
        pos = min(4, len(left)) + (0 if prefix else len(old))
        if before[pos - 1:pos + 1] in context:
            continue
        yield candidate


class _Proposal(NamedTuple):
    at: int
    stop: int
    replacement: tuple[int, ...]
    probes: tuple[tuple[int, float, float], ...]
    successor_min: float


def _echoed_grade(parts, i, old, alt):
    """A repeated label after an explicit contrast between two grades."""
    if not re.fullmatch("[A-Z]", old) or alt != old * 2 or parts[i + 1] != "级":
        return False
    # Never infer a grade from the subject of the lecture. Both labels,
    # including the double letter, must be present in the same clause.
    lead = "".join(parts[:i]).replace(" ", "")
    return re.search(rf"(?<![A-Za-z0-9]){old}级[和与、]{alt}级的?[啊呢]?[，,]$", lead) is not None


def _expanded_head(old, alt, gap, left, right, draft):
    """An interior syllable before a homophonous ending, also heard by the draft."""
    if (gap > .5 or len(old) != 2 or len(alt) != 3 or alt[0] != old[0]
            or alt[-1] == old[-1] or len(set(alt)) != 3
            or len(right) < 2 or left[-2:] + old in draft):
        return False
    try:
        from pypinyin import lazy_pinyin
    except ImportError:
        return False
    if lazy_pinyin(old[-1]) != lazy_pinyin(alt[-1]):
        return False
    anchor = left[-2:] + old[0] + "[一-鿿]" + alt[-1] + "的?" + right[:2]
    return len(re.findall(anchor, draft)) == 1


def _linked_word(parts, i, choices, tokenizer, draft, left, right):
    """Check two near-ties that describe the same change of token boundary."""
    _, second, gap = choices[i]
    _, next_second, next_gap = choices[i + 1]
    if not 0 <= next_gap <= 2 or gap > 2:
        return None
    x, u = parts[i:i + 2]
    y, v = tokenizer.decode([second]), tokenizer.decode([next_second])
    if not all(re.fullmatch("[一-鿿]{1,5}", s) for s in (x, u, y, v)):
        return None
    lead = left[-3:]
    tail = right[len(u):len(u) + 3]
    if len(lead) < 3 or len(tail) < 2 or len(x) < 2:
        return None
    # The longer token and its shorter variant agree on the same suffix.
    if (y == x + v and len(v) == len(u) + 1 and v.startswith(u)
            and v[-1] not in (u[-1], tail[0]) and lead + y + tail in draft):
        return (second,)
    # The two rivals move one interior character across a token boundary.
    if (gap <= .5 and len(u) >= 2 and y.startswith(x) and len(y) == len(x) + 1
            and u[1:] == v and u[0] != y[-1] and x + u not in draft
            and draft.count(y[-1] + v + tail) == 1):
        return second, next_second
    return None


def _related(parts, choices, tokenizer, draft, context):
    for i in range(1, len(parts) - 2):
        _, runner, gap = choices[i]
        if not 0 <= gap <= 3.0:
            continue
        old, alt = parts[i], tokenizer.decode([runner])
        if old == alt or not old.isalnum() or not alt.isalnum():
            continue
        left = letters("".join(parts[:i]))
        right = letters("".join(parts[i + 1:]))
        if len(left) < 3 or len(right) < 2:
            continue
        stop = i + 1
        prediction = (runner,)
        if _echoed_grade(parts, i, old, alt):
            if not _LETTER.fullmatch(right[1]) or old + "级" in context.upper():
                continue
            probes = ((6, 1., 4.), (7, 1.12, 4.))
        elif gap > 2.5 or not re.fullmatch("[一-鿿]+", old + alt):
            continue
        elif _expanded_head(old, alt, gap, left, right, draft):
            probes = ((7, 1.2, 3.), (8, 1.08, 3.))
        elif (gap <= .5 and old == "的" and alt == "这个"
              and _LETTER.fullmatch(parts[i + 1]) and right[0] not in SPOKEN_FILLERS
              and left[-3:] + alt in draft and left[-3:] + old not in draft
              and left.count(alt + right[0]) == 1
              and re.search(alt + right[0] + "[一-鿿]{2,5}$", left)):
            # A repeated noun after its spoken identifier. The identifier
            # and the noun itself cannot change.
            probes = ((6, 1., 2.5), (7, 1.12, 2.5))
        else:
            prediction = _linked_word(parts, i, choices, tokenizer, draft, left, right)
            if not prediction:
                continue
            stop += 1
            probes = ((6, 1.08, 3.), (7, 1.12, 3.))

        a = letters("".join(parts[i:stop]))
        b = letters(tokenizer.decode(list(prediction)))
        tail = letters("".join(parts[stop:]))[:4]
        # A multi-token candidate may echo just one complete term from the
        # prompt, even when the adjacent word is not part of the prompt.
        pieces = (letters(tokenizer.decode([t])) for t in prediction)
        if context and any(len(term) >= 2 and term in context for term in pieces):
            continue
        if (not tail or not a or not b or a == b or "\ufffd" in tokenizer.decode(list(prediction))
                or a in context or b in context
                or any(p.search(a) or p.search(b) for p in (_NEGATION_RISK_RE, _MODIFIER_RISK, _ANY_NUMERAL_RE))):
            continue
        before = left[-4:] + a + tail
        after = left[-4:] + b + tail
        if any(p.findall(before) != p.findall(after)
               for p in (_NEGATION_RISK_RE, _MODIFIER_RISK, _ANY_NUMERAL_RE)):
            continue
        yield _Proposal(i, stop, prediction, probes, 2.)


def _verified(w, tokens, parts, choices, span):
    i, end, replacement, probes, successor_min = span
    if any(tokens[j] != choices[j][0] for j in range(i, max(i + 1, end) + 1)):
        return False
    check = replacement + (tokens[end],)
    expected = w.tokenizer.decode(list(check))
    if not expected or "\ufffd" in expected:
        return False
    prefix = tokens[max(0, i - 9):i]
    n = w.audio.size
    offset = len(letters("".join(parts[:i]))) + len(letters("".join(parts[i:max(end, i + 1)]))) / 2
    center = round(offset * n / max(1, len(letters("".join(parts)))))
    for seconds, ratio, minimum in probes:
        width = seconds * SAMPLE_RATE
        lo = min(n - width, max(0, center - width // 2))
        signal = w.audio[lo:lo + width]
        # The first proposed token is predicted from preceding context
        # alone. Every later token must be predicted by a causal prefix.
        _, heard = w.read_until(
            resample(signal, ratio) if ratio != 1 else signal, prefix,
            lambda s: s == expected, check, limit=len(check),
            first_min=minimum, rest_min=successor_min,
        )
        if heard != check:
            return False
    return True


def _read_syllable(w, tokens, choices, parts, draft):
    context = letters(w.context)
    regular = list(_syllables(parts, choices, w.tokenizer, draft, context))
    linked = list(_related(parts, choices, w.tokenizer, draft, context))
    if len(regular) > 1:
        return tokens
    checks = []
    if regular:
        i, insert, probes, minimum = regular[0]
        checks.append(_Proposal(i, i if insert else i + 1, (choices[i][1],), probes, minimum))
    if len(linked) == 1 and (not checks or abs(checks[0].at - linked[0].at) > 12):
        checks.append(linked[0])
    result = tokens
    for span in sorted(checks, key=lambda v: -v.at):
        if _verified(w, tokens, parts, choices, span):
            result = result[:span.at] + list(span.replacement) + result[span.stop:]
    return result


def verify_phrase(w, tokens, choices, draft):
    """Verify isolated acoustic conflicts without changing the main generation."""
    if w.audio.size <= 8 * SAMPLE_RATE or not draft or len(draft) > 512:
        return tokens
    if len(tokens) != len(choices):
        return tokens
    parts = [w.tokenizer.decode([t]) for t in tokens]
    quoted = list(_quote(parts, choices, draft))
    endings = list(_ending(parts, choices, draft, w.tokenizer))
    if not quoted and not endings:
        return _read_syllable(w, tokens, choices, parts, draft)
    if len(quoted) + len(endings) != 1:
        return tokens
    span = (quoted or endings)[0]
    if any(tokens[i] != choices[i][0] for i in range(span.start, span.end)):
        return tokens
    if quoted:
        return _read_quoted(w, tokens, choices, span)
    return _read_ending(w, tokens, span)

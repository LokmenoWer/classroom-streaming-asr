"""Align independent frame-level acoustic evidence with the primary transcript.

A blank in the frame trace is not a word. Keep only nonblank peaks at
their original times. Require matching text on both sides, and accept
no repair that could remove already transcribed syllables without
substantially stronger evidence for the entire replacement.
"""
import math
import re
from difflib import SequenceMatcher
from itertools import pairwise
from typing import NamedTuple

if __package__:
    from .acoustic_signal import audible_particle
    from .semantic import (normalize_words, normalize_words_with_offsets,
                           _ANY_NUMERAL_RE, _NEGATION_RISK_RE, _MODIFIER_RISK,
                           SPOKEN_FILLERS)
else:
    from acoustic_signal import audible_particle
    from semantic import (normalize_words, normalize_words_with_offsets,
                          _ANY_NUMERAL_RE, _NEGATION_RISK_RE, _MODIFIER_RISK,
                          SPOKEN_FILLERS)

_HAN = re.compile("[一-鿿]+")
_PROTECTED = (_ANY_NUMERAL_RE, _NEGATION_RISK_RE, _MODIFIER_RISK)


class Peak(NamedTuple):
    symbol: str
    frame: int
    logp: float
    margin: float


class Rival(NamedTuple):
    symbol: str
    frame: int
    margin: float  # unnormalized score for this syllable minus the blank score


class Reading(NamedTuple):
    frames: int
    peaks: tuple[Peak, ...]
    rivals: tuple[Rival, ...] = ()

    @property
    def words(self):
        return "".join(p.symbol for p in self.peaks)


class Gap(NamedTuple):
    first: int
    last: int
    start: int
    stop: int
    left: int
    right: int


def coverage(words: str, track: Reading):
    """Unaccounted speech inside two aligned spans of the same utterance."""
    peaks = track.peaks
    if not 8 <= len(peaks) <= 512 or not 8 <= len(words) <= 512:
        return
    other = track.words
    if len(other) != len(peaks) or other == words:
        return
    blocks = SequenceMatcher(None, words, other, autojunk=False).get_matching_blocks()
    for left, right in pairwise(blocks):
        a, b = left.a + left.size, right.a
        i, j = left.b + left.size, right.b
        if (min(left.size, right.size) < 1 or left.size + right.size < 10
                or not 0 <= b - a < j - i <= 6 or b - a > 1):
            continue
        x = words[a - min(5, left.size):b + min(5, right.size)]
        y = other[i - min(5, left.size):j + min(5, right.size)]
        if words.find(x) != words.rfind(x) or other.find(y) != other.rfind(y):
            continue
        # Distinct nonblank peaks must fit between both known flanks.
        stamps = [p.frame for p in peaks[i - 1:j + 1]]
        if not (0 <= stamps[0] < stamps[-1] < track.frames
                and all(1 <= b0 - a0 <= 14 for a0, b0 in pairwise(stamps))
                and stamps[-1] - stamps[0] >= (j - i + 1) * 1.5):
            continue
        yield Gap(a, b, i, j, left.size, right.size)


def _alternatives(tokenizer, tokens, choices, words):
    """Map a runner-up to a specific, still unchanged transcript position."""
    if len(tokens) != len(choices):
        return
    parts = [normalize_words(tokenizer.decode([token])) for token in tokens]
    raw = "".join(parts)
    if raw != words:
        return
    at = 0
    for part, token, (win, second, gap) in zip(parts, tokens, choices, strict=True):
        if win == token and 0 <= gap <= 5:
            alt = normalize_words(tokenizer.decode([second]))
            if alt and alt != part and _HAN.fullmatch(alt):
                yield at, len(part), alt, gap
        at += len(part)


def _support(words, i, j, extra, rivals):
    """Compare complete sequences. A different token boundary can preserve words."""
    target = words[:i] + extra + words[j:]
    winner = math.inf
    for k, n, rival, margin in rivals:
        if k <= i <= k + n and (
            target == words[:k] + rival + words[k + n:]
            or target == words[:k] + rival + words[k:]
        ):
            winner = min(winner, margin)
    return winner


def _strength(peaks):
    if not peaks or any(not math.isfinite(p.logp) or not math.isfinite(p.margin)
                        or p.logp > 0 or p.margin < 0 for p in peaks):
        return -math.inf, -math.inf
    return min(p.logp for p in peaks), min(p.margin for p in peaks)


def _coincident(track, u, v, alternate):
    """Check every peak on the same time axis, even for repeated phrases."""
    if alternate is None or not track.frames or not alternate.frames:
        return False
    source = track.peaks[u:v]
    scale = track.frames / alternate.frames
    other = alternate.peaks
    for p in range(1, len(other) - len(source)):
        clip = other[p:p + len(source)]
        if (other[p - 1].symbol != track.peaks[u - 1].symbol
                or abs(clip[0].frame * scale - source[0].frame) > 2):
            continue
        if (0 <= clip[0].frame <= clip[-1].frame < alternate.frames
                and all(a.symbol == b.symbol and abs(a.frame - b.frame * scale) <= 2
                for a, b in zip(source, clip, strict=True))
                and all(a.frame < b.frame for a, b in pairwise(clip))
                and _strength(clip)[0] >= -.60):
            return True
    return False


def _safe(a, b, left, right, context):
    if (not _HAN.fullmatch(a + b) or len(a) > 1 or not left or not right
            or not _HAN.fullmatch(left[-1] + right[0]) or b in context
            or (a and (left[-1] + a in context or a + right[0] in context))
            or left[-1] + a + right[0] in context
            or b[0] == left[-1] or b[-1] == right[0]):
        return False
    for rule in _PROTECTED:
        if (rule.search(a) or rule.search(b)
                or rule.findall(left + a + right) != rule.findall(left + b + right)):
            return False
    return True


def _particle(word):
    return len(word) == 1 and word in SPOKEN_FILLERS


class _Evidence(NamedTuple):
    word: str
    logp: float                  # Least confident peak of the proposed phrase.
    separation: float            # Smallest gap to the runner-up on those frames.
    penalty: float               # Qwen penalty for the entire change, or infinity.
    in_draft: bool

    def insertion(self, before, after, coincident):
        if (_ANY_NUMERAL_RE.search(before[-1] + after[0])
                or any(c in "吗呀吧嘛呢儿第几" for c in self.word)):
            return False
        if self.penalty <= 5 and self.logp >= -.35:
            if self.separation >= 1:
                return True
            if self.separation >= .9 and _particle(self.word) and coincident():
                return True
        if self.in_draft and self.logp >= -.16 and self.separation >= 1.8:
            return True
        return (_particle(self.word) and self.in_draft and before[-2:] == after[:2]
                and self.logp >= -.4 and coincident())

    def replacement(self, span, rivals, coincident, check, center):
        if len(self.word) >= 3:
            return (max(span.left, span.right) >= 10 and self.logp >= -.05
                    and self.separation >= 3 and coincident())
        # A near-tie can split a token differently. Require both the entire
        # alternate token and a unique match to the streaming draft.
        if (self.in_draft and self.logp >= -.4 and self.separation >= 1
                and any(k == span.first and n >= 2 and alt == self.word and gap <= .5
                        for k, n, alt, gap in rivals)):
            return True
        if check is None:
            return False
        # Verify the word *and* its successor in two local views of the audio.
        if (self.penalty <= .5 and self.logp >= -.35 and self.separation >= 1
                or (self.penalty <= 5 or self.in_draft) and self.logp >= -.2 and self.separation >= 2
                or min(span.left, span.right) >= 6 and self.logp >= -.06
                and self.separation >= 3 and coincident()):
            return check(span.first, span.last, self.word, center)
        return False


def _admit(words, track, span, draft, rivals, context, confirm, check):
    i, j, u, v = span.first, span.last, span.start, span.stop
    old, extra = words[i:j], track.words[u:v]
    before, after = words[max(0, i - 5):i], words[j:j + 5]
    if not _safe(old, extra, before, after, context):
        return False
    local = track.peaks[u:v]
    logp, margin = _strength(local)
    if logp < -.75 or margin < .30:
        return False

    if old and _ANY_NUMERAL_RE.search(before[-1] + after[0]):
        # A classifier or unit can change the meaning of a quantity.
        # Require reliable anchors for the proposed syllables,
        # with a spare 60 ms frame on either side of the expansion.
        left, right = track.peaks[u - 1], track.peaks[v]
        flank_prob, flank_margin = _strength((left, right))
        if (flank_prob < -.75 or flank_margin < .30 or local[0].frame - left.frame < 2
                or right.frame - local[-1].frame < 2):
            return False

    def coincident():
        return _coincident(track, u, v, confirm())

    if min(span.left, span.right) >= 3:
        anchor = before[-2:] + extra + after[:2]
        found = draft.find(anchor)
        heard = (found >= 0 and found == draft.rfind(anchor)
                 and before[-2:] + old + after[:2] not in draft)
        ev = _Evidence(extra, logp, margin, _support(words, i, j, extra, rivals), heard)
        if not old:
            return ev.insertion(before, after, coincident)
        # Frame shift of the installed model is 60 ms.
        center = (local[0].frame + local[-1].frame) * .06 / 2
        if ev.replacement(span, rivals, coincident, check, center):
            return True
    # Recover a phrase in place of a duplicated token only when we can keep
    # the next occurrence and both frame-level readings agree on the time.
    return (old == after[0] and 3 <= len(extra) <= 6 and span.right >= 6 and margin >= .5
            and len(set(extra)) >= 3 and not _ANY_NUMERAL_RE.search(before[-1])
            and any(k == i and n == 1 and g <= .25 and alt == extra[-1] for k, n, alt, g in rivals)
            and coincident())


def _repeated_terms(words):
    """For a repeated four-character prefix, recall a prior two-character ending."""
    history = {}
    for i in range(10, len(words)):
        history.setdefault(words[i - 10:i - 6], set()).add(words[i - 6:i - 4])
        head = words[i - 4:i]
        for extra in history.get(head, ()):
            if len(set(head + extra)) >= 5:
                yield i, extra


def may_need_confirmation(words, track, draft, *, opening):
    """A scheduling hint only. The completed text is checked from scratch."""
    if opening:
        spoken = track.words
        # At the second occurrence of a term, one weak peak can obscure
        # its ending. The earlier draft can already tell us to start work.
        for i, extra in _repeated_terms(spoken):
            if (extra != spoken[i:i + 2] and spoken[i - 2:i] + extra in draft
                    and any(p.logp < -.8 for p in track.peaks[i - 4:i + 2])):
                return True
    for span in coverage(words, track):
        onset = track.peaks[span.start]
        if span.stop - span.start > 1 or (_particle(onset.symbol) and onset.logp >= -.4):
            return True
    return False


def _patch(text, words, positions, span, extra):
    """Use original string offsets throughout. Preserve all punctuation."""
    i, j = span.first, span.last
    if i < j:
        a, b = positions[i], positions[j - 1] + 1
        return ((a, b), extra) if text[a:b] == words[i:j] else None
    a, b = positions[i - 1] + 1, positions[i]
    separator = text[a:b]
    if separator not in ("", "，", ",", "。", "！", "？"):
        return None
    if separator and not _particle(extra):
        return None
    return (a, b), extra + separator


def _endings(text, words, positions, missing, confirm):
    """The MLX runner-up and an earlier phrase must agree before we read again."""
    alternate = confirm() if missing else None
    if alternate is None:
        return
    for span in coverage(words, alternate):
        if span.first != span.last or span.left < 4 or span.stop - span.start != 2:
            continue
        i = span.first
        extra = alternate.words[span.start:span.stop]
        if ((i, extra) not in missing
                or _strength(alternate.peaks[span.start:span.stop])[0] < -.7):
            continue
        loc = positions[i - 1] + 1
        if text[loc:positions[i]] in ("", "，", ","):
            yield (loc, loc), extra


def _clause_candidate(text, words, positions, track, span, protected):
    """An unaccounted word immediately after a clause break."""
    i, j, u, v = span.first, span.last, span.start, span.stop
    size = (v - u) - (j - i)
    if (span.left < 4 or size not in (1, 2)
            or text[positions[i - 1] + 1:positions[i]] not in ("，", ",", "。")):
        return None
    # A single uncertain syllable can obscure the right anchor. Never
    # change it. Require it verbatim in the second frame-level alignment.
    if j > i and (size == 1 or span.right < 3 or track.peaks[v - 1].margin >= .5):
        return None
    before, after = words[i - 4:i], words[i:i + 4]
    extra = track.words[u:u + size]
    if (len(set(extra)) != size or not _safe("", extra, before, after, protected)
            or _ANY_NUMERAL_RE.search(before[-1] + after[0])):
        return None
    prob, margin = _strength(track.peaks[u:u + size])
    if size == 1 and (prob < -.25 or margin < 1.3 or extra in "吗呀吧嘛呢儿第几" + SPOKEN_FILLERS):
        return None
    if prob < -.7 or margin < .1:
        return None
    return span, extra


def _separate_token(tokenizer, word, suffix):
    # Do not create a longer word or a name by joining an isolated syllable.
    ids = tokenizer.encode(word + suffix)
    return (bool(ids) and tokenizer.decode(ids[:1]) == word
            and ids[1:] == tokenizer.encode(suffix))


def _clause_patch(text, words, positions, track, spans, protected, confirm, listen, tokenizer):
    candidates = [p for span in spans
                  if (p := _clause_candidate(text, words, positions, track, span, protected))]
    if len(candidates) != 1:
        return None
    first, word = candidates[0]
    i, u = first.first, first.start
    if len(word) == 1:
        if any(p.search(words[i - 1:i + 1]) for p in _PROTECTED):
            return None
        if not _separate_token(tokenizer, word, text[positions[i]:positions[i] + 12]):
            return None
    alternate = confirm()
    if not _coincident(track, u, u + len(word), alternate):
        return None
    for gap in coverage(words, alternate):
        if (gap.first != i or gap.last != i or gap.left < 4
                or alternate.words[gap.start:gap.stop] != word):
            continue
        # Use only the time boundaries of the central word. The checking
        # decoder gets no draft, expected word, prefix or course prompt.
        view, slot = (track, first) if first.first == first.last else (alternate, gap)
        frames = view.peaks[slot.start - 1:slot.stop + 1]
        start = (frames[0].frame + frames[1].frame) / (2 * view.frames)
        end = (frames[-2].frame + frames[-1].frame) / (2 * view.frames)
        if listen(start, end, words[i - 3:i], word, words[i]):
            return text[:positions[i]] + word + text[positions[i]:]
    return None


def _apply(text, patches):
    if not patches or len(patches) > 2:
        return text
    order = sorted(patches)
    if len(order) == 2:
        # Two different particles can bracket the same intact clause.
        particles = [part.rstrip("，,。！？") for part in patches.values()]
        isolated = particles[0] != particles[1] and all(map(_particle, particles))
        between = normalize_words(text[order[0][1]:order[1][0]])
        if len(between) < (4 if isolated else 12):
            return text
    for a, b in reversed(order):
        text = text[:a] + patches[a, b] + text[b:]
    return text


def _weak_syllables(words, track, rivals, context):
    """Join a complete runner-up insertion with a close call against CTC blank.

    The word must fall between two *unchanged* syllables inside a longer
    matching passage. A blank never becomes part of the greedy transcript.
    """
    if not rivals or not track.rivals or not 10 <= len(track.peaks) <= 512 or not track.frames:
        return
    spoken = track.words
    for block in SequenceMatcher(None, words, spoken, autojunk=False).get_matching_blocks():
        if block.size < 10:
            continue
        for j in range(2, block.size - 1):
            i, k = block.a + j, block.b + j
            x, y = track.peaks[k - 1:k + 1]
            if not (3 <= y.frame - x.frame <= 16 and _strength((x, y))[0] >= -1):
                continue
            nearby = [p for p in track.rivals
                      if x.frame < p.frame < y.frame and -1.5 <= p.margin <= 0]
            if len({q.symbol for q in nearby}) != 1:
                continue
            p = max(nearby, key=lambda q: q.margin)
            left, right = words[i - 2:i], words[i:i + 2]
            # A pause needs room for a distinct voiced event, well clear
            # of both anchors. Its waveform must still be checked below.
            pause = _particle(p.symbol)
            if pause and not (
                y.frame - x.frame >= 8
                and x.frame + 2 <= p.frame <= y.frame - 2
            ):
                continue
            if (len(p.symbol) != 1 or p.symbol in "吗呀吧嘛呢儿第几"
                    or not _HAN.fullmatch(left + right) or not _safe("", p.symbol, left, right, context)
                    or _ANY_NUMERAL_RE.search(left[-1] + right[0])
                    or _support(words, i, i, p.symbol, rivals) > (5 if pause else 3)):
                continue
            key = words[i - min(j, 4):i + min(4, block.size - j)]
            if words.find(key) == words.rfind(key) and spoken.find(key) == spoken.rfind(key):
                yield i, (x, p, y)


def _same_syllable(anchors, frames, other):
    if not other or not other.frames:
        return False
    first, candidate, last = anchors
    ratio = other.frames / frames

    def same(a, b):
        return a.symbol == b.symbol and abs(a.frame * ratio - b.frame) <= 2

    for i, x in enumerate(other.peaks[:-1]):
        if not same(first, x):
            continue
        y = other.peaks[i + 1]
        if same(last, y):
            return any(x.frame < p.frame < y.frame and -1.5 <= p.margin <= 0
                       and same(candidate, p) for p in other.rivals)
        if i + 2 < len(other.peaks) and same(candidate, y):
            z = other.peaks[i + 2]
            return x.frame < y.frame < z.frame and same(last, z)
    return False


def fill_gaps(text, track, draft, tokenizer, tokens, choices, context="", *,
              confirm=None, check=None, listen=None, signal=None):
    """Apply disjoint repairs. Request a second acoustic timeline only on demand."""
    if track is None or not draft or max(len(text), len(draft)) > 512:
        return text
    words, positions = normalize_words_with_offsets(text)
    spans = list(coverage(words, track))
    repeated = list(_repeated_terms(words)) if confirm else []
    if not spans and not repeated:
        return text
    rivals = list(_alternatives(tokenizer, tokens, choices, words))
    source, protected = normalize_words(draft), normalize_words(context)
    recheck = confirm or (lambda: None)
    patches = {}
    for span in spans:
        word = track.words[span.start:span.stop]
        patch = _patch(text, words, positions, span, word)
        if not patch or not _admit(words, track, span, source, rivals, protected, recheck, check):
            continue
        if (signal is not None and span.first == span.last and _particle(word)
                and not audible_particle(signal, *track.peaks[span.start - 1:span.stop + 1])):
            continue
        location, replacement = patch
        patches[location] = replacement
    missing = {(i, extra) for i, extra in repeated
               if _safe("", extra, words[i - 4:i], words[i:i + 4], protected)
               and _support(words, i, i, extra, rivals) <= 3}
    for location, extra in _endings(text, words, positions, missing, recheck):
        if location in patches and patches[location] != extra:
            return text
        patches[location] = extra
    if not patches and listen and confirm:
        return _clause_patch(text, words, positions, track, spans, protected,
                             confirm, listen, tokenizer) or text
    return _apply(text, patches)

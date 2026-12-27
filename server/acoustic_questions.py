"""Recover an interrogative ending only when independently heard as a question.

A clipped recording can turn an assertion into a question. Require the
same ending with its following clause audible and repeat the test after
muting or removing the proposed sounds. Never change the next clause.
"""
import re
from itertools import pairwise

if __package__:
    from .acoustic_particles import _tag
    from .acoustic_timeline import _PROTECTED, _strength, _alternatives
    from .audio import SAMPLE_RATE
    from .mlx_crops import _altered, _sample, read_clips
    from .mlx_window import letters
    from .semantic import normalize_words
else:
    from acoustic_particles import _tag
    from acoustic_timeline import _PROTECTED, _strength, _alternatives
    from audio import SAMPLE_RATE
    from mlx_crops import _altered, _sample, read_clips
    from mlx_window import letters
    from semantic import normalize_words


_ISOLATED = re.compile(r"(?<=[。！？])([一-鿿]{2,3}?)(了吗？|[，？])(?=[一-鿿]{2})")


def _evidence(track, left, verb, right):
    """Two anchors per flank and an acoustic break before the short question."""
    if not track or track.frames <= 0 or len(track.peaks) > 512:
        return
    phrase = left + verb + "没有" + right
    i = track.words.find(phrase)
    if i < 0 or i != track.words.rfind(phrase):
        return
    peaks = track.peaks[i:i + len(phrase)]
    a, b = _strength(peaks[-4:])
    if (peaks[0].frame < 0 or peaks[-1].frame >= track.frames
            or not 8 <= peaks[2].frame - peaks[1].frame
            or not 1 <= peaks[1].frame - peaks[0].frame <= 8
            or not all(1 <= y.frame - x.frame <= 7 for x, y in pairwise(peaks[2:]))
            or _strength(peaks[:3])[0] < -.8 or _strength(peaks)[0] < -1.6
            or a < -.8 or b < .25):
        return
    return peaks


def _agrees(track, first, left, right, other):
    if not other or not other.frames:
        return False
    # The middle of a contracted result complement can be ambiguous.
    # Align the first verb, both final syllables and every outer anchor.
    key = "没有" + right
    i = other.words.find(key)
    width = len(first) - 4
    if i < width or i != other.words.rfind(key):
        return False
    second = _evidence(other, left, other.words[i - width + 2:i], right)
    if not second or second[2].symbol != first[2].symbol:
        return False
    scale = other.frames / track.frames
    return all(abs(p.frame * scale - q.frame) <= 2
               for p, q in zip(first, second, strict=True))


def _proposals(text, track, rivals, context):
    for match in _ISOLATED.finditer(text):
        start, end = match.span()
        verb, ending = match.groups()
        left, right = text[start - 3:start - 1], text[end:end + 2]
        if (len(left) != 2 or not re.fullmatch("[一-鿿]{2}", left)
                or text.count(left + text[start - 1:end] + right) != 1
                or verb in context or any(rule.search(verb) for rule in _PROTECTED)):
            continue
        question = ending == "了吗？"
        # A bare predicate is especially risky. Retain it verbatim. Only
        # investigate a contraction at the last syllable of its complement.
        if question:
            if len(verb) != 2:
                continue
            pos = len(normalize_words(text[:start])) + 1
            stems = [verb[0] + alt for i, n, alt, gap in rivals if i == pos and n == 1
                     and len(alt) == 2 and alt[0] == verb[-1] and 0 <= gap <= .5]
            if len(stems) != 1:
                continue
            phrase = heard = stems[0]
        elif len(verb) == 3 and verb[-1] not in "了过着的呢吗呀吧啊":
            phrase, heard = verb, verb[:2]
        else:
            continue
        if (phrase in context or any(rule.search(phrase) for rule in _PROTECTED)
                or any(c in "没不无未" for c in right[:1])):
            continue
        peaks = _evidence(track, left, heard, right)
        if peaks and _tag(phrase[0]) == _tag(phrase[:2]) == b"v":
            yield start, end, left, phrase, right, peaks, question


def _views(signal, lo, hi):
    import numpy as np

    # Include the disputed onset in the negative control. The second
    # pair of observations keeps the next .84 and 1.56 seconds of speech.
    muted, cut, overlap = _altered(signal, lo, hi)
    count = round(SAMPLE_RATE * 4.8)
    grid = np.arange(count) - count
    for i, (seconds, rate, pad) in enumerate((
            (0., 1.08, .125), (0., 1.2, .15), (.84, 1., 0.), (1.56, 1.1, 0.))):
        stop = hi + round(SAMPLE_RATE * seconds)
        points = stop + (grid + SAMPLE_RATE * pad) / rate
        yield _sample(signal[:stop], points)
        trim = hi - lo + overlap if i % 2 else 0
        negative = cut if i % 2 else muted
        yield _sample(negative[:stop - trim], points - trim)


def _confirmed(lines, phrase, right, question):
    if len(lines) != 8:
        return False
    complete, masked = lines[::2], lines[1::2]
    target = phrase + "没有？"
    if (not all(v.endswith(target) for v in complete[:2])
            or any("没" in letters(v)[-3:] for v in masked[:2])
            or any(phrase + "没" in letters(v) or "没" + right in letters(v)
                   or "没有" + right in letters(v) for v in masked)):
        return False
    with_next = sum(target + right in line for line in complete[2:])
    if question:
        return with_next >= 1
    # For a missing question mark, both untrimmed readings must contain
    # it. The same bare question must survive removal of the final sounds.
    return with_next == 2 and any(phrase + "？" + right in v for v in masked[2:])


def restore_question(window, text, tokens, choices, track, confirm):
    if (not track or not confirm or "没有" not in track.words or len(text) > 512
            or not _ISOLATED.search(text) or len(tokens) != len(choices)):
        return text
    rivals = list(_alternatives(window.tokenizer, tokens, choices, normalize_words(text)))
    spans = list(_proposals(text, track, rivals, normalize_words(window.context)))
    if len(spans) != 1:
        return text
    start, end, left, phrase, right, peaks, explicit = spans[0]
    raw = window.tokenizer.decode(tokens)
    if raw.count(text[start - 3:end + 2]) != 1 or not _agrees(track, peaks, left, right, confirm()):
        return text
    half_step = SAMPLE_RATE * 3 // 100
    before, first, last, following = peaks[-5:-1]
    lo = (before.frame + first.frame) * half_step
    hi = (last.frame + following.frame + 2) * half_step
    if (not 4 * SAMPLE_RATE < lo < hi < len(window.audio) - 1.56 * SAMPLE_RATE
            or not .2 * SAMPLE_RATE <= hi - lo <= .7 * SAMPLE_RATE):
        return text
    lines = read_clips(window, list(_views(window.audio, lo, hi)), 16, punctuated=True)
    if not _confirmed(lines, phrase, right, explicit):
        return text
    return text[:start] + phrase + "没有？" + text[end:]

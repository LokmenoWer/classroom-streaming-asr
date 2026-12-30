"""Read contested words from the waveform without suggesting either spelling.

Only consider unchanged alternatives from the initial causal pass. Require
unambiguous left and right anchors on a second time axis and reject words that
can be predicted when the speaker's contribution at that time is removed.
"""
from itertools import pairwise
from typing import NamedTuple

if __package__:
    from .acoustic_pauses import restore_collision
    from .acoustic_signal import _audible, _brief_vowel, _changing_spectrum, syllable_interval
    from .acoustic_particles import spell_particles
    from .acoustic_asides import restore_aside
    from .acoustic_timeline import _particle, _weak_syllables, _same_syllable
    from .acoustic_timeline import _alternatives, _strength, _coincident, _PROTECTED, _HAN
    from .audio import SAMPLE_RATE
    from .mlx_crops import _altered, _pairs, _views, read_clips
    from .semantic import normalize_words, normalize_words_with_offsets
else:
    from acoustic_pauses import restore_collision
    from acoustic_signal import _audible, _brief_vowel, _changing_spectrum, syllable_interval
    from acoustic_particles import spell_particles
    from acoustic_asides import restore_aside
    from acoustic_timeline import _particle, _weak_syllables, _same_syllable
    from acoustic_timeline import _alternatives, _strength, _coincident, _PROTECTED, _HAN
    from audio import SAMPLE_RATE
    from mlx_crops import _altered, _pairs, _views, read_clips
    from semantic import normalize_words, normalize_words_with_offsets


class _Word(NamedTuple):
    at: int                   # normalized text offset
    start: int                # index of first acoustic peak
    stop: int                 # exclusive
    candidate: str


def _paired_choices(rivals):
    """A two-character word may use one or two vocabulary entries."""
    single = {i: alt for i, n, alt, _ in rivals if n == len(alt) == 1}
    for i, n, alt, gap in rivals:
        if gap <= 2 and n == len(alt):
            if n == 2:
                yield i, alt, gap
            if n == 1 and i + 1 in single:
                yield i, alt + single[i + 1], gap


def _safe(before, old, target, after, context):
    if (len(before) != 2 or len(after) != 2 or not _HAN.fullmatch(before + old + target + after)
            or target in context or old == target or target[0] == before[-1] or target[1] == after[0]):
        return False
    return all(not p.search(old) and not p.search(target)
               and p.findall(before + old + after) == p.findall(before + target + after)
               for p in _PROTECTED)


def _propose(words, offsets, rivals, draft, track, context):
    other = track.words
    for i, candidate, gap in _paired_choices(rivals):
        if i < 2 or i + 4 > len(words) or offsets[i + 1] != offsets[i] + 1:
            continue
        left, old, right = words[i - 2:i], words[i:i + 2], words[i + 2:i + 4]
        key = left + candidate + right
        if (not _safe(left, old, candidate, right, context)
                or other.find(key) < 0 or other.find(key) != other.rfind(key)
                or left + old + right in draft or left + old + right in other
                or words.find(left + old + right) != words.rfind(left + old + right)):
            continue
        u = other.index(key) + 2
        prob, margin = _strength(track.peaks[u:u + 2])
        head = _Word(i, u, u + 2, candidate)
        if all(a != b for a, b in zip(old, candidate)) and prob >= -.35 and margin >= 1:
            yield head, None
        # An uncertain continuation after a stable intervening word can
        # corrupt both of its neighbors. The intervening word is immutable.
        if (gap > 1 or old[0] != candidate[0] or right not in draft or i + 8 > len(words)
                or prob < -1.6 or margin < .5 or offsets[i + 5] != offsets[i + 4] + 1
                or _strength(track.peaks[u + 2:u + 4])[0] < -.1):
            continue
        tail = words[i + 6:i + 8]
        for at, n, rival, d in rivals:
            if (at != i + 4 or n != 2 or d > 1 or len(rival) != n
                    or not other.startswith(rival[0], u + 4)):
                continue
            for v in (u + 5, u + 6):
                if other.startswith(tail, v):
                    yield head, _Word(at, u + 4, v, rival)


def _bounds(track, word, signal):
    peaks = track.peaks[word.start - 1:word.stop + 1]
    if (not track.frames or len(peaks) != word.stop - word.start + 2
            or not all(1 <= end.frame - start.frame <= 14
                       for start, end in pairwise(peaks))):
        return None
    scale = signal.size / (2 * track.frames)
    a = round(scale * (peaks[0].frame + peaks[1].frame))
    b = round(scale * (peaks[-2].frame + peaks[-1].frame))
    if (0 < a < b < signal.size and .1 * SAMPLE_RATE <= b - a <= SAMPLE_RATE
            and _audible(signal, a, b) and _changing_spectrum(signal[a:b])):
        return a, b
    return None


def _negative(signal, span, center):
    lo, hi = span
    muted, cut, overlap = _altered(signal, lo, hi)
    if center < lo:
        shift = 0
    elif center > hi:
        shift = hi - lo + overlap
    else:
        shift = (hi - lo + overlap) / 2
    yield from (next(_views(muted, center)), list(_views(cut, center - shift))[1])


def _hear(window, track, head, tail):
    signal = window.audio
    a = _bounds(track, head, signal)
    b = _bounds(track, tail, signal) if tail else a
    if not a or not b or b[1] - a[0] > 1.6 * SAMPLE_RATE:
        return [], [], []
    center = (a[0] + b[1]) // 2
    clips = list(_views(signal, center))
    if tail:
        clips.extend(_negative(signal, a, center))
        clips.extend(_negative(signal, b, center))
    else:
        muted, cut, overlap = _altered(signal, *a)
        shift = (a[1] - a[0] + overlap) / 2
        zeros, short = _views(muted, center), _views(cut, center - shift)
        clips.extend(z if i % 2 == 0 else c for i, (z, c) in enumerate(zip(zeros, short)))
    # A linked pair still needs both disputed words, the bridge and
    # both anchors. A single word can use a shorter view. Keep the
    # sentence onset at a clip edge, including on the excision controls.
    limit = 16
    if not tail:
        if min(center, signal.size - center) < 2 * SAMPLE_RATE:
            width = SAMPLE_RATE * 16 // 5
            clips = ([x[:width] for x in clips] if center < 2 * SAMPLE_RATE
                     else [x[-width:] for x in clips])
            limit = 14
        else:
            trim = SAMPLE_RATE * 18 // 25
            clips = [x[trim:-trim] for x in clips]
            limit = 12
    lines = read_clips(window, clips, limit)
    return lines[:4], lines[4:6] if tail else lines[4:], lines[6:]


def _between(line, before, after):
    i = line.find(before)
    if i < 0 or i != line.rfind(before) or not line.startswith(after, i + 4):
        return ""
    return line[i + 2:i + 4]


def _resolve(window, words, draft, track, confirm, head, tail, context):
    i, u, v, proposed = head
    prefix, bridge = words[i - 2:i], words[i + 2:i + 4]
    key = prefix + proposed + bridge
    second = confirm()
    if second is None or second.words.count(key) != 1:
        return ""
    if tail:
        # Compare the stable bridge and the onset, allowing the last
        # syllable to be missing on one timeline.
        if not _coincident(track, v, v + 2, second):
            return ""
        if not second.words.startswith(key + tail.candidate[0], second.words.index(key)):
            return ""
    elif not _coincident(track, u, v, second):
        return ""
    heard, masked, suffix_masked = _hear(window, track, head, tail)
    if len(heard) != 4 or any(proposed in line for line in masked):
        return ""
    if tail is None:
        return proposed if all(line.count(key) == 1 for line in heard) else ""

    right, old = words[i + 6:i + 8], words[i + 4:i + 6]
    votes = {_between(line, bridge, right) for line in heard}
    if len(votes) != 1 or not (ending := votes.pop()):
        return ""
    if (not _safe(bridge, old, ending, right, context) or bridge + old + right in draft
            or any(ending in line for line in suffix_masked)
            or sum((key + ending + right) in line for line in heard) < 3):
        return ""
    try:
        from pypinyin import lazy_pinyin
    except ImportError:
        return ""
    if lazy_pinyin(ending[0]) != lazy_pinyin(tail.candidate[0]):
        return ""
    return proposed + ending


def _restore_syllable(window, text, words, offsets, rivals, track, confirm, context):
    """A disputed syllable must vanish at the target position on ablation.

    Test positions with both flanks. Other occurrences of the character
    elsewhere in the same phrase need not disappear.
    """
    offers = list(_weak_syllables(words, track, rivals, context))
    if len(offers) != 1:
        return text
    i, anchors = offers[0]
    x, p, y = anchors
    pause = _particle(p.symbol)
    separator = text[offsets[i - 1] + 1:offsets[i]]
    if offsets[i] != offsets[i - 1] + 1 and not (pause and separator in ("，", ",", "。", "？", "！")):
        return text
    if not _same_syllable(anchors, track.frames, confirm()):
        return text
    a, b = syllable_interval(x, p, p, y)
    signal = window.audio
    if not (0 < a < b < signal.size):
        return text
    audible = _brief_vowel(signal[a:b]) if pause else _audible(signal, a, b)
    if not audible:
        return text
    lines = read_clips(window, list(_pairs(signal, a, b)), 14)
    full, masked = lines[::2], lines[1::2]
    near = words[i - 1] + p.symbol + words[i]
    phrase = words[i - 2:i] + p.symbol + words[i:i + 2]
    old = words[i - 1:i + 1]
    if (len(lines) != 8 or any(near in s for s in masked)
            or sum(near in s for s in full) < (4 if pause else 3)
            or sum(phrase in s for s in full) < (3 if pause else 1)
            or sum(old in s for s in masked) < (4 if pause else 2)):
        return text
    insert = p.symbol + ("，" if separator else "")
    return text[:offsets[i]] + insert + text[offsets[i]:]


def resolve_dispute(window, text, track, draft, tokens, choices, confirm):
    if (track is None or not confirm or not draft or len(text) > 512 or len(track.peaks) > 512
            or not 8 * SAMPLE_RATE < window.audio.size <= 30 * SAMPLE_RATE):
        return text
    words, offsets = normalize_words_with_offsets(text)
    rivals = list(_alternatives(window.tokenizer, tokens, choices, words))
    context = normalize_words(window.context)
    jobs = list(_propose(words, offsets, rivals, draft, track, context))
    if not jobs:
        result = _restore_syllable(window, text, words, offsets, rivals, track, confirm, context)
        if result == text:
            result = restore_collision(window, text, words, offsets, rivals, draft, track, confirm, context)
        if result == text:
            result = restore_aside(window, text, words, offsets, tokens, track, confirm, context)
        if result == text:
            return spell_particles(text, words, offsets, rivals, draft, track, context)
        return result
    if len(jobs) != 1:
        return text
    head, tail = jobs[0]
    phrase = _resolve(window, words, draft, track, confirm, head, tail, context)
    if phrase:
        if tail:
            at = offsets[tail.at]
            text = text[:at] + phrase[2:] + text[at + 2:]
        at = offsets[head.at]
        return text[:at] + phrase[:2] + text[at + 2:]
    return text

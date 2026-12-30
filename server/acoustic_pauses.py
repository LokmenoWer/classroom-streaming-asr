"""A brief filler and its neighbor can compete for one streaming output.

No history is carried between windows. Require repeated, aligned examples
of the same sound, two independent frame readings and two draft anchors
on *each* side of the collision. Never drop the displaced syllable.
"""
from collections import Counter
from itertools import pairwise

if __package__:
    from .acoustic_timeline import _HAN, _strength, _safe, _same_syllable, _support
    from .audio import SAMPLE_RATE
    from .acoustic_signal import _brief_vowel, syllable_interval
    from .mlx_crops import _pairs, read_clips
else:
    from acoustic_timeline import _HAN, _strength, _safe, _same_syllable, _support
    from audio import SAMPLE_RATE
    from acoustic_signal import _brief_vowel, syllable_interval
    from mlx_crops import _pairs, read_clips


_VOWELS = ("啊", "呃", "嗯")


def _repetitions(words, track, spoken):
    counts = Counter()
    for i, p in enumerate(track.peaks):
        if (p.symbol in _VOWELS and -.6 <= p.logp <= 0 and p.margin >= .5
                and (i and spoken[i - 1:i + 1] in words
                     or i + 1 < len(spoken) and spoken[i:i + 2] in words)):
            counts[p.symbol] += 1
    return counts


def _collisions(words, draft, track, context):
    if not track.frames or not any(r.symbol in _VOWELS for r in track.rivals):
        return
    spoken = track.words
    counts = _repetitions(words, track, spoken)
    if not any(n >= 3 for n in counts.values()):
        return
    for j in range(2, len(spoken) - 2):
        x, y = track.peaks[j - 1:j + 1]
        if not 4 <= y.frame - x.frame <= 12:
            continue
        possible = [r for r in track.rivals if x.frame < r.frame < y.frame]
        if len(possible) != 1:
            continue
        p, = possible
        if (not -1.5 <= p.margin <= 0 or counts[p.symbol] < 3
                or not x.frame + 2 <= p.frame <= y.frame - 2):
            continue
        span = track.peaks[j - 2:j + 3]
        key = spoken[j - 2:j + 3]
        i = words.find(key)
        if (not _HAN.fullmatch(key) or p.symbol in key or i < 0 or i != words.rfind(key)
                or spoken.find(key) != spoken.rfind(key) or not _safe("", p.symbol, key[:2], key[2:], context)
                or _strength(span)[0] < -.75 or span[0].frame < 0 or span[-1].frame >= track.frames
                or not all(1 <= b.frame - a.frame <= 12 for a, b in pairwise(span))):
            continue
        # The draft substituted a filler for the next syllable. Agreement
        # elsewhere in the lecture, or a draft already reading both, cannot
        # justify the insertion here.
        displaced = key[:2] + p.symbol + key[3:]
        k = draft.find(displaced)
        if (k < 0 or k != draft.rfind(displaced) or key in draft
                or key[:2] + p.symbol + key[2:] in draft):
            continue
        yield i + 2, (x, p, y)


def restore_collision(window, text, words, offsets, rivals, draft, track, confirm, context):
    offers = list(_collisions(words, draft, track, context))
    if len(offers) != 1:
        return text
    i, (x, p, y) = offers[0]
    pos = offsets[i - 1] + 1
    separator = text[pos:offsets[i]]
    if (separator not in ("", "、", "，", ",") or text[pos - 2:pos] != words[i - 2:i]
            or text[offsets[i]:offsets[i] + 3] != words[i:i + 3]):
        return text
    a, b = syllable_interval(x, p, p, y)
    signal = window.audio
    if not 0 < a < b < signal.size or not _same_syllable((x, p, y), track.frames, confirm()):
        return text
    if b - a < SAMPLE_RATE // 5:
        # Too little space for a full pause. Demand a direct Qwen alternative
        # at this exact position as well as a strong periodic vowel.
        if (_support(words, i, i, p.symbol, rivals) > 4 or p.margin < -.5
                or not _brief_vowel(signal[a:b], compact=True)):
            return text
    else:
        if not _brief_vowel(signal[a:b]):
            return text
        lines = read_clips(window, list(_pairs(signal, a, b)), 14)
        key = words[i - 2:i + 2]
        phrase = key[:2] + p.symbol + key[2:]
        if (len(lines) != 8 or sum(phrase in v for v in lines[::2]) < 2
                or any(key not in v or phrase in v for v in lines[1::2])):
            return text
    return text[:pos] + p.symbol + text[pos:]

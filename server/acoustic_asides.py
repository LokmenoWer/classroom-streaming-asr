"""Recover a complete spoken interjection before an existing sentence break.

Require two aligned acoustic readings and causal predictions of the entire
word, punctuation and right context. Both controls must skip directly to
the right context. This path only inserts, never replaces a transcript word.
"""
import math

if __package__:
    from .acoustic_particles import _tag
    from .acoustic_signal import _audible, _changing_spectrum, syllable_interval
    from .acoustic_timeline import coverage, _coincident, _strength, _HAN
    from .audio import SAMPLE_RATE
    from .mlx_crops import _altered
    from .mlx_vocab import top_two
    from .mlx_window import resample
    from .semantic import _ANY_NUMERAL_RE, _NEGATION_RISK_RE, _MODIFIER_RISK
else:
    from acoustic_particles import _tag
    from acoustic_signal import _audible, _changing_spectrum, syllable_interval
    from acoustic_timeline import coverage, _coincident, _strength, _HAN
    from audio import SAMPLE_RATE
    from mlx_crops import _altered
    from mlx_vocab import top_two
    from mlx_window import resample
    from semantic import _ANY_NUMERAL_RE, _NEGATION_RISK_RE, _MODIFIER_RISK


def _standalone(word):
    """Require one lexical entry, never an isolated negation or quantity."""
    if (not 3 <= len(word) <= 6 or not _HAN.fullmatch(word)
            or _ANY_NUMERAL_RE.search(word) or _MODIFIER_RISK.search(word)):
        return False
    tag = _tag(word)
    risk = _NEGATION_RISK_RE.findall(word)
    if risk:
        # Some four-character adjectives contain a lexicalized initial 不.
        # Never extend that exception to predicates or multi-word phrases.
        return (len(word) == 4 and word.startswith("不") and risk == ["不"]
                and tag == b"a" and _tag(word[1:]) != b"v")
    return tag in (b"i", b"a", b"e", b"l", b"z")


def _proposals(text, words, positions, track, context):
    for span in coverage(words, track):
        u, v = span.start, span.stop
        if v - u < 3 or span.left < 2 or span.right < 4:
            continue
        i, j = span.first, span.last
        # One reduced sentence particle can be absent on both timelines.
        # Leave it in place and always append before the existing period.
        at = positions[j] - 1
        if ((i != j and words[i:j] not in "的了呀啊呢吧嘛啦")
                or text[positions[j - 1] + 1:at + 1] not in ("。", "！")
                or not _HAN.fullmatch(words[i - 2:i] + words[j:j + 3])):
            continue
        word = track.words[u:v]
        if (word in words or word in context or word[-1] == words[j]
                or not _standalone(word)):
            continue
        peaks = track.peaks[u - 1:v + 1]
        prob, margin = _strength(peaks[1:-1])
        if prob < -.6 or margin < .25 or peaks[-1].frame - peaks[-2].frame < 3:
            continue
        lo, hi = syllable_interval(peaks[0], peaks[1], peaks[-2], peaks[-1])
        if .3 * SAMPLE_RATE <= hi - lo <= 1.5 * SAMPLE_RATE:
            yield span, word, at, lo, hi


def _predicts(window, signal, prefix, check, word, *, removed):
    """Each causal row sees only the preceding tokens. A mismatch rejects the block."""
    mx = window.mx
    inputs = window.prepare(signal, prefix + check[:-1])
    scores = window.logits(inputs, window.new_cache(), len(check))
    best, _, margin = top_two(mx, scores)
    penalty = scores[0, check[0]] - scores[0, word]
    mx.eval(best, margin, penalty)
    gaps = margin.tolist()
    if (best.tolist() != check or any(not math.isfinite(g) or g < .5 for g in gaps)
            or gaps[0] < (2 if removed else 1)):
        return False
    return not removed or (math.isfinite(penalty.item()) and penalty.item() >= 10)


def _verify(window, at, text, token, lo, hi):
    tk = window.tokenizer
    right = tk.encode(text[at + 1:])[:3]
    if len(right) < 2 or not tk.decode(right[:1]).isalnum() or token in right:
        return False
    prefix = window.header + tk.encode((text[:at] + "，")[-24:])
    expected = [token] + tk.encode(text[at]) + right
    signal = window.audio
    radius = 4 * SAMPLE_RATE
    if (not radius <= lo < hi <= len(signal) - radius
            or not _audible(signal, lo, hi) or not _changing_spectrum(signal[lo:hi])):
        return False
    clip = signal[lo - radius:hi + radius]
    if not _predicts(window, clip, prefix, expected, token, removed=False):
        return False
    if not _predicts(window, resample(clip, 1.12), prefix, expected, token, removed=False):
        return False
    mute, cut, _ = _altered(clip, radius, len(clip) - radius)
    return (_predicts(window, mute, prefix, right, token, removed=True)
            and _predicts(window, resample(cut, 1.12), prefix, right, token, removed=True))


def restore_aside(window, text, words, offsets, tokens, track, confirm, context):
    if "。" not in text and "！" not in text:
        return text
    proposals = list(_proposals(text, words, offsets, track, context))
    if len(proposals) != 1:
        return text
    span, word, at, lo, hi = proposals[0]
    tk = window.tokenizer
    ids = tk.encode(word)
    if len(ids) != 1 or tk.decode(ids) != word or tk.decode(tokens) != text:
        return text
    second = confirm()
    if (not _coincident(track, span.start, span.stop, second)
            or not any(g.first == span.first and g.last == span.last and g.right >= 4
                       and second.words[g.start:g.stop] == word for g in coverage(words, second))
            or not _verify(window, at, text, ids[0], lo, hi)):
        return text
    return text[:at] + "，" + word + text[at:]

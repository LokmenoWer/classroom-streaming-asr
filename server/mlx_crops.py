"""Short independent reads of disputed speech on the MLX worker.

Every row has its own waveform, audio features and decoder state. Batching is
limited to equal lengths within a single encoder attention window. No draft,
suspected word, class prompt or previous decoder state conditions these reads.
"""
if __package__:
    from .acoustic_signal import _audible, _changing_spectrum
    from .audio import SAMPLE_RATE
    from .mlx_features import log_mel_spectrogram, encode_frames
    from .mlx_window import letters
else:
    from acoustic_signal import _audible, _changing_spectrum
    from audio import SAMPLE_RATE
    from mlx_features import log_mel_spectrogram, encode_frames
    from mlx_window import letters

_RATES = (1.0, 1.08, 1.16, 1.2)


def _features(window, clips):
    """Share kernel dispatches, keeping both audio and attention batch axes intact."""
    import mlx.nn as nn

    mx, enc = window.mx, window.encoder
    mel = mx.stack([log_mel_spectrogram(v) for v in clips])
    frames = mel.shape[2]
    if not 0 < frames <= enc.config.n_window_infer:
        raise ValueError("Expected one short attention window per clip")
    x = encode_frames(enc, mel)
    for layer in enc.layers:
        x = layer(x)
    return enc.proj2(nn.gelu(enc.proj1(enc.ln_post(x))))


def read_clips(window, clips, limit, *, punctuated=False):
    """Decode a small batch greedily, stopping each row at its own end token."""
    size = len(clips)
    if (not 1 <= size <= 8 or not 1 <= limit <= 16
            or len({len(c) for c in clips}) != 1):
        raise ValueError("Invalid clip batch")
    features = _features(window, clips)
    inputs = window.condition(features, window.header, context=None)
    state = window.new_cache()
    tokens = [[] for _ in clips]
    done = [False] * size
    for _ in range(limit):
        hidden = window.hidden(inputs, state, 1)[:, 0, :]
        # No draft proposals. The unused penalty channel gets placeholders.
        best, _, _, _ = window.ranker.rank(window.mx, hidden, [0] * size)
        for i, token in enumerate(best):
            if token in window.eos:
                done[i] = True
            if not done[i]:
                tokens[i].append(token)
        if all(done):
            break
        inputs = window.decoder.embed_tokens(window.mx.array(best)[:, None])
    lines = [window.tokenizer.decode(ids) for ids in tokens]
    return lines if punctuated else [letters(line) for line in lines]


def _altered(signal, lo, hi):
    """Negative controls with a short fade. Never alter the original audio."""
    import numpy as np

    width = min(SAMPLE_RATE // 100, lo, len(signal) - hi)
    fade = np.linspace(0., 1., width, dtype=signal.dtype)
    muted = signal.copy()
    muted[lo:lo + width] *= 1 - fade
    muted[lo + width:hi - width] = 0
    muted[hi - width:hi] *= fade
    overlap = signal[lo - width:lo] * (1 - fade) + signal[hi:hi + width] * fade
    cut = np.concatenate((signal[:lo - width], overlap, signal[hi + width:]))
    return muted, cut, width


def _sample(signal, points):
    import numpy as np

    base = max(0, int(points[0]))
    span = signal[base:int(points[-1]) + 2]
    return np.interp(points - base, np.arange(len(span)), span, left=0., right=0.).astype("f")


def _pairs(signal, lo, hi):
    """Four tempo views, each paired with muted or excised speech at that time."""
    import numpy as np

    muted, cut, overlap = _altered(signal, lo, hi)
    n = round(1.92 * SAMPLE_RATE)
    samples = np.arange(n) - n / 2
    for i, (rate, shift) in enumerate(zip(_RATES, (-.06, .09, -.03, .03), strict=True)):
        points = (lo + hi) / 2 + shift * SAMPLE_RATE + samples / rate
        yield _sample(signal, points)
        if i % 2:
            yield _sample(cut, points - (hi - lo + overlap) / 2)
        else:
            yield _sample(muted, points)


def confirm_clause(window, start, end, left, word, right, *, rival=False):
    """Only consider an insertion heard with its neighbors and lost on ablation."""
    signal = window.audio
    lo, hi = round(start * signal.size), round(end * signal.size)
    if not (0 < lo < hi < signal.size and .1 * SAMPLE_RATE <= hi - lo <= SAMPLE_RATE):
        return False
    if (not _audible(signal, lo, hi)
            or (len(word) > 1 and not _changing_spectrum(signal[lo:hi]))):
        return False
    lines = read_clips(window, list(_pairs(signal, lo, hi)), 10)
    if any(word in s for s in lines[1::2]):
        return False
    key = left[-2:] + word
    votes = lines[::2]
    # A whole missing token at the exact break can itself be the original
    # decoder's alternative. In this case demand a longer matched passage.
    if rival and len(word) == 2 and any(left + word + right in s for s in votes):
        return True
    return (sum(key in s for s in votes) >= 3
            and any(key + right in s for s in votes))


def _views(signal, center):
    """Four seconds at each rate. Shift near an edge to avoid padding the word."""
    import numpy as np

    n = 4 * SAMPLE_RATE
    time = np.arange(n) - n / 2
    for rate in _RATES:
        points = center + time / rate
        points -= min(0., points[0])
        points -= max(0., points[-1] - signal.size + 1)
        yield _sample(signal, points)


def _anchored(lines, left, right):
    """Use anchors only after decoding. A split vote never changes the spelling."""
    import re

    check = re.compile(re.escape(left) + "([一-鿿]{2})" + re.escape(right))
    votes = []
    for line in lines:
        matches = check.findall(line)
        if len(matches) > 1:
            return ""
        votes.extend(matches)
    return votes[0] if len(votes) >= 3 and len(set(votes)) == 1 else ""


def read_between(window, left, right, fraction):
    center = fraction * window.audio.size
    clips = list(_views(window.audio, center))
    return _anchored(read_clips(window, clips, 12), left, right)

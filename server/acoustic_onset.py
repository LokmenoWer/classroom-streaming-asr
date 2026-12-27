"""Check a clipped Mandarin yes/no question without crossing a segment boundary."""
from itertools import pairwise

if __package__:
    from .acoustic_timeline import _strength, _HAN, _PROTECTED
    from .audio import SAMPLE_RATE
    from .mlx_window import letters
    from .mlx_crops import _sample, read_clips
else:
    from acoustic_timeline import _strength, _HAN, _PROTECTED
    from audio import SAMPLE_RATE
    from mlx_window import letters
    from mlx_crops import _sample, read_clips


def _friction(signal):
    """Look for sustained high-frequency friction followed by a voiced onset."""
    import numpy as np

    width = SAMPLE_RATE // 100
    x = signal[:14 * width]
    if len(x) != 14 * width or not np.isfinite(x).all():
        return False
    frames = x.astype(np.float64).reshape(14, width)
    frames -= frames.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(frames * np.hanning(width))) ** 2
    # Compare 2–6 kHz with 100–800 Hz, excluding DC.
    low = power[:, 1:8].sum(axis=1)
    high = power[:, 20:60].sum(axis=1)
    energy = np.mean(frames * frames, axis=1)
    return (np.min(energy[:4]) > 1e-6
            and np.count_nonzero(high[:5] > low[:5]) >= 3
            and np.all(low[8:] > 10 * high[8:])
            and energy[8:].mean() > 4 * energy[:4].mean())


def _views(signal):
    """Alternate muting and excising the first 80 ms. Keep the original PCM intact."""
    import numpy as np

    width = SAMPLE_RATE * 8 // 100
    ramp = SAMPLE_RATE // 200
    muted = signal[:4 * SAMPLE_RATE].copy()
    muted[:width] = 0.
    muted[width:width + ramp] *= np.linspace(0., 1., ramp)
    grid = np.arange(round(2.88 * SAMPLE_RATE))
    for i, (delay, rate) in enumerate(((.145, 1.), (.302, 1.09), (.066, .95), (.21, 1.21))):
        points = (grid - round(delay * SAMPLE_RATE)) / rate
        yield _sample(signal, points)
        yield _sample(muted[width:] if i % 2 else muted, points)


def restore_onset(window, text, tokens, choices, draft, track):
    """Only accept an original X不X alternative. Never synthesize the negative."""
    old = text[:5]
    if (track is None or not draft or not text.startswith("不") or not 6 <= len(text) <= 512
            or not _HAN.fullmatch(old) or not draft.startswith(old) or not track.words.startswith(old)):
        return text
    first = old[1]
    context = letters(window.context or "")
    head = first + old
    if not choices or len(tokens) != len(choices):
        return text
    # A repair near the far end must not shift the address of the first
    # decision. Recheck the complete local span against the original decode.
    best, rival, margin = choices[0]
    decode = window.tokenizer.decode
    if (tokens[0] != best or not 0 <= margin <= 5
            or decode([best]) != old[:2] or decode([rival]) != head[:3]
            or not decode(tokens[:5]).startswith(old)
            or any(p.search(old[1:]) or p.findall(old) != p.findall(head) for p in _PROTECTED)
            or head[:3] in context or old[:2] in context):
        return text
    peaks = track.peaks[:5]
    if (peaks[0].frame != 0 or not -2 <= peaks[0].logp <= -.5
            or _strength(peaks)[0] < -2
            or _strength(peaks[1:])[0] < -.5 or peaks[-1].frame >= track.frames
            or not all(1 <= b.frame - a.frame <= 6 for a, b in pairwise(peaks))
            or not _friction(window.audio)):
        return text

    # Require a sibilant from the competing token. The waveform alone
    # cannot distinguish it from a rustle at the microphone.
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError:
        return text
    if lazy_pinyin(first, style=Style.INITIALS) not in (["s"], ["sh"], ["x"]):
        return text
    lines = read_clips(window, list(_views(window.audio)), 9, punctuated=True)
    if len(lines) != 8:
        return text
    for full, masked in zip(lines[::2], lines[1::2]):
        if (not full.startswith(head) or "？" not in full[len(head):len(head) + 3]
                or not masked.startswith(old) or head in masked):
            return text
    return first + text

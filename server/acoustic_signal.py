"""Waveform checks at 16 kHz. Never manufacture speech from a blank frame."""
import numpy as np

if __package__:
    from .audio import SAMPLE_RATE
else:
    from audio import SAMPLE_RATE


def syllable_interval(left, first, last, right):
    """Return sample bounds between aligned neighbors on the primary clock.

    The installed encoder emits a peak every 60 ms. Acoustic centers
    typically lag these indices by one hop. Split the distance on each
    side after accounting for this offset.
    """
    half = SAMPLE_RATE * 3 // 100
    return (left.frame + first.frame + 2) * half, (last.frame + right.frame + 2) * half


def audible_particle(signal, left, peak, right):
    """Veto a direct particle insertion on missing, tonal or noise-only audio."""
    lo, hi = syllable_interval(left, peak, peak, right)
    if not (0 <= lo < hi <= signal.size and left.frame < peak.frame < right.frame):
        return False
    samples = signal[lo:hi]
    if not np.isfinite(samples).all():
        return False
    # A quiet filler can be far below the adjacent syllable. Check
    # the middle half, so a loud neighbor cannot mask a dropout.
    width = SAMPLE_RATE // 50
    frames = np.lib.stride_tricks.sliding_window_view(samples, width)[::width // 2]
    edge = len(frames) // 4
    core = frames[edge:len(frames) - edge].astype(np.float64)
    core -= core.mean(axis=1, keepdims=True)
    if np.min(core.std(axis=1)) <= .0001:
        return False
    # Ignore DC and hum below 100 Hz. White noise occupies a much
    # wider set of bins than a vowel, even at the same volume.
    power = np.abs(np.fft.rfft(core * np.hanning(width)))[:, 2:] ** 2
    geometric = np.exp(np.log(power + 1e-15).mean(axis=1))
    flatness = geometric / np.maximum(1e-12, power.mean(axis=1))
    return bool(np.median(flatness) < .35 and _changing_spectrum(samples, minimum=2.))


def _audible(signal, lo, hi):
    """Reject proposals supported only by a pause and the neighboring words."""
    block = SAMPLE_RATE // 50  # 20 ms

    def energy(samples):
        x = samples[:len(samples) // block * block].reshape(-1, block)
        return np.std(x, axis=1)

    context = 4 * SAMPLE_RATE // 5
    nearby = energy(signal[max(0, lo - context):hi + context])
    floor = max(.0002, np.percentile(nearby, 85) / 12)
    return np.mean(energy(signal[lo:hi]) > floor) >= .4


def _changing_spectrum(samples, *, minimum=3.2):
    """Reject stationary sounds between two anchors, even if they are loud.

    Compare short-time energy in broad speech bands, excluding both edges
    where adjacent words can change the spectrum. This is a veto only.
    """
    block = SAMPLE_RATE // 50
    if len(samples) < block:
        return False
    # A steady tone between two short FFT bins can appear to move as its
    # phase changes. Check the whole clip for a single narrow spectral peak.
    energy = np.abs(np.fft.rfft((samples - samples.mean()) * np.hanning(len(samples)))) ** 2
    peak = int(energy.argmax())
    if energy[max(0, peak - 2):peak + 3].sum() >= .99 * energy.sum():
        return False
    frames = np.lib.stride_tricks.sliding_window_view(samples, block)[::block // 2]
    edge = len(frames) // 6
    frames = frames - frames.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(frames * np.hanning(block))) ** 2
    # 50 Hz bins, 100 Hz through 5.3 kHz at the fixed 16 kHz sample rate.
    bands = np.add.reduceat(power, [2, 5, 10, 17, 26, 42, 71, 106], axis=1)[:, :-1]
    floor = np.maximum(1e-10, bands.mean(axis=0) * .01)
    db = 10 * np.log10(np.maximum(bands, floor))
    return np.std(db[edge:len(db) - edge], axis=0).mean() >= minimum


def _brief_vowel(audio, *, compact=False):
    """Require a moving speech spectrum and a short periodic component.

    A quiet hesitation can be much weaker than the following syllables.
    Test its own 40 ms frames so a loud neighbor cannot mask it twice.
    """
    width = SAMPLE_RATE // 25
    lengths = (3, 5) if compact else (5, 12)
    if (not lengths[0] * width <= len(audio) <= lengths[1] * width
            or not np.isfinite(audio).all()
            or not _changing_spectrum(audio, minimum=2.5 if compact else 3.2)):
        return False
    frames = np.lib.stride_tricks.sliding_window_view(audio, width)[::width // 4]
    frames = frames.astype(np.float64)
    frames -= frames.mean(axis=1, keepdims=True)
    energy = np.mean(frames * frames, axis=1)
    if not compact and energy.max() < 4 * max(1e-7, np.percentile(energy, 20)):
        return False
    # Normalize each autocorrelation by the power in its overlapping
    # samples. Scale-invariant, with a floor on very quiet inputs.
    lags = np.arange(SAMPLE_RATE // 400, SAMPLE_RATE // 75)
    spectrum = np.fft.rfft(frames, 2 * width)
    corr = np.fft.irfft(np.abs(spectrum) ** 2, 2 * width)[:, lags]
    prefix = np.pad(np.cumsum(frames ** 2, axis=1), ((0, 0), (1, 0)))
    power = prefix[:, width - lags] + prefix[:, -1:] - prefix[:, lags]
    scores = 2 * corr / np.maximum(power, 1e-8)
    pitch = lags[scores.argmax(axis=1)]
    voiced = (scores.max(axis=1) >= .45) & (energy >= 1e-6)
    # Three overlapping windows cover 60 ms. One isolated periodic
    # interval is easily borrowed from the onset of the next syllable.
    runs = [i for i in range(len(pitch) - 2)
            if voiced[i:i + 3].all() and np.ptp(pitch[i:i + 3]) <= .1 * pitch[i]]
    if compact:
        return bool(len(runs) >= 2 and scores.max() >= .6 and voiced.sum() >= 4)
    return bool(runs and runs[-1] - runs[0] >= 6)

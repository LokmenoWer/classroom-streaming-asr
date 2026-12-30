"""Batched spectral analysis for the pinned 16 kHz Qwen MLX frontend."""

from functools import lru_cache

import numpy as np

_WIDTH = 400
_HOP = 160
_BATCH = 256


@lru_cache(maxsize=1)
def _window():
    # Drop the repeated endpoint to make the Hann window periodic.
    return np.hanning(_WIDTH + 1)[:-1].astype(np.float32)


def _power(signal):
    """Center the frames and omit the final STFT column before projection."""
    padded = np.pad(signal, _WIDTH // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, _WIDTH)[::_HOP][:-1]
    energy = np.empty((_WIDTH // 2 + 1, len(frames)), dtype=np.float32)
    # Strides share the original samples. Only materialize a small batch
    # for the FFT, with the same complex64 rounding as the scalar frontend.
    for at in range(0, len(frames), _BATCH):
        block = frames[at:at + _BATCH] * _window()
        spectrum = np.fft.rfft(block).astype(np.complex64)
        energy[:, at:at + len(block)] = (np.abs(spectrum) ** 2).T
    return energy


@lru_cache(maxsize=1)
def _filters(factory):
    """Keep only frequencies covered by each small group of adjacent bands."""
    weights = factory()
    groups = []
    for start in range(0, len(weights), 4):
        rows = weights[start:start + 4]
        columns = np.flatnonzero(np.any(rows, axis=0))
        if not len(columns):
            continue
        # Keep the original reduction order and four-bin alignment.
        bins = slice(columns[0] // 4 * 4, (columns[-1] // 4 + 1) * 4)
        groups.append((slice(start, start + len(rows)), bins, rows[:, bins].copy()))
    return len(weights), groups


def _project(power, factory):
    count, groups = _filters(factory)
    out = np.zeros((count, power.shape[1]), dtype=np.float32)
    for rows, bins, coeff in groups:
        np.matmul(coeff, power[bins], out=out[rows])
    return out


def log_mel_spectrogram(signal):
    import mlx.core as mx
    from qwen3_asr_mlx import audio

    if (not isinstance(signal, np.ndarray) or signal.ndim != 1
            or signal.dtype != np.float32 or signal.size < _HOP
            or getattr(audio, "N_FFT", None) != _WIDTH
            or getattr(audio, "HOP_LENGTH", None) != _HOP
            or not callable(getattr(audio, "_get_mel_filterbank", None))):
        return audio.log_mel_spectrogram(signal)
    values = _project(_power(signal), audio._get_mel_filterbank)
    np.maximum(values, 1e-10, out=values)
    np.log10(values, out=values)
    # The dynamic range depends on the loudest frame in this entire clip.
    np.maximum(values, values.max() - 8., out=values)
    values += 4
    values *= .25
    return mx.array(values)


def encode_frames(enc, mel):
    """Run the convolutional stem on one or more clips of equal duration."""
    import mlx.core as mx
    import mlx.nn as nn

    batch, bands, frames = mel.shape
    # The normal model accepts a single recording and folds chunks into its
    # batch axis. Here restore the clip axis before any attention can run.
    width = enc.chunk_size
    pad = -frames % width
    if pad:
        mel = mx.pad(mel, ((0, 0), (0, 0), (0, pad)))
    chunks = (frames + pad) // width
    x = mel.reshape(batch, bands, chunks, width).swapaxes(1, 2)
    x = x.reshape(batch * chunks, bands, width, 1)
    for conv in (enc.conv2d1, enc.conv2d2, enc.conv2d3):
        x = nn.gelu(conv(x))
    n, freq, steps, channels = x.shape
    x = enc.conv_out(x.transpose(0, 2, 3, 1).reshape(n, steps, channels * freq))
    keep = (chunks - 1) * steps + enc._conv_output_length(width - pad)
    x = x + enc.positional_embedding(steps)[None]
    x = x.reshape(batch, chunks * steps, -1)[:, :keep]
    return x

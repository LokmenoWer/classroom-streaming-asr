"""Opportunistic live prefill for complete 8-second Qwen audio blocks.

A single slot on the existing MLX worker. The slot cannot publish words,
move a cut, modify the recording, or advance a session's audio cursor.
"""
import hashlib
import logging
import time
from copy import copy
from typing import NamedTuple

if __package__:
    from .audio import SAMPLE_RATE, pcm_float
    from .mlx_features import log_mel_spectrogram, encode_frames
    from .mlx_window import AudioWindow, _cache_prefix
else:
    from audio import SAMPLE_RATE, pcm_float
    from mlx_features import log_mel_spectrogram, encode_frames
    from mlx_window import AudioWindow, _cache_prefix

_BLOCK = 800  # One 8-second encoder attention block, in mel frames.
_TOKENS = 104  # Eight convolution chunks of 13 rows.
# Use the smallest projection that takes the full prompt's reduction path.
_ROWS = 129
# The first offer precedes the usual minimum cut by one second. Both
# offers include real samples beyond the last centered STFT frame.
_FIRST = 9 * SAMPLE_RATE
_SECOND = 16 * SAMPLE_RATE + SAMPLE_RATE // 5


class _Slot(NamedTuple):
    length: int
    digest: bytes
    requested: float
    mel: object
    head: object
    source: object
    state: object

    def matches(self, pcm):
        ttl = 12 if self.length == 2 * _FIRST else 10
        return (self.length <= len(pcm) <= 40 * SAMPLE_RATE
                and time.monotonic() - self.requested <= ttl
                and hashlib.sha256(memoryview(pcm)[:self.length]).digest() == self.digest)


def _extend(enc, head, mel):
    """Encode remaining blocks, retaining their original attention layout."""
    import mlx.core as mx
    import mlx.nn as nn

    start = head.shape[1]
    frames = start // _TOKENS * _BLOCK
    tail = encode_frames(enc, mel[None, :, frames:])
    # Preserve the 32-lane alignment of the original attention reduction.
    # These stand-ins belong to a previous, fully masked attention block.
    pad = start % 32
    n = tail.shape[1] + pad
    x = mx.pad(tail, ((0, 0), (pad, 0), (0, 0)))
    mask = enc._block_attention_mask(n, [0, *range(pad, n, _TOKENS), n])
    for layer in enc.layers:
        x = layer(x, mask=mask)
    suffix = enc.proj2(nn.gelu(enc.proj1(enc.ln_post(x[:, pad:]))))
    return mx.concatenate([head, suffix], axis=1)


class _MinRows:
    """Stay on the full-prompt projection path without padding the entire decoder."""

    def __init__(self, mx, op, minimum):
        self.mx = mx
        self.op = op
        self.minimum = minimum

    def __call__(self, x):
        size = x.shape[1]
        if size >= self.minimum:
            return self.op(x)
        padded = self.mx.pad(x, ((0, 0), (0, self.minimum - size), (0, 0)))
        return self.op(padded)[:, :size]


def _partial_layers(window):
    # Pinned INT8 shapes at batch size 1. A 2048 -> 1024 projection
    # changes its reduction at 65 rows, 6144 -> 2048 at 129 rows.
    # Rows in distinct projections are never used for attention.
    for layer in window.decoder.layers:
        view = copy(layer)
        attn = view.self_attn = copy(layer.self_attn)
        mlp = view.mlp = copy(layer.mlp)
        attn.k_proj = _MinRows(window.mx, attn.k_proj, 65)
        attn.v_proj = _MinRows(window.mx, attn.v_proj, 65)
        mlp.down_proj = _MinRows(window.mx, mlp.down_proj, _ROWS)
        yield view


def _advance(window, inputs, state, trim, layers=None):
    """Keep quantized projections on the same matrix path as a full prompt."""
    tail = inputs[:, state.offset:]
    # Small multiplies can round differently. Future zero rows are causally
    # masked from every real row. Discard their keys and values before decode.
    narrow = layers and tail.shape[1] < _ROWS
    pad = max(0, (17 if narrow else _ROWS) - tail.shape[1])
    if pad:
        tail = window.mx.pad(tail, ((0, 0), (0, pad), (0, 0)))
    if narrow:
        for i, layer in enumerate(layers):
            tail = layer(tail, state, layer_idx=i)
        state.offset += tail.shape[1]
        last = window.decoder.norm(tail[:, -1 - pad:tail.shape[1] - pad])
    else:
        last = window.hidden(tail, state, pad + 1)[:, :1]
    if pad:
        state = trim(state, inputs.shape[1])
    return state, (last @ window.weight.T)[0]


def _matches(window, inputs, state, scores):
    mx = window.mx
    fresh = window.new_cache()
    reference = window.logits(inputs, fresh, 1)
    checks = [mx.array_equal(reference, scores)]
    for expected, actual in ((fresh.keys, state.keys), (fresh.values, state.values)):
        checks.extend(mx.array_equal(a, b) for a, b in zip(expected, actual, strict=True))
    return fresh.offset == state.offset and mx.all(mx.stack(checks)).item()


class LivePrefix:
    def __init__(self, executor, model, context):
        self.executor = executor
        self.model = model
        self.context = (context or "").strip()
        self.task = self.saved = None
        self.enabled = True
        self.checked = set()
        self.layers = None

    def close(self):
        self.enabled = False
        self.saved = None

    def offer(self, audio):
        """Try once per block during speech, without queuing behind an earlier offer."""
        n = audio.total_samples - audio.segment_start_sample
        target = _FIRST if n < _SECOND else _SECOND
        if (not self.enabled or not target <= n < target + audio.stride // 2
                or (target == _FIRST and audio.minimum < 10)
                or not 17 <= audio.maximum <= 20 or audio.quiet_frames
                or self.task is not None and not self.task.done()):
            return
        try:
            self.task = self.executor.submit(
                self._prepare, bytes(memoryview(audio.pcm)[:2 * target]), time.monotonic()
            )
        except RuntimeError:
            self.enabled = False

    def _start(self, w, mel, previous):
        """Extend an identical first block or start from fresh audio."""
        if (previous is not None and previous.mel.shape[1] == _BLOCK
                and mel.shape[1] == 2 * _BLOCK
                and w.mx.array_equal(mel[:, :_BLOCK], previous.mel).item()):
            head = _extend(w.encoder, previous.head, mel)
            inputs = w.condition(head, [], context=self.context or None)
            size = previous.state.offset
            if not w.mx.array_equal(inputs[:, :size], previous.source).item():
                raise ValueError("Changed prefix")
            source = inputs[:, :2 * _TOKENS]
            state, _ = _advance(w, source, previous.state, _cache_prefix, self.layers)
            return head, source, state
        head = w.encoder(mel)
        if head.shape[1] != mel.shape[1] // _BLOCK * _TOKENS:
            raise ValueError("Unexpected acoustic block size")
        inputs = w.condition(head, [], context=self.context or None)
        # Never cache an end-of-audio token. For a short or empty context
        # the first 8 s can end inside the 129-row projection. Future rows
        # are masked and their KV entries are immediately discarded.
        count = 2 * _TOKENS
        if mel.shape[1] == _BLOCK:
            prompt = w.tokenizer.build_prompt(_TOKENS, None, self.context or None)
            count = min(_ROWS, prompt.index(w.pad) + _TOKENS)
        source = inputs[:, :count]
        future = max(0, _ROWS - count)
        batch = w.mx.pad(source, ((0, 0), (0, future), (0, 0))) if future else source
        state = w.new_cache()
        w.hidden(batch, state, 1)
        if future:
            state = _cache_prefix(state, count)
        return head, source, state

    def _prepare(self, pcm, requested):
        previous, self.saved = self.saved, None
        if (not self.enabled or len(pcm) not in (2 * _FIRST, 2 * _SECOND)
                or time.monotonic() - requested > .1):
            return
        try:
            with self.model._lock:
                w = AudioWindow(self.model, pcm_float(pcm), self.context)
                frames = _BLOCK if len(pcm) == 2 * _FIRST else 2 * _BLOCK
                if w.encoder.config.n_window_infer != _BLOCK:
                    self.enabled = False
                    return
                mel = log_mel_spectrogram(w.audio)[:, :frames]
                reuse = previous if previous and previous.matches(pcm) else None
                if self.layers is None:
                    self.layers = tuple(_partial_layers(w))
                head, source, state = self._start(w, mel, reuse)
                w.mx.eval(source, head, mel, state.keys, state.values)
                if frames not in self.checked:
                    # Check a fork before a cut. The real correction must
                    # not inherit the temporary tail or a stale KV offset.
                    fork = _cache_prefix(state, state.offset)
                    self._resume(w, mel, head, source, fork, _cache_prefix)
                    if frames not in self.checked:
                        self.enabled = False
                        return
                if self.enabled:
                    self.saved = _Slot(len(pcm), hashlib.sha256(pcm).digest(), requested,
                                       mel, head, source, state)
        except Exception:
            self.enabled = False
            logging.exception("提前编码不可用，保留整段识别")

    def matches(self, pcm, context):
        if (self.enabled and self.saved is not None and (context or "").strip() == self.context
                and self.saved.matches(pcm)):
            return True
        self.saved = None
        return False

    def finish(self, window, trim):
        """Consume the prefix on the same worker, with native fallback on any mismatch."""
        saved, self.saved = self.saved, None
        if saved is None or not self.enabled:
            return
        try:
            self._resume(window, saved.mel, saved.head, saved.source, saved.state, trim)
        except Exception:
            self.enabled = False
            logging.exception("提前编码复用失败，改用整段识别")

    def _resume(self, window, previous, head, source, state, trim):
        mx = window.mx
        mel = log_mel_spectrogram(window.audio)
        # A later loud sound may change the floor for all preceding frames.
        frames = previous.shape[1]
        if not mx.array_equal(mel[:, :frames], previous).item():
            return
        encoded = _extend(window.encoder, head, mel)
        inputs = window.condition(encoded, [], context=window.context or None)
        if not mx.array_equal(inputs[:, :state.offset], source).item():
            return
        state, scores = _advance(window, inputs, state, trim, self.layers)
        mx.eval(scores, state.keys, state.values)
        if frames not in self.checked:
            if not _matches(window, window.inputs, state, scores):
                self.enabled = False
                logging.warning("提前编码与整段识别未通过一致性检查，改用整段识别")
                return
            self.checked.add(frames)
        window.inputs = inputs
        window.prepared = state, scores

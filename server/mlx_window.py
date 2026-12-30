"""One independent Qwen audio window. GPU work stays on the MLX inference thread."""
import math
from functools import cached_property

if __package__:
    from .audio import SAMPLE_RATE
    from .mlx_features import log_mel_spectrogram
    from .mlx_vocab import TokenRanker, top_two
else:
    from audio import SAMPLE_RATE
    from mlx_features import log_mel_spectrogram
    from mlx_vocab import TokenRanker, top_two


def letters(text: str) -> str:
    return "".join(ch.lower() for ch in text if ch.isalnum())


def resample(audio, ratio):
    """Return a new short view at a different rate, without modifying PCM."""
    import numpy as np

    return np.interp(
        np.arange(0, audio.size, 1 / ratio), np.arange(audio.size), audio
    ).astype(np.float32)


def _cache_prefix(cache, length):
    """Fork an immutable prefix for a scalar check without truncating the batch."""
    if not 0 <= length <= cache.offset:
        raise ValueError("Invalid cache prefix")
    state = type(cache)()
    state.offset = length
    state.keys = [k[:, :, :length] for k in cache.keys]
    state.values = [v[:, :, :length] for v in cache.values]
    return state


class AudioWindow:
    """Share the original audio embeddings, never the mutable cache of another pass."""

    ordered_layers = None

    def __init__(self, model, audio, context):
        import mlx.core as mx
        from qwen3_asr_mlx.decoder import KVCache
        from qwen3_asr_mlx.tokenizer import ASR_TEXT_TOKEN_ID, AUDIO_PAD_TOKEN_ID, EOS_TOKEN_IDS

        self.mx = mx
        self.new_cache = KVCache
        self.audio = audio
        self.context = (context or "").strip()
        self.encoder = model._encoder
        self.decoder = model._decoder
        self.tokenizer = model._tokenizer
        self.pad = AUDIO_PAD_TOKEN_ID
        self.eos = EOS_TOKEN_IDS
        self.header = self.tokenizer.encode("language Chinese") + [ASR_TEXT_TOKEN_ID]
        self.weight = self.decoder.embed_tokens.weight
        self.ordered_layers = getattr(model, "_asr_ordered", None)
        self.ranker = getattr(model, "_asr_ranker", None) or TokenRanker(self.weight)

    @cached_property
    def inputs(self):
        return self.prepare(self.audio, [])

    def prepare(self, signal, tail):
        """Replace the prompt's audio slots once, keeping any verification prefix separate."""
        features = self.encoder(log_mel_spectrogram(signal))
        return self.condition(features, tail, context=self.context or None)

    def condition(self, features, tail, *, context):
        """Place one independent audio embedding sequence in each copy of the prompt."""
        batch, count, dim = features.shape
        prompt = self.tokenizer.build_prompt(count, None, context)
        start = prompt.index(self.pad)
        stop = start + count
        if prompt.count(self.pad) != count or prompt[start:stop] != [self.pad] * count:
            raise ValueError("Expected one contiguous audio span")
        x = self.embed(prompt + tail)
        if batch > 1:
            x = self.mx.broadcast_to(x, (batch, x.shape[1], dim))
        return self.mx.concatenate([x[:, :start], features.astype(x.dtype), x[:, stop:]], axis=1)

    def embed(self, tokens):
        return self.decoder.embed_tokens(self.mx.array([tokens]))

    def hidden(self, inputs, state, last, *, ordered=False):
        """Append one block to every layer before advancing the shared RoPE offset."""
        n = inputs.shape[1]
        layers = self.ordered_layers if ordered and 2 <= n <= 8 else self.decoder.layers
        for index, layer in enumerate(layers):
            inputs = layer(inputs, state, layer_idx=index)
        state.offset += n
        return self.decoder.norm(inputs[:, -last:])

    def logits(self, inputs, state, last):
        return (self.hidden(inputs, state, last) @ self.weight.T)[0]

    def tokenwise(self, state, tokens):
        """Match scalar decoding. Only the very last position needs a projection."""
        source = self.embed(tokens)
        size = 8 if self.ordered_layers else 1
        for j in range(0, len(tokens), size):
            row = self.hidden(source[:, j:j + size], state, 1, ordered=size > 1)
        return (row @ self.weight.T)[0]

    def score(self, ratio, prefix, current, proposal, *, word_count=0):
        """Check two positions with a resampled copy. The saved PCM stays intact."""
        mx = self.mx
        source = self.audio
        history = []
        if word_count and source.size > 8 * SAMPLE_RATE:
            emitted = prefix[len(self.header):]
            offset = len(letters(self.tokenizer.decode(emitted)))
            width = 6 * SAMPLE_RATE
            center = round(offset * source.size / word_count)
            lo = max(0, min(center - width // 2, source.size - width))
            source = source[lo:lo + width]
            history = emitted[-9:]
            prefix = self.header + history
        signal = resample(source, ratio)
        inputs = self.prepare(signal, prefix + [proposal])
        logits = self.logits(inputs, self.new_cache(), len(history) + 2)
        best = mx.argmax(logits, axis=-1)
        margin = logits[-2, proposal] - logits[-2, current]
        mx.eval(best, margin)
        winners = best.tolist()
        if history:
            before = letters(self.tokenizer.decode(winners[:-2]))
            expected = letters(self.tokenizer.decode(history))[-2:]
            if len(expected) != 2 or not before.endswith(expected):
                return current, winners[-1], float("-inf")
        return winners[-2], winners[-1], margin.item()

    def predicts(self, prefix, check):
        """In one native pass, predict the alternative and two successors.

        No row sees the token that it is asked to predict. Never inherit
        rounding differences from an earlier speculative batch.
        """
        mx = self.mx
        body = self.embed(prefix + check[:-1])
        inputs = mx.concatenate([self.inputs, body], axis=1)
        scores = self.logits(inputs, self.new_cache(), len(check))
        return mx.argmax(scores, axis=-1).tolist() == check

    def verify(self, prefix, best, other, following):
        """Reuse audio embeddings to check a close alternative and its successor."""
        mx = self.mx
        branch = mx.concatenate([self.inputs, self.embed(prefix + [other])], axis=1)
        rows = self.hidden(branch, self.new_cache(), 2)[0]
        first, second = mx.argmax(rows @ self.weight.T, axis=-1).tolist()
        if first not in (best, other) or second != following:
            return False
        # BF16 can round both logits to the same value. Resolve just this pair.
        pair = self.weight[mx.array([other, best])].astype(mx.float32)
        delta = (pair[0] - pair[1]) @ rows[0].astype(mx.float32)
        return delta.item() > 0

    def listen(self, lo: int, hi: int, prefix: list[int], anchor: str, check: tuple[int, ...] = ()):
        """Return the passage that ends at the existing right anchor."""
        return self.read_until(
            self.audio[lo:hi], prefix, lambda tail: anchor in letters(tail), check, limit=5,
        )

    def read_until(self, signal, prefix, complete, check, *, limit, first_min=1.0, rest_min=0.5):
        """Read without a draft. A second crop must independently predict every token.

        On the second pass a causal block predicts the first answer from just
        the prefix, the next from the prefix plus one verified token, etc.
        A single differing token invalidates the entire block.
        """
        if not prefix or not 1 <= limit <= 8 or len(check) > limit:
            return "", ()
        mx = self.mx
        inputs = self.prepare(signal, self.header + prefix + list(check[:-1]))
        state = self.new_cache()
        n = len(prefix)
        logits = self.logits(inputs, state, n + max(1, len(check)))
        best, _, gap = top_two(mx, logits)
        mx.eval(best, gap)
        winners = best.tolist()
        history = self.tokenizer.decode(winners[:n])
        expected = letters(self.tokenizer.decode(prefix))[-2:]
        if not expected or not letters(history).endswith(expected):
            return "", ()

        candidates = winners[n:]
        if check and tuple(candidates) != check:
            return "", ()
        margins = gap.tolist()[n:]
        generated = []
        for i in range(limit):
            token, margin = candidates[i], margins[i]
            if (token in self.eos or not math.isfinite(margin)
                    or margin < (first_min if i == 0 else rest_min)):
                break
            generated.append(token)
            tail = self.tokenizer.decode(generated)
            if complete(tail):
                fragment = history + tail
                if ((check and len(generated) != len(check))
                        or letters(fragment) in letters(self.context)):
                    break
                return fragment, tuple(generated)
            if check:
                if i + 1 == len(check):
                    break
            elif i + 1 < limit:
                row = self.hidden(self.embed([token]), state, 1)
                pred, _, delta, _ = self.ranker.rank(mx, row[0], [token])
                candidates.extend(pred)
                margins.extend(delta)
        return "", ()

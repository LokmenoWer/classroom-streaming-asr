"""Score Qwen proposals with its original BF16 embedding on the MLX worker."""
import logging

_POOL = 32
_BITS = 4
_GROUP = 64


def top_two(mx, scores):
    """Keep just two IDs and a score difference per token."""
    best = mx.argmax(scores, axis=1)
    top = mx.take_along_axis(scores, best[:, None], axis=1)
    masked = mx.put_along_axis(scores, best[:, None], mx.array(-float("inf"), dtype=scores.dtype), axis=1)
    other = mx.argmax(masked, axis=1)
    gap = top - mx.take_along_axis(scores, other[:, None], axis=1)
    return best, other, gap.reshape(-1)


def _rank(mx, scores, proposals):
    best, other, gap = top_two(mx, scores)
    margin = (
        mx.take_along_axis(scores[:-1], best[:-1, None], axis=1)
        - mx.take_along_axis(scores[:-1], proposals, axis=1)
    ).reshape(-1)
    return best, other, gap, margin


def _coarse_pool(mx, scores):
    """Recover the top rows and first excluded score by exact block bounds.

    An omitted block cannot beat the cutoff. At least 33 distinct
    vocabulary entries, one per retained block, already match or
    exceed its maximum. Sort blocks by index to preserve tie order.
    """
    n, vocab = scores.shape
    width = 32
    count = _POOL + 1
    if vocab < 4 * count * width or vocab % width:
        return mx.argpartition(-scores, kth=_POOL, axis=1)[:, :count]
    maxima = mx.max(scores.reshape(n, -1, width), axis=-1)
    blocks = mx.argpartition(-maxima, kth=_POOL, axis=1)[:, :count]
    blocks = mx.sort(blocks, axis=1)
    ids = blocks[:, :, None] * width + mx.arange(width, dtype=blocks.dtype)
    ids = ids.reshape(n, -1)
    small = mx.take_along_axis(scores, ids, axis=1)
    best = mx.argpartition(-small, kth=_POOL, axis=1)[:, :count]
    return mx.take_along_axis(ids, best, axis=1)


def _shortlist(mx, hidden, weight, packed, proposals):
    # The coarse projection selects rows only. Retain the proposal even if
    # it ranks last so the decoder can measure its actual penalty.
    coarse = mx.quantized_matmul(
        hidden, *packed, transpose=True, bits=_BITS, group_size=_GROUP,
    )
    n = hidden.shape[0]
    if n > 1:
        priority = mx.put_along_axis(
            coarse[:-1], proposals, mx.array(float("inf"), dtype=coarse.dtype), axis=1,
        )
        coarse = mx.concatenate([priority, coarse[-1:]], axis=0)
    pool = _coarse_pool(mx, coarse)
    # Preserve native argmax tie-breaking order and the original number
    # of input rows in the BF16 projection.
    selected = mx.sort(pool[:, :_POOL], axis=1)
    row = mx.arange(n)
    logits = hidden @ weight[selected.reshape(-1)].T
    scores = logits.reshape(n, n, _POOL)[row, row]
    indexes = mx.argmax(selected[:-1] == proposals, axis=1)[:, None] if n > 1 else proposals
    best, second, gap, penalty = _rank(mx, scores, indexes)
    # Check flat distributions against the whole vocabulary. The coarse
    # projection can reorder very close competitors near the cutoff.
    cutoff = coarse[row, pool[:, _POOL]]
    uncertain = mx.any(scores[row, best] - cutoff < 4)
    return selected[row, best], selected[row, second], gap, penalty, uncertain


class TokenRanker:
    """One lazy prefilter per frozen decoder. No change to embedding lookups."""

    def __init__(self, weight, *, prefilter=False):
        self.weight = weight
        self.packed = None
        self.enabled = prefilter

    def _prepare(self, mx):
        w = self.weight
        self.enabled = (w.ndim == 2 and w.dtype == mx.bfloat16
                        and w.shape[0] > _POOL and w.shape[1] % _GROUP == 0)
        if self.enabled:
            self.packed = mx.quantize(w, bits=_BITS, group_size=_GROUP)
            mx.eval(self.packed)

    def rank(self, mx, hidden, ids):
        # Only short, causal verification steps enter the prefilter. The
        # prompt, tie checks and acoustic probes use the complete vocabulary.
        proposals = mx.array(ids[1:], dtype=mx.uint32)[:, None]
        if self.enabled and len(ids) <= 8:
            try:
                if self.packed is None:
                    self._prepare(mx)
                if self.packed is not None:
                    *values, uncertain = _shortlist(mx, hidden, self.weight, self.packed, proposals)
                    mx.eval(*values, uncertain)
                    if not uncertain.item():
                        return tuple(value.tolist() for value in values)
            except (AttributeError, RuntimeError, ValueError, TypeError):
                self.enabled = False
                self.packed = None
                logging.exception("MLX 词表预筛不可用，改用完整词表")
        values = _rank(mx, hidden @ self.weight.T, proposals)
        mx.eval(*values)
        return tuple(value.tolist() for value in values)

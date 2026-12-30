"""CPU-only inference for the regular, cached layers of a streaming SANM encoder."""
import logging
from importlib.metadata import PackageNotFoundError, version

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .audio import DRAFT_WINDOWS
    from .paraformer_cpu import _StreamingFilter, _StreamingLinear, _MAX_STEPS
else:
    from audio import DRAFT_WINDOWS
    from paraformer_cpu import _StreamingFilter, _StreamingLinear, _MAX_STEPS


def _compatible(layer):
    if (type(layer).__module__ != "funasr.models.scama.encoder"
            or type(layer).__name__ != "EncoderLayerSANM" or "forward_chunk" in vars(layer)
            or layer.training or not layer.normalize_before or layer.concat_after
            or layer.in_size != 512 or layer.size != 512):
        return False
    attn, ff = layer.self_attn, layer.feed_forward
    if (type(attn).__module__ != "funasr.models.sanm.attention"
            or type(attn).__name__ != "MultiHeadedAttentionSANM"
            or type(ff).__module__ != "funasr.models.transformer.positionwise_feed_forward"
            or type(ff).__name__ != "PositionwiseFeedForward"):
        return False
    return (
        (attn.h, attn.d_k) == (4, 128)
        and type(attn.fsmn_block) is _StreamingFilter
        and type(attn.pad_fn) is nn.ConstantPad1d and attn.pad_fn.value == 0
        and attn.pad_fn.padding == (5, 5)
        and type(ff.activation) is nn.ReLU
        and all(type(op) is _StreamingLinear for op in (
            attn.linear_q_k_v, attn.linear_out, ff.w_1, ff.w_2,
        ))
        and all(norm.dim == -1 and norm.normalized_shape == (512,) for norm in (layer.norm1, layer.norm2))
        and all(not m.training and not m._forward_hooks and not m._forward_pre_hooks
                for m in layer.modules())
    )


def _run_block(
    x: torch.Tensor, previous_keys: torch.Tensor, previous_values: torch.Tensor,
    params: list[torch.Tensor], eps1: float, eps2: float, history: int, future: int,
):
    """Serve regular SANM chunks. The right context participates only in this frame."""
    (norm_w, norm_b, qkv_w, qkv_b, kernel, out_w, out_b, post_w, post_b,
     up_w, up_b, down_w, down_b) = params
    length = x.size(1)
    norm = F.layer_norm(x, [512], norm_w, norm_b, eps1)
    q, k, v = F.linear(norm, qkv_w, qkv_b).chunk(3, -1)
    query = q.view(1, length, 4, 128).transpose(1, 2)
    keys = torch.cat((previous_keys, k.view(1, length, 4, 128).transpose(1, 2)), dim=2)
    values = torch.cat((previous_values, v.view(1, length, 4, 128).transpose(1, 2)), dim=2)
    padded = F.pad(v.transpose(1, 2), [5, 5])
    memory = torch.bmm(kernel, padded[0].unfold(1, 11, 1).transpose(1, 2))
    scores = torch.matmul(query * (128 ** -0.5), keys.transpose(-1, -2))
    mix = torch.matmul(scores.softmax(dim=-1), values)
    mix = mix.transpose(1, 2).contiguous().view(1, length, 512)
    # Keep the original reduction order, including both residual additions.
    block = F.linear(mix, out_w, out_b) + (memory.permute(1, 2, 0) + v)
    x = x + block
    norm = F.layer_norm(x, [512], post_w, post_b, eps2)
    result = x + F.linear(F.relu(F.linear(norm, up_w, up_b)), down_w, down_b)
    start = -future - history
    return result, keys[:, :, start:-future], values[:, :, start:-future]


def _compile_block():
    try:
        return torch.jit.script(_run_block)
    except (RuntimeError, AttributeError, ValueError, TypeError, OSError):
        logging.exception("草稿计算图编译失败，保留逐层计算")
        return _run_block


class _CachedChunk:
    """Run the same operator sequence for each eligible layer on a frozen CPU model."""

    def __init__(self, layer, op=_run_block):
        self.original = layer.forward_chunk
        self.layer = layer
        self.op = op

    def __call__(self, x, cache=None, chunk_size=None, look_back=0):
        layer = self.layer
        if (cache is None or chunk_size is None or look_back <= 0 or layer.training
                or not torch.is_inference_mode_enabled() or x.device.type != "cpu"
                or x.dtype != torch.float32 or x.ndim != 3 or x.size(0) != 1
                or not 0 < chunk_size[2] < x.size(1) <= _MAX_STEPS or chunk_size[1] <= 0):
            return self.original(x, cache, chunk_size, look_back)

        attn, ff = layer.self_attn, layer.feed_forward
        n1, n2 = layer.norm1, layer.norm2
        qkv, out = attn.linear_q_k_v, attn.linear_out
        up, down = ff.w_1, ff.w_2
        params = [n1.weight, n1.bias, qkv.weight, qkv.bias, attn.fsmn_block.weight,
                  out.weight, out.bias, n2.weight, n2.bias, up.weight, up.bias, down.weight, down.bias]
        result, cache["k"], cache["v"] = self.op(
            x, cache["k"], cache["v"], params, n1.eps, n2.eps,
            look_back * chunk_size[1], chunk_size[2],
        )
        return result, cache


@torch.inference_mode()
def _matches(adapter, x, cache, layout):
    expected, old = adapter.original(x, cache.copy(), layout, 4)
    actual, new = adapter(x, cache.copy(), layout, 4)
    return (torch.equal(expected, actual)
            and all(torch.equal(old[key], new[key]) for key in ("k", "v")))


def optimize_cached_encoder(model):
    """Only change this loaded model, after a bitwise check of each regular layer."""
    if not isinstance(model, nn.Module) or model.training:
        return 0
    try:
        if version("funasr") != "1.4.29":
            return 0
        layers = getattr(getattr(model, "encoder", None), "encoders", ())
        op = _compile_block()
        targets = [_CachedChunk(layer, op) for layer in layers if _compatible(layer)]
        if not targets:
            return 0
        rng = torch.Generator(device="cpu").manual_seed(2026)
        x = torch.randn(1, _MAX_STEPS, 512, generator=rng, dtype=torch.float32, device="cpu")
        cache = {key: torch.randn(1, 4, 32, 128, generator=rng, dtype=torch.float32, device="cpu") for key in ("k", "v")}
        for layout in DRAFT_WINDOWS.values():
            state = {k: v[:, :, :4 * layout[1]] for k, v in cache.items()}
            if not all(_matches(adapter, x[:, :sum(layout)], state, layout) for adapter in targets):
                return 0
    except (PackageNotFoundError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        logging.warning("编码器缓存自检失败，保留原始计算：%s", exc)
        return 0
    for adapter in targets:
        adapter.layer.forward_chunk = adapter
    return len(targets)

"""Dispatch a cached CPU SANM decoder layer using the existing ATen operators.

Only the regular, frozen decoder stack is eligible. Compare both outputs
and all three caches before installing a compiled layer on this instance.
"""
import logging
from importlib.metadata import PackageNotFoundError, version

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if __package__:
    from .paraformer_cpu import _StreamingFilter, _StreamingLinear, _MAX_STEPS
else:
    from paraformer_cpu import _StreamingFilter, _StreamingLinear, _MAX_STEPS


def _supported(layer):
    if (type(layer).__module__ != "funasr.models.e_paraformer.decoder"
            or type(layer).__name__ != "DecoderLayerSANM" or "forward_chunk" in vars(layer)
            or layer.size != 512 or not layer.normalize_before or layer.concat_after):
        return False
    mem, attn, ff = layer.self_attn, layer.src_attn, layer.feed_forward
    if (type(mem).__name__ != "MultiHeadedAttentionSANMDecoder"
            or type(attn).__name__ != "MultiHeadedAttentionCrossAtt"
            or type(ff).__name__ != "PositionwiseFeedForwardDecoderSANM"):
        return False
    norms = (layer.norm1, layer.norm2, layer.norm3, ff.norm)
    return (
        (attn.h, attn.d_k, mem.kernel_size) == (4, 128, 11)
        and type(mem.fsmn_block) is _StreamingFilter
        and type(mem.pad_fn) is nn.ConstantPad1d and mem.pad_fn.value == 0
        and mem.pad_fn.padding == (10, 0) and type(ff.activation) is nn.ReLU
        and all(type(op) is _StreamingLinear for op in (
            attn.linear_q, attn.linear_k_v, attn.linear_out, ff.w_1, ff.w_2,
        ))
        and ff.w_2.bias is None
        and all(n.dim == -1 and n.eps == layer.norm1.eps for n in norms)
        and all(not m.training and not m._forward_hooks and not m._forward_pre_hooks
                for m in layer.modules())
    )


def _decode(x: Tensor, memory: Tensor, past: Tensor, keys: Tensor, values: Tensor,
            params: list[Tensor], eps: float, history: int):
    (w1, b1, up, bias, wf, bf, down, w2, b2, filt, w3, b3,
     wq, bq, wkv, bkv, wo, bo) = params
    steps = x.size(1)
    norm = F.layer_norm(x, [512], w1, b1, eps)
    expanded = F.relu(F.linear(norm, up, bias))
    ff = F.layer_norm(expanded, [2048], wf, bf, eps)
    local = F.layer_norm(F.linear(ff, down), [512], w2, b2, eps)

    # Cache ten preceding frames, never an encoder look-ahead.
    past = torch.cat((past[:, :, 1:], local.transpose(1, 2)), 2)[:, :, -(10 + steps):]
    filtered = torch.bmm(filt, past[0].unfold(1, 11, 1).transpose(1, 2))
    x = x + (filtered.permute(1, 2, 0) + local)
    query = F.linear(F.layer_norm(x, [512], w3, b3, eps), wq, bq)
    query = query.view(1, steps, 4, 128).transpose(1, 2)
    k, v = F.linear(memory, wkv, bkv).chunk(2, -1)
    keys = torch.cat((keys, k.view(1, -1, 4, 128).transpose(1, 2)), 2)
    values = torch.cat((values, v.view(1, -1, 4, 128).transpose(1, 2)), 2)
    weights = ((query * (128 ** -.5)) @ keys.transpose(-1, -2)).softmax(dim=-1)
    mix = (weights @ values).transpose(1, 2).contiguous().view(1, steps, 512)
    out = x + F.linear(mix, wo, bo)
    return out, past, keys[:, :, -history:], values[:, :, -history:]


class _CachedDecoder:
    def __init__(self, layer, op):
        self.layer = layer
        self.original = layer.forward_chunk
        self.op = op

    def __call__(self, tgt, memory, fsmn_cache=None, opt_cache=None, chunk_size=None, look_back=0):
        layer = self.layer
        if (fsmn_cache is None or opt_cache is None or not chunk_size or look_back <= 0
                or chunk_size[1] <= 0 or layer.training or not torch.is_inference_mode_enabled()
                or tgt.device.type != "cpu" or tgt.dtype != torch.float32 or tgt.ndim != 3
                or tgt.size(0) != 1 or not 1 <= tgt.size(1) <= _MAX_STEPS
                or memory.ndim != 3 or not 2 <= memory.size(1) <= _MAX_STEPS
                or memory.size(0) != 1 or not memory.is_contiguous()):
            return self.original(tgt, memory, fsmn_cache, opt_cache, chunk_size, look_back)
        # Re-read live weights. load_state_dict can replace or update a parameter.
        n1, n2, n3 = layer.norm1, layer.norm2, layer.norm3
        ff, attn = layer.feed_forward, layer.src_attn
        up, down = ff.w_1, ff.w_2
        q, kv, out = attn.linear_q, attn.linear_k_v, attn.linear_out
        if tgt.size(1) == 1:
            matrices = (up.native_rows(), down.native_rows(), q.native_rows(), out.native_rows())
        else:
            matrices = (up.weight, down.weight, q.weight, out.weight)
        params = [
            n1.weight, n1.bias, matrices[0], up.bias, ff.norm.weight, ff.norm.bias,
            matrices[1], n2.weight, n2.bias, layer.self_attn.fsmn_block.weight, n3.weight, n3.bias,
            matrices[2], q.bias, kv.weight, kv.bias, matrices[3], out.bias,
        ]
        result, local, k, v = self.op(tgt, memory, fsmn_cache, opt_cache["k"], opt_cache["v"],
                                      params, n1.eps, look_back * chunk_size[1])
        opt_cache.update(k=k, v=v)
        return result, memory, local, opt_cache


@torch.inference_mode()
def _matches(adapters):
    rng = torch.Generator(device="cpu").manual_seed(2026)

    def sample(*size):
        return torch.randn(1, *size, generator=rng, dtype=torch.float32, device="cpu")

    for n, steps in ((1, 8), (3, 12)):
        x, memory, local = sample(n, 512), sample(steps, 512), sample(512, 12)
        cache = {"k": sample(4, 20, 128), "v": sample(4, 20, 128)}
        for adapter in adapters:
            original = adapter.original(x, memory, local, cache.copy(), [0, 5, 3], 4)
            actual = adapter(x, memory, local, cache.copy(), [0, 5, 3], 4)
            if (not torch.equal(original[0], actual[0]) or not torch.equal(original[2], actual[2])
                    or not all(torch.equal(original[3][k], actual[3][k]) for k in cache)):
                return False
    return True


def optimize_cached_decoder(model):
    if not isinstance(model, nn.Module) or model.training:
        return 0
    try:
        if version("funasr") != "1.4.29":
            return 0
        layers = getattr(getattr(model, "decoder", None), "decoders", ())
        selected = [layer for layer in layers if _supported(layer)]
        if not selected:
            return 0
        op = torch.jit.script(_decode)
        targets = [_CachedDecoder(layer, op) for layer in selected]
        if not _matches(targets):
            logging.warning("草稿解码缓存自检未通过，保留原始计算")
            return 0
    except (PackageNotFoundError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logging.warning("草稿解码缓存不可用，保留原始计算：%s", exc)
        return 0
    for adapter in targets:
        adapter.layer.forward_chunk = adapter
    return len(targets)

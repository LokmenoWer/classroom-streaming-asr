"""Evaluate short Qwen prefixes in parallel with the reduction order of one token.

A native multi-row multiply can round differently from the one-row path.
Keep the model intact and use a separate set of layer views for operations
that previously had to replay the decoder a token at a time.
"""
import logging
from copy import copy

# A SIMD group produces two output channels. Each lane reduces a block of
# eight uint8 weights for all the requested tokens, sharing the loads but
# never mixing accumulators. Each scale and offset covers 64 coefficients.
_METAL = r"""
    uint lane = thread_index_in_simdgroup;
    uint first = (thread_position_in_grid.x / 32) * 2;
    float total[N][2] = {};
    for (uint col = lane * 8; col < K; col += 256) {
        float values[N][8], sums[N] = {};
        #pragma unroll
        for (uint t = 0; t < N; ++t) {
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                values[t][j] = float(x[t * K + col + j]);
                sums[t] += values[t][j];
            }
        }
        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            uint offset = (first + r) * K + col;
            float scale = float(scales[offset / 64]), bias = float(biases[offset / 64]);
            const device uchar *coeffs = reinterpret_cast<const device uchar*>(weights) + offset;
            #pragma unroll
            for (uint t = 0; t < N; ++t) {
                float product = 0;
                #pragma unroll
                for (uint j = 0; j < 8; ++j)
                    product += values[t][j] * float(coeffs[j]);
                total[t][r] += scale * product + sums[t] * bias;
            }
        }
    }
    #pragma unroll
    for (uint t = 0; t < N; ++t) {
        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            float reduced = simd_sum(total[t][r]);
            if (lane == 0) out[t * O + first + r] = T(reduced);
        }
    }
"""


class _Projection:
    def __init__(self, kernel, layer, dtype):
        self.kernel = kernel
        self.args = (layer.weight, layer.scales, layer.biases)
        self.dtype = dtype
        self.rows, packed = layer.weight.shape
        self.width = packed * 4

    def __call__(self, x):
        batch, n, width = x.shape
        if batch != 1 or not 2 <= n <= 8 or x.dtype != self.dtype or width != self.width:
            raise ValueError("Expected one short BF16 sequence")
        rows = self.rows
        return self.kernel(
            inputs=[x, *self.args],
            template=[("T", self.dtype), ("K", width), ("O", rows), ("N", n)],
            grid=(rows * 16, 1, 1), threadgroup=(64, 1, 1),
            output_shapes=[(1, n, rows)], output_dtypes=[self.dtype],
        )[0]


def _adapt(layer, mx, nn, kernel):
    """Shallow copies keep the native attention, RoPE, MLP, cache and weights."""
    result = copy(layer)
    for name, projections in (("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
                              ("mlp", ("gate_proj", "up_proj", "down_proj"))):
        branch = copy(getattr(layer, name))
        setattr(result, name, branch)
        for key in projections:
            linear = getattr(branch, key)
            if (type(linear) is not nn.QuantizedLinear or linear.bits != 8
                    or linear.mode != "affine" or linear.group_size != 64 or "bias" in linear
                    or linear.weight.dtype != mx.uint32 or linear.scales.dtype != mx.bfloat16
                    or linear.biases.dtype != mx.bfloat16):
                raise ValueError("Incompatible quantization")
            rows, packed = linear.weight.shape
            if (not rows or rows % 4 or not packed or packed % 64
                    or linear.scales.shape != (rows, packed // 16)
                    or linear.scales.shape != linear.biases.shape):
                raise ValueError("Incompatible packed shape")
            setattr(branch, key, _Projection(kernel, linear, mx.bfloat16))
    return result


def _matches(mx, native, alternate, width):
    """Check the complete first layer including the key and value tensors."""
    from qwen3_asr_mlx.decoder import KVCache
    x = mx.arange(8 * width, dtype=mx.float32).reshape(1, 8, width)
    x = (mx.sin(x * .43) + mx.cos(x * .173)).astype(mx.bfloat16)
    cache = KVCache()
    rows = []
    for i in range(8):
        rows.append(native(x[:, i:i + 1], cache, layer_idx=0))
        cache.offset += 1
    expected = mx.concatenate(rows, axis=1)
    checks = []
    for n in range(2, 9):
        state = KVCache()
        actual = alternate(x[:, :n], state, layer_idx=0)
        checks.append(mx.array_equal(expected[:, :n], actual))
        for field in ("keys", "values"):
            checks.append(mx.array_equal(getattr(cache, field)[0][:, :, :n], getattr(state, field)[0]))
    return mx.all(mx.stack(checks)).item()


def prepare_ordered_layers(decoder):
    """Optional optimization. Unknown runtimes keep the existing scalar path."""
    try:
        import mlx.core as mx
        import mlx.nn as nn

        if (getattr(mx, "__version__", "") != "0.32.5"
                or mx.default_device() != mx.gpu or not decoder.layers):
            return None
        kernel = mx.fast.metal_kernel(
            name="asr_ordered_projection",
            input_names=["x", "weights", "scales", "biases"],
            output_names=["out"], source=_METAL, compile_options={"math_mode": "safe"},
        )
        layers = tuple(_adapt(layer, mx, nn, kernel) for layer in decoder.layers)
        if _matches(mx, decoder.layers[0], layers[0], decoder.embed_tokens.weight.shape[1]):
            logging.info("已启用 MLX 逐词复核加速，数值自检通过")
            return layers
        logging.warning("MLX 投影数值自检不一致，保留逐词复核")
    except Exception:
        logging.exception("MLX 投影加速不可用，保留逐词复核")
    return None

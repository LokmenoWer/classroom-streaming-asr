"""Optional FP32 SenseVoiceSmall encoder for the independent MLX worker.

The frontend, positions and CTC collapse are shared with the CPU reader.
Each layer reads the verified model parameters without quantizing them.
"""
import logging


def _array(mx, tensor):
    import torch

    if tensor.dtype != torch.float32 or tensor.device.type != "cpu":
        raise ValueError("Expected FP32 CPU weights")
    return mx.array(tensor.detach().numpy())


def _projection(mx, op):
    weight, bias = _array(mx, op.weight), _array(mx, op.bias)
    return lambda x: mx.addmm(bias, x, weight.T)


def _norm(mx, op):
    weight, bias = _array(mx, op.weight), _array(mx, op.bias)
    epsilon = op.eps
    return lambda x: mx.fast.layer_norm(x, weight, bias, epsilon)


class _Layer:
    """One bidirectional SANM layer. Memory filters and attention share V."""

    def __init__(self, mx, layer):
        attn, ff = layer.self_attn, layer.feed_forward
        if (layer.training or not layer.normalize_before or layer.concat_after
                or (attn.h, attn.d_k) != (4, 128) or attn.pad_fn.padding != (5, 5)
                or attn.fsmn_block.weight.shape != (512, 1, 11)
                or type(ff.activation).__name__ != "ReLU"):
            raise ValueError("Unsupported acoustic layer")
        self.mx = mx
        self.residual = layer.in_size == layer.size
        self.before = _norm(mx, layer.norm1)
        self.after = _norm(mx, layer.norm2)
        self.qkv = _projection(mx, attn.linear_q_k_v)
        self.memory = _array(mx, attn.fsmn_block.weight).transpose(0, 2, 1)
        self.output = _projection(mx, attn.linear_out)
        self.expand = _projection(mx, ff.w_1)
        self.reduce = _projection(mx, ff.w_2)

    def __call__(self, x):
        mx = self.mx
        length = x.shape[0]
        q, k, v = mx.split(self.qkv(self.before(x)), 3, -1)
        memory = mx.conv1d(v[None], self.memory, groups=512, padding=5)[0] + v
        heads = (t.reshape(1, length, 4, 128).transpose(0, 2, 1, 3) for t in (q, k, v))
        mix = mx.fast.scaled_dot_product_attention(*heads, scale=128 ** -.5)
        context = self.output(mix.transpose(0, 2, 1, 3).reshape(length, 512)) + memory
        x = x + context if self.residual else context
        return x + self.reduce(mx.maximum(0., self.expand(self.after(x))))


class _Encoder:
    def __init__(self, mx, model):
        self.mx = mx
        self.stream = mx.new_stream(mx.gpu)
        enc = model.encoder
        self.position = enc.embed
        with mx.stream(self.stream):
            self.layers = [
                _Layer(mx, layer) for group in (enc.encoders0, enc.encoders) for layer in group
            ]
            self.layers.append(_norm(mx, enc.after_norm))
            self.layers.extend(_Layer(mx, layer) for layer in enc.tp_encoders)
            self.layers.append(_norm(mx, enc.tp_norm))
            self.classify = _projection(mx, model.ctc.ctc_lo)

    def __call__(self, signal, prefix):
        import numpy as np
        import torch

        mx = self.mx
        x = self.position(signal * (512 ** .5))
        # TF32 can shift a CTC peak by a frame. Scope full precision to
        # this thread only and finish evaluation before leaving the scope.
        with mx.stream(self.stream), mx.config.scoped_update(MLX_ENABLE_TF32=0):
            state = _array(mx, x[0])
            for layer in self.layers:
                state = layer(state)
            logits = self.classify(state[prefix:])
            mx.eval(logits)
            return torch.from_numpy(np.asarray(logits))


def _matches(actual, expected):
    import torch

    return (expected.shape == actual.shape and expected.dtype == actual.dtype
            and torch.isfinite(actual).all().item()
            and torch.allclose(expected, actual, atol=2e-3, rtol=0)
            and torch.equal(expected.argmax(-1), actual.argmax(-1)))


def prepare_encoder(model, predict):
    """Return a checked adapter or keep the CPU reader unchanged."""
    try:
        import mlx.core as mx
        import torch

        if (getattr(mx, "__version__", "") != "0.32.5" or mx.default_device() != mx.gpu
                or type(model.encoder).__module__ != "funasr.models.sense_voice.model"
                or type(model.encoder).__name__ != "SenseVoiceEncoderSmall"):
            return None
        with torch.inference_mode():
            reader = _Encoder(mx, model)
            rng = torch.Generator(device="cpu").manual_seed(206)
            signal = torch.randn(1, 141, 560, dtype=torch.float32, device="cpu", generator=rng)
            reference = predict(signal, torch.tensor([signal.size(1)], device="cpu"), 4)
            if _matches(reader(signal, 4), reference):
                logging.info("已启用 MLX 逐帧加速，数值自检通过")
                return reader
            logging.warning("逐帧加速结果与原模型不一致，使用 CPU 逐帧识别")
    except Exception:
        logging.exception("逐帧加速不可用，使用 CPU 逐帧识别")
    return None

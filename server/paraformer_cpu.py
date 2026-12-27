"""Short-sequence kernels for the Apple Silicon CPU draft recognizer."""

import logging

import torch
from torch import nn

_CHANNELS = 512
_KERNEL = 11
_MAX_STEPS = 16  # Includes right context and the final decoder flush.
_ENCODER_SHAPES = {(512, 512), (1536, 512), (2048, 512), (512, 2048), (1536, 560)}
_DOWN = (512, 2048)  # Decoder SANM feed-forward output has no bias.
_DECODER_SHAPES = {(512, 512), (2048, 512), (1024, 512), _DOWN}
# Decoder self-attention and feed-forward projections also see one-frame
# inputs. Do not transpose their entire weight matrix again on every token.
_MIXED_LENGTH_SHAPES = {(512, 512), (2048, 512), _DOWN}


class _StreamingLinear(nn.Linear):
    """Store the matrix in the order consumed by short X @ W.T operations."""

    def __init__(self, layer: nn.Linear, *, cache_native=False):
        # Avoid initializing a second set of random parameters. Keep the same
        # shape and values, with contiguous columns instead of contiguous rows.
        nn.Module.__init__(self)
        self.in_features = layer.in_features
        self.out_features = layer.out_features
        self.weight = nn.Parameter(
            layer.weight.detach().t().contiguous().t(), requires_grad=layer.weight.requires_grad
        )
        self.bias = layer.bias
        # A layout cache is an inference detail and must not enter state_dict.
        native = layer.weight.detach().clone() if cache_native else None
        self.register_buffer("_native", native, persistent=False)
        if cache_native:
            self._packed_ptr = self.weight.data_ptr()
            self._packed_version = self.weight._version
        self.train(layer.training)

    def native_rows(self):
        if (self._native is not None and self.weight.data_ptr() == self._packed_ptr
                and self.weight._version == self._packed_version):
            return self._native
        return self.weight.contiguous()

    def forward(self, x):
        if (not self.training and not torch.is_grad_enabled()
                and x.device.type == "cpu" and x.dtype == torch.float32):
            if (x.ndim == 3 and x.size(0) == 1 and 2 <= x.size(1) <= _MAX_STEPS
                    and x.is_contiguous()):
                return nn.functional.linear(x, self.weight, self.bias)
            # Single frames use a different reduction. Use cached rows only
            # until the parameter is replaced or updated (e.g. load_state_dict).
            return nn.functional.linear(x, self.native_rows(), self.bias)
        return nn.functional.linear(x, self.weight.contiguous(), self.bias)


@torch.no_grad()
def _linear_matches_native(layer: nn.Linear) -> bool:
    optimized = _StreamingLinear(layer)
    generator = torch.Generator(device="cpu").manual_seed(2026)
    inputs = torch.randn(1, _MAX_STEPS, layer.in_features, generator=generator,
                         dtype=torch.float32, device="cpu")
    for steps in range(2, _MAX_STEPS + 1):
        x = inputs[:, :steps]
        if not torch.equal(layer(x), optimized(x)):
            return False
    return True


def _optimize_linears(module, shapes, *, decoder=False) -> int:
    """Probe each shape before modifying a loaded stack."""
    if not isinstance(module, nn.Module) or module.training:
        return 0
    checked = {}
    count = 0
    for parent in module.modules():
        for name, layer in parent.named_children():
            if type(layer) is not nn.Linear or layer.training:
                continue
            weight = layer.weight
            shape = tuple(weight.shape)
            if (layer.bias is None) != (decoder and shape == _DOWN):
                continue
            if (shape not in shapes or weight.device.type != "cpu"
                    or weight.dtype != torch.float32 or not weight.is_contiguous()):
                continue
            try:
                if shape not in checked:
                    checked[shape] = _linear_matches_native(layer)
                if checked[shape]:
                    keep_native = decoder and shape in _MIXED_LENGTH_SHAPES
                    setattr(parent, name, _StreamingLinear(layer, cache_native=keep_native))
                    count += 1
            except RuntimeError as exc:
                logging.warning("线性层布局优化已跳过 %s：%s", shape, exc)
                checked[shape] = False
    return count


def optimize_encoder_linears(model: nn.Module) -> int:
    return _optimize_linears(getattr(model, "encoder", None), _ENCODER_SHAPES)


def optimize_decoder_linears(model: nn.Module) -> int:
    return _optimize_linears(getattr(model, "decoder", None), _DECODER_SHAPES, decoder=True)


def _filter(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # FunASR has already appended the cache and applied padding. View each
    # channel as a K x T matrix and apply all 512 filters in one dispatch.
    windows = x[0].unfold(-1, _KERNEL, 1).transpose(1, 2)
    return torch.bmm(weight, windows).transpose(0, 1)


class _StreamingFilter(nn.Module):
    def __init__(self, conv: nn.Conv1d, max_steps=_MAX_STEPS):
        super().__init__()
        self.weight = conv.weight
        self.max_steps = max_steps
        self.train(conv.training)

    def forward(self, x):
        if (
            not self.training and not torch.is_grad_enabled()
            and x.device.type == "cpu" and x.dtype == torch.float32
            and x.ndim == 3 and x.shape[:2] == (1, _CHANNELS)
            and 1 <= x.size(-1) - _KERNEL + 1 <= self.max_steps
        ):
            return _filter(x, self.weight)
        return nn.functional.conv1d(x, self.weight, groups=_CHANNELS)


def _compatible(layer):
    return (
        type(layer) is nn.Conv1d and not layer.training
        and layer.groups == layer.in_channels == layer.out_channels == _CHANNELS
        and layer.kernel_size == (_KERNEL,) and layer.bias is None
        and layer.stride == layer.dilation == (1,) and layer.padding == (0,)
        and layer.weight.device.type == "cpu" and layer.weight.dtype == torch.float32
    )


@torch.no_grad()
def _matches_native(conv: nn.Conv1d, max_steps=_MAX_STEPS) -> bool:
    # ATen may select different accumulation kernels depending on CPU and
    # sequence length. Probe once per model, without touching the global RNG.
    generator = torch.Generator(device="cpu").manual_seed(2026)
    x = torch.randn(1, _CHANNELS, _KERNEL + max_steps - 1,
                    device="cpu", dtype=torch.float32, generator=generator)
    for length in range(_KERNEL, x.size(-1) + 1):
        sample = x[..., :length]
        if not torch.equal(conv(sample), _filter(sample, conv.weight)):
            return False
    return True


def optimize_streaming_filters(model: nn.Module, *, max_steps=_MAX_STEPS) -> int:
    """Replace only the loaded model's compatible SANM memory filters."""
    if not isinstance(model, nn.Module):
        return 0
    targets = [m for m in model.modules() if _compatible(getattr(m, "fsmn_block", None))]
    if not targets:
        return 0
    try:
        if not _matches_native(targets[0].fsmn_block, max_steps):
            return 0
    except RuntimeError as exc:
        logging.warning("短卷积自检失败，保留原始卷积：%s", exc)
        return 0
    for module in targets:
        module.fsmn_block = _StreamingFilter(module.fsmn_block, max_steps)
    return len(targets)

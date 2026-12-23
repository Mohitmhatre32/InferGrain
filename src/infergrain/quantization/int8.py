"""Symmetric per-output-row INT8 storage with transparent FP32 computation."""

import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import save_model
from torch import Tensor, nn
from torch.nn import functional as F

from infergrain.models.gpt2 import GPT2


@torch.no_grad()
def quantize(weight: Tensor) -> tuple[Tensor, Tensor]:
    """Encode each finite FP32 row with signed codes and a positive scale."""
    if (
        weight.ndim != 2
        or not weight.numel()
        or weight.dtype != torch.float32
        or weight.device.type != "cpu"
        or not torch.isfinite(weight).all()
    ):
        raise ValueError("expected a nonempty finite CPU float32 matrix")
    peak = weight.abs().amax(dim=1, keepdim=True)
    scales = peak / 127
    # A subnormal peak may underflow on division. Zero rows use unit scale.
    scales = torch.where(scales == 0, peak, scales)
    scales = torch.where(peak == 0, 1.0, scales)
    # Rounding at the maximum FP32 value must not overflow during reconstruction.
    scales = torch.where(
        torch.isinf(scales * 127), torch.nextafter(scales, torch.zeros_like(scales)), scales
    )
    codes = (weight / scales).round().clamp_(-127, 127).to(torch.int8)
    return codes, scales


def dequantize(codes: Tensor, scales: Tensor) -> Tensor:
    """Broadcast one scale per output row into a temporary FP32 matrix."""
    return codes.float().mul_(scales)


class Int8Linear(nn.Module):
    """Store only codes, scales and the original optional bias between calls."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        codes, scales = quantize(linear.weight)
        self.register_buffer("codes", codes)
        self.register_buffer("scales", scales)
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, dequantize(self.codes, self.scales), self.bias)


def quantize_model(model: GPT2) -> GPT2:
    """Convert the four projections per block on a private copy, preserving tying."""
    result = deepcopy(model)
    for block in result.h:
        for module, name in (
            (block.attn, "c_attn"),
            (block.attn, "c_proj"),
            (block.mlp, "c_fc"),
            (block.mlp, "c_proj"),
        ):
            source = getattr(module, name)
            if not isinstance(source, nn.Linear):
                raise TypeError("expected an unquantized GPT-2 model")
            setattr(module, name, Int8Linear(source))
    return result.eval()


def storage_bytes(model: GPT2) -> int:
    """Count persistent tensor storage once, including scales and tied parameters."""
    storages = {
        t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
        for t in model.state_dict().values()
    }
    return sum(storages.values())


def save_int8(model: GPT2, path: Path, *, revision: str) -> None:
    """Write a local safetensors snapshot with a versioned description."""
    layers = {
        name: {
            "original_shape": list(layer.codes.shape),
            "group_size": layer.codes.size(1),
            "scale_shape": list(layer.scales.shape),
        }
        for name, layer in model.named_modules()
        if isinstance(layer, Int8Linear)
    }
    if len(layers) != 4 * model.config.layers or not revision:
        raise ValueError("expected a quantized GPT-2 model and source revision")
    info = {
        "schema_version": 1,
        "revision": revision,
        "architecture": "gpt2",
        "config": asdict(model.config),
        "layers": layers,
        "scale_dtype": "float32",
        "encoding": "symmetric signed int8 [-127,127] per output row",
        "nibble_order": None,
    }
    save_model(model, str(path), metadata={"infergrain": json.dumps(info)})

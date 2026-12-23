"""Group-wise weight-only GPT-2 projections, low nibble first, FP32 arithmetic."""

import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_model
from torch import Tensor, nn
from torch.nn import functional as F

from infergrain.models.gpt2 import GPT2


def _positive(value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError("expected a positive integer width or group size")


def _matrix(x: Tensor, dtype: torch.dtype) -> None:
    if x.dtype != dtype or x.device.type != "cpu" or x.ndim != 2 or not x.numel():
        raise ValueError(f"expected a nonempty CPU matrix of dtype {dtype}")


def pack(codes: Tensor) -> Tensor:
    """Store pairs of signed two's-complement codes in one uint8 byte per pair."""
    _matrix(codes, torch.int8)
    if codes.min() < -8 or codes.max() > 7:
        raise ValueError("signed INT4 codes must be in [-8,7]")
    if codes.size(1) % 2:
        codes = F.pad(codes, (0, 1))
    return ((codes[:, ::2] & 15) | (codes[:, 1::2] << 4)).to(torch.uint8)


def _decode(packed: Tensor, width: int) -> Tensor:
    # Signed right shift replicates the sign bit of each nibble.
    signed = packed.view(torch.int8)
    pairs = torch.stack(((signed << 4) >> 4, signed >> 4), dim=-1)
    return pairs.flatten(1)[:, :width]


def unpack(packed: Tensor, width: int) -> Tensor:
    """Recover signed rows, removing only the unused final high nibble."""
    _matrix(packed, torch.uint8)
    _positive(width)
    if packed.size(1) != (width + 1) // 2 or (width % 2 and (packed[:, -1] >> 4).any()):
        raise ValueError("invalid packed width or nonzero unused nibble")
    return _decode(packed, width)


@torch.no_grad()
def quantize(weight: Tensor, group_size: int = 32) -> tuple[Tensor, Tensor]:
    """Zero-pad each row to complete its final group, then symmetrically quantize."""
    _matrix(weight, torch.float32)
    _positive(group_size)
    if not torch.isfinite(weight).all():
        raise ValueError("expected finite weights")
    rows, width = weight.shape
    groups = F.pad(weight, (0, -width % group_size)).reshape(rows, -1, group_size)
    peak = groups.abs().amax(dim=2)
    scales = peak / 7
    scales = torch.where(scales == 0, peak, scales)
    scales = torch.where(peak == 0, 1.0, scales)
    scales = torch.where(
        torch.isinf(scales * 7), torch.nextafter(scales, torch.zeros_like(scales)), scales
    )
    codes = (groups / scales.unsqueeze(-1)).round().clamp_(-7, 7).to(torch.int8)
    return pack(codes.flatten(1)), scales


def _validate(packed: Tensor, scales: Tensor, width: int, group_size: int) -> None:
    _positive(width)
    _positive(group_size)
    _matrix(packed, torch.uint8)
    _matrix(scales, torch.float32)
    count = (width + group_size - 1) // group_size
    if (
        scales.shape != (packed.size(0), count)
        or not torch.isfinite(scales * 7).all()
        or (scales <= 0).any()
    ):
        raise ValueError("invalid INT4 scale shape or value")
    codes = unpack(packed, count * group_size)
    if (codes == -8).any() or codes[:, width:].any():
        raise ValueError("reserved symmetric code or nonzero group padding")


def _restore(packed: Tensor, scales: Tensor, width: int, group_size: int) -> Tensor:
    codes = _decode(packed, scales.size(1) * group_size)
    groups = codes.reshape(*scales.shape, group_size).float()
    return groups.mul_(scales.unsqueeze(-1)).flatten(1)[:, :width]


def dequantize(packed: Tensor, scales: Tensor, width: int, group_size: int = 32) -> Tensor:
    """Validate externally provided data and reconstruct the original row width."""
    _validate(packed, scales, width, group_size)
    return _restore(packed, scales, width, group_size)


class Int4Linear(nn.Module):
    """Decode validated packed weights temporarily for each FP32 linear operation."""

    def __init__(self, linear: nn.Linear, group_size: int) -> None:
        super().__init__()
        self.width = linear.in_features
        self.group_size = group_size
        codes, scales = quantize(linear.weight, group_size)
        self.register_buffer("codes", codes)
        self.register_buffer("scales", scales)
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())

    def forward(self, x: Tensor) -> Tensor:
        weight = _restore(self.codes, self.scales, self.width, self.group_size)
        return F.linear(x, weight, self.bias)


def quantize_model(model: GPT2, group_size: int = 32) -> GPT2:
    """Convert a private copy of all block projections, preserving output tying."""
    _positive(group_size)
    result = deepcopy(model)
    for block in result.h:
        for parent, name in (
            (block.attn, "c_attn"),
            (block.attn, "c_proj"),
            (block.mlp, "c_fc"),
            (block.mlp, "c_proj"),
        ):
            source = getattr(parent, name)
            if not isinstance(source, nn.Linear):
                raise TypeError("expected unquantized GPT-2 projections")
            setattr(parent, name, Int4Linear(source, group_size))
    return result.eval()


def _metadata(model: GPT2, revision: str) -> dict:
    layers = {}
    sizes = set()
    for name, layer in model.named_modules():
        if isinstance(layer, Int4Linear):
            sizes.add(layer.group_size)
            layers[name] = {
                "original_shape": [layer.codes.size(0), layer.width],
                "padding": -layer.width % layer.group_size,
                "scale_shape": list(layer.scales.shape),
                "packed_shape": list(layer.codes.shape),
            }
    if len(sizes) != 1 or len(layers) != 4 * model.config.layers or not revision:
        raise ValueError("expected uniformly grouped INT4 GPT-2 and revision")
    return {
        "schema_version": 1,
        "revision": revision,
        "architecture": "gpt2",
        "config": asdict(model.config),
        "layers": layers,
        "scale_dtype": "float32",
        "group_size": sizes.pop(),
        "encoding": "two's complement symmetric [-7,7]",
        "nibble_order": "low first",
    }


def save_int4(model: GPT2, path: Path, *, revision: str) -> None:
    """Store a local versioned snapshot with explicit group padding."""
    info = _metadata(model, revision)
    save_model(model, str(path), metadata={"infergrain": json.dumps(info)})


def load_int4(model: GPT2, path: Path, *, revision: str) -> GPT2:
    """Restore into a private copy of a matching local model after format checks."""
    with safe_open(path, framework="pt", device="cpu") as file:
        metadata = file.metadata() or {}
        info = json.loads(metadata.get("infergrain", metadata.get("nanoinfer", "{}")))
        if not isinstance(info, dict) or info.get("revision") != revision:
            raise ValueError("missing or mismatched INT4 source revision")
        size = info.get("group_size")
        _positive(size)
        # Check the file dimensions before using a metadata value to size any padding.
        names = file.keys()
        for name, layer in model.h.named_modules():
            if isinstance(layer, nn.Linear):
                key = f"h.{name}.codes"
                groups = (layer.in_features + size - 1) // size
                shape = [layer.out_features, (groups * size + 1) // 2]
                if key not in names or file.get_slice(key).get_shape() != shape:
                    raise ValueError(f"invalid packed dimensions for {key}")
        result = quantize_model(model, size)
        if info != _metadata(result, revision):
            raise ValueError("invalid INT4 schema or layer metadata")
        state = {k: file.get_tensor(k) for k in names}
    # safetensors stores one of the two tied weights.
    for name, alias in (("wte.weight", "lm_head.weight"), ("lm_head.weight", "wte.weight")):
        if name not in state and alias in state:
            state[name] = state[alias]
    expected = result.state_dict()
    if state.keys() != expected.keys() or any(
        t.shape != expected[k].shape or t.dtype != expected[k].dtype or not torch.isfinite(t).all()
        for k, t in state.items()
    ):
        raise ValueError("invalid INT4 snapshot tensors")
    if not torch.equal(state["wte.weight"], state["lm_head.weight"]):
        raise ValueError("inconsistent tied weights")
    for name, layer in result.named_modules():
        if isinstance(layer, Int4Linear):
            _validate(state[name + ".codes"], state[name + ".scales"], layer.width, size)
    result.load_state_dict(state, strict=True)
    return result

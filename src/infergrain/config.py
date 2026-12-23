"""Dimensions for the CPU GPT-2 forward pass."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GPT2Config:
    """Defaults match the Phase 1A tiny fixture."""

    vocab_size: int = 64
    width: int = 32
    heads: int = 4
    layers: int = 2
    positions: int = 32

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")

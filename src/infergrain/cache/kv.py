"""Request-local key and value tensors, one pair per transformer block."""

from dataclasses import dataclass

from torch import Tensor

LayerKV = tuple[Tensor, Tensor]


@dataclass
class KVCache:
    """Keep the completed prefix for one sequence and one model."""

    layers: tuple[LayerKV, ...] = ()

    @property
    def length(self) -> int:
        """Count forwarded positions, excluding a just-predicted token."""
        return self.layers[0][0].size(2) if self.layers else 0

    def reset(self) -> None:
        """Release all layer tensors before starting another sequence."""
        self.layers = ()

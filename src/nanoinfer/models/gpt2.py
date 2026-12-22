"""Single-sequence GPT-2 inference using PyTorch tensor operations."""

import math

import torch
from torch import Tensor, nn

from nanoinfer.config import GPT2Config


def gelu_new(x: Tensor) -> Tensor:
    """GPT-2's tanh approximation to GELU."""
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x.pow(3))))


class CausalAttention(nn.Module):
    """Mix past and present values independently in each head."""

    def __init__(self, config: GPT2Config) -> None:
        super().__init__()
        self.heads = config.heads
        self.head_dim = config.width // config.heads
        self.c_attn = nn.Linear(config.width, 3 * config.width)
        self.c_proj = nn.Linear(config.width, config.width)

    def _split_heads(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = self.c_attn(x).chunk(3, dim=-1)
        query, key, value = map(self._split_heads, (q, k, v))
        scores = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Rows are queries. A later key (column) must receive zero probability.
        positions = torch.arange(x.size(1), device=x.device)
        future = positions[None, :] > positions[:, None]
        probabilities = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
        context = probabilities @ value
        merged = context.transpose(1, 2).reshape_as(x)
        return self.c_proj(merged)


class MLP(nn.Module):
    """Transform each token separately through a fourfold expansion."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.c_fc = nn.Linear(width, 4 * width)
        self.c_proj = nn.Linear(4 * width, width)

    def forward(self, x: Tensor) -> Tensor:
        return self.c_proj(gelu_new(self.c_fc(x)))


class Block(nn.Module):
    """Normalize before each branch and add its output to the residual stream."""

    def __init__(self, config: GPT2Config) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.width, eps=1e-5)
        self.attn = CausalAttention(config)
        self.ln_2 = nn.LayerNorm(config.width, eps=1e-5)
        self.mlp = MLP(config.width)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class GPT2(nn.Module):
    """Map one unpadded sequence of token IDs to per-position vocabulary logits."""

    def __init__(self, config: GPT2Config) -> None:
        super().__init__()
        self.config = config
        with torch.device("cpu"):
            self.wte = nn.Embedding(config.vocab_size, config.width)
            self.wpe = nn.Embedding(config.positions, config.width)
            self.h = nn.ModuleList(Block(config) for _ in range(config.layers))
            self.ln_f = nn.LayerNorm(config.width, eps=1e-5)
            self.lm_head = nn.Linear(config.width, config.vocab_size, bias=False)
        self.float()
        self.lm_head.weight = self.wte.weight
        self.eval()

    def _validate(self, ids: Tensor) -> None:
        if ids.ndim != 2 or ids.size(0) != 1:
            raise ValueError("expected token IDs with shape [1, T]")
        if not 1 <= ids.size(1) <= self.config.positions:
            raise ValueError(f"sequence length must be in [1, {self.config.positions}]")
        if ids.dtype != torch.int64 or ids.device.type != "cpu":
            raise ValueError("expected int64 token IDs on CPU")
        if any(p.dtype != torch.float32 or p.device.type != "cpu" for p in self.parameters()):
            raise ValueError("expected float32 parameters on CPU")
        if ids.min() < 0 or ids.max() >= self.config.vocab_size:
            raise ValueError(f"token IDs must be in [0, {self.config.vocab_size - 1}]")

    @torch.inference_mode()
    @torch.autocast("cpu", enabled=False)
    def forward(self, ids: Tensor) -> Tensor:
        """Return [1, T, vocab_size] scores before vocabulary softmax."""
        self._validate(ids)
        positions = torch.arange(ids.size(1), device=ids.device).unsqueeze(0)
        x = self.wte(ids) + self.wpe(positions)
        for block in self.h:
            x = block(x)
        return self.lm_head(self.ln_f(x))

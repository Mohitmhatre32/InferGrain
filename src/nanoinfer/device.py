"""FP32 inference device policy for local checkpoints."""

import logging
import re

import torch


def resolve_device(request: str) -> torch.device:
    """Prefer the current CUDA device for auto. Never downgrade an explicit request."""
    if request == "cpu":
        return torch.device("cpu")
    if not isinstance(request, str) or not re.fullmatch(r"auto|cuda(?::[0-9]+)?", request):
        raise ValueError("device must be auto, cpu, cuda or cuda:N")
    try:
        if not torch.cuda.is_available():
            if request == "auto":
                return torch.device("cpu")
            raise ValueError("CUDA unavailable. Use device='cpu' or check the GPU and PyTorch build.")
        index = int(request.split(":")[1]) if ":" in request else torch.cuda.current_device()
        count = torch.cuda.device_count()
    except RuntimeError as exc:
        if request != "auto":
            raise
        logging.getLogger(__name__).warning("CUDA initialization failed, using CPU: %s", exc)
        return torch.device("cpu")
    if index >= count:
        raise ValueError(f"CUDA device index {index} is unavailable")
    return torch.device("cuda", index)

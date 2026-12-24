"""Cross-OS hardware dispatcher (CUDA -> MPS -> CPU, zero hardcoded CUDA calls, K12)."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def select_device(prefer: str | None = None) -> torch.device:
    """Select best available torch device without hardcoding CUDA."""
    choice = (prefer or os.environ.get("CRYSTALIS_DEVICE", "auto")).lower()
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if choice == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_linalg64(tensor: torch.Tensor) -> torch.Tensor:
    """Promote tensor to CPU float64 for numerically sensitive linear algebra (MPS-safe)."""
    return tensor.detach().cpu().to(dtype=torch.float64)


def restore_device(
    tensor: torch.Tensor,
    target_device: torch.device,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Move tensor back to target device, downcasting float64 -> float32 on MPS."""
    out_dtype = dtype if dtype is not None else tensor.dtype
    if target_device.type == "mps" and out_dtype == torch.float64:
        out_dtype = torch.float32
    return tensor.to(device=target_device, dtype=out_dtype)


def seed_everything(seed: int) -> np.random.Generator:
    """Deterministically seed Python, NumPy, and PyTorch RNGs (U7)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return np.random.default_rng(seed)


def device_summary() -> dict[str, object]:
    """Report runtime hardware capabilities."""
    active = select_device()
    return {
        "active_device": str(active),
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": bool(torch.backends.mps.is_available()),
        "torch_version": torch.__version__,
    }

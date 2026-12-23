"""Deterministic, domain-independent seeding utilities for data generation."""

from __future__ import annotations

import hashlib
import os
import random
import struct
from typing import Any, Dict, List

UINT32_MAX = 0xFFFFFFFF
_SEED_DOMAIN_TAG = b"deducing.split_seed.v1\x00"


def _validate_int_in_range(value: Any, name: str, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__qualname__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


def _pack_lp(data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + data


def set_global_seed(seed: int, deterministic_cuda: bool = True) -> Dict[str, Any]:
    """Seed Python, hash seed env, and (if installed) NumPy and PyTorch.

    Note: ``PYTHONHASHSEED`` controls hash randomization at interpreter startup;
    setting it here records the canonical seed for child processes as well.
    """
    seed_val = _validate_int_in_range(seed, "seed", 0, UINT32_MAX)

    os.environ["PYTHONHASHSEED"] = str(seed_val)
    random.seed(seed_val)

    status: Dict[str, Any] = {
        "seed": seed_val,
        "python_random": True,
        "pythonhashseed": str(seed_val),
        "numpy": False,
        "torch": False,
        "cuda": False,
        "deterministic_cuda": bool(deterministic_cuda),
    }

    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        np = None
    if np is not None:
        np.random.seed(seed_val)
        status["numpy"] = True

    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        torch = None
    if torch is not None:
        torch.manual_seed(seed_val)
        status["torch"] = True

        cuda_mod = getattr(torch, "cuda", None)
        cuda_available = bool(cuda_mod is not None and cuda_mod.is_available())
        if cuda_available:
            cuda_mod.manual_seed_all(seed_val)
            status["cuda"] = True

        if deterministic_cuda:
            if cuda_available:
                os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            backends = getattr(torch, "backends", None)
            cudnn = getattr(backends, "cudnn", None) if backends is not None else None
            if cudnn is not None:
                cudnn.deterministic = True
                cudnn.benchmark = False

    return status


def derive_split_seed(master_seed: int, split_name: str, index: int = 0) -> int:
    """Derive an independent uint32 seed via domain-separated SHA-256 hashing.

    Uses length-prefixed framing so ``(split_name, index)`` pairs cannot collide
    across delimiter boundaries and split streams are invariant to generation order.
    """
    master_val = _validate_int_in_range(master_seed, "master_seed", 0)
    if not isinstance(split_name, str) or not split_name.strip():
        raise ValueError("split_name must be a non-empty string")
    idx_val = _validate_int_in_range(index, "index", 0)

    hasher = hashlib.sha256()
    hasher.update(_SEED_DOMAIN_TAG)
    hasher.update(_pack_lp(str(master_val).encode("ascii")))
    hasher.update(_pack_lp(split_name.encode("utf-8")))
    hasher.update(_pack_lp(str(idx_val).encode("ascii")))

    digest = hasher.digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def derive_seed_sequence(master_seed: int, split_name: str, count: int) -> List[int]:
    """Derive ``count`` independent uint32 seeds for a named split."""
    n = _validate_int_in_range(count, "count", 0)
    return [derive_split_seed(master_seed, split_name, index=i) for i in range(n)]

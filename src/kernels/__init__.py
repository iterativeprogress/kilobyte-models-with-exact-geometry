"""Domain-agnostic bare-metal Metriplectic Clifford v2 kernels and audit harnesses."""

from __future__ import annotations

import platform
from pathlib import Path

CL30_V2_S: int = 16
CL30_V2_K_MAX: int = 64
CL30_V2_PARAMS_COUNT: int = 1104
CL30_V2_PARAMS_BYTES: int = 4416

ELF_WEIGHTS_SECTION: str = ".rodata.cl_v2_weights"
MACHO_WEIGHTS_SEGMENT: str = "__TEXT"
MACHO_WEIGHTS_SECTION: str = "__rodata_clv2"

KERNELS_DIR: Path = Path(__file__).resolve().parent


def default_cpu_lib_path() -> Path:
    """Return the platform-specific compiled CPU shared library path."""
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    return KERNELS_DIR / f"libcl30_v2{ext}"


def default_cuda_lib_path() -> Path:
    """Return the compiled Hopper sm_90 CUDA shared library path."""
    return KERNELS_DIR / "libcl30_v2_cuda.so"


__all__ = [
    "CL30_V2_S",
    "CL30_V2_K_MAX",
    "CL30_V2_PARAMS_COUNT",
    "CL30_V2_PARAMS_BYTES",
    "ELF_WEIGHTS_SECTION",
    "MACHO_WEIGHTS_SEGMENT",
    "MACHO_WEIGHTS_SECTION",
    "KERNELS_DIR",
    "default_cpu_lib_path",
    "default_cuda_lib_path",
]

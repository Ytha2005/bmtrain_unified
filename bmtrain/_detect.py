"""Platform / backend detection for BMTrain unified package.

Resolution order:

1. ``BMTRAIN_BACKEND`` environment variable (highest priority).
2. Auto-probe well-known torch device extensions, in this order:
   - ``torch_mlu``       -> mlu      (Cambricon)
   - ``torch_sdaa``      -> sdaa     (Taichu / 太初)
   - ``torch_muxi``      -> muxi     (沐曦)
   - iluvatar marker     -> tianshu  (天数)
   - ``torch.cuda``      -> cuda     (NVIDIA / generic CUDA)
3. Raise ``RuntimeError`` if nothing usable is found.

Recognised aliases (case-insensitive)::

    cuda        -> cuda
    nv|nvidia   -> cuda
    mlu|cambricon -> mlu
    sdaa|taichu|tecorigin -> sdaa
    muxi|maca   -> muxi
    iluvatar|tianshu|ivcore -> tianshu
"""

from __future__ import annotations

import importlib
import os
from typing import Optional

SUPPORTED_BACKENDS = ("cuda", "mlu", "muxi", "sdaa", "tianshu")

_ALIASES = {
    "cuda": "cuda",
    "nv": "cuda",
    "nvidia": "cuda",
    "a100": "cuda",
    "h100": "cuda",
    "mlu": "mlu",
    "cambricon": "mlu",
    "muxi": "muxi",
    "maca": "muxi",
    "metax": "muxi",
    "sdaa": "sdaa",
    "taichu": "sdaa",
    "tecorigin": "sdaa",
    "tianshu": "tianshu",
    "iluvatar": "tianshu",
    "ivcore": "tianshu",
}


def _normalize(name: str) -> str:
    key = name.strip().lower()
    if key in SUPPORTED_BACKENDS:
        return key
    if key in _ALIASES:
        return _ALIASES[key]
    raise ValueError(
        f"Unknown BMTrain backend '{name}'. "
        f"Supported: {', '.join(SUPPORTED_BACKENDS)}"
    )


def _has_module(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except Exception:
        return False


def _probe_iluvatar() -> bool:
    """Iluvatar (tianshu) ships a CUDA-compatible toolchain. We treat
    presence of ``ixsmi`` / ``corex`` markers as the deciding signal."""
    if os.environ.get("COREX_VERSION"):
        return True
    for path in ("/usr/local/corex", "/opt/sw_home/local/cuda"):
        if os.path.isdir(path):
            return True
    return False


def _probe_muxi() -> bool:
    if os.environ.get("MACA_PATH"):
        return True
    for path in ("/opt/maca", "/root/cu-bridge"):
        if os.path.isdir(path):
            return True
    return False


def _probe_sdaa() -> bool:
    if os.environ.get("SDAA_HOME"):
        return True
    if os.path.isdir("/opt/tecoai"):
        return True
    return _has_module("torch_sdaa")


def _probe_cuda() -> bool:
    try:
        import torch  # noqa: F401

        return torch.cuda.is_available()
    except Exception:
        return False


def detect(explicit: Optional[str] = None) -> str:
    """Return the backend name to use.

    ``explicit`` (or ``BMTRAIN_BACKEND`` env var) overrides auto-probing.
    """
    forced = explicit or os.environ.get("BMTRAIN_BACKEND")
    if forced:
        return _normalize(forced)

    if _has_module("torch_mlu"):
        return "mlu"
    if _probe_sdaa():
        return "sdaa"
    if _probe_muxi():
        return "muxi"
    if _probe_iluvatar():
        return "tianshu"
    if _probe_cuda():
        return "cuda"

    raise RuntimeError(
        "BMTrain could not auto-detect a hardware backend. "
        "Set BMTRAIN_BACKEND to one of: "
        + ", ".join(SUPPORTED_BACKENDS)
    )

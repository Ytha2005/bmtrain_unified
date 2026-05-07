"""Unified BMTrain entry point.

This single Python package supports several hardware backends (NVIDIA CUDA,
Cambricon MLU, Tecorigin SDAA, MetaX MUXI, Iluvatar Tianshu, ...).  At
import time we:

1. Pick a backend (env var ``BMTRAIN_BACKEND`` or auto-probe, see
   :mod:`bmtrain._detect`).
2. Make sure the backend's native ``C`` extension is built — running
   ``cmake`` once in ``~/.cache/bmtrain/<backend>/`` if needed
   (see :mod:`bmtrain._jit`).
3. Import that backend subpackage and re-export its public names so user
   code that says ``import bmtrain`` / ``from bmtrain.nn import X`` keeps
   working unchanged.

To skip auto-probe, set the environment before any ``import bmtrain``::

    export BMTRAIN_BACKEND=mlu      # or cuda / tianshu / muxi / sdaa
    export BMTRAIN_REBUILD=1        # force rebuild
    export BMTRAIN_VERBOSE=1        # stream cmake / build logs

The currently active backend name is exposed as ``bmtrain.__backend__``.
"""

from __future__ import annotations

import importlib
import sys as _sys

from . import _detect, _jit

__backend__: str = _detect.detect()

_jit.ensure_built(__backend__)

_backend_pkg = importlib.import_module(f"bmtrain._backends.{__backend__}")

# Subpackages each backend may carry. Whichever ones actually exist will be
# aliased into ``bmtrain.<sub>`` so existing user imports keep working
# (``from bmtrain.nn import ...``, ``import bmtrain.optim`` etc.).
_CANDIDATE_SUBPACKAGES = (
    "benchmark",
    "distributed",
    "inspect",
    "loss",
    "lr_scheduler",
    "nccl",
    "cncl",
    "tccl",
    "nn",
    "optim",
    "pipe",
    "debug",
)

# Leaf (single-file) modules that the upstream OpenBMB/BMTrain layout exposes
# directly under ``bmtrain.*``.  We re-alias them here so user code that does
# ``from bmtrain.global_var import config`` (the upstream pattern) keeps
# working unchanged on the unified package.
_CANDIDATE_LEAF_MODULES = (
    "global_var",
    "synchronize",
    "utils",
    "store",
    "init",
    "param_init",
    "parameter",
    "layer",
    "hook_func",
    "zero_context",
    "block_layer",
    "wrapper",
    "pipe_layer",
)


def _alias_subpackages() -> None:
    # Sub-packages get aliased both as ``bmtrain.<sub>`` and as a top-level
    # attribute so ``import bmtrain.optim`` and ``bmtrain.optim`` both work.
    for sub in _CANDIDATE_SUBPACKAGES:
        full = f"bmtrain._backends.{__backend__}.{sub}"
        try:
            mod = importlib.import_module(full)
        except ImportError:
            continue
        _sys.modules[f"bmtrain.{sub}"] = mod
        globals()[sub] = mod

    # Leaf modules are only published into ``sys.modules`` so user code that
    # writes ``from bmtrain.global_var import config`` still works, but we
    # do **not** shadow function names re-exported by the backend (e.g.
    # ``bmt.synchronize`` should remain the function, not the module).
    for sub in _CANDIDATE_LEAF_MODULES:
        full = f"bmtrain._backends.{__backend__}.{sub}"
        try:
            mod = importlib.import_module(full)
        except ImportError:
            continue
        _sys.modules[f"bmtrain.{sub}"] = mod


def _reexport_public_names() -> None:
    """Copy every public attribute of the backend package onto ``bmtrain``."""
    for name in dir(_backend_pkg):
        if name.startswith("_"):
            continue
        if name in globals():
            continue
        globals()[name] = getattr(_backend_pkg, name)


_alias_subpackages()
_reexport_public_names()

# Expose the C extension at the legacy location ``bmtrain.C`` as well.
try:
    C = importlib.import_module(f"bmtrain._backends.{__backend__}.C")
    _sys.modules["bmtrain.C"] = C
except ImportError:
    pass


def get_backend() -> str:
    """Return the active backend name (``cuda`` / ``mlu`` / ...)."""
    return __backend__


__all__ = ["__backend__", "get_backend", *(n for n in globals() if not n.startswith("_"))]

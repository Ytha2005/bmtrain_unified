"""Backend python-layer import smoke test (skipping JIT build + C ext).

We pre-install a stub for ``bmtrain._jit`` *before* importing ``bmtrain``
so the ``__init__.py`` doesn't trigger the real cmake build.  We also
fake the C extension module and any hardware torch wrappers each backend
imports at module load.

This isolates the test to the relative-import / module-path fixes:
``[OK]`` means the Python layer of the backend can fully import without
any circular-import or missing-attribute errors, regardless of whether
the real CUDA/MLU/SDAA/MUXI/TIANSHU SDK is installed.
"""
import os
import sys
import types

BACKENDS = ("cuda", "mlu", "muxi", "sdaa", "tianshu")


def install_jit_stub():
    """Replace ``bmtrain._jit`` with a no-op stub so importing bmtrain
    does not trigger the real cmake build."""
    if "bmtrain._jit" in sys.modules:
        return
    m = types.ModuleType("bmtrain._jit")
    m.ensure_built = lambda *a, **kw: "<stubbed>"
    sys.modules["bmtrain._jit"] = m


def install_fake_C(backend_name):
    pkg = f"bmtrain._backends.{backend_name}.C"
    m = types.ModuleType(pkg)

    def _missing(*a, **kw):
        raise RuntimeError("fake C extension - call site not exercised")

    for sym in (
        "is_bf16_supported",
        "has_nan_inf_fp16_launcher",
        "has_nan_inf_bf16_launcher",
        "fused_cross_entropy_forward_fp16",
        "fused_cross_entropy_forward_bf16",
        "fused_cross_entropy_forward_fp32",
        "fused_cross_entropy_backward_fp16",
        "fused_cross_entropy_backward_bf16",
        "fused_cross_entropy_backward_fp32",
        "fused_cross_entropy_inplace_forward_fp16",
        "fused_cross_entropy_inplace_forward_bf16",
        "fused_cross_entropy_inplace_forward_fp32",
        "f_adam",
        "f_adam_fp32",
        "adam_cpu",
        "adam_cpu_fp32",
        "ncclGetUniqueId",
        "ncclCommInitRank",
        "ncclCommDestroy",
        "ncclSend",
        "ncclRecv",
        "ncclAllReduce",
        "ncclAllGather",
        "ncclReduceScatter",
        "ncclBroadcast",
        "ncclGroupStart",
        "ncclGroupEnd",
    ):
        setattr(m, sym, _missing)
    sys.modules[pkg] = m


def stub(name):
    if name in sys.modules:
        return
    sys.modules[name] = types.ModuleType(name)


def stub_hardware_torch(backend):
    if backend == "mlu":
        stub("torch_mlu")
    elif backend == "sdaa":
        stub("torch_sdaa")


def reset_bmtrain():
    for k in list(sys.modules):
        if k == "bmtrain" or k.startswith("bmtrain."):
            del sys.modules[k]


def main():
    failures = []
    for be in BACKENDS:
        os.environ["BMTRAIN_BACKEND"] = be
        reset_bmtrain()
        stub_hardware_torch(be)
        install_jit_stub()  # MUST happen before `import bmtrain`
        install_fake_C(be)
        try:
            __import__(f"bmtrain._backends.{be}")
            # also exercise the public re-export path
            import importlib
            bmt = importlib.import_module("bmtrain")
            assert bmt.__backend__ == be, f"backend mismatch: {bmt.__backend__}"
            assert hasattr(bmt, "DistributedModule"), "DistributedModule missing"
            assert callable(getattr(bmt, "synchronize", None)), "synchronize not callable"
            print(f"[OK]    bmtrain._backends.{be}")
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            print(f"[FAIL]  bmtrain._backends.{be}: {type(e).__name__}: {e}")
            print(tb)
            failures.append((be, e))

    if failures:
        print(f"---- FAILURES: {len(failures)} ----")
        sys.exit(1)
    print("---- ALL BACKEND IMPORT CHAINS LOAD CLEAN (Python layer OK) ----")


if __name__ == "__main__":
    main()

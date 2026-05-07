"""Runtime CMake build for the per-backend ``C`` Python extension.

Each backend ships its own ``CMakeLists.txt`` + ``csrc/`` (an exact copy of
the original platform-specific build).  On first import we:

1. Locate the backend dir at ``bmtrain/_backends/<backend>``.
2. If a built ``C.*.so`` already lives next to that backend's
   ``__init__.py``, do nothing.
3. Else run ``cmake`` + ``cmake --build`` inside a per-backend cache dir
   (``$BMTRAIN_BUILD_DIR`` or ``~/.cache/bmtrain/<backend>/<py-tag>``)
   and copy the produced ``C.*.so`` into the backend dir, so the
   normal ``import bmtrain._backends.<backend>.C`` succeeds.

The compiler invocation is intentionally identical to the legacy
``setup.py``: same ``-DPYTHON_EXECUTABLE``, ``-DPYTHON_VERSION``,
``-DPython_ROOT_DIR``, ``-DCMAKE_LIBRARY_OUTPUT_DIRECTORY`` arguments,
so the existing per-platform CMakeLists files keep working untouched.

Set ``BMTRAIN_REBUILD=1`` to force a rebuild.
Set ``BMTRAIN_VERBOSE=1`` to stream cmake / build output to stdout.
"""

from __future__ import annotations

import glob
import hashlib
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import List, Optional

_BACKENDS_DIR = Path(__file__).resolve().parent / "_backends"


def _backend_dir(backend: str) -> Path:
    p = _BACKENDS_DIR / backend
    if not p.is_dir():
        raise RuntimeError(f"backend dir missing: {p}")
    if not (p / "CMakeLists.txt").is_file():
        raise RuntimeError(f"CMakeLists.txt missing for backend '{backend}'")
    return p


def _existing_so(backend_dir: Path) -> Optional[Path]:
    matches = sorted(backend_dir.glob("C.*.so"))
    if matches:
        return matches[0]
    return None


def _py_tag() -> str:
    impl = sys.implementation.name
    major, minor = sys.version_info[:2]
    return f"{impl}-{major}{minor}"


def _default_build_dir(backend: str) -> Path:
    base = os.environ.get("BMTRAIN_BUILD_DIR")
    if base:
        return Path(base) / backend / _py_tag()
    return Path.home() / ".cache" / "bmtrain" / backend / _py_tag()


def _is_ninja_available() -> bool:
    return shutil.which("ninja") is not None


def _src_fingerprint(backend_dir: Path) -> str:
    """Hash CMakeLists.txt + csrc/ + cmake/ to detect source changes."""
    hasher = hashlib.sha256()
    paths: List[Path] = []
    for sub in ("CMakeLists.txt", "csrc", "cmake"):
        p = backend_dir / sub
        if p.is_file():
            paths.append(p)
        elif p.is_dir():
            paths.extend(sorted(q for q in p.rglob("*") if q.is_file()))
    for p in sorted(paths):
        hasher.update(str(p.relative_to(backend_dir)).encode())
        try:
            hasher.update(p.read_bytes())
        except OSError:
            pass
    return hasher.hexdigest()[:16]


def _run(cmd: List[str], cwd: Path, verbose: bool) -> None:
    if verbose:
        print("[bmtrain-jit] $", " ".join(cmd), flush=True)
        subprocess.check_call(cmd, cwd=str(cwd))
    else:
        try:
            subprocess.check_output(cmd, cwd=str(cwd), stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError as e:
            sys.stderr.write(
                "[bmtrain-jit] command failed:\n"
                f"  {' '.join(cmd)}\n\n"
                f"{e.output.decode(errors='replace') if e.output else ''}"
            )
            raise


def _cmake_args(backend_dir: Path, lib_out_dir: Path) -> List[str]:
    py_major, py_minor = sys.version_info[:2]
    args = [
        "-DCMAKE_CXX_STANDARD=14",
        f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={lib_out_dir}",
        f"-DPYTHON_EXECUTABLE={sys.executable}",
        f"-DPYTHON_VERSION={py_major}.{py_minor}",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DEXAMPLE_VERSION_INFO=jit",
        f"-DPython_ROOT_DIR={os.path.dirname(os.path.dirname(sys.executable))}",
    ]
    if "CMAKE_ARGS" in os.environ:
        args += [a for a in os.environ["CMAKE_ARGS"].split(" ") if a]
    if _is_ninja_available():
        args = ["-GNinja", *args]
    return args


def _cmake_command(backend: str) -> str:
    """muxi (沐曦) requires cmake_hpcc rather than cmake."""
    if backend == "muxi" and shutil.which("cmake_hpcc"):
        return "cmake_hpcc"
    return os.environ.get("BMTRAIN_CMAKE", "cmake")


def _do_build(backend: str, backend_dir: Path, build_dir: Path, verbose: bool) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    cmake = _cmake_command(backend)
    cmake_args = _cmake_args(backend_dir, lib_out_dir=build_dir / "out")
    (build_dir / "out").mkdir(exist_ok=True)

    _run([cmake, str(backend_dir), *cmake_args], cwd=build_dir, verbose=verbose)
    build_args: List[str] = []
    parallel = os.environ.get("BMTRAIN_BUILD_PARALLEL")
    if parallel:
        build_args += [f"-j{parallel}"]
    _run([cmake, "--build", ".", *build_args], cwd=build_dir, verbose=verbose)

    produced = sorted(glob.glob(str(build_dir / "out" / "C*.so")))
    if not produced:
        # Some toolchains drop output directly under build_dir
        produced = sorted(glob.glob(str(build_dir / "C*.so")))
    if not produced:
        raise RuntimeError(
            f"cmake build for backend '{backend}' did not produce a C.*.so under {build_dir}"
        )
    return Path(produced[0])


def ensure_built(backend: str, *, force: bool = False, verbose: Optional[bool] = None) -> Path:
    """Make sure ``bmtrain._backends.<backend>.C`` is importable.

    Returns the path of the ``.so`` that lives next to the backend's
    ``__init__.py`` (i.e. it has been moved into place).
    """
    if verbose is None:
        verbose = bool(int(os.environ.get("BMTRAIN_VERBOSE", "0")))
    if not force:
        force = bool(int(os.environ.get("BMTRAIN_REBUILD", "0")))

    backend_dir = _backend_dir(backend)
    target = _existing_so(backend_dir)
    fingerprint = _src_fingerprint(backend_dir)
    fingerprint_file = backend_dir / ".jit_fingerprint"

    if target and not force and fingerprint_file.is_file():
        if fingerprint_file.read_text().strip() == fingerprint:
            return target

    build_dir = _default_build_dir(backend)
    so_path = _do_build(backend, backend_dir, build_dir, verbose=verbose)

    # Move/copy into backend_dir so the regular import machinery finds it.
    # Use a cpython-tag aware filename.
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    dst = backend_dir / f"C{suffix}"
    if dst.exists():
        dst.unlink()
    shutil.copy2(so_path, dst)
    fingerprint_file.write_text(fingerprint)
    return dst

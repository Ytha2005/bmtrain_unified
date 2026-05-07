"""Setup for the unified BMTrain wheel.

The wheel is **pure Python** — no extension is compiled at install time.
The ``csrc/``, ``cmake/`` and ``CMakeLists.txt`` of every backend are
shipped as package data and compiled on first ``import bmtrain`` via
:mod:`bmtrain._jit`.

Override the wheel's behaviour at runtime with environment variables:

    BMTRAIN_BACKEND=cuda|mlu|muxi|sdaa|tianshu
    BMTRAIN_BUILD_DIR=/path/to/cache       # default ~/.cache/bmtrain
    BMTRAIN_CMAKE=cmake                    # alternate cmake binary
    BMTRAIN_VERBOSE=1                      # print build logs
    BMTRAIN_REBUILD=1                      # force rebuild
    BMTRAIN_BUILD_PARALLEL=8               # passed to ``cmake --build -jN``
"""

import os

from setuptools import find_packages, setup

ROOT = os.path.dirname(os.path.abspath(__file__))


def _read(path):
    full = os.path.join(ROOT, path)
    if not os.path.isfile(full):
        return ""
    with open(full, "r", encoding="utf-8") as f:
        return f.read()


__version__ = "1.0.0"
if "BMTRAIN_VERSION_IDENTIFIER" in os.environ:
    __version__ += "+" + str(os.environ["BMTRAIN_VERSION_IDENTIFIER"])


setup(
    name="bmtrain",
    version=__version__,
    author="Guoyang Zeng",
    author_email="qbjooo@qq.com",
    description="A toolkit for training big models — unified multi-backend build",
    long_description=_read("README.md"),
    long_description_content_type="text/markdown",
    license="Apache-2.0",
    packages=find_packages(include=["bmtrain", "bmtrain.*"]),
    # Ship every backend's csrc / cmake / CMakeLists so the JIT layer can
    # build the C extension at runtime.
    package_data={
        "bmtrain._backends.cuda": [
            "CMakeLists.txt",
            "csrc/**/*",
            "cmake/**/*",
        ],
        "bmtrain._backends.tianshu": [
            "CMakeLists.txt",
            "csrc/**/*",
            "cmake/**/*",
        ],
        "bmtrain._backends.mlu": [
            "CMakeLists.txt",
            "csrc/**/*",
            "cmake/**/*",
        ],
        "bmtrain._backends.muxi": [
            "CMakeLists.txt",
            "csrc/**/*",
            "cmake/**/*",
        ],
        "bmtrain._backends.sdaa": [
            "CMakeLists.txt",
            "csrc/**/*",
            "cmake/**/*",
        ],
    },
    include_package_data=True,
    install_requires=[
        "numpy",
    ],
    setup_requires=[
        "pybind11",
    ],
    python_requires=">=3.7",
    zip_safe=False,
)

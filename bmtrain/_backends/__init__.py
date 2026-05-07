"""Per-platform backend implementations.

Each subpackage (cuda, mlu, muxi, sdaa, tianshu) is the original BMTrain
Python code for that hardware, plus its csrc/ + CMakeLists.txt that compiles
the matching ``C`` extension at runtime.

The top-level ``bmtrain`` package picks one backend at import time and
re-exports its symbols.
"""

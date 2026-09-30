"""Test helper: ``forbid_gpu()`` makes any CUDA initialisation or launch of a feature-extraction /
training script fail loudly. Use it as a context manager or via the ``no_gpu`` fixture in tests of
CPU-only workflows."""
from __future__ import annotations

import subprocess
import sys
from contextlib import contextmanager

from src.wsi_pipeline.cpu_only import GpuUseError, cuda_initialised, is_forbidden_command


@contextmanager
def forbid_gpu(monkeypatch):
    torch = sys.modules.get("torch")
    if torch is not None:
        def _boom(*a, **k):
            raise GpuUseError("torch.cuda initialisation attempted in a CPU-only workflow")
        for name in ("_lazy_init", "init"):
            if hasattr(torch.cuda, name):
                monkeypatch.setattr(torch.cuda, name, _boom)
    real_popen = subprocess.Popen

    class _GuardedPopen(real_popen):
        def __init__(self, args, *a, **k):
            if is_forbidden_command(args):
                raise GpuUseError(f"feature-extraction / training command launched in a CPU-only workflow: {args}")
            super().__init__(args, *a, **k)

    monkeypatch.setattr(subprocess, "Popen", _GuardedPopen)
    try:
        yield
    finally:
        if cuda_initialised():
            raise GpuUseError("CUDA initialised during a CPU-only test")

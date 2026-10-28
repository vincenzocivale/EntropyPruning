"""Hard guard for workflows that must never use a GPU or launch feature extraction.

Call :func:`enforce_cpu_only` at the very top of a CPU-only script, BEFORE importing torch:
it hides every CUDA device from the process and, if torch is already imported, refuses to run when a
device is still visible. :func:`assert_no_cuda_initialised` is the post-condition check (used in
tests and at the end of scripts).
"""
from __future__ import annotations

import os
import sys

# scripts whose launch means "feature extraction / inference / training" and is forbidden in CPU-only workflows
FORBIDDEN_SCRIPT_MARKERS = (
    "export_wsi_eaf_embeddings", "cache_wsi_teacher", "wsi_extract_fm_outputs", "scripts/eaf.py",
    "train_tile_eaf", "train_wsi_eaf", "distill_wsi_titan", "distill_tile_encoder", "export_spatial_eaf",
    "export_baseline_embeddings", "cache_lowres_tiles",
)


class GpuUseError(RuntimeError):
    pass


def enforce_cpu_only() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["EAF_CPU_ONLY"] = "1"
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                raise GpuUseError("CUDA is visible although CPU-only mode was requested (torch imported before enforce_cpu_only)")
        except AttributeError:
            pass


def cuda_initialised() -> bool:
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    try:
        return bool(torch.cuda.is_initialized())
    except Exception:
        return False


def assert_no_cuda_initialised() -> None:
    if cuda_initialised():
        raise GpuUseError("CUDA was initialised by a CPU-only workflow")


def is_forbidden_command(argv) -> bool:
    text = " ".join(str(a) for a in (argv if not isinstance(argv, str) else [argv]))
    return any(m in text for m in FORBIDDEN_SCRIPT_MARKERS)

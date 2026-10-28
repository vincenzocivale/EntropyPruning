#!/usr/bin/env python
"""Run TRIDENT's ``run_batch_of_slides.py`` unchanged, but with the GrandQC tissue segmenter in float32.

TRIDENT hard-codes ``GrandQCSegmenter.precision = float16`` (meant for GPU autocast). With ``--gpus -1`` (CPU) the input and
the autocast are fp16 and PyTorch's CPU fp16 convolutions are pathologically slow (> 10 min for one slide on 1 core, vs seconds
in fp32). This wrapper only sets ``precision = float32`` after the model is built, then executes TRIDENT's script as
``__main__`` with the same command line, so the job directory, state files and outputs are exactly TRIDENT's. fp32 vs fp16 only
changes rounding of the logits (the mask is thresholded at 0.5). Use for CPU-only segmentation:

    python scripts/features/trident_seg_cpu_fp32.py --trident-repo $TRIDENT_REPO -- <run_batch_of_slides.py arguments>
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path


def main() -> int:
    argv = sys.argv[1:]
    if len(argv) < 3 or argv[0] != "--trident-repo" or "--" not in argv:
        raise SystemExit(__doc__)
    repo = Path(argv[1]).resolve()
    rest = argv[argv.index("--") + 1:]
    sys.path.insert(0, str(repo))
    import torch
    import trident.segmentation_models.load as load

    original = load.GrandQCSegmenter._build

    def _build(self, *a, **k):
        out = original(self, *a, **k)
        self.precision = torch.float32
        return out

    load.GrandQCSegmenter._build = _build
    sys.argv = [str(repo / "run_batch_of_slides.py")] + rest
    runpy.run_path(str(repo / "run_batch_of_slides.py"), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

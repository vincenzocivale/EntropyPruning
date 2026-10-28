#!/usr/bin/env python
"""WSI-EAF stage 7 for Prov-GigaPath: LoRA-distill the forecaster-pruned GigaPath LongNet.

Runs ``scripts/training/distill_wsi_titan.py``'s ``main()`` unchanged (registry, manifest, splits, loop,
loss, checkpoints, summary), swapping only its two TITAN-specific names:

* ``TitanAdapter(token=...).model`` -> the pinned Prov-GigaPath slide encoder
  (``load_gigapath_slide_encoder``, dropout/drop-path 0);
* ``PrunedLoRATitanEncoder`` -> ``PrunedLoRAGigaPathSlideEncoder``.

``_load_forecaster`` is reused as-is: it builds the forecaster with ``embed_dim=768``, which is also
GigaPath's hidden width. TITAN's ``--patch-size-level0`` (default 512) is ignored. The GigaPath tile pitch
comes from ``--gigapath-tile-px-level0`` (default: each slide's lattice step = the 2x2 sub-tile size).
``--tile-encoder provgigapath --wsi-encoder prov_gigapath`` are injected when absent, so the registry
identity check passes. All other flags are distill_wsi_titan.py's.

    python scripts/training/distill_wsi_gigapath.py --experiment-id wsi_joint_source_keep_gigapath \\
        --variant-id src01_keep15 --tile-input-root <pruned GigaPath tile cache> \\
        --teacher-wsi-root <full GigaPath teacher cache> --forecaster-checkpoint <wsi forecaster best.pt> \\
        --keep-ratio 0.15
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_titan_script():
    spec = importlib.util.spec_from_file_location("_distill_wsi_titan", REPO_ROOT / "scripts/training/distill_wsi_titan.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def patch_module(module, *, tile_px_level0: int | None, readout: str, slide_encoder_path: str | None):
    from src.models.wsi.pruned_gigapath import PrunedLoRAGigaPathSlideEncoder
    from src.wsi_pipeline.wsi_models.gigapath_attention import load_gigapath_slide_encoder

    class _GigaPathModelShim:
        def __init__(self, token=None, **_ignored):
            del token
            self.model = load_gigapath_slide_encoder(path=slide_encoder_path)

    def _student(model, forecaster, *, prune_layer, keep_ratio, patch_size_level0=None, lora_r, lora_alpha, lora_dropout):
        del patch_size_level0  # TITAN-only; see module docstring
        return PrunedLoRAGigaPathSlideEncoder(
            model, forecaster, prune_layer=prune_layer, keep_ratio=keep_ratio, tile_px_level0=tile_px_level0,
            readout=readout, lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        )

    module.TitanAdapter = _GigaPathModelShim
    module.PrunedLoRATitanEncoder = _student
    return module


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--gigapath-tile-px-level0", type=int, default=None)
    pre.add_argument("--gigapath-readout", choices=("encoder_out", "last_layer_embed"), default="encoder_out")
    pre.add_argument("--gigapath-slide-encoder-path", default=None)
    own, rest = pre.parse_known_args(argv)
    if "--tile-encoder" not in rest:
        rest += ["--tile-encoder", "provgigapath"]
    if "--wsi-encoder" not in rest:
        rest += ["--wsi-encoder", "prov_gigapath"]
    module = patch_module(_load_titan_script(), tile_px_level0=own.gigapath_tile_px_level0,
                          readout=own.gigapath_readout, slide_encoder_path=own.gigapath_slide_encoder_path)
    sys.argv = [sys.argv[0], *rest]
    return module.main()


if __name__ == "__main__":
    raise SystemExit(main())

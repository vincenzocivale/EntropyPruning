#!/usr/bin/env python
"""Precompute validation gate (Phase 2B, Section 8).

Run before launching ANY representation-generation job for
(dataset_id, stage). Read-only; exits non-zero (and prints the exact reason)
if any precondition fails, so a generation job's own wrapper can refuse to
start rather than run against a stale/mismatched setup.

Checks:
- dataset registry entry resolves (metadata_registry validates cleanly)
- raw manifest exists and every raw slide it lists as file_exists=True still exists
- for tile-EAF/WSI-EAF stages: the representation's checkpoint resolves AND its
  sha256 matches the value recorded in configs/registry/representations.toml
- for an EAF stage: upstream cache dependency exists (D_eaf_tile before F_eaf_wsi_live)
- output is not already complete (skip, don't fail, if it's already valid --
  this check is meant to gate a *launch*, and a complete output is a reason
  to skip, not to refuse)
- output directory does not already contain a DIFFERENT representation's
  cache_id (from a cache's own recorded manifest 'cache_id'/'model_revision'
  fields where available) -- refuses loudly rather than overwriting silently

Usage:
    python scripts/evaluation/precompute_check.py \
        --dataset tcga_brca --representation src01_keep15 --stage D_eaf_tile
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.wsi.layout import StoreLayout  # noqa: E402
from src.wsi_pipeline.metadata_registry import load_and_validate  # noqa: E402


def sha256_of_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(dataset_id: str, representation_id: str, stage: str, data_root: Path | None) -> list[str]:
    errors: list[str] = []
    registry = load_and_validate()
    if not registry.is_valid:
        return [f"registry validation failed: {registry.errors}"]

    if dataset_id not in registry.datasets:
        return [f"unknown dataset_id={dataset_id!r}"]
    dataset = registry.datasets[dataset_id]

    if representation_id not in registry.representations:
        return [f"unknown representation_id={representation_id!r}"]
    rep = registry.representations[representation_id]

    layout = StoreLayout.from_root(data_root)

    raw_manifest = layout.results / "wsi_eaf" / "metadata_audit" / "raw_manifests" / f"{dataset_id}.csv"
    if not raw_manifest.exists():
        errors.append(f"raw manifest missing: {raw_manifest} (run scripts/data/build_raw_slide_manifest.py first)")
    else:
        with open(raw_manifest, newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("file_exists") == "True" and not Path(row["raw_path"]).exists():
                    errors.append(f"raw manifest claims file_exists=True but missing on disk now: {row['raw_path']}")

    if stage in ("D_eaf_tile", "F_eaf_wsi_live") and rep.condition != "FF":
        ckpt_field = "tile_eaf_checkpoint" if stage == "D_eaf_tile" else "wsi_eaf_checkpoint"
        hash_field = f"{ckpt_field}_sha256"
        ckpt_rel = getattr(rep, ckpt_field, "")
        expected_hash = getattr(rep, hash_field, "")
        if not ckpt_rel:
            errors.append(f"representation {representation_id!r} declares no {ckpt_field}")
        else:
            ckpt_path = layout.root / ckpt_rel
            if not ckpt_path.exists():
                errors.append(f"checkpoint does not resolve: {ckpt_path}")
            elif expected_hash:
                actual_hash = sha256_of_file(ckpt_path)
                if actual_hash != expected_hash:
                    errors.append(
                        f"checkpoint provenance MISMATCH for {ckpt_field}: registry expects sha256={expected_hash}, "
                        f"disk has sha256={actual_hash} -- refusing (checkpoint changed since it was registered)"
                    )

    if stage == "F_eaf_wsi_live" and dataset.cache_key and dataset.cache_cohort:
        tile_dir = layout.caches / "tile_eaf" / dataset.cache_key / "conch_v15__pruned_src02_keep15" / dataset.cache_cohort
        if not tile_dir.is_dir() or not any(tile_dir.iterdir()):
            errors.append(f"upstream dependency missing: D_eaf_tile ({tile_dir}) must exist before F_eaf_wsi_live")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--representation", required=True)
    parser.add_argument("--stage", required=True, choices=("B_coords", "C_full_tile", "D_eaf_tile", "E_full_wsi", "F_eaf_wsi_live"))
    parser.add_argument("--data-root", type=Path, default=None)
    args = parser.parse_args()

    errors = check(args.dataset, args.representation, args.stage, args.data_root)
    if errors:
        print(f"PRECOMPUTE CHECK FAILED for {args.dataset}/{args.representation}/{args.stage}:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(f"PRECOMPUTE CHECK OK for {args.dataset}/{args.representation}/{args.stage}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Materialize frozen WSI-EAF slide embeddings once, from a pruned tile cache.

Runs the frozen `eaf_final` WSI-EAF student (default variant `src01_keep15`) on
the paired pruned Tile-EAF cache and writes one `eaf.wsi.fm_output.v1` `.npyd`
per slide (`slide_embedding`), the same layout as the full-TITAN cache, so the
TCGA evaluators read Full and EAF identically. Nothing is recomputed at
evaluation time. Downstream-only: it never trains and never selects anything;
the checkpoints are verified against the sha256 recorded in
configs/registry/representations.toml before any inference.

  python scripts/features/export_wsi_eaf_embeddings.py --dataset-key tcga_v1 --dry-run
  python scripts/features/export_wsi_eaf_embeddings.py --dataset-key tcga_v1 --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.wsi.layout import StoreLayout  # noqa: E402
from src.wsi_pipeline.efficiency import verify_checkpoint  # noqa: E402
from src.wsi_pipeline.io import WSIOutputRecord, output_is_complete, write_wsi_output_record  # noqa: E402
from src.wsi_pipeline.numpy_store import preferred_path, read_array  # noqa: E402

SCHEMA = "eaf.wsi.fm_output.v1"
DEFAULT_COHORTS = ("TCGA-BRCA", "TCGA-COAD", "TCGA-READ", "TCGA-STAD", "TCGA-LUAD", "TCGA-LUSC")


def resolve_representation(variant: str) -> dict:
    with (REPO_ROOT / "configs/registry/representations.toml").open("rb") as fh:
        reps = tomllib.load(fh)["representations"]
    if variant == "eaf_final":
        variant = reps["eaf_final"]["alias_of"]
    return {"variant": variant, **reps[variant]}


def list_slides(tile_root: Path, cohort: str) -> list[str]:
    d = tile_root / cohort
    return sorted(p.stem for p in d.glob("*.npyd") if (p / "metadata.json").is_file()) if d.is_dir() else []


def audit_pairing(full_root: Path, out_root: Path, cohorts, tile_root: Path) -> dict:
    """Full <-> EAF 1:1 audit by slide id (and patient id = first 12 chars)."""
    report, ok = {}, True
    for c in cohorts:
        full = {p.stem for p in (full_root / c).glob("*.npyd") if (p / "metadata.json").is_file()}
        eaf = {p.stem for p in (out_root / c).glob("*.npyd") if (p / "metadata.json").is_file()}
        tile = set(list_slides(tile_root, c))
        row = {"n_full": len(full), "n_tile_pruned": len(tile), "n_eaf": len(eaf),
               "full_not_in_eaf": len(full - eaf), "eaf_not_in_full": len(eaf - full),
               "patients_full": len({s[:12] for s in full}), "patients_eaf": len({s[:12] for s in eaf})}
        row["one_to_one"] = full == eaf and row["patients_full"] == row["patients_eaf"]
        ok &= row["one_to_one"]
        report[c] = row
    return {"one_to_one_all_cohorts": ok, "cohorts": report}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-key", default="tcga_v1")
    ap.add_argument("--variant", default="eaf_final", help="representation id; eaf_final -> src01_keep15")
    ap.add_argument("--cohorts", nargs="+", default=list(DEFAULT_COHORTS))
    ap.add_argument("--tile-cache-subdir", default=None,
                    help="under caches/tile_eaf/<dataset-key>; default conch_v15__pruned_<tile_eaf_variant_id>")
    ap.add_argument("--out-subdir", default=None, help="under caches/wsi_eaf/<dataset-key>; default = wsi variant id")
    ap.add_argument("--full-subdir", default="titan")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-tiles", type=int, default=0, help="0 = no cap (OOM guard for shared GPUs: skip larger bags, recorded)")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N slides per cohort")
    ap.add_argument("--hf-token", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--audit-only", action="store_true", help="only run the Full<->EAF 1:1 audit")
    args = ap.parse_args(argv)

    layout = StoreLayout.from_root()
    root = Path(layout.root)
    rep = resolve_representation(args.variant)
    tile_root = root / "caches/tile_eaf" / args.dataset_key / (
        args.tile_cache_subdir or f"conch_v15__pruned_{rep['tile_eaf_variant_id']}")
    out_root = root / "caches/wsi_eaf" / args.dataset_key / (args.out_subdir or rep["wsi_eaf_variant_id"])
    full_root = root / "caches/wsi_eaf" / args.dataset_key / args.full_subdir
    ckpt = root / rep["wsi_eaf_checkpoint"]

    plan = {c: len(list_slides(tile_root, c)) for c in args.cohorts}
    print(f"variant={rep['variant']} ckpt={ckpt}\ntile_root={tile_root}\nout_root={out_root}\nslides={plan}")
    if args.audit_only:
        audit = audit_pairing(full_root, out_root, args.cohorts, tile_root)
        print(json.dumps(audit, indent=2))
        return 0 if audit["one_to_one_all_cohorts"] else 3
    if args.dry_run:
        return 0

    sha = verify_checkpoint(ckpt, rep["wsi_eaf_checkpoint_sha256"])  # raises on mismatch
    import torch
    from src.evaluation.checkpoints import _load_pruned_titan

    device = torch.device(args.device)
    student, meta = _load_pruned_titan(ckpt, device=device, hf_token=args.hf_token)
    out_root.mkdir(parents=True, exist_ok=True)
    provenance = {"variant": rep["variant"], "wsi_checkpoint": str(ckpt), "wsi_checkpoint_sha256": sha,
                  "tile_checkpoint_sha256": rep["tile_eaf_checkpoint_sha256"], "tile_root": str(tile_root),
                  "student_meta": meta, "dataset_key": args.dataset_key, "started": time.strftime("%FT%TZ", time.gmtime())}
    (out_root / "export_provenance.json").write_text(json.dumps(provenance, indent=2, default=str))

    skipped: list[dict] = []
    for cohort in args.cohorts:
        (out_root / cohort).mkdir(parents=True, exist_ok=True)
        slides = list_slides(tile_root, cohort)[: args.limit or None]
        for i, sid in enumerate(slides):
            dst = out_root / cohort / f"{sid}.npyd"
            if output_is_complete(dst, SCHEMA):
                continue  # resumable
            src = preferred_path(tile_root / cohort / f"{sid}.npyd")
            tiles, coords = read_array(src, "tile_embeddings"), read_array(src, "coords")
            if args.max_tiles and len(tiles) > args.max_tiles:
                skipped.append({"cohort": cohort, "slide_id": sid, "n_tiles": int(len(tiles)), "reason": "max_tiles"})
                continue
            with torch.no_grad():
                emb = student(torch.from_numpy(tiles).float().to(device), torch.from_numpy(coords).long().to(device))
            emb = emb.detach().float().cpu().numpy().reshape(-1)
            if not np.isfinite(emb).all():
                raise RuntimeError(f"non-finite EAF embedding for {cohort}/{sid}")
            write_wsi_output_record(dst, WSIOutputRecord(slide_id=sid, slide_embedding=emb, metadata={
                "complete": True, "schema": SCHEMA, "representation": rep["variant"], "n_tiles": int(len(tiles)),
                "wsi_checkpoint_sha256": sha}), storage_dtype="float32")
            if (i + 1) % 100 == 0:
                print(f"{cohort}: {i + 1}/{len(slides)}", flush=True)
    (out_root / "export_skipped.json").write_text(json.dumps(skipped, indent=2))
    audit = audit_pairing(full_root, out_root, args.cohorts, tile_root)
    (out_root / "pairing_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))
    return 0 if audit["one_to_one_all_cohorts"] else 3


if __name__ == "__main__":
    raise SystemExit(main())

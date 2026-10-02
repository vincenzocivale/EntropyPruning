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
  python scripts/features/export_wsi_eaf_embeddings.py --dataset-key cptac_v1 --device cuda:0   # cohorts discovered from disk
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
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
from src.wsi_pipeline.slide_identity import patient_id_of  # noqa: E402

SCHEMA = "eaf.wsi.fm_output.v1"
# Default cohorts for tcga_v1 only; other dataset keys discover cohorts from disk (or use --cohorts).
DEFAULT_COHORTS = ("TCGA-BRCA", "TCGA-COAD", "TCGA-READ", "TCGA-STAD", "TCGA-LUAD", "TCGA-LUSC")


def resolve_representation(variant: str) -> dict:
    with (REPO_ROOT / "configs/registry/representations.toml").open("rb") as fh:
        reps = tomllib.load(fh)["representations"]
    if variant == "eaf_final":
        variant = reps["eaf_final"]["alias_of"]
    return {"variant": variant, **reps[variant]}


def check_full_cache_patch_size(full_root: Path, cohorts, used: int, max_slides: int = 3) -> list[str]:
    """Warn when a Full teacher cache records a ``patch_size_level0`` that differs from the student's value.

    Teacher caches written by cache_wsi_teacher.py currently do NOT record the value; then a note (not an error)
    is returned. Only the first ``max_slides`` slides per cohort are inspected (metadata.json only).
    """
    out: list[str] = []
    for cohort in cohorts:
        d = Path(full_root) / cohort
        if not d.is_dir():
            d = Path(full_root)
        seen = set()
        for p in sorted(d.glob("*.npyd"))[:max_slides]:
            try:
                v = json.loads((p / "metadata.json").read_text()).get("patch_size_level0")
            except (OSError, ValueError):
                continue
            seen.add(v)
        if seen == {None} or not seen:
            out.append(f"{cohort}: Full teacher cache does not record patch_size_level0; ensure the teacher used {used}")
        elif seen - {used}:
            out.append(f"{cohort}: Full teacher cache patch_size_level0={sorted(map(str, seen))} differs from student {used}")
    return out


def _utc() -> str:
    return time.strftime("%FT%TZ", time.gmtime())


def _npyd_slides(d: Path) -> set[str]:
    return {p.stem for p in d.glob("*.npyd") if (p / "metadata.json").is_file()} if d.is_dir() else set()


def skip_reason_for_exception(exc: BaseException, n_tiles: int):
    """Reason code if ``exc`` is a KNOWN, recordable limitation of the frozen model on this slide, else None
    (the caller re-raises). Known: several tiles in one TITAN grid cell (ValueError); a degenerate slide with at
    most one tile that makes the model index an empty selection (IndexError). Anything else is never swallowed."""
    if isinstance(exc, ValueError) and "same TITAN grid cell" in str(exc):
        return "duplicate_titan_grid_cell"
    if isinstance(exc, IndexError) and n_tiles <= 1:
        return "degenerate_single_tile_slide"
    return None


def list_slides(tile_root: Path, cohort: str) -> list[str]:
    return sorted(_npyd_slides(tile_root / cohort))


def discover_cohorts(dataset_key: str, full_root: Path, tile_root: Path) -> list[str]:
    """TCGA keeps its fixed default; otherwise cohorts = subdirs with slides in both Full and pruned tile caches."""
    if dataset_key.startswith("tcga"):
        return list(DEFAULT_COHORTS)
    def has(root):
        return {d.name for d in root.iterdir() if d.is_dir() and _npyd_slides(d)} if root.is_dir() else set()
    return sorted(has(full_root) & has(tile_root))


def patient_of(slide_id: str, cohort: str, *cache_roots: Path) -> str:
    """Patient id: TCGA barcode -> TCGA-XX-XXXX (repo helper); else `case_id` from slide metadata; else slide id."""
    pid = patient_id_of(None, slide_id)  # type: ignore[arg-type]
    if pid != slide_id:
        return pid
    for root in cache_roots:
        try:
            case = json.loads((root / cohort / f"{slide_id}.npyd" / "metadata.json").read_text()).get("case_id")
        except (OSError, ValueError):
            continue
        if case:
            return str(case)
    return slide_id


def audit_pairing(full_root: Path, out_root: Path, cohorts, tile_root: Path) -> dict:
    """Full <-> EAF 1:1 audit by slide id and by patient id (see `patient_of`)."""
    report, ok = {}, True
    for c in cohorts:
        full, eaf, tile = _npyd_slides(full_root / c), _npyd_slides(out_root / c), _npyd_slides(tile_root / c)
        roots = (tile_root, full_root, out_root)
        pf = {s: patient_of(s, c, *roots) for s in full}
        pe = {s: patient_of(s, c, *roots) for s in eaf}
        row = {"n_full": len(full), "n_tile_pruned": len(tile), "n_eaf": len(eaf),
               "full_not_in_eaf": len(full - eaf), "eaf_not_in_full": len(eaf - full),
               "tile_not_in_full": len(tile - full), "full_not_in_tile": len(full - tile),
               "patients_full": len(set(pf.values())), "patients_eaf": len(set(pe.values())),
               "missing_slide_ids": sorted(full - eaf)[:50]}
        row["one_to_one"] = full == eaf and set(pf.values()) == set(pe.values())
        ok &= row["one_to_one"]
        report[c] = row
    return {"one_to_one_all_cohorts": ok, "cohorts": report}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"git_commit": run("rev-parse", "HEAD"), "git_dirty": bool(run("status", "--porcelain")),
                "git_branch": run("rev-parse", "--abbrev-ref", "HEAD")}
    except Exception as exc:  # noqa: BLE001
        return {"git_commit": None, "git_dirty": None, "git_error": str(exc)}


def cohort_counts(tile_root: Path, out_root: Path, cohorts) -> dict:
    res = {}
    for c in cohorts:
        tile = list_slides(tile_root, c)
        done = [s for s in tile if output_is_complete(out_root / c / f"{s}.npyd", SCHEMA)]
        res[c] = {"n_tile_slides": len(tile), "n_completed": len(done), "n_missing": len(tile) - len(done)}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-key", default="tcga_v1")
    ap.add_argument("--variant", default="eaf_final", help="representation id; eaf_final -> src01_keep15")
    ap.add_argument("--cohorts", nargs="+", default=None,
                    help="default: TCGA fixed list for tcga_*, else cohorts present in both Full and pruned tile cache")
    ap.add_argument("--tile-cache-subdir", default=None,
                    help="under caches/tile_eaf/<dataset-key>; default conch_v15__pruned_<tile_eaf_variant_id>")
    ap.add_argument("--out-subdir", default=None, help="under caches/wsi_eaf/<dataset-key>; default = wsi variant id")
    ap.add_argument("--full-subdir", default="titan")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-tiles", type=int, default=0, help="0 = no cap (OOM guard for shared GPUs: skip larger bags, recorded)")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N slides per cohort")
    ap.add_argument("--hf-token", default=None)
    ap.add_argument("--patch-size-level0", type=int, default=None,
                    help="opt-in override of the student's patch_size_level0 (default: the checkpoint's value, 512). "
                         "Must equal the Full teacher's value for cohorts whose TRIDENT lattice step differs (SURGEN: 2048).")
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
    tile_ckpt = root / rep["tile_eaf_checkpoint"]
    cohorts = list(args.cohorts) if args.cohorts else discover_cohorts(args.dataset_key, full_root, tile_root)

    plan = {c: len(list_slides(tile_root, c)) for c in cohorts}
    print(f"variant={rep['variant']} ckpt={ckpt}\ntile_ckpt={tile_ckpt}\ntile_root={tile_root}\nfull_root={full_root}\n"
          f"out_root={out_root}\ncohorts={cohorts}\nslides={plan}")
    if not cohorts:
        print("no cohorts found", file=sys.stderr)
        return 2
    if args.audit_only:
        audit = audit_pairing(full_root, out_root, cohorts, tile_root)
        print(json.dumps(audit, indent=2))
        return 0 if audit["one_to_one_all_cohorts"] else 3
    if args.dry_run:
        return 0

    # Verify BOTH checkpoints against representations.toml before any model is built / inference runs.
    tile_sha = verify_checkpoint(tile_ckpt, rep["tile_eaf_checkpoint_sha256"])  # raises on mismatch
    sha = verify_checkpoint(ckpt, rep["wsi_eaf_checkpoint_sha256"])  # raises on mismatch
    import torch
    from src.evaluation.checkpoints import _load_pruned_titan

    payload_args = torch.load(ckpt, map_location="cpu", weights_only=False).get("args", {})
    fc_path = payload_args.get("forecaster_checkpoint")
    if not fc_path:
        raise ValueError(f"{ckpt} does not record a forecaster_checkpoint")
    fc_path = Path(fc_path)
    fc_sha = sha256_file(fc_path)

    if str(args.device).startswith("cuda"):
        from src.wsi_pipeline.gpu_lock import guard_current_process_for_cuda  # at most one project GPU job at a time

        print("gpu guard:", guard_current_process_for_cuda(), flush=True)
    device = torch.device(args.device)
    load_kwargs = {} if args.patch_size_level0 is None else {"patch_size_level0": int(args.patch_size_level0)}
    student, meta = _load_pruned_titan(ckpt, device=device, hf_token=args.hf_token, **load_kwargs)
    psl0_used = int(getattr(student, "patch_size_level0", meta.get("patch_size_level0", 512)))
    if args.patch_size_level0 is not None and psl0_used != int(args.patch_size_level0):
        raise RuntimeError(f"student patch_size_level0={psl0_used} != requested {args.patch_size_level0}")
    psl0_warnings = check_full_cache_patch_size(full_root, cohorts, psl0_used)
    for w in psl0_warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    out_root.mkdir(parents=True, exist_ok=True)
    prov_path = out_root / "export_provenance.json"
    provenance = {
        "variant": rep["variant"], "dataset_key": args.dataset_key, "cohorts": cohorts, "limit": args.limit,
        "repo": git_state(),
        "tile_checkpoint": {"path": str(tile_ckpt), "sha256": tile_sha, "registry_sha256": rep["tile_eaf_checkpoint_sha256"]},
        "wsi_distilled_checkpoint": {"path": str(ckpt), "sha256": sha, "registry_sha256": rep["wsi_eaf_checkpoint_sha256"]},
        "wsi_forecaster_checkpoint": {"path": str(fc_path), "sha256": fc_sha},
        "tile_source_layer": rep.get("tile_source_layer"), "tile_keep_ratio": rep.get("tile_keep_ratio"),
        "wsi_prune_layer": meta.get("prune_layer"), "wsi_keep_ratio": meta.get("keep_ratio"),
        "patch_size_level0_used": psl0_used, "patch_size_level0_override": args.patch_size_level0,
        "patch_size_level0_warnings": psl0_warnings,
        "student_meta": meta, "tile_root": str(tile_root), "full_root": str(full_root), "out_root": str(out_root),
        "started": _utc(), "finished": None, "counts_per_cohort": cohort_counts(tile_root, out_root, cohorts),
    }
    if prov_path.is_file():  # keep history, never silently drop earlier run info
        try:
            prev = json.loads(prov_path.read_text())
            provenance["previous_runs"] = prev.pop("previous_runs", []) + [
                {k: prev.get(k) for k in ("started", "finished", "limit", "repo")}]
        except ValueError:
            pass
    prov_path.write_text(json.dumps(provenance, indent=2, default=str))

    skipped: list[dict] = []
    t0, n_new = time.time(), 0
    for cohort in cohorts:
        (out_root / cohort).mkdir(parents=True, exist_ok=True)
        slides = list_slides(tile_root, cohort)[: args.limit or None]
        for i, sid in enumerate(slides):
            dst = out_root / cohort / f"{sid}.npyd"
            if output_is_complete(dst, SCHEMA):
                continue  # resumable: never overwrite complete slides
            src = preferred_path(tile_root / cohort / f"{sid}.npyd")
            tiles, coords = read_array(src, "tile_embeddings"), read_array(src, "coords")
            if args.max_tiles and len(tiles) > args.max_tiles:
                skipped.append({"cohort": cohort, "slide_id": sid, "n_tiles": int(len(tiles)), "reason": "max_tiles"})
                continue
            try:
                with torch.no_grad():
                    emb = student(torch.from_numpy(tiles).float().to(device), torch.from_numpy(coords).long().to(device))
            except (ValueError, IndexError) as exc:
                # Frozen model limitations (must not be altered), recorded explicitly, never silently dropped;
                # evaluators pair Full/EAF on the intersection.
                reason = skip_reason_for_exception(exc, int(len(tiles)))
                if reason is None:
                    raise
                skipped.append({"cohort": cohort, "slide_id": sid, "n_tiles": int(len(tiles)), "reason": reason})
                continue
            emb = emb.detach().float().cpu().numpy().reshape(-1)
            if not np.isfinite(emb).all():
                raise RuntimeError(f"non-finite EAF embedding for {cohort}/{sid}")
            write_wsi_output_record(dst, WSIOutputRecord(slide_id=sid, slide_embedding=emb, metadata={
                "complete": True, "schema": SCHEMA, "representation": rep["variant"], "n_tiles": int(len(tiles)),
                "wsi_checkpoint_sha256": sha, "patch_size_level0_used": psl0_used}), storage_dtype="float32")
            n_new += 1
            if (i + 1) % 100 == 0:
                print(f"{cohort}: {i + 1}/{len(slides)} ({time.time() - t0:.0f}s)", flush=True)
    (out_root / "export_skipped.json").write_text(json.dumps(skipped, indent=2))
    audit = audit_pairing(full_root, out_root, cohorts, tile_root)
    (out_root / "pairing_audit.json").write_text(json.dumps(audit, indent=2))
    provenance.update({"finished": _utc(), "n_new_slides_this_run": n_new, "elapsed_s": round(time.time() - t0, 1),
                       "n_skipped": len(skipped), "counts_per_cohort": cohort_counts(tile_root, out_root, cohorts),
                       "one_to_one_all_cohorts": audit["one_to_one_all_cohorts"]})
    prov_path.write_text(json.dumps(provenance, indent=2, default=str))
    print(json.dumps(audit, indent=2))
    return 0 if audit["one_to_one_all_cohorts"] else 3


if __name__ == "__main__":
    raise SystemExit(main())

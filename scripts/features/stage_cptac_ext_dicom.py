#!/usr/bin/env python
"""Stage the CPTAC extended DICOM cohorts (ccRCC, GBM, HNSCC, OV, PDA, UCEC) for the OpenSlide-based WSI pipeline. CPU only.

For every slide that any PathoBench split of these cohorts uses (union over tasks of the official ``k=all.tsv`` slide ids,
joined to the verified readiness manifests by exact slide id), this script

1. scans the series header-only (``dicom_sm.scan_series``): VOLUME pyramid levels vs THUMBNAIL / LABEL / OVERVIEW,
2. links the series into ``<stage_root>/<slide_id>/`` (``dicom_sm.stage_series``; nothing is copied, the raw tree is not written),
3. opens the staged slide with OpenSlide and checks it against the DICOM headers and the DICOM thumbnail
   (``dicom_sm.verify_staged``), and
4. predicts the TRIDENT geometry of the slide (``patch_geometry.trident_patching``: magnification bucket, level-0 lattice
   step, physical field-of-view error).

Outputs (``$EAF_WSI_ROOT/manifests/cptac_v1_ext/``): ``slides_report.csv`` (every slide, verdict + reason),
``skipped_slides.csv`` (failed verification or no/ambiguous series; never tiled), ``cptac_v1_ext_custom_list_of_wsis.csv``
(TRIDENT ``--custom_list_of_wsis`` of the verified slides, ``wsi`` = ``<slide_id>/<slide_id>.dcm`` relative to the stage root),
``slides.csv`` (``slide_id,wsi_path,case_id,cohort``) and ``stage_provenance.json``.

    python scripts/features/stage_cptac_ext_dicom.py            # whole set
    python scripts/features/stage_cptac_ext_dicom.py --max-slides 4 --dry-run
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline import dicom_sm as dsm  # noqa: E402
from src.wsi_pipeline.patch_geometry import trident_patching  # noqa: E402

RAW_SUBPATH = Path("datasets/downstream/wsi_level/cptac_v1_ext/raw")
STAGE_SUBPATH = Path("datasets/downstream/wsi_level/cptac_v1_ext/wsi_stage")
OUT_SUBPATH = Path("manifests/cptac_v1_ext")
SPLITS_SUBPATH = Path("datasets/downstream/wsi_level/pathobench_v1/splits")
# cohort -> (PathoBench split family dir, readiness manifest relative to the data root)
COHORTS = {
    "cptac_ccrcc": ("cptac_ccrcc", "manifests/pathobench_readiness_v1/cptac_ext/cptac_ext_ccrcc_manifest.csv"),
    "cptac_gbm": ("cptac_gbm", "manifests/pathobench_readiness_v1/cptac_ext/cptac_ext_gbm_manifest.csv"),
    "cptac_hnsc": ("cptac_hnsc", "manifests/pathobench_readiness_v1/cptac_ext/cptac_ext_hnscc_manifest.csv"),
    "cptac_ov": ("cptac_ov", "manifests/pathobench_readiness_v2/cptac_ov/cptac_ov_manifest_v2.csv"),
    "cptac_pda": ("cptac_pda", "manifests/pathobench_readiness_v1/cptac_ext/cptac_ext_pda_manifest.csv"),
    "cptac_ucec": ("cptac_ucec", "manifests/pathobench_readiness_v1/cptac_ext/cptac_ext_ucec_manifest.csv"),
}
REPORT_FIELDS = ("cohort", "slide_id", "case_id", "status", "reason", "series_dir", "n_instances", "n_volume", "non_volume_roles",
                 "codec", "width", "height", "mpp_x", "mpp_y", "level_count", "level_downsamples", "thumb_mad",
                 "ybr_fix", "dropped_levels", "mag_bucket", "patch_size_level0_attr", "lattice_step_px", "level_used", "resize_after_read",
                 "fov_scale_error", "effective_mpp_um_per_px")


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def split_slides(splits_root: Path, family: str) -> dict[str, set[str]]:
    """slide_id -> set of tasks, over every task of the family (official ``k=all.tsv``)."""
    out: dict[str, set[str]] = {}
    for task_dir in sorted(p for p in (splits_root / family).iterdir() if p.is_dir()):
        tsv = task_dir / "k=all.tsv"
        if not tsv.is_file():
            continue
        with open(tsv, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                out.setdefault(row["slide_id"], set()).add(task_dir.name)
    return out


def plan(data_root: Path) -> list[dict]:
    """One dict per needed slide; slides without exactly one manifest series carry ``problem``."""
    rows = []
    for cohort, (family, man_rel) in COHORTS.items():
        by_id: dict[str, list[dict]] = {}
        for r in read_csv(data_root / man_rel):
            by_id.setdefault(r["slide_id"], []).append(r)
        need = split_slides(data_root / SPLITS_SUBPATH, family)
        flagged = {sid for sid, rs in by_id.items() if any(r.get("matched_to_split") == "1" for r in rs)}
        if flagged != set(need):  # the readiness flag and the official splits must agree exactly
            raise SystemExit(f"{cohort}: manifest matched_to_split ({len(flagged)}) != split slide ids ({len(need)}); "
                             f"only in splits: {sorted(set(need) - flagged)[:3]}, only flagged: {sorted(flagged - set(need))[:3]}")
        for sid in sorted(need):
            rs = by_id.get(sid, [])
            row = {"cohort": cohort, "slide_id": sid, "tasks": ";".join(sorted(need[sid])), "problem": ""}
            if len(rs) != 1:
                row["problem"] = f"{len(rs)} manifest series for slide id (expected exactly 1)"
            else:
                row.update(case_id=rs[0]["case_id"], series_dir=rs[0]["base_series_dir"], series_uid=rs[0]["series_uid"],
                           manifest_n_instances=rs[0]["n_instances"], manifest_w=rs[0]["width"], manifest_h=rs[0]["height"])
            rows.append(row)
    return rows


def process(item: dict, raw_root: Path, stage_root: Path, *, dry_run: bool) -> dict:
    rep = {k: "" for k in REPORT_FIELDS}
    rep.update(cohort=item["cohort"], slide_id=item["slide_id"], case_id=item.get("case_id", ""), series_dir=item.get("series_dir", ""))
    if item["problem"]:
        return {**rep, "status": "skipped", "reason": item["problem"]}
    try:
        info = dsm.scan_series(raw_root / item["series_dir"])
        base = info.base
        if info.base.series_uid != item["series_uid"]:
            raise dsm.DicomSmError(f"header SeriesInstanceUID {base.series_uid} != manifest {item['series_uid']}")
        if (base.width, base.height) != (int(item["manifest_w"]), int(item["manifest_h"])):
            raise dsm.DicomSmError(f"base size {(base.width, base.height)} != manifest {(item['manifest_w'], item['manifest_h'])}")
        if base.container_id and base.container_id not in item["slide_id"]:
            raise dsm.DicomSmError(f"ContainerIdentifier {base.container_id!r} not part of slide id {item['slide_id']!r}")
        rep.update(n_instances=len(info.instances), n_volume=len(info.volume), codec=base.codec, width=base.width, height=base.height,
                   mpp_x=base.mpp_x, mpp_y=base.mpp_y,
                   non_volume_roles=";".join(sorted({i.role for i in dsm.non_volume_instances(info)})))
        if dry_run:
            return {**rep, "status": "dry_run"}
        staged = dsm.stage_series(info, item["slide_id"], stage_root)
        v = dsm.verify_staged(staged, info)
        if not v["ok"]:  # a damaged coarse pyramid level (broken last tile row) is dropped, never read; level 0 never is
            damaged = dsm.damaged_coarse_levels(staged, info)
            if damaged:
                info = info.without([d["instance"] for d in damaged])
                staged = dsm.stage_series(info, item["slide_id"], stage_root)
                v = dsm.verify_staged(staged, info)
                rep["dropped_levels"] = json.dumps([{k: d[k] for k in ("level", "size", "decode_errors", "first_error", "thumb_mad")}
                                                    for d in damaged])
        rep.update(level_count=v.get("level_count", ""), level_downsamples=json.dumps(v.get("level_downsamples", [])),
                   thumb_mad=round(v["thumb_mad"], 3) if v.get("thumb_mad") is not None else "")
        if not v["ok"]:
            return {**rep, "status": "skipped", "reason": " | ".join(v["problems"])}
        props = None
        import openslide

        with openslide.OpenSlide(str(staged)) as s:
            props = dict(s.properties)
            ds = list(s.level_downsamples)
        rep["ybr_fix"] = int(dsm.needs_ybr_fix(props))
        g = trident_patching(float(base.mpp_x), ds, patch_size=512, target_mag=20, overlap=0)
        rep.update(mag_bucket=g["mag_bucket"], patch_size_level0_attr=g["patch_size_level0_attr"], lattice_step_px=g["step_px"],
                   level_used=g["level_used"], resize_after_read=round(g["resize_after_read"], 4),
                   fov_scale_error=round(g["fov_scale_error"], 4), effective_mpp_um_per_px=round(g["effective_mpp_um_per_px"], 4))
        return {**rep, "status": "ok"}
    except Exception as exc:  # noqa: BLE001 - every failure is listed, never fatal for the other slides
        return {**rep, "status": "skipped", "reason": f"{type(exc).__name__}: {exc}"}


def write_csv(path: Path, fields, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=Path(os.environ.get("EAF_WSI_ROOT", "")))
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--max-slides", type=int)
    ap.add_argument("--slide-ids", nargs="*", help="only these slide ids (re-run of failed slides); rewrites nothing else")
    ap.add_argument("--dry-run", action="store_true", help="scan headers only; no links, no outputs")
    args = ap.parse_args(argv)
    if not str(args.data_root):
        raise SystemExit("set --data-root or $EAF_WSI_ROOT")
    root = args.data_root
    raw_root, stage_root, out_dir = root / RAW_SUBPATH, root / STAGE_SUBPATH, root / OUT_SUBPATH
    items = plan(root)
    if args.max_slides:
        items = items[: args.max_slides]
    only = set(args.slide_ids or [])
    previous: dict[str, dict] = {}
    if only:  # re-run of failed slides: merge into the existing report (never drops the other rows)
        unknown = only - {it["slide_id"] for it in items}
        if unknown:
            raise SystemExit(f"unknown slide id(s): {sorted(unknown)[:3]}")
        previous = {r["slide_id"]: r for r in read_csv(out_dir / "slides_report.csv")}
        items = [it for it in items if it["slide_id"] in only]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(args.threads, 1)) as ex:
        reports = list(ex.map(lambda it: process(it, raw_root, stage_root, dry_run=args.dry_run), items))
    if only:
        merged = {**previous, **{r["slide_id"]: r for r in reports}}
        order = [it["slide_id"] for it in plan(root)]
        reports = [merged[sid] for sid in order if sid in merged]
    by_status: dict[str, int] = {}
    for r in reports:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    print(json.dumps({"n_slides": len(reports), "status": by_status, "elapsed_s": round(time.time() - t0, 1)}))
    if args.dry_run:
        return 0
    ok = [r for r in reports if r["status"] == "ok"]
    skipped = [r for r in reports if r["status"] != "ok"]
    write_csv(out_dir / "slides_report.csv", REPORT_FIELDS, reports)
    write_csv(out_dir / "skipped_slides.csv", REPORT_FIELDS, skipped)
    write_csv(out_dir / "cptac_v1_ext_custom_list_of_wsis.csv", ("wsi",),
              [{"wsi": f"{r['slide_id']}/{r['slide_id']}{dsm.DICOM_SUFFIX}"} for r in ok])
    # wsi_path = the STAGED (symlinked, NOT resolved) level-0 instance: its directory holds exactly the usable pyramid levels
    # (a damaged coarse level that was dropped must not come back through the raw series directory)
    write_csv(out_dir / "slides.csv", ("slide_id", "wsi_path", "case_id", "cohort"),
              [{"slide_id": r["slide_id"], "wsi_path": str(stage_root / r["slide_id"] / f"{r['slide_id']}.dcm"),
                "case_id": r["case_id"], "cohort": r["cohort"]} for r in ok])
    prov = {"utc": time.strftime("%FT%TZ", time.gmtime()), "n_expected": len(reports), "n_ok": len(ok), "n_skipped": len(skipped),
            "by_cohort": {c: {"expected": sum(r["cohort"] == c for r in reports), "ok": sum(r["cohort"] == c for r in ok)} for c in COHORTS},
            "raw_root": str(raw_root), "stage_root": str(stage_root), "openslide": _openslide_versions(),
            "ybr_fix_slides": sum(int(float(r["ybr_fix"] or 0)) for r in ok),
            "dropped_levels": {r["slide_id"]: json.loads(r["dropped_levels"]) for r in ok if r.get("dropped_levels")}}
    (out_dir / "stage_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(json.dumps(prov, indent=2))
    return 0 if not skipped else 1


def _openslide_versions() -> dict:
    import openslide

    return {"openslide_python": getattr(openslide, "__version__", ""), "libopenslide": openslide.__library_version__}


if __name__ == "__main__":
    raise SystemExit(main())

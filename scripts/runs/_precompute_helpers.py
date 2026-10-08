#!/usr/bin/env python
"""Helper subcommands for scripts/runs/run_pathobench_core_precompute.sh.

Not part of the frozen evaluation/provenance code path. Only used to glue
together already-existing CLIs (wsi_preprocess.py, eaf.py cache tile,
cache_wsi_teacher.py) for the four raw-only Patho-Bench core_v1 datasets:
build the slide/coords registries TRIDENT output implies, and do simple
count/consistency validation between stages. No PathoBench evaluation, no
training, no WSI-EAF materialization happens here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path


def _slide_id(rel_wsi: str) -> str:
    return Path(rel_wsi).stem


def cmd_build_slides(args: argparse.Namespace) -> int:
    manifest = Path(args.manifest)
    wsi_dir = Path(args.wsi_dir)
    out = Path(args.out)
    with manifest.open() as fh:
        reader = csv.DictReader(fh)
        if "wsi" not in reader.fieldnames:
            print(f"ERROR: {manifest} has no 'wsi' column (found {reader.fieldnames})", file=sys.stderr)
            return 1
        rows = list(reader)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["slide_id", "wsi_path", "case_id"])
        for row in rows:
            rel = row["wsi"].strip()
            slide_id = _slide_id(rel)
            wsi_path = (wsi_dir / rel).resolve()
            writer.writerow([slide_id, str(wsi_path), slide_id])
    print(f"[build-slides] wrote {len(rows)} rows -> {out}")
    return 0


def cmd_build_coords_registry(args: argparse.Namespace) -> int:
    job_dir = Path(args.job_dir)
    slides_csv = Path(args.slides)
    out = Path(args.out)
    with slides_csv.open() as fh:
        slide_ids = [row["slide_id"] for row in csv.DictReader(fh)]

    # TRIDENT's own convention: <job_dir>/<mag>x_<patch>px_<overlap>px_overlap/patches/<slide>_patches.h5
    # optionally converted in-place to <slide>_patches.npyd by wsi_preprocess.py's
    # --convert-numpy (default on). Search broadly and match by slide_id stem so this
    # is robust to either output form / TRIDENT version.
    candidates: dict[str, Path] = {}
    for pattern in ("*_patches.h5", "*_patches.npyd", "*.h5", "*.npyd"):
        for path in job_dir.rglob(pattern):
            if "patches" not in str(path.parent).lower():
                continue
            stem = path.stem
            if stem.endswith("_patches"):
                stem = stem[: -len("_patches")]
            candidates.setdefault(stem, path)

    missing = []
    rows = []
    for slide_id in slide_ids:
        path = candidates.get(slide_id)
        if path is None:
            missing.append(slide_id)
            continue
        rows.append((slide_id, str(path.resolve())))

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["slide_id", "path"])
        writer.writerows(rows)

    allowed_missing = {s.strip() for s in args.allow_missing.split(",") if s.strip()}
    unexpected_missing = [s for s in missing if s not in allowed_missing]

    print(
        f"[build-coords-registry] matched {len(rows)}/{len(slide_ids)} slides "
        f"({len(missing)} missing, {len(missing) - len(unexpected_missing)} of which "
        f"pre-approved via --allow-missing) -> {out}"
    )
    if missing:
        print("MISSING_COORDS_SLIDE_IDS=" + ",".join(missing), file=sys.stderr)
    if unexpected_missing:
        print("UNEXPECTED_MISSING_COORDS_SLIDE_IDS=" + ",".join(unexpected_missing), file=sys.stderr)
        return 1
    return 0


def cmd_find_empty_geodataframe_slides(args: argparse.Namespace) -> int:
    """Scan TRIDENT's wsi_states/*.json for slides whose segmentation completed
    but produced an empty tissue geodataframe (segmenter found no tissue).
    Some segmenters (e.g. GrandQC's low-mag color-based UNet++) miss real but
    very pale/faint H&E-stained tissue that a higher-resolution segmenter
    (HEST) picks up fine -- see docs trail 2026-09-27. Writes a custom_list_of_wsis
    CSV (with an mpp column when --mpp is given) for exactly those slides so
    they can be retried with a different --segmenter."""
    states_dir = Path(args.job_dir) / "wsi_states"
    wsi_dir = Path(args.wsi_dir).resolve()
    out = Path(args.out)
    names: list[str] = []
    reset_paths: list[Path] = []
    if states_dir.is_dir():
        for state_path in sorted(states_dir.glob("*.json")):
            try:
                state = json.loads(state_path.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            seg = state.get("tasks", {}).get("segmentation", {})
            if seg.get("status") == "completed" and seg.get("reason") == "empty_geodataframe":
                slide = state.get("slide", {})
                # The manifest's 'wsi' column needs the path relative to
                # wsi_dir (e.g. train/Group_BT/Type_N/BRACS_1404.svs), not
                # the bare name -- rel_path is often null in wsi_state, so
                # derive it from abs_path instead.
                abs_path = slide.get("abs_path")
                rel_path = slide.get("rel_path")
                if rel_path:
                    names.append(rel_path)
                elif abs_path:
                    try:
                        names.append(str(Path(abs_path).resolve().relative_to(wsi_dir)))
                    except ValueError:
                        print(f"WARNING: {abs_path} is not under wsi_dir {wsi_dir}, skipping", file=sys.stderr)
                        continue
                else:
                    continue
                if args.reset_state:
                    # TRIDENT's own resume logic only checks task status
                    # (== "completed"), not the segmenter or the empty
                    # result, so it would otherwise skip these slides even
                    # when handed a different --segmenter. Clear the state
                    # (and its now-stale empty outputs) so it re-attempts.
                    slide_name = slide.get("name", "")
                    job_dir = Path(args.job_dir)
                    reset_paths.append(state_path)
                    reset_paths.append(job_dir / "contours" / f"{slide_name}.jpg")
                    reset_paths.append(job_dir / "contours_geojson" / f"{slide_name}.geojson")
    for p in reset_paths:
        p.unlink(missing_ok=True)
    if reset_paths:
        print(f"[find-empty-geodataframe-slides] reset {len(names)} slide's TRIDENT resume state/outputs for re-segmentation")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.writer(fh)
        header = ["wsi", "mpp"] if args.mpp else ["wsi"]
        writer.writerow(header)
        for name in names:
            writer.writerow([name, args.mpp] if args.mpp else [name])
    print(f"[find-empty-geodataframe-slides] found {len(names)} slide(s) -> {out}")
    if names:
        print("EMPTY_GEODATAFRAME_SLIDE_IDS=" + ",".join(Path(n).stem for n in names))
    return 0


def cmd_check_slide_count(args: argparse.Namespace) -> int:
    manifest = Path(args.manifest)
    with manifest.open() as fh:
        n = sum(1 for _ in csv.DictReader(fh))
    if n != args.expected:
        print(f"ERROR: expected {args.expected} slides in {manifest}, found {n}", file=sys.stderr)
        return 1
    print(f"[check-slide-count] OK {manifest} n={n}")
    return 0


def cmd_check_cache_manifest(args: argparse.Namespace) -> int:
    """Validate a cache_many_slides()/cache_wsi_teacher.py manifest.csv: expected slide
    coverage, status column, and (for cache-tile csvs) basic dtype/finite sanity on a
    sample of rows via src.wsi_pipeline.cache_io.validate_cache."""
    manifest = Path(args.manifest)
    if not manifest.exists():
        print(f"ERROR: manifest not found: {manifest}", file=sys.stderr)
        return 1
    with manifest.open() as fh:
        rows = list(csv.DictReader(fh))

    allowed_errors = {s.strip() for s in args.allow_error_slides.split(",") if s.strip()}

    status_col = "status" if rows and "status" in rows[0] else None
    if status_col:
        bad = [
            r
            for r in rows
            if r.get(status_col) not in ("built", "skipped_valid", "complete", "skipped")
            and r.get("slide_id") not in allowed_errors
        ]
        if bad:
            ids = ",".join(r.get("slide_id", "?") for r in bad[:20])
            print(f"ERROR: {len(bad)} rows not built/complete in {manifest}: {ids}", file=sys.stderr)
            return 1
        pre_approved = [r for r in rows if r.get("slide_id") in allowed_errors]
        if pre_approved:
            ids = ",".join(r.get("slide_id", "?") for r in pre_approved)
            print(f"[check-cache-manifest] {len(pre_approved)} pre-approved error row(s) tolerated: {ids}")

    if len(rows) != args.expected:
        print(f"ERROR: expected {args.expected} rows in {manifest}, found {len(rows)}", file=sys.stderr)
        return 1

    if args.validate_kind:
        sys.path.insert(0, str(Path(args.repo_root).resolve()))
        from src.wsi_pipeline.cache_io import validate_cache  # noqa: E402

        sample = rows[:: max(1, len(rows) // args.sample_size)][: args.sample_size]
        for row in sample:
            path = row.get("path") or row.get("cache_path")
            if not path:
                continue
            info = validate_cache(path, expected_kind=args.validate_kind)
            n = info["n_tiles"]
            if n <= 0:
                print(f"ERROR: {path} has n_tiles={n}", file=sys.stderr)
                return 1
        print(f"[check-cache-manifest] validated {len(sample)} sampled caches (kind={args.validate_kind})")

    print(f"[check-cache-manifest] OK {manifest} n={len(rows)}")
    return 0


def cmd_verify_sha256(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if not path.exists():
        print(f"ERROR: checkpoint not found: {path}", file=sys.stderr)
        return 1
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest()
    if digest != args.expected:
        print(
            f"ERROR: sha256 mismatch for {path}\n  expected={args.expected}\n  actual  ={digest}",
            file=sys.stderr,
        )
        return 1
    print(f"[verify-sha256] OK {path} sha256={digest}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-slides")
    p.add_argument("--manifest", required=True)
    p.add_argument("--wsi-dir", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_build_slides)

    p = sub.add_parser("build-coords-registry")
    p.add_argument("--job-dir", required=True)
    p.add_argument("--slides", required=True)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--allow-missing",
        default="",
        help="Comma-separated slide_ids allowed to have no coords output "
        "without failing the stage (e.g. slides with verified no-usable-tissue "
        "after multi-segmenter/multi-threshold review). Still excluded from "
        "the written registry, just not treated as an unexpected failure.",
    )
    p.set_defaults(func=cmd_build_coords_registry)

    p = sub.add_parser("find-empty-geodataframe-slides")
    p.add_argument("--job-dir", required=True)
    p.add_argument("--wsi-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mpp", default="", help="If set, written as an mpp column value for each row")
    p.add_argument(
        "--reset-state",
        action="store_true",
        help="Delete these slides' TRIDENT wsi_state + empty contour outputs so a "
        "subsequent run with a different --segmenter actually re-attempts them "
        "instead of being skipped as already-completed.",
    )
    p.set_defaults(func=cmd_find_empty_geodataframe_slides)

    p = sub.add_parser("check-slide-count")
    p.add_argument("--manifest", required=True)
    p.add_argument("--expected", type=int, required=True)
    p.set_defaults(func=cmd_check_slide_count)

    p = sub.add_parser("check-cache-manifest")
    p.add_argument("--manifest", required=True)
    p.add_argument("--expected", type=int, required=True)
    p.add_argument("--validate-kind", choices=("tile_eaf", "wsi_eaf"), default=None)
    p.add_argument("--repo-root", default=".")
    p.add_argument("--sample-size", type=int, default=10)
    p.add_argument(
        "--allow-error-slides",
        default="",
        help="Comma-separated slide_ids allowed to have status=error without "
        "failing validation (e.g. single-tile slides that crash third-party "
        "WSI model code such as TITAN's ALiBi grid computation).",
    )
    p.set_defaults(func=cmd_check_cache_manifest)

    p = sub.add_parser("verify-sha256")
    p.add_argument("--path", required=True)
    p.add_argument("--expected", required=True)
    p.set_defaults(func=cmd_verify_sha256)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

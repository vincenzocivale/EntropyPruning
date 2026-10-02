#!/usr/bin/env python
"""CPU-only DHMC LUAD readiness: verify + (if needed) extract the 4 zip parts into a NEW dir, read TIFF headers,
map the 143 official-split slides by exact id, apply the frozen classification rule, freeze manifests, write the
PathoBench readiness contract CSVs. No GPU, no feature extraction, originals never modified, nothing overwritten.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.wsi_pipeline.cpu_only import enforce_cpu_only  # noqa: E402

enforce_cpu_only()

from src.wsi_pipeline import dhmc_luad_readiness as D  # noqa: E402
from src.wsi_pipeline import pathobench_readiness as pr  # noqa: E402


def _rel(p, root):
    return os.path.relpath(p, root)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("EAF_WSI_ROOT"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-md5", action="store_true", help="skip verifying the archives against MD5SUMS.txt")
    args = ap.parse_args(argv)
    if not args.root:
        sys.exit("EAF_WSI_ROOT not set")
    root = Path(args.root)
    ds_dir = root / "datasets/downstream/wsi_level/dhmc_luad_v1"
    arch_dir = ds_dir / "wsi"
    ext_dir = ds_dir / "wsi_extracted"
    split_path = root / "datasets/downstream/wsi_level/pathobench_v1/splits/dhmc_luad/label/k=all.tsv"
    out_audit = root / "results/audits/pathobench_readiness/dhmc_luad"
    out_man = root / "manifests/pathobench_readiness_v1/dhmc_luad"
    for d in (out_audit, out_man):
        if d.exists():
            sys.exit(f"{d} already exists; refusing to reuse a frozen output dir")
    zips = sorted(arch_dir.glob("DHMC_wsi_*.zip"))
    if not zips:
        sys.exit("no archives found")
    sig_before = D.stat_signature(zips + [arch_dir / "MD5SUMS.txt"])
    problems = []  # (item_type, item_id, reason, action)

    # 1. archive integrity (md5 vs vendor sums) and listing
    md5s = D.read_md5sums(arch_dir / "MD5SUMS.txt")
    md5_status = {}
    if not args.skip_md5:
        with ThreadPoolExecutor(args.workers) as ex:
            got = dict(zip([z.name for z in zips], ex.map(D.file_md5, zips)))
        for n, g in got.items():
            ok = md5s.get(n) == g
            md5_status[n] = ok
            print(f"[md5] {n} {'OK' if ok else 'MISMATCH'}", flush=True)
            if not ok:
                problems.append(("archive", n, f"md5 {g} != MD5SUMS.txt {md5s.get(n)}", "re-download archive"))
    listing = {z.name: D.list_archive(z) for z in zips}
    members = [m for v in listing.values() for m in v]
    total_unc = sum(m["size"] for m in members)
    free = shutil.disk_usage(root).free
    print(f"[list] {len(members)} members, {total_unc / 1e9:.2f} GB uncompressed, free {free / 1e9:.0f} GB", flush=True)
    if total_unc * 1.05 > free:
        sys.exit("insufficient free space")
    names = [m["member"] for m in members]
    if len(set(names)) != len(names):
        problems.append(("archive", "members", "duplicate member names across archives", "inspect"))
    bad_md5 = [k for k, v in md5_status.items() if not v]

    # 2. extraction (zip-stream + tifffile is impossible: deflate members are not seekable, TIFF needs random access)
    written_before = sum(f.stat().st_size for f in ext_dir.glob("*")) if ext_dir.exists() else 0
    recs = []
    if bad_md5:
        print("[extract] SKIPPED: archive md5 mismatch", flush=True)
    else:
        def do(z):
            r = D.extract_archive(z, ext_dir)
            print(f"[extract] {z.name}: {len(r)} members ({sum(x['size'] for x in r) / 1e9:.2f} GB)", flush=True)
            return r
        ext_dir.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(args.workers) as ex:
            for r in ex.map(do, zips):
                recs += r
    extracted_gb = sum(r["size"] for r in recs if r["action"] == "extracted") / 1e9
    raw_files = sorted(ext_dir.glob("*.tif")) + sorted(ext_dir.glob("*.tiff")) + sorted(ext_dir.glob("*.svs")) if ext_dir.exists() else []
    print(f"[extract] done: {len(raw_files)} files, wrote {extracted_gb:.2f} GB (pre-existing {written_before / 1e9:.2f} GB)", flush=True)

    # 3. headers (metadata only)
    with ThreadPoolExecutor(8) as ex:
        hdrs = dict(zip([p.stem for p in raw_files], ex.map(D.read_header, raw_files)))
    for sid, h in hdrs.items():
        if h["error"] or not h["openslide_readable"]:
            problems.append(("slide", sid, f"header/openslide problem: {h['error'] or 'not readable'}", "inspect file"))
    metadata = D.read_metadata_csv(arch_dir / "MetaData_Release_1.0.csv")

    # 4. split, mapping, stats
    split = D.read_split(split_path)
    ids = [r["slide_id"] for r in split]
    mp = D.map_ids(ids, [p.stem for p in raw_files])
    mapped = set(mp["mapped"])
    for s in mp["missing"]:
        problems.append(("slide", s, "official-split slide has no exact-id file in the extracted archives", "obtain slide"))
    for c in mp["duplicate_split_slides"]:
        problems.append(("slide", c, "duplicate slide_id in split", "inspect split"))
    n_cases_split = len({r["case_id"] for r in split})
    mapped_cases = len({r["case_id"] for r in split if r["slide_id"] in mapped})
    coverage = len(mapped) / len(set(ids))
    cc_all = D.class_counts(split)
    cc_mapped = D.class_counts(split, mapped)
    tu_all = D.test_union_class_counts(split)
    tu_mapped = D.test_union_class_counts(split, mapped)
    folds = D.fold_coverage(split, mapped)
    # vendor-label cross-check (class names vs split integer labels)
    lab_mismatch = [r["slide_id"] for r in split
                    if metadata.get(r["slide_id"], {}).get("class", "") != D.CLASS_NAMES[str(r["label"])].lower()]
    meta_hdr_mismatch = [s for s in mapped if metadata.get(s) and (int(metadata[s]["width"] or 0) != int(hdrs[s]["width"] or 0)
                                                                   or int(metadata[s]["height"] or 0) != int(hdrs[s]["height"] or 0))]
    mpp_status_by = {s: D.classify_mpp(h["mpp_x"] or (metadata.get(s, {}).get("mpp") or ""), h["mpp_y"] or (metadata.get(s, {}).get("mpp") or ""))
                     for s, h in hdrs.items()}
    tiff_mpp_present = sum(1 for h in hdrs.values() if h["mpp_source"] in ("tiff_resolution_tags", "openslide_properties"))
    from collections import Counter
    mpp_counter = Counter(mpp_status_by.values())
    mpp_status = "ok" if set(mpp_counter) <= {"ok"} and mpp_counter else ("missing" if mpp_counter.get("missing") else "nonstandard")
    if mpp_counter.get("missing") or not mpp_counter:
        mpp_status = "missing"
    infra_ok = (not bad_md5) and len(raw_files) > 0 and coverage >= pr.MIN_COVERAGE and all(h["openslide_readable"] for h in hdrs.values())
    state, blocker = D.protocol_state(tu_mapped, infra_ok=infra_ok, coverage=coverage)
    if not infra_ok and state == "excluded_by_protocol":
        blocker += "; ALSO infrastructure not ok (see missing_data)"
    print(f"[verdict] {state}: {blocker}", flush=True)

    # 5. manifests (frozen, deterministic, relative paths)
    man_rows = D.build_manifest_rows(split, raw_files, hdrs, metadata, root, recs)
    plan_rows = D.build_plan_rows(man_rows)
    list_rows = D.build_custom_list_rows(man_rows, _rel(ext_dir, root))
    out_man.mkdir(parents=True)
    paths = {}
    paths["manifest"] = out_man / "dhmc_luad_manifest.csv"
    paths["plan"] = out_man / "dhmc_luad_extraction_plan.csv"
    paths["list"] = out_man / "dhmc_luad_custom_list_of_wsis.csv"
    sha = {"manifest": pr.write_manifest(paths["manifest"], man_rows, D.MANIFEST_COLUMNS),
           "plan": pr.write_manifest(paths["plan"], plan_rows, D.PLAN_COLUMNS),
           "list": pr.write_manifest(paths["list"], list_rows, D.CUSTOM_LIST_COLUMNS, sort_key=("wsi",))}
    ncols = {"manifest": (man_rows, D.MANIFEST_COLUMNS), "plan": (plan_rows, D.PLAN_COLUMNS), "list": (list_rows, D.CUSTOM_LIST_COLUMNS)}
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    split_sha = pr.sha256_file(split_path)
    index = [{"dataset": D.DATASET, "manifest_path": _rel(paths[k], root), "n_rows": len(ncols[k][0]), "sha256": sha[k],
              "columns": ";".join(ncols[k][1]), "frozen_utc": now, "split_sha256": split_sha} for k in ("manifest", "plan", "list")]

    # 6. contract rows
    est_full = sum(float(r["est_full_conch_gb"]) for r in plan_rows)
    est_eaf = sum(float(r["est_eaf_gb"]) for r in plan_rows)
    est_tiles = sum(int(r["est_tiles_tissue_assumed"]) for r in plan_rows)
    fmt_set = sorted({h["format"] + ("_pyramidal" if h["pyramidal"] else "_flat") for h in hdrs.values()})
    raw_format = "+".join(fmt_set) if fmt_set else "archive_zip"
    notes = (f"raw extracted from 4 zips to {_rel(ext_dir, root)} ({len(raw_files)} tif, {sum(r['size'] for r in recs) / 1e9:.1f} GB, CRC32 verified per member, "
             f"archive md5 {'OK' if md5_status and all(md5_status.values()) else 'NOT ALL OK/unchecked'}); openslide readable {sum(1 for h in hdrs.values() if h['openslide_readable'])}/{len(hdrs)}; "
             f"mpp from TIFF tags/openslide for {tiff_mpp_present}/{len(hdrs)} slides, rest from vendor MetaData csv; mpp classes {dict(mpp_counter)}; "
             f"exact-id mapping {len(mapped)}/{len(set(ids))} slides, {mapped_cases}/{n_cases_split} cases (no duplicates: {not mp['duplicate_split_slides']}); "
             f"class counts (unique cases, name) {dict(sorted(cc_all.items()))}; test-union class counts {dict(sorted(tu_mapped.items()))}; "
             f"vendor-label vs split-label mismatches: {len(lab_mismatch)}; manifest frozen so a future protocol amendment can reuse it; "
             f"est. future cache size {est_full + est_eaf:.2f} GB (ESTIMATE, {est_tiles} tissue tiles at assumed {D.TISSUE_FRACTION_ASSUMED} tissue fraction); "
             "next_command applies only if the protocol is amended")
    nxt = D.next_command()
    task_row = dict(dataset=D.DATASET, task=D.TASK, raw_available="yes" if raw_files else "no", raw_format=raw_format,
                    mapped_cases=mapped_cases, split_cases=n_cases_split, coverage=round(coverage, 4), mpp_status=mpp_status,
                    manifest_path=_rel(paths["manifest"], root), cache_full_status="absent", cache_eaf_status="absent", blocker=blocker,
                    readiness=state, next_command=nxt, disk_estimate_gb=round(est_full + est_eaf, 3), notes=notes)
    ds_row = dict(dataset=D.DATASET, raw_available="yes" if raw_files else "no", raw_format=raw_format, n_raw_slides=len(raw_files),
                  n_raw_slides_readable=sum(1 for h in hdrs.values() if h["openslide_readable"]), n_split_slides=len(set(ids)),
                  mapped_slides=len(mapped), coverage=round(coverage, 4), mpp_status=mpp_status, manifest_path=_rel(paths["manifest"], root),
                  manifest_sha256=sha["manifest"], cache_full_status="absent", cache_eaf_status="absent", blocker=blocker, readiness=state,
                  next_command=nxt, disk_estimate_gb=round(est_full + est_eaf, 3), notes=notes)
    missing_rows = [dict(dataset=D.DATASET, task=D.TASK, item_type=t, item_id=i, reason=r, action=a, size_gb_estimate="")
                    for t, i, r, a in problems]

    # archives untouched?
    sig_after = D.stat_signature(zips + [arch_dir / "MD5SUMS.txt"])
    unchanged = sig_before == sig_after
    outs = pr.write_readiness_outputs(out_audit, [ds_row], [task_row], missing_rows, index)
    import csv
    with open(out_audit / "dhmc_luad_fold_coverage.csv", "x", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["fold", "role", "slides", "cases", "cases_mapped", "class_counts_cases"])
        for f in folds:
            for role in ("train", "test"):
                w.writerow([f["fold"], role, f[f"{role}_slides"], f[f"{role}_cases"], f[f"{role}_cases_mapped"], json.dumps(f[f"{role}_class_counts"])])
    with open(out_audit / "dhmc_luad_header_audit.csv", "x", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        cols = ["slide_id", "format", "pyramidal", "width", "height", "n_levels", "tile_size", "mpp_x", "mpp_y", "mpp_source",
                "mpp_status_effective", "openslide_readable", "openslide_vendor", "error"]
        w.writerow(cols)
        for s in sorted(hdrs):
            h = hdrs[s]
            w.writerow([s, h["format"], h["pyramidal"], h["width"], h["height"], h["n_levels"], h["tile_size"], h["mpp_x"], h["mpp_y"],
                        h["mpp_source"], mpp_status_by[s], h["openslide_readable"], h["openslide_vendor"], h["error"]])
    summary = {"class_counts_cases": cc_all, "test_union_class_counts": tu_mapped, "folds": folds, "mapped_slides": len(mapped),
               "missing_slides": mp["missing"], "raw_not_in_split": mp["raw_not_in_split"], "vendor_label_mismatch": lab_mismatch,
               "metadata_dim_mismatch": meta_hdr_mismatch, "mpp_classes": dict(mpp_counter), "md5_ok": md5_status,
               "manifest_sha256": sha}
    with open(out_audit / "dhmc_luad_audit_summary.json", "x") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True, default=str)
    status = "complete" if unchanged and not bad_md5 else "complete_with_problems"
    complete = {"status": status, "completed_utc": now, "cpu_only": True, "gpu_used": False, "archives_unchanged": unchanged,
                "extracted_gb": round(extracted_gb, 3), "readiness": state, "n_files": len(raw_files), "manifest_sha256": sha["manifest"]}
    with open(out_audit / "RUN_COMPLETE.json", "x") as fh:
        json.dump(complete, fh, indent=2)
    print(json.dumps(complete, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

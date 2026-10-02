#!/usr/bin/env python
"""CPU-only readiness audit of PathoBench task cptac_ccrcc_dhmc/OncoTreeCode (DHMC ccRCC PNGs + CPTAC-CCRCC DICOM).

Reads zip central directories, PNG headers (first 4 KiB of each member, no extraction), DICOM headers (no pixel
reads). Writes only into NEW directories under $EAF_WSI_ROOT; never modifies the raw data.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.wsi_pipeline.cpu_only import enforce_cpu_only  # noqa: E402

enforce_cpu_only()

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import yaml  # noqa: E402

from src.wsi_pipeline import dhmc_ccrcc_readiness as D  # noqa: E402
from src.wsi_pipeline import pathobench_readiness as P  # noqa: E402

DATASET, TASK = "cptac_ccrcc_dhmc", "OncoTreeCode"
DIAG_TO_CODE = {"Clearcell": 0, "Papillary": 1, "Chromophobe": 2}
GB = 1e9


def snapshot(paths):
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in paths}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("EAF_WSI_ROOT"))
    ap.add_argument("--audit-dir", default=None)
    ap.add_argument("--manifest-dir", default=None)
    ap.add_argument("--skip-md5", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if not a.root:
        sys.exit("EAF_WSI_ROOT / --root required")
    root = Path(a.root)
    wl = root / "datasets/downstream/wsi_level"
    dh_dir = wl / "dhmc_ccrcc_v1/wsi"
    split_dir = wl / "pathobench_v1/splits/cptac_ccrcc_dhmc/OncoTreeCode"
    cptac_raw = wl / "cptac_v1_ext/raw/cptac_ccrcc"
    audit_dir = Path(a.audit_dir or root / "results/audits/pathobench_readiness/dhmc_ccrcc")
    man_dir = Path(a.manifest_dir or root / "manifests/pathobench_readiness_v1/dhmc_ccrcc")
    for d in (audit_dir, man_dir):
        if d.exists() and any(d.iterdir()):
            sys.exit(f"{d} exists and is not empty (never overwrite)")

    archives = sorted(dh_dir.glob("DHMC_wsi_*.zip"))
    watched = archives + [dh_dir / "MD5SUMs.txt", dh_dir / "MetaData_Release_1.1.csv", split_dir / "k=all.tsv"]
    before = snapshot(watched)

    split = D.read_split(split_dir / "k=all.tsv")
    integ = D.split_integrity(split)
    cfg = yaml.safe_load((split_dir / "config.yaml").read_text())
    label_names = {int(k): v for k, v in cfg["label_dict"].items()}

    # ---- archives
    with ThreadPoolExecutor(a.workers) as ex:
        members_lists = list(ex.map(D.list_zip_members, archives))
    members = [m for ml in members_lists for m in ml]
    arch_rec = D.verify_archives(archives, D.read_md5sums(dh_dir / "MD5SUMs.txt"), compute_md5=not a.skip_md5) if a.skip_md5 else None
    if not a.skip_md5:
        # parallel md5 over archives (verify_archives is per-list; run per file)
        def one(p):
            return D.verify_archives([p], D.read_md5sums(dh_dir / "MD5SUMs.txt"), compute_md5=True)[0]
        with ThreadPoolExecutor(a.workers) as ex:
            arch_rec = list(ex.map(one, archives))
    dups = D.find_duplicates(members)

    png_names = {}
    for m in members:
        png_names.setdefault(m["archive"], []).append(m["member"])
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {arc: ex.submit(D.read_png_headers, dh_dir / arc, names) for arc, names in png_names.items()}
        headers = {arc: f.result() for arc, f in futs.items()}
    dh_by_id = {}
    for m in members:
        sid = Path(m["member"]).stem
        h = headers[m["archive"]][m["member"]]
        dh_by_id.setdefault(sid, []).append({**m, **h, "archive_rel": str((dh_dir / m["archive"]).relative_to(root))})
    dh_dup_ids = sorted(k for k, v in dh_by_id.items() if len(v) > 1)
    dhmc_members = {k: v[0] for k, v in dh_by_id.items()}
    fmt_counts = {}
    for v in dhmc_members.values():
        fmt_counts[v["format"]] = fmt_counts.get(v["format"], 0) + 1
    dims = [(v["width"], v["height"]) for v in dhmc_members.values() if v["width"]]

    # ---- DHMC metadata cross-check
    meta = {}
    with open(dh_dir / "MetaData_Release_1.1.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            meta[Path(r["File Name"]).stem] = r
    dh_split = [r for r in split if r["source_cohort"] == "DHMC"]
    label_mismatch = [r["slide_id"] for r in dh_split
                      if r["slide_id"] in meta and DIAG_TO_CODE.get(meta[r["slide_id"]]["Diagnosis"]) != int(r["OncoTreeCode"])]
    not_in_split = sorted(set(dhmc_members) - {r["slide_id"] for r in dh_split})
    not_in_split_diag = {}
    for s in not_in_split:
        d = meta.get(s, {}).get("Diagnosis", "no_metadata")
        not_in_split_diag[d] = not_in_split_diag.get(d, 0) + 1

    # ---- CPTAC DICOM: probe only case dirs referenced by the split
    cp_split = [r for r in split if r["source_cohort"] == "CPTAC"]
    cp_cases = sorted({r["case_id"] for r in cp_split})
    present_cases = [c for c in cp_cases if (cptac_raw / c).is_dir()]
    series_dirs = sorted(p for c in present_cases for p in (cptac_raw / c).glob("*/SM_*") if p.is_dir())
    with ThreadPoolExecutor(a.workers) as ex:
        probes = list(ex.map(D.probe_dicom_series, series_dirs))
    for p, d in zip(probes, series_dirs):
        p["path"] = d
    vol_by_id, nonvol_by_id = {}, {}
    for p in probes:
        (vol_by_id if p["is_volume"] else nonvol_by_id).setdefault(p["container_id"], []).append(p)
    ambiguous = sorted(k for k, v in vol_by_id.items() if len(v) > 1)
    cptac_series = {k: max(v, key=lambda p: p["width"] or 0) for k, v in vol_by_id.items()}

    rel = lambda p: str(Path(p).relative_to(root))  # noqa: E731
    mrows = D.build_manifest_rows(split, label_names, dhmc_members, cptac_series, rel=rel)
    summ = D.summarise_manifest(mrows)
    state, cov = D.decide_state(len(split), summ["n_usable"])
    cov_mapped = summ["n_mapped"] / len(split)

    man_path = man_dir / "dhmc_ccrcc_manifest.csv"
    man_sha = P.write_manifest(man_path, mrows, D.MANIFEST_COLUMNS, sort_key=("slide_id",))
    split_sha = P.sha256_file(split_dir / "k=all.tsv")
    cls = D.class_distribution(split, label_names)

    # ---- missing data
    n_dh_png = sum(1 for r in mrows if r["source_cohort"] == "DHMC" and r["mapped"] == "true")
    dh_bytes = sum(int(r["raw_bytes"]) for r in mrows if r["source_cohort"] == "DHMC" and r["mapped"] == "true")
    mean_series_gb = (sum(p["bytes"] for p in cptac_series.values()) / max(len(cptac_series), 1)) / GB
    missing = []
    if n_dh_png:
        missing.append({"dataset": DATASET, "task": TASK, "item_type": "format_class",
                        "item_id": f"DHMC_png_images_x{n_dh_png}",
                        "reason": f"{n_dh_png} DHMC split slides exist only as flat PNG images (no pyramid, no MPP; "
                                  "not openslide-readable); cannot enter TRIDENT+CONCH 20x/0.5um",
                        "action": "obtain original DHMC whole-slide files (pyramidal, with MPP) or an MPP-bearing conversion; "
                                  "an assumed MPP is not acceptable",
                        "size_gb_estimate": round(dh_bytes / GB, 2)})
    for r in mrows:
        if r["source_cohort"] == "DHMC" and r["mapped"] == "false":
            missing.append({"dataset": DATASET, "task": TASK, "item_type": "slide", "item_id": r["slide_id"],
                            "reason": "DHMC split slide has no PNG in the local archives", "action": "obtain DHMC slide",
                            "size_gb_estimate": ""})
        if r["source_cohort"] != "CPTAC":
            continue
        sid = r["slide_id"]
        if r["mapped"] == "false":
            if r["case_id"] not in present_cases:
                why = "case directory absent from cptac_v1_ext/raw/cptac_ccrcc"
            elif sid in nonvol_by_id:
                why = "ContainerIdentifier resolves only to OVERVIEW/LABEL/THUMBNAIL series (no tissue VOLUME series)"
            else:
                why = "no DICOM series with this ContainerIdentifier in the case directory"
            missing.append({"dataset": DATASET, "task": TASK, "item_type": "slide", "item_id": sid, "reason": why,
                            "action": "download the CPTAC-CCRCC tissue (VOLUME) DICOM series for this slide id",
                            "size_gb_estimate": round(mean_series_gb, 3)})
        elif r["usable_for_pipeline"] == "false":
            missing.append({"dataset": DATASET, "task": TASK, "item_type": "slide", "item_id": sid,
                            "reason": "DICOM VOLUME series mapped but no valid PixelSpacing/MPP", "action": "verify pixel spacing",
                            "size_gb_estimate": ""})
    missing.sort(key=lambda m: (m["item_type"], m["item_id"]))

    # ---- state rows
    n_rows = len(split)
    ms = summ["mapped_by_cohort"]
    us = summ["usable_by_cohort"]
    cp_map = ms.get("CPTAC", {"n_covered": 0, "n": 0})
    dh_map = ms.get("DHMC", {"n_covered": 0, "n": 0})
    cp_use = us.get("CPTAC", {"n_covered": 0})["n_covered"]
    n_nonvol = sum(1 for r in cp_split if r["slide_id"] not in cptac_series and r["slide_id"] in nonvol_by_id)
    blocker = (f"only {summ['n_usable']}/{n_rows} split rows ({cov:.3f}) are mapped pyramidal WSIs with valid MPP (need >= {P.MIN_COVERAGE}). "
               f"DHMC: {dh_map['n_covered']}/{dh_map['n']} rows mapped but all are flat PNGs without pyramid/MPP "
               f"(0 usable). CPTAC C3L/C3N DICOM: {cp_map['n_covered']}/{cp_map['n']} rows mapped to VOLUME series "
               f"({cp_use} with valid pixel spacing); {cp_map['n'] - cp_map['n_covered']} unmapped "
               f"({n_nonvol} resolve only to OVERVIEW/LABEL/THUMBNAIL series). Subtype is confounded with cohort "
               f"(Cramer's V={cls['cases']['cramers_v']['v']:.3f} over unique cases).")
    next_cmd = ("NO GPU COMMAND APPLIES until the data blocker is resolved. Data-completion action: obtain the original DHMC "
                "ccRCC whole-slide files (pyramidal, with MPP) instead of the PNG exports, and download the remaining "
                f"CPTAC-CCRCC tissue DICOM series for the {cp_map['n'] - cp_map['n_covered']} unmapped CPTAC split slide ids "
                "(see pathobench_missing_data.csv); then re-run scripts/evaluation/prepare_dhmc_ccrcc_readiness.py to a new "
                "output directory.")
    rel_man = rel(man_path)
    n_readable = sum(1 for p in cptac_series.values() if p["mpp_um"] is not None)
    disk = round(sum(float(m["size_gb_estimate"]) for m in missing if m["size_gb_estimate"] != "" and m["item_type"] == "slide"), 2)
    notes = (f"State rule: usable = mapped & pyramidal WSI & valid MPP; coverage column = usable/split rows. Raw-located "
             f"coverage (any format) = {summ['n_mapped']}/{n_rows} = {cov_mapped:.3f}. Task key {DATASET}/{TASK} (registry dataset "
             "dhmc_ccrcc). DHMC case_id == image id (no patient linkage available). Archives NOT extracted (headers read in place); "
             "PNG dims read from IHDR. disk_estimate_gb = mean-series-size x unmapped CPTAC slides; DHMC replacement WSI size unknown "
             f"(existing PNGs = {dh_bytes / GB:.1f} GB).")
    trow = {"dataset": DATASET, "task": TASK, "raw_available": "partial", "raw_format": "png-in-zip (DHMC) + dicom_sm (CPTAC)",
            "mapped_cases": len({r["case_id"] for r in mrows if r["usable_for_pipeline"] == "true"}),
            "split_cases": integ["n_unique_cases"], "coverage": f"{cov:.4f}", "mpp_status": "missing (DHMC PNG); dicom_pixel_spacing (CPTAC mapped)",
            "manifest_path": rel_man, "cache_full_status": "absent", "cache_eaf_status": "absent", "blocker": blocker if state == "blocked_data" else "",
            "readiness": state, "next_command": next_cmd, "disk_estimate_gb": disk, "notes": notes}
    drow = {"dataset": DATASET, "raw_available": "partial", "raw_format": "png-in-zip + dicom_sm",
            "n_raw_slides": len(dhmc_members) + len(cptac_series) , "n_raw_slides_readable": n_readable,
            "n_split_slides": n_rows, "mapped_slides": summ["n_usable"], "coverage": f"{cov:.4f}",
            "mpp_status": trow["mpp_status"], "manifest_path": rel_man, "manifest_sha256": man_sha, "cache_full_status": "absent",
            "cache_eaf_status": "absent", "blocker": trow["blocker"], "readiness": state, "next_command": next_cmd,
            "disk_estimate_gb": disk, "notes": notes}
    frozen = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    idx = {"dataset": DATASET, "manifest_path": rel_man, "n_rows": len(mrows), "sha256": man_sha,
           "columns": "|".join(D.MANIFEST_COLUMNS), "frozen_utc": frozen, "split_sha256": split_sha}
    P.write_readiness_outputs(audit_dir, [drow], [trow], missing, [idx])

    # ---- extra audit artefacts
    with open(audit_dir / "archive_inventory.csv", "x", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["archive", "member", "size", "compress_size", "crc32", "format", "width", "height", "mpp_status"])
        for m in members:
            h = headers[m["archive"]][m["member"]]
            w.writerow([m["archive"], m["member"], m["size"], m["compress_size"], m["crc32"], h["format"], h["width"], h["height"], h["mpp_status"]])
    after = snapshot(watched)
    raw_unchanged = before == after
    report = {
        "split_integrity": integ, "archives": arch_rec, "n_members": len(members), "member_total_bytes": sum(m["size"] for m in members),
        "duplicates": {**dups, "duplicate_dhmc_ids": dh_dup_ids}, "dhmc_formats": fmt_counts,
        "dhmc_png_dims": {"n": len(dims), "min_w": min(dims)[0] if dims else None, "max_w": max(d[0] for d in dims) if dims else None,
                          "min_h": min(d[1] for d in dims) if dims else None, "max_h": max(d[1] for d in dims) if dims else None},
        "dhmc_metadata_label_mismatch": label_mismatch, "dhmc_members_not_in_split": len(not_in_split),
        "dhmc_members_not_in_split_diagnosis": not_in_split_diag,
        "cptac": {"split_cptac_rows": len(cp_split), "split_cptac_cases": len(cp_cases), "case_dirs_present": len(present_cases),
                  "series_probed": len(probes), "volume_series": sum(p["is_volume"] for p in probes),
                  "volume_container_ids": len(vol_by_id), "ambiguous_container_ids": ambiguous,
                  "transfer_syntaxes": sorted({p["transfer_syntax"] for p in probes}),
                  "mpp_um_values": sorted({p["mpp_um"] for p in cptac_series.values() if p["mpp_um"]})[:20],
                  "headers_not_ok": sum(p["n_headers_ok"] < p["n_files"] for p in probes)},
        "coverage": summ, "class_distribution": cls, "state": state, "coverage_usable": cov, "coverage_mapped": cov_mapped,
        "manifest": {"path": rel_man, "sha256": man_sha}, "raw_unchanged": raw_unchanged,
    }
    with open(audit_dir / "dhmc_ccrcc_audit.json", "x") as fh:
        json.dump(report, fh, indent=1, default=str, sort_keys=True)
    done = {"status": "complete", "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "cpu_only": True,
            "gpu_used": False, "raw_unchanged": raw_unchanged, "n_rows_split": n_rows, "n_mapped": summ["n_mapped"],
            "n_usable": summ["n_usable"], "coverage": cov, "coverage_mapped": cov_mapped, "readiness": state}
    with open(audit_dir / "RUN_COMPLETE.json", "x") as fh:
        json.dump(done, fh, indent=1)
    print(json.dumps(done, indent=1))
    return done


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""CPU-only definitive PANDA readiness under the shared PathoBench readiness contract.

Reuses src.wsi_pipeline.panda_audit; reads file names/sizes, train.csv, the official split and the previous audit JSON.
Never decodes slides, never touches the network, never downloads (the downloader is written, NOT executed), never
modifies raw data or previous audit outputs. Writes ONLY into NEW directories:
    $EAF_WSI_ROOT/results/audits/pathobench_readiness/panda/
    $EAF_WSI_ROOT/manifests/pathobench_readiness_v1/panda/

    export EAF_WSI_ROOT=<store root> OMP_NUM_THREADS=8
    python scripts/evaluation/prepare_panda_readiness.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.wsi_pipeline.cpu_only import enforce_cpu_only  # noqa: E402

enforce_cpu_only()  # BEFORE anything that could import torch

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

from src.wsi_pipeline import panda_audit as pa  # noqa: E402
from src.wsi_pipeline import panda_readiness as pr  # noqa: E402
from src.wsi_pipeline.pathobench_readiness import (  # noqa: E402
    DATASET_COLUMNS, MANIFEST_INDEX_COLUMNS, sha256_file, write_manifest, write_readiness_outputs)


def write_csv(path: Path, columns, rows) -> None:
    with open(path, "x", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(columns)
        for r in rows:
            w.writerow([r.get(c, "") for c in columns])


def raw_fingerprint(sizes: dict[str, int]) -> str:
    h = hashlib.sha256()
    for k in sorted(sizes):
        h.update(f"{k}:{sizes[k]}\n".encode())
    return h.hexdigest()


def run(root: Path, out_dir: Path | None = None, man_dir: Path | None = None) -> dict:
    out_dir = out_dir or root / pr.AUDIT_REL
    man_dir = man_dir or root / pr.MANIFEST_REL
    for d in (out_dir, man_dir):
        if d.exists() and any(d.iterdir()):
            raise SystemExit(f"{d} already exists and is not empty (outputs go to NEW dirs only)")
    sizes = pr.scan_local_images(root / pr.RAW_REL)
    fp_before = raw_fingerprint(sizes)
    official = pa.read_official(root / pr.SPLIT_REL)
    meta = pa.read_meta(root / pr.TRAIN_CSV_REL)
    off_ids = {r["slide_id"] for r in official}
    ov = pa.id_overlap(set(sizes), off_ids, set(meta))
    rows = pa.build_table(official, meta, set(sizes) & off_ids)
    n_off, n_loc = len(rows), sum(r["in_local"] for r in rows)
    loc_counts = pa.per_role_class_counts(rows, True)
    off_counts = pa.per_role_class_counts(rows, False)
    elig_local = pa.eligibility(loc_counts.get("test", {}))
    elig_off = pa.eligibility(off_counts.get("test", {}))
    roles = sorted({r["role"] for r in rows})
    role_tab = {ro: {"official": sum(r["role"] == ro for r in rows), "local": sum(r["role"] == ro and r["in_local"] for r in rows)}
                for ro in roles}

    # previous audit numbers are REUSED (verdicts/permutation/contiguity are not recomputed differently)
    prev_path = root / pr.PREVIOUS_AUDIT_JSON_REL
    prev = json.loads(prev_path.read_text())
    checks = {
        "n_missing": (ov["n_missing"], prev["id_overlap"]["n_missing"]),
        "n_local_in_official": (ov["n_local_in_official"], prev["id_overlap"]["n_local_in_official"]),
        "n_local_not_official": (ov["n_local_not_official"], prev["id_overlap"]["n_local_not_official"]),
        "roles": (role_tab, prev["split"]["roles"]),
        "min_test_local": (elig_local["minority_test_cases"], prev["eligibility"]["local_test_frozen_rule"]["minority_test_cases"]),
        "min_test_official": (elig_off["minority_test_cases"], prev["eligibility"]["official_test_frozen_rule"]["minority_test_cases"]),
    }
    bad = {k: v for k, v in checks.items() if v[0] != v[1]}
    if bad:
        raise SystemExit(f"current listing disagrees with the previous audit (local files changed?): {bad}")
    crit = prev["criteria_results"]
    contig = prev["contiguity"]

    stats = pr.size_stats(rows, sizes)
    ckpath = pr.find_checksum_list(root)
    checksums = pr.load_checksums(ckpath) if ckpath else {}
    missing_rows = pr.build_missing_rows(rows, stats, checksums)
    local_rows = pr.build_local_rows(rows, sizes, meta)
    est_rows = pr.missing_as_estimator_rows(missing_rows)
    fp = pr.footprint(est_rows, stats)
    # cross-check vs previous missing manifest
    with open(root / pr.PREVIOUS_MISSING_REL, newline="") as fh:
        prev_missing_ids = {r["slide_id"] for r in csv.DictReader(fh)}
    same_missing_set = prev_missing_ids == {m["slide_id"] for m in missing_rows}
    assert len(missing_rows) == n_off - n_loc == ov["n_missing"]

    # ---- frozen manifests (new dir)
    man_dir.mkdir(parents=True, exist_ok=True)
    frozen = {}
    for name, rws, cols in ((pr.MISSING_MANIFEST, missing_rows, pr.MISSING_MANIFEST_COLUMNS),
                            (pr.LOCAL_MANIFEST, local_rows, pr.LOCAL_MANIFEST_COLUMNS)):
        sha = write_manifest(man_dir / name, rws, cols, sort_key=("slide_id",))
        frozen[name] = {"n_rows": len(rws), "sha256": sha, "columns": cols}
    split_sha = sha256_file(root / pr.SPLIT_REL)
    manifest_rel = (pr.MANIFEST_REL / pr.MISSING_MANIFEST).as_posix()

    # ---- extra audit CSVs
    out_dir.mkdir(parents=True, exist_ok=True)
    cov_isup = pa.coverage_table(rows, "isup", pa.CLASSES)
    provs = sorted({r["provider"] for r in rows})
    cov_prov = pa.coverage_table(rows, "provider", provs)
    cov_cols = ("role", "key", "value", "n_official", "n_local", "coverage", "expected_under_random", "deviation", "local_prop", "official_prop")
    write_csv(out_dir / "panda_coverage_by_role_isup.csv", cov_cols, cov_isup)
    write_csv(out_dir / "panda_coverage_by_role_provider.csv", cov_cols, cov_prov)
    miss_by = {(ro, c): off_counts.get(ro, {}).get(c, 0) - loc_counts.get(ro, {}).get(c, 0) for ro in roles for c in pa.CLASSES}
    write_csv(out_dir / "panda_missing_by_role_isup.csv", ("role", "isup", "n_official", "n_local", "n_missing"),
              [{"role": ro, "isup": c, "n_official": off_counts.get(ro, {}).get(c, 0), "n_local": loc_counts.get(ro, {}).get(c, 0),
                "n_missing": miss_by[(ro, c)]} for ro in roles for c in pa.CLASSES])
    write_csv(out_dir / "panda_outside_split_tiffs.csv", pr.LOCAL_MANIFEST_COLUMNS,
              [r for r in local_rows if r["in_official_split"] == "no"])
    size_rows = [{"group": "overall", "key": "all", **stats["overall"]}]
    size_rows += [{"group": "isup", "key": k, **v} for k, v in stats["by_isup"].items()]
    size_rows += [{"group": "provider", "key": k, **v} for k, v in stats["by_provider"].items()]
    size_rows += [{"group": "provider|isup", "key": f"{k[0]}|{k[1]}", **v} for k, v in stats["by_provider_isup"].items()]
    write_csv(out_dir / "panda_local_size_stats.csv", ("group", "key", "n", "mean", "sd"),
              [{**r, "mean": f"{r['mean']:.1f}", "sd": f"{r['sd']:.1f}"} for r in size_rows])
    fp_rows = []
    for scope, d in fp.items():
        for est, gb in d["estimators_gb"].items():
            fp_rows.append({"scope": scope, "n_slides": d["n_slides"], "estimator": est, "total_gb": f"{gb:.2f}"})
        fp_rows.append({"scope": scope, "n_slides": d["n_slides"], "estimator": "range_min", "total_gb": f"{d['min_gb']:.2f}"})
        fp_rows.append({"scope": scope, "n_slides": d["n_slides"], "estimator": "range_max", "total_gb": f"{d['max_gb']:.2f}"})
        fp_rows.append({"scope": scope, "n_slides": d["n_slides"], "estimator": "class_mean_ci95_low", "total_gb": f"{d['ci95_gb'][0]:.2f}"})
        fp_rows.append({"scope": scope, "n_slides": d["n_slides"], "estimator": "class_mean_ci95_high", "total_gb": f"{d['ci95_gb'][1]:.2f}"})
    write_csv(out_dir / "panda_disk_footprint_estimates.csv", ("scope", "n_slides", "estimator", "total_gb"), fp_rows)
    write_csv(out_dir / "panda_exploratory_criteria.csv", ("criterion", "definition", "value", "holds"),
              [{"criterion": k, "definition": pa.CRITERIA[k], "value": v["value"], "holds": v["holds"]} for k, v in crit.items()])

    # ---- contract rows
    test_cov = role_tab["test"]["local"] / role_tab["test"]["official"]
    full_gb, test_gb = fp["all"]["central_gb"], fp["test"]["central_gb"]
    checksum_note = (f"Checksum list: {ckpath}." if ckpath else
                     "No checksum list found under sources/** or panda_v1: sha256_expected is empty (not invented); the "
                     "downloader records sha256 in its ledger and checks size + TIFF header.")
    trow = pr.task_row(n_local=n_loc, n_official=n_off, min_test_local=elig_local["minority_test_cases"],
                       min_test_official=elig_off["minority_test_cases"], tier_local=elig_local["tier"],
                       tier_official=elig_off["tier"], test_cov=test_cov, n_missing=len(missing_rows), full_gb=full_gb,
                       test_gb=test_gb, manifest_rel=manifest_rel, checksum_note=checksum_note)
    drow = {
        "dataset": pr.DATASET, "raw_available": "partial", "raw_format": "tiff", "n_raw_slides": len(sizes),
        "n_raw_slides_readable": "", "n_split_slides": n_off, "mapped_slides": n_loc, "coverage": trow["coverage"],
        "mpp_status": trow["mpp_status"], "manifest_path": manifest_rel, "manifest_sha256": frozen[pr.MISSING_MANIFEST]["sha256"],
        "cache_full_status": "absent", "cache_eaf_status": "absent", "blocker": trow["blocker"], "readiness": "blocked_data",
        "next_command": trow["next_command"], "disk_estimate_gb": trow["disk_estimate_gb"],
        "notes": (f"{len(sizes)} local tiffs = {n_loc} official + {ov['n_local_not_official']} outside the official split "
                  f"(listed in panda_outside_split_tiffs.csv, all in train.csv, flagged in {pr.LOCAL_MANIFEST}); readability of "
                  f"the raw tiffs not verified (no decoding). " + trow["notes"]),
    }
    assert list(drow) == list(DATASET_COLUMNS)
    frozen_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    index_rows = [{"dataset": pr.DATASET, "manifest_path": (pr.MANIFEST_REL / n).as_posix(), "n_rows": f["n_rows"], "sha256": f["sha256"],
                   "columns": ";".join(f["columns"]), "frozen_utc": frozen_utc, "split_sha256": split_sha}
                  for n, f in sorted(frozen.items())]
    assert list(index_rows[0]) == list(MANIFEST_INDEX_COLUMNS)
    write_readiness_outputs(out_dir, [drow], [trow], pr.missing_data_rows(est_rows, stats), index_rows)
    (out_dir / "panda_next_commands.sh").write_text(
        "#!/usr/bin/env bash\n# NOT executed by the audit.\n# --- (1) DATA action (network; Kaggle credentials; explicit user decision) ---\n"
        + pr.next_command().split("  #")[0].replace(" && ", "\n") + "\n"
        "# --- (2) GPU action, ONLY after the download is complete, re-audited and a full-split manifest is frozen ---\n"
        + "\n".join("# " + c for c in pr.gpu_commands()) + "\n")

    audit = {
        "coverage": {"n_official": n_off, "n_local_official": n_loc, "n_missing": len(missing_rows), "roles": role_tab,
                     "local_counts_by_role_class": loc_counts, "official_counts_by_role_class": off_counts,
                     "n_local_tiffs": len(sizes), "n_outside_official_split": ov["n_local_not_official"]},
        "sampling_bias_reused_from_previous_audit": {"contiguity": contig, "criteria": crit, "source": str(prev_path),
                                                     "distances": prev["distances"]},
        "eligibility": {"local": elig_local, "official": elig_off},
        "size_stats_bytes": {"overall": stats["overall"], "by_isup": {str(k): v for k, v in stats["by_isup"].items()},
                             "by_provider": stats["by_provider"]},
        "footprint_gb": fp, "same_missing_set_as_previous_audit": same_missing_set,
        "checksum_list": str(ckpath) if ckpath else None, "n_checksums": len(checksums),
        "manifests": frozen, "previous_audit_consistency": {k: list(map(str, v)) for k, v in checks.items()},
    }
    (out_dir / "panda_definitive_audit.json").write_text(json.dumps(audit, indent=2, default=str))
    fp_after = raw_fingerprint(pr.scan_local_images(root / pr.RAW_REL))
    done = {"status": "complete", "completed_utc": datetime.now(timezone.utc).isoformat(), "cpu_only": True, "gpu_used": False,
            "network_used": False, "raw_unchanged": fp_before == fp_after, "downloader_executed": False,
            "manifest_sha256": {n: f["sha256"] for n, f in sorted(frozen.items())}, "out_dir": str(out_dir), "manifest_dir": str(man_dir)}
    (out_dir / "RUN_COMPLETE.json").write_text(json.dumps(done, indent=2))
    return {"audit": audit, "done": done, "task_row": trow, "dataset_row": drow}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="WSI store root (default: $EAF_WSI_ROOT)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--manifest-dir", default=None)
    a = ap.parse_args(argv)
    root_s = a.root or os.environ.get("EAF_WSI_ROOT")
    if not root_s or not Path(root_s).expanduser().is_dir():
        raise SystemExit("EAF_WSI_ROOT must point to the WSI store (or pass --root)")
    res = run(Path(root_s).expanduser(), Path(a.out_dir) if a.out_dir else None, Path(a.manifest_dir) if a.manifest_dir else None)
    from src.wsi_pipeline.cpu_only import assert_no_cuda_initialised

    assert_no_cuda_initialised()
    print(json.dumps({"done": res["done"], "readiness": res["task_row"]["readiness"], "blocker": res["task_row"]["blocker"],
                      "footprint_gb": {k: {"central": v["central_gb"], "min": v["min_gb"], "max": v["max_gb"], "ci95": v["ci95_gb"]}
                                       for k, v in res["audit"]["footprint_gb"].items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

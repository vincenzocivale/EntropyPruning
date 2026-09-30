#!/usr/bin/env python
"""CPU-only metadata/file-listing audit of the partial local PANDA download.

Reads: official PathoBench split (k=all.tsv), raw train.csv, directory listing of the raw tiffs (names+sizes only).
Writes ONLY new files under $EAF_WSI_ROOT/results/audits/panda_readiness/.
"""
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))  # runnable as a plain script

from src.wsi_pipeline.cpu_only import enforce_cpu_only  # noqa: E402

enforce_cpu_only()

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
from collections import Counter  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from src.wsi_pipeline import panda_audit as pa  # noqa: E402

DS = "datasets/downstream/wsi_level"


def run(root: Path, out_dir: Path, n_perm: int = pa.N_PERM, seed: int = pa.SEED, argv=None) -> dict:
    raw = root / DS / "panda_v1"
    img_dir = raw / "wsi" / "train_images"
    tsv = root / DS / "pathobench_v1/splits/panda/isup_grade/k=all.tsv"
    out_dir.mkdir(parents=True, exist_ok=False)
    names, sizes = [], {}
    for base in (img_dir, raw / "wsi" / "train_label_masks"):
        if base.is_dir():
            for e in os.scandir(base):
                names.append(e.name)
                if base == img_dir:
                    sizes[e.name.rsplit(".", 1)[0]] = e.stat().st_size
    files = pa.classify_files(names)
    official = pa.read_official(tsv)
    meta = pa.read_meta(raw / "train.csv")
    off_ids = {r["slide_id"] for r in official}
    local = set(files["images"])
    ov = pa.id_overlap(local, off_ids, set(meta))
    rows = pa.build_table(official, meta, local & off_ids)
    mismatch = sum(1 for r in rows if r["slide_id"] in meta and str(r["isup"]) != meta[r["slide_id"]]["isup"])

    n_loc = sum(r["in_local"] for r in rows)
    roles = sorted({r["role"] for r in rows})
    role_tab = {ro: {"official": sum(r["role"] == ro for r in rows),
                     "local": sum(r["role"] == ro and r["in_local"] for r in rows)} for ro in roles}
    cov_isup = pa.coverage_table(rows, "isup", pa.CLASSES)
    provs = sorted({r["provider"] for r in rows})
    cov_prov = pa.coverage_table(rows, "provider", provs)
    gleas = sorted({r["gleason"] for r in rows})
    cov_gl = pa.coverage_table(rows, "gleason", gleas)
    # label composition = provider x isup
    for r in rows:
        r["prov_isup"] = f"{r['provider']}|{r['isup']}"
    cov_pi = pa.coverage_table(rows, "prov_isup")
    # gleason pattern (primary, secondary) separately
    for r in rows:
        g = r["gleason"].split("+")
        r["gl_primary"] = g[0] if len(g) == 2 else "na"
        r["gl_secondary"] = g[1] if len(g) == 2 else "na"
    cov_g1 = pa.coverage_table(rows, "gl_primary")
    cov_g2 = pa.coverage_table(rows, "gl_secondary")

    def dist(cov, key_vals, role="ALL"):
        sel = [c for c in cov if c["role"] == role and c["value"] in key_vals]
        return pa.distribution_distance([c["n_local"] for c in sel], [c["n_official"] for c in sel])
    distances = {"isup_all": dist(cov_isup, pa.CLASSES), "provider_all": dist(cov_prov, provs)}
    for ro in roles:
        distances[f"isup_{ro}"] = dist(cov_isup, pa.CLASSES, ro)
    distances["gleason_all"] = dist(cov_gl, gleas)

    isup_codes = np.array([r["isup"] for r in rows])
    prov_codes = np.array([provs.index(r["provider"]) for r in rows])
    pref_codes, chars = pa.prefix_codes(rows)
    mask = np.array([r["in_local"] for r in rows])
    perm = {"isup": pa.permutation_test(isup_codes, n_loc, 6, seed, n_perm, mask),
            "provider": pa.permutation_test(prov_codes, n_loc, len(provs), seed, n_perm, mask),
            "id_prefix": pa.permutation_test(pref_codes, n_loc, len(chars), seed, n_perm, mask),
            "role": pa.permutation_test(np.array([roles.index(r["role"]) for r in rows]), n_loc, len(roles), seed, n_perm, mask)}
    perm["provider"]["categories"] = provs
    perm["id_prefix"]["categories"] = chars
    perm["role"]["categories"] = roles
    contig = pa.contiguity_diagnostics(rows)
    ext_size_isup = {}
    for c in pa.CLASSES:
        s = [sizes[r["slide_id"]] for r in rows if r["in_local"] and r["isup"] == c]
        ext_size_isup[c] = float(np.mean(s)) if s else float("nan")
    avg_size = float(np.mean([sizes[r["slide_id"]] for r in rows if r["in_local"]]))

    # missing manifest
    mp = out_dir / "panda_missing_manifest.csv"
    n_missing = 0
    with open(mp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["slide_id", "official_split_role", "isup_grade", "gleason", "provider", "in_local", "reason"])
        for r in rows:
            if not r["in_local"]:
                n_missing += 1
                w.writerow([r["slide_id"], r["role"], r["isup"], r["gleason"], r["provider"], False,
                            "official slide absent from raw train_images (partial download); no mask/other file present"])

    # eligibility / counts
    loc_counts = pa.per_role_class_counts(rows, True)
    off_counts = pa.per_role_class_counts(rows, False)
    elig_local = pa.eligibility(loc_counts.get("test", {}))
    elig_off = pa.eligibility(off_counts.get("test", {}))
    miss_by = {ro: {c: off_counts.get(ro, {}).get(c, 0) - loc_counts.get(ro, {}).get(c, 0) for c in pa.CLASSES} for ro in roles}
    dl = {"missing_by_role_class": miss_by, "n_missing": n_missing, "avg_local_file_bytes": avg_size,
          "full_download_gb": sum(miss_by[ro][c] * ext_size_isup[c] for ro in roles for c in pa.CLASSES) / 1e9,
          "test_only_missing": sum(miss_by.get("test", {}).values()),
          "test_only_gb": sum(miss_by.get("test", {}).get(c, 0) * ext_size_isup[c] for c in pa.CLASSES) / 1e9,
          "local_total_gb": sum(sizes[r["slide_id"]] for r in rows if r["in_local"]) / 1e9,
          "note": "full official split (train+test) is required for a valid benchmark (train for probe fitting, "
                  "complete official test for comparability); test-only completion is the lower bound"}

    # criteria (thresholds fixed in panda_audit.CRITERIA)
    tcov = role_tab.get("test", {"official": 0, "local": 0})
    trcov = role_tab.get("train", {"official": 0, "local": 0})
    crit = {
        "C1_test_coverage_ge_0.5": {"value": tcov["local"] / max(tcov["official"], 1), "holds": tcov["local"] / max(tcov["official"], 1) >= 0.5},
        "C2_min_class_test_ge_20": {"value": elig_local["minority_test_cases"], "holds": elig_local["minority_test_cases"] >= 20},
        "C3_isup_perm_p_ge_0.05": {"value": perm["isup"]["p_value"], "holds": perm["isup"]["p_value"] >= 0.05},
        "C4_provider_perm_p_ge_0.05": {"value": perm["provider"]["p_value"], "holds": perm["provider"]["p_value"] >= 0.05},
        "C5_id_prefix_perm_p_ge_0.05": {"value": perm["id_prefix"]["p_value"], "holds": perm["id_prefix"]["p_value"] >= 0.05},
        "C6_train_coverage_ge_0.5": {"value": trcov["local"] / max(trcov["official"], 1), "holds": trcov["local"] / max(trcov["official"], 1) >= 0.5},
    }
    crit_desc = pa.CRITERIA
    exploratory_ok = all(v["holds"] for v in crit.values())
    blocking = "BLOCKED_RAW_PARTIAL_DOWNLOAD: only %d/%d official slides local (%d missing)" % (n_loc, len(rows), n_missing)

    # audit CSV
    ap = out_dir / "panda_readiness_audit.csv"
    cols = ["row_type", "split_role", "variable", "value", "n_official", "n_local", "coverage", "expected_under_random",
            "deviation", "local_class_prop", "official_class_prop", "provider_mix_local", "provider_mix_official", "blocking_issue"]
    def pmix(sub):
        c = Counter(r["provider"] for r in sub)
        n = sum(c.values())
        return ";".join(f"{p}={c[p] / n:.3f}" for p in provs) if n else ""
    with open(ap, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for (var, cov) in (("isup_grade", cov_isup), ("provider", cov_prov), ("gleason_primary", cov_g1),
                           ("gleason_secondary", cov_g2), ("gleason_score", cov_gl), ("provider|isup", cov_pi)):
            for c in cov:
                sub_all = [r for r in rows if c["role"] in ("ALL", r["role"]) and str(r[{"isup_grade": "isup", "provider": "provider", "gleason_primary": "gl_primary", "gleason_secondary": "gl_secondary", "gleason_score": "gleason", "provider|isup": "prov_isup"}[var]]) == str(c["value"])]
                w.writerow({"row_type": "role_x_class" if var == "isup_grade" and c["role"] != "ALL" else "breakdown",
                            "split_role": c["role"], "variable": var, "value": c["value"], "n_official": c["n_official"],
                            "n_local": c["n_local"], "coverage": f"{c['coverage']:.4f}",
                            "expected_under_random": f"{c['expected_under_random']:.2f}", "deviation": f"{c['deviation']:.2f}",
                            "local_class_prop": f"{c['local_prop']:.4f}", "official_class_prop": f"{c['official_prop']:.4f}",
                            "provider_mix_local": pmix([r for r in sub_all if r["in_local"]]),
                            "provider_mix_official": pmix(sub_all), "blocking_issue": blocking})
        for ro in ["ALL"] + roles:
            sub = [r for r in rows if ro in ("ALL", r["role"])]
            o, l = len(sub), sum(r["in_local"] for r in sub)
            w.writerow({"row_type": "summary", "split_role": ro, "variable": "all_slides", "value": "", "n_official": o,
                        "n_local": l, "coverage": f"{l / o:.4f}", "expected_under_random": f"{n_loc * o / len(rows):.2f}",
                        "deviation": f"{l - n_loc * o / len(rows):.2f}", "local_class_prop": "", "official_class_prop": "",
                        "provider_mix_local": pmix([r for r in sub if r["in_local"]]), "provider_mix_official": pmix(sub),
                        "blocking_issue": blocking})
        for k, v in perm.items():
            w.writerow({"row_type": "summary", "split_role": "ALL", "variable": f"perm_test_{k}", "value": f"chi2={v['chi2_observed']:.3f}",
                        "coverage": "", "deviation": f"p={v['p_value']:.4f}", "blocking_issue": blocking})

    res = {
        "provenance": {"generated_utc": datetime.now(timezone.utc).isoformat(), "command": " ".join(argv or sys.argv),
                       "python": platform.python_version(), "numpy": np.__version__, "EAF_WSI_ROOT": str(root),
                       "inputs": {"official_split": str(tsv), "train_csv": str(raw / "train.csv"), "image_dir": str(img_dir)},
                       "seed": seed, "n_perm": n_perm, "cpu_only": True, "slide_decoding": False,
                       "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")},
        "files": {k: (v if k in ("n_image_files", "n_mask_files") else (len(v) if isinstance(v, list) else v))
                  for k, v in files.items()} | {"unrelated_files_sample": files["unrelated"][:10],
                                                "label_masks_dir_present": (raw / "wsi" / "train_label_masks").is_dir()},
        "id_overlap": {k: (v if k != "local_not_official_ids" else v[:5]) for k, v in ov.items()},
        "label_mismatch_train_csv_vs_official": mismatch,
        "split": {"folds": ["fold_0"], "roles": role_tab},
        "isup_coverage": [c for c in cov_isup],
        "provider_coverage": cov_prov,
        "distances": distances, "permutation": perm, "contiguity": contig,
        "eligibility": {"local_test_frozen_rule": elig_local, "official_test_frozen_rule": elig_off,
                        "local_counts_by_role_class": loc_counts, "official_counts_by_role_class": off_counts},
        "download_requirement": dl,
        "criteria_definitions": crit_desc, "criteria_results": crit,
        "exploratory_use_all_criteria_hold": exploratory_ok,
        "blocking_issue": blocking, "n_missing_manifest_rows": n_missing,
    }
    (out_dir / "panda_readiness_audit.json").write_text(json.dumps(res, indent=2, default=str))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("EAF_WSI_ROOT"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--n-perm", type=int, default=pa.N_PERM)
    ap.add_argument("--seed", type=int, default=pa.SEED)
    a = ap.parse_args()
    root = Path(a.root)
    out = Path(a.out_dir) if a.out_dir else root / "results/audits/panda_readiness"
    r = run(root, out, a.n_perm, a.seed)
    print(json.dumps({k: r[k] for k in ("split", "id_overlap", "criteria_results", "exploratory_use_all_criteria_hold")}, indent=1, default=str))


if __name__ == "__main__":
    main()

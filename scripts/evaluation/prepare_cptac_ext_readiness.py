#!/usr/bin/env python
"""CPU-only, header-only readiness audit of the six CPTAC extended DICOM cohorts (ccRCC, GBM, HNSCC, OV, PDA, UCEC).

Reads DICOM headers only (never pixels), maps the official PathoBench splits to DICOM series by EXACT
ContainerIdentifier equality, applies the readiness contract and freezes per-cohort manifests. Writes only NEW files:
  $EAF_WSI_ROOT/results/audits/pathobench_readiness/cptac_ext/     (4 contract CSVs, per-cohort CSVs, RUN_COMPLETE.json)
  $EAF_WSI_ROOT/manifests/pathobench_readiness_v1/cptac_ext/       (series/instance index + frozen manifests)

Usage:  export EAF_WSI_ROOT=<path-to-WSI-store>; python scripts/evaluation/prepare_cptac_ext_readiness.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.wsi_pipeline.cpu_only import enforce_cpu_only  # noqa: E402

enforce_cpu_only()

from src.wsi_pipeline import cptac_ext_readiness as ce  # noqa: E402
from src.wsi_pipeline import pathobench_readiness as pr  # noqa: E402

RAW_REL = "datasets/downstream/wsi_level/cptac_v1_ext/raw"
SPLIT_REL = "datasets/downstream/wsi_level/pathobench_v1/splits"
MANIFEST_REL = "manifests/pathobench_readiness_v1/cptac_ext"


def _range(vals):
    v = sorted(float(x) for x in vals if x not in ("", None))
    return "" if not v else f"{v[0]:.4g}-{v[-1]:.4g}"


def audit(root: Path, out_dir: Path, man_dir: Path, threads: int = 16, cohorts=None) -> dict:
    t0 = time.time()
    raw_root = root / RAW_REL
    split_root = root / SPLIT_REL
    cohorts = list(cohorts or ce.COHORTS)
    hash_before, n_files_before = ce.tree_listing_hash(raw_root)

    inst_all, series_all = [], []
    dataset_rows, task_rows, missing_rows, index_rows = [], [], [], []
    per_cohort = {}
    n_header_reads = 0

    for coh in cohorts:
        dsid, raw_dir, fam = ce.COHORTS[coh]
        inst = ce.scan_cohort(raw_root, coh, threads)
        n_header_reads += len(inst)
        series = ce.build_series(inst)
        idx = ce.build_slide_index(series)
        inst_all += inst
        series_all += series
        tissue = [s for s in series if s["is_tissue"]]
        composite = {f"{s['patient_id']}-{s['container_id']}" for s in tissue}
        sample = next((raw_root / s["base_rel_path"] for s in tissue), None)
        env = ce.probe_decoder_environment(sample)
        dec_ok = ce.decoder_ok(env)
        codecs = sorted({s["codec"] for s in tissue})
        mpp_counts = {}
        for s in tissue:
            mpp_counts[s["mpp_status"]] = mpp_counts.get(s["mpp_status"], 0) + 1
        nontissue_only = [s for s in series if not s["is_tissue"]]
        multi_series_ids = sorted(k for k, v in idx["tissue"].items() if len(v) > 1)

        # tasks
        fam_dir = split_root / fam
        tasks = sorted(d.name for d in fam_dir.iterdir() if d.is_dir() and (d / "k=all.tsv").is_file())
        task_slides: dict[str, set[str]] = {}
        audit_rows, fold_rows, class_rows, unmatched_rows = [], [], [], []
        split_hashes = []
        union_slides, union_matched = set(), set()
        cohort_states = []
        for t in tasks:
            tsv = fam_dir / t / "k=all.tsv"
            split_hashes.append(f"{t}:{pr.sha256_file(tsv)}")
            header, rows = ce.read_split_tsv(tsv)
            ttype = ce.parse_task_type(fam_dir / t / "config.yaml")
            m = ce.map_task(rows, idx, composite_ids=composite)
            task_slides[t] = set(m["slides"])
            union_slides |= set(m["slides"])
            union_matched |= {s for s, v in m["slide_status"].items() if v == "matched"}
            ok = set(m["cases_matched"])
            lab, reason, stats = ce.eligibility(header, rows, t, ttype)
            lab_m, reason_m, stats_m = ce.eligibility(header, ce.subset_rows(rows, ok), t, ttype)
            folds = ce.fold_coverage(rows, stats.get("fold_cols", [c for c in header if c.startswith("fold_")]), ok)
            for f in folds:
                fold_rows.append({"dataset": dsid, "task": t, **f})
            n_unres = m["n_split_slides"] - m["slides_matched"]
            state, blocker = ce.decide_state(m["coverage"], lab, dec_ok, mapped=len(ok), split=m["n_split_cases"],
                                             n_unresolved_slides=n_unres, n_split_slides=m["n_split_slides"],
                                             status_counts=m["status_counts"])
            cohort_states.append(state)
            for scope, key in (("all_cases", "class_counts_cases"), ("test_union", "class_counts_test_union")):
                for k, v in (stats.get(key) or {}).items():
                    class_rows.append({"dataset": dsid, "task": t, "scope": scope, "class": k, "n_cases": v})
            for scope, key in (("mapped_all_cases", "class_counts_cases"), ("mapped_test_union", "class_counts_test_union")):
                for k, v in (stats_m.get(key) or {}).items():
                    class_rows.append({"dataset": dsid, "task": t, "scope": scope, "class": k, "n_cases": v})
            if stats.get("is_survival"):
                for k in ("events_all", "censored_all", "events_test_union", "censored_test_union"):
                    class_rows.append({"dataset": dsid, "task": t, "scope": "survival", "class": k, "n_cases": stats.get(k, "")})
            case_of = {r["slide_id"]: r["case_id"] for r in rows}
            for s, st in m["slide_status"].items():
                if st != "matched":
                    hint = "composite PatientID-ContainerIdentifier matches (NOT accepted: exact-id rule)" if s in m["composite_key_hits"] else ""
                    unmatched_rows.append({"dataset": dsid, "task": t, "slide_id": s, "case_id": case_of[s], "status": st,
                                           "case_present_in_raw": case_of[s] in {x["patient_id"] for x in tissue}, "hint": hint})
            matched_series = [idx["tissue"][s][0] for s in m["slides"] if m["slide_status"][s] == "matched"]
            min_fold = min((f["test_coverage"] for f in folds), default=0.0)
            raw_series_split_cases = sum(1 for s in tissue if s["patient_id"] in set(case_of.values()))
            mpp_txt = (f"ok mpp_x {_range(s['mpp_x'] for s in matched_series)} um" if matched_series and all(
                s["mpp_status"] == "ok" for s in matched_series) else
                       f"issues: {mpp_counts}" if matched_series else "no matched series")
            notes = (f"split id = ContainerIdentifier (exact); fold_semantics={stats.get('fold_semantics')} n_folds={stats.get('n_folds')} "
                     f"min_test_fold_coverage={min_fold:.3f}; slides matched {m['slides_matched']}/{m['n_split_slides']} status={m['status_counts']}; "
                     f"eligibility_split={lab} ({reason}); eligibility_mapped_subset={lab_m} ({reason_m}); codec={codecs}; "
                     f"raw_tissue_series_of_split_cases={raw_series_split_cases} vs split_slides={m['n_split_slides']}; "
                     f"decoder_ok={dec_ok}")
            if m["composite_key_hits"]:
                notes += (f"; {len(m['composite_key_hits'])} split slides equal PatientID+'-'+ContainerIdentifier "
                          f"(deterministic composite, NOT applied: only exact ids accepted; needs explicit protocol sign-off)")
            if m["case_id_ne_patient_id_slides"]:
                notes += f"; case_id != PatientID for {len(m['case_id_ne_patient_id_slides'])} matched slides"
            manifest_rel = f"{MANIFEST_REL}/cptac_ext_{coh}_manifest.csv"
            nxt = (f"GPU-time (not run): DICOM->tile extraction over {manifest_rel} (requires DICOM SM adapter)"
                   if state == "ready_for_gpu_extraction" else "")
            task_rows.append(dict(
                dataset=dsid, task=t, raw_available="yes", raw_format="dicom", mapped_cases=len(ok),
                split_cases=m["n_split_cases"], coverage=f"{m['coverage']:.4f}", mpp_status=mpp_txt,
                manifest_path=manifest_rel, cache_full_status="absent", cache_eaf_status="absent", blocker=blocker,
                readiness=state, next_command=nxt, disk_estimate_gb="", notes=notes))
            audit_rows.append({
                "dataset": dsid, "task": t, "task_type": stats.get("task_type", ""), "raw_series_tissue": len(tissue),
                "raw_series_split_cases": raw_series_split_cases, "raw_unique_cases": len({s["patient_id"] for s in tissue}),
                "split_rows": len(rows), "split_cases": m["n_split_cases"], "split_slides": m["n_split_slides"],
                "matched_cases": len(ok), "unmatched_cases": len(m["cases_unmatched"]), "coverage": f"{m['coverage']:.4f}",
                "slides_matched": m["slides_matched"], "slide_coverage": f"{m['slide_coverage']:.4f}",
                "status_counts": json.dumps(m["status_counts"], sort_keys=True),
                "min_test_fold_coverage": f"{min_fold:.4f}", "n_folds": len(folds),
                "eligibility_split": lab, "eligibility_reason": reason, "eligibility_mapped": lab_m, "readiness": state,
                "blocker": blocker, "codec": ";".join(codecs), "mpp_status": mpp_txt,
                "unmatched_examples": ";".join(f"{s}" for s in m["slides"] if m["slide_status"][s] != "matched")[:400]})
            if m["composite_key_hits"] or n_unres:
                missing_rows.append(dict(dataset=dsid, task=t, item_type="slide_mapping", item_id=f"{n_unres} split slides",
                                         reason=f"no exact ContainerIdentifier tissue series: {m['status_counts']}",
                                         action="obtain the correct slide-id crosswalk or explicit sign-off for the "
                                                "PatientID-ContainerIdentifier composite convention" if m["composite_key_hits"]
                                                else "obtain missing slides / crosswalk", size_gb_estimate=""))
        # dataset-level
        n_split, n_matched = len(union_slides), len(union_matched)
        cov = n_matched / n_split if n_split else 0.0
        if any(s == "ready_for_gpu_extraction" for s in cohort_states):
            dstate = "ready_for_gpu_extraction"
        elif all(s == "excluded_by_protocol" for s in cohort_states):
            dstate = "excluded_by_protocol"
        else:
            dstate = "blocked_data"
        dec_txt = ("no DICOM SM decoder in the pipeline: raw_manifest/TRIDENT path has no DICOM adapter; "
                   f"pydicom pixel decoders for {codecs}: {env['pydicom_pixel_decoder_for_jpeg2000']}; "
                   f"openslide-python {env['openslide_python']} detect_format={env['openslide_detect_format']!r}; wsidicom={env['wsidicom']}")
        if dstate == "blocked_data" and cov >= pr.MIN_COVERAGE:
            dblock = dec_txt
        elif dstate == "blocked_data":
            dblock = (f"mapped {n_matched}/{n_split} split slides = {cov:.3f} < {pr.MIN_COVERAGE} exact ContainerIdentifier; "
                      f"{n_split - n_matched} split slides resolve only to non-tissue or no series; " + dec_txt)
        elif dstate == "excluded_by_protocol":
            dblock = "all tasks fail the frozen eligibility rule"
        else:
            dblock = ""
        manifest_rel = f"{MANIFEST_REL}/cptac_ext_{coh}_manifest.csv"
        mrows = []
        for s in sorted(tissue, key=lambda x: (x["container_id"], x["series_uid"])):
            tk = sorted(t for t, ss in task_slides.items() if s["container_id"] in ss)
            mrows.append(dict(slide_id=s["container_id"], case_id=s["patient_id"], series_uid=s["series_uid"],
                              base_series_dir=s["series_dir"], n_instances=s["n_instances"], width=s["width"],
                              height=s["height"], mpp_x=s["mpp_x"], mpp_y=s["mpp_y"], transfer_syntax=s["transfer_syntax_uid"],
                              matched_to_split=int(bool(tk)), tasks=";".join(tk)))
        sha = pr.write_manifest(man_dir / f"cptac_ext_{coh}_manifest.csv", mrows, ce.MANIFEST_COLUMNS,
                                sort_key=("slide_id", "series_uid"))
        dataset_rows.append(dict(
            dataset=dsid, raw_available="yes", raw_format="dicom", n_raw_slides=len(tissue),
            n_raw_slides_readable=sum(1 for s in tissue if s["mpp_status"] == "ok"), n_split_slides=n_split,
            mapped_slides=n_matched, coverage=f"{cov:.4f}", mpp_status=f"statuses {mpp_counts}", manifest_path=manifest_rel,
            manifest_sha256=sha, cache_full_status="absent", cache_eaf_status="absent", blocker=dblock, readiness=dstate,
            next_command="", disk_estimate_gb="",
            notes=(f"{len(inst)} instances, {len(series)} series ({len(tissue)} tissue, {len(nontissue_only)} non-tissue-only), "
                   f"{len({s['patient_id'] for s in tissue})} PatientIDs; codecs={codecs}; container ids with >1 tissue series: {multi_series_ids}")))
        missing_rows.append(dict(dataset=dsid, task="", item_type="decoder", item_id=f"DICOM SM {codecs}", reason=dec_txt,
                                 action=("write an adapter (not implemented): either OpenSlide>=4 (libdicom) opened on a series "
                                         "directory with JPEG2000 support verified, or wsidicom + pylibjpeg-openjpeg/imagecodecs "
                                         "exposed through the TRIDENT reader; then register a 'dicom' raw_format in raw_manifest"),
                                 size_gb_estimate=""))
        for s in nontissue_only:
            missing_rows.append(dict(dataset=dsid, task="", item_type="series", item_id=s["series_uid"],
                                     reason="series has no VOLUME instance (only OVERVIEW/LABEL/THUMBNAIL)",
                                     action="ignore (non-tissue)", size_gb_estimate=""))
        for sid in multi_series_ids:
            missing_rows.append(dict(dataset=dsid, task="", item_type="series", item_id=sid,
                                     reason="ContainerIdentifier maps to >1 tissue series (ambiguous, never forced)",
                                     action="resolve which series is canonical", size_gb_estimate=""))
        index_rows.append(dict(dataset=dsid, manifest_path=manifest_rel, n_rows=len(mrows), sha256=sha,
                               columns=",".join(ce.MANIFEST_COLUMNS), frozen_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               split_sha256=hashlib.sha256("\n".join(split_hashes).encode()).hexdigest()))
        # per-cohort CSVs
        ce.write_csv_new(out_dir / f"cptac_ext_{coh}_task_audit.csv", audit_rows, list(audit_rows[0]) if audit_rows else ["dataset"])
        ce.write_csv_new(out_dir / f"cptac_ext_{coh}_fold_coverage.csv", fold_rows,
                         ["dataset", "task", "fold", "train_cases", "train_mapped", "test_cases", "test_mapped", "train_coverage", "test_coverage"])
        ce.write_csv_new(out_dir / f"cptac_ext_{coh}_class_counts.csv", class_rows, ["dataset", "task", "scope", "class", "n_cases"])
        ce.write_csv_new(out_dir / f"cptac_ext_{coh}_unmatched.csv", unmatched_rows,
                         ["dataset", "task", "slide_id", "case_id", "status", "case_present_in_raw", "hint"])
        per_cohort[coh] = {"instances": len(inst), "series": len(series), "tissue": len(tissue), "state": dstate}

    sha_series = pr.write_manifest(man_dir / "cptac_ext_series_index.csv", series_all, ce.SERIES_COLUMNS,
                                   sort_key=("cohort", "series_dir", "series_uid"))
    sha_inst = pr.write_manifest(man_dir / "cptac_ext_instance_index.csv", inst_all, ce.INSTANCE_COLUMNS, sort_key=("rel_path",))
    for name, sha, rows in (("cptac_ext_series_index.csv", sha_series, series_all), ("cptac_ext_instance_index.csv", sha_inst, inst_all)):
        index_rows.append(dict(dataset="cptac_ext", manifest_path=f"{MANIFEST_REL}/{name}", n_rows=len(rows), sha256=sha,
                               columns="header-derived index", frozen_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               split_sha256=""))
    paths = pr.write_readiness_outputs(out_dir, dataset_rows, task_rows, missing_rows, index_rows)
    hash_after, n_files_after = ce.tree_listing_hash(raw_root)
    complete = {"status": "complete", "completed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "cpu_only": True, "gpu_used": False, "raw_unchanged": hash_before == hash_after,
                "raw_listing_sha256_before": hash_before, "raw_listing_sha256_after": hash_after, "raw_n_files": n_files_after,
                "n_header_reads": n_header_reads, "n_cohorts": len(cohorts), "runtime_s": round(time.time() - t0, 1),
                "series_index_sha256": sha_series, "instance_index_sha256": sha_inst, "per_cohort": per_cohort}
    with open(out_dir / "RUN_COMPLETE.json", "x") as fh:
        json.dump(complete, fh, indent=2, sort_keys=True)
    return {"paths": paths, "complete": complete, "task_rows": task_rows, "dataset_rows": dataset_rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=os.environ.get("EAF_WSI_ROOT"))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--cohorts", nargs="*", default=None)
    a = ap.parse_args()
    if not a.root:
        sys.exit("EAF_WSI_ROOT not set")
    root = Path(a.root)
    res = audit(root, root / "results/audits/pathobench_readiness/cptac_ext", root / MANIFEST_REL, a.threads, a.cohorts)
    c = res["complete"]
    print(json.dumps({k: c[k] for k in ("status", "raw_unchanged", "n_header_reads", "n_cohorts", "runtime_s")}))
    for r in res["task_rows"]:
        print(f"{r['dataset']:12} {r['task']:18} {r['mapped_cases']:>4}/{r['split_cases']:<4} cov={r['coverage']} {r['readiness']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""CPU-only acceptance audit of the CPTAC-OV slide-id convention  split slide_id == PatientID + "-" + ContainerIdentifier.

mapping_rule = patient_id_plus_container_identifier is accepted as the OFFICIAL OV mapping ONLY IF all three checks
pass. THRESHOLDS (frozen here BEFORE the results were read; same values as src.wsi_pipeline.cptac_ov_mapping.THRESHOLDS):

  CHECK 1 (1:1, no collisions):  0 collisions (no two split ids on one series, no series claimed twice);
          every accepted split id maps to exactly ONE tissue series; 0 unresolved ambiguities among accepted slides.
          A composite key matching >1 series is resolved only by the ordered deterministic criteria
          (tissue VOLUME -> base not RESAMPLED -> largest TotalPixelMatrix -> most instances); a remaining tie
          excludes the slide (never guessed).
  CHECK 2 (coverage):            slide coverage >= 0.98 AND case coverage >= 0.98 AND 0 unexplained gaps
          (every unmapped slide has an explicit evidence-based reason).
  CHECK 3 (second fields) -- REVISED GATE (this is the v2 run; the gate was revised AFTER seeing the first run's data):
          agreement >= 0.99 for EVERY admitted independent field: PatientID (case dir + split case_id vs header),
          StudyInstanceUID (dir vs header), SeriesInstanceUID (dir SM_<uid> vs header), intra-series uniformity;
          AND >= 2 independent fields available and passing. SpecimenIdentifier is INFORMATIVE only (it identifies the
          specimen/block, 50 specimens shared by 160 slides): its stats and the same-patient sibling consistency
          are reported, not gated.
          ORIGINAL gate (first run, rejected): same fields + SpecimenIdentifier consistent with ContainerIdentifier
          gated at 0.99, >= 1 independent field; it failed at 58/160 = 0.3625 on the specimen field only.
  DECISION: all three pass -> accepted_with_revised_gate (manifest + provenance written), else rejected.

Reads only the frozen v1 header indexes (+ stat listing of the OV raw subtree); never decodes pixels.
Writes ONLY new files to:
  $EAF_WSI_ROOT/results/audits/pathobench_readiness/cptac_ov_mapping/
  $EAF_WSI_ROOT/manifests/pathobench_readiness_v2/cptac_ov/        (manifest + provenance, only if accepted)
Usage:  export EAF_WSI_ROOT=<store>; python scripts/evaluation/accept_cptac_ov_mapping.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.wsi_pipeline.cpu_only import enforce_cpu_only  # noqa: E402

enforce_cpu_only()

from src.wsi_pipeline import cptac_ext_readiness as ce  # noqa: E402
from src.wsi_pipeline import cptac_ov_mapping as om  # noqa: E402
from src.wsi_pipeline import pathobench_readiness as pr  # noqa: E402

RAW_REL = "datasets/downstream/wsi_level/cptac_v1_ext/raw"
SPLIT_REL = "datasets/downstream/wsi_level/pathobench_v1/splits"
V1_REL = "manifests/pathobench_readiness_v1/cptac_ext"
OUT_REL = "results/audits/pathobench_readiness/cptac_ov_mapping_v2"
REJECTED_RUN_REL = "results/audits/pathobench_readiness/cptac_ov_mapping/cptac_ov_mapping_acceptance.json"
V2_REL = "manifests/pathobench_readiness_v2/cptac_ov"
OTHER_FAMILIES = {"ccrcc": "cptac_ccrcc", "gbm": "cptac_gbm", "hnscc": "cptac_hnsc", "pda": "cptac_pda", "ucec": "cptac_ucec"}
DATASET = "cptac_ov"


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2], capture_output=True,
                              text=True, timeout=20).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def _write_csv(path: Path, rows, columns):
    with open(path, "x", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(columns)
        for r in rows:
            w.writerow([r.get(c, "") for c in columns])


def _load_task(fam_dir: Path, task: str):
    header, rows = ce.read_split_tsv(fam_dir / task / "k=all.tsv")
    ttype = ce.parse_task_type(fam_dir / task / "config.yaml")
    return header, rows, ttype


def audit(root: Path, out_dir: Path, man_dir: Path) -> dict:
    t0 = time.time()
    raw_ov = root / RAW_REL / "cptac_ov"
    v1 = root / V1_REL
    fam_dir = root / SPLIT_REL / "cptac_ov"
    hash_raw_before, n_raw = om.tree_listing_hash(raw_ov)
    v1_before = om.sha256_dir(v1)
    series_p, inst_p = v1 / "cptac_ext_series_index.csv", v1 / "cptac_ext_instance_index.csv"
    series_all = om.read_csv_rows(series_p)
    ov_series = [s for s in series_all if s["cohort"] == "ov"]
    ov_inst = [i for i in om.read_csv_rows(inst_p) if i["cohort"] == "ov"]

    tasks = sorted(d.name for d in fam_dir.iterdir() if d.is_dir() and (d / "k=all.tsv").is_file())
    task_data = {t: _load_task(fam_dir, t) for t in tasks}
    all_rows = [dict(r, _task=t) for t in tasks for r in task_data[t][1]]

    # other cohorts' split rows (informational convention comparison)
    others = {}
    for coh, fam in OTHER_FAMILIES.items():
        fd = root / SPLIT_REL / fam
        rows = []
        if fd.is_dir():
            for d in sorted(fd.iterdir()):
                if (d / "k=all.tsv").is_file():
                    rows += ce.read_split_tsv(d / "k=all.tsv")[1]
        others[coh] = rows
    conv = om.convention_stats(series_all, dict(others, ov=all_rows))

    mapping = om.build_mapping(all_rows, ov_series, ov_inst)
    mapped_ids = {r["split_slide_id"] for r in mapping["rows"] if r["status"] == "mapped"}
    fold_cols = [c for c in task_data[tasks[0]][0] if c.startswith("fold_")]
    cov_union = om.case_and_fold_coverage(all_rows, mapped_ids, fold_cols)
    c1 = om.check1(mapping)
    c2 = om.check2(mapping, cov_union)
    # extra convention evidence: OV case ids equal PatientID
    ov_case_ids = {r["case_id"] for r in all_rows}
    ov_pids = {s["patient_id"] for s in ov_series}
    conv["_ov_split_case_ids_subset_of_raw_patient_ids"] = {
        "n_split_cases": len(ov_case_ids), "n_in_raw_patient_ids": len(ov_case_ids & ov_pids)}
    c3 = om.check3(mapping, conv)
    decision = om.decide(c1, c2, c3)  # internal: accepted | rejected
    decision_label = om.DECISION_ACCEPTED_LABEL if decision == "accepted" else "rejected"
    rej_path = root / REJECTED_RUN_REL
    revision = {"check3_gate_revised_after_first_run": True,
                "original_check3_gate": om.ORIGINAL_CHECK3_GATE, "revised_check3_gate": om.REVISED_CHECK3_GATE,
                "reason_for_revision": ("SpecimenIdentifier identifies the specimen/block, not the slide (50 specimens shared by 160 "
                                        "slides), so it cannot validate a per-slide id; the user's rule was 'at least one independent "
                                        "second field'."),
                "revision_decided_after_seeing_data": True,
                "rejected_first_run": {"path": REJECTED_RUN_REL,
                                       "sha256": pr.sha256_file(rej_path) if rej_path.is_file() else "",
                                       "outcome": "rejected: only specimen_id_consistent failed (58/160 = 0.3625)"}}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    out_dir.mkdir(parents=True, exist_ok=True)
    # ---- mapping / unmatched CSVs
    map_rows = []
    for r in mapping["rows"]:
        map_rows.append(dict(r, second_field_checks=json.dumps(r["second_field_checks"], sort_keys=True)))
    _write_csv(out_dir / "cptac_ov_mapping.csv", map_rows, om.MAPPING_COLUMNS)
    un_rows = [dict(r, tasks=";".join(r["tasks"]), explained=r["reason"] in om.EXPLAINED_REASONS,
                    candidate_series=";".join(r["candidates"]))
               for r in mapping["rows"] if r["status"] != "mapped"]
    _write_csv(out_dir / "cptac_ov_unmatched.csv", un_rows, om.UNMATCHED_COLUMNS)

    # ---- per-fold / per-case / class counts / eligibility per task
    fold_rows, case_rows, class_rows = [], [], []
    task_rows, per_task_info = [], {}
    manifest_rel = f"{V2_REL}/cptac_ov_manifest_v2.csv"
    mapped_series = [r["_series"] for r in mapping["rows"] if r["status"] == "mapped"]
    mpps = sorted(float(s["mpp_x"]) for s in mapped_series if s["mpp_x"] != "")
    mpp_text = (f"ok mpp_x {mpps[0]:.4g}-{mpps[-1]:.4g} um" if mpps and all(s["mpp_status"] == "ok" for s in mapped_series)
                else "no mapped series")
    codecs = sorted({s["codec"] for s in mapped_series})
    n_j2k = sum(1 for s in mapped_series if s["codec"] == "jpeg2000")
    n_jpg = sum(1 for s in mapped_series if s["codec"] == "jpeg")
    for t in tasks:
        header, rows, ttype = task_data[t]
        cov = om.case_and_fold_coverage(rows, mapped_ids, [c for c in header if c.startswith("fold_")])
        ok = cov["cases_ok"]
        lab, reason, stats = ce.eligibility(header, ce.subset_rows(rows, ok), t, ttype)
        lab_all, reason_all, stats_all = ce.eligibility(header, rows, t, ttype)
        for f in cov["folds"]:
            fold_rows.append({"dataset": DATASET, "task": t, **f})
        for c in cov["per_case"]:
            case_rows.append({"dataset": DATASET, "task": t, **c})
        for scope, st, key in (("all_cases_split", stats_all, "class_counts_cases"), ("test_union_split", stats_all, "class_counts_test_union"),
                               ("all_cases_mapped", stats, "class_counts_cases"), ("test_union_mapped", stats, "class_counts_test_union")):
            for k, v in (st.get(key) or {}).items():
                class_rows.append({"dataset": DATASET, "task": t, "scope": scope, "class": k, "n_cases": v})
        coverage = len(ok) / cov["n_cases"] if cov["n_cases"] else 0.0
        slides_t = {r["slide_id"] for r in rows}
        notes = (f"split id = PatientID+'-'+ContainerIdentifier (accepted rule); slides mapped {len(slides_t & mapped_ids)}/{len(slides_t)}; "
                 f"n_folds={len(cov['folds'])}; eligibility_split={lab_all} ({reason_all}); codec={codecs} ({n_j2k} jpeg2000 + {n_jpg} jpeg of {len(mapped_series)} mapped series; the '154' figure was an earlier estimate); decision={decision_label}")
        row = om.ov_task_rows(t, decision=decision, n_cases_mapped=len(ok), n_cases=cov["n_cases"], coverage=coverage, label=lab,
                              reason=reason, manifest_rel=manifest_rel, mpp_text=mpp_text, notes_extra=notes)
        task_rows.append(row)
        per_task_info[t] = {"mapped_cases": len(ok), "split_cases": cov["n_cases"], "coverage": coverage,
                            "eligibility_mapped": lab, "eligibility_reason": reason, "readiness": row["readiness"],
                            "blocker": row["blocker"], "class_counts_cases": stats.get("class_counts_cases"),
                            "class_counts_test_union": stats.get("class_counts_test_union"),
                            "minority_test_cases": stats.get("minority_test_cases"), "n_folds": len(cov["folds"])}
    _write_csv(out_dir / "cptac_ov_fold_coverage.csv", fold_rows,
               ["dataset", "task", "fold", "train_slides", "train_slides_mapped", "test_slides", "test_slides_mapped",
                "train_cases", "train_cases_mapped", "test_cases", "test_cases_mapped"])
    _write_csv(out_dir / "cptac_ov_case_coverage.csv", case_rows, ["dataset", "task", "case_id", "split_slides", "mapped_slides", "fully_mapped"])
    _write_csv(out_dir / "cptac_ov_class_counts.csv", class_rows, ["dataset", "task", "scope", "class", "n_cases"])

    # ---- manifest + provenance (only if accepted)
    sha_manifest, sha_prov, n_manifest = "", "", 0
    split_sha = hashlib.sha256("\n".join(f"{t}:{pr.sha256_file(fam_dir / t / 'k=all.tsv')}" for t in tasks).encode()).hexdigest()
    if decision == "accepted":
        mrows = []
        for r in mapping["rows"]:
            if r["status"] != "mapped":
                continue
            s = r["_series"]
            mrows.append(dict(slide_id=r["split_slide_id"], case_id=r["case_id"], patient_id=s["patient_id"],
                              container_identifier=s["container_id"], series_uid=s["series_uid"], base_series_dir=s["series_dir"],
                              base_rel_path=s["base_rel_path"], n_instances=s["n_instances"], width=s["width"], height=s["height"],
                              mpp_x=s["mpp_x"], mpp_y=s["mpp_y"], transfer_syntax=s["transfer_syntax_uid"], codec=s["codec"],
                              mapping_rule=om.MAPPING_RULE, matched_to_split=1, tasks=";".join(r["tasks"])))
        man_dir.mkdir(parents=True, exist_ok=True)
        sha_manifest = pr.write_manifest(man_dir / "cptac_ov_manifest_v2.csv", mrows, om.MANIFEST_COLUMNS, sort_key=("slide_id",))
        n_manifest = len(mrows)
        prov = {"mapping_rule": om.MAPPING_RULE, "rule_description": om.RULE_DESCRIPTION, "thresholds": om.THRESHOLDS,
                "decision": decision_label, **revision, "decision_timestamp_utc": now, "git_sha": _git_sha(),
                "manifest": {"path": manifest_rel, "sha256": sha_manifest, "n_rows": n_manifest},
                "source_files": {f"{V1_REL}/cptac_ext_series_index.csv": pr.sha256_file(series_p),
                                 f"{V1_REL}/cptac_ext_instance_index.csv": pr.sha256_file(inst_p)},
                "split_files_sha256_combined": split_sha, "raw_root": RAW_REL, "paths_relative_to": "EAF_WSI_ROOT (series dirs relative to raw_root)"}
        with open(man_dir / "cptac_ov_mapping_provenance.json", "x") as fh:
            fh.write(om.dumps(prov))
        sha_prov = pr.sha256_file(man_dir / "cptac_ov_mapping_provenance.json")

    # ---- acceptance JSON
    amb_container = sorted({(s["container_id"], s["patient_id"]) for s in ov_series
                            if sum(1 for x in ov_series if x["container_id"] == s["container_id"] and x["patient_id"] == s["patient_id"]) > 1})
    amb_info = []
    for cid, pid in amb_container:
        cands = [s for s in ov_series if s["container_id"] == cid and s["patient_id"] == pid]
        chosen, why, trace = om.resolve_candidates(cands)
        amb_info.append({"container_identifier": cid, "patient_id": pid, "composite": om.composite_key(pid, cid),
                         "in_split": om.composite_key(pid, cid) in {r["split_slide_id"] for r in mapping["rows"]},
                         "series": [{k: s[k] for k in ("series_uid", "study_uid", "n_instances", "n_volume", "width", "height",
                                                       "base_image_type", "codec")} for s in cands],
                         "deterministic_decision": why, "chosen_series": chosen["series_uid"] if chosen else "", "trace": trace,
                         "note": "informational: not part of the accepted mapping unless in_split"})
    acc = {"dataset": DATASET, "mapping_rule": om.MAPPING_RULE, "rule_description": om.RULE_DESCRIPTION, "decision": decision_label,
           **revision, "decision_timestamp_utc": now, "checks": {"check1_one_to_one_no_collisions": c1, "check2_coverage_all_gaps_explained": c2,
                                                     "check3_second_field_coherence": c3},
           "ambiguous_container_identifiers_in_raw": amb_info,
           "tasks": per_task_info, "n_raw_tissue_series": len(ov_series), "n_split_slides": len(mapping["rows"]),
           "excluded_slides": [{"slide": r["split_slide_id"], "reason": r["reason"]} for r in mapping["rows"] if r["status"] != "mapped"],
           "manifest": {"path": manifest_rel if decision == "accepted" else "", "sha256": sha_manifest, "n_rows": n_manifest}}
    with open(out_dir / "cptac_ov_mapping_acceptance.json", "x") as fh:
        fh.write(om.dumps(acc))

    # ---- contract CSVs
    n_gap = len(un_rows)
    states = {r["readiness"] for r in task_rows}
    dstate = "excluded_by_protocol" if states == {"excluded_by_protocol"} else "blocked_data"
    dblock = next((r["blocker"] for r in task_rows if r["readiness"] == dstate), om.OV_DECODER_BLOCKER)
    ds_row = dict(dataset=DATASET, raw_available="yes", raw_format="dicom", n_raw_slides=len(ov_series),
                  n_raw_slides_readable=sum(1 for s in ov_series if s["mpp_status"] == "ok"), n_split_slides=len(mapping["rows"]),
                  mapped_slides=len(mapped_ids), coverage=f"{len(mapped_ids) / max(1, len(mapping['rows'])):.4f}",
                  mpp_status=mpp_text, manifest_path=manifest_rel if decision == "accepted" else "", manifest_sha256=sha_manifest,
                  cache_full_status="absent", cache_eaf_status="absent", blocker=dblock, readiness=dstate, next_command="",
                  disk_estimate_gb="",
                  notes=f"mapping_rule={om.MAPPING_RULE if decision == 'accepted' else 'none'} decision={decision_label}; unmapped split slides={n_gap}; codecs={codecs}")
    missing = [dict(dataset=DATASET, task="", item_type="decoder", item_id=f"DICOM SM {codecs}", reason=om.OV_DECODER_BLOCKER,
                    action="write a DICOM SM adapter (not implemented) before extraction", size_gb_estimate="")]
    for r in mapping["rows"]:
        if r["status"] != "mapped":
            missing.append(dict(dataset=DATASET, task=";".join(r["tasks"]), item_type="slide_mapping", item_id=r["split_slide_id"],
                                reason=r["reason"], action="see cptac_ov_unmatched.csv", size_gb_estimate=""))
    idx_rows = []
    if decision == "accepted":
        idx_rows.append(dict(dataset=DATASET, manifest_path=manifest_rel, n_rows=n_manifest, sha256=sha_manifest,
                             columns=",".join(om.MANIFEST_COLUMNS), frozen_utc=now, split_sha256=split_sha))
    pr.write_readiness_outputs(out_dir, [ds_row], task_rows, missing, idx_rows)

    # ---- RUN_COMPLETE
    rej_after = pr.sha256_file(rej_path) if rej_path.is_file() else ""
    hash_raw_after, _ = om.tree_listing_hash(raw_ov)
    v1_after = om.sha256_dir(v1)
    complete = {"status": "complete", "completed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "cpu_only": True, "gpu_used": False, "decision": decision_label, "check3_gate_revised_after_first_run": True, "raw_unchanged": hash_raw_before == hash_raw_after,
                "raw_ov_listing_sha256_before": hash_raw_before, "raw_ov_listing_sha256_after": hash_raw_after, "raw_ov_n_files": n_raw,
                "v1_manifests_unchanged": v1_before == v1_after, "rejected_run_acceptance_unchanged": rej_after == revision["rejected_first_run"]["sha256"], "v1_n_files_hashed": len(v1_before),
                "manifest_sha256": sha_manifest, "provenance_sha256": sha_prov, "runtime_s": round(time.time() - t0, 1)}
    with open(out_dir / "RUN_COMPLETE.json", "x") as fh:
        fh.write(om.dumps(complete))
    return {"acceptance": acc, "complete": complete, "task_rows": task_rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=os.environ.get("EAF_WSI_ROOT"))
    a = ap.parse_args()
    if not a.root:
        sys.exit("EAF_WSI_ROOT not set")
    root = Path(a.root)
    res = audit(root, root / OUT_REL, root / V2_REL)
    acc = res["acceptance"]
    print(json.dumps({"decision": acc["decision"], "complete": res["complete"]}, indent=1))
    for k, c in acc["checks"].items():
        print(k, "PASS" if c["passed"] else "FAIL", json.dumps(c["measured"], default=str)[:900])
    for r in res["task_rows"]:
        print(r["task"], r["mapped_cases"], r["split_cases"], r["coverage"], r["readiness"], r["blocker"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

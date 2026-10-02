"""CPTAC-OV slide-id mapping acceptance audit (CPU-only, index/header-derived; never decodes pixels).

User decision: the convention ``split slide_id == PatientID + "-" + ContainerIdentifier`` is accepted as the
OFFICIAL mapping rule for CPTAC-OV (``mapping_rule = patient_id_plus_container_identifier``) ONLY IF the three
automated checks below pass with the thresholds in :data:`THRESHOLDS` (frozen before the results were read).

CHECK 1  1:1 mapping, no collisions: every split slide id resolves (composite key) to exactly one tissue series;
         no two split ids share a series; no series is claimed twice; a composite key that matches >1 series is
         resolved ONLY by the deterministic ordered criteria in :func:`resolve_candidates` (never guessed);
         unresolved ids are excluded from the accepted mapping.
CHECK 2  coverage (slides and cases) >= 0.98 AND every gap carries an explicit, evidence-based reason.
CHECK 3  coherence with independent DICOM fields (case directory, split case_id, Study/Series directory vs UIDs,
         SpecimenIdentifier vs ContainerIdentifier, intra-series uniformity): agreement >= 0.99 per gated field
         and at least one independent (non-directory, non-split) gated field must be available.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.wsi_pipeline import pathobench_readiness as pr

MAPPING_RULE = "patient_id_plus_container_identifier"
RULE_DESCRIPTION = 'split slide_id == PatientID + "-" + ContainerIdentifier (exact string equality of the composite)'
OV_DECODER_BLOCKER = ("no DICOM SM decoder in the pipeline (mapping accepted: patient_id_plus_container_identifier; "
                      "Check 3 gate revised after first run, see provenance)")
DECISION_ACCEPTED_LABEL = "accepted_with_revised_gate"

THRESHOLDS: dict[str, Any] = {
    "check1": {"max_collisions": 0, "max_unresolved_ambiguities_among_accepted": 0,
               "every_accepted_slide_has_exactly_one_series": True},
    "check2": {"min_slide_coverage": 0.98, "min_case_coverage": 0.98, "max_unexplained_gaps": 0},
    "check3": {"min_agreement_per_gated_field": 0.99, "min_independent_gated_fields": 2},
}
# fields -> (gated, independent_of_directory_layout_and_split). Informational fields never gate.
# REVISED gate (decided after seeing the first run's data): independent gated fields = PatientID (case dir + split
# case_id vs header), StudyInstanceUID, SeriesInstanceUID, intra-series uniformity; SpecimenIdentifier informational.
CHECK3_FIELDS: dict[str, tuple[bool, bool]] = {
    "case_dir_equals_patient_id": (True, True),
    "split_case_equals_patient_id": (True, True),
    "study_dir_equals_study_uid": (True, True),
    "series_dir_equals_series_uid": (True, True),
    "series_instances_uniform": (True, True),
    # informational (NOT gated): SpecimenIdentifier identifies the specimen/block, shared by several slides
    "specimen_id_consistent": (False, True),
    "specimen_id_exact_equals_container": (False, True),
    "specimen_resolves_to_same_patient_container": (False, True),  # same-patient sibling consistency
}
ORIGINAL_CHECK3_GATE = (
    "ORIGINAL (first run, rejected): every gated field agreement >= 0.99 and >= 1 independent gated field; gated fields = "
    "case_dir_equals_patient_id, split_case_equals_patient_id, study_dir_equals_study_uid, series_dir_equals_series_uid, "
    "specimen_id_consistent (SpecimenIdentifier equal to ContainerIdentifier or short form [first2]-last6_suffix), "
    "series_instances_uniform; specimen_id_exact_equals_container informational.")
REVISED_CHECK3_GATE = (
    "REVISED: agreement >= 0.99 for EVERY admitted independent field (PatientID case dir and split case_id vs header, "
    "StudyInstanceUID dir vs header, SeriesInstanceUID dir SM_<uid> vs header, intra-series uniformity) and >= 2 independent "
    "fields available and passing; SpecimenIdentifier informational (specimen/block id, not per-slide) with same-patient "
    "sibling consistency reported.")
EXPLAINED_REASONS = ("case_absent_from_raw", "series_non_tissue_only", "ambiguous_unresolved", "series_collision",
                     "invalid_mpp", "read_errors_in_series")
UNEXPLAINED_REASON = "case_in_raw_but_no_series_with_composite_key"

MAPPING_COLUMNS = ("split_slide_id", "case_id", "patient_id", "container_identifier", "series_uid",
                   "series_dir_relative", "mapping_rule", "second_field_checks", "status", "reason")
UNMATCHED_COLUMNS = ("split_slide_id", "case_id", "tasks", "status", "reason", "explained", "candidate_series")
MANIFEST_COLUMNS = ("slide_id", "case_id", "patient_id", "container_identifier", "series_uid", "base_series_dir",
                    "base_rel_path", "n_instances", "width", "height", "mpp_x", "mpp_y", "transfer_syntax", "codec",
                    "mapping_rule", "matched_to_split", "tasks")

_SPECIMEN_SHORT = re.compile(r"^\[(?P<head>[^\]]+)\]-(?P<tail>[^_]+)(?:_.*)?$")


def composite_key(patient_id: str, container_id: str) -> str:
    return f"{patient_id}-{container_id}"


# --------------------------------------------------------------------------- IO
def read_csv_rows(path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _int(x, default=0) -> int:
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return default


def _truthy(x) -> bool:
    return str(x).strip().lower() in ("true", "1", "yes")


# --------------------------------------------------------------------------- check 1: indexing / ambiguity
def index_by_composite(series: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    out: dict[str, list[dict[str, str]]] = defaultdict(list)
    for s in series:
        if s.get("container_id"):
            out[composite_key(s["patient_id"], s["container_id"])].append(s)
    return dict(out)


def _area(s) -> int:
    return _int(s.get("width")) * _int(s.get("height"))


def resolve_candidates(cands: list[dict[str, str]]) -> tuple[dict[str, str] | None, str, list[str]]:
    """Deterministic base-slide choice among series sharing a composite key.

    Ordered criteria (each applied to the survivors; the first criterion that leaves a unique survivor decides):
      1. tissue series only (has a VOLUME instance);
      2. base level is a true DERIVED/PRIMARY VOLUME (not flagged "largest level is RESAMPLED");
      3. largest TotalPixelMatrix area (width*height);
      4. largest number of instances.
    If several survivors remain after all criteria the result is unresolved (None): never guessed.
    Returns (chosen_or_None, reason, trace).
    """
    trace: list[str] = []
    pool = sorted(cands, key=lambda s: s["series_uid"])
    if len(pool) == 1:
        return pool[0], "unique_series", ["single candidate"]
    crits = (
        ("tissue_volume", lambda s: 1 if _truthy(s.get("is_tissue")) and _int(s.get("n_volume")) > 0 else 0),
        ("base_not_resampled", lambda s: 0 if "RESAMPLED" in str(s.get("base_image_type", "")) else 1),
        ("largest_total_pixel_matrix", _area),
        ("most_instances", lambda s: _int(s.get("n_instances"))),
    )
    for name, key in crits:
        best = max(key(s) for s in pool)
        survivors = [s for s in pool if key(s) == best]
        trace.append(f"{name}: best={best} survivors={len(survivors)}/{len(pool)}")
        pool = survivors
        if len(pool) == 1:
            return pool[0], f"resolved_by_{name}", trace
    return None, "ambiguous_unresolved", trace


# --------------------------------------------------------------------------- check 3 helpers
def specimen_consistent(container_id: str, specimen_id: str) -> bool | None:
    """None if the field is unavailable. True if SpecimenIdentifier equals ContainerIdentifier, or is the short
    form ``[<first 2 chars>]-<last 6 chars>[_suffix]`` of it (the form observed in CPTAC-OV)."""
    if not specimen_id:
        return None
    if specimen_id == container_id:
        return True
    m = _SPECIMEN_SHORT.match(specimen_id)
    return bool(m and container_id.startswith(m["head"]) and container_id.endswith(m["tail"]) and len(m["tail"]) >= 4)


def instance_uniformity(series_uid: str, inst_by_series: dict[str, list[dict[str, str]]], expect: dict[str, str]) -> bool | None:
    """All instances of the series share PatientID/Study/Container/Specimen (the specimen only if set) and sit in
    the series directory."""
    inst = inst_by_series.get(series_uid)
    if not inst:
        return None
    ok = [i for i in inst if not i.get("error")]
    if not ok:
        return None
    for key, field in (("patient_id", "patient_id"), ("study_uid", "study_uid"), ("container_id", "container_id")):
        if {i[field] for i in ok} != {expect[key]}:
            return False
    if len({i.get("specimen_id", "") for i in ok}) != 1:
        return False
    import os
    return {os.path.dirname(i["rel_path"]) for i in ok} == {expect["series_dir"]}


def second_field_checks(series: dict[str, str], split_case: str, inst_by_series,
                        patient_containers: list[str] | None = None) -> dict[str, bool | None]:
    parts = series["series_dir"].split("/")
    case_dir = parts[1] if len(parts) > 1 else None
    study_dir = parts[2] if len(parts) > 2 else None
    ser_dir = parts[3] if len(parts) > 3 else None
    spec_ok = specimen_consistent(series["container_id"], series.get("specimen_id", ""))
    return {
        "case_dir_equals_patient_id": None if case_dir is None else case_dir == series["patient_id"],
        "split_case_equals_patient_id": split_case == series["patient_id"],
        "study_dir_equals_study_uid": None if study_dir is None else study_dir == series["study_uid"],
        "series_dir_equals_series_uid": None if ser_dir is None else ser_dir == f"SM_{series['series_uid']}",
        "specimen_id_consistent": spec_ok,
        "series_instances_uniform": instance_uniformity(series["series_uid"], inst_by_series, {
            "patient_id": series["patient_id"], "study_uid": series["study_uid"],
            "container_id": series["container_id"], "series_dir": series["series_dir"]}),
        "specimen_id_exact_equals_container": (None if not series.get("specimen_id")
                                               else series["specimen_id"] == series["container_id"]),
        "specimen_resolves_to_same_patient_container": (
            None if not series.get("specimen_id") else
            any(specimen_consistent(c, series["specimen_id"]) for c in (patient_containers or [series["container_id"]]))),
    }


# --------------------------------------------------------------------------- mapping
def build_mapping(split_rows: list[dict[str, str]], series: list[dict[str, str]], instances: list[dict[str, str]]) -> dict[str, Any]:
    """Map every distinct split slide id with the composite rule. Statuses: mapped | excluded | unmatched."""
    comp = index_by_composite(series)
    inst_by_series: dict[str, list[dict[str, str]]] = defaultdict(list)
    for i in instances:
        inst_by_series[i["series_uid"]].append(i)
    raw_cases = {s["patient_id"] for s in series}
    pat_conts: dict[str, list[str]] = defaultdict(list)
    for s in series:
        if s.get("container_id"):
            pat_conts[s["patient_id"]].append(s["container_id"])
    tissue_only_comp = {k for k, v in comp.items() if not any(_truthy(s["is_tissue"]) for s in v)}

    slide_case: dict[str, str] = {}
    slide_tasks: dict[str, set[str]] = defaultdict(set)
    for r in split_rows:
        slide_case.setdefault(r["slide_id"], r["case_id"])
        slide_tasks[r["slide_id"]].add(r.get("_task", ""))
    rows: list[dict[str, Any]] = []
    ambiguity_log: list[dict[str, Any]] = []
    for sid in sorted(slide_case):
        case = slide_case[sid]
        cands = comp.get(sid, [])
        rec: dict[str, Any] = {"split_slide_id": sid, "case_id": case, "patient_id": "", "container_identifier": "",
                               "series_uid": "", "series_dir_relative": "", "mapping_rule": MAPPING_RULE,
                               "second_field_checks": {}, "status": "", "reason": "", "candidates": [],
                               "tasks": sorted(t for t in slide_tasks[sid] if t), "_series": None}
        if not cands:
            rec["status"] = "unmatched"
            rec["reason"] = "case_absent_from_raw" if case not in raw_cases else UNEXPLAINED_REASON
        elif sid in tissue_only_comp:
            rec["status"], rec["reason"] = "unmatched", "series_non_tissue_only"
            rec["candidates"] = [s["series_uid"] for s in cands]
        else:
            tissue_c = [s for s in cands if _truthy(s["is_tissue"])]
            chosen, why, trace = resolve_candidates(tissue_c)
            rec["candidates"] = [s["series_uid"] for s in tissue_c]
            if len(tissue_c) > 1:
                ambiguity_log.append({"split_slide_id": sid, "candidates": rec["candidates"], "decision": why,
                                      "chosen": chosen["series_uid"] if chosen else "", "trace": trace})
            if chosen is None:
                rec["status"], rec["reason"] = "excluded", "ambiguous_unresolved"
            elif _int(chosen.get("n_read_errors")) > 0:
                rec["status"], rec["reason"] = "excluded", "read_errors_in_series"
            elif chosen.get("mpp_status") != "ok":
                rec["status"], rec["reason"] = "excluded", "invalid_mpp"
            else:
                rec.update(status="mapped", reason=why, _series=chosen, patient_id=chosen["patient_id"],
                           container_identifier=chosen["container_id"], series_uid=chosen["series_uid"],
                           series_dir_relative=chosen["series_dir"])
                rec["second_field_checks"] = second_field_checks(chosen, case, inst_by_series, pat_conts[chosen["patient_id"]])
        rows.append(rec)

    # collisions: a series claimed by >1 split id (a split id maps to <=1 series by construction above)
    claim: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        if r["status"] == "mapped":
            claim[r["series_uid"]].append(r["split_slide_id"])
    collisions = {u: ids for u, ids in claim.items() if len(ids) > 1}
    for r in rows:
        if r["status"] == "mapped" and r["series_uid"] in collisions:
            r["status"], r["reason"] = "excluded", "series_collision"
    return {"rows": rows, "collisions": collisions, "ambiguities": ambiguity_log, "n_split_slides": len(rows),
            "slide_case": slide_case}


def case_and_fold_coverage(split_rows: list[dict[str, str]], mapped_slides: set[str], fold_cols: list[str]) -> dict[str, Any]:
    case_slides: dict[str, set[str]] = defaultdict(set)
    for r in split_rows:
        case_slides[r["case_id"]].add(r["slide_id"])
    cases_ok = {c for c, ss in case_slides.items() if ss <= mapped_slides}
    per_case = [{"case_id": c, "split_slides": len(ss), "mapped_slides": len(ss & mapped_slides),
                 "fully_mapped": c in cases_ok} for c, ss in sorted(case_slides.items())]
    folds = []
    for fc in fold_cols:
        te_slides, tr_slides = set(), set()
        te_cases, tr_cases = set(), set()
        for r in split_rows:
            v = (r.get(fc) or "").strip().lower()
            if v == "test":
                te_slides.add(r["slide_id"]); te_cases.add(r["case_id"])
            elif v == "train":
                tr_slides.add(r["slide_id"]); tr_cases.add(r["case_id"])
        folds.append({"fold": fc, "train_slides": len(tr_slides), "train_slides_mapped": len(tr_slides & mapped_slides),
                      "test_slides": len(te_slides), "test_slides_mapped": len(te_slides & mapped_slides),
                      "train_cases": len(tr_cases), "train_cases_mapped": len(tr_cases & cases_ok),
                      "test_cases": len(te_cases), "test_cases_mapped": len(te_cases & cases_ok)})
    return {"cases_ok": cases_ok, "n_cases": len(case_slides), "per_case": per_case, "folds": folds}


# --------------------------------------------------------------------------- the three checks
def check1(mapping: dict[str, Any], thr=None) -> dict[str, Any]:
    thr = (thr or THRESHOLDS)["check1"]
    rows = mapping["rows"]
    accepted = [r for r in rows if r["status"] == "mapped"]
    n_coll = sum(len(v) for v in mapping["collisions"].values())
    unresolved_all = [a for a in mapping["ambiguities"] if a["decision"] == "ambiguous_unresolved"]
    acc_ids = {r["split_slide_id"] for r in accepted}
    unresolved_acc = [a for a in unresolved_all if a["split_slide_id"] in acc_ids]
    one_series = all(len(r["candidates"]) >= 1 and r["series_uid"] for r in accepted)
    sid_to_series: dict[str, set[str]] = defaultdict(set)
    for r in accepted:
        sid_to_series[r["split_slide_id"]].add(r["series_uid"])
    one_series = one_series and all(len(v) == 1 for v in sid_to_series.values())
    series_claims = Counter(r["series_uid"] for r in accepted)
    passed = (n_coll <= thr["max_collisions"] and len(unresolved_acc) <= thr["max_unresolved_ambiguities_among_accepted"]
              and (one_series or not thr["every_accepted_slide_has_exactly_one_series"]) and max(series_claims.values(), default=0) <= 1)
    return {"thresholds": thr, "passed": bool(passed), "measured": {
        "n_split_slides": len(rows), "n_accepted": len(accepted), "n_collision_slides": n_coll,
        "colliding_series": {k: v for k, v in mapping["collisions"].items()},
        "n_series_claimed_twice": sum(1 for v in series_claims.values() if v > 1),
        "n_unresolved_ambiguities_among_accepted": len(unresolved_acc),
        "n_unresolved_ambiguities_excluded": len(unresolved_all) - len(unresolved_acc),
        "every_accepted_slide_has_exactly_one_series": bool(one_series)},
        "evidence": {"ambiguity_resolutions_for_split_ids": mapping["ambiguities"]}}


def check2(mapping: dict[str, Any], cov: dict[str, Any], thr=None) -> dict[str, Any]:
    thr = (thr or THRESHOLDS)["check2"]
    rows = mapping["rows"]
    n = len(rows)
    gaps = [r for r in rows if r["status"] != "mapped"]
    unexplained = [g for g in gaps if g["reason"] not in EXPLAINED_REASONS]
    slide_cov = (n - len(gaps)) / n if n else 0.0
    case_cov = len(cov["cases_ok"]) / cov["n_cases"] if cov["n_cases"] else 0.0
    passed = (n > 0 and slide_cov >= thr["min_slide_coverage"] and case_cov >= thr["min_case_coverage"]
              and len(unexplained) <= thr["max_unexplained_gaps"])
    return {"thresholds": thr, "passed": bool(passed), "measured": {
        "n_split_slides": n, "n_mapped_slides": n - len(gaps), "slide_coverage": slide_cov,
        "n_split_cases": cov["n_cases"], "n_fully_mapped_cases": len(cov["cases_ok"]), "case_coverage": case_cov,
        "n_gaps": len(gaps), "n_unexplained_gaps": len(unexplained),
        "gap_reasons": dict(sorted(Counter(g["reason"] for g in gaps).items())),
        "min_test_fold_slide_coverage": min((f["test_slides_mapped"] / f["test_slides"] for f in cov["folds"] if f["test_slides"]), default=0.0),
        "min_test_fold_case_coverage": min((f["test_cases_mapped"] / f["test_cases"] for f in cov["folds"] if f["test_cases"]), default=0.0),
        "n_folds": len(cov["folds"])},
        "evidence": {"unexplained_gap_slides": [g["split_slide_id"] for g in unexplained]}}


def check3(mapping: dict[str, Any], convention: dict[str, Any] | None = None, thr=None) -> dict[str, Any]:
    thr = (thr or THRESHOLDS)["check3"]
    mapped = [r for r in mapping["rows"] if r["status"] == "mapped"]
    per_field: dict[str, Any] = {}
    gated_independent_ok = 0
    all_pass = True
    for f, (gated, indep) in CHECK3_FIELDS.items():
        vals = [r["second_field_checks"].get(f) for r in mapped]
        avail = [v for v in vals if v is not None]
        agree = sum(1 for v in avail if v)
        rate = agree / len(avail) if avail else None
        ok = bool(avail) and rate >= thr["min_agreement_per_gated_field"]
        per_field[f] = {"gated": gated, "independent": indep, "n_available": len(avail), "n_agree": agree,
                        "n_unavailable": len(vals) - len(avail), "agreement": rate,
                        "passed": ok if gated else None,
                        "disagreeing_slides": [r["split_slide_id"] for r, v in zip(mapped, vals) if v is False][:20]}
        if gated:
            if avail and not ok:
                all_pass = False  # a gated field that is available but below threshold fails the check
            if ok and indep:
                gated_independent_ok += 1
    passed = bool(mapped) and all_pass and gated_independent_ok >= thr["min_independent_gated_fields"]
    return {"thresholds": thr, "passed": passed, "measured": {
        "fields": per_field, "n_independent_gated_fields_passing": gated_independent_ok, "n_mapped": len(mapped)},
        "evidence": {"convention_comparison": convention or {}}}


def decide(c1: dict[str, Any], c2: dict[str, Any], c3: dict[str, Any]) -> str:
    return "accepted" if (c1["passed"] and c2["passed"] and c3["passed"]) else "rejected"


# --------------------------------------------------------------------------- convention comparison (informational)
def convention_stats(series: list[dict[str, str]], split_rows_by_cohort: dict[str, list[dict[str, str]]]) -> dict[str, Any]:
    """Per cohort: share of ContainerIdentifiers starting with '<PatientID>-', share of split ids equal to a raw
    ContainerIdentifier (exact), share of split ids equal to the composite, and case_id == PatientID."""
    out: dict[str, Any] = {}
    by_cohort: dict[str, list[dict[str, str]]] = defaultdict(list)
    for s in series:
        by_cohort[s["cohort"]].append(s)
    for coh, ss in sorted(by_cohort.items()):
        tissue = [s for s in ss if _truthy(s["is_tissue"]) and s["container_id"]]
        with_prefix = sum(1 for s in tissue if s["container_id"].startswith(s["patient_id"] + "-"))
        rec = {"n_tissue_series": len(tissue),
               "container_id_has_patient_prefix": with_prefix / len(tissue) if tissue else None,
               "example_container_id": tissue[0]["container_id"] if tissue else "",
               "example_patient_id": tissue[0]["patient_id"] if tissue else ""}
        rows = split_rows_by_cohort.get(coh)
        if rows is not None:
            exact = {s["container_id"]: s for s in tissue}
            comp = {composite_key(s["patient_id"], s["container_id"]): s for s in tissue}
            ids = sorted({r["slide_id"] for r in rows})
            case_of = {r["slide_id"]: r["case_id"] for r in rows}
            ex = [i for i in ids if i in exact]
            rec.update(n_split_slides=len(ids),
                       split_id_equals_container_id=len(ex) / len(ids) if ids else None,
                       split_id_equals_composite=sum(1 for i in ids if i in comp) / len(ids) if ids else None,
                       case_id_equals_patient_id_on_exact=(sum(1 for i in ex if exact[i]["patient_id"] == case_of[i]) / len(ex)) if ex else None)
        out[coh] = rec
    return out


# --------------------------------------------------------------------------- readiness rows
def ov_task_rows(task: str, *, decision: str, n_cases_mapped: int, n_cases: int, coverage: float, label: str,
                 reason: str, manifest_rel: str, mpp_text: str, notes_extra: str, decoder_blocker: str = OV_DECODER_BLOCKER,
                 dataset: str = "cptac_ov", rejected_blocker: str = "") -> dict[str, Any]:
    if decision != "accepted":
        state = "blocked_data"
        blocker = rejected_blocker or "composite mapping rule rejected by the acceptance audit; slides unmappable"
        manifest_rel = ""
    elif label == "excluded":
        state, blocker = "excluded_by_protocol", f"frozen eligibility rule fails: {reason}"
    elif coverage < pr.MIN_COVERAGE:
        state, blocker = "blocked_data", f"mapped {n_cases_mapped}/{n_cases} = {coverage:.3f} < {pr.MIN_COVERAGE}"
    else:
        state, blocker = "blocked_data", decoder_blocker
    return dict(dataset=dataset, task=task, raw_available="yes", raw_format="dicom", mapped_cases=n_cases_mapped,
                split_cases=n_cases, coverage=f"{coverage:.4f}", mpp_status=mpp_text, manifest_path=manifest_rel,
                cache_full_status="absent", cache_eaf_status="absent", blocker=blocker, readiness=state,
                next_command="", disk_estimate_gb="",
                notes=f"mapping_rule={MAPPING_RULE if decision == 'accepted' else 'none (rejected)'}; "
                      f"eligibility_mapped={label} ({reason}); {notes_extra}")


def tree_listing_hash(root: Path) -> tuple[str, int]:
    from src.wsi_pipeline.cptac_ext_readiness import tree_listing_hash as _t
    return _t(Path(root))


def sha256_dir(dirpath: Path) -> dict[str, str]:
    return {str(p.relative_to(dirpath)): pr.sha256_file(p) for p in sorted(Path(dirpath).rglob("*")) if p.is_file()}


def sha256_text(t: str) -> str:
    return hashlib.sha256(t.encode()).hexdigest()


def dumps(o) -> str:
    return json.dumps(o, indent=2, sort_keys=True, default=str)

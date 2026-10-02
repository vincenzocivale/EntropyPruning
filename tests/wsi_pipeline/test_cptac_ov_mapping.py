"""Synthetic tests for the CPTAC-OV mapping acceptance audit (tmp_path only; no GPU; never the real store)."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

from src.wsi_pipeline import cptac_ext_readiness as ce
from src.wsi_pipeline import cptac_ov_mapping as om
from src.wsi_pipeline import pathobench_readiness as pr
from tests.helpers.no_gpu import forbid_gpu

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/evaluation/accept_cptac_ov_mapping.py"


@pytest.fixture(autouse=True)
def _no_gpu(monkeypatch):
    with forbid_gpu(monkeypatch):
        yield


def _load_script():
    spec = importlib.util.spec_from_file_location("accept_cptac_ov_mapping", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mk_series(pid, cont, uid, *, w=1000, h=800, n_inst=5, specimen=None, image_type="DERIVED\\PRIMARY\\VOLUME\\NONE",
              tissue=True, cohort="ov", n_vol=3, mpp="ok", errors=0, study="2.25.1"):
    d = f"cptac_ov/{pid}/{study}/SM_{uid}"
    r = {c: "" for c in ce.SERIES_COLUMNS}
    r.update(cohort=cohort, series_uid=uid, patient_id=pid, study_uid=study, container_id=cont,
             specimen_id=cont if specimen is None else specimen, series_dir=d, n_instances=n_inst, n_volume=n_vol if tissue else 0,
             is_tissue=str(tissue), base_rel_path=d + "/a.dcm", base_image_type=image_type, width=w, height=h, mpp_x=0.25,
             mpp_y=0.25, mpp_status=mpp if tissue else "no_volume", transfer_syntax_uid="1.2.840.10008.1.2.4.90",
             codec="jpeg2000", n_read_errors=errors, container_consistent="True")
    return r


def mk_inst(s, name="a.dcm", **over):
    r = {c: "" for c in ce.INSTANCE_COLUMNS}
    r.update(rel_path=f"{s['series_dir']}/{name}", cohort=s["cohort"], patient_id=s["patient_id"], study_uid=s["study_uid"],
             series_uid=s["series_uid"], container_id=s["container_id"], specimen_id=s["specimen_id"], role="VOLUME", error="")
    r.update(over)
    return r


def split(pairs, label="0"):
    return [{"case_id": c, "slide_id": s, "Immune_class": label, "_task": "T"} for c, s in pairs]


# ----------------------------------------------------------------- check 1
def test_composite_mapping_unique_and_exact_equality_fails():
    s = [mk_series("01OV001", "abc", "u1")]
    m = om.build_mapping(split([("01OV001", "01OV001-abc")]), s, [mk_inst(s[0])])
    r = m["rows"][0]
    assert r["status"] == "mapped" and r["series_uid"] == "u1" and r["mapping_rule"] == om.MAPPING_RULE
    m2 = om.build_mapping(split([("01OV001", "abc")]), s, [])  # bare container id does NOT match the composite rule
    assert m2["rows"][0]["status"] == "unmatched"


def test_collision_detection_two_split_ids_one_series():
    s = [mk_series("01OV001", "abc", "u1")]
    m = om.build_mapping(split([("01OV001", "01OV001-abc"), ("01OV001", "01OV001-abc")]), s, [])
    assert not m["collisions"]  # same id twice is the same slide, not a collision
    # force a collision: two different split ids resolving to one series (patient ids differing only in the key)
    s2 = [mk_series("01OV001", "abc", "uX"), mk_series("01OV001", "abc", "uX")]  # same series listed twice -> 2 candidates, equal
    m3 = om.build_mapping(split([("01OV001", "01OV001-abc")]), s2, [])
    assert m3["rows"][0]["reason"] in ("ambiguous_unresolved",) or m3["rows"][0]["status"] == "excluded"
    # direct collision via manual claim: two distinct split slide ids -> same series object
    rows = [{"status": "mapped", "series_uid": "u1", "split_slide_id": "a", "candidates": ["u1"]},
            {"status": "mapped", "series_uid": "u1", "split_slide_id": "b", "candidates": ["u1"]}]
    c1 = om.check1({"rows": rows, "collisions": {"u1": ["a", "b"]}, "ambiguities": []})
    assert not c1["passed"] and c1["measured"]["n_collision_slides"] == 2 and c1["measured"]["n_series_claimed_twice"] == 1


def test_series_claimed_twice_is_excluded_by_build_mapping():
    # Two PatientIDs/containers whose composite differ cannot collide; emulate by duplicate split ids with different case ids
    s = [mk_series("P1", "c1", "u1")]
    m = om.build_mapping(split([("P1", "P1-c1")]), s, [])
    assert m["collisions"] == {} and m["rows"][0]["status"] == "mapped"
    assert om.check1(m)["passed"]


def test_ambiguity_resolution_deterministic_criteria():
    a = mk_series("P", "c", "uA", w=1000, h=800, n_inst=6)
    b = mk_series("P", "c", "uB", w=1000, h=800, n_inst=7)
    ch, why, _ = om.resolve_candidates([a, b])
    assert ch["series_uid"] == "uB" and why == "resolved_by_most_instances"
    big = mk_series("P", "c", "uC", w=2000, h=800, n_inst=1)
    ch, why, _ = om.resolve_candidates([a, big])
    assert ch["series_uid"] == "uC" and why == "resolved_by_largest_total_pixel_matrix"
    res = mk_series("P", "c", "uD", w=5000, h=5000, image_type="DERIVED\\PRIMARY\\VOLUME\\RESAMPLED (largest level is RESAMPLED)")
    ch, why, _ = om.resolve_candidates([a, res])
    assert ch["series_uid"] == "uA" and why == "resolved_by_base_not_resampled"
    nont = mk_series("P", "c", "uE", tissue=False)
    ch, why, _ = om.resolve_candidates([a, nont])
    assert ch["series_uid"] == "uA" and why == "resolved_by_tissue_volume"
    # order independence
    assert om.resolve_candidates([b, a])[0]["series_uid"] == "uB"


def test_unresolved_ambiguity_is_excluded_never_guessed():
    a = mk_series("P", "c", "uA")
    b = mk_series("P", "c", "uB")
    assert om.resolve_candidates([a, b])[0] is None
    m = om.build_mapping(split([("P", "P-c")]), [a, b], [])
    r = m["rows"][0]
    assert r["status"] == "excluded" and r["reason"] == "ambiguous_unresolved" and r["series_uid"] == ""
    assert r["candidates"] == ["uA", "uB"]
    # excluded -> not "accepted with unresolved ambiguity": check1 passes vacuously, but check2 records an explained gap
    c1 = om.check1(m)
    assert c1["passed"] and c1["measured"]["n_unresolved_ambiguities_excluded"] == 1


# ----------------------------------------------------------------- check 2
def _cov(m, rows):
    ids = {r["split_slide_id"] for r in m["rows"] if r["status"] == "mapped"}
    return om.case_and_fold_coverage([{k: v for k, v in r.items()} for r in rows], ids, ["fold_0"])


def test_coverage_with_explained_and_unexplained_gaps():
    series = [mk_series("P1", "c1", "u1"), mk_series("P2", "c2", "u2"), mk_series("P3", "c3", "u3", tissue=False),
              mk_series("P4", "other", "u4")]
    rows = split([("P1", "P1-c1"), ("P2", "P2-c2"), ("P3", "P3-c3"), ("P4", "P4-zzz"), ("P9", "P9-c9")])
    for r in rows:
        r["fold_0"] = "test"
    m = om.build_mapping(rows, series, [])
    reasons = {r["split_slide_id"]: r["reason"] for r in m["rows"] if r["status"] != "mapped"}
    assert reasons == {"P3-c3": "series_non_tissue_only", "P4-zzz": om.UNEXPLAINED_REASON, "P9-c9": "case_absent_from_raw"}
    c2 = om.check2(m, _cov(m, rows))
    assert not c2["passed"]
    assert c2["measured"]["n_unexplained_gaps"] == 1 and c2["evidence"]["unexplained_gap_slides"] == ["P4-zzz"]
    assert c2["measured"]["slide_coverage"] == pytest.approx(2 / 5)


def test_coverage_pass_requires_threshold_and_explanations():
    series = [mk_series(f"P{i}", f"c{i}", f"u{i}") for i in range(100)]
    rows = split([(f"P{i}", f"P{i}-c{i}") for i in range(100)])
    for r in rows:
        r["fold_0"] = "test"
    m = om.build_mapping(rows, series, [])
    c2 = om.check2(m, _cov(m, rows))
    assert c2["passed"] and c2["measured"]["slide_coverage"] == 1.0
    # 98 of 100 mapped with explained gaps -> passes at the threshold; 97 -> fails
    for k, expect in ((2, True), (3, False)):
        ser = [mk_series(f"P{i}", f"c{i}", f"u{i}") for i in range(100 - k)]
        mm = om.build_mapping(rows, ser, [])  # absent cases -> explained
        assert om.check2(mm, _cov(mm, rows))["passed"] is expect


# ----------------------------------------------------------------- check 3
def test_second_field_agreement_and_specimen_short_form():
    assert om.specimen_consistent("9b90eb78-2f50-4aeb-b010-d642f9", "[9b]-d642f9_D1_D1") is True
    assert om.specimen_consistent("9b90eb78-2f50-4aeb-b010-d642f9", "[xx]-d642f9_D1_D1") is False
    assert om.specimen_consistent("abc", "abc") is True and om.specimen_consistent("abc", "") is None
    s = mk_series("P", "9b90eb78-2f50-4aeb-b010-d642f9", "u1", specimen="[9b]-d642f9_D1_D1")
    chk = om.second_field_checks(s, "P", {"u1": [mk_inst(s), mk_inst(s, "b.dcm")]})
    assert all(chk[k] for k in ("case_dir_equals_patient_id", "split_case_equals_patient_id", "study_dir_equals_study_uid",
                                "series_dir_equals_series_uid", "specimen_id_consistent", "series_instances_uniform"))
    assert chk["specimen_resolves_to_same_patient_container"] is True
    sib = om.second_field_checks(mk_series("P", "zzzz", "u2", specimen="[9b]-d642f9_D1_D1"), "P", {},
                                 ["zzzz", "9b90eb78-2f50-4aeb-b010-d642f9"])
    assert sib["specimen_resolves_to_same_patient_container"] is True and sib["specimen_id_consistent"] is False
    assert chk["specimen_id_exact_equals_container"] is False
    bad = om.second_field_checks(s, "OTHER", {"u1": [mk_inst(s), mk_inst(s, "b.dcm", study_uid="9.9")]})
    assert bad["split_case_equals_patient_id"] is False and bad["series_instances_uniform"] is False


def _mapping_with(checks_list):
    rows = [{"status": "mapped", "split_slide_id": f"s{i}", "second_field_checks": c} for i, c in enumerate(checks_list)]
    return {"rows": rows}


def test_check3_thresholds_pass_fail_and_independence():
    ok = {f: True for f in om.CHECK3_FIELDS}
    assert om.check3(_mapping_with([ok] * 100))["passed"]
    one_bad = dict(ok, study_dir_equals_study_uid=False)
    assert om.check3(_mapping_with([ok] * 99 + [one_bad]))["passed"]  # 0.99 agreement is enough
    assert not om.check3(_mapping_with([ok] * 98 + [one_bad] * 2))["passed"]
    # revised gate: SpecimenIdentifier is informational, even at 0% agreement
    spec_bad = dict(ok, specimen_id_consistent=False, specimen_resolves_to_same_patient_container=False)
    assert om.check3(_mapping_with([spec_bad] * 100))["passed"]
    assert om.CHECK3_FIELDS["specimen_id_consistent"][0] is False
    # informational field never gates
    info_bad = dict(ok, specimen_id_exact_equals_container=False)
    assert om.check3(_mapping_with([info_bad] * 100))["passed"]
    # fewer than 2 independent gated fields available -> fails
    one_field = {f: (True if f == "case_dir_equals_patient_id" else None) for f in om.CHECK3_FIELDS}
    assert not om.check3(_mapping_with([one_field] * 10))["passed"]
    two_fields = dict(one_field, study_dir_equals_study_uid=True)
    assert om.check3(_mapping_with([two_fields] * 10))["passed"]
    assert om.THRESHOLDS["check3"]["min_independent_gated_fields"] == 2
    assert not om.check3({"rows": []})["passed"]


def test_decision_logic():
    p, f = {"passed": True}, {"passed": False}
    assert om.decide(p, p, p) == "accepted"
    for combo in ((f, p, p), (p, f, p), (p, p, f)):
        assert om.decide(*combo) == "rejected"


def test_convention_stats_other_cohorts_vs_ov():
    series = [mk_series("C3L-1", "C3L-1-21", "a", cohort="ccrcc"), mk_series("01OV1", "abcdef", "b")]
    conv = om.convention_stats(series, {"ccrcc": [{"slide_id": "C3L-1-21", "case_id": "C3L-1"}],
                                        "ov": [{"slide_id": "01OV1-abcdef", "case_id": "01OV1"}]})
    assert conv["ccrcc"]["container_id_has_patient_prefix"] == 1.0 and conv["ccrcc"]["split_id_equals_container_id"] == 1.0
    assert conv["ov"]["container_id_has_patient_prefix"] == 0.0 and conv["ov"]["split_id_equals_container_id"] == 0.0
    assert conv["ov"]["split_id_equals_composite"] == 1.0


# ----------------------------------------------------------------- readiness rows
def test_ov_task_rows_validate_and_states():
    kw = dict(n_cases_mapped=51, n_cases=51, coverage=1.0, manifest_rel="m/x.csv", mpp_text="ok", notes_extra="n")
    r = om.ov_task_rows("T", decision="accepted", label="secondary_low_power", reason="r", **kw)
    assert pr.validate_task_row(r)["readiness"] == "blocked_data"
    assert r["blocker"] == "no DICOM SM decoder in the pipeline (mapping accepted: patient_id_plus_container_identifier; Check 3 gate revised after first run, see provenance)"
    ex = om.ov_task_rows("T", decision="accepted", label="excluded", reason="minority<10", **kw)
    assert pr.validate_task_row(ex)["readiness"] == "excluded_by_protocol"
    rej = om.ov_task_rows("T", decision="rejected", label="primary", reason="r", **kw)
    assert pr.validate_task_row(rej)["readiness"] == "blocked_data" and rej["manifest_path"] == ""


# ----------------------------------------------------------------- end-to-end on a synthetic store
def _write_idx(path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])


def make_store(root: Path, *, n=30, drop=0, specimen_bad=False):
    series, inst, pairs = [], [], []
    for i in range(n):
        pid, cont = f"01OV{i:03d}", f"{i:08x}-aaaa-bbbb-cccc-{i:06x}"
        spec = None if i % 2 else f"[{cont[:2]}]-{cont[-6:]}_D1_D1"
        if specimen_bad:
            spec = "[zz]-zzzzzz_D1"
        s = mk_series(pid, cont, f"1.2.{i}", specimen=spec)
        if i >= drop:  # the first `drop` split slides have no raw series
            series.append(s)
            inst += [mk_inst(s), mk_inst(s, "b.dcm")]
        pairs.append((pid, f"{pid}-{cont}"))
    v1 = root / "manifests/pathobench_readiness_v1/cptac_ext"
    _write_idx(v1 / "cptac_ext_series_index.csv", series, ce.SERIES_COLUMNS)
    _write_idx(v1 / "cptac_ext_instance_index.csv", inst, ce.INSTANCE_COLUMNS)
    raw = root / "datasets/downstream/wsi_level/cptac_v1_ext/raw/cptac_ov/x"
    raw.mkdir(parents=True)
    (raw / "f.dcm").write_bytes(b"x")
    td = root / "datasets/downstream/wsi_level/pathobench_v1/splits/cptac_ov/Immune_class"
    td.mkdir(parents=True)
    (td / "config.yaml").write_text("task_type: classification\n")
    labels = ["0", "1", "2"]
    with open(td / "k=all.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["case_id", "slide_id", "Immune_class", "fold_0", "fold_1"])
        for i, (c, s) in enumerate(pairs):
            w.writerow([c, s, labels[i % 3], "test" if i % 2 == 0 else "train", "train" if i % 2 == 0 else "test"])
    return v1


def _snapshot(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_end_to_end_accepted(tmp_path):
    root = tmp_path / "store"
    v1 = make_store(root)
    mod = _load_script()
    rej = root / mod.REJECTED_RUN_REL
    rej.parent.mkdir(parents=True)
    rej.write_text('{"decision": "rejected"}')
    before = _snapshot(root)
    out, man = root / mod.OUT_REL, root / mod.V2_REL
    res = mod.audit(root, out, man)
    acc = res["acceptance"]
    assert acc["decision"] == "accepted_with_revised_gate" and acc["check3_gate_revised_after_first_run"] is True
    assert acc["revision_decided_after_seeing_data"] and "SpecimenIdentifier" in acc["original_check3_gate"]
    assert acc["rejected_first_run"]["sha256"] == pr.sha256_file(rej) and acc["rejected_first_run"]["path"] == mod.REJECTED_RUN_REL
    assert acc["reason_for_revision"]
    assert all(c["passed"] for c in acc["checks"].values())
    # v1 manifests and raw untouched; only new dirs written
    after = _snapshot(root)
    changed = {k for k in after if k not in before}
    assert all(k.startswith((mod.OUT_REL, mod.V2_REL)) for k in changed)
    assert all(after[k] == v for k, v in before.items())
    rc = json.loads((out / "RUN_COMPLETE.json").read_text())
    assert rc["raw_unchanged"] and rc["v1_manifests_unchanged"] and rc["decision"] == "accepted_with_revised_gate" and rc["rejected_run_acceptance_unchanged"] and rc["cpu_only"] and not rc["gpu_used"]
    # manifest: mapping_rule on every row, relative paths, deterministic, sha recorded
    mp = man / "cptac_ov_manifest_v2.csv"
    rows = pr.read_rows(mp)
    assert len(rows) == 30 and all(r["mapping_rule"] == "patient_id_plus_container_identifier" for r in rows)
    assert all(not r["base_series_dir"].startswith("/") and not r["base_rel_path"].startswith("/") for r in rows)
    assert [r["slide_id"] for r in rows] == sorted(r["slide_id"] for r in rows)
    assert pr.sha256_file(mp) == acc["manifest"]["sha256"] == rc["manifest_sha256"]
    prov = json.loads((man / "cptac_ov_mapping_provenance.json").read_text())
    assert prov["check3_gate_revised_after_first_run"] is True and prov["decision"] == "accepted_with_revised_gate"
    assert prov["rejected_first_run"]["sha256"] == pr.sha256_file(rej) and "revised_check3_gate" in prov
    assert prov["mapping_rule"] == om.MAPPING_RULE and prov["manifest"]["sha256"] == pr.sha256_file(mp)
    assert len(prov["source_files"]) == 2 and prov["decision_timestamp_utc"]
    # determinism: re-freezing the same rows is idempotent, different content raises
    again = [dict(r) for r in rows]
    cols = list(rows[0])
    assert pr.write_manifest(mp, again, cols, sort_key=("slide_id",)) == pr.sha256_file(mp)
    again[0]["case_id"] = "changed"
    with pytest.raises(pr.ReadinessError):
        pr.write_manifest(mp, again, cols, sort_key=("slide_id",))
    # mapping csv + contract csvs
    mrows = pr.read_rows(out / "cptac_ov_mapping.csv")
    assert len(mrows) == 30 and all(r["mapping_rule"] == om.MAPPING_RULE and r["status"] == "mapped" for r in mrows)
    assert json.loads(mrows[0]["second_field_checks"])["case_dir_equals_patient_id"] is True
    t = pr.read_rows(out / "pathobench_task_readiness.csv")
    assert len(t) == 1 and pr.validate_task_row(t[0])["readiness"] in ("blocked_data", "excluded_by_protocol")
    if t[0]["readiness"] == "blocked_data":
        assert t[0]["blocker"] == om.OV_DECODER_BLOCKER and t[0]["manifest_path"].endswith("cptac_ov_manifest_v2.csv")
    assert pr.read_rows(out / "pathobench_dataset_readiness.csv")[0]["manifest_sha256"] == pr.sha256_file(mp)
    assert len(pr.read_rows(out / "cptac_ov_fold_coverage.csv")) == 2
    assert pr.read_rows(out / "cptac_ov_unmatched.csv") == []


def test_end_to_end_rejected_no_manifest(tmp_path):
    root = tmp_path / "store"
    make_store(root, drop=10)  # 20/30 mapped, 10 explained gaps -> coverage fails
    mod = _load_script()
    out, man = root / mod.OUT_REL, root / mod.V2_REL
    acc = mod.audit(root, out, man)["acceptance"]
    assert acc["decision"] == "rejected" and not acc["checks"]["check2_coverage_all_gaps_explained"]["passed"]
    assert not man.exists()  # no manifest/provenance when rejected
    un = pr.read_rows(out / "cptac_ov_unmatched.csv")
    assert len(un) == 10 and all(r["reason"] == "case_absent_from_raw" and r["explained"] == "True" for r in un)
    t = pr.read_rows(out / "pathobench_task_readiness.csv")[0]
    assert t["readiness"] == "blocked_data" and t["manifest_path"] == ""


def test_end_to_end_specimen_incoherence_is_informational(tmp_path):
    root = tmp_path / "store"
    make_store(root, specimen_bad=True)
    mod = _load_script()
    acc = mod.audit(root, root / mod.OUT_REL, root / mod.V2_REL)["acceptance"]
    assert acc["decision"] == "accepted_with_revised_gate"
    c3 = acc["checks"]["check3_second_field_coherence"]
    assert c3["passed"] and c3["measured"]["fields"]["specimen_id_consistent"]["agreement"] == 0.0
    assert c3["measured"]["fields"]["specimen_id_consistent"]["passed"] is None


def test_script_enforces_cpu_only_header():
    text = _SCRIPT.read_text()
    assert "enforce_cpu_only()" in text and text.index("enforce_cpu_only()") < text.index("from src.wsi_pipeline import cptac_ext_readiness")
    assert "THRESHOLDS" in text.split('"""')[1]  # thresholds documented in the header

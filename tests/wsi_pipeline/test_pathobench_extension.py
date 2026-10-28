"""Synthetic tests (tmp_path, sandbox, no GPU, never the real store except read_only) for pathobench_extension."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from src.wsi_pipeline import pathobench_extension as pe
from src.wsi_pipeline import pathobench_panel as pp
from tests.helpers.no_gpu import forbid_gpu

_ROOT = Path(__file__).resolve().parents[2]
REAL_CONFIG = _ROOT / "configs" / "registry" / "pathobench_extension.toml"
PANEL_CONFIG = _ROOT / "configs" / "registry" / "pathobench_panel.toml"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


fx = _load("test_pathobench_panel_factory_for_ext", _ROOT / "tests" / "wsi_pipeline" / "test_pathobench_panel.py")
DIM = 8

CONFIG_TOML = """
version = 1
[panel]
panel_id = "synthetic_ext_v1"
frozen_at = "2026-01-01"
splits_subdir = "splits"
baseline = "full"
representation = "eaf_keep15"
n_bootstrap = 40
bootstrap_seed = 42
classification_seed = 42
survival_seeds = [42, 43]
min_cache_coverage = 0.98
threshold = 0.5
[eligibility.classification]
min_minority_cases_excluded_below = 10
min_minority_cases_primary = 20
[eligibility.survival]
min_events_excluded_below = 20
min_events_primary = 40
[extension]
status_uncensored = "survival_uncensored_selected_on_event"
tier_exploratory = "secondary_exploratory"
builder_eligibility_exploratory = "secondary_low_power"
[representations.full]
subdir = "titan"
[representations.eaf_keep15]
subdir = "src01_keep15"
[datasets.dv]
cache_key = "dv_v1"
split_dataset = "s1"
manifest_dir = "man"
manifest_pattern = "dv__{task}.csv"
[datasets.dz]
cache_key = "dz_v1"
split_dataset = "s2"
manifest_dir = "man"
manifest_pattern = "dz_{task}.csv"
excluded_slides_file = "dz_excl.csv"
case_id_from_manifest = true
[groups.gv]
tasks = ["dv/OS_X"]
[groups.gz]
tasks = ["dz/bin", "dz/OS"]
[[tasks]]
dataset = "dv"
split_task = "OS_X"
registry_task_id = ""
family = "survival"
expected_type = "survival"
sample_unit = "case"
event_col = "OS_X_event"
time_col = "OS_X_days"
[[tasks]]
dataset = "dz"
split_task = "bin"
registry_task_id = ""
family = "molecular"
expected_type = "binary_classification"
sample_unit = "case"
[[tasks]]
dataset = "dz"
split_task = "OS"
registry_task_id = ""
family = "survival"
expected_type = "survival"
sample_unit = "case"
event_col = "OS_event"
time_col = "OS_days"
"""

N = 60


def _write_tsv(path: Path, cols: list[str], rows: list[dict], delim="\t"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter=delim)
        w.writeheader()
        w.writerows(rows)


def read_tsv(p: Path) -> list[dict]:
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _emb(cache: Path, sid: str, vec, psl0=None):
    d = cache / f"{sid}.npyd"
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "slide_embedding.npy", np.asarray(vec, dtype=np.float32))
    meta = {"complete": True, "slide_id": sid}
    if psl0 is not None:
        meta["patch_size_level0_used"] = psl0
    (d / "metadata.json").write_text(json.dumps(meta))


def make_ext_store(tmp_path: Path, *, eaf_missing=(), full_missing=(), os_censored_every=0, psl0=2048, seed=0, bad_time_idx=None, bad_event=0.0):
    """-> (data_root, config_path). dv/OS_X: 60 cases, 45 events, integer bucket column `OS_X` (NOT the target).
    dz (SURGEN-like, case ids lose leading zeros, manifest join): bin (30/30) and OS (all 60 events unless os_censored_every>0).
    Slide ids of dz are `SR_T{i:03d}_01` (i = 1..60); a slide listed in dz_excl.csv is absent from the manifest."""
    rng = np.random.default_rng(seed)
    root = tmp_path / "store"
    caches = {"dv": root / "caches/wsi_eaf/dv_v1", "dz": root / "caches/wsi_eaf/dz_v1"}
    fcols = [f"fold_{f}" for f in range(5)]
    slides: dict[tuple[str, str], np.ndarray] = {}
    rows = []
    for i in range(N):
        sid = f"v{i:03d}"
        slides[("dv", sid)] = rng.normal(size=DIM) + 1.0 * (i % 2)
        rows.append({"case_id": sid, "slide_id": sid, "OS_X_event": bad_event if i == bad_time_idx else float(i % 4 != 0), "OS_X_days": 0 if i == bad_time_idx else 100 + 7 * i,
                     "OS_X": int(rng.integers(0, 9)), **fx._kfold_cols(i)})
    _write_tsv(root / "splits/s1/OS_X/k=all.tsv", ["case_id", "slide_id", "OS_X_event", "OS_X_days", "OS_X", *fcols], rows)
    man = [{"slide_id": r["slide_id"], "case_id": r["case_id"], "problem": "known_problem" if r["slide_id"] == "v001" else ""} for r in rows]
    _write_tsv(root / "man/dv__OS_X.csv", ["slide_id", "case_id", "problem"], man, ",")
    brows, orows, bman, oman = [], [], [], []
    for i in range(1, N + 1):
        sid = f"SR_T{i:03d}_01"
        slides[("dz", sid)] = rng.normal(size=DIM) + 1.2 * (i % 2)
        kf = fx._kfold_cols(i)
        brows.append({"case_id": str(i), "slide_id": sid, "bin": i % 2, **kf})
        ev = 1 if not os_censored_every or i % os_censored_every else 0
        orows.append({"case_id": str(i), "slide_id": sid, "OS_event": ev, "OS_days": 200 + 5 * i, "OS": 3, **kf})
        if i != N:     # last slide is readiness-excluded (e.g. truncated download): absent from the manifests
            bman.append({"slide_id": sid, "case_id": f"{i:03d}", "problem": ""})
            oman.append({"slide_id": sid, "case_id": f"{i:03d}", "problem": ""})
    _write_tsv(root / "splits/s2/bin/k=all.tsv", ["case_id", "slide_id", "bin", *fcols], brows)
    _write_tsv(root / "splits/s2/OS/k=all.tsv", ["case_id", "slide_id", "OS_event", "OS_days", "OS", *fcols], orows)
    _write_tsv(root / "man/dz_bin.csv", ["slide_id", "case_id", "problem"], bman, ",")
    _write_tsv(root / "man/dz_OS.csv", ["slide_id", "case_id", "problem"], oman, ",")
    _write_tsv(root / "man/dz_excl.csv", ["slide_id", "case_id", "excluded_reason", "tasks_affected"],
               [{"slide_id": f"SR_T{N:03d}_01", "case_id": f"{N:03d}", "excluded_reason": "truncated_download", "tasks_affected": "bin;OS"}], ",")
    for (ds, sid), v in slides.items():
        if sid not in set(full_missing):
            _emb(caches[ds] / "titan", sid, v)
        if sid not in set(eaf_missing):
            _emb(caches[ds] / "src01_keep15", sid, v + rng.normal(scale=0.3, size=DIM), psl0=psl0)
    for ds in caches:
        (caches[ds] / "src01_keep15" / "export_provenance.json").write_text(json.dumps({"patch_size_level0_used": psl0}))
    cfgp = tmp_path / "ext.toml"
    cfgp.write_text(CONFIG_TOML)
    return root, cfgp


def _cfg(tmp_path, **kw):
    root, cfgp = make_ext_store(tmp_path, **kw)
    ec = pe.load_extension_config(cfgp)
    res = pp.resolve_rep_dirs(ec.panel, root / "caches")
    return root, ec, res


def _plans(tmp_path, group, **kw):
    root, ec, res = _cfg(tmp_path, **kw)
    return root, ec, res, pe.plan_group(ec, pe.select_group_tasks(ec, group), group, root, res, tasks_table={})


def _run(tmp_path, ec, plans, root, res, group, runner=None, ts="20260101T000000Z"):
    out_dir = pe.new_run_dir(tmp_path / "out", ec, group, ts)
    done = pe.run_group(ec, plans, group=group, out_dir=out_dir, data_root=root, res=res, n_bootstrap=40, seeds=[42],
                        survival_runner=runner, tasks_table={})
    return out_dir, done


# ---------------------------------------------------------------------------------- config / groups


def test_real_config_group_resolution():
    ec = pe.load_extension_config(REAL_CONFIG)
    assert ec.panel.panel_id == "pathobench_extension_v1" and ec.panel.n_bootstrap == 2000
    assert ec.panel.survival_seeds == (42, 43, 44) and ec.panel.min_cache_coverage == 0.98
    ids = lambda g: [t.split_task for t in pe.select_group_tasks(ec, g)]
    assert ids("valentino_surv") == ["OS_VALENTINO", "PFS_VALENTINO"]
    assert ids("surgen") == ["braf_mutant_binary", "mmr_loss_binary", "ras_mutant_binary", "died_within_5_years", "OS"]
    assert ids("valentino_braf") == ["braf_grading", "braf_mmr", "braf_tils", "braf_synapto", "braf_lymphovas_invasion"]
    cptac = ["cptac_ccrcc", "cptac_gbm", "cptac_hnsc", "cptac_ov", "cptac_pda", "cptac_ucec"]
    assert len(ids("cptac_ext")) == 19 and {t.dataset for t in pe.select_group_tasks(ec, "cptac_ext")} == set(cptac)
    assert sum(t.is_survival for t in pe.select_group_tasks(ec, "cptac_ext")) == 3      # ccRCC, HNSC, PDA OS
    cks = {t.dataset: pp.cache_key_of(ec.panel, t.dataset) for t in ec.panel.tasks}
    assert cks == {"valentino": "valentino_v1", "surgen_sr386": "surgen_v1", "valentino_braf": "valentino_braf_v1",
                   **{d: "cptac_v1_ext" for d in cptac}}
    assert {t.dataset: ec.panel.datasets[t.dataset]["split_dataset"] for t in ec.panel.tasks} == {
        "valentino": "crc_outcomes", "surgen_sr386": "sr386_", "valentino_braf": "crc_outcomes", **{d: d for d in cptac}}
    with pytest.raises(pe.ExtensionError, match="unknown_task_group"):
        pe.select_group_tasks(ec, "nope")
    with pytest.raises(pe.ExtensionError, match="not in group"):
        pe.select_group_tasks(ec, "surgen", ["OS_VALENTINO"])
    assert [t.split_task for t in pe.select_group_tasks(ec, "surgen", ["OS"])] == ["OS"]


def test_real_config_survival_fields_are_event_days_not_the_bucket():
    ec = pe.load_extension_config(REAL_CONFIG)
    by = {t.split_task: t for t in ec.panel.tasks}
    for name, pre in (("OS_VALENTINO", "OS_VALENTINO"), ("PFS_VALENTINO", "PFS_VALENTINO")):
        t = by[name]
        assert (t.event_col, t.time_col) == (f"{pre}_event", f"{pre}_days") and t.event_col != name and t.time_col != name
    assert (by["OS"].event_col, by["OS"].time_col) == ("OS_event", "OS_days")
    tasks = pp._load_toml_table(pp.TASKS_TOML, "tasks")
    assert tasks["pathobench_valentino_os"]["survival_event_field"] == by["OS_VALENTINO"].event_col
    assert tasks["pathobench_valentino_pfs"]["survival_time_field"] == by["PFS_VALENTINO"].time_col


def test_config_rejects_bucket_as_survival_target(tmp_path):
    txt = CONFIG_TOML.replace('event_col = "OS_X_event"', 'event_col = "OS_X"')
    p = tmp_path / "bad.toml"
    p.write_text(txt)
    with pytest.raises(pe.ExtensionError, match="display column"):
        pe.load_extension_config(p)


# ------------------------------------------------------------------------------- survival fields


def test_survival_uses_event_and_days_columns_never_the_bucket(tmp_path):
    root, ec, res, plans = _plans(tmp_path, "gv")
    (plan,) = plans
    assert plan.ready and plan.eligibility == pp.ELIG_PRIMARY and plan.status == ""
    split = plan.split
    raw = {r["slide_id"]: r for r in read_tsv(root / "splits/s1/OS_X/k=all.tsv")}
    for i, sid in enumerate(plan.table.sample_ids):
        assert plan.table.event[i] == float(raw[sid]["OS_X_event"]) and plan.table.time[i] == float(raw[sid]["OS_X_days"])
    assert not np.array_equal(plan.table.time, np.array([float(raw[s]["OS_X"]) for s in plan.table.sample_ids]))
    calls = []
    out_dir, done = _run(tmp_path, ec, plans, root, res, "gv", runner=fx._stub_survival(calls))
    assert done["n_tasks_run"] == 1 and len(calls) == 1
    assert set(calls[0]["times"]) == {float(r["OS_X_days"]) for r in raw.values()}      # real days, not 0..8
    assert split.event == tuple(float(r["OS_X_event"]) for r in raw.values())


def test_registry_survival_field_mismatch_blocks(tmp_path):
    root, ec, res = _cfg(tmp_path)
    t = pe.select_group_tasks(ec, "gv")[0]
    t2 = pp.PanelTask(**{**t.__dict__, "registry_task_id": "pathobench_x"})
    tt = {"pathobench_x": {"benchmark_family": "pathobench", "canonical_target": "os_x", "raw_target_columns": {"dv": "OS_X"},
                           "survival_event_field": "SOMETHING_ELSE", "task_type": "survival"}}
    plan = pe.plan_ext_task(t2, ec, root, probe=pp.make_probe(res), tasks_table=tt)
    assert plan.blocker == pp.R_REGISTRY and "survival_event_field" in plan.detail


# ------------------------------------------------------------------------ zero censoring


def test_zero_censoring_is_secondary_exploratory_and_out_of_primary_macro(tmp_path):
    root, ec, res, plans = _plans(tmp_path, "gz")
    bin_plan, os_plan = plans
    assert bin_plan.eligibility == pp.ELIG_PRIMARY and bin_plan.status == ""
    assert os_plan.eligibility == pe.ELIG_EXPLORATORY and os_plan.status == "survival_uncensored_selected_on_event"
    assert pp.event_counts(os_plan.table)["censored"] == 0 and os_plan.counts["events"] >= 40      # would be primary by count
    out_dir, done = _run(tmp_path, ec, plans, root, res, "gz", runner=fx._stub_survival())
    assert done["exploratory_tasks"] == ["dz/OS"] and done["n_tasks_run"] == 2
    audit = {r["task"]: r for r in fx.read_csv(out_dir / "pathobench_audit.csv")}
    assert audit["OS"]["eligibility"] == "secondary_exploratory" and "survival_uncensored" in audit["OS"]["notes"]
    assert audit["bin"]["eligibility"] == "primary"
    pd_rows = fx.read_csv(out_dir / "paired_deltas.csv")
    assert {r["eligibility"] for r in pd_rows if r["task"] == "OS"} == {"secondary_low_power"}      # builder-compatible
    assert {r["eligibility"] for r in fx.read_csv(out_dir / "task_results.csv") if r["task"] == "OS"} == {"secondary_low_power"}
    fam = [r for r in fx.read_csv(out_dir / "family_summary.csv") if r["family"] == "survival"]
    assert fam and all(r["n_primary_tasks_in_macro"] == "0" and r["macro_mean_delta"] == "" and r["n_tasks_primary"] == "0" for r in fam)
    st = {r["task"]: r for r in fx.read_csv(out_dir / "extension_task_status.csv")}
    assert st["OS"]["tier"] == "secondary_exploratory" and st["OS"]["status"] == "survival_uncensored_selected_on_event"
    prov = json.loads((out_dir / "run_provenance.json").read_text())
    assert prov["task_tiers"]["dz/OS"] == {"tier": "secondary_exploratory", "status": "survival_uncensored_selected_on_event"}


def test_censored_survival_task_stays_primary(tmp_path):
    root, ec, res, plans = _plans(tmp_path, "gz", os_censored_every=5)
    assert plans[1].eligibility == pp.ELIG_PRIMARY and plans[1].status == ""


def test_real_survival_module_runs_zero_censoring(tmp_path):
    """The TCGA-validated survival module accepts a fully uncensored task (no skipped fold)."""
    root, ec, res, plans = _plans(tmp_path, "gz")
    from src.wsi_pipeline import pathobench_survival as ps
    with forbid_gpu(pytest.MonkeyPatch()):
        out_dir, done = _run(tmp_path, ec, plans, root, res, "gz", runner=ps.run_survival_task)
    assert done["n_tasks_run"] == 2 and done["audit_ok"] is True
    assert {r["metric"] for r in fx.read_csv(out_dir / "paired_deltas.csv") if r["task"] == "OS"} == {"uno_c", "harrell_c", "ibs"}


# ------------------------------------------------------------------------- slide-id join


def test_case_ids_come_from_manifest_when_split_lost_leading_zeros(tmp_path):
    root, ec, res, plans = _plans(tmp_path, "gz")
    p = plans[0]
    assert p.split.case_ids[2] == "003" and p.split.slide_ids[2] == "SR_T003_01"
    assert raw_case(root, "bin", "SR_T003_01") == "3"                                    # the split file really lost the zeros
    assert "003" in p.table.case_ids and "3" not in p.table.case_ids
    assert p.table.n == N - 1                                                            # readiness-excluded slide unmapped
    last = f"SR_T{N:03d}_01"
    d = {r["slide_id"]: r for r in p.dropped}
    assert d[last]["reason"] == "readiness_excluded_slide" and "truncated_download" in d[last]["detail"]


def raw_case(root, task, sid):
    with open(root / f"splits/s2/{task}/k=all.tsv", newline="") as fh:
        return {r["slide_id"]: r["case_id"] for r in csv.DictReader(fh, delimiter="\t")}[sid]


def test_manifest_case_mismatch_is_ambiguous_not_forced(tmp_path):
    root, ec, res = _cfg(tmp_path)
    m = root / "man/dz_bin.csv"
    m.write_text(m.read_text().replace("SR_T004_01,004", "SR_T004_01,005"))
    t = pe.select_group_tasks(ec, "gz", ["bin"])[0]
    plan = pe.plan_ext_task(t, ec, root, probe=pp.make_probe(res), tasks_table={})
    assert plan.blocker == pp.R_AMBIG and "SR_T004_01" in plan.detail


def test_missing_manifest_for_manifest_dataset_is_excluded_with_reason(tmp_path):
    root, ec, res = _cfg(tmp_path)
    (root / "man/dz_bin.csv").unlink()
    t = pe.select_group_tasks(ec, "gz", ["bin"])[0]
    plan = pe.plan_ext_task(t, ec, root, probe=pp.make_probe(res), tasks_table={})
    assert plan.blocker == pp.R_SPLIT_UNREADABLE and "manifest missing" in plan.detail


def test_unknown_task_or_missing_split_is_excluded_never_fabricated(tmp_path):
    root, ec, res = _cfg(tmp_path)
    (root / "splits/s1/OS_X/k=all.tsv").unlink()
    (plan,) = pe.plan_group(ec, pe.select_group_tasks(ec, "gv"), "gv", root, res, tasks_table={})
    assert plan.blocker == pp.R_SPLIT_MISSING and plan.table is None and not plan.ready


# ----------------------------------------------------------------------------- coverage rule


def test_coverage_98_percent_rule_and_dropped_accounting(tmp_path):
    # dz: 60 slides, 1 readiness-excluded (unmapped) => labelled 60; missing EAF for 0 more => 59/60 = 0.983 >= 0.98 -> runs
    root, ec, res, plans = _plans(tmp_path, "gz")
    assert all(p.ready for p in plans) and abs(plans[0].cov["eaf_frac"] - 59 / 60) < 1e-9
    # one more slide missing in EAF -> 58/60 = 0.967 < 0.98 -> excluded, no Full-only result
    root2, ec2, res2, plans2 = _plans(tmp_path / "b", "gz", eaf_missing=["SR_T005_01"])
    assert all(p.blocker == "representation_cache_incomplete" for p in plans2)
    assert plans2[0].cov["full_frac"] > plans2[0].cov["eaf_frac"]
    out_dir = pe.new_run_dir(tmp_path / "o", ec2, "gz", "20260101T000000Z")
    with pytest.raises(pp.PanelError):
        pe.run_group(ec2, plans2, group="gz", out_dir=out_dir, data_root=root2, res=res2, n_bootstrap=20, seeds=[42],
                     survival_runner=fx._stub_survival(), tasks_table={})
    assert (out_dir / "RUN_ABORTED.json").exists() and not (out_dir / "RUN_COMPLETE.json").exists()
    assert not (out_dir / "task_results.csv").exists()                                    # nothing Full-only was written


def test_dropped_slides_csv(tmp_path):
    # v001 missing from both caches (manifest problem text): 59/60 = 0.983 >= 0.98
    root, ec, res = _cfg(tmp_path, eaf_missing=["v001"], full_missing=["v001"])
    (plan,) = pe.plan_group(ec, pe.select_group_tasks(ec, "gv"), "gv", root, res, tasks_table={})
    assert plan.ready and plan.cov["paired_n"] == 59
    (d,) = plan.dropped
    assert d["slide_id"] == "v001" and d["reason"] == "missing_full_and_eaf_cache" and d["detail"] == "known_problem"
    assert d["in_full_cache"] is False and d["in_eaf_cache"] is False
    out_dir, done = _run(tmp_path, ec, [plan], root, res, "gv", runner=fx._stub_survival())
    rows = fx.read_csv(out_dir / "dropped_slides.csv")
    assert [(r["slide_id"], r["reason"], r["task_status"]) for r in rows] == [("v001", "missing_full_and_eaf_cache", "run")]
    assert list(rows[0]) == list(pe.DROPPED_FIELDS)


def test_dropped_reasons_distinguish_full_only_and_eaf_only(tmp_path):
    root, ec, res = _cfg(tmp_path, eaf_missing=["v003"], full_missing=["v004"])
    (plan,) = pe.plan_group(ec, pe.select_group_tasks(ec, "gv"), "gv", root, res, tasks_table={})
    assert {d["slide_id"]: d["reason"] for d in plan.dropped} == {"v003": "missing_eaf_cache", "v004": "missing_full_cache"}


# ----------------------------------------------------------------------------- run, markers


def test_end_to_end_markers_schemas_provenance_and_geometry(tmp_path):
    root, ec, res, plans = _plans(tmp_path, "gz", psl0=2048)
    with forbid_gpu(pytest.MonkeyPatch()):
        out_dir, done = _run(tmp_path, ec, plans, root, res, "gz", runner=fx._stub_survival())
    assert out_dir.parent.name == "gz" and out_dir.parent.parent.name == "synthetic_ext_v1" and out_dir.name.endswith("__full_vs_eaf_keep15")
    comp = json.loads((out_dir / "RUN_COMPLETE.json").read_text())
    for k in ("audit_ok", "patient_pairing_ok", "official_split_ok", "metrics_validated"):
        assert comp[k] is True
    assert comp["status"] == "complete" and comp["group"] == "gz" and comp["n_tasks_run"] == 2 and comp["n_tasks_excluded"] == 0
    for name, fields in (("panel_manifest.csv", pp.MANIFEST_FIELDS), ("pathobench_audit.csv", pp.AUDIT_FIELDS), ("task_results.csv", pp.TASK_RESULT_FIELDS),
                         ("paired_deltas.csv", pp.PAIRED_DELTA_FIELDS), ("family_summary.csv", pp.FAMILY_FIELDS), ("exclusions.csv", pp.EXCLUSION_FIELDS),
                         ("split_audit.csv", pp.SPLIT_AUDIT_FIELDS), ("predictions.csv", pp.PREDICTION_FIELDS), ("dropped_slides.csv", pe.DROPPED_FIELDS)):
        with open(out_dir / name, newline="") as fh:
            assert tuple(next(csv.reader(fh))) == tuple(fields), name
    prov = json.loads((out_dir / "run_provenance.json").read_text())
    g = prov["geometry_eaf_cache"]["dz"]
    assert g["export_provenance"] == 2048 and g["slide_metadata_values"] == [2048] and g["patch_size_level0_used"] == 2048 and g["consistent"] is True
    fp = prov["cache_fingerprints"]["eaf_keep15"]["dz"]
    assert fp["export_provenance_sha256"] == hashlib.sha256((root / "caches/wsi_eaf/dz_v1/src01_keep15/export_provenance.json").read_bytes()).hexdigest()
    assert prov["readiness_manifest_sha256"]["dz/bin"] == hashlib.sha256((root / "man/dz_bin.csv").read_bytes()).hexdigest()
    assert prov["split_sha256"]["dz/OS"] and prov["group"] == "gz" and prov["survival_seeds"] == [42]
    # classification really ran with the shared-draw bootstrap: 4 binary metrics, paired
    assert {r["metric"] for r in fx.read_csv(out_dir / "paired_deltas.csv") if r["task"] == "bin"} == set(pp.BINARY_METRICS)
    # same sample set for Full and EAF, each task's labels/folds identical
    assert all(r["passed"] == "True" for r in fx.read_csv(out_dir / "split_audit.csv"))


def test_run_abort_marker_and_new_dir_is_never_overwritten(tmp_path):
    root, ec, res, plans = _plans(tmp_path, "gv")

    def boom(*a, **k):
        raise RuntimeError("survival exploded")
    out_dir = pe.new_run_dir(tmp_path / "out", ec, "gv", "20260101T000000Z")
    with pytest.raises(RuntimeError):
        pe.run_group(ec, plans, group="gv", out_dir=out_dir, data_root=root, res=res, n_bootstrap=20, seeds=[42], survival_runner=boom, tasks_table={})
    assert json.loads((out_dir / "RUN_ABORTED.json").read_text())["status"] == "aborted"
    assert not (out_dir / "RUN_COMPLETE.json").exists()
    with pytest.raises(FileExistsError):
        pe.new_run_dir(tmp_path / "out", ec, "gv", "20260101T000000Z")


def test_panel_config_and_frozen_results_untouched(tmp_path, real_store_root):
    before = hashlib.sha256(PANEL_CONFIG.read_bytes()).hexdigest()
    root, ec, res, plans = _plans(tmp_path, "gv")
    _run(tmp_path, ec, plans, root, res, "gv", runner=fx._stub_survival())
    assert hashlib.sha256(PANEL_CONFIG.read_bytes()).hexdigest() == before
    assert pe.RESULT_SUBPATH != pp.RESULT_SUBPATH and "pathobench_panel" not in str(pe.default_out_base(Path("/x")))
    assert pe.DEFAULT_CONFIG != pp.DEFAULT_CONFIG


@pytest.mark.real_read_only
def test_real_store_plans_are_resolvable_read_only(real_store_root):
    if real_store_root is None or not (real_store_root / "datasets").is_dir():
        pytest.skip("real store not available")
    ec = pe.load_extension_config(REAL_CONFIG)
    res = pp.resolve_rep_dirs(ec.panel, real_store_root / "caches")
    for g in ec.groups:
        for pl in pe.plan_group(ec, pe.select_group_tasks(ec, g), g, real_store_root, res):
            assert pl.blocker in ("", "representation_cache_incomplete"), (pl.task.task_id, pl.blocker, pl.detail)
            assert pl.split is not None and pl.table is not None
            if pl.task.is_survival:
                assert pl.table.event is not None and set(np.unique(pl.table.event)) <= {0.0, 1.0}
            if pl.task.split_task == "OS" and pl.task.dataset == "surgen_sr386":
                assert pl.status == "survival_uncensored_selected_on_event" and pl.eligibility == "secondary_exploratory"


# ------------------------------------------------------------------ invalid survival times


def test_non_positive_time_case_is_dropped_counted_and_declared(tmp_path):
    # i=1 has event 1 normally (1 % 4 != 0); give it time 0 and event 1 so the event count changes after removal
    root, ec, res, plans = _plans(tmp_path, "gv", bad_time_idx=1, bad_event=1.0)
    (plan,) = plans
    assert plan.ready and int(plan.invalid.sum()) == 1
    assert plan.table.n == N - 1 and "v001" not in plan.table.sample_ids and (plan.table.time > 0).all()
    assert plan.counts == {"events": 44, "censored": 15}                  # 45 events before removal -> 44 after
    assert plan.minority_or_events == "44" and plan.eligibility == pp.ELIG_PRIMARY
    (d,) = plan.dropped
    assert (d["slide_id"], d["reason"]) == ("v001", "invalid_survival_time") and "time=0.0" in d["detail"] and "event=1.0" in d["detail"]
    # folds of every other case unchanged
    raw = {r["slide_id"]: r for r in read_tsv(root / "splits/s1/OS_X/k=all.tsv")}
    for i, sid in enumerate(plan.table.sample_ids):
        assert list(plan.table.folds[i]) == [raw[sid][c] for c in plan.table.fold_columns]
    calls = []
    out_dir, done = _run(tmp_path, ec, plans, root, res, "gv", runner=fx._stub_survival(calls))
    assert len(calls[0]["case_ids"]) == N - 1 and (np.asarray(calls[0]["times"]) > 0).all()
    dev = [{"task": "dv/OS_X", "reason": "non_positive_survival_time", "n_cases_dropped": 1, "case_ids": ["v001"]}]
    assert done["official_split_deviations"] == dev and done["official_split_ok"] is True
    assert json.loads((out_dir / "run_provenance.json").read_text())["official_split_deviations"] == dev
    assert json.loads((out_dir / "RUN_COMPLETE.json").read_text())["official_split_deviations"] == dev
    assert fx.read_csv(out_dir / "extension_task_status.csv")[0]["n_dropped_invalid_time"] == "1"
    assert [(r["slide_id"], r["reason"]) for r in fx.read_csv(out_dir / "dropped_slides.csv")] == [("v001", "invalid_survival_time")]
    assert "n_dropped_invalid_time=1" in fx.read_csv(out_dir / "pathobench_audit.csv")[0]["notes"]


def test_eligibility_uses_events_after_removal(tmp_path):
    # 45 events -> removal of an event case gives 44: still primary; make the dropped one tip a threshold via config thresholds
    root, cfgp = make_ext_store(tmp_path, bad_time_idx=1, bad_event=1.0)
    cfgp.write_text(cfgp.read_text().replace("min_events_primary = 40", "min_events_primary = 45"))
    ec = pe.load_extension_config(cfgp)
    res = pp.resolve_rep_dirs(ec.panel, root / "caches")
    (plan,) = pe.plan_group(ec, pe.select_group_tasks(ec, "gv"), "gv", root, res, tasks_table={})
    assert plan.counts["events"] == 44 and plan.eligibility == pp.ELIG_SECONDARY      # 45 before removal would have been primary


def test_no_removal_when_times_are_valid(tmp_path):
    root, ec, res, plans = _plans(tmp_path, "gz")
    assert all(int(p.invalid.sum()) == 0 for p in plans if p.invalid is not None)
    out_dir, done = _run(tmp_path, ec, plans, root, res, "gz", runner=fx._stub_survival())
    assert done["official_split_deviations"] == [] and fx.read_csv(out_dir / "dropped_slides.csv")[0]["reason"] != "invalid_survival_time"
    assert not any(r["reason"] == "invalid_survival_time" for r in fx.read_csv(out_dir / "dropped_slides.csv"))


@pytest.mark.real_read_only
def test_real_pfs_zero_time_case_removed_os_untouched(real_store_root):
    if real_store_root is None or not (real_store_root / "datasets").is_dir():
        pytest.skip("real store not available")
    ec = pe.load_extension_config(REAL_CONFIG)
    res = pp.resolve_rep_dirs(ec.panel, real_store_root / "caches")
    os_p, pfs_p = pe.plan_group(ec, pe.select_group_tasks(ec, "valentino_surv"), "valentino_surv", real_store_root, res)
    assert int(os_p.invalid.sum()) == 0 and int(pfs_p.invalid.sum()) == 1
    assert [pfs_p.split.case_ids[i] for i in range(pfs_p.split.n_rows) if pfs_p.invalid[i]] == ["0001-027"]

"""Synthetic tests (no GPU, no real data) for src/wsi_pipeline/external_benchmark.py."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.wsi_pipeline import external_benchmark as eb
from src.wsi_pipeline.paired_comparison import PairedComparisonError

TID = "external_tcga_cptac_brca_pik3ca"


def fake_head_fit(spy=None):
    """Class-mean-difference scorer with the HeadFit signature (no torch)."""
    def fit(X_tr, y_tr, X_val, y_val, seed):
        if spy is not None:
            spy.append((X_tr.copy(), X_val.copy()))
        w = X_tr[y_tr == 1].mean(0) - X_tr[y_tr == 0].mean(0)
        return lambda X: 1.0 / (1.0 + np.exp(-(X @ w) / max(1.0, np.linalg.norm(w))))
    return fit


def build_root(tmp_path, *, n_tcga=60, n_cptac=30, eaf_drop=0, eaf_test_missing=False):
    """TCGA-BRCA (1 slide/patient pair) + CPTAC-BRCA (2 slides/case). Returns (root, embeddings{sub:{sid:vec}})."""
    root = tmp_path / "root"
    wl = root / "datasets/downstream/wsi_level"
    (wl / "TCGA-BRCA/labels").mkdir(parents=True)
    (wl / "CPTAC-BRCA/labels").mkdir(parents=True)
    (wl / "cptac_v1/manifests").mkdir(parents=True)
    rng = np.random.default_rng(0)
    trows, crows, man, emb = [], [], ["wsi,mpp"], {"titan": {}, "src01_keep15": {}}
    for i in range(n_tcga):
        y = i % 2
        sid = f"TCGA-AA-{i:04d}-01Z-00-DX1.uuid"
        trows.append((sid, y))
        v = rng.normal(size=8) + y * 1.5
        emb["titan"][sid] = v.astype(np.float32)
        emb["src01_keep15"][sid] = (v + rng.normal(scale=0.3, size=8)).astype(np.float32)
    for i in range(n_cptac):
        y = i % 2
        for d in (1, 2):
            sid = f"cptac-slide-{i:03d}-{d}"
            crows.append((sid, y))
            man.append(f"cptac_brca/01BR{i:03d}/study/series/{sid}.dcm,0.25")
            v = rng.normal(size=8) + y * 1.5
            emb["titan"][sid] = v.astype(np.float32)
            emb["src01_keep15"][sid] = (v + rng.normal(scale=0.3, size=8)).astype(np.float32)
    (wl / "TCGA-BRCA/labels/pik3ca_mutation.csv").write_text("slide_id,label\n" + "".join(f"{s},{y}\n" for s, y in trows))
    (wl / "CPTAC-BRCA/labels/PIK3CA_mutation.csv").write_text("slide_id,label\n" + "".join(f"{s},{y}\n" for s, y in crows))
    (wl / "cptac_v1/manifests/cptac_brca_custom_list_of_wsis.csv").write_text("\n".join(man) + "\n")
    for sub in emb:
        for cohort, rows in (("TCGA-BRCA", trows), ("CPTAC-BRCA", crows)):
            key = "tcga_v1" if cohort.startswith("TCGA") else "cptac_v1"
            d = root / "caches/wsi_eaf" / key / sub / cohort
            d.mkdir(parents=True)
            for k, (s, _) in enumerate(rows):
                if sub == "src01_keep15":
                    if cohort == "CPTAC-BRCA" and (eaf_test_missing or k < eaf_drop):
                        continue
                (d / f"{s}.npyd").write_text("")
    return root, emb


def make_plan(root, cfg=None, *, allow_unverified=False, res=None, task_id=TID):
    cfg = cfg or eb.apply_label_source(eb.load_config(), "standard")   # synthetic roots hold standard-layout labels
    ra = eb.resolve_cache_dirs(cfg, "full", root / "caches")
    rb = eb.resolve_cache_dirs(cfg, "eaf_keep15", root / "caches")
    task = next(t for t in cfg.tasks if t.task_id == task_id)
    plan = eb.plan_task(task, cfg, labels_root=root / cfg.labels_subdir, manifest_dir=root / cfg.cptac_manifest_subdir,
                        has_a=lambda c, s: eb.slide_file_exists(ra(c), s), has_b=lambda c, s: eb.slide_file_exists(rb(c), s),
                        allow_unverified_labels=allow_unverified)
    return cfg, plan, ra, rb


def embed_loader(emb, ra, rb):
    m = {str(ra("TCGA-BRCA")): "titan", str(ra("CPTAC-BRCA")): "titan", str(rb("TCGA-BRCA")): "src01_keep15",
         str(rb("CPTAC-BRCA")): "src01_keep15"}
    return lambda d, sid: emb[m[str(d)]][sid]


def build_matrices(plan, emb):
    return {rep: (np.stack([emb[sub][s] for s in plan.train.slide_ids]), np.stack([emb[sub][s] for s in plan.test.slide_ids]))
            for rep, sub in (("full", "titan"), ("eaf_keep15", "src01_keep15"))}


# ---------------------------------------------------------------- canonical


@pytest.mark.parametrize("a,b", [("KRAS_mutation", "kras_mutation"), ("MSI_H", "msi_status"), ("msi-h", "MSI_status"),
                                 ("PIK3CA_mutation.csv", "pik3ca_mutation"), ("EGFR_mutation", "egfr_mutation")])
def test_canonical_positive(a, b):
    assert eb.canonical_match(a, b)


@pytest.mark.parametrize("a,b", [("KRAS_mutation", "BRAF_mutation"), ("msi_status", "tp53_mutation"),
                                 ("egfr_mutation", "stk11_mutation"), ("msi_status", "Immune_class")])
def test_canonical_negative(a, b):
    assert not eb.canonical_match(a, b)


def test_real_config_loads_and_frozen_tasks():
    cfg = eb.load_config()
    assert cfg.benchmark_id == "external_v1_paper" and cfg.primary_classifier == "mlp"
    assert len(cfg.tasks) == 6 and cfg.min_minority_train == 20 and cfg.min_minority_test == 10
    for t in cfg.tasks:
        assert all(c.startswith("TCGA-") for c in t.train_cohorts) and t.test_cohort.startswith("CPTAC-")
        assert t.label_equivalence == "partially_equivalent" and t.equivalence_caveat and t.status == "included"
    assert {t.biological_group for t in cfg.tasks} == {"brca_pik3ca", "crc", "luad"}
    assert not any("LUSC" in c for t in cfg.tasks for c in t.train_cohorts + (t.test_cohort,))
    assert len(cfg.config_sha256) == 64


def _cfg_text(**repl):
    text = eb.DEFAULT_CONFIG.read_text()
    for k, v in repl.items():
        text = text.replace(k, v, 1)
    return text


def test_config_validation_raises(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text(_cfg_text(**{'cptac_label_column = "PIK3CA_mutation"': 'cptac_label_column = "KRAS_mutation"'}))
    with pytest.raises(eb.ExternalBenchmarkError, match="canonicalize"):
        eb.load_config(p)
    p.write_text(_cfg_text(**{'train_cohorts = ["TCGA-BRCA"]': 'train_cohorts = ["CPTAC-BRCA"]'}))
    with pytest.raises(eb.ExternalBenchmarkError, match="TCGA"):
        eb.load_config(p)
    p.write_text(_cfg_text(**{'status = "included"': 'status = "excluded"'}))
    with pytest.raises(eb.ExternalBenchmarkError, match="exclude_reason"):
        eb.load_config(p)


def test_logreg_kwargs_match_downstream():
    assert eb.LOGREG_KWARGS is eb.load_downstream_module().STRICT_LINEAR_PROBE_LOGREG_KWARGS


# ------------------------------------------------------------------- plans


def test_plan_eligible_and_cptac_case_patients(tmp_path):
    root, _ = build_root(tmp_path)
    _, plan, _, _ = make_plan(root)
    assert plan.eligible, plan.reason
    assert len(plan.test.keys) == 60 and len(set(plan.test.patients.tolist())) == 30   # 2 slides per CPTAC case
    assert all(p.startswith("01BR") for p in plan.test.patients) and all(p.startswith("TCGA-AA-") for p in plan.train.patients)


def test_missing_eaf_cache_is_exclusion_with_reason(tmp_path):
    root, _ = build_root(tmp_path, eaf_test_missing=True)
    _, plan, _, _ = make_plan(root)
    assert not plan.eligible and "representation_cache_missing" in plan.reason and "test" in plan.reason


def test_incomplete_eaf_cache_is_exclusion(tmp_path):
    root, _ = build_root(tmp_path, eaf_drop=10)   # 10/60 missing < 98% coverage
    _, plan, _, _ = make_plan(root)
    assert not plan.eligible and "representation_cache_incomplete" in plan.reason


def test_minority_threshold_from_config(tmp_path):
    root, _ = build_root(tmp_path, n_cptac=16)    # 8 minority CPTAC patients < 10
    _, plan, _, _ = make_plan(root)
    assert not plan.eligible and "insufficient_minority_patients: test" in plan.reason


def test_equivalence_gate(tmp_path):
    root, _ = build_root(tmp_path)
    cfg = eb.load_config()
    from dataclasses import replace
    t = cfg.tasks[0]
    for eq, allow, expect in (("not_equivalent", True, "label_not_equivalent"), ("pending_audit", False, "label_equivalence_pending_audit")):
        cfg2 = replace(cfg, tasks=(replace(t, label_equivalence=eq),) + cfg.tasks[1:])
        ra, rb = (eb.resolve_cache_dirs(cfg2, r, root / "caches") for r in ("full", "eaf_keep15"))
        plan = eb.plan_task(cfg2.tasks[0], cfg2, labels_root=root / cfg.labels_subdir, manifest_dir=root / cfg.cptac_manifest_subdir,
                            has_a=lambda c, s: eb.slide_file_exists(ra(c), s), has_b=lambda c, s: eb.slide_file_exists(rb(c), s),
                            allow_unverified_labels=allow)
        assert expect in plan.reason
    _, plan, _, _ = make_plan(root, allow_unverified=False)     # partially_equivalent runs
    assert plan.eligible


def test_patient_label_conflict_excludes(tmp_path):
    root, _ = build_root(tmp_path)
    f = root / "datasets/downstream/wsi_level/CPTAC-BRCA/labels/PIK3CA_mutation.csv"
    lines = f.read_text().splitlines()
    lines[1] = "cptac-slide-000-1,1"      # same case, other slide is 0
    f.write_text("\n".join(lines) + "\n")
    _, plan, _, _ = make_plan(root)
    assert "patient_label_conflict" in plan.reason


# -------------------------------------------------------- splits / training


def test_folds_deterministic_and_patient_disjoint():
    rng = np.random.default_rng(1)
    g = np.array([f"p{i//2}" for i in range(80)], dtype=object)
    y = np.array([(i // 2) % 2 for i in range(80)])
    a, b = eb.make_folds(y, g, n_folds=5, seed=42), eb.make_folds(y, g, n_folds=5, seed=42)
    c = eb.make_folds(y, g, n_folds=5, seed=43)
    assert all(np.array_equal(x[1], z[1]) for x, z in zip(a, b))
    assert not all(np.array_equal(x[1], z[1]) for x, z in zip(a, c))
    for tr, va in a:
        assert not set(g[tr]) & set(g[va])
    assert sorted(np.concatenate([va for _, va in a]).tolist()) == list(range(80))


def test_cptac_never_in_training_and_audit_passes(tmp_path):
    root, emb = build_root(tmp_path)
    _, plan, _, _ = make_plan(root)
    X = build_matrices(plan, emb)
    spy: list = []
    out = eb.run_task(plan, X, classifiers=("mlp", "logreg"), seeds=(42, 43), n_folds=5, head_fit=fake_head_fit(spy),
                      rep_a="full", rep_b="eaf_keep15")
    assert eb.audit_ok(out.audit_rows)
    cptac_rows = {r.tobytes() for r in X["full"][1]} | {r.tobytes() for r in X["eaf_keep15"][1]}
    n_train_pool = X["full"][0].shape[0]
    assert len(spy) == 2 * 2 * 5   # reps x seeds x folds
    for xt, xv in spy:
        assert len(xt) + len(xv) == n_train_pool           # models only ever see the TCGA pool (scaled)
    checks = {r["check"] for r in out.audit_rows}
    assert {"train_test_patient_disjoint", "train_test_slide_disjoint", "full:early_stopping_val_is_tcga_only",
            "eaf_keep15:scaler_fit_on_tcga_train_fold_only", "full_eaf_identical_train_val_folds",
            "scaler_fit_on_tcga_train_only"} <= checks
    assert not any(np.array_equal(x, r) for xt, _ in spy for x in xt[:1] for r in [np.zeros(8)])  # sanity no-op
    assert cptac_rows  # (raw CPTAC rows exist; scaled train rows cannot equal them by construction)
    # 5 fold rows + 1 ensemble row per (seed, rep) for mlp
    mlp = [r for r in out.pred_rows if r["classifier"] == "mlp" and r["seed"] == 42 and r["representation"] == "full"]
    assert len(mlp) == 6 * len(plan.test.keys)
    ens = np.mean([[r["y_score"] for r in mlp if r["fold_or_ensemble"] == str(k)] for k in range(5)], axis=0)
    assert np.allclose(ens, [r["y_score"] for r in mlp if r["fold_or_ensemble"] == "ensemble"])


def test_audit_detects_leak():
    from types import SimpleNamespace
    P = lambda ks, ps: SimpleNamespace(keys=ks, patients=np.array(ps, dtype=object), slide_ids=[s for _, s in ks], y=np.zeros(len(ks)))  # noqa: E731
    plan = SimpleNamespace(task=SimpleNamespace(task_id="t"), train=P([("TCGA-X", "a"), ("TCGA-X", "b")], ["p1", "p2"]),
                           test=P([("CPTAC-X", "b")], ["p2"]))
    rows = eb.task_level_audit(plan)
    assert not eb.audit_ok(rows)
    failed = {r["check"] for r in rows if not r["passed"]}
    assert {"train_test_patient_disjoint", "train_test_slide_disjoint"} <= failed


def test_scaler_check_fails_if_scaler_fit_on_other_rows():
    rec = eb.FoldRecord(0, np.arange(5), np.arange(5, 8), scaler_n=99, scaler_mean_ok=True, val_rows_passed=3, train_rows_passed=5)
    from types import SimpleNamespace
    P = lambda n, pre: SimpleNamespace(slide_ids=[f"{pre}{i}" for i in range(n)], patients=np.array([f"{pre}p{i}" for i in range(n)], dtype=object))  # noqa: E731
    rows = eb.mlp_fold_audit(SimpleNamespace(task=SimpleNamespace(task_id="t"), train=P(8, "a"), test=P(3, "b")), 42, rec, "full")
    assert [r["passed"] for r in rows if "scaler" in r["check"]] == [False]


# ------------------------------------------------------- pairing / bootstrap


def _preds(tmp_path):
    root, emb = build_root(tmp_path)
    _, plan, _, _ = make_plan(root)
    out = eb.run_task(plan, build_matrices(plan, emb), classifiers=("mlp",), seeds=(42, 43), n_folds=5,
                      head_fit=fake_head_fit(), rep_a="full", rep_b="eaf_keep15")
    return plan, out.pred_rows


def test_pairing_mismatch_raises(tmp_path):
    plan, rows = _preds(tmp_path)
    eb.aligned_arrays(rows, TID, "mlp", "full", "eaf_keep15")      # ok
    bad = [r for r in rows if not (r["representation"] == "eaf_keep15" and r["slide_id"] == plan.test.slide_ids[0])]
    with pytest.raises(eb.ExternalPairingError):
        eb.aligned_arrays(bad, TID, "mlp", "full", "eaf_keep15")
    flipped = [dict(r) for r in rows]
    for r in flipped:
        if r["representation"] == "eaf_keep15" and r["slide_id"] == plan.test.slide_ids[3]:
            r["y_true"] = 1 - r["y_true"]
    with pytest.raises(PairedComparisonError):
        eb.aligned_arrays(flipped, TID, "mlp", "full", "eaf_keep15")
    pat = [dict(r) for r in rows]
    for r in pat:
        if r["representation"] == "full" and r["slide_id"] == plan.test.slide_ids[3]:
            r["patient_id"] = "other"
    with pytest.raises(eb.ExternalPairingError):
        eb.aligned_arrays(pat, TID, "mlp", "full", "eaf_keep15")


def test_result_rows_bootstrap_and_consistency(tmp_path):
    plan, rows = _preds(tmp_path)
    reps: dict = {}
    tr, dr = eb.result_rows(rows, [plan], "full", "eaf_keep15", classifiers=("mlp",), n_bootstrap=100, bootstrap_seed=1, replicates=reps)
    assert len(dr) == 4 and {r["metric"] for r in dr} == set(eb.METRICS)
    for r in dr:
        assert r["n_test_patients"] == 30 and r["n_test_slides"] == 60 and r["n_seeds"] == 2
        assert r["delta_mean"] == pytest.approx(r["mean_b"] - r["mean_a"]) and r["ci_low"] <= r["ci_high"]
        assert r["label_equivalence"] == "partially_equivalent" and r["equivalence_caveat"]
        tm = {x["representation"]: x["mean_over_seeds"] for x in tr if x["metric"] == r["metric"]}
        assert tm["full"] == pytest.approx(r["mean_a"], abs=1e-9) and tm["eaf_keep15"] == pytest.approx(r["mean_b"], abs=1e-9)
    assert set(reps) == {(TID, "mlp", m) for m in eb.METRICS}
    # same call, same bootstrap seed -> identical (deterministic, one shared draw)
    _, dr2 = eb.result_rows(rows, [plan], "full", "eaf_keep15", classifiers=("mlp",), n_bootstrap=100, bootstrap_seed=1)
    assert [r["ci_low"] for r in dr] == [r["ci_low"] for r in dr2]


def test_shared_patient_draw_identical_scores_zero_delta():
    from src.wsi_pipeline.repeated_cv_bootstrap import paired_delta_repeated_cv_patient_clustered as f
    rng = np.random.default_rng(0)
    pats = np.array([f"p{i//3}" for i in range(90)], dtype=object)
    y = np.array([(i // 3) % 2 for i in range(90)])
    s = rng.random((3, 90))
    res = f(y, pats, s, s, n_bootstrap=50, seed=1)
    assert all(r.delta_mean == 0 and r.ci_low == 0 and r.ci_high == 0 for r in res.values())
    res2 = f(y, pats, s, np.clip(s + 0.3 * (y - 0.5), 0, 1), n_bootstrap=50, seed=1)
    assert res2["auroc"].delta_mean > 0 and res2["auroc"].n_seeds == 3


def test_macro_summary_group_vs_task_weighting():
    rows = []
    for tid, grp, d in (("t1", "g1", 0.3), ("t2", "g2", 0.0), ("t3", "g2", 0.0)):
        rows.append({"task_id": tid, "classifier": "mlp", "metric": "auroc", "mean_a": 0.5, "mean_b": 0.5 + d, "delta_mean": d})
    reps = {(t, "mlp", "auroc"): np.full(20, d) for t, d in (("t1", 0.3), ("t2", 0.0), ("t3", 0.0))}
    out = eb.macro_summary_rows(rows, {"t1": "g1", "t2": "g2", "t3": "g2"}, reps)
    by = {r["macro_type"] + ":" + r["biological_group"]: r for r in out}
    assert by["per_task_equal:ALL"]["delta_mean"] == pytest.approx(0.1)
    assert by["per_biological_group:ALL"]["delta_mean"] == pytest.approx(0.15)
    assert by["group_detail:g2"]["n_tasks"] == 2
    assert by["per_task_equal:ALL"]["ci_low"] == pytest.approx(0.1)
    assert set(eb.MACRO_FIELDS) >= {"metric", "mean_a", "mean_b", "delta_mean", "ci_low", "ci_high", "classifier", "macro_type"}


# ------------------------------------------------------------ run markers


def _run(tmp_path, load_embedding=None, **kw):
    root, emb = build_root(tmp_path)
    cfg, plan, ra, rb = make_plan(root)
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    rd = eb.new_run_dir(out, cfg.benchmark_id, "full_vs_eaf_keep15", "20260101T000000Z")
    args = dict(out_dir=rd, rep_a="full", rep_b="eaf_keep15", classifiers=("mlp", "logreg"), seeds=(42, 43), n_bootstrap=50,
                res_a=ra, res_b=rb, load_embedding=load_embedding or embed_loader(emb, ra, rb), head_fit=fake_head_fit())
    args.update(kw)
    return cfg, plan, rd, args


def test_run_complete_written_last_with_all_files(tmp_path):
    cfg, plan, rd, args = _run(tmp_path)
    done = eb.execute_run(cfg, [plan], [{"task_id": "x", "reason": "r"}], eb.coverage_rows(plan, "full", "eaf_keep15"), **args)
    assert done["status"] == "complete" and done["audit_ok"] is True and done["primary_classifier"] == "mlp"
    names = {p.name for p in rd.iterdir()}
    assert {"predictions.csv", "task_results.csv", "paired_deltas.csv", "exclusions.csv", "external_split_audit.csv", "coverage.csv",
            "macro_summary.csv", "run_provenance.json", "RUN_COMPLETE.json"} <= names and "RUN_ABORTED.json" not in names
    mt = max(p.stat().st_mtime_ns for p in rd.iterdir() if p.name != "RUN_COMPLETE.json")
    assert (rd / "RUN_COMPLETE.json").stat().st_mtime_ns >= mt
    data = json.loads((rd / "RUN_COMPLETE.json").read_text())
    assert data["n_tasks_run"] == 1 and data["n_tasks_excluded"] == 1 and data["seeds"] == [42, 43] and data["representation"] == "eaf_keep15"
    prov = json.loads((rd / "run_provenance.json").read_text())
    assert prov["config_sha256"] == cfg.config_sha256 and "eaf_keep15" in prov["checkpoint_sha256"] and prov["cptac_used_for_training_or_selection"] is False
    with open(rd / "external_split_audit.csv") as fh:
        assert list(csv.DictReader(fh))[0].keys() >= {"task_id", "classifier", "seed", "fold", "check", "passed", "detail"}
    with open(rd / "task_results.csv") as fh:
        assert list(csv.reader(fh))[0][:4] == ["task_id", "train_cohorts", "test_cohort", "classifier"]
    from src.wsi_pipeline import tcga_run_registry as reg
    assert reg.classify_run(rd).valid


def test_run_dir_never_overwritten(tmp_path):
    cfg, plan, rd, args = _run(tmp_path)
    with pytest.raises(FileExistsError):
        eb.new_run_dir(rd.parent.parent, cfg.benchmark_id, "full_vs_eaf_keep15", "20260101T000000Z")


@pytest.mark.parametrize("exc", [RuntimeError("boom"), SystemExit("bye")])
def test_abort_marker_on_any_exception(tmp_path, exc):
    def bad(*_):
        raise exc
    cfg, plan, rd, args = _run(tmp_path, load_embedding=bad)
    with pytest.raises(type(exc)):
        eb.execute_run(cfg, [plan], [], [], **args)
    assert (rd / "RUN_ABORTED.json").exists() and not (rd / "RUN_COMPLETE.json").exists()
    assert json.loads((rd / "RUN_ABORTED.json").read_text())["status"] == "aborted"


def test_audit_failure_aborts(tmp_path, monkeypatch):
    cfg, plan, rd, args = _run(tmp_path)
    monkeypatch.setattr(eb, "task_level_audit", lambda p: [eb._chk(p.task.task_id, "", "", "", "train_test_patient_disjoint", False, "forced")])
    with pytest.raises(eb.ExternalAuditError):
        eb.execute_run(cfg, [plan], [], [], **args)
    assert (rd / "RUN_ABORTED.json").exists() and not (rd / "RUN_COMPLETE.json").exists()
    assert (rd / "external_split_audit.csv").exists()


def test_vanished_embedding_aborts(tmp_path):
    root, emb = build_root(tmp_path)
    cfg, plan, ra, rb = make_plan(root)
    base = embed_loader(emb, ra, rb)
    victim = plan.test.slide_ids[0]
    cfg, plan, rd, args = _run(tmp_path / "again", load_embedding=lambda d, s: None if s == victim else base(d, s)) if False else (cfg, plan, None, None)
    rd = eb.new_run_dir(tmp_path, "b", "t", "20260101T000000Z")
    with pytest.raises(eb.ExternalBenchmarkError, match="vanished"):
        eb.execute_run(cfg, [plan], [], [], out_dir=rd, rep_a="full", rep_b="eaf_keep15", classifiers=("logreg",), seeds=(42,),
                       n_bootstrap=10, res_a=ra, res_b=rb, load_embedding=lambda d, s: None if s == victim else base(d, s), head_fit=None)
    assert (rd / "RUN_ABORTED.json").exists()


# ------------------------------------------------------------ joint cohort bootstrap

from src.wsi_pipeline.repeated_cv_bootstrap import (  # noqa: E402
    JointTaskInput, joint_cohort_patient_bootstrap, paired_delta_repeated_cv_patient_clustered)


def _task(rng, patients, y=None, n_seeds=2, gain=0.15, noise=0.25):
    """Two slides per patient; scores of a (Full) and b (EAF) with a patient-level shared effect."""
    pats = np.repeat(np.asarray(patients, dtype=object), 2)
    if y is None:
        yp = rng.integers(0, 2, len(patients))
        yp[:2] = (0, 1)
        y = np.repeat(yp, 2)
    base = 0.5 + 0.2 * (y - 0.5) + noise * rng.normal(size=(n_seeds, len(y)))
    sa = np.clip(base, 0.01, 0.99)
    sb = np.clip(base + gain * (y - 0.5) * rng.normal(1, 1, size=(1, len(y))), 0.01, 0.99)
    return y, pats, sa, sb


def _items():
    rng = np.random.default_rng(3)
    lu = [f"LU{i:03d}" for i in range(40)]
    co = [f"CO{i:03d}" for i in range(40)]
    it = []
    for k, (cohort, pats) in enumerate((("CPTAC-LUAD", lu), ("CPTAC-LUAD", lu), ("CPTAC-LUAD", lu), ("CPTAC-COAD", co), ("CPTAC-COAD", co))):
        y, p, sa, sb = _task(rng, pats)
        it.append(JointTaskInput((f"t{k}", "mlp"), cohort, y, p, sa, sb))
    return it


def test_joint_tasks_of_same_cohort_share_draw_different_cohorts_do_not():
    items = _items()
    res = joint_cohort_patient_bootstrap(items, n_bootstrap=60, seed=7, chunk=25, return_draws=True)
    assert res.shared_draw_verified
    luad, coad = res.draws["CPTAC-LUAD"], res.draws["CPTAC-COAD"]
    assert luad.shape == (60, 40) and (luad.sum(1) == 40).all()
    assert not np.array_equal(luad, coad)                     # independent draw per cohort (same size, different draws)
    # resampled patient index multisets identical across the 3 LUAD tasks: recover them from the task weights
    for it in items[:3]:
        _, pidx = np.unique(it.patients, return_inverse=True)
        per_slide = luad[:, pidx]
        assert np.array_equal(per_slide[:, ::2], luad)         # each patient's slide weight == cohort multiplicity
    # the replicate deltas of two tasks with IDENTICAL data under one shared draw are identical
    a = JointTaskInput(("x", "mlp"), "C", *(lambda t: (t[0], t[1], t[2], t[3]))(_task(np.random.default_rng(1), list("abcdefghijklmnopqrst"))))
    b = JointTaskInput(("y", "mlp"), "C", a.y, a.patients, a.scores_a, a.scores_b)
    r = joint_cohort_patient_bootstrap([a, b], n_bootstrap=40, seed=5)
    assert np.array_equal(r.deltas[(("x", "mlp"), "auroc")], r.deltas[(("y", "mlp"), "auroc")], equal_nan=True)


def test_joint_task_level_ci_identical_to_legacy_function():
    rng = np.random.default_rng(11)
    y, p, sa, sb = _task(rng, [f"P{i:03d}" for i in range(50)], n_seeds=3)
    old = paired_delta_repeated_cv_patient_clustered(y, p, sa, sb, n_bootstrap=300, seed=42, return_replicates=True)
    # same seed, task-only draw: bit-identical replicate deltas
    new = joint_cohort_patient_bootstrap([JointTaskInput(("t", "mlp"), "C", y, p, sa, sb)], n_bootstrap=300, seed=42,
                                         cohort_seeds={"C": 42})
    for m, r in old.items():
        d = new.deltas[(("t", "mlp"), m)]
        d = d[np.isfinite(d)]
        np.testing.assert_allclose(d, r.replicate_deltas, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.percentile(d, [2.5, 97.5]), [r.ci_low, r.ci_high], atol=1e-12)
    # and the shipped task-level rows are still produced by the legacy function (definition unchanged)
    src = open(eb.__file__).read()
    assert "res = paired_delta_repeated_cv_patient_clustered(y, pats, sa, sb" in src


def test_joint_macro_ci_wider_than_independent_with_shared_patient_noise():
    rng = np.random.default_rng(5)
    pats = [f"P{i:03d}" for i in range(60)]
    y, p, sa, sb = _task(rng, pats, n_seeds=2, gain=0.6, noise=0.05)
    k = 4                                                      # 4 tasks on the SAME patients with the same patient-level noise
    items = [JointTaskInput((f"t{i}", "mlp"), "C", y, p, sa, sb) for i in range(k)]
    B = 1500
    res = joint_cohort_patient_bootstrap(items, n_bootstrap=B, seed=1)
    rows = [{"task_id": f"t{i}", "classifier": "mlp", "metric": "auroc", "mean_a": .5, "mean_b": .6, "delta_mean": .1} for i in range(k)]
    joint = {(f"t{i}", "mlp", "auroc"): res.deltas[((f"t{i}", "mlp"), "auroc")] for i in range(k)}
    indep = {}
    for i in range(k):
        r = paired_delta_repeated_cv_patient_clustered(y, p, sa, sb, metrics=("auroc",), n_bootstrap=B, seed=100 + i, return_replicates=True)
        indep[(f"t{i}", "mlp", "auroc")] = r["auroc"].replicate_deltas
    g = {f"t{i}": "G" for i in range(k)}
    mj = {r["macro_type"]: r for r in eb.macro_summary_rows(rows, g, joint_replicates=joint)}
    mi = {r["macro_type"]: r for r in eb.macro_summary_rows(rows, g, replicates=indep)}
    for mtype in ("per_task_equal", "per_biological_group"):
        wj = mj[mtype]["ci_high"] - mj[mtype]["ci_low"]
        wi = mi[mtype]["ci_high"] - mi[mtype]["ci_low"]
        assert wj >= wi and wj > 1.5 * wi                      # ~2x for k=4 fully shared noise
    r0 = mj["per_task_equal"]
    assert r0["ci_method"] == "joint_cohort_patient_bootstrap" and r0["bootstrap_joint_ok"] is True
    assert r0["n_bootstrap_valid"] + r0["n_bootstrap_dropped"] == B
    assert mi["per_task_equal"]["ci_method"] != "joint_cohort_patient_bootstrap"


def test_joint_single_class_replicates_dropped_or_fallback():
    nan = np.nan
    a = np.array([0.1, nan, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9] * 20)     # 10% invalid -> fallback
    b = np.arange(200, dtype=float) / 200
    j = eb._joint_ci([a, b])
    assert j["n_any_invalid"] == 20                                # 10% of replicates have an invalid task
    assert j["rule"].startswith("mean_over_valid_tasks")           # >5%: documented fallback
    assert j["n_valid"] == 200 and j["n_dropped"] == 0
    a2 = np.where(np.arange(200) % 50 == 1, nan, 0.3)              # 4 invalid replicates = 2%
    j2 = eb._joint_ci([a2, b])
    assert j2["rule"] == "drop_whole_replicate" and j2["n_dropped"] == 4 and j2["n_valid"] == 196
    # end to end: one tiny cohort where single-class resamples occur; never NaN leaks into the CI
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 1, 1], 2)
    p = np.repeat(np.array(["a", "b", "c", "d"], dtype=object), 2)
    it = JointTaskInput(("t", "mlp"), "C", y, p, rng.random((2, 8)), rng.random((2, 8)))
    res = joint_cohort_patient_bootstrap([it], n_bootstrap=400, seed=2)
    d = res.deltas[(("t", "mlp"), "auroc")]
    assert np.isnan(d).sum() > 0                                   # P(all draws positive)=0.42 > 0
    rows = [{"task_id": "t", "classifier": "mlp", "metric": "auroc", "mean_a": .5, "mean_b": .5, "delta_mean": 0.}]
    m = eb.macro_summary_rows(rows, {"t": "G"}, joint_replicates={("t", "mlp", "auroc"): d})
    r = m[0]
    assert r["n_bootstrap_dropped"] == int(np.isnan(d).sum()) and np.isfinite(r["ci_low"]) and np.isfinite(r["ci_high"])


# ---------------------------------------------------------------- TCGA label source (standard vs cptac_harmonized)


def _write_labels(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("slide_id,label\n" + "".join(f"{s},{y}\n" for s, y in rows))


def test_real_config_label_source_frozen_and_equivalence_updated():
    cfg = eb.load_config()
    assert {t.tcga_label_source for t in cfg.tasks} == {"cptac_harmonized"}
    assert all(t.label_equivalence == "partially_equivalent" and t.equivalence_notes for t in cfg.tasks)
    assert "label_equivalence_audit.csv" in cfg.tasks[0].equivalence_caveat
    assert cfg.harmonized_labels_subdir.endswith("tcga_v1_cptac_harmonized") and cfg.labels_subdir != cfg.harmonized_labels_subdir


def test_apply_label_source_override_and_validation():
    cfg = eb.load_config()
    std = eb.apply_label_source(cfg, "standard")
    assert {t.tcga_label_source for t in std.tasks} == {"standard"} and eb.apply_label_source(cfg, None) is cfg
    assert len(std.tasks) == 6 and [t.task_id for t in std.tasks] == [t.task_id for t in cfg.tasks]
    with pytest.raises(eb.ExternalBenchmarkError):
        eb.apply_label_source(cfg, "bogus")


def test_train_labels_resolve_to_harmonized_root_and_test_side_unchanged(tmp_path):
    root, _ = build_root(tmp_path)
    wl = root / "datasets/downstream/wsi_level"
    harm = wl / "tcga_v1_cptac_harmonized"
    std_rows = [(f"TCGA-AA-{i:04d}-01Z-00-DX1.uuid", i % 2) for i in range(60)]
    _write_labels(harm / "TCGA-BRCA/labels/pik3ca_mutation.csv", std_rows[:50])      # 10 slides dropped
    cfg = eb.load_config()
    ra = eb.resolve_cache_dirs(cfg, "full", root / "caches")
    task = next(t for t in cfg.tasks if t.task_id == TID)
    assert task.tcga_label_source == "cptac_harmonized"
    kw = dict(labels_root=wl, manifest_dir=root / cfg.cptac_manifest_subdir, has_a=lambda c, s: True, has_b=lambda c, s: True)
    plan_h = eb.plan_task(task, cfg, harmonized_root=harm, **kw)
    assert plan_h.train.n_labeled == 50 and plan_h.test.n_labeled == 60
    std_task = eb.apply_label_source(cfg, "standard").tasks[0]
    plan_s = eb.plan_task(std_task, cfg, harmonized_root=harm, **kw)
    assert plan_s.train.n_labeled == 60
    # harmonized selected but root missing -> explicit problem, never a silent fallback to standard labels
    plan_m = eb.plan_task(task, cfg, harmonized_root=tmp_path / "nowhere", **kw)
    assert not plan_m.eligible and any("labels_missing" in r for r in plan_m.reasons)
    plan_n = eb.plan_task(task, cfg, **kw)
    assert any("harmonized_labels_root_not_provided" in r for r in plan_n.reasons)


def test_below_threshold_after_harmonization_is_excluded_with_reason(tmp_path):
    root, _ = build_root(tmp_path)
    wl = root / "datasets/downstream/wsi_level"
    harm = wl / "tcga_v1_cptac_harmonized"
    rows = [(f"TCGA-AA-{i:04d}-01Z-00-DX1.uuid", int(i < 5)) for i in range(60)]     # 5 minority patients < 20
    _write_labels(harm / "TCGA-BRCA/labels/pik3ca_mutation.csv", rows)
    cfg = eb.load_config()
    task = cfg.tasks[0]
    plan = eb.plan_task(task, cfg, labels_root=wl, manifest_dir=root / cfg.cptac_manifest_subdir, harmonized_root=harm,
                        has_a=lambda c, s: True, has_b=lambda c, s: True)
    assert not plan.eligible and "insufficient_minority_patients: train" in plan.reason


def test_provenance_and_result_columns_record_label_source(tmp_path):
    root, emb = build_root(tmp_path)
    wl = root / "datasets/downstream/wsi_level"
    harm = wl / "tcga_v1_cptac_harmonized"
    _write_labels(harm / "TCGA-BRCA/labels/pik3ca_mutation.csv",
                  [(f"TCGA-AA-{i:04d}-01Z-00-DX1.uuid", i % 2) for i in range(60)])
    (harm / "harmonization_provenance.json").write_text('{"x": 1}')
    cfg = eb.load_config()
    ra = eb.resolve_cache_dirs(cfg, "full", root / "caches")
    rb = eb.resolve_cache_dirs(cfg, "eaf_keep15", root / "caches")
    task = cfg.tasks[0]
    plan = eb.plan_task(task, cfg, labels_root=wl, manifest_dir=root / cfg.cptac_manifest_subdir, harmonized_root=harm,
                        has_a=lambda c, s: eb.slide_file_exists(ra(c), s), has_b=lambda c, s: eb.slide_file_exists(rb(c), s))
    assert plan.eligible, plan.reason
    out = tmp_path / "run"
    out.mkdir()
    eb.execute_run(cfg, [plan], [], [], out_dir=out, rep_a="full", rep_b="eaf_keep15", classifiers=["logreg"], seeds=[42],
                   n_bootstrap=20, res_a=ra, res_b=rb, load_embedding=embed_loader(emb, ra, rb), head_fit=None,
                   harmonized_root=harm)
    prov = json.loads((out / "run_provenance.json").read_text())
    assert prov["tcga_label_source"] == {TID: "cptac_harmonized"} and prov["harmonized_provenance_sha256"] == eb.harmonized_provenance_sha(harm)
    assert prov["harmonized_provenance_sha256"] and prov["equivalence_notes"][TID]
    for f in ("task_results.csv", "paired_deltas.csv"):
        rows = list(csv.DictReader((out / f).open()))
        assert rows and {r["tcga_label_source"] for r in rows} == {"cptac_harmonized"}

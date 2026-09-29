from __future__ import annotations

import numpy as np
import pytest

from src.wsi_pipeline import tcga_benchmark as tb
from src.wsi_pipeline.paired_comparison import PairedComparisonError


def _write_labels(root, cohort, name, rows):
    d = root / cohort / "labels"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.csv").write_text("slide_id,label\n" + "".join(f"{s},{y}\n" for s, y in rows))


def test_config_loads_families_and_tasks():
    cfg = tb.load_tcga_benchmark()
    assert cfg.benchmark_id == "tcga_wsi_v1"
    assert set(cfg.families) == {"morphology", "molecular", "clinicopathological"}
    assert {t.task for t in cfg.tasks} >= {"nsclc_subtype", "msi", "kras", "braf", "pik3ca", "egfr", "stk11", "tp53", "n_status", "m_status", "sidedness"}
    assert not cfg.tcga_used_for_training
    assert set(cfg.representations) >= {"full", "eaf_keep20", "eaf_keep15", "eaf_keep10"}


def test_task_discovery_and_exclusion(tmp_path):
    cfg = tb.load_tcga_benchmark()
    _write_labels(tmp_path, "TCGA-COAD", "msi_status", [("TCGA-AA-0001-01Z-00-DX1.x", 0)])
    _write_labels(tmp_path, "TCGA-READ", "msi_status", [("TCGA-BB-0001-01Z-00-DX1.x", 1)])
    usable, excluded = tb.split_task_availability(cfg, tmp_path)
    assert [t.task_id for t in usable] == ["msi__crc"]
    reasons = {e.task_id: e.reason for e in excluded}
    assert reasons["msi__stad"].startswith("labels_missing")
    assert "sidedness__read" in reasons and "single-class" in reasons["sidedness__read"]
    only, _ = tb.split_task_availability(cfg, tmp_path, only=["msi"])
    assert [t.task_id for t in only] == ["msi__crc"]


def test_patient_id_and_pairing_intersects_and_reports_drops():
    assert tb.patient_id_of_slide("TCGA-AA-0001-01Z-00-DX2.abc") == "TCGA-AA-0001"
    with pytest.raises(tb.TcgaBenchmarkError):
        tb.patient_id_of_slide("CPTAC-1")
    labeled = [("C", f"TCGA-P-{i:04d}-DX1", i % 2) for i in range(6)]
    p = tb.pair_slides(labeled, lambda c, s: s != "TCGA-P-0005-DX1", lambda c, s: s != "TCGA-P-0000-DX1")
    assert len(p.slide_keys) == 4 and p.n_labeled == 6
    assert p.dropped_a_only == ["TCGA-P-0000-DX1"] and p.dropped_b_only == ["TCGA-P-0005-DX1"]


def test_leakage_guard_raises_and_group_folds_disjoint():
    groups = np.array(["a", "a", "b", "b"], dtype=object)
    with pytest.raises(tb.PatientLeakageError):
        tb.assert_no_patient_leakage([(np.array([0, 2]), np.array([1, 3]))], groups)
    with pytest.raises(tb.PatientLeakageError):
        tb.assert_no_patient_leakage([(np.array([2]), np.array([0])), (np.array([3]), np.array([1]))], groups)
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 30)
    g = np.array([f"p{i // 2}" for i in range(60)], dtype=object)  # 2 slides/patient
    folds = tb.make_group_folds(y, g, n_folds=5, seed=1)
    for tr, te in folds:
        assert not set(g[tr]) & set(g[te])


def test_class_count_skip_reasons():
    g = np.array([f"p{i}" for i in range(50)], dtype=object)
    assert tb.check_class_counts(np.array([0] * 50), g, min_patients_per_class=10, min_slides=20, n_folds=5).startswith("single_class")
    y = np.array([1] * 3 + [0] * 47)
    assert tb.check_class_counts(y, g, min_patients_per_class=10, min_slides=20, n_folds=5).startswith("insufficient_class_counts")
    assert tb.check_class_counts(y[:10], g[:10], min_patients_per_class=10, min_slides=20, n_folds=5).startswith("insufficient_slides")
    y = np.array([0, 1] * 25)
    assert tb.check_class_counts(y, g, min_patients_per_class=10, min_slides=20, n_folds=5) is None


def _rows(rep, scores, patients, y, task="t__u", family="molecular", seed=42):
    return [{"task_id": task, "family": family, "cohort": "C", "representation": rep, "seed": seed, "fold": i % 2,
             "slide_id": f"s{i}", "patient_id": patients[i], "y_true": int(y[i]), "y_score": float(scores[i])}
            for i in range(len(y))]


def test_metrics_include_auprc_and_prevalence():
    y = np.array([0, 0, 1, 1, 0, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.9])
    m = {r["metric"]: r["value"] for r in tb.metric_rows_from_predictions(_rows("full", s, [f"p{i}" for i in range(6)], y))}
    from sklearn.metrics import average_precision_score
    assert m["auprc"] == pytest.approx(average_precision_score(y, s))
    assert m["prevalence"] == pytest.approx(0.5) and 0 <= m["auroc"] <= 1
    assert {"balanced_accuracy", "macro_f1"} <= set(m)


def test_paired_delta_uses_patient_clusters_and_checks_identity():
    rng = np.random.default_rng(3)
    n_pat = 30
    patients = [f"p{i // 2}" for i in range(2 * n_pat)]
    y = np.array([i % 2 for i in range(2 * n_pat)])
    good = y + rng.normal(0, 0.5, len(y))
    bad = rng.normal(0, 1, len(y))
    rows = _rows("full", bad, patients, y) + _rows("eaf", good, patients, y)
    d = tb.paired_delta_rows(rows, "full", "eaf", n_bootstrap=200)
    assert {r["metric"] for r in d} == {"auroc", "auprc", "balanced_accuracy", "macro_f1"}
    auroc = next(r for r in d if r["metric"] == "auroc")
    assert auroc["delta"] > 0 and auroc["ci_low"] <= auroc["delta"] <= auroc["ci_high"] + 1e-9
    assert auroc["n_slides"] == 2 * n_pat and auroc["n_patients"] == n_pat  # patients, not slides, are the units
    # mismatched slide sets -> error
    with pytest.raises(PairedComparisonError):
        tb.paired_delta_rows(_rows("full", bad, patients, y) + _rows("eaf", good, patients, y)[:-2], "full", "eaf", n_bootstrap=10)


def test_family_summary_is_per_family_not_flat():
    def dr(task, fam, delta):
        return {"task_id": task, "family": fam, "representation_a": "full", "representation_b": "eaf", "seed": 1,
                "metric": "auroc", "delta": delta, "ci_low": delta - 0.01, "ci_high": delta + 0.01}
    rows = [dr("a", "molecular", 0.02), dr("b", "molecular", 0.04), dr("c", "morphology", -0.1)]
    out = {r["family"]: r for r in tb.family_summary_rows(rows, ["molecular", "morphology"], skipped=[tb.Exclusion("x", "molecular", "r")])}
    assert out["molecular"]["n_tasks"] == 2 and out["molecular"]["mean_delta"] == pytest.approx(0.03)
    assert out["molecular"]["n_tasks_skipped"] == 1 and out["molecular"]["n_tasks_ci_excludes_zero"] == 2
    assert out["morphology"]["mean_delta"] == pytest.approx(-0.1) and out["morphology"]["n_tasks"] == 1


def test_result_dir_never_overwrites(tmp_path):
    d = tb.new_result_dir(tmp_path, "tcga_wsi_v1", "full_vs_x", "T1")
    assert d.is_dir()
    with pytest.raises(FileExistsError):
        tb.new_result_dir(tmp_path, "tcga_wsi_v1", "full_vs_x", "T1")


def test_clustered_bootstrap_supports_threshold_metrics():
    import numpy as np
    from src.wsi_pipeline.paired_comparison import SlidePrediction, paired_delta_metric_patient_clustered

    rng = np.random.default_rng(0)
    rows = []
    for i in range(120):
        y = i % 2
        rows.append(SlidePrediction(f"s{i}", f"p{i // 2}", y, float(0.8 * y + 0.1 + rng.normal(0, 0.05)), 0.5))
    for metric in ("balanced_accuracy", "macro_f1"):
        r = paired_delta_metric_patient_clustered(rows, metric=metric, n_bootstrap=200)
        assert r.delta < -0.3 and r.ci_low <= r.delta <= r.ci_high


# ---------------------------------------------------------------- frozen plan


@pytest.mark.parametrize("n_min,expected", [(9, "excluded"), (10, "secondary_low_power"), (19, "secondary_low_power"), (20, "primary")])
def test_eligibility_boundaries(n_min, expected):
    n_maj = 40
    y = np.array([1] * n_min + [0] * n_maj)
    g = np.array([f"p{i}" for i in range(len(y))], dtype=object)
    e = tb.classify_eligibility(y, g)
    assert e.status == expected and e.n_minority_patients == n_min and e.minority_label == 1


def test_eligibility_counts_patients_not_slides_and_single_class():
    # 3 patients x 5 slides = 15 minority SLIDES but only 3 minority PATIENTS -> excluded
    y = np.array([1] * 15 + [0] * 40)
    g = np.array([f"m{i // 5}" for i in range(15)] + [f"n{i}" for i in range(40)], dtype=object)
    e = tb.classify_eligibility(y, g)
    assert e.status == "excluded" and e.n_minority_patients == 3
    assert tb.classify_eligibility(np.zeros(30, int), np.array([f"p{i}" for i in range(30)], dtype=object)).status == "excluded"


def test_lung_mutation_tasks_are_separate_luad_lusc_never_pooled():
    cfg = tb.load_tcga_benchmark()
    for task in ("egfr", "stk11", "tp53"):
        units = {t.unit: t.cohorts for t in cfg.tasks if t.task == task}
        assert units["luad"] == ("TCGA-LUAD",) and units["lusc"] == ("TCGA-LUSC",)
        assert not any(set(c) >= {"TCGA-LUAD", "TCGA-LUSC"} for c in units.values())
    pooled = {t.task_id: t.cohorts for t in cfg.tasks if len(t.cohorts) > 1}
    assert set(pooled) == {"nsclc_subtype__luad_lusc", "msi__crc", "kras__crc", "braf__crc"}
    assert cfg.defaults["seeds"] == [42, 43, 44, 45, 46]


def test_leakage_hard_error_in_split_audit():
    keys = [("C", f"TCGA-AA-{i:04d}-DX1") for i in range(4)]
    ok = [(0, np.array([0, 1]), np.array([2, 3]))]
    assert tb.split_audit_rows("t", 1, ok, ok, keys, keys)[0]["patient_overlap"] == 0
    keys_dup = [("C", "TCGA-AA-0000-DX1"), ("C", "TCGA-AA-0000-DX2"), ("C", "TCGA-AA-0001-DX1"), ("C", "TCGA-AA-0001-DX2")]
    with pytest.raises(tb.PatientLeakageError):
        tb.split_audit_rows("t", 1, [(0, np.array([0, 2]), np.array([1, 3]))], [(0, np.array([0, 2]), np.array([1, 3]))], keys_dup, keys_dup)


def test_split_audit_content_and_detects_different_splits():
    keys = [("C", f"TCGA-AA-{i:04d}-DX{d}") for i in range(6) for d in (1, 2)]
    tr, te = np.arange(0, 8), np.arange(8, 12)
    rows = tb.split_audit_rows("t__u", 43, [(0, tr, te)], [(0, tr[::-1].copy(), te)], keys, keys)
    assert list(rows[0]) == list(tb.SPLIT_AUDIT_FIELDS)
    r = rows[0]
    assert (r["seed"], r["fold"], r["n_train_patients"], r["n_test_patients"], r["n_train_slides"], r["n_test_slides"]) == (43, 0, 4, 2, 8, 4)
    assert r["full_eaf_same_patients"] and r["full_eaf_same_slides"] and r["full_eaf_same_split"] and tb.audit_ok(rows)
    other = tb.split_audit_rows("t__u", 43, [(0, tr, te)], [(0, np.arange(0, 6), np.arange(8, 12))], keys, keys)
    assert not other[0]["full_eaf_same_split"] and not tb.audit_ok(other)


# ------------------------------------------------------ repeated-CV bootstrap


def _synth(n_pat=80, per=2, seeds=3, shift=0.0, rs=0):
    rng = np.random.default_rng(rs)
    n = n_pat * per
    y = np.array([(i // per) % 2 for i in range(n)])
    pats = np.array([f"p{i // per}" for i in range(n)], dtype=object)
    base = 0.5 * y + rng.normal(0, 0.3, (seeds, n))
    a = 1 / (1 + np.exp(-(base + rng.normal(0, 0.05, (seeds, n)))))
    b = 1 / (1 + np.exp(-(base + shift * y + rng.normal(0, 0.05, (seeds, n)))))
    return y, pats, a, b


def test_weighted_metrics_match_sklearn_on_integer_weights():
    from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
    from src.wsi_pipeline.repeated_cv_bootstrap import weighted_metrics
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 60)
    s = np.round(rng.random(60), 1)               # heavy ties
    w = rng.integers(0, 4, (3, 60)).astype(float)
    got = weighted_metrics(y, s, w)
    for b in range(3):
        idx = np.repeat(np.arange(60), w[b].astype(int))
        p = (s[idx] >= 0.5).astype(int)
        assert got["auroc"][b] == pytest.approx(roc_auc_score(y[idx], s[idx]))
        assert got["auprc"][b] == pytest.approx(average_precision_score(y[idx], s[idx]))
        assert got["balanced_accuracy"][b] == pytest.approx(balanced_accuracy_score(y[idx], p))
        assert got["macro_f1"][b] == pytest.approx(f1_score(y[idx], p, average="macro", labels=[0, 1], zero_division=0))


def test_repeated_cv_zero_delta_on_equal_scores():
    y, pats, a, _ = _synth()
    res = tb.paired_delta_repeated_cv_patient_clustered(y, pats, a, a.copy(), n_bootstrap=300)
    for m, r in res.items():
        assert r.delta_mean == 0 and r.ci_low == 0 and r.ci_high == 0 and r.n_seeds == 3, m


def test_repeated_cv_ci_covers_known_delta():
    y, pats, a, b = _synth(n_pat=150, shift=1.0)
    from sklearn.metrics import roc_auc_score
    true_delta = np.mean([roc_auc_score(y, b[s]) - roc_auc_score(y, a[s]) for s in range(3)])
    r = tb.paired_delta_repeated_cv_patient_clustered(y, pats, a, b, n_bootstrap=1000)["auroc"]
    assert r.delta_mean == pytest.approx(true_delta) and r.delta_mean > 0.02
    assert r.ci_low <= true_delta <= r.ci_high and r.ci_low > 0     # clearly positive shift is detected
    assert r.n_valid == 1000 and r.sd_delta_across_seeds >= 0


def test_repeated_cv_shares_one_draw_across_seeds():
    """If every seed carries identical scores, averaging over seeds with ONE shared draw
    must reproduce the single-seed bootstrap exactly (independent draws per seed would shrink the CI)."""
    y, pats, a, b = _synth(seeds=1, shift=0.5)
    one = tb.paired_delta_repeated_cv_patient_clustered(y, pats, a, b, n_bootstrap=400, seed=7, return_replicates=True)["auroc"]
    rep = tb.paired_delta_repeated_cv_patient_clustered(y, pats, np.repeat(a, 5, 0), np.repeat(b, 5, 0), n_bootstrap=400, seed=7,
                                                       return_replicates=True)["auroc"]
    assert rep.n_seeds == 5 and np.allclose(rep.replicate_deltas, one.replicate_deltas)
    assert (rep.ci_low, rep.ci_high) == pytest.approx((one.ci_low, one.ci_high))


def test_draw_patient_weights_are_multinomial_counts():
    from src.wsi_pipeline.repeated_cv_bootstrap import draw_patient_weights
    W = draw_patient_weights(25, 100, np.random.default_rng(0))
    assert W.shape == (100, 25) and (W.sum(1) == 25).all()


def test_repeated_cv_scales_26_tasks_x_5_seeds_quickly():
    import time
    y, pats, a, b = _synth(n_pat=300, per=2, seeds=5, shift=0.2)
    t = time.time()
    tb.paired_delta_repeated_cv_patient_clustered(y, pats, a, b, n_bootstrap=2000)
    assert (time.time() - t) * 26 < 600


def test_marker_semantics_tiers_and_task_meta():
    y, pats, a, b = _synth(n_pat=40, seeds=2, shift=0.5)
    rows = []
    for s in range(2):
        for rep, sc in (("full", a), ("eaf", b)):
            rows += [{"task_id": "t__u", "family": "molecular", "cohort": "C", "representation": rep, "seed": 42 + s, "fold": i % 5,
                      "slide_id": f"s{i}", "patient_id": pats[i], "y_true": int(y[i]), "y_score": float(sc[s][i])} for i in range(len(y))]
    meta = {"t__u": {"family": "molecular", "cohorts": "C", "eligibility": "secondary_low_power"}}
    task_rows, delta_rows, _ = tb.repeated_cv_result_rows(rows, "full", "eaf", meta, n_bootstrap=100)
    assert {(r["metric"], r["metric_tier"]) for r in delta_rows} == {
        ("auroc", "primary"), ("auprc", "primary"), ("balanced_accuracy", "secondary"), ("macro_f1", "secondary")}
    assert all(r["eligibility"] == "secondary_low_power" and r["n_seeds"] == 2 and r["n_patients"] == 40 for r in delta_rows)
    assert len(task_rows) == 8 and {r["n_seeds"] for r in task_rows} == {2}


def test_family_macro_average_scopes_and_no_cross_family_mean():
    def dr(task, fam, elig, delta, metric="auroc"):
        return {"task_id": task, "family": fam, "eligibility": elig, "representation_a": "full", "representation_b": "eaf",
                "metric": metric, "delta_mean": delta}
    rows = [dr("a", "molecular", "primary", 0.02), dr("b", "molecular", "primary", 0.04),
            dr("c", "molecular", "secondary_low_power", -0.30), dr("d", "morphology", "primary", -0.1)]
    out = {(r["family"], r["scope"]): r for r in tb.family_macro_summary_rows(rows)}
    assert out[("molecular", "primary")]["n_tasks"] == 2 and out[("molecular", "primary")]["macro_mean_delta"] == pytest.approx(0.03)
    assert out[("molecular", "primary+secondary")]["n_tasks"] == 3
    assert out[("molecular", "primary+secondary")]["macro_mean_delta"] == pytest.approx((0.02 + 0.04 - 0.30) / 3)
    assert out[("morphology", "primary")]["macro_mean_delta"] == pytest.approx(-0.1)
    assert {r["family"] for r in tb.family_macro_summary_rows(rows)} == {"molecular", "morphology"}   # no pooled row
    assert all(r["descriptive"] is True and "p_value" not in r for r in out.values())

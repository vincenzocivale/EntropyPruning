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

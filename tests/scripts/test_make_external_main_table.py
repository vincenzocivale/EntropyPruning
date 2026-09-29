import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "evaluation"))

import make_external_main_table as mt  # noqa: E402

OK = ("RUN_COMPLETE.json", {"status": "complete", "audit_ok": True})
NAME = "20260101T000000Z__full_vs_eaf_keep15"


def _run(root, name=NAME, marker=OK, audit_pass=True):
    d = root / name
    d.mkdir(parents=True)
    if marker:
        (d / marker[0]).write_text(json.dumps(marker[1]))
    tasks, paired = [], []
    for clf, shift in (("mlp", 0.02), ("logreg", -0.05)):
        for tid in ("brca_er", "lusc_x"):
            for metric, tier, a in (("auroc", "primary", .8), ("auprc", "primary", .5),
                                    ("balanced_accuracy", "secondary", .7)):
                b = a + shift
                tasks.append(dict(task_id=tid, train_cohorts="TCGA-BRCA", test_cohort="CPTAC-BRCA",
                                  classifier=clf, representation="full", metric=metric,
                                  metric_tier=tier, mean_over_seeds=a, n_train_patients=300,
                                  n_test_patients=100, n_test_slides=110,
                                  train_prevalence=.3, test_prevalence=.25))
                paired.append(dict(task_id=tid, train_cohorts="TCGA-BRCA", test_cohort="CPTAC-BRCA",
                                   classifier=clf, representation_a="full", representation_b="eaf",
                                   metric=metric, metric_tier=tier, mean_a=a, mean_b=b,
                                   delta_mean=shift, sd_delta_across_seeds=.01,
                                   ci_low=shift - .02, ci_high=shift + .02, n_seeds=5,
                                   n_test_patients=100, n_test_slides=110, n_bootstrap=1000))
    pd.DataFrame(tasks).to_csv(d / "task_results.csv", index=False)
    pd.DataFrame(paired).to_csv(d / "paired_deltas.csv", index=False)
    pd.DataFrame([dict(task_id="cptac_z_task", reason="too few_positives & 5% cases")]
                 ).to_csv(d / "exclusions.csv", index=False)
    pd.DataFrame([dict(task_id="brca_er", classifier="mlp", seed=0, fold=0,
                       check="no_patient_overlap", passed=audit_pass, detail="")]
                 ).to_csv(d / "external_split_audit.csv", index=False)
    pd.DataFrame([
        dict(scope="per_task_equal", classifier="mlp", metric="auroc", mean_a=.8, mean_b=.82,
             delta_mean=.02),
        dict(scope="per_biological_group", classifier="mlp", metric="auroc", mean_a=.8,
             mean_b=.82, delta_mean=.02),
    ]).to_csv(d / "macro_summary.csv", index=False)
    return d


def test_refuses_incomplete_aborted_audit_false(tmp_path):
    for i, marker in enumerate([None, ("RUN_ABORTED.json", {"reason": "x"}),
                                ("RUN_COMPLETE.json", {"status": "complete", "audit_ok": False})]):
        d = _run(tmp_path, f"2026010{i + 1}T000000Z__full_vs_eaf_k", marker)
        assert mt.main(["--run-dir", str(d)]) == 2
        assert not (d / "main_table.csv").exists()
    assert mt.main(["--latest", "--root", str(tmp_path)]) == 2


def test_refuses_failed_audit_rows(tmp_path):
    d = _run(tmp_path, audit_pass=False)
    assert mt.main(["--run-dir", str(d)]) == 2
    assert mt.main(["--latest", "--root", str(tmp_path)]) == 2
    assert not (d / "main_table.csv").exists()


def test_primary_is_mlp_and_logreg_separate(tmp_path):
    d = _run(tmp_path)
    assert mt.main(["--latest", "--root", str(tmp_path)]) == 0
    t = pd.read_csv(d / "main_table.csv", dtype=str, keep_default_na=False)
    assert list(t.columns) == mt.COLUMNS
    row = t[t["Task"] == "brca_er"].iloc[0]
    assert row["EAF AUROC"] == "0.820" and row["ΔAUROC [95% CI]"].startswith("+0.020")
    assert row["TCGA train N"] == "300" and row["CPTAC test N"] == "100"
    assert row["CPTAC prevalence"] == "25.0%"
    lr = pd.read_csv(d / "main_table_logreg.csv", dtype=str, keep_default_na=False)
    assert lr[lr["Task"] == "brca_er"].iloc[0]["EAF AUROC"] == "0.750"
    sec = pd.read_csv(d / "main_table_secondary.csv")
    assert set(sec["metric"]) == {"balanced_accuracy"}


def test_macro_footnote_and_exclusions_and_tex_escape(tmp_path):
    d = _run(tmp_path)
    assert mt.main(["--run-dir", str(d)]) == 0
    md = (d / "main_table.md").read_text()
    assert "per-task-equal" in md and "per-biological-group" in md
    assert "not silently upweighted" in md and "no p-values" in md
    assert "cptac_z_task (too few_positives & 5% cases)" in md
    tex = (d / "main_table.tex").read_text()
    assert r"cptac\_z\_task (too few\_positives \& 5\% cases)" in tex
    assert r"brca\_er" in tex and r"$\Delta$AUROC" in tex
    assert "per_task_equal" not in tex.replace(r"per\_task\_equal", "")
    t = pd.read_csv(d / "main_table.csv", dtype=str, keep_default_na=False)
    assert t["Task"].str.contains("macro").sum() == 2


def test_macro_summary_with_joint_bootstrap_columns(tmp_path):
    d = _run(tmp_path)
    ms = pd.read_csv(d / "macro_summary.csv")
    ms["ci_low"], ms["ci_high"] = .0, .04
    ms["ci_method"] = "joint_cohort_patient_bootstrap"
    ms["n_bootstrap_valid"], ms["n_bootstrap_dropped"], ms["bootstrap_joint_ok"] = 2000, 0, True
    ms.to_csv(d / "macro_summary.csv", index=False)
    assert mt.main(["--run-dir", str(d)]) == 0
    t = pd.read_csv(d / "main_table.csv", dtype=str, keep_default_na=False)
    m = t[t["Task"].str.contains("macro")]
    assert len(m) == 2 and m["ΔAUROC [95% CI]"].str.contains(r"\[\+0.000, \+0.040\]").all()

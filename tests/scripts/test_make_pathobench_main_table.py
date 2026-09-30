import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "evaluation"))

import make_pathobench_main_table as mp  # noqa: E402

NAME = "20260901T000000Z__full_vs_eaf_keep15"
OK = {"status": "complete", "audit_ok": True, "patient_pairing_ok": True,
      "official_split_ok": True, "metrics_validated": True}


def _fixture(root, marker=OK, name=NAME, aborted=False):
    d = root / name
    d.mkdir(parents=True)
    if aborted:
        (d / "RUN_ABORTED.json").write_text(json.dumps({"reason": "x"}))
    elif marker is not None:
        (d / "RUN_COMPLETE.json").write_text(json.dumps(marker))
    rows = []
    specs = [("ds_a", "tumor_vs_normal", "morphology", "binary", "primary"),
             ("ds_a", "grade_low", "morphology", "binary", "secondary_low_power"),
             ("ds_b", "subtype_5", "molecular", "multiclass", "primary"),
             ("ds_b", "TP53_mut", "molecular", "binary", "primary"),
             ("ds_c", "recurrence", "progression_outcome", "binary", "primary"),
             ("ds_d", "OS", "survival", "survival", "primary"),
             ("ds_d", "PFS", "survival", "survival", "secondary_low_power")]
    metrics = {"binary": [("auroc", .7, .74), ("auprc", .5, .55), ("balanced_accuracy", .6, .62),
                          ("macro_f1", .55, .57)],
               "multiclass": [("macro_auroc", .8, .82), ("balanced_accuracy", .5, .52), ("macro_f1", .4, .45)],
               "survival": [("uno_c", .6, .64), ("harrell_c", .61, .63), ("ibs", .2, .18)]}
    for ds, t, fam, tt, el in specs:
        for m, a, b in metrics[tt]:
            rows.append(dict(dataset=ds, task=t, family=fam, task_type=tt, eligibility=el, metric=m,
                             metric_tier="primary", mean_full=a, mean_eaf=b, delta=b - a,
                             delta_direction="positive", delta_favours_eaf=True, ci_low=b - a - .02,
                             ci_high=b - a + .03, n_test_cases=120, n_bootstrap_valid=1000,
                             n_bootstrap_invalid=0, invalid_reasons=""))
    pd.DataFrame(rows).to_csv(d / "paired_deltas.csv", index=False)
    pd.DataFrame([dict(dataset=ds, task=t, family=f, task_type=tt, eligibility=el, representation="full",
                       metric="auroc", metric_tier="primary", value_pooled=.7, mean_over_folds=.7,
                       sd_over_folds=.01, n_folds=5, n_test_cases=120, n_test_samples=120,
                       class_or_event_counts="60/60")
                  for ds, t, f, tt, el in specs]).to_csv(d / "task_results.csv", index=False)
    pd.DataFrame([dict(family=f, metric="auroc", n_tasks_primary=2, n_tasks_secondary=0,
                       n_tasks_excluded=0, macro_delta_primary=.04) for f in mp.FAMILIES]
                 ).to_csv(d / "family_summary.csv", index=False)
    pd.DataFrame([dict(dataset="ds_x", task="rare_y", reason="too few_events & 5%", detail="")]
                 ).to_csv(d / "exclusions.csv", index=False)
    return d


@pytest.mark.parametrize("marker,aborted", [
    (None, False), ({"status": "running", "audit_ok": True}, False), (None, True),
    ({**OK, "audit_ok": False}, False), ({**OK, "patient_pairing_ok": False}, False),
    ({**OK, "official_split_ok": False}, False)])
def test_refuses_invalid_runs(tmp_path, marker, aborted):
    d = _fixture(tmp_path, marker=marker, aborted=aborted)
    assert mp.main(["--run-dir", str(d)]) == 2
    assert not (d / "main_table.csv").exists()


def test_warns_when_metrics_not_validated(tmp_path, capsys):
    d = _fixture(tmp_path, marker={**OK, "metrics_validated": False})
    assert mp.main(["--run-dir", str(d)]) == 0
    assert "WARNING: metrics_validated" in capsys.readouterr().err
    assert "metrics_validated=False" in (d / "main_table.md").read_text()


def test_latest(tmp_path):
    _fixture(tmp_path)
    assert mp.main(["--latest", "--root", str(tmp_path)]) == 0


def test_family_grouping_no_flat_macro(tmp_path):
    d = _fixture(tmp_path)
    assert mp.main(["--run-dir", str(d)]) == 0
    df = pd.read_csv(d / "main_table.csv", dtype=str).fillna("")
    macro = df[df["Task"].str.contains("macro-average")]
    assert sorted(macro["Family"]) == sorted(mp.FAMILIES)  # one per family, none global
    assert not (df["Family"] == "").any()
    # families contiguous & ordered
    order = [f for i, f in enumerate(df["Family"]) if i == 0 or f != df["Family"].iloc[i - 1]]
    assert order == list(mp.FAMILIES)
    md = (d / "main_table.md").read_text()
    assert "not exchangeable" in md and "no p-values" in md
    # morphology macro over PRIMARY only: dagger task (.04 too) excluded, n=1
    m = macro[macro["Family"] == "morphology"].iloc[0]
    assert "n=1" in m["Task"]


def test_dagger_ibs_multiclass_and_survival_block(tmp_path):
    d = _fixture(tmp_path)
    mp.main(["--run-dir", str(d)])
    md = (d / "main_table.md").read_text()
    assert f"grade_low{mp.DAGGER}" in md and f"PFS{mp.DAGGER}" in md
    assert "lower is better; a negative Δ IBS favours EAF" in md
    assert "### Survival family" in md
    df = pd.read_csv(d / "main_table.csv", dtype=str).fillna("")
    mc = df[df["Task"] == "subtype_5"].iloc[0]
    assert mc["Type"] == "multiclass*" and mc["Full AUROC"].endswith("*") and mc["Full AUPRC"] == "—"
    assert "multiclass task" in md
    sv = df[df["Task"] == "OS"].iloc[0]
    assert sv["Full Uno C"] == "0.600" and sv["Full IBS"] == "0.200"
    assert sv["ΔUno C [95% CI]"].startswith("+0.040 [")
    assert sv["Class/event counts"] == "60/60"


def test_secondary_family_summary_and_exclusions(tmp_path):
    d = _fixture(tmp_path)
    mp.main(["--run-dir", str(d)])
    sec = pd.read_csv(d / "main_table_secondary.csv")
    assert "Full bal. acc." in sec and "Δmacro-F1 [95% CI]" in sec and len(sec) == 5
    assert (d / "main_table_family_summary.md").exists()
    md = (d / "main_table.md").read_text()
    assert "Excluded: ds_x/rare_y (too few_events & 5%)." in md
    for k in mp.ALL_FLAGS:
        assert f"{k}=True" in md


def test_latex_escape(tmp_path):
    d = _fixture(tmp_path)
    mp.main(["--run-dir", str(d)])
    tex = (d / "main_table.tex").read_text()
    assert r"too few\_events \& 5\%" in tex
    assert r"$\dagger$" in tex and r"$\Delta$" in tex
    assert "_events" not in tex.replace(r"\_", "")


def test_figures_headless(tmp_path):
    d = _fixture(tmp_path)
    assert mp.main(["--run-dir", str(d)]) == 0
    for stem in ("forest_delta_headline", "scatter_full_vs_eaf", "family_summary", "performance_retention"):
        assert (d / "figures" / f"{stem}.pdf").stat().st_size > 0
        assert (d / "figures" / f"{stem}.png").stat().st_size > 0


def test_evaluator_naming_is_normalised(tmp_path):
    """The evaluator writes task_type='multiclass_classification' and metric='macro_auroc_ovr'."""
    import pandas as pd
    import make_pathobench_main_table as mp

    d = tmp_path / "run"
    d.mkdir()
    pd.DataFrame([
        dict(dataset="bracs", task="coarse", family="morphology", task_type="multiclass_classification",
             eligibility="primary", metric="macro_auroc_ovr", metric_tier="primary", mean_full=.8, mean_eaf=.79,
             delta=-.01, ci_low=-.03, ci_high=.01),
        dict(dataset="x", task="y", family="molecular", task_type="binary_classification",
             eligibility="primary", metric="auroc", metric_tier="primary", mean_full=.7, mean_eaf=.7,
             delta=0, ci_low=-.02, ci_high=.02),
    ]).to_csv(d / "paired_deltas.csv", index=False)
    p = mp.load_paired(d)
    assert set(p["task_type"]) == {"multiclass", "binary"}
    assert "macro_auroc" in set(p["metric"]) and "macro_auroc_ovr" not in set(p["metric"])

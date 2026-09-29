import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "evaluation"))

from src.wsi_pipeline import tcga_run_registry as reg  # noqa: E402
import make_tcga_main_table as mt  # noqa: E402


def _run(root, name, marker=None, files=False):
    d = root / name
    d.mkdir(parents=True)
    if marker:
        (d / marker[0]).write_text(json.dumps(marker[1]))
    if files:
        (d / "run_provenance.json").write_text("{}")
    return d


def _paired(d):
    rows = []
    for tid, fam, coh, el in [("t1", "morph", "brca", "primary"), ("t2", "morph", "lusc", "primary"),
                              ("t3", "morph", "kirc", "secondary_low_power"),
                              ("t4", "mol", "brca", "primary")]:
        for metric, tier, a, b in [("auroc", "primary", .8, .82), ("auprc", "primary", .5, .55),
                                   ("balanced_accuracy", "secondary", .7, .71)]:
            rows.append(dict(task_id=tid, family=fam, cohorts=coh, eligibility=el,
                             representation_a="full", representation_b="eaf", metric=metric,
                             metric_tier=tier, mean_a=a, mean_b=b, delta_mean=b - a,
                             sd_delta_across_seeds=.01, ci_low=b - a - .02, ci_high=b - a + .02,
                             n_seeds=3, n_patients=100, n_slides=120, n_bootstrap=1000))
    pd.DataFrame(rows).to_csv(d / "paired_deltas.csv", index=False)
    pd.DataFrame([dict(task_id=t, prevalence=.25) for t in ["t1", "t2", "t3", "t4"]]
                 ).to_csv(d / "task_results.csv", index=False)
    pd.DataFrame([dict(task_id="t9", reason="too few positives")]).to_csv(d / "exclusions.csv", index=False)


OK = ("RUN_COMPLETE.json", {"status": "complete", "audit_ok": True})


def test_classification_and_latest(tmp_path):
    _run(tmp_path, "20260101T000000Z__full_vs_eaf_a", OK)
    _run(tmp_path, "20260102T000000Z__full_vs_eaf_a", ("RUN_ABORTED.json", {"reason": "x"}))
    _run(tmp_path, "20260103T000000Z__full_vs_eaf_a")  # empty -> incomplete
    _run(tmp_path, "20260104T000000Z__full_vs_eaf_a", ("RUN_COMPLETE.json", {"status": "complete", "audit_ok": False}))
    _run(tmp_path, "20260105T000000Z__full_vs_eaf_a", files=True)
    _run(tmp_path, "20260101T120000Z__full_vs_eaf_b", OK)
    st = {r.name[:8] + r.name[-1]: r.status for r in reg.list_runs(tmp_path)}
    assert st["20260102a"] == "aborted"
    assert st["20260103a"] == "incomplete"
    assert st["20260104a"] == "incomplete"
    assert st["20260105a"] == "legacy_no_marker"
    assert reg.latest_complete_run(tmp_path).name == "20260101T120000Z__full_vs_eaf_b"
    assert reg.latest_complete_run(tmp_path, "eaf_a").name == "20260101T000000Z__full_vs_eaf_a"
    assert reg.latest_complete_run(tmp_path, "nope") is None


def test_audit_false_rejected(tmp_path):
    _run(tmp_path, "20260104T000000Z__full_vs_eaf_a", ("RUN_COMPLETE.json", {"status": "complete", "audit_ok": False}))
    assert reg.latest_complete_run(tmp_path) is None


def test_mark_aborted(tmp_path):
    d = _run(tmp_path, "20260101T000000Z__full_vs_eaf_a")
    (d / "keep.txt").write_text("k")
    reg.mark_aborted(d, "interrupted")
    assert reg.classify_run(d).status == "aborted"
    assert (d / "keep.txt").read_text() == "k"
    c = _run(tmp_path, "20260102T000000Z__full_vs_eaf_a", OK)
    with pytest.raises(RuntimeError):
        reg.mark_aborted(c, "no")
    assert not (c / "RUN_ABORTED.json").exists()


def test_cli_refuses_incomplete(tmp_path):
    d = _run(tmp_path, "20260101T000000Z__full_vs_eaf_a")
    _paired(d)
    assert mt.main(["--run-dir", str(d)]) == 2
    assert not (d / "main_table.csv").exists()


def test_table_layout(tmp_path):
    d = _run(tmp_path, "20260101T000000Z__full_vs_eaf_a", OK)
    _paired(d)
    assert mt.main(["--latest", "--root", str(tmp_path)]) == 0
    t = pd.read_csv(d / "main_table.csv", dtype=str, keep_default_na=False)
    assert list(t.columns) == mt.COLUMNS
    assert any(x.endswith(mt.DAGGER) for x in t["Task"])
    macro = t[t["Task"].str.contains("macro-average")]
    assert sorted(macro["Family"]) == ["mol", "morph"]
    assert len(t) == 4 + 2
    morph = macro[macro["Family"] == "morph"].iloc[0]
    assert "n=2" in morph["Task"]  # dagger task excluded from macro
    md = (d / "main_table.md").read_text()
    assert "t9" in md and "p-values" in md and mt.DAGGER in md
    assert (d / "main_table.tex").exists()
    sec = pd.read_csv(d / "main_table_secondary.csv")
    assert set(sec["metric"]) == {"balanced_accuracy"}

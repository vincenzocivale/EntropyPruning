import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "evaluation"))

import make_hest_main_table as mh  # noqa: E402

NAME = "20260901T000000Z__full_vs_eaf_keep15"
OK = {"status": "complete", "audit_ok": True, "patient_pairing_ok": True,
      "leakage_audit_ok": True, "metrics_validated": True}
METRICS = {"pearson": (.50, .55), "spearman": (.48, .52), "rmse": (1.0, .95),
           "edge_rmse": (.9, .85), "moran_abs_error": (.2, .15), "hotspot_auroc": (.70, .72)}


def _fixture(root, marker=OK, aborted=False, qual=False):
    d = root / NAME
    d.mkdir(parents=True)
    if aborted:
        (d / "RUN_ABORTED.json").write_text(json.dumps({"reason": "x"}))
    elif marker is not None:
        (d / "RUN_COMPLETE.json").write_text(json.dumps(marker))
    rows = []
    for prog, inf in [("HALLMARK_A", "informative"), ("HALLMARK_B", "informative"), ("WEAK_C_x", "weak_signal")]:
        for m, (a, b) in METRICS.items():
            rows.append(dict(program=prog, level="spot", metric=m, metric_tier="primary",
                             mean_full=a, mean_eaf=b, delta_mean=b - a, ci_low=b - a - .02,
                             ci_high=b - a + .03, n_patients=20, n_slides=30, n_spots=5000,
                             informativeness=inf))
    pd.DataFrame(rows).to_csv(d / "paired_deltas.csv", index=False)
    pd.DataFrame([dict(program="WEAK_C_x", informativeness_class="weak_signal",
                       reason="cv_r_low & 5%", full_metric_used="full_train_side_cv_pearson",
                       threshold=0.1)]).to_csv(d / "exclusions_or_weak_signal.csv", index=False)
    if qual:
        pd.DataFrame(dict(slide_id="S1", program="HALLMARK_A", x=[0, 1, 0, 1], y=[0, 0, 1, 1],
                          y_true=[1, 2, 3, 4], pred_full=[1, 2, 2, 4], pred_eaf=[1, 2, 3, 3])
                     ).to_csv(d / "qualitative_examples.csv", index=False)
    return d


@pytest.mark.parametrize("marker,aborted", [
    (None, False), (None, True),
    ({"status": "running", "audit_ok": True, "patient_pairing_ok": True}, False),
    ({**OK, "audit_ok": False}, False),
    ({**OK, "patient_pairing_ok": False}, False)])
def test_refusals(tmp_path, marker, aborted):
    d = _fixture(tmp_path, marker, aborted=aborted)
    assert mh.main(["--run-dir", str(d)]) == 2
    assert not (d / "main_table.csv").exists()


def test_leakage_warning(tmp_path, capsys):
    d = _fixture(tmp_path, {**OK, "leakage_audit_ok": None})
    assert mh.main(["--run-dir", str(d)]) == 0
    assert "LEAKAGE AUDIT NOT CONFIRMED" in capsys.readouterr().err
    assert "leakage_audit_ok=None" in (d / "main_table.md").read_text()


def test_weak_marking_and_macro(tmp_path):
    d = _fixture(tmp_path)
    assert mh.main(["--run-dir", str(d)]) == 0
    df = pd.read_csv(d / "main_table.csv", dtype=str).fillna("")
    assert f"WEAK_C_x{mh.WEAK_MARK}" in list(df["Program"])
    macro = df[df["Program"].str.startswith(mh.MACRO_LABEL)].iloc[0]
    assert "n=2" in macro["Program"] and macro["Δ Pearson [95% CI]"] == "+0.050"
    md = (d / "main_table.md").read_text()
    assert f"*WEAK_C_x{mh.WEAK_MARK}*" in md and "weak Full signal: Δ not interpreted" in md
    assert "WEAK\\_C\\_x" in (d / "main_table.tex").read_text()
    assert r"\textit{WEAK" in (d / "main_table.tex").read_text()
    sp = pd.read_csv(d / "main_table_spatial.csv", dtype=str)
    assert "Δ hotspot AUROC [95% CI]" in sp.columns and "Δ edge RMSE [95% CI]" in sp.columns


def test_footnotes_and_latex(tmp_path):
    d = _fixture(tmp_path)
    mh.main(["--run-dir", str(d)])
    md = (d / "main_table.md").read_text()
    assert "negative Δ RMSE favours EAF" in md and "patient-clustered paired bootstrap" in md
    assert "audit_ok=True" in md and "metrics_validated=True" in md
    assert "Excluded / weak signal: WEAK_C_x" in md
    tex = (d / "main_table.tex").read_text()
    assert r"$\Delta$" in tex and r"$\ddagger$" in tex and r"cv\_r\_low \& 5\%" in tex
    assert mh.tex_escape("a_b&c%d#e$f{g}") == r"a\_b\&c\%d\#e\$f\{g\}"


def test_figures_and_optional_maps(tmp_path):
    d = _fixture(tmp_path)
    mh.main(["--run-dir", str(d)])
    for stem in ["forest_delta_pearson_rmse", "scatter_full_vs_eaf"]:
        for ext in ("pdf", "png"):
            assert (d / "figures" / f"{stem}.{ext}").stat().st_size > 1000
    assert not list((d / "figures").glob("spatial_map_*"))


def test_maps_when_present(tmp_path):
    d = _fixture(tmp_path, qual=True)
    assert mh.main(["--run-dir", str(d)]) == 0
    assert (d / "figures" / "spatial_map_S1__HALLMARK_A.png").exists()


def test_cohorts_and_analyses_are_never_mixed(tmp_path):
    d = _fixture(tmp_path)
    p = pd.read_csv(d / "paired_deltas.csv")
    frames = []
    for cohort, analysis, shift in [("breast", "primary_test_split", 0.0), ("breast", "secondary_patient_cv", 0.1),
                                    ("kidney", "primary_test_split", 0.2)]:
        f = p.copy()
        f["cohort"], f["analysis"] = cohort, analysis
        f["mean_eaf"] = f["mean_eaf"] + shift
        frames.append(f)
    pd.concat(frames).to_csv(d / "paired_deltas.csv", index=False)
    assert mh.main(["--run-dir", str(d)]) == 0
    main = pd.read_csv(d / "main_table.csv")
    assert len(main[main["Program"].astype(str).str.startswith("HALLMARK_A")]) == 1  # one row per program: no mixing
    for sub in ("breast__primary_test_split", "breast__secondary_patient_cv", "kidney__primary_test_split"):
        assert (d / "tables" / sub / "main_table.csv").exists()


def test_refuses_when_primary_subset_missing(tmp_path):
    d = _fixture(tmp_path)
    p = pd.read_csv(d / "paired_deltas.csv")
    p["cohort"], p["analysis"] = "kidney", "primary_test_split"
    p.to_csv(d / "paired_deltas.csv", index=False)
    assert mh.main(["--run-dir", str(d)]) == 2

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "evaluation"))

import make_survival_main_table as ms  # noqa: E402

NAME = "20260901T000000Z__full_vs_eaf_keep15"
OK = {"status": "complete", "audit_ok": True, "patient_pairing_ok": True,
      "survival_metrics_validated": True, "clinical_provenance_ok": True}


def _fixture(root, marker=OK, name=NAME, aborted=False):
    d = root / name
    d.mkdir(parents=True)
    if aborted:
        (d / "RUN_ABORTED.json").write_text(json.dumps({"reason": "x"}))
    elif marker is not None:
        (d / "RUN_COMPLETE.json").write_text(json.dumps(marker))
    rows = []
    specs = [("BRCA", "PFI", "primary"), ("LUAD", "PFI", "primary"), ("KICH", "PFI", "secondary_low_power"),
             ("CRC", "PFI", "primary"), ("BRCA", "OS", "secondary_low_power"), ("LUAD", "OS", "primary"),
             ("BRCA", "DSS", "primary")]
    for c, e, el in specs:
        for metric, a, b in [("uno_c", .60, .64), ("harrell_c", .61, .63), ("ibs", .20, .18)]:
            rows.append(dict(cohort=c, endpoint=e, eligibility=el, metric=metric, metric_tier="primary",
                             mean_full=a, mean_eaf=b, delta_mean=b - a, ci_low=b - a - .02,
                             ci_high=b - a + .03, n_seeds=3, n_patients=100, n_events=30))
    pd.DataFrame(rows).to_csv(d / "paired_deltas.csv", index=False)
    pd.DataFrame([dict(cohort="GBM", endpoint="PFI", reason="too few_events & 5%")]
                 ).to_csv(d / "exclusions.csv", index=False)
    return d


def _run(d, *extra):
    return ms.main(["--run-dir", str(d), *extra])


@pytest.mark.parametrize("marker,aborted", [
    (None, False), (None, True),
    ({"status": "running", "audit_ok": True, "patient_pairing_ok": True}, False),
    ({**OK, "audit_ok": False}, False),
    ({**OK, "patient_pairing_ok": False}, False)])
def test_refusals(tmp_path, marker, aborted):
    d = _fixture(tmp_path, marker, aborted=aborted)
    assert _run(d) == 2
    assert not (d / "main_table.csv").exists()


def test_warns_on_validation_flags(tmp_path, capsys):
    d = _fixture(tmp_path, {**OK, "survival_metrics_validated": False, "clinical_provenance_ok": None})
    assert _run(d) == 0
    err = capsys.readouterr().err
    assert "survival_metrics_validated=False" in err and "clinical_provenance_ok=None" in err
    assert "survival_metrics_validated=False" in (d / "main_table.md").read_text()


def test_layout_and_separation(tmp_path):
    d = _fixture(tmp_path)
    assert _run(d) == 0
    df = pd.read_csv(d / "main_table.csv", dtype=str).fillna("")
    assert list(df.columns) == ms.COLUMNS
    assert set(df["Endpoint"]) == {"PFI", "OS"}          # DSS not in main table
    pfi = pd.read_csv(d / "main_table_PFI.csv", dtype=str).fillna("")
    os_ = pd.read_csv(d / "main_table_OS.csv", dtype=str).fillna("")
    assert set(pfi["Endpoint"]) == {"PFI"} and set(os_["Endpoint"]) == {"OS"}
    assert "DSS" in pd.read_csv(d / "main_table_supplementary.csv")["Endpoint"].values
    sec = pd.read_csv(d / "main_table_secondary.csv", dtype=str)
    assert "Δ IBS [95% CI]" in sec.columns and "Δ Harrell C [95% CI]" in sec.columns
    assert df.loc[0, "Δ Uno C [95% CI]"].startswith("+0.040 [")


def test_dagger_macro_crc(tmp_path):
    d = _fixture(tmp_path)
    _run(d)
    pfi = pd.read_csv(d / "main_table_PFI.csv", dtype=str).fillna("")
    coh = list(pfi["Cohort"])
    assert f"KICH{ms.DAGGER}" in coh and "BRCA" in coh
    macro = pfi[pfi["Cohort"].str.startswith(ms.MACRO_LABEL)]
    assert len(macro) == 1 and "n=2" in macro.iloc[0]["Cohort"]  # BRCA, LUAD only
    assert macro.iloc[0]["Δ Uno C [95% CI]"] == "+0.040"
    # CRC after macro, in its own block
    assert coh.index("CRC") > coh.index(macro.iloc[0]["Cohort"])
    assert any("CRC (COAD+READ) secondary block" in c for c in coh)
    # OS: BRCA is low-power, only LUAD in the macro
    os_ = pd.read_csv(d / "main_table_OS.csv", dtype=str).fillna("")
    assert "n=1" in os_[os_["Cohort"].str.startswith(ms.MACRO_LABEL)].iloc[0]["Cohort"]


def test_no_cross_endpoint_macro(tmp_path):
    d = _fixture(tmp_path)
    _run(d)
    df = pd.read_csv(d / "main_table.csv", dtype=str).fillna("")
    macros = df[df["Cohort"].str.startswith(ms.MACRO_LABEL)]
    assert sorted(macros["Endpoint"]) == ["OS", "PFI"]


def test_footnotes_and_latex(tmp_path):
    d = _fixture(tmp_path)
    _run(d)
    md = (d / "main_table.md").read_text()
    assert "lower is better" in md and "negative Δ IBS favours EAF" in md
    assert "Excluded: GBM/PFI" in md and "descriptive" in md
    tex = (d / "main_table.tex").read_text()
    assert r"$\dagger$" in tex and r"$\Delta$" in tex
    assert r"too few\_events \& 5\%" in tex
    assert "too few_events" not in tex
    assert ms.tex_escape("a_b&c%d#e$f{g}") == r"a\_b\&c\%d\#e\$f\{g\}"


def test_figures(tmp_path):
    d = _fixture(tmp_path)
    _run(d)
    for stem in ["forest_delta_uno_c", "scatter_uno_c_full_vs_eaf", "forest_delta_ibs"]:
        for ext in ("pdf", "png"):
            f = d / "figures" / f"{stem}.{ext}"
            assert f.exists() and f.stat().st_size > 1000

"""CPU-only consistency checks between the docs and the frozen panel/hardening configs (repo files only)."""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PANEL_DOC = REPO / "docs" / "pathobench_panel_v1.md"
EVAL_DOC = REPO / "docs" / "wsi_evaluation.md"
CATALOG = REPO / "docs" / "wsi_dataset_catalog.md"
PANEL_CFG = REPO / "configs" / "registry" / "pathobench_panel.toml"
HARD_CFG = REPO / "configs" / "registry" / "pathobench_hardening.toml"


def _toml(p: Path) -> dict:
    return tomllib.loads(p.read_text(encoding="utf-8"))


def _text(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def test_panel_doc_lists_exactly_config_task_ids() -> None:
    cfg_ids = [t["registry_task_id"] for t in _toml(PANEL_CFG)["tasks"]]
    assert len(cfg_ids) == 13 and len(set(cfg_ids)) == 13
    doc_ids = re.findall(r"`(pathobench_[a-z0-9_]+)`", _text(PANEL_DOC))
    doc_task_ids = {i for i in doc_ids if i.startswith(("pathobench_bracs", "pathobench_mut_het", "pathobench_surgen",
                                                        "pathobench_valentino", "pathobench_ucla"))}
    assert doc_task_ids == set(cfg_ids)


def test_eligibility_thresholds_match_doc() -> None:
    el = _toml(PANEL_CFG)["eligibility"]
    cl, sv = el["classification"], el["survival"]
    doc = _text(PANEL_DOC)
    assert (cl["min_minority_cases_excluded_below"], cl["min_minority_cases_primary"]) == (10, 20)
    assert (sv["min_events_excluded_below"], sv["min_events_primary"]) == (20, 40)
    for key in ("min_minority_cases_excluded_below", "min_minority_cases_primary"):
        assert f"{key} = {cl[key]}" in doc
    for key in ("min_events_excluded_below", "min_events_primary"):
        assert f"{key} = {sv[key]}" in doc


def test_hardening_config_values_quoted_in_doc() -> None:
    cfg = _toml(HARD_CFG)
    assert cfg["heterogeneity"]["narrow_ci_width"] == 0.06
    assert cfg["heterogeneity"]["large_effect"] == 0.10
    assert cfg["retention"]["min_full_above_chance"] == 0.10
    assert cfg["multiplicity"]["alpha"] == 0.05
    doc = _text(PANEL_DOC)
    assert "narrow CI width 0.06" in doc and "large effect 0.10" in doc
    assert "AUROC_Full - 0.5 >= 0.10" in doc
    assert cfg["conclusion"]["string"] in doc
    panel = _toml(PANEL_CFG)["panel"]
    assert panel["panel_id"] == "pathobench_panel_v1"
    assert cfg["hardening"]["source_panel_id"] == panel["panel_id"]
    assert len(cfg["hardening"]["tasks"]) == 6


@pytest.mark.parametrize("path", [EVAL_DOC, CATALOG])
def test_stale_no_cache_phrase_not_asserted_as_current(path: Path) -> None:
    text = _text(path)
    for m in re.finditer(r"no cache at any stage", text, flags=re.I | re.S):
        # only allowed inside an explicitly historical/superseded statement
        ctx = text[max(0, m.start() - 400): m.end() + 600]
        assert "Superseded" in ctx or "superseded" in ctx, f"stale claim in {path.name}"
    assert "none materialized yet" not in text


def test_cache_complete_datasets_documented() -> None:
    cat = _text(CATALOG)
    for needle in ("547/547", "1307 slides in cache", "112/112 Full and EAF", "177/178"):
        assert needle in cat, needle
    assert "export_wsi_eaf_embeddings.py --dataset-key <key> --variant eaf_final --cohorts ''" in cat


def test_valentino_tasks_marked_excluded() -> None:
    doc = _text(PANEL_DOC)
    for tid in ("pathobench_valentino_msi", "pathobench_valentino_molecular_subtype"):
        rows = [ln for ln in doc.splitlines() if ln.startswith("|") and f"`{tid}`" in ln]
        assert rows and all("excluded" in r for r in rows)
    ev = _text(EVAL_DOC)
    assert "remain excluded" in ev and "known registry discrepancy" in ev.lower()


def test_excluded_and_run_task_counts() -> None:
    rows = [ln for ln in _text(PANEL_DOC).splitlines() if ln.startswith("| ") and "`pathobench_" in ln]
    assert len(rows) == 13
    assert sum("| run |" in r for r in rows) == 6
    assert sum("excluded" in r for r in rows) == 7


@pytest.mark.parametrize("path", [PANEL_DOC, EVAL_DOC, CATALOG])
def test_docs_have_no_absolute_home_paths(path: Path) -> None:
    text = _text(path)
    assert ("/data2/" + "home") not in text  # built dynamically: the roots test scans this file too
    assert ("projects/imaging/" + "data") not in text

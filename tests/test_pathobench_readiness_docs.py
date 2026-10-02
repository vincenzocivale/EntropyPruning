"""Repo-only consistency of the tracked readiness snapshot, its README and the frozen end states (CPU, no store)."""
import csv
from collections import Counter
from pathlib import Path

from src.wsi_pipeline import pathobench_readiness as pr

REPO = Path(__file__).resolve().parents[1]
SNAP = REPO / "configs" / "registry" / "pathobench_readiness_v1.csv"
README = REPO / "docs" / "pathobench_readiness.md"


def _rows():
    with open(SNAP, newline="") as fh:
        return list(csv.DictReader(fh))


def test_snapshot_rows_are_valid_and_unique():
    rows = _rows()
    assert rows and list(rows[0].keys()) == list(pr.TASK_COLUMNS)
    for r in rows:
        pr.validate_task_row(r)
    keys = [(r["dataset"], r["task"]) for r in rows]
    assert len(keys) == len(set(keys))
    assert all(r["readiness"] in pr.STATES for r in rows)


def test_readme_lists_every_task_and_matches_counts():
    rows, md = _rows(), README.read_text()
    for r in rows:
        assert r["dataset"] in md and r["task"] in md
    cnt = Counter(r["readiness"] for r in rows)
    for s in pr.STATES:
        assert f"- `{s}`: {cnt.get(s, 0)}" in md


def test_no_absolute_roots_in_snapshot_or_readme():
    forbidden = ("/data2/" + "home", "projects/imaging/" + "data")
    for p in (SNAP, README):
        text = p.read_text()
        assert not any(f in text for f in forbidden), p.name


def test_frozen_end_states():
    by = {(r["dataset"], r["task"]): r for r in _rows()}
    surgen = [r for (d, t), r in by.items() if d.startswith("surgen")]
    assert len(surgen) == 5 and all(r["readiness"] == "ready_for_gpu_extraction" for r in surgen)
    os_row = next(r for r in surgen if r["task"] == "OS")
    assert "survival_uncensored_selected_on_event" in os_row["notes"] and "secondary/exploratory" in os_row["notes"]
    assert all(r["readiness"] == "blocked_data" for (d, t), r in by.items() if d == "panda")
    assert all(r["readiness"] == "excluded_by_protocol" for (d, t), r in by.items() if d in ("dhmc_luad",) or t in ("valentino_msi", "valentino_molecular_subtype"))
    assert all(r["readiness"] == "ready" for (d, t), r in by.items() if d in ("bracs", "mut_het_rcc", "ucla_lung"))
    assert not any(r["readiness"] == "ready_for_gpu_extraction" and not r["next_command"].strip() for r in by.values())


def test_catalog_readiness_blocks_match_registry_snapshot():
    """Registry <-> catalog consistency: every generated readiness block in the catalog equals the one rendered from the snapshot,
    and every registry dataset is covered by a block."""
    from src.wsi_pipeline import pathobench_readiness_registry as reg

    text = (REPO / "docs" / "wsi_dataset_catalog.md").read_text()
    blocks = reg.catalog_blocks(text)
    rows = _rows()
    assert blocks, "catalog has no readiness marker blocks"
    for ds, body in blocks.items():
        assert body == reg.render_catalog_block(ds, rows), f"catalog block for {ds} is stale (run build_pathobench_readiness.py)"
    assert {r["dataset"] for r in rows} <= set(blocks), sorted({r["dataset"] for r in rows} - set(blocks))

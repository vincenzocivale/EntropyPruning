"""End-to-end test of scripts/analysis/analyze_task_geometry.py on a synthetic store (tmp_path only)."""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from src.wsi_pipeline import task_geometry as tg
from tests.helpers.no_gpu import forbid_gpu

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "analysis" / "analyze_task_geometry.py"
spec = importlib.util.spec_from_file_location("analyze_task_geometry", MODULE_PATH)
mod = importlib.util.module_from_spec(spec)
sys.modules["analyze_task_geometry"] = mod
spec.loader.exec_module(mod)  # type: ignore[union-attr]

CFG = """
version = 1
[panel]
panel_id = "syn"
frozen_at = "2026-01-01"
splits_subdir = "datasets/downstream/wsi_level/pathobench_v1/splits"
baseline = "full"
representation = "eaf_keep15"
n_bootstrap = 30
bootstrap_seed = 42
classification_seed = 42
survival_seeds = [42]
min_cache_coverage = 0.98
[eligibility.classification]
min_minority_cases_excluded_below = 2
min_minority_cases_primary = 3
[eligibility.survival]
min_events_excluded_below = 2
min_events_primary = 3
[representations.full]
subdir = "titan"
[representations.eaf_keep15]
subdir = "src01_keep15"
[datasets.dsa]
cache_key = "dsa_v1"
split_dataset = "dsa"
[datasets.dsb]
cache_key = "dsb_v1"
split_dataset = "dsb"
[[tasks]]
dataset = "dsa"
split_task = "coarse"
registry_task_id = ""
family = "morphology"
expected_type = "multiclass_classification"
sample_unit = "slide"
[[tasks]]
dataset = "dsb"
split_task = "prog"
registry_task_id = ""
family = "progression_outcome"
expected_type = "binary_classification"
sample_unit = "case"
"""
TASKS = ("dsa/coarse", "dsb/prog")


def _write_tsv(path: Path, rows, fold_cols, label_col):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["case_id", "slide_id", label_col, *fold_cols])
        w.writerows(rows)


def _write_emb(store: Path, key: str, slide: str, full: np.ndarray, eaf: np.ndarray):
    for sub, v in (("titan", full), ("src01_keep15", eaf)):
        d = store / "caches" / "wsi_eaf" / key / sub / f"{slide}.npyd"
        d.mkdir(parents=True)
        np.save(d / "slide_embedding.npy", v.astype(np.float32))
        (d / "metadata.json").write_text(json.dumps({"complete": True, "n_tiles": 10, "wsi_checkpoint_sha256": "abc"}))


@pytest.fixture()
def synth(tmp_path):
    rng = np.random.default_rng(0)
    store = tmp_path / "store"
    splits = store / "datasets/downstream/wsi_level/pathobench_v1/splits"
    # dsa: 30 cases, 2 slides each, 3 classes, 5-fold case-disjoint, slide unit
    rows, fold_cols = [], [f"fold_{i}" for i in range(5)]
    for c in range(30):
        lab = c % 3
        for s in range(2):
            sid = f"a{c:02d}_{s}"
            rows.append([f"ca{c:02d}", sid, str(lab), *["test" if c % 5 == i else "train" for i in range(5)]])
            base = np.zeros(8)
            base[lab] = 3.0
            _write_emb(store, "dsa_v1", sid, base + rng.normal(size=8), 0.5 * (base + rng.normal(size=8)))
    _write_tsv(splits / "dsa/coarse/k=all.tsv", rows, fold_cols, "coarse")
    # dsb: 40 cases, 1 slide each, binary, 50 Monte-Carlo folds of 8 test cases
    fold_cols_mc = [f"fold_{i}" for i in range(50)]
    lab = np.arange(40) % 2
    mc = np.array([["train"] * 50 for _ in range(40)], dtype=object)
    for f in range(50):
        te = rng.choice(40, 8, replace=False)
        mc[te, f] = "test"
    rows = []
    for c in range(40):
        sid = f"b{c:02d}"
        rows.append([f"cb{c:02d}", sid, str(lab[c]), *mc[c].tolist()])
        _write_emb(store, "dsb_v1", sid, rng.normal(size=8) + lab[c], rng.normal(size=8) + 0.5 * lab[c])
    _write_tsv(splits / "dsb/prog/k=all.tsv", rows, fold_cols_mc, "prog")
    cfg = tmp_path / "panel.toml"
    cfg.write_text(CFG)
    # fake source run built independently from the split files
    run = tmp_path / "source_run"
    run.mkdir()
    pred, audit = [], []
    for ds, task, fcols, unit in (("dsa", "coarse", 5, "slide"), ("dsb", "prog", 50, "case")):
        with open(splits / ds / task / "k=all.tsv") as fh:
            trows = list(csv.DictReader(fh, delimiter="\t"))
        for f in range(fcols):
            te = [r for r in trows if r[f"fold_{f}"] == "test"]
            tr = [r for r in trows if r[f"fold_{f}"] == "train"]
            audit.append({"dataset": ds, "task": task, "fold": f"fold_{f}", "n_train": len(tr), "n_test": len(te)})
            for rep in ("full", "eaf_keep15"):
                for r in te:
                    pred.append({"dataset": ds, "task": task, "representation": rep, "fold": f"fold_{f}", "sample_id": r["slide_id"] if unit == "slide" else r["case_id"],
                                 "case_id": r["case_id"], "y_true": r[task]})
    for name, rows_, fields in (("predictions.csv", pred, list(pred[0])), ("split_audit.csv", audit, list(audit[0]))):
        with open(run / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows_)
    with open(run / "paired_deltas.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "task", "metric", "delta"])
        w.writeheader()
        w.writerow({"dataset": "dsa", "task": "coarse", "metric": "macro_auroc_ovr", "delta": "-0.01"})
        w.writerow({"dataset": "dsb", "task": "prog", "metric": "auroc", "delta": "0.02"})
    (run / "run_provenance.json").write_text(json.dumps({"git_sha": "deadbeef"}))
    return dict(tmp=tmp_path, store=store, cfg=cfg, run=run)


def _tree_state(d: Path):
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def test_end_to_end(synth, monkeypatch):
    before = _tree_state(synth["run"])
    out_base = synth["tmp"] / "out"
    with forbid_gpu(monkeypatch):
        out = mod.run(synth["store"], synth["run"], out_base, cfg_path=synth["cfg"], task_ids=TASKS, n_bootstrap=30, stamp="T1")
    assert out == out_base / "T1"
    assert _tree_state(synth["run"]) == before
    done = json.loads((out / "RUN_COMPLETE.json").read_text())
    assert done["status"] == "complete" and done["cpu_only"] is True and done["gpu_used"] is False
    assert done["source_run_unchanged"] is True and done["samples_match_panel"] is True
    assert not (out / "RUN_ABORTED.json").exists()
    for name in ("task_geometry.csv", "task_geometry_deltas.csv", "per_fold_geometry.csv", "task_geometry_summary.json", "run_provenance.json"):
        assert (out / name).is_file()
    long = list(csv.DictReader(open(out / "task_geometry.csv")))
    assert set(long[0]) >= {"task", "family", "task_type", "n_classes", "n_samples", "n_cases", "class_counts", "representation", "quantity", "value"}
    a = [r for r in long if r["task"] == "dsa/coarse" and r["scope"] == "pooled" and r["quantity"] == "fisher_J"]
    assert {r["representation"] for r in a} == {"full", "eaf"} and a[0]["n_samples"] == "60" and a[0]["n_cases"] == "30"
    b = [r for r in long if r["task"] == "dsb/prog" and r["scope"] == "pooled" and r["quantity"] == "fisher_J"]
    assert b[0]["n_samples"] == str(int(b[0]["n_samples"])) and int(b[0]["n_samples"]) <= 40
    deltas = list(csv.DictReader(open(out / "task_geometry_deltas.csv")))
    heads = {(r["task"], r["quantity"]): r for r in deltas if r["headline_flag"] == "True"}
    assert heads[("dsa/coarse", "fisher_J")]["scope"] == "pooled"
    assert heads[("dsb/prog", "fisher_J")]["scope"] == "fold_mean"          # Monte-Carlo headline = mean over folds
    assert heads[("dsa/coarse", "dprime_direction")]["scope"] == "fold_mean"
    fj = heads[("dsa/coarse", "fisher_J")]
    # EAF embeddings are 0.5 x the Full ones (different noise draw) -> tr_SW must shrink, deltas consistent
    assert float(fj["delta"]) == pytest.approx(float(fj["value_eaf"]) - float(fj["value_full"]))
    assert fj["sign_delta_auroc"] == "-" and fj["paired_metric"] == "macro_auroc_ovr"
    assert heads[("dsb/prog", "fisher_J")]["sign_delta_auroc"] == "+"
    tr_sw = next(r for r in deltas if r["task"] == "dsa/coarse" and r["scope"] == "pooled" and r["quantity"] == "tr_SW")
    assert float(tr_sw["delta_rel"]) < -0.5 and int(tr_sw["n_bootstrap_valid"]) + int(tr_sw["n_bootstrap_invalid"]) == 30
    pf = list(csv.DictReader(open(out / "per_fold_geometry.csv")))
    assert {r["fold"] for r in pf if r["task"] == "dsb/prog"} == {f"fold_{i}" for i in range(50)}
    assert {r["n_test"] for r in pf if r["task"] == "dsa/coarse"} <= {"12"}
    prov = json.loads((out / "run_provenance.json").read_text())
    assert prov["seeds"]["bootstrap_seed"] == 42 and set(prov["splits_sha256"]) == set(TASKS) and prov["source_run_dir"] == str(synth["run"])
    assert "dsa_v1" in prov["embedding_caches"]
    assert (out / "direction_projections.csv").is_file()
    # nothing was written anywhere but the fresh out dir (top level of tmp_path is exactly the fixture + out)
    assert {p.name for p in synth["tmp"].iterdir()} == {"store", "panel.toml", "source_run", "out"}
    assert {p.name for p in out_base.iterdir()} == {"T1"}


def test_fresh_dir_only(synth):
    out_base = synth["tmp"] / "out"
    mod.run(synth["store"], synth["run"], out_base, cfg_path=synth["cfg"], task_ids=TASKS, n_bootstrap=5, stamp="T1")
    with pytest.raises(FileExistsError):
        mod.run(synth["store"], synth["run"], out_base, cfg_path=synth["cfg"], task_ids=TASKS, n_bootstrap=5, stamp="T1")


def test_mismatch_with_panel_aborts(synth):
    lines = (synth["run"] / "predictions.csv").read_text().splitlines()
    (synth["run"] / "predictions.csv").write_text("\n".join(lines[:5] + lines[6:]) + "\n")          # one prediction row missing
    out_base = synth["tmp"] / "out"
    with pytest.raises(tg.SamplesMismatchError):
        mod.run(synth["store"], synth["run"], out_base, cfg_path=synth["cfg"], task_ids=TASKS, n_bootstrap=5, stamp="T2")
    assert (out_base / "T2" / "RUN_ABORTED.json").is_file() and not (out_base / "T2" / "RUN_COMPLETE.json").exists()
    assert json.loads((out_base / "T2" / "RUN_ABORTED.json").read_text())["status"] == "aborted"


def test_fold_semantics_and_pooled_sets(synth):
    out = mod.run(synth["store"], synth["run"], synth["tmp"] / "out", cfg_path=synth["cfg"], task_ids=TASKS, n_bootstrap=5, stamp="T3")
    prov = json.loads((out / "run_provenance.json").read_text())
    assert prov["tasks"]["dsa/coarse"]["semantics"] == "k_fold" and prov["tasks"]["dsa/coarse"]["n_folds_used"] == 5
    assert prov["tasks"]["dsb/prog"]["semantics"] == "monte_carlo" and prov["tasks"]["dsb/prog"]["n_folds_used"] == 50
    summ = json.loads((out / "task_geometry_summary.json").read_text())["tasks"]
    assert summ["dsa/coarse"]["n_samples"] == 60 and summ["dsa/coarse"]["n_cases"] == 30      # slide unit: 60 slides of 30 cases
    assert summ["dsa/coarse"]["headline_scope"] == "pooled" and summ["dsb/prog"]["headline_scope"] == "fold_mean"
    assert summ["dsb/prog"]["n_samples"] == summ["dsb/prog"]["n_cases"]                          # case unit: one sample per case


def test_script_import_is_cpu_only():
    assert "torch" not in sys.modules or not sys.modules["torch"].cuda.is_initialized()
    import os
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""

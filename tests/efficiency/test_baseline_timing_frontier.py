"""wsi_baselines_v1 timing arms + frontier aggregation (CPU only, synthetic inputs)."""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline import tcga_frontier as tf  # noqa: E402
from src.wsi_pipeline.efficiency import (  # noqa: E402
    ArmModels, eagle_variant, is_eagle_lowres, is_eagle_virchow2, parse_arm, run_arm_once, strip_seed)


def test_parse_arm_legacy_and_baselines():
    assert parse_arm("FF").arm_id == "full__none__titan"
    assert parse_arm("EF").arm_id == "full__tile__titan"
    assert parse_arm("eaf_final").arm_id == parse_arm("EE").arm_id == "full__tile_wsi__titan"
    opt = parse_arm("full_opt")
    assert (opt.arm_id, opt.profile) == ("full__none__titan", "opt")
    a = parse_arm("bl__random_k__r0.10_s3__tile__meanpool@opt")
    assert (a.method, a.budget, a.seed, a.eaf, a.readout, a.profile) == ("random_k", 0.10, 3, "tile", "meanpool", "opt")
    assert parse_arm("bl__eagle__k25__tile_wsi__titan").budget == 25
    assert parse_arm("bl__eagle__k25_virchow2__none__meanpool").budget == 25
    v2eaf = parse_arm("bl__eagle__k25_virchow2eaf__tile__meanpool")
    assert (v2eaf.budget, v2eaf.eaf, v2eaf.readout) == (25, "tile", "meanpool")
    assert eagle_variant("eagle", "k25_virchow2eaf") == "virchow2eaf" and eagle_variant("eagle", "k25_virchow2") == "virchow2"
    assert eagle_variant("eagle", "k25") == "conch" and eagle_variant("random_k", "k25") is None
    assert is_eagle_lowres("eagle", "k25_virchow2eaf") and is_eagle_lowres("eagle", "k25_virchow2")
    assert not is_eagle_lowres("eagle", "k25") and not is_eagle_virchow2("eagle", "k25_virchow2eaf")
    assert strip_seed("r0.10_s3") == "r0.10"
    for ok in ("bl__cluster_k__r0.05_s724__none__titan", "bl__eagle__k25_virchow2__none__meanpool"):
        assert parse_arm(ok).arm_id == ok.split("@")[0]
    for bad in ("bl__random_k__r0.1__x__titan", "bl__random_k__r0.1__tile_wsi__meanpool", "nope", "FF@fast",
                "bl__random_k__r0.1__none__longnet", "bl__random_k__none__titan",
                "bl__eagle__k25_virchow2__tile__meanpool", "bl__eagle__k25_virchow2__none__titan",
                "bl__eagle__k25_virchow2eaf__none__meanpool", "bl__eagle__k25_virchow2eaf__tile__titan",
                "bl__eagle__k25_virchow2eaf__tile_wsi__titan",
                "bl__eagle__k25__none__titan", "bl__eagle__k25__none__meanpool", "bl__eagle__k25__tile__titan"):
        with pytest.raises(ValueError):
            parse_arm(bad)


def test_run_arm_once_cpu_dummy_models():
    import torch

    coords = np.stack([np.arange(40) * 512, np.zeros(40)], 1).astype(np.int64)
    images = torch.randn(40, 3, 8, 8)
    m = ArmModels(tile_encoder=lambda x: x.flatten(1)[:, :768].repeat(1, 4)[:, :768],
                  slide_encoder=lambda f, xy: f.mean(0), n_patches=4, kept_patches=1, batch_size=16,
                  selector=lambda c, features=None: np.sort(np.random.default_rng(0).choice(len(c), 10, replace=False)))
    batches = lambda idx: (images[torch.as_tensor(idx[i:i + 16])] for i in range(0, len(idx), 16))  # noqa: E731
    r = run_arm_once(parse_arm("bl__random_k__k10__tile__titan"), m, coords=coords, slide_row={"slide_id": "s"},
                     batches_for=batches, device=torch.device("cpu"), amp_dtype=None)
    assert (r["n_tiles"], r["n_tiles_encoded"], r["n_tiles_selected"]) == (40, 10, 10)
    assert r["tile_tokens_after"] == 10 and r["tile_tokens_before"] == 160
    assert r["end_to_end_latency_seconds"] >= r["tile_latency_seconds"] > 0


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_frontier_aggregation_synthetic(tmp_path):
    reps = {"full": 0.80, "eaf_keep15": 0.79, "bl__random_k__r0.10_s0__none__titan": 0.70,
            "bl__random_k__r0.10_s0__tile__titan": 0.69, "bl__slow__k5__none__titan": 0.60}
    run = tmp_path / "wsi_evaluation/tcga_classification/tcga_wsi_v1/20990101T000000Z__x"
    _write(run / "task_results.csv", [
        {"task_id": t, "representation": rep, "metric": met, "metric_tier": "primary", "eligibility": "primary",
         "mean_over_seeds": v + 0.01 * i}
        for i, t in enumerate(("a", "b", "c")) for rep, v in reps.items() for met in ("auroc", "auprc")])
    (run / "RUN_COMPLETE.json").write_text("{}")
    timing = tmp_path / "timing/run1"
    secs = {"full__none__titan": 10.0, "full__tile_wsi__titan": 4.0,
            "bl__random_k__r0.10_s0__none__titan": 1.0, "bl__random_k__r0.10_s0__tile__titan": 0.5,
            "bl__slow__k5__none__titan": 20.0}
    _write(timing / "per_slide_metrics.csv", [
        {"slide_id": f"s{j}", "arm": arm, "profile": prof, "mode": "compute", "status": "ok",
         "end_to_end_latency_seconds": s * (0.5 if prof == "opt" else 1.0) + j * 1e-3}
        for arm, s in secs.items() for prof in ("default", "opt") for j in range(3)])
    (timing / "provenance.json").write_text(json.dumps({"smoke": True}))

    runs = tf.discover_eval_runs(tmp_path / "wsi_evaluation")
    assert [b for b, _ in runs] == ["tcga_wsi_v1"]
    acc = tf.collect_baseline_accuracy(runs)
    assert len(acc) == 5 and all(r["metric"] == "auroc" and r["n_tasks"] == 3 for r in acc)
    rows = {r["representation"]: r for r in tf.build_baseline_frontier(
        acc, tf.load_baseline_timing([timing / "per_slide_metrics.csv"]))}
    full, rk = rows["full__none__titan"], rows["bl__random_k__r0.10_s0__tile__titan"]
    assert full["delta_vs_full"] == pytest.approx(0.0)
    assert rk["delta_vs_full"] == pytest.approx(-0.11)
    assert rk["speedup_vs_full"] == pytest.approx(10.0 / 0.501, rel=1e-3)
    assert rk["speedup_vs_full_opt_basis"] == "opt_vs_opt" and rk["timing_is_smoke"] is True
    assert rows["bl__slow__k5__none__titan"]["pareto"] is False  # slower and worse than full
    assert full["pareto"] and rk["pareto"]
    assert rows["full__tile_wsi__titan"]["pareto"]
    out = tf.plot_baseline_frontier(list(rows.values()), "tcga_wsi_v1", tmp_path / "f.png")
    assert out is not None and out.stat().st_size > 0


def test_collect_accuracy_attributes_cache_overrides(tmp_path):
    """Baseline runs reuse the evaluator's EAF slot (label eaf_keep15, --cache-override-eaf). The scores must be
    attributed to the bl__ dir named in run_provenance.json cache_roots, and must NOT replace the real EAF row even
    when the override run is the latest one. Deltas pair with Full from the SAME run (the evaluator scores Full on
    the slides both caches cover, so Full differs between runs), and the canonical run wins for full / EAF."""
    base = tmp_path / "wsi_evaluation/pathobench_panel/pathobench_panel_v1"
    caches = "/r/caches/wsi_eaf"

    def run(name, eaf_roots, eaf_value, full_value=0.80):
        d = base / name
        _write(d / "task_results.csv", [
            {"dataset": "bracs", "task": t, "representation": rep, "metric": "auroc", "metric_tier": "primary",
             "eligibility": "primary", "value_pooled": v}
            for t in ("a", "b") for rep, v in (("full", full_value), ("eaf_keep15", eaf_value))])
        (d / "RUN_COMPLETE.json").write_text("{}")
        (d / "run_provenance.json").write_text(json.dumps(
            {"cache_roots": {"full": {"bracs": f"{caches}/bracs_v1/titan"}, "eaf_keep15": eaf_roots}}))

    run("20990101T000000Z__full_vs_eaf_keep15", {"bracs": f"{caches}/bracs_v1/src01_keep15"}, 0.78)
    run("20990102T000000Z__full_vs_eaf_keep15", {"bracs": f"{caches}/bracs_v1/bl__grid__g2__none__titan"}, 0.70, 0.75)
    run("20990103T000000Z__full_vs_eaf_keep15",  # nested per-cohort override (tcga style)
        {"TCGA-BRCA": f"{caches}/tcga_v1/bl__rand_tok__r0.15_s1__tile__titan/TCGA-BRCA"}, 0.60)
    run("20990104T000000Z__full_vs_eaf_keep15",  # ambiguous: two different baseline dirs -> dropped
        {"bracs": f"{caches}/bracs_v1/bl__grid__g3__none__titan", "x": f"{caches}/x/bl__grid__g4__none__titan"}, 0.1)
    assert tf.override_representations(base / "20990101T000000Z__full_vs_eaf_keep15") == {}
    acc = {r["representation"]: r for r in tf.collect_baseline_accuracy(tf.discover_eval_runs(tmp_path / "wsi_evaluation"))}
    assert set(acc) == {"full__none__titan", "full__tile_wsi__titan", "bl__grid__g2__none__titan",
                        "bl__rand_tok__r0.15_s1__tile__titan"}
    assert acc["full__tile_wsi__titan"]["metric_mean"] == pytest.approx(0.78)
    assert acc["full__tile_wsi__titan"]["eval_run"].endswith("20990101T000000Z__full_vs_eaf_keep15")
    assert acc["full__none__titan"]["metric_mean"] == pytest.approx(0.80)  # canonical run, not the override's 0.75
    assert acc["full__tile_wsi__titan"]["delta_vs_full"] == pytest.approx(-0.02)
    assert acc["bl__grid__g2__none__titan"]["delta_vs_full"] == pytest.approx(-0.05)  # vs its own run's Full
    assert acc["bl__rand_tok__r0.15_s1__tile__titan"]["metric_mean"] == pytest.approx(0.60)


def _grid(n_side: int, step: int = 512) -> np.ndarray:
    yy, xx = np.mgrid[:n_side, :n_side]
    return np.stack([xx.ravel() * step, yy.ravel() * step], 1).astype(np.int64)


def _batches(images):
    import torch

    return lambda idx: (images[torch.as_tensor(idx[i:i + 16])] for i in range(0, len(idx), 16))


def test_run_arm_once_cpu_cluster_k_prepass_read_timed():
    """cluster_k (Yottixel) selects in a pre-pass that reads the WSI at 5x: only the selected tiles are encoded and
    the read is reported separately (dropped from the compute-mode latency, kept in read mode)."""
    import torch

    coords = _grid(6)
    images = torch.randn(len(coords), 3, 16, 16)
    m = ArmModels(tile_encoder=lambda x: x.flatten(1)[:, :768], slide_encoder=lambda f, xy: f.mean(0),
                  prepass=lambda row: time.sleep(0.05) or (np.array([0, 7, 20]), 0.05))
    for compute in (True, False):
        r = run_arm_once(parse_arm("bl__cluster_k__r0.05_s724__none__titan"), m, coords=coords,
                         slide_row={"slide_id": "s"}, batches_for=_batches(images), device=torch.device("cpu"),
                         amp_dtype=None, compute_only=compute)
        assert (r["n_tiles"], r["n_tiles_encoded"], r["n_tiles_selected"]) == (36, 3, 3)
        assert r["selector_read_seconds"] == 0.05 and (r["selector_latency_seconds"] < 0.05) == compute


def test_run_arm_once_cpu_eagle_virchow2_own_batches():
    """Original EAGLE: the pre-pass hands over its own k low-res tiles; the 20x feed is never touched."""
    import torch

    timm = pytest.importorskip("timm")
    from src.wsi_pipeline.baseline_external import tile_embed_fn

    vit = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0, global_pool="", reg_tokens=4,
                            img_size=32).eval()  # random stand-in for Virchow2 (tokens out, class token first)
    imgs = torch.randn(5, 3, 32, 32)
    m = ArmModels(tile_encoder=tile_embed_fn(type("A", (), {"model": vit})()), slide_encoder=None,
                  prepass=lambda row: (np.arange(5), 0.1, iter([imgs[:3], imgs[3:]])))
    coords = _grid(4)
    r = run_arm_once(parse_arm("bl__eagle__k5_virchow2__none__meanpool"), m, coords=coords, slide_row={"slide_id": "s"},
                     batches_for=None, device=torch.device("cpu"), amp_dtype=None, compute_only=True)
    assert (r["n_tiles"], r["n_tiles_encoded"], r["n_tiles_selected"]) == (16, 5, 5)
    assert r["selector_read_seconds"] == 0.1 and r["tile_latency_seconds"] > 0

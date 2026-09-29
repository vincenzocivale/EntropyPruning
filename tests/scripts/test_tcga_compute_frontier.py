from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.evaluation import tcga_compute_frontier as cli  # noqa: E402
from src.wsi_pipeline import tcga_frontier as tf  # noqa: E402


def _reg(path: Path) -> Path:
    def ent(fam, var, keep, val):
        return (f'[[checkpoints.{fam}]]\nvariant_id="{var}"\nsource_layer=1\nkeep_ratio={keep}\n'
                f'checkpoint_kind="best"\npath="checkpoints/{fam}/{var}.pt"\n'
                f'validation_metric="histai_val_loss"\nvalidation_value={val}\n')
    path.write_text(
        ent("tile_eaf", "src02_keep15", 0.15, 0.03) + ent("tile_eaf", "src01_keep20", 0.20, 0.02)
        + ent("wsi_eaf", "src01_keep15", 0.15, 0.019) + ent("wsi_eaf", "src00_keep15", 0.15, 0.027))
    return path


def _root(tmp: Path) -> Path:
    for rel in ("checkpoints/wsi_eaf/src01_keep15.pt", "checkpoints/tile_eaf/src02_keep15.pt",
                "checkpoints/tile_eaf/src01_keep20.pt"):
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp / rel).write_bytes(b"x")
    c = tmp / "caches/tile_eaf/tcga_v1/conch_v15__pruned_src02_keep15/TCGA-X"
    c.mkdir(parents=True, exist_ok=True)
    return tmp


def _deltas(path: Path, rep_b="eaf_keep15") -> Path:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(tf.DELTA_COLUMNS)
        w.writerow(["t1", "subtyping", "full", rep_b, "auroc", 0.01, -0.01, 0.03, 100, 90])
    return path


def _run(tmp, deltas=None, extra=()):
    args = ["--eaf-wsi-root", str(_root(tmp)), "--registry", str(_reg(tmp / "r.toml")),
            "--out-dir", str(tmp / "out"), *extra]
    if deltas:
        args += ["--paired-deltas", str(deltas)]
    return cli.main(args)


def test_missing_checkpoint_status_and_null_measurements(tmp_path):
    assert _run(tmp_path, _deltas(tmp_path / "d.csv")) == 0
    rows = list(csv.DictReader((tmp_path / "out/frontier.csv").open()))
    by = {r["config"]: r for r in rows}
    assert by["eaf_keep15"]["status"] == "ok" and by["eaf_keep15"]["delta"] == "0.01"
    assert by["eaf_keep20"]["status"] == "missing_checkpoint"  # no WSI keep20 ckpt
    assert by["eaf_keep20"]["delta"] == ""
    assert by["eaf_keep15"]["throughput"] == "" and by["eaf_keep15"]["runtime"] == ""
    assert by["eaf_keep15"]["throughput_null_reason"]
    assert by["full"]["status"] == "reference"


def test_selection_guard(tmp_path):
    assert _run(tmp_path, _deltas(tmp_path / "d.csv", rep_b="eaf_keep05")) == 2
    assert _run(tmp_path, extra=["--selection-source", "tcga_auroc"]) == 2
    with pytest.raises(tf.FrozenRegistryError):
        tf.keep_from_config("eaf_keep33", tf.FrozenRegistry.load(_reg(tmp_path / "r.toml")))


def test_selection_is_histai_val_loss(tmp_path):
    reg = tf.FrozenRegistry.load(_reg(tmp_path / "r.toml"))
    assert reg.select("wsi", 0.15)["variant_id"] == "src01_keep15"


def test_csv_schema_json_and_dry_run(tmp_path):
    assert _run(tmp_path, _deltas(tmp_path / "d.csv"), ["--dry-run"]) == 0
    with (tmp_path / "out/frontier.csv").open() as f:
        assert tuple(csv.DictReader(f).fieldnames) == tf.FRONTIER_COLUMNS
    j = json.loads((tmp_path / "out/frontier.json").read_text())
    assert j["selection_source"] == "histai_val_loss_only" and j["dry_run"] is True
    rows = list(csv.DictReader((tmp_path / "out/frontier.csv").open()))
    assert all(r["delta"] in ("", "0.0") for r in rows)


def test_measurements_and_survival(tmp_path):
    m = tmp_path / "m.csv"
    m.write_text("representation,end_to_end_latency_seconds\neaf_final,2.0\neaf_final,4.0\n")
    s = _deltas(tmp_path / "s.csv")
    assert _run(tmp_path, _deltas(tmp_path / "d.csv"),
                ["--measurements", str(m), "--survival-paired-deltas", str(s)]) == 0
    rows = [r for r in csv.DictReader((tmp_path / "out/frontier.csv").open()) if r["config"] == "eaf_keep15"]
    assert {r["family"] for r in rows} == {"subtyping", "survival"}
    assert float(rows[0]["runtime"]) == 3.0 and abs(float(rows[0]["throughput"]) - 1 / 3) < 1e-9


def test_compute_retained_is_measured_flops_ratio_never_keep_product(tmp_path):
    from src.wsi_pipeline import tcga_frontier as tf

    csv_path = tmp_path / "m.csv"
    csv_path.write_text(
        "representation,end_to_end_latency_seconds,estimated_tile_flops,estimated_wsi_flops\n"
        "full_tile__full_wsi,10,800,200\n"
        "eaf_final,4,150,50\n"
    )
    m = tf.load_measurements(csv_path)
    assert m["eaf_keep15"]["compute_retained"] == 0.2
    assert m["eaf_keep15"]["speedup"] == 2.5
    # no FLOPs measured -> null, not 0.15*0.15
    csv_path.write_text("representation,end_to_end_latency_seconds\nfull,10\neaf_final,4\n")
    m = tf.load_measurements(csv_path)
    assert m["eaf_keep15"]["compute_retained"] is None
    assert m["eaf_keep15"]["speedup"] == 2.5

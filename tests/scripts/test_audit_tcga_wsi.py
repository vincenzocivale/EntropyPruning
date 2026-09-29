from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "audit_tcga_wsi.py"
spec = importlib.util.spec_from_file_location("audit_tcga_wsi", MODULE_PATH)
mod = importlib.util.module_from_spec(spec)
sys.modules["audit_tcga_wsi"] = mod
spec.loader.exec_module(mod)  # type: ignore[union-attr]

from src.wsi_pipeline import tcga_audit as ta

A = "TCGA-AA-0001-01Z-00-DX1.aaaa"
B = "TCGA-AA-0002-01Z-00-DX1.bbbb"
C = "TCGA-BB-0003-01Z-00-DX1.cccc"
COH = "TCGA-LUAD"


def _npyd(d: Path, sid: str) -> None:
    p = d / f"{sid}.npyd"
    p.mkdir(parents=True)
    (p / "metadata.json").write_text("{}")


def _build(root: Path) -> None:
    raw = root / "sources/gdc/tcga" / COH / "u1"
    raw.mkdir(parents=True)
    for s in (A, B, C):
        (raw / f"{s}.svs").write_bytes(b"x")
    man = root / ta.MANIFEST_DIR
    man.mkdir(parents=True)
    (man / f"{COH}_custom_list_of_wsis.csv").write_text(f"wsi,mpp\nu1/{A}.svs,0.25\nu1/{B}.svs,0.25\n")
    (man / "excluded_slides_no_mpp.csv").write_text(f"cohort,wsi,path,status\n{COH},u1/{C}.svs,p,no_mpp\n")
    lab = root / ta.LABELS_TMPL.format(cohort=COH)
    lab.mkdir(parents=True)
    (lab / "egfr_mutation.csv").write_text(f"slide_id,label\n{A},0\n{B},1\n{C},0\n")
    (lab / "extra_task.csv").write_text(f"slide_id,label\n{A},1\n{B},1\n")
    full = root / ta.FULL_TITAN_DIR / COH
    full.mkdir(parents=True)
    (full / f"{A}.h5").write_bytes(b"h")
    _npyd(full, B)
    tile = root / ta.TILE_CACHE_DIR / "conch_v15__pruned_src02_keep15"
    tile.mkdir(parents=True)
    _npyd(tile, A)  # flat entry, cohort resolved through slide ownership
    # incomplete store (no metadata.json) must not count
    (tile / f"{B}.npyd").mkdir()
    ck = root / ta.WSI_EAF_CKPT_DIR / "exp1/src00_keep15/seed_42"
    ck.mkdir(parents=True)
    (ck / "best.pt").write_bytes(b"c")


def test_audit_counts_and_missing(tmp_path: Path) -> None:
    _build(tmp_path)
    rep = ta.audit_tcga(
        tmp_path, [COH],
        declared_tasks={COH: ["egfr_mutation", "ghost_task"]},
        declared_variants={"src00_keep15": "src02_keep15", "src09_keep15": "src02_keep15"},
    )
    c = rep["cohorts"][COH]
    assert c["raw_wsi_files"] == 3
    assert c["manifest_audited_slides"] == 2 and c["manifest_excluded_slides"] == 1
    assert c["full_titan_cache_slides"] == 2
    assert c["tile_eaf_cache_slides"]["conch_v15__pruned_src02_keep15"] == 1
    assert c["n_patients_universe"] == 3
    t = c["tasks"]["egfr_mutation"]
    assert t["n_slides"] == 3 and t["class_counts"] == {"0": 2, "1": 1}
    assert t["n_missing_full_embedding"] == 1
    assert t["n_missing_eaf_tile_source"] == 2
    assert t["n_missing_eaf_wsi_embedding"] == 3
    assert c["tasks"]["extra_task"]["single_class"] is True


def test_registry_discrepancies_and_compat(tmp_path: Path) -> None:
    _build(tmp_path)
    rep = ta.audit_tcga(
        tmp_path, [COH],
        declared_tasks={COH: ["egfr_mutation", "ghost_task"]},
        declared_variants={"src00_keep15": "src02_keep15", "src09_keep15": "src02_keep15"},
    )
    cmp_ = rep["task_registry_comparison"][COH]
    assert cmp_["on_disk_not_declared"] == ["extra_task"]
    assert cmp_["declared_not_on_disk"] == ["ghost_task"]
    assert rep["wsi_eaf_compat"]["src00_keep15"]["checkpoint_on_disk"] is True
    assert rep["wsi_eaf_compat"]["src00_keep15"]["ready_to_infer_all_cohorts"] is False  # tile cache incomplete
    assert rep["wsi_eaf_compat"]["src09_keep15"]["checkpoint_on_disk"] is False
    assert any("src09_keep15" in d for d in rep["discrepancies"])


def test_cli_writes_only_new_audit_dir(tmp_path: Path) -> None:
    _build(tmp_path)
    before = {p for p in tmp_path.rglob("*")}
    rc = mod.main(["--data-root", str(tmp_path), "--cohort", COH, "--no-registry"])
    assert rc == 0
    out = tmp_path / "results/audits/tcga"
    new = {p for p in tmp_path.rglob("*")} - before
    assert all(out == p or out in p.parents or p in out.parents for p in new)
    data = json.loads((out / "tcga_audit.json").read_text())
    assert data["cohorts"][COH]["raw_wsi_files"] == 3
    with (out / "tcga_audit_tasks.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert {r["task"] for r in rows} == {"egfr_mutation", "extra_task"}

"""Synthetic tests (no GPU) for scripts/evaluation/evaluate_tcga_cptac_external.py."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "evaluate_tcga_cptac_external.py"
_spec = importlib.util.spec_from_file_location("evaluate_tcga_cptac_external_for_test", _PATH)
mod = importlib.util.module_from_spec(_spec)
sys.modules["evaluate_tcga_cptac_external_for_test"] = mod
_spec.loader.exec_module(mod)  # type: ignore[union-attr]

TID = "external_tcga_cptac_brca_pik3ca"


def _build(tmp_path, eaf_test_missing=False):
    root = tmp_path / "root"
    wl = root / "datasets/downstream/wsi_level"
    for d in ("TCGA-BRCA/labels", "CPTAC-BRCA/labels", "cptac_v1/manifests"):
        (wl / d).mkdir(parents=True)
    rng = np.random.default_rng(0)
    trows, crows, man, emb = [], [], ["wsi,mpp"], {}
    for i in range(60):
        sid = f"TCGA-AA-{i:04d}-01Z-00-DX1.u"
        trows.append((sid, i % 2))
    for i in range(30):
        for d in (1, 2):
            sid = f"cp-{i:03d}-{d}"
            crows.append((sid, i % 2))
            man.append(f"cptac_brca/01BR{i:03d}/st/se/{sid}.dcm,0.25")
    for s, y in trows + crows:
        emb[s] = (rng.normal(size=8) + y * 1.5).astype(np.float32)
    (wl / "TCGA-BRCA/labels/pik3ca_mutation.csv").write_text("slide_id,label\n" + "".join(f"{s},{y}\n" for s, y in trows))
    (wl / "CPTAC-BRCA/labels/PIK3CA_mutation.csv").write_text("slide_id,label\n" + "".join(f"{s},{y}\n" for s, y in crows))
    (wl / "cptac_v1/manifests/cptac_brca_custom_list_of_wsis.csv").write_text("\n".join(man) + "\n")
    for sub in ("titan", "src01_keep15"):
        for cohort, rows, key in (("TCGA-BRCA", trows, "tcga_v1"), ("CPTAC-BRCA", crows, "cptac_v1")):
            d = root / "caches/wsi_eaf" / key / sub / cohort
            d.mkdir(parents=True)
            if sub == "src01_keep15" and cohort == "CPTAC-BRCA" and eaf_test_missing:
                continue
            for s, _ in rows:
                (d / f"{s}.npyd").write_text("")
    return root, emb


def _head(X_tr, y_tr, X_val, y_val, seed):
    w = X_tr[y_tr == 1].mean(0) - X_tr[y_tr == 0].mean(0)
    return lambda X: 1 / (1 + np.exp(-(X @ w) / max(1.0, np.linalg.norm(w))))


def _args(root, *extra):
    return mod.build_parser().parse_args(["--data-root", str(root), "--tasks", TID, "--seeds", "42", "--n-bootstrap", "30",
                                          "--device", "cpu", *extra])


def test_dry_run_missing_eaf_cache_writes_nothing(tmp_path, capsys):
    root, _ = _build(tmp_path, eaf_test_missing=True)
    assert mod.evaluate(_args(root, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "representation_cache_missing" in out and "EXCLUDED" in out and "label_equivalence=uncertain" in out
    assert not (root / "results").exists()


def test_full_run_out_root_and_markers(tmp_path):
    root, emb = _build(tmp_path)
    out_root = tmp_path / "scratch"
    rc = mod.evaluate(_args(root, "--out-root", str(out_root)), load_embedding=lambda d, s: emb[s], head_fit=_head)
    assert rc == 0
    runs = list((out_root / "external_v1_paper").iterdir())
    assert len(runs) == 1 and runs[0].name.endswith("__full_vs_eaf_keep15")
    done = json.loads((runs[0] / "RUN_COMPLETE.json").read_text())
    assert done["audit_ok"] is True and done["n_tasks_run"] == 1 and done["seeds"] == [42]
    assert not (root / "results").exists()      # nothing leaks into the data root when --out-root is given


def test_default_out_dir_under_data_root(tmp_path):
    root, emb = _build(tmp_path)
    mod.evaluate(_args(root, "--classifiers", "logreg"), load_embedding=lambda d, s: emb[s], head_fit=None)
    assert list((root / "results/wsi_evaluation/tcga_cptac_external/external_v1_paper").glob("*__full_vs_eaf_keep15/RUN_COMPLETE.json"))


def test_no_runnable_task_returns_2(tmp_path):
    root, emb = _build(tmp_path, eaf_test_missing=True)
    assert mod.evaluate(_args(root)) == 2
    assert not (root / "results").exists()


def test_abort_marker_and_reraise(tmp_path):
    root, emb = _build(tmp_path)
    out_root = tmp_path / "scratch"

    def boom(d, s):
        raise SystemExit("gpu died")
    with pytest.raises(SystemExit):
        mod.evaluate(_args(root, "--out-root", str(out_root), "--classifiers", "logreg"), load_embedding=boom)
    run = next((out_root / "external_v1_paper").iterdir())
    assert (run / "RUN_ABORTED.json").exists() and not (run / "RUN_COMPLETE.json").exists()


def test_unknown_task_and_same_representation_rejected(tmp_path):
    root, _ = _build(tmp_path)
    with pytest.raises(SystemExit):
        mod.evaluate(mod.build_parser().parse_args(["--data-root", str(root), "--tasks", "nope", "--dry-run"]))
    with pytest.raises(SystemExit):
        mod.evaluate(mod.build_parser().parse_args(["--data-root", str(root), "--representation", "full", "--dry-run"]))

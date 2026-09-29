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
                                          "--device", "cpu", "--tcga-label-source", "standard", *extra])


def test_dry_run_missing_eaf_cache_writes_nothing(tmp_path, capsys):
    root, _ = _build(tmp_path, eaf_test_missing=True)
    assert mod.evaluate(_args(root, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "representation_cache_missing" in out and "EXCLUDED" in out and "label_equivalence=partially_equivalent" in out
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


# ------------------------------------------------------------ recompute mode

import hashlib  # noqa: E402
import shutil  # noqa: E402

import pandas as pd  # noqa: E402

_MT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "make_external_main_table.py"


def _tree_hash(d):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(d).iterdir())}


def _source_run(tmp_path):
    root, emb = _build(tmp_path)
    out_root = tmp_path / "scratch"
    assert mod.evaluate(_args(root, "--out-root", str(out_root)), load_embedding=lambda d, s: emb[s], head_fit=_head) == 0
    return next((out_root / "external_v1_paper").iterdir()), out_root


def _rc(src, out, *extra):
    return mod.main(["--recompute-summary", str(src), "--out-run-dir", str(out), *extra])


def test_full_run_writes_joint_flags_and_macro_columns(tmp_path):
    src, _ = _source_run(tmp_path)
    done = json.loads((src / "RUN_COMPLETE.json").read_text())
    assert done["joint_bootstrap_ok"] is True and done["label_equivalence_ok"] is None
    ms = pd.read_csv(src / "macro_summary.csv")
    assert set(ms["ci_method"]) == {"joint_cohort_patient_bootstrap"}
    assert {"n_bootstrap_valid", "n_bootstrap_dropped", "bootstrap_joint_ok"} <= set(ms.columns)
    assert (ms["n_bootstrap_valid"] + ms["n_bootstrap_dropped"] == 30).all()


def test_recompute_does_not_touch_source_and_reproduces_task_rows(tmp_path):
    src, out_root = _source_run(tmp_path)
    before = _tree_hash(src)
    out = out_root / "external_v1_paper" / "20990101T000000Z__full_vs_eaf_keep15__joint_bootstrap_v2"
    assert _rc(src, out, "--label-equivalence-ok", "true", "--recompute-reason", "unit") == 0
    assert _tree_hash(src) == before                                   # source untouched
    for f in ("predictions.csv", "task_results.csv", "exclusions.csv", "coverage.csv", "external_split_audit.csv", "run_provenance.json",
              "paired_deltas.csv", "macro_summary.csv", "RUN_COMPLETE.json"):
        assert (out / f).is_file(), f
    for f in ("predictions.csv", "task_results.csv", "exclusions.csv", "coverage.csv", "external_split_audit.csv"):
        assert (out / f).read_bytes() == (src / f).read_bytes()
    a, b = pd.read_csv(src / "paired_deltas.csv"), pd.read_csv(out / "paired_deltas.csv")
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-12)
    done = json.loads((out / "RUN_COMPLETE.json").read_text())
    assert done["joint_bootstrap_ok"] is True and done["label_equivalence_ok"] is True
    prov = json.loads((out / "run_provenance.json").read_text())["recompute"]
    assert prov["source_run"] == str(src) and prov["recompute_reason"] == "unit" and "git_sha" in prov
    assert prov["task_level_rows_identical_to_source"] is True and prov["shared_draw_verified"] is True
    ms = pd.read_csv(out / "macro_summary.csv")
    assert set(ms["ci_method"]) == {"joint_cohort_patient_bootstrap"} and ms["bootstrap_joint_ok"].all()
    # main table builder works on the new run dir
    spec = importlib.util.spec_from_file_location("make_external_main_table_for_test", _MT_PATH)
    mt = importlib.util.module_from_spec(spec)
    sys.modules["make_external_main_table_for_test"] = mt
    spec.loader.exec_module(mt)
    assert mt.main(["--run-dir", str(out)]) == 0
    assert (out / "main_table.csv").is_file() and not (src / "main_table.csv").exists()


def test_recompute_label_equivalence_default_is_null(tmp_path):
    src, out_root = _source_run(tmp_path)
    out = out_root / "r1"
    assert _rc(src, out) == 0
    assert json.loads((out / "RUN_COMPLETE.json").read_text())["label_equivalence_ok"] is None


def test_recompute_refuses_incomplete_aborted_and_existing_out(tmp_path):
    src, out_root = _source_run(tmp_path)
    inc = tmp_path / "inc"
    shutil.copytree(src, inc)
    (inc / "RUN_COMPLETE.json").unlink()
    assert _rc(inc, out_root / "o1") == 2 and not (out_root / "o1").exists()
    ab = tmp_path / "ab"
    shutil.copytree(src, ab)
    (ab / "RUN_ABORTED.json").write_text("{}")
    assert _rc(ab, out_root / "o2") == 2 and not (out_root / "o2").exists()
    (out_root / "o3").mkdir()
    with pytest.raises(FileExistsError):
        _rc(src, out_root / "o3")
    assert _rc(src, src) == 2


def test_recompute_fails_loudly_if_task_level_rows_differ(tmp_path):
    src, out_root = _source_run(tmp_path)
    bad = tmp_path / "bad"
    shutil.copytree(src, bad)
    df = pd.read_csv(bad / "paired_deltas.csv")
    df.loc[df["metric"] == "auroc", "ci_low"] += 0.01
    df.to_csv(bad / "paired_deltas.csv", index=False)
    out = out_root / "o4"
    assert _rc(bad, out) == 2
    assert (out / "RUN_ABORTED.json").exists() and not (out / "RUN_COMPLETE.json").exists()


def test_cli_flag_default_and_override(tmp_path, capsys):
    root, _ = _build(tmp_path)
    base = ["--data-root", str(root), "--tasks", TID, "--seeds", "42", "--n-bootstrap", "30", "--device", "cpu", "--dry-run"]
    assert mod.build_parser().parse_args(base).tcga_label_source is None            # default = value in the config
    with pytest.raises(SystemExit):
        mod.build_parser().parse_args(base + ["--tcga-label-source", "bogus"])
    assert mod.evaluate(mod.build_parser().parse_args(base + ["--tcga-label-source", "standard"])) == 0
    out = capsys.readouterr().out
    assert "tcga_label_source=standard" in out and "ELIGIBLE" in out
    # config default (cptac_harmonized): harmonized root absent in this synthetic root -> excluded, standard labels NOT used
    assert mod.evaluate(mod.build_parser().parse_args(base)) == 0
    out = capsys.readouterr().out
    assert "tcga_label_source=cptac_harmonized" in out and "EXCLUDED" in out and "labels_missing" in out
    assert not (root / "results").exists()

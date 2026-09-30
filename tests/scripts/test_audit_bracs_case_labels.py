from __future__ import annotations

import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

from src.wsi_pipeline import bracs_case_audit as ba
from tests.helpers.no_gpu import forbid_gpu

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "audit_bracs_case_labels.py"
spec = importlib.util.spec_from_file_location("audit_bracs_case_labels", MODULE_PATH)
mod = importlib.util.module_from_spec(spec)
sys.modules["audit_bracs_case_labels"] = mod
spec.loader.exec_module(mod)  # type: ignore[union-attr]

T = "slidelevel_coarse"


def _rows(disjoint=True):
    # case A: 3 slides labels 0,0,1 (disagree); B: 2 slides 2,2 (agree); C: single slide 1
    spec_ = [("A", "s1", "0"), ("A", "s2", "0"), ("A", "s3", "1"), ("B", "s4", "2"), ("B", "s5", "2"), ("C", "s6", "1")]
    rows = []
    for i, (c, s, l) in enumerate(spec_):
        r = {"case_id": c, "slide_id": s, T: l}
        for f in range(2):
            r[f"fold_{f}"] = "test" if (c == "A" and f == 0) or (c == "B" and f == 1) or (c == "C" and f == 0) else "train"
        rows.append(r)
    if not disjoint:
        rows[1]["fold_0"] = "train"  # A split across train/test in fold_0
    return rows


def test_disjoint_and_violation():
    assert ba.case_disjointness(_rows())["case_disjoint"] is True
    cd = ba.case_disjointness(_rows(False))
    assert cd["case_disjoint"] is False and cd["violations"] == [("fold_0", "A")] and cd["per_fold"] == {"fold_0": 1, "fold_1": 0}
    rows = {r["case_id"]: r for r in ba.case_audit_rows(_rows(False), T, T)}
    assert rows["A"]["split_across_train_test_in_any_fold"] and rows["A"]["folds_with_train_test_split"] == "fold_0"


def test_label_disagreement_and_multislide_stats():
    car = {r["case_id"]: r for r in ba.case_audit_rows(_rows(), T, T)}
    assert car["A"]["n_distinct_labels"] == 2 and car["A"]["label_multiset"] == "Atypical:2|Benign:1"
    assert abs(car["A"]["majority_label_share"] - 2 / 3) < 1e-6 and car["B"]["n_distinct_labels"] == 1
    s = {(r["section"], r["key"]): r["value"] for r in ba.summary_rows(_rows(), T, T)}
    assert s[("overview", "n_cases")] == 3 and s[("overview", "n_cases_multi_slide")] == 2
    assert s[("overview", "n_cases_with_label_disagreement")] == 1 and s[("overview", "n_slides_in_disagreeing_cases")] == 3
    assert s[("disagreement_pattern_cases", "Atypical+Benign")] == 1
    assert s[("n_slides_per_case", "1")] == 1 and s[("n_slides_per_case", "3")] == 1
    assert s[("test_slides_disagreeing", "fold_0")].startswith("3/4 slides")


def test_per_fold_roles():
    car = {r["case_id"]: r for r in ba.case_audit_rows(_rows(), T, T)}
    assert car["A"]["roles_fold_0"] == "s1=test|s2=test|s3=test" and car["A"]["roles_fold_1"] == "s1=train|s2=train|s3=train"


def test_breakdown_agreeing_vs_disagreeing():
    def p(s, c, y, pred, rep):
        sc = ["0.1", "0.1", "0.1"]
        sc[pred] = "0.8"
        return {"task": T, "representation": rep, "sample_id": s, "case_id": c, "y_true": str(y), "y_score": ";".join(sc)}
    rows = []
    for rep, preds in (("full", [0, 0, 0, 2]), ("eaf_keep15", [0, 1, 1, 2])):
        for (s, c, y), pr in zip([("s1", "A", 0), ("s2", "A", 1), ("s3", "A", 1), ("s4", "B", 2)], preds):
            rows.append(p(s, c, y, pr, rep))
    b = {r["group"]: r for r in ba.breakdown(rows, {"A"}, T)}
    assert b["disagreeing_cases"]["n_slides"] == 3 and b["agreeing_cases"]["n_slides"] == 1
    assert abs(b["disagreeing_cases"]["acc_full"] - 1 / 3) < 1e-6 and abs(b["disagreeing_cases"]["acc_eaf_keep15"] - 1.0) < 1e-6
    assert abs(b["all"]["delta_acc"] - 0.5) < 1e-6
    assert abs(b["disagreeing_cases"]["weighted_delta_acc_contribution"] + b["agreeing_cases"]["weighted_delta_acc_contribution"] - b["all"]["delta_acc"]) < 1e-6


def test_end_to_end_synthetic_root_and_no_overwrite(tmp_path, monkeypatch):
    with forbid_gpu(monkeypatch):
        root = tmp_path / "root"
        for task in mod.TASKS:
            d = root / mod.SPLITS_REL / task
            d.mkdir(parents=True)
            with open(d / "k=all.tsv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["case_id", "slide_id", task, "fold_0", "fold_1"], delimiter="\t")
                w.writeheader()
                for r in _rows():
                    w.writerow({"case_id": r["case_id"], "slide_id": r["slide_id"], task: r[T], "fold_0": r["fold_0"], "fold_1": r["fold_1"]})
        out = mod.run(root, tmp_path / "norun", tmp_path / "out", stamp="t1")
        assert (out / "bracs_case_label_audit.csv").exists() and (out / "bracs_case_label_summary.csv").exists()
        assert len(list(csv.DictReader(open(out / "bracs_case_label_audit.csv")))) == 6
        try:
            mod.run(root, tmp_path / "norun", tmp_path / "out", stamp="t1")
            raise AssertionError("must not overwrite")
        except FileExistsError:
            pass


def test_cpu_only_guard_no_torch():
    code = ("import sys, os; sys.path.insert(0, %r); import runpy; "
            "import importlib.util as u; s=u.spec_from_file_location('m', %r); m=u.module_from_spec(s); s.loader.exec_module(m); "
            "assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['EAF_CPU_ONLY']=='1'; assert 'torch' not in sys.modules")
    root = str(MODULE_PATH.parents[2])
    r = subprocess.run([sys.executable, "-c", code % (root, str(MODULE_PATH))], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

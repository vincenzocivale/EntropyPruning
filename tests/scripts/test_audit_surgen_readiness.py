"""Synthetic tests for scripts/evaluation/audit_surgen_readiness.py (CPU-only; fake CZI backend; tmp_path only)."""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.helpers.no_gpu import forbid_gpu
from tests.wsi_pipeline.test_czi_reader import FakeBackend, FakeDoc, Rect, make_czi_file, metadata_dict

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "audit_surgen_readiness.py"
spec = importlib.util.spec_from_file_location("audit_surgen_readiness", MODULE_PATH)
mod = importlib.util.module_from_spec(spec)
sys.modules["audit_surgen_readiness"] = mod
spec.loader.exec_module(mod)  # type: ignore[union-attr]

from src.wsi_pipeline import czi_reader as cr  # noqa: E402

THR = mod.DEFAULT_THRESHOLDS


@pytest.fixture(autouse=True)
def _reset_backend():
    cr.set_backend(None)
    yield
    cr.set_backend(None)


# ------------------------------------------------------------------------------------------ helpers


def _sid(i: int) -> str:
    return f"SR386_40X_HE_T{i:03d}_01"


def _write_tsv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join("\t".join(str(x) for x in r) for r in [header, *rows]) + "\n")


def build_store(root: Path, n: int = 40, os_event_all_one: bool = True, drop_raw: tuple[int, ...] = ()) -> dict:
    """Synthetic SR386 store: n cases (ids 1..n, slides T001..), 5-fold splits, labels csv, fake .czi files."""
    rng = np.random.default_rng(0)
    wsi = root / mod.RAW_REL
    wsi.mkdir(parents=True)
    for i in range(1, n + 1):
        if i not in drop_raw:
            make_czi_file(wsi / f"{_sid(i)}.czi")
    days = rng.integers(30, 2000, size=n)
    labels = []
    for i in range(1, n + 1):
        dead = i % 3 != 0  # every third patient alive
        labels.append({"case_id": f"{i:03d}", "died_within_5_years": int(dead and days[i - 1] < 1826),
                       "days_till_death": str(days[i - 1]) if dead else "Alive",
                       "braf_mutant_status": "M (V600E)" if i % 8 == 0 else "WT", "mmr_loss_binary": int(i % 5 == 0),
                       "kras_ex_2": "M (G12D)" if i % 4 == 0 else "WT", "kras_ex_3": "WT", "kras_codon_117": "FAIL" if i == 4 else "WT",
                       "nras_ex_2": "WT", "nras_ex_3": "WT"})
    lp = root / mod.LABELS_REL
    lp.parent.mkdir(parents=True, exist_ok=True)
    with open(lp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(labels[0]))
        w.writeheader()
        w.writerows(labels)
    folds = lambda idx: ["test" if idx % 5 == f else "train" for f in range(5)]  # noqa: E731
    fold_hdr = [f"fold_{k}" for k in range(5)]
    for task in ("braf_mutant_binary", "mmr_loss_binary", "ras_mutant_binary", "died_within_5_years"):
        rows = []
        for i in range(1, n + 1):
            lab = labels[i - 1]
            if task == "braf_mutant_binary":
                y = int(lab["braf_mutant_status"] != "WT")
            elif task == "mmr_loss_binary":
                y = lab["mmr_loss_binary"]
            elif task == "died_within_5_years":
                y = lab["died_within_5_years"]
            else:
                y = 0 if lab["kras_codon_117"] == "FAIL" else int(lab["kras_ex_2"] != "WT")
            # official ids: case_id lost its leading zeros, slide_id keeps them
            rows.append([str(i), _sid(i), y, *folds(i)])
        _write_tsv(root / mod.SPLIT_REL / task / "k=all.tsv", ["case_id", "slide_id", task, *fold_hdr], rows)
    os_rows, k = [], 0
    for i in range(1, n + 1):
        if labels[i - 1]["days_till_death"] == "Alive":
            continue
        ev = 1 if os_event_all_one else int(i % 2)
        os_rows.append([str(i), _sid(i), ev, labels[i - 1]["days_till_death"], 4 + (k % 4), *folds(k)])
        k += 1
    _write_tsv(root / mod.SPLIT_REL / "OS" / "k=all.tsv", ["case_id", "slide_id", "OS_event", "OS_days", "OS", *fold_hdr], os_rows)
    return {"labels": labels, "n_os": len(os_rows)}


def fake_backend():
    def doc_for(_path):
        return FakeDoc(Rect(-8, 0, 40000, 20000), metadata_dict("1.1E-07", "1.1E-07"), {1.0: 30, 2.0: 8, 4.0: 2})

    class _B:
        def open_czi(self, path):
            outer = FakeBackend(doc_for(path))
            return outer.open_czi(path)

    return _B()


# ---------------------------------------------------------------------------------------------- unit


def test_map_split_to_raw_exact_only_reports_duplicates_missing_ambiguous(tmp_path):
    a, b = tmp_path / "x" / "S1.czi", tmp_path / "y" / "S1.czi"
    raw = {"S1": [a, b], "S2": [tmp_path / "S2.czi"], "s3": [tmp_path / "s3.czi"], "S9": [tmp_path / "S9.czi"]}
    mp = mod.map_split_to_raw(["S1", "S2", "S3", "S2", "S4"], raw)
    assert mp["ambiguous"] == ["S1"]                      # two raw files with the same stem: never resolved silently
    assert mp["mapped"] == ["S2"]
    assert sorted(mp["missing_raw"]) == ["S3", "S4"]      # 'S3' != 's3': no case-insensitive fuzzy matching
    assert mp["duplicate_split_slide_ids"] == ["S2"]
    assert mp["n_rows"] == 5 and mp["n_unique_slide_ids"] == 4


def test_discover_raw_and_case_parsing(tmp_path):
    (tmp_path / "SR386_40X_HE_T001_01.czi").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("x")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "SR386_40X_HE_T001_01.czi").write_bytes(b"")
    idx, others = mod.discover_raw(tmp_path)
    assert len(idx["SR386_40X_HE_T001_01"]) == 2 and [p.name for p in others] == ["notes.txt"]
    assert mod.case_from_slide_id("SR386_40X_HE_T072_01") == "072" and mod.case_from_slide_id("weird") is None


def test_fold_summary_each_case_tested_once_and_violations():
    rows = [{"case_id": str(i), **{f"fold_{k}": ("test" if i % 3 == k else "train") for k in range(3)}} for i in range(9)]
    fs = mod.fold_summary(rows)
    assert fs["each_case_tested_exactly_once"] and [f["n_test"] for f in fs["per_fold"]] == [3, 3, 3]
    rows[0]["fold_1"] = "test"                                  # tested twice
    rows[1]["fold_0"] = rows[1]["fold_1"] = rows[1]["fold_2"] = "train"  # never tested
    fs2 = mod.fold_summary(rows)
    assert not fs2["each_case_tested_exactly_once"] and fs2["cases_tested_multiple_times"] == 1 and fs2["cases_tested_zero_times"] == 1
    rows[2]["fold_0"] = "val"
    assert mod.fold_summary(rows)["unexpected_values"] == ["val"]


@pytest.mark.parametrize("counts,expected", [({"0": 90, "1": 9}, "excluded"), ({"0": 90, "1": 10}, "secondary_low_power"),
                                             ({"0": 90, "1": 19}, "secondary_low_power"), ({"0": 90, "1": 20}, "primary")])
def test_eligibility_classification_frozen_rules(counts, expected):
    assert mod.eligibility_preview("binary_classification", counts, THR)[0] == expected


@pytest.mark.parametrize("events,expected", [(19, "excluded"), (20, "secondary_low_power"), (39, "secondary_low_power"), (40, "primary"), (144, "primary")])
def test_eligibility_survival_frozen_rules(events, expected):
    assert mod.eligibility_preview("survival", {"events": events}, THR)[0] == expected
    assert mod.eligibility_preview("binary_classification", {"1": 5}, THR)[0] == "excluded"  # single class


def test_os_uncensored_detection():
    assert mod.os_uncensored_flag([1, 1, 1.0])["uncensored"] is True
    fl = mod.os_uncensored_flag([1, 0, 1])
    assert fl["uncensored"] is False and fl["n_censored"] == 1 and fl["n_events"] == 2
    assert mod.os_uncensored_flag([])["uncensored"] is False


def test_os_metric_degeneracy_uno_equals_harrell_and_ibs_is_plain_brier():
    rng = np.random.default_rng(3)
    t = rng.integers(20, 2000, size=120).astype(float)
    e = np.ones(120, dtype=bool)
    folds = [np.arange(120) % 5 == k for k in range(5)]
    out = mod.os_metric_degeneracy(t, e, folds)
    assert out["uncensored"] and out["G_identically_one"]
    assert out["max_abs_diff_harrell_uno"] < 1e-12
    assert out["max_abs_diff_uno_q75_vs_restricted_harrell"] < 1e-12  # Uno with tau = restricted Harrell
    assert out["max_abs_diff_ibs_repo_vs_plain"] is not None and out["max_abs_diff_ibs_repo_vs_plain"] < 1e-12
    assert all(r["abs_diff"] < 1e-12 for r in out["per_fold_noisy_oracle"])
    oracle = next(r for r in out["in_sample_pooled"] if r["risk"] == "oracle_neg_time")
    assert oracle["harrell"] == pytest.approx(1.0)


def test_os_metric_degeneracy_breaks_with_censoring_control():
    """Control: with genuine censoring G != 1, so the degeneracy check must not report identical G."""
    rng = np.random.default_rng(4)
    t = rng.integers(20, 2000, size=100).astype(float)
    e = rng.random(100) > 0.4
    out = mod.os_metric_degeneracy(t, e, [np.arange(100) % 5 == k for k in range(5)])
    assert not out["uncensored"] and not out["G_identically_one"] and out["km_censoring_G_min"] < 1.0


def test_label_consistency_ras_failed_assay_rule():
    labels = {1: {"kras_ex_2": "M (G12D)", "kras_ex_3": "WT", "kras_codon_117": "FAIL", "nras_ex_2": "WT", "nras_ex_3": "WT"},
              2: {"kras_ex_2": "WT", "kras_ex_3": "WT", "kras_codon_117": "WT", "nras_ex_2": "WT", "nras_ex_3": "WT"}}
    rows = [{"case_id": "1", "ras_mutant_binary": "0"}, {"case_id": "2", "ras_mutant_binary": "0"}]
    lc = mod.label_consistency("ras_mutant_binary", rows, labels)
    assert lc["n_mismatch"] == 1 and lc["n_mismatch_under_fail_forces_zero_rule"] == 0


def test_slide_blockers_truncated_and_flags():
    m = {"open_ok": False, "error": "RuntimeError('Not enough data read at offset 5591205792 ...')", "file_size_bytes": 3757830144}
    assert mod.slide_blockers(m) == ["cannot_open", "truncated_file_suspected"]
    ok = {"open_ok": True, "mpp": None, "warnings": [], "is_multi_scene": True, "is_rgb_like": False, "mpp_isotropic": False}
    assert set(mod.slide_blockers(ok)) == {"missing_mpp", "multi_scene", "non_rgb_pixel_type", "anisotropic_mpp"}


def test_deterministic_sample():
    ids = [f"s{i:03d}" for i in range(427)]
    assert mod.deterministic_sample(ids, 5) == mod.deterministic_sample(list(reversed(ids)), 5)
    assert len(mod.deterministic_sample(ids, 5)) == 5 and mod.deterministic_sample(["a", "b"], 5) == ["a", "b"]


# ------------------------------------------------------------------------------------------ end to end


def test_end_to_end_dry_run_writes_only_inside_tmp_and_no_gpu(tmp_path, monkeypatch):
    root = tmp_path / "store"
    info = build_store(root, n=40, drop_raw=(39,))
    cr.set_backend(fake_backend())
    out = tmp_path / "out"
    before = sorted(p.name for p in tmp_path.iterdir())
    with forbid_gpu(monkeypatch):
        assert mod.main(["--root", str(root), "--out-dir", str(out), "--workers", "1"]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(before + ["out"])  # nothing else created/modified beside `out`
    assert not (root / "results").exists()

    audit = list(csv.DictReader(open(out / "surgen_readiness_audit.csv")))
    assert [r["task"] for r in audit] == list(mod.TASKS)
    need = {"dataset", "task", "task_type", "raw_available", "mapped_slides", "split_samples", "n_cases", "n_train_test_per_fold",
            "class_or_event_counts", "eligibility_preview", "reader_status", "blockers", "next_action"}
    assert need <= set(audit[0])
    by = {r["task"]: r for r in audit}
    assert by["braf_mutant_binary"]["mapped_slides"] == "39/40"             # slide 39 raw file removed -> missing_raw
    assert by["OS"]["task_type"] == "survival" and "survival_uncensored_selected_on_event" in by["OS"]["eligibility_preview"]
    assert json.loads(by["OS"]["class_or_event_counts"])["censored"] == 0
    assert "each case tested once=True" in by["mmr_loss_binary"]["n_train_test_per_fold"]

    man = list(csv.DictReader(open(out / "surgen_extraction_manifest.csv")))
    assert len(man) == 39 and {"slide_id", "case_id", "path", "format", "width", "height", "mpp", "n_levels", "est_tiles", "est_gb",
                               "tasks_using", "in_frozen_panel_tasks", "blockers"} <= set(man[0])
    row1 = next(r for r in man if r["slide_id"] == _sid(1))
    assert row1["format"] == "czi" and int(row1["width"]) == 40000 and float(row1["mpp"]) == pytest.approx(0.11)
    assert row1["case_id"] == "001" and row1["blockers"] == "" and int(row1["est_tiles"]) > 0
    assert "braf_mutant_binary" in row1["tasks_using"].split(";")

    res = json.loads((out / "surgen_readiness_audit.json").read_text())
    assert res["provenance"]["cpu_only"]["torch_imported"] is False or "torch" in sys.modules
    assert res["mapping_per_task"]["braf_mutant_binary"]["missing_raw"] == [_sid(39)]
    assert res["mapping_per_task"]["OS"]["case_id_leading_zero_stripped_rows"] > 0   # unpadded case ids in the split
    assert res["mapping_per_task"]["OS"]["case_id_vs_slide_id_disagree_rows"] == 0
    assert res["os_analysis"]["metric_degeneracy"]["G_identically_one"] is True
    assert res["os_analysis"]["metric_degeneracy"]["max_abs_diff_harrell_uno"] < 1e-12
    assert res["os_analysis"]["selection"]["n_alive_no_followup_date"] == 13
    assert res["os_analysis"]["selection"]["n_os_split_cases"] == info["n_os"]
    assert res["label_vs_split_consistency"]["OS"]["n_mismatch"] == 0
    assert res["label_vs_split_consistency"]["ras_mutant_binary"]["n_mismatch_under_fail_forces_zero_rule"] == 0
    assert res["compatibility"]["n_open_ok"] == 39 and res["compatibility"]["thumbnail_checks"][0]["ok"]
    assert all(t["shape"][0] <= 512 and t["shape"][1] <= 512 for t in res["compatibility"]["thumbnail_checks"])
    assert res["estimates"]["LABEL"].startswith("ESTIMATES")
    assert (out / "thumbnails").is_dir() and len(list((out / "thumbnails").glob("*.png"))) == 5


def test_end_to_end_without_reader_reports_blocker_not_crash(tmp_path, monkeypatch):
    root = tmp_path / "store"
    build_store(root, n=20)
    monkeypatch.setattr(mod.cr if hasattr(mod, "cr") else cr, "backend_available", lambda: False, raising=True)
    out = tmp_path / "out"
    mod.run(mod.argparse.Namespace(root=str(root), out_dir=str(out), czi_site_packages=[], workers=1, tissue_fraction=0.4, overwrite=False))
    audit = list(csv.DictReader(open(out / "surgen_readiness_audit.csv")))
    assert all(r["reader_status"] == "NO_CZI_READER_IMPORTABLE" and "CZI reader" in r["blockers"] for r in audit)
    assert all("reader_unavailable" in r["blockers"] for r in csv.DictReader(open(out / "surgen_extraction_manifest.csv")))


def test_refuses_to_overwrite_existing_output(tmp_path):
    root = tmp_path / "store"
    build_store(root, n=10)
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    cr.set_backend(fake_backend())
    with pytest.raises(SystemExit):
        mod.main(["--root", str(root), "--out-dir", str(out), "--workers", "1"])
    assert (out / "keep.txt").read_text() == "x"


def test_os_with_censoring_is_not_flagged_uncensored(tmp_path):
    root = tmp_path / "store"
    build_store(root, n=30, os_event_all_one=False)
    cr.set_backend(fake_backend())
    out = tmp_path / "out"
    mod.main(["--root", str(root), "--out-dir", str(out), "--workers", "1"])
    res = json.loads((out / "surgen_readiness_audit.json").read_text())
    assert res["os_analysis"]["uncensored_detection"]["uncensored"] is False

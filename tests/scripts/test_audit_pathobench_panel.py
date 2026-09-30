from __future__ import annotations

import csv
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "audit_pathobench_panel.py"
spec = importlib.util.spec_from_file_location("audit_pathobench_panel", MODULE_PATH)
mod = importlib.util.module_from_spec(spec)
sys.modules["audit_pathobench_panel"] = mod
spec.loader.exec_module(mod)  # type: ignore[union-attr]

from src.wsi_pipeline import pathobench_panel_audit as pa

SPLITS = Path(pa.SPLITS_REL)
DS = Path(pa.DS_REL)


def _write_split(root: Path, family: str, task: str, header: list[str], rows: list[list[str]], cfg: str = "") -> None:
    d = root / SPLITS / family / task
    d.mkdir(parents=True, exist_ok=True)
    (d / "k=all.tsv").write_text("\n".join("\t".join(r) for r in [header, *rows]) + "\n")
    (d / "config.yaml").write_text(cfg or f"task_col: {task}\ntask_type: classification\n")


def _kfold_rows(labels: list[str], k: int = 5, cases: list[str] | None = None) -> list[list[str]]:
    rows = []
    for i, lab in enumerate(labels):
        case = cases[i] if cases else f"c{i}"
        rows.append([case, f"s{i}", lab] + ["test" if i % k == f else "train" for f in range(k)])
    return rows


def _entry(d: Path, sid: str, files: tuple[str, ...], revision: str | None = None, complete: bool = True) -> None:
    e = d / f"{sid}.npyd"
    e.mkdir(parents=True)
    meta = {"slide_id": sid, "complete": complete}
    if revision:
        meta["spec_json"] = json.dumps({"model_revision": revision})
    (e / "metadata.json").write_text(json.dumps(meta))
    for f in files:
        (e / f).write_bytes(b"x")


def _caches(root: Path, key: str, slides: list[str], eaf_wsi: bool = False, skip_titan: tuple[str, ...] = ()) -> None:
    for s in slides:
        _entry(root / "caches/tile_eaf" / key / pa.FULL_TILE_SUBDIR, s, ("tile_embeddings.npy", "coords.npy"), pa.FULL_TILE_REVISION)
        _entry(root / "caches/tile_eaf" / key / pa.TILE_EAF_SUBDIR, s, ("tile_embeddings.npy", "coords.npy"), pa.PRUNED_REVISION)
        if s not in skip_titan:
            _entry(root / "caches/wsi_eaf" / key / pa.FULL_TITAN_SUBDIR, s, ("slide_embedding.npy",))
        if eaf_wsi:
            _entry(root / "caches/wsi_eaf" / key / pa.EAF_WSI_SUBDIR, s, ("slide_embedding.npy",))


def _mhr(root: Path, n: int = 40, extra_raw: int = 2) -> list[str]:
    labels = [str(i % 2) for i in range(n)]
    rows = [[f"{1000 + i}", f"{1000 + i}", labels[i]] + ["test" if i % 5 == f else "train" for f in range(5)] for i in range(n)]
    for t in ("BAP1_mutation", "PBRM1_mutation", "SETD2_mutation"):
        _write_split(root, "mut-het-rcc", t, ["case_id", "slide_id", t] + [f"fold_{f}" for f in range(5)], rows)
    raw = root / DS / "mut_het_rcc_v1/wsi/train"
    raw.mkdir(parents=True)
    ids = [f"{1000 + i}" for i in range(n)]
    for s in ids + [f"extra{j}" for j in range(extra_raw)]:
        (raw / f"{s}.svs").write_bytes(b"x")
    return ids


def _analyze(header, rows, task_col, cfg=None):
    return pa.analyze_split(header, [dict(zip(header, r)) for r in rows], task_col, cfg)


def _by_task(rep: dict, dataset: str, task: str) -> dict:
    return next(r for r in rep["tasks"] if r["dataset"] == dataset and r["task"] == task)


def test_analyze_split_folds_conflicts_and_leakage() -> None:
    header = ["case_id", "slide_id", "lab"] + [f"fold_{i}" for i in range(5)]
    # case A has 2 slides with conflicting labels; case A is leaky in fold_0 (slide a1 train, a2 test)
    rows = [
        ["A", "a1", "0", "train", "train", "train", "train", "test"],
        ["A", "a2", "1", "test", "train", "train", "train", "train"],
        ["B", "b1", "1", "test", "train", "train", "train", "train"],
        ["C", "c1", "0", "train", "test", "train", "train", "train"],
        ["D", "d1", "0", "train", "train", "test", "train", "train"],
        ["E", "e1", "1", "train", "train", "train", "test", "train"],
    ]
    st = _analyze(header, rows, "lab", "classification")
    assert st["n_folds"] == 5 and st["fold_semantics"] == "k_fold" and st["fold_partition_ok"] is True
    assert st["unique_cases"] == 5 and st["unique_slides"] == 6 and st["cases_with_several_slides"] == 1
    assert st["label_conflict_cases"] == ["A"]
    assert st["class_counts_cases"] == {"0": 3, "1": 3}  # A counted once per label
    assert st["n_folds_with_case_leakage"] >= 1
    assert st["task_type"] == "binary" and st["test_union_cases"] == 5


def test_monte_carlo_semantics_and_single_split() -> None:
    header = ["case_id", "slide_id", "lab"] + [f"fold_{i}" for i in range(50)]
    rows = [[f"c{i}", f"s{i}", str(i % 2)] + ["test" if (i + f) % 4 == 0 else "train" for f in range(50)] for i in range(20)]
    st = _analyze(header, rows, "lab", "classification")
    assert st["fold_semantics"] == "monte_carlo" and st["fold_partition_ok"] is None
    st1 = _analyze(["case_id", "slide_id", "lab", "fold_0"], [["a", "a", "0", "train"], ["b", "b", "1", "test"]], "lab", None)
    assert st1["fold_semantics"] == "single_split"


def test_eligibility_thresholds() -> None:
    def mk(minor_test: int, n_major: int = 60) -> str:
        # minority class 1 has exactly `minor_test` cases, all appear in a test fold
        labels = ["0"] * n_major + ["1"] * minor_test
        rows = _kfold_rows(labels)
        st = _analyze(["case_id", "slide_id", "lab"] + [f"fold_{i}" for i in range(5)], rows, "lab", None)
        return pa.eligibility_preview(st)[0]

    assert mk(9) == "excluded" and mk(10) == "secondary_low_power" and mk(19) == "secondary_low_power" and mk(20) == "primary"
    single = _analyze(["case_id", "slide_id", "lab", "fold_0"], [["a", "a", "0", "train"], ["b", "b", "0", "test"]], "lab", None)
    assert pa.eligibility_preview(single) == ("excluded", "single_class_in_test_union")

    def surv(events: int) -> str:
        header = ["case_id", "slide_id", "OS_event", "OS_days", "OS"] + [f"fold_{i}" for i in range(5)]
        rows = [[f"c{i}", f"s{i}", "1" if i < events else "0", str(100 + i), "1"] + ["test" if i % 5 == f else "train" for f in range(5)]
                for i in range(60)]
        st = _analyze(header, rows, "OS", "survival")
        assert st["time_unit"] == "days" and st["events_test_union"] == events
        return pa.eligibility_preview(st)[0]

    assert surv(19) == "excluded" and surv(20) == "secondary_low_power" and surv(39) == "secondary_low_power" and surv(40) == "primary"


def test_missing_split_task_reports_not_on_disk(tmp_path: Path) -> None:
    rep = pa.audit_pathobench_panel(tmp_path)
    r = _by_task(rep, "surgen_sr386", "OS")
    assert r["readiness"] == "BLOCKED_NO_OFFICIAL_SPLIT" and "does not exist" in r["notes"]
    assert len([x for x in rep["tasks"] if x["scope"] == "frozen_tranche"]) == 13


def test_ready_generatable_then_full_and_eaf(tmp_path: Path) -> None:
    ids = _mhr(tmp_path)
    _caches(tmp_path, "mut_het_rcc_v1", ids)
    rep = pa.audit_pathobench_panel(tmp_path)
    r = _by_task(rep, "mut_het_rcc", "PBRM1_mutation")
    assert r["readiness"] == "READY_FULL_ONLY_EAF_GENERATABLE", r["blocker"]
    assert r["n_missing_eaf_wsi"] == 40 and r["n_split_slides_missing_raw"] == 0 and r["n_raw_not_in_split"] == 2
    assert r["cache_full"] == "titan 40/40; tile 40/40" and r["cache_eaf"].startswith("tile_src02_keep15 40/40; wsi_src01_keep15 0/40")
    assert r["split_rows"] == 40 and r["n_folds"] == 5 and r["n_test"] == "8" and r["family"] == "molecular"
    assert [m["panel_status"] for m in pa.panel_manifest_rows(rep) if m["dataset"] == "mut_het_rcc"] == ["READY"] * 3
    ds = next(d for d in rep["datasets"] if d["dataset"] == "mut_het_rcc")
    assert ds["full_titan_valid"] == 40 and ds["missing_eaf_wsi_src01"] == 40 and "--cohorts ''" in ds["build_eaf_wsi_src01"]

    _caches_eaf = tmp_path / "caches/wsi_eaf/mut_het_rcc_v1" / pa.EAF_WSI_SUBDIR
    for s in ids:
        _entry(_caches_eaf, s, ("slide_embedding.npy",))
    rep = pa.audit_pathobench_panel(tmp_path)
    assert _by_task(rep, "mut_het_rcc", "BAP1_mutation")["readiness"] == "READY_FULL_AND_EAF"


def test_missing_and_invalid_caches_block(tmp_path: Path) -> None:
    ids = _mhr(tmp_path)
    _caches(tmp_path, "mut_het_rcc_v1", ids, skip_titan=(ids[3],))
    # a pruned entry with the wrong model revision must not count as valid
    bad = tmp_path / "caches/tile_eaf/mut_het_rcc_v1" / pa.TILE_EAF_SUBDIR / f"{ids[5]}.npyd"
    (bad / "metadata.json").write_text(json.dumps({"complete": True, "spec_json": json.dumps({"model_revision": "pruned:src00_keep15"})}))
    rep = pa.audit_pathobench_panel(tmp_path)
    r = _by_task(rep, "mut_het_rcc", "SETD2_mutation")
    assert r["readiness"] == "BLOCKED_FULL_TITAN_INCOMPLETE_1"
    assert r["n_missing_eaf_tile"] == 1
    ds = next(d for d in rep["datasets"] if d["dataset"] == "mut_het_rcc")
    assert ds["eaf_tile_pruned_invalid_present"] == 1


def test_missing_raw_blocks_mapping(tmp_path: Path) -> None:
    ids = _mhr(tmp_path)
    _caches(tmp_path, "mut_het_rcc_v1", ids)
    (tmp_path / DS / "mut_het_rcc_v1/wsi/train" / f"{ids[0]}.svs").unlink()
    r = _by_task(pa.audit_pathobench_panel(tmp_path), "mut_het_rcc", "BAP1_mutation")
    assert r["readiness"] == "BLOCKED_MAPPING_INCOMPLETE" and r["n_split_slides_missing_raw"] == 1


def test_ambiguous_raw_stem_is_flagged_not_forced(tmp_path: Path) -> None:
    ids = _mhr(tmp_path)
    _caches(tmp_path, "mut_het_rcc_v1", ids)
    other = tmp_path / DS / "mut_het_rcc_v1/wsi/test"
    other.mkdir(parents=True)
    (other / f"{ids[1]}.svs").write_bytes(b"different file")
    r = _by_task(pa.audit_pathobench_panel(tmp_path), "mut_het_rcc", "BAP1_mutation")
    assert r["readiness"] == "BLOCKED_MAPPING_AMBIGUOUS" and r["n_ambiguous_raw_ids"] == 1


def test_byte_identical_duplicate_is_not_ambiguous(tmp_path: Path) -> None:
    ids = _mhr(tmp_path)
    _caches(tmp_path, "mut_het_rcc_v1", ids)
    other = tmp_path / DS / "mut_het_rcc_v1/wsi/test"
    other.mkdir(parents=True)
    (other / f"{ids[1]}.svs").write_bytes(b"x")  # same content as the original copy
    r = _by_task(pa.audit_pathobench_panel(tmp_path), "mut_het_rcc", "BAP1_mutation")
    assert r["readiness"] == "READY_FULL_ONLY_EAF_GENERATABLE" and "byte-identical" in r["notes"]


def test_czi_zip_and_partial_download_codes(tmp_path: Path) -> None:
    _write_split(tmp_path, "sr386_", "OS", ["case_id", "slide_id", "OS_event", "OS_days", "OS"] + [f"fold_{i}" for i in range(5)],
                 [[f"{i}", f"SR386_40X_HE_T{i:03d}_01", str(i % 2), str(100 + i), "1"] + ["test" if i % 5 == f else "train" for f in range(5)] for i in range(50)],
                 cfg="task_col: OS\ntask_type: survival\nextra_cols:\n  - OS_event\n  - OS_days\n")
    czi = tmp_path / DS / "surgen_v1/wsi/SR386_WSIs"
    czi.mkdir(parents=True)
    for i in range(50):
        (czi / f"SR386_40X_HE_T{i:03d}_01.czi").write_bytes(b"x")
    _write_split(tmp_path, "dhmc_luad", "label", ["case_id", "slide_id", "label"] + [f"fold_{i}" for i in range(5)],
                 _kfold_rows(["0", "1"] * 10, cases=[f"DHMC_{i:04d}" for i in range(20)]))
    zdir = tmp_path / DS / "dhmc_luad_v1/wsi"
    zdir.mkdir(parents=True)
    with zipfile.ZipFile(zdir / "DHMC_wsi_1.zip", "w") as z:
        for i in range(20):
            z.writestr(f"DHMC_{i:04d}.tif", b"x")
    # split rows use s{i} slide ids here -> deliberately do NOT match the zip names
    _write_split(tmp_path, "panda", "isup_grade", ["case_id", "slide_id", "isup_grade", "fold_0"],
                 [[f"p{i}", f"p{i}", str(i % 3), "test" if i % 4 == 0 else "train"] for i in range(30)])
    pd = tmp_path / DS / "panda_v1/wsi/train_images"
    pd.mkdir(parents=True)
    for i in range(10):
        (pd / f"p{i}.tiff").write_bytes(b"x")
    rep = pa.audit_pathobench_panel(tmp_path)
    assert _by_task(rep, "surgen_sr386", "OS")["readiness"] == "BLOCKED_RAW_FORMAT_CZI_NO_READER"
    assert _by_task(rep, "surgen_sr386", "OS")["task_type"] == "survival"
    assert _by_task(rep, "dhmc_luad", "label")["readiness"] == "BLOCKED_RAW_ARCHIVE_NOT_EXTRACTED"
    p = _by_task(rep, "panda", "isup_grade")
    assert p["readiness"] == "BLOCKED_RAW_PARTIAL_DOWNLOAD" and p["fold_semantics"] == "single_split"
    assert p["candidate_extension"] == "candidate_extension" and "NOT benchmarkable" in p["candidate_extension_reason"]
    assert "surgen_sr386" not in {m["dataset"] for m in pa.panel_manifest_rows(rep) if m["panel_status"] == "READY"}


def test_dicom_probe_is_optional_and_case_only_without_it(tmp_path: Path) -> None:
    _write_split(tmp_path, "cptac_pda", "OS", ["case_id", "slide_id", "OS_event", "OS_days", "OS"] + [f"fold_{i}" for i in range(5)],
                 [["C3L-1", "C3L-1-21", "1", "10", "1", "test", "train", "train", "train", "train"]],
                 cfg="task_col: OS\ntask_type: survival\n")
    d = tmp_path / DS / "cptac_v1_ext/raw/cptac_pda/C3L-1/study/SM_1"
    d.mkdir(parents=True)
    (d / "a.dcm").write_bytes(b"x")
    r = _by_task(pa.audit_pathobench_panel(tmp_path), "cptac_pda", "OS")
    assert r["readiness"] == "BLOCKED_DICOM_SLIDE_MAPPING_UNRESOLVED" and "not run" in r["notes"]


def test_script_writes_only_new_files_and_manifest_has_13_rows(tmp_path: Path) -> None:
    root = tmp_path / "store"
    ids = _mhr(root)
    _caches(root, "mut_het_rcc_v1", ids)
    out = tmp_path / "out"
    assert mod.main(["--data-root", str(root), "--out-dir", str(out), "--no-registry"]) == 0
    assert {p.name for p in out.iterdir()} == {"pathobench_audit.csv", "panel_manifest_proposal.csv", "pathobench_datasets.csv", "pathobench_audit.json"}
    with (out / "pathobench_audit.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert set(pa.CSV_FIELDS) == set(rows[0])
    for col in ("dataset", "task", "task_type", "family", "raw_available", "mapped_slides", "split_samples", "overlap", "cache_full",
                "cache_eaf", "n_train", "n_val", "n_test", "n_folds", "fold_semantics", "grouping_unit", "readiness", "blocker",
                "eligibility_preview"):
        assert col in rows[0]
    with (out / "panel_manifest_proposal.csv").open() as fh:
        man = list(csv.DictReader(fh))
    assert len(man) == 13 and [m["panel_status"] for m in man].count("READY") == 3
    assert not any((root / "results").glob("**/*")), "audit must not write into the store"


def test_registry_task_matching() -> None:
    idx = [{"task_id": "t1", "split_source": f"{pa.SPLITS_REL}/bracs/slidelevel_fine/k=all.tsv", "pathobench_keys": ["bracs"], "columns": ["slidelevel_fine"]},
           {"task_id": "t2", "split_source": None, "pathobench_keys": ["sr386_"], "columns": ["OS", "os_surgen"], "task_type": "survival"}]
    assert pa.match_registry_task(idx, "bracs", "slidelevel_fine")[0] == "t1"
    assert pa.match_registry_task(idx, "sr386_", "OS")[0] == "t2"
    assert pa.match_registry_task(idx, "sr386_", "nope") == ("", None)

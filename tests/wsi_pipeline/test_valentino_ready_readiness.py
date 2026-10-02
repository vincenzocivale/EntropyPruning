"""Synthetic tests for VALENTINO + already-ready dataset readiness (CPU-only; tmp_path only; never the real store)."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import struct
import sys
from pathlib import Path

import pytest

from src.wsi_pipeline import valentino_ready_readiness as vr
from src.wsi_pipeline.pathobench_readiness import ReadinessError, sha256_file, validate_task_row, write_manifest
from tests.helpers.no_gpu import forbid_gpu

WSI, TILE = "a" * 64, "b" * 64
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "prepare_valentino_ready_readiness.py"


@pytest.fixture(autouse=True)
def _nogpu(monkeypatch):
    with forbid_gpu(monkeypatch):
        yield


# ------------------------------------------------------------------------------------------ synthetic store


def npyd(d: Path, sid: str, meta: dict):
    p = d / f"{sid}.npyd"
    p.mkdir(parents=True, exist_ok=True)
    (p / "metadata.json").write_text(json.dumps(meta))


def write_split(path: Path, rows, label_cols, n_folds=5):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["case_id", "slide_id", *label_cols, *[f"fold_{i}" for i in range(n_folds)]])
        for k, (case, slide, labels) in enumerate(rows):
            w.writerow([case, slide, *labels, *["test" if k % n_folds == i else "train" for i in range(n_folds)]])


def make_czi(path: Path, valid=True):
    data = bytearray(256)
    data[0:10] = b"ZISRAWFILE"
    struct.pack_into("<Q", data, 84, 128 if valid else 10**9)
    data[128:143] = b"ZISRAWDIRECTORY"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(data))


def make_store(root: Path, *, mixed_sha=False, tamper_split=False, n_bad_czi=1, skipped=False):
    splits = root / vr.SPLITS_REL
    recorded = {}
    for name, spec in vr.READY_DATASETS.items():
        ck = spec["cache_key"]
        ids = [f"{name[:2]}{i:03d}" for i in range(6)]
        for i, s in enumerate(ids):
            (root / spec["raw_rel"] / "train").mkdir(parents=True, exist_ok=True)
            (root / spec["raw_rel"] / "train" / f"{s}{spec['ext']}").write_bytes(b"x")
            npyd(root / "caches/tile_eaf" / ck / "conch_v15", s, {"case_id": f"c{s}", "n_tiles": 100 + i, "complete": True})
            npyd(root / "caches/wsi_eaf" / ck / "titan", s, {"complete": True, "slide_id": s})
            sha = "c" * 64 if (mixed_sha and i == 0) else WSI
            npyd(root / "caches/wsi_eaf" / ck / "src01_keep15", s, {"complete": True, "n_tiles": 15, "wsi_checkpoint_sha256": sha})
        eaf = root / "caches/wsi_eaf" / ck / "src01_keep15"
        (eaf / "export_provenance.json").write_text(json.dumps({
            "tile_checkpoint": {"sha256": TILE, "registry_sha256": TILE}, "wsi_distilled_checkpoint": {"sha256": WSI, "registry_sha256": WSI},
            "wsi_forecaster_checkpoint": {"sha256": "d" * 64}, "n_skipped": 0, "one_to_one_all_cohorts": True, "finished": "x"}))
        (eaf / "pairing_audit.json").write_text(json.dumps({"one_to_one_all_cohorts": True, "cohorts": {"": {"one_to_one": True}}}))
        (eaf / "export_skipped.json").write_text(json.dumps([{"slide_id": "z"}] if skipped else []))
        for t in spec["tasks"]:
            sp = splits / spec["split_dir"] / t / "k=all.tsv"
            write_split(sp, [(f"c{s}", s, [str(i % 2)]) for i, s in enumerate(ids)], [t])
            recorded[f"{name}/{t}"] = sha256_file(sp)
            if tamper_split and name == "bracs" and t == "slidelevel_fine":
                sp.write_text(sp.read_text() + "c9\tbr999\t0\ttrain\ttrain\ttrain\ttrain\ttest\n")

    # valentino: 100 raw slides; 0002-099 has no tile cache (no tissue), 0002-100 is a 1-tile slide with no Full cache
    v = vr.VALENTINO
    ids = [f"0001-{i:03d}" for i in range(1, 99)] + ["0002-099", "0002-100"]
    for s in ids:
        (root / v["raw_rel"]).mkdir(parents=True, exist_ok=True)
        (root / v["raw_rel"] / f"{s}.tif").write_bytes(b"x")
        if s != "0002-099":
            for sub in ("conch_v15", "conch_v15__pruned_src02_keep15"):
                npyd(root / "caches/tile_eaf/valentino_v1" / sub, s, {"case_id": s, "n_tiles": 1 if s == "0002-100" else 200})
        if s not in ("0002-099", "0002-100"):
            npyd(root / "caches/wsi_eaf/valentino_v1/titan", s, {"complete": True})
    tm = root / "caches/wsi_eaf/valentino_v1/titan/manifest.csv"
    tm.write_text("slide_id,path,status,n_tiles,elapsed_s,attention_available,error\n0002-100,,error,,,,IndexError('index 1 is out of bounds')\n")
    trident = root / "datasets/downstream/wsi_level/valentino_v1/artifacts/trident"
    trident.mkdir(parents=True, exist_ok=True)
    (trident / "_logs_segmentation.txt").write_text("0002-099.tif: Segmentation returned empty GeoDataFrame.\n")
    sd = splits / v["split_dir"]
    # msi: minority 4 -> excluded; includes both problem slides
    write_split(sd / "valentino_msi/k=all.tsv", [(s, s, ["1" if i < 4 else "0"]) for i, s in enumerate(ids[:60] + ids[-2:])], ["valentino_msi"])
    write_split(sd / "valentino_molecular_subtype/k=all.tsv", [(s, s, ["1" if i % 2 else "0"]) for i, s in enumerate(ids[:50])],
                ["valentino_molecular_subtype"])
    for t, ev in (("OS_VALENTINO", 0.6), ("PFS_VALENTINO", 0.9)):
        write_split(sd / f"{t}/k=all.tsv", [(s, s, ["1.0" if (i % 10) < ev * 10 else "0.0", str(100 + i), "3"]) for i, s in enumerate(ids)],
                    [f"{t}_event", f"{t}_days", t])
    for t in ("valentino_msi", "valentino_molecular_subtype"):
        recorded[f"valentino/{t}"] = sha256_file(sd / t / "k=all.tsv")

    # BRAF czi subcohort: 100 slides, first n_bad_czi truncated
    base = root / vr.BRAF_RAW_REL
    bids = [f"{i:03d}_XX_PD_P1" for i in range(100)]
    for i, s in enumerate(bids):
        make_czi(base / "BRAF" / f"{s}.czi", valid=i >= n_bad_czi)
    make_czi(base / "MISSONI" / "900_MM_TO_M1.czi")
    for t in vr.BRAF_TASKS:
        write_split(sd / t / "k=all.tsv", [(s, s, [str(i % 2)]) for i, s in enumerate(bids)], [t])

    run = root / vr.PANEL_RUN_REL
    run.mkdir(parents=True, exist_ok=True)
    (run / "run_provenance.json").write_text(json.dumps({"split_sha256": recorded}))
    return root


@pytest.fixture()
def store(tmp_path):
    return make_store(tmp_path / "store")


def run(root, **kw):
    return vr.build_all(root, expected_wsi_sha=WSI, expected_tile_sha=TILE, **kw)


def states(res):
    return {f"{r['dataset']}/{r['task']}": r["readiness"] for r in res["task_rows"]}


# ------------------------------------------------------------------------------------------------ rules


def test_eligibility_thresholds():
    assert vr.classification_eligibility(5) == "excluded"
    assert vr.classification_eligibility(9) == "excluded"
    assert vr.classification_eligibility(10) == "secondary_low_power"
    assert vr.classification_eligibility(20) == "primary"
    assert vr.survival_eligibility(19) == "excluded"
    assert vr.survival_eligibility(39) == "secondary_low_power"
    assert vr.survival_eligibility(110) == "primary"


def test_decide_state_excluded_ready_for_gpu_blocked_ready():
    s, b = vr.decide_state(eligibility="excluded", split_cases=136, n_full=134, n_eaf=0, n_tile=135, protocol_reason="minority 5 < 10")
    assert s == "excluded_by_protocol" and "minority" in b
    # coverage 168/170 = 0.988 >= 0.98 and EAF absent -> ready_for_gpu_extraction, empty blocker
    assert vr.decide_state(eligibility="primary", split_cases=170, n_full=168, n_eaf=0, n_tile=169) == ("ready_for_gpu_extraction", "")
    s, b = vr.decide_state(eligibility="primary", split_cases=170, n_full=160, n_eaf=0, n_tile=169)
    assert s == "blocked_data" and "160/170" in b
    s, b = vr.decide_state(eligibility="primary", split_cases=170, n_full=168, n_eaf=0, n_tile=150)
    assert s == "blocked_data"                      # exporter input (pruned tile cache) too sparse
    assert vr.decide_state(eligibility="primary", split_cases=170, n_full=170, n_eaf=170, n_tile=170) == ("ready", "")
    assert vr.decide_state(eligibility="primary", split_cases=10, n_full=10, n_eaf=10, raw_ok=False)[0] == "blocked_data"
    assert vr.decide_state(eligibility="primary", split_cases=10, n_full=10, n_eaf=10, mapping_ok=False)[0] == "blocked_data"
    # a protocol exclusion wins over a data blocker
    assert vr.decide_state(eligibility="excluded", split_cases=10, n_full=0, n_eaf=0, raw_ok=False)[0] == "excluded_by_protocol"


def test_readiness_contract_rejects_inconsistent_rows():
    from src.wsi_pipeline.pathobench_readiness import TASK_COLUMNS
    row = {c: "" for c in TASK_COLUMNS}
    row.update(dataset="d", task="t", readiness="ready_for_gpu_extraction", coverage=0.9, manifest_path="m", next_command="x",
               cache_full_status="partial", cache_eaf_status="absent")
    with pytest.raises(ReadinessError):
        validate_task_row(row)


def test_compare_split_hashes_match_mismatch_not_recorded():
    cur = {"a/x": "1", "a/y": "2", "a/z": "3"}
    ok = vr.compare_split_hashes({"a/x": "1", "a/y": "2"}, {"a/x": "1", "a/y": "2", "other": "9"})
    assert ok["match"] and ok["n_mismatch"] == 0
    bad = vr.compare_split_hashes(cur, {"a/x": "1", "a/y": "CHANGED"})
    assert not bad["match"] and bad["n_mismatch"] == 1
    assert bad["per_task"]["a/z"]["status"] == "not_recorded" and bad["per_task"]["a/y"]["status"] == "mismatch"
    assert not vr.compare_split_hashes({"a/x": "1"}, {})["match"]       # nothing comparable is not a match


def test_provenance_single_sha_mixed_fails():
    assert vr.verify_single_sha([WSI] * 5, WSI)["ok"]
    mixed = vr.verify_single_sha([WSI] * 4 + ["c" * 64], WSI)
    assert not mixed["ok"] and mixed["n_mismatch"] == 1 and len(mixed["unique_shas"]) == 2
    assert not vr.verify_single_sha([WSI, ""], WSI)["ok"]              # a slide without sha fails
    assert not vr.verify_single_sha(["c" * 64] * 3, WSI)["ok"]         # single but wrong sha
    assert not vr.verify_single_sha([], WSI)["ok"]


def test_verify_export_provenance_and_pairing():
    good = {"tile_checkpoint": {"sha256": TILE, "registry_sha256": TILE}, "wsi_distilled_checkpoint": {"sha256": WSI, "registry_sha256": WSI},
            "wsi_forecaster_checkpoint": {"sha256": "d"}, "n_skipped": 0, "one_to_one_all_cohorts": True, "finished": "t"}
    assert vr.verify_export_provenance(good, expected_wsi=WSI, expected_tile=TILE)["ok"]
    assert not vr.verify_export_provenance({**good, "n_skipped": 2}, expected_wsi=WSI, expected_tile=TILE)["ok"]
    assert not vr.verify_export_provenance({**good, "tile_checkpoint": {"sha256": "e", "registry_sha256": TILE}}, expected_wsi=WSI, expected_tile=TILE)["ok"]
    assert vr.verify_pairing_audit({"one_to_one_all_cohorts": True, "cohorts": {"": {"one_to_one": True}}})["ok"]
    assert not vr.verify_pairing_audit({"one_to_one_all_cohorts": False, "cohorts": {"": {"one_to_one": False}}})["ok"]


def test_czi_header_check(tmp_path):
    make_czi(tmp_path / "ok.czi")
    make_czi(tmp_path / "trunc.czi", valid=False)
    (tmp_path / "html.czi").write_bytes(b"<!DOCTYPE HTML>" + b"\0" * 200)
    assert vr.czi_header_check(tmp_path / "ok.czi") == (True, "")
    assert vr.czi_header_check(tmp_path / "trunc.czi")[1].startswith("truncated:")
    assert vr.czi_header_check(tmp_path / "html.czi")[1].startswith("not_a_czi")


# ---------------------------------------------------------------------------------------- full synthetic run


def test_full_run_states_and_outputs(store):
    res = run(store)
    st = states(res)
    assert all(st[k] == "ready" for k in st if k.split("/")[0] in ("bracs", "mut_het_rcc", "ucla_lung"))
    assert len([k for k in st if k.split("/")[0] in ("bracs", "mut_het_rcc", "ucla_lung")]) == 6
    assert st["valentino/valentino_msi"] == "excluded_by_protocol"
    assert st["valentino/valentino_molecular_subtype"] == "ready_for_gpu_extraction"
    assert st["valentino/OS_VALENTINO"] == "ready_for_gpu_extraction"
    assert st["valentino/PFS_VALENTINO"] == "ready_for_gpu_extraction"
    assert all(st[f"{vr.BRAF_DATASET}/{t}"] == "ready_for_gpu_extraction" for t in vr.BRAF_TASKS)   # 1 bad czi of 100 -> 0.99
    rows = {(r["dataset"], r["task"]): r for r in res["task_rows"]}
    osr = rows[("valentino", "OS_VALENTINO")]
    assert osr["coverage"] == 0.98 and osr["next_command"] == vr.VALENTINO_NEXT_COMMAND
    assert "0002-099" in osr["notes"] and "0002-100" in osr["notes"]
    assert "minority class 4 < 10" in rows[("valentino", "valentino_msi")]["blocker"]
    # problematic slides documented per task and once at dataset level
    miss = res["missing"]
    assert {(m["item_id"], m["task"]) for m in miss if m["dataset"] == "valentino" and m["task"]} >= {
        ("0002-099", "OS_VALENTINO"), ("0002-100", "PFS_VALENTINO"), ("0002-099", "valentino_msi")}
    assert any(m["item_id"] == "0002-099" and "no usable tissue" in m["reason"] for m in miss)
    assert any(m["item_id"] == "0002-100" and "1-tile" in m["reason"] for m in miss)
    comp = json.loads((res["out_audit"] / "RUN_COMPLETE.json").read_text())
    assert comp["cpu_only"] is True and comp["gpu_used"] is False and comp["caches_unchanged"] is True
    assert comp["split_hashes_match"] is True and comp["n_tasks"] == len(res["task_rows"])
    for name in ("pathobench_dataset_readiness.csv", "pathobench_task_readiness.csv", "pathobench_missing_data.csv", "pathobench_manifest_index.csv"):
        assert (res["out_audit"] / name).is_file()


def test_manifest_relative_paths_and_determinism(tmp_path):
    a = run(make_store(tmp_path / "s1"), now_utc="2026-01-01T00:00:00Z")
    b = run(make_store(tmp_path / "s2"), now_utc="2099-01-01T00:00:00Z")
    ia = {r["manifest_path"]: r["sha256"] for r in a["index_rows"]}
    ib = {r["manifest_path"]: r["sha256"] for r in b["index_rows"]}
    assert ia == ib and ia                                              # same content -> same sha, independent of timestamps
    for mp in ia:
        assert not mp.startswith("/")
        text = (tmp_path / "s1" / mp).read_text()
        assert str(tmp_path) not in text                                # no absolute path leaks into a manifest
        lines = text.splitlines()
        ids = [ln.split(",")[0] for ln in lines[1:]]
        assert ids == sorted(ids)
    man = list(csv.DictReader(open(tmp_path / "s1" / a["ready"]["bracs"]["manifest_rel"])))
    assert {"slide_id", "case_id", "raw_path", "format", "n_tiles", "full_cache_path", "eaf_cache_path", "in_splits"} <= set(man[0])
    assert man[0]["n_tiles"] == "100" and not man[0]["raw_path"].startswith("/")


def test_write_manifest_refuses_to_overwrite_different_content(tmp_path):
    p = tmp_path / "m.csv"
    write_manifest(p, [{"slide_id": "a"}], ("slide_id",))
    write_manifest(p, [{"slide_id": "a"}], ("slide_id",))               # idempotent
    with pytest.raises(ReadinessError):
        write_manifest(p, [{"slide_id": "b"}], ("slide_id",))


def test_mixed_wsi_sha_blocks_dataset(tmp_path):
    res = run(make_store(tmp_path / "s", mixed_sha=True))
    st = states(res)
    assert st["bracs/slidelevel_coarse"] == "blocked_data"
    blocker = next(r["blocker"] for r in res["task_rows"] if r["task"] == "slidelevel_coarse")
    assert "wsi_checkpoint_sha256" in blocker
    assert st["ucla_lung/progression_regression"] == "blocked_data"     # every ready dataset gets the mixed sha here
    comp = json.loads((res["out_audit"] / "RUN_COMPLETE.json").read_text())
    assert comp["caches_unchanged"] is True


def test_split_hash_mismatch_blocks_only_that_task(tmp_path):
    res = run(make_store(tmp_path / "s", tamper_split=True))
    st = states(res)
    assert st["bracs/slidelevel_fine"] == "blocked_data" and st["bracs/slidelevel_coarse"] == "ready"
    assert "split sha256 mismatch" in next(r["blocker"] for r in res["task_rows"] if r["task"] == "slidelevel_fine")
    comp = json.loads((res["out_audit"] / "RUN_COMPLETE.json").read_text())
    assert comp["split_hashes_match"] is False and "bracs/slidelevel_fine" in comp["split_hash_mismatches"]


def test_skipped_slides_block(tmp_path):
    res = run(make_store(tmp_path / "s", skipped=True))
    assert states(res)["mut_het_rcc/BAP1_mutation"] == "blocked_data"


def test_braf_below_coverage_is_blocked(tmp_path):
    res = run(make_store(tmp_path / "s", n_bad_czi=3))                  # 97/100 = 0.97 < 0.98
    st = states(res)
    assert all(st[f"{vr.BRAF_DATASET}/{t}"] == "blocked_data" for t in vr.BRAF_TASKS)
    assert "truncated" in next(r["blocker"] for r in res["task_rows"] if r["task"] == "braf_mmr")
    assert st["valentino/OS_VALENTINO"] == "ready_for_gpu_extraction"   # unaffected


def test_no_writes_outside_new_output_dirs(tmp_path):
    root = make_store(tmp_path / "s")
    before = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    res = run(root)
    after = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    new = set(after) - set(before)
    assert set(before) <= set(after) and all(before[k] == after[k] for k in before)   # nothing pre-existing touched
    assert all(k.startswith(str(res["out_audit"])) or k.startswith(str(res["out_manifest"])) for k in new)
    assert not (tmp_path / "s2").exists()


def test_existing_output_dir_is_refused(tmp_path):
    root = make_store(tmp_path / "s")
    (root / vr.AUDIT_REL).mkdir(parents=True)
    with pytest.raises(ReadinessError):
        run(root)
    with pytest.raises(ReadinessError):
        run(root, out_audit=tmp_path / "elsewhere" / "audit")             # outside the store root


def test_script_is_cpu_only_and_importable():
    spec = importlib.util.spec_from_file_location("prepare_valentino_ready_readiness", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("EAF_CPU_ONLY") == "1"
    assert callable(mod.main)

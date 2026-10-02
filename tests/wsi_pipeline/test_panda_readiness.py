"""Synthetic tests for PANDA readiness (CPU-only; tmp_path only; network forbidden; never the real store)."""
from __future__ import annotations

import csv
import importlib.util
import json
import socket
import sys
from pathlib import Path

import pytest

from src.wsi_pipeline import panda_audit as pa
from src.wsi_pipeline import panda_readiness as pr
from src.wsi_pipeline.pathobench_readiness import ReadinessError, validate_task_row, write_manifest
from tests.helpers.no_gpu import forbid_gpu

ROOT = Path(__file__).resolve().parents[2]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


prep = _load("prepare_panda_readiness", "scripts/evaluation/prepare_panda_readiness.py")
prev_audit = _load("audit_panda_readiness", "scripts/evaluation/audit_panda_readiness.py")


@pytest.fixture(autouse=True)
def _guards(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    monkeypatch.setattr(socket, "getaddrinfo", boom)
    with forbid_gpu(monkeypatch):
        yield


N_OFF, N_LOCAL, N_OUT = 60, 30, 3


def sid(i):
    return f"{i:03d}" + "0" * 29


def build_store(tmp_path: Path) -> Path:
    root = tmp_path / "store"
    img = root / pr.RAW_REL
    img.mkdir(parents=True)
    (root / "datasets/downstream/wsi_level/panda_v1/wsi/train_label_masks").mkdir()
    split = root / pr.SPLIT_REL
    split.parent.mkdir(parents=True)
    train_csv = root / pr.TRAIN_CSV_REL
    with open(split, "w", newline="") as fs, open(train_csv, "w", newline="") as ft:
        ws = csv.writer(fs, delimiter="\t")
        ws.writerow(["case_id", "slide_id", "fold_0", "isup_grade"])
        wt = csv.writer(ft)
        wt.writerow(["image_id", "data_provider", "isup_grade", "gleason_score"])
        for i in range(N_OFF):
            ws.writerow([i, sid(i), "test" if i % 6 == 0 else "train", i % 6])
            wt.writerow([sid(i), "karolinska" if i % 2 else "radboud", i % 6, f"{i % 6}+{i % 6}"])
        for j in range(N_OUT):  # in train.csv, not in the official split
            wt.writerow([sid(900 + j), "radboud", 1, "3+3"])
    for i in range(N_LOCAL):
        (img / f"{sid(i)}.tiff").write_bytes(b"x" * (1000 + 100 * (i % 6) + i))
    for j in range(N_OUT):
        (img / f"{sid(900 + j)}.tiff").write_bytes(b"x" * 500)
    prev_audit.run(root, root / "results/audits/panda_readiness", n_perm=50)
    return root


def tree(root: Path):
    return sorted((str(p.relative_to(root)), p.stat().st_size) for p in root.rglob("*") if p.is_file())


def rows_for(root):
    off = pa.read_official(root / pr.SPLIT_REL)
    meta = pa.read_meta(root / pr.TRAIN_CSV_REL)
    sizes = pr.scan_local_images(root / pr.RAW_REL)
    return pa.build_table(off, meta, set(sizes) & {r["slide_id"] for r in off}), sizes, meta


def test_missing_manifest_completeness(tmp_path):
    root = build_store(tmp_path)
    rows, sizes, meta = rows_for(root)
    stats = pr.size_stats(rows, sizes)
    miss = pr.build_missing_rows(rows, stats)
    assert len(miss) == N_OFF - N_LOCAL
    assert not ({m["slide_id"] for m in miss} & set(sizes))
    assert {m["slide_id"] for m in miss} | (set(sizes) & {r["slide_id"] for r in rows}) == {r["slide_id"] for r in rows}
    assert all(m["sha256_expected"] == "" and m["source_relative_path"].endswith(f"{m['slide_id']}.tiff") for m in miss)
    assert all("source not recorded in repo" in m["download_source"] and pr.COMPETITION in m["download_source"] for m in miss)
    loc = pr.build_local_rows(rows, sizes, meta)
    assert len(loc) == N_LOCAL + N_OUT
    assert sum(r["status"] == "present_outside_official_split" for r in loc) == N_OUT


def test_expected_size_estimator(tmp_path):
    root = build_store(tmp_path)
    rows, sizes, _ = rows_for(root)
    st = pr.size_stats(rows, sizes)
    c0 = [sizes[r["slide_id"]] for r in rows if r["in_local"] and r["isup"] == 0]
    assert pr.estimate_bytes(st, 0, "radboud") == pytest.approx(sum(c0) / len(c0))
    assert pr.estimate_bytes(st, 3, "x", "overall") == pytest.approx(st["overall"]["mean"])
    miss = pr.missing_as_estimator_rows(pr.build_missing_rows(rows, st))
    fp = pr.footprint(miss, st)
    assert fp["all"]["n_slides"] == N_OFF - N_LOCAL
    assert fp["test"]["n_slides"] + fp["train"]["n_slides"] == fp["all"]["n_slides"]
    a = fp["all"]
    assert a["min_gb"] <= a["central_gb"] <= a["max_gb"]
    assert a["ci95_gb"][0] <= a["central_gb"] <= a["ci95_gb"][1]
    assert a["central_gb"] == pytest.approx(fp["test"]["central_gb"] + fp["train"]["central_gb"])


def test_checksum_search_never_invents(tmp_path):
    root = build_store(tmp_path)
    assert pr.find_checksum_list(root) is None
    d = root / "sources" / "panda"
    d.mkdir(parents=True)
    (d / "panda_sha256.txt").write_text(f"{'a' * 64}  {sid(40)}.tiff\nnotahash  x.tiff\n")
    p = pr.find_checksum_list(root)
    assert p is not None and pr.load_checksums(p) == {sid(40): "a" * 64}
    rows, sizes, _ = rows_for(root)
    miss = pr.build_missing_rows(rows, pr.size_stats(rows, sizes), pr.load_checksums(p))
    assert {m["slide_id"]: m["sha256_expected"] for m in miss if m["sha256_expected"]} == {sid(40): "a" * 64}


def test_manifest_determinism_and_frozen(tmp_path):
    root = build_store(tmp_path)
    rows, sizes, _ = rows_for(root)
    miss = pr.build_missing_rows(rows, pr.size_stats(rows, sizes))
    a = write_manifest(tmp_path / "a.csv", miss, pr.MISSING_MANIFEST_COLUMNS)
    b = write_manifest(tmp_path / "b.csv", list(reversed(miss)), pr.MISSING_MANIFEST_COLUMNS)
    assert a == b
    assert write_manifest(tmp_path / "a.csv", miss, pr.MISSING_MANIFEST_COLUMNS) == a
    with pytest.raises(ReadinessError):
        write_manifest(tmp_path / "a.csv", miss[:-1], pr.MISSING_MANIFEST_COLUMNS)


def test_blocker_text_exact_for_real_numbers():
    t = pr.blocker_text(1827, 9555, 188 / 954, 16, 7728, 267.876)
    assert t == ("local subset 1827/9555 slides (19.1% of official; test coverage 19.7%; smallest local test class 16 cases; "
                 "contiguous alphabetical id block) — full official split (7728 slides, ~268 GB) required")
    assert "--role test --execute" in pr.next_command() and "--role train --execute" in pr.next_command()
    assert "NOT a GPU action" in pr.next_command()


def test_readiness_validation():
    kw = dict(n_local=1827, n_official=9555, min_test_local=16, min_test_official=110, tier_local="secondary_low_power",
              tier_official="primary", test_cov=0.197, n_missing=7728, full_gb=267.9, test_gb=26.5, manifest_rel="m", checksum_note="")
    row = pr.task_row(**kw)
    assert validate_task_row(row)["readiness"] == "blocked_data"
    assert "secondary_low_power" in row["notes"] and "110" in row["notes"]
    with pytest.raises(ReadinessError):
        validate_task_row({**row, "blocker": ""})
    with pytest.raises(ReadinessError):  # blocker present -> cannot be ready_for_gpu_extraction
        validate_task_row({**row, "readiness": "ready_for_gpu_extraction"})


def test_run_end_to_end_no_writes_outside_new_dirs(tmp_path):
    root = build_store(tmp_path)
    before = tree(root)
    res = prep.run(root)
    after = tree(root)
    new = [p for p, _ in after if p not in {q for q, _ in before}]
    assert all(p.startswith(("results/audits/pathobench_readiness/panda/", "manifests/pathobench_readiness_v1/panda/")) for p in new)
    assert [x for x in before if x not in after] == []  # nothing changed/removed (raw + previous audit intact)
    out = root / pr.AUDIT_REL
    done = json.loads((out / "RUN_COMPLETE.json").read_text())
    assert done["status"] == "complete" and done["cpu_only"] is True and done["gpu_used"] is False
    assert done["network_used"] is False and done["raw_unchanged"] is True and done["downloader_executed"] is False
    for n in ("pathobench_dataset_readiness.csv", "pathobench_task_readiness.csv", "pathobench_missing_data.csv",
              "pathobench_manifest_index.csv", "panda_outside_split_tiffs.csv", "panda_disk_footprint_estimates.csv"):
        assert (out / n).is_file()
    task = list(csv.DictReader(open(out / "pathobench_task_readiness.csv")))
    assert len(task) == 1 and task[0]["readiness"] == "blocked_data" and "full official split" in task[0]["blocker"]
    assert list(csv.DictReader(open(out / "pathobench_dataset_readiness.csv")))[0]["readiness"] == "blocked_data"
    outside = list(csv.DictReader(open(out / "panda_outside_split_tiffs.csv")))
    assert len(outside) == N_OUT
    miss = list(csv.DictReader(open(root / pr.MANIFEST_REL / pr.MISSING_MANIFEST)))
    assert len(miss) == N_OFF - N_LOCAL == res["audit"]["coverage"]["n_missing"]
    assert res["audit"]["same_missing_set_as_previous_audit"] is True
    with pytest.raises(SystemExit):  # second run refuses (new dirs only)
        prep.run(root)

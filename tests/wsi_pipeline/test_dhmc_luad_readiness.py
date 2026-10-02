import csv
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest

from src.wsi_pipeline import dhmc_luad_readiness as D
from src.wsi_pipeline import pathobench_readiness as pr
from tests.helpers.no_gpu import forbid_gpu


@pytest.fixture(autouse=True)
def _nogpu(monkeypatch):
    with forbid_gpu(monkeypatch):
        yield


def _zip(path, members):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in members.items():
            z.writestr(n, b)


def _split(n=20):
    rows = []
    for i in range(n):
        lab = i % 4 if i < 16 else 3
        rows.append({"case_id": f"C{i}", "slide_id": f"C{i}", "label": str(lab), **{f"fold_{k}": "test" if i % 5 == k else "train" for k in range(5)}})
    return rows


def test_listing_and_testzip_detects_corruption(tmp_path):
    payload = os.urandom(5000)
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("C1.tif", payload)
    lst = D.list_archive(z)
    assert lst[0]["member"] == "C1.tif" and lst[0]["size"] == 5000 and len(lst[0]["crc32"]) == 8
    assert D.integrity_test(z) is None
    raw = bytearray(z.read_bytes())
    raw[raw.find(payload) + 100] ^= 0xFF
    z.write_bytes(bytes(raw))
    assert D.integrity_test(z) == "C1.tif"
    with pytest.raises(Exception):
        D.extract_archive(z, tmp_path / "out")
    assert not list((tmp_path / "out").glob("*.part")) and not (tmp_path / "out" / "C1.tif").exists()


def test_unsafe_member_rejected(tmp_path):
    z = tmp_path / "b.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../evil.tif", b"x")
    with pytest.raises(D.DhmcError):
        D.list_archive(z)


def test_extract_refuses_overwrite_but_accepts_verified_resume(tmp_path):
    z = tmp_path / "a.zip"
    _zip(z, {"C1.tif": b"hello" * 100})
    out = tmp_path / "out"
    r = D.extract_archive(z, out)
    assert r[0]["action"] == "extracted" and len(r[0]["sha256"]) == 64
    r2 = D.extract_archive(z, out)  # identical existing -> verified, not rewritten
    assert r2[0]["action"] == "verified_existing" and r2[0]["sha256"] == r[0]["sha256"]
    (out / "C1.tif").write_bytes(b"different")
    with pytest.raises(D.DhmcError, match="refusing to overwrite"):
        D.extract_archive(z, out)
    assert (out / "C1.tif").read_bytes() == b"different"


def test_id_mapping_exact_only():
    m = D.map_ids(["DHMC_0001", "DHMC_0002", "DHMC_0003"], ["DHMC_0001", "dhmc_0002", "DHMC_0003_a", "DHMC_0009"])
    assert m["mapped"] == ["DHMC_0001"]
    assert m["missing"] == ["DHMC_0002", "DHMC_0003"]
    assert m["raw_not_in_split"] == ["DHMC_0003_a", "DHMC_0009", "dhmc_0002"]
    assert D.map_ids(["a", "a"], ["a"])["duplicate_split_slides"] == ["a"]


def test_fold_coverage_and_class_counts():
    rows = _split()
    mapped = {r["slide_id"] for r in rows if r["slide_id"] != "C0"}
    cc = D.class_counts(rows)
    assert sum(cc.values()) == 20 and cc["3"] == 4 + 4
    assert D.class_counts(rows, mapped)["0"] == cc["0"] - 1
    f = D.fold_coverage(rows, mapped)
    assert len(f) == 5 and f[0]["test_cases"] == 4 and f[0]["test_cases_mapped"] == 3 and f[1]["test_cases_mapped"] == 4
    assert sum(D.test_union_class_counts(rows).values()) == 20


def test_protocol_state_logic():
    ok = {"0": 59, "1": 19, "2": 15, "3": 12, "4": 51}
    assert D.protocol_state(ok, infra_ok=True, coverage=1.0) == ("ready_for_gpu_extraction", "")
    assert D.protocol_state(ok, infra_ok=False, coverage=1.0)[0] == "blocked_data"
    assert D.protocol_state(ok, infra_ok=True, coverage=0.5)[0] == "blocked_data"
    st, b = D.protocol_state({"0": 59, "1": 19, "2": 9, "3": 5, "4": 51}, infra_ok=True, coverage=1.0)
    assert st == "excluded_by_protocol" and b.startswith("minority class 5 < 10 unique test cases (frozen rule, unchanged)")
    assert "Micropapillary=9" in b
    # protocol exclusion wins even when infra is broken
    assert D.protocol_state({"0": 59, "1": 19, "2": 9, "3": 5, "4": 51}, infra_ok=False, coverage=0.0)[0] == "excluded_by_protocol"
    assert D.protocol_state({"0": 10}, infra_ok=True, coverage=1.0)[0] == "excluded_by_protocol"


def test_mpp_classification():
    assert D.classify_mpp(0.5, 0.5) == "ok" and D.classify_mpp(0.25, 0.25) == "ok"
    assert D.classify_mpp("", "") == "missing" and D.classify_mpp(0, 0) == "missing"
    assert D.classify_mpp(0.11, 0.11) == "nonstandard" and D.classify_mpp(0.5, 0.3) == "nonstandard"


def test_header_reading_no_pixels(tmp_path):
    import tifffile
    p = tmp_path / "C0.tif"
    with tifffile.TiffWriter(p) as tw:
        base = np.zeros((512, 768, 3), np.uint8)
        tw.write(base, tile=(256, 256), resolution=(20000, 20000), resolutionunit="CENTIMETER", subifds=1)
        tw.write(base[::2, ::2], tile=(256, 256), subfiletype=1)
    h = D.read_header(p)
    assert (h["width"], h["height"]) == (768, 512) and h["n_levels"] >= 1 and h["tile_size"] == "256x256"


def _fixture_manifest(tmp_path):
    root = tmp_path / "root"
    ext = root / "ds" / "wsi_extracted"
    ext.mkdir(parents=True)
    split = _split(6)
    files, hdrs, recs = [], {}, []
    for r in split[:5]:
        f = ext / f"{r['slide_id']}.tif"
        f.write_bytes(b"x" * 10)
        files.append(f)
        hdrs[r["slide_id"]] = {"format": "tiff", "width": 40000, "height": 30000, "n_levels": 9, "tile_size": "512x512", "mpp_x": "",
                               "mpp_y": "", "mpp_source": ""}
        recs.append({"member": f.name, "sha256": "ab" * 32, "crc32": "00000001", "archive": "a.zip"})
    md = {r["slide_id"]: {"mpp": 0.5028} for r in split}
    return root, ext, split, files, hdrs, md, recs


def test_manifest_determinism_relative_paths_and_plan(tmp_path):
    root, ext, split, files, hdrs, md, recs = _fixture_manifest(tmp_path)
    rows = D.build_manifest_rows(split, files, hdrs, md, root, recs)
    assert len(rows) == 5  # 6th split slide has no file: not forced
    assert all(not os.path.isabs(r["raw_path"]) and r["raw_path"].startswith("ds/wsi_extracted/") for r in rows)
    assert rows[0]["mpp_source"] == "vendor_metadata_csv" and rows[0]["mpp_x"] == "0.5028"
    p1, p2 = tmp_path / "m1.csv", tmp_path / "m2.csv"
    s1 = pr.write_manifest(p1, rows, D.MANIFEST_COLUMNS)
    s2 = pr.write_manifest(p2, list(reversed(rows)), D.MANIFEST_COLUMNS)
    assert s1 == s2 and p1.read_bytes() == p2.read_bytes()
    assert pr.write_manifest(p1, rows, D.MANIFEST_COLUMNS) == s1  # idempotent
    with pytest.raises(pr.ReadinessError):
        pr.write_manifest(p1, rows[:2], D.MANIFEST_COLUMNS)
    plan = D.build_plan_rows(rows)
    assert plan[0]["est_tiles_grid_upper_bound"] > 0 and "ESTIMATE" in plan[0]["est_is_estimate"]
    lst = D.build_custom_list_rows(rows, "ds/wsi_extracted")
    assert lst[0] == {"wsi": "C0.tif", "mpp": "0.5028"}


def test_est_tiles_scales_with_mpp():
    a, b = D.est_tiles(51200, 51200, 0.5), D.est_tiles(51200, 51200, 0.25)
    assert a["grid"] == 100 * 100 and b["grid"] == 50 * 50 and b["tile_px_level0"] == 1024.0 and a["tile_px_level0"] == 512.0


def test_next_command_mirrors_run_script():
    c = D.next_command()
    for flag in ("--mag 20", "--patch-size 512", "--overlap 0", "--stride 512", "--input-mpp 0.5", "--early-layer 2", "--keep-ratio 0.15",
                 "--prune-layer 2", "--storage-dtype float16", "--patch-size-level0 512", "--model titan"):
        assert flag in c
    assert "protocol is amended" in c


def test_readiness_rows_validate_and_outputs_stay_in_tmp(tmp_path):
    row = dict(dataset="dhmc_luad", task="label", raw_available="yes", raw_format="tiff_pyramidal", mapped_cases=143, split_cases=143,
               coverage=1.0, mpp_status="ok", manifest_path="m.csv", cache_full_status="absent", cache_eaf_status="absent",
               blocker="minority class 5 < 10 unique test cases (frozen rule, unchanged)", readiness="excluded_by_protocol",
               next_command=D.next_command(), disk_estimate_gb=1, notes="")
    pr.validate_task_row(row)
    with pytest.raises(pr.ReadinessError):
        pr.validate_task_row({**row, "blocker": ""})
    ds = {c: "" for c in pr.DATASET_COLUMNS}
    ds.update(dataset="dhmc_luad", readiness="excluded_by_protocol")
    out = tmp_path / "out"
    paths = pr.write_readiness_outputs(out, [ds], [row])
    assert set(p.name for p in paths.values()) == {"pathobench_dataset_readiness.csv", "pathobench_task_readiness.csv",
                                                   "pathobench_missing_data.csv", "pathobench_manifest_index.csv"}
    assert all(str(p).startswith(str(tmp_path)) for p in paths.values())
    with open(paths["pathobench_task_readiness.csv"]) as fh:
        assert next(csv.DictReader(fh))["readiness"] == "excluded_by_protocol"
    with pytest.raises(FileExistsError):
        pr.write_readiness_outputs(out, [ds], [row])


def test_stat_signature_detects_change(tmp_path):
    f = tmp_path / "a.zip"
    f.write_bytes(b"abc")
    s = D.stat_signature([f])
    assert s == D.stat_signature([f])
    f.write_bytes(b"abcd")
    assert s != D.stat_signature([f])


def test_implausible_embedded_mpp_rejected(tmp_path):
    import tifffile
    p = tmp_path / "X.tif"
    with tifffile.TiffWriter(p) as tw:
        tw.write(np.zeros((256, 256, 3), np.uint8), tile=(256, 256), resolution=(1, 1), resolutionunit="NONE")
    h = D.read_header(p)
    assert h["mpp_x"] == "" and h["mpp_source"] == ""

"""Synthetic (tmp_path) tests of the DHMC-ccRCC readiness audit; never reads or writes the real store."""
import csv
import importlib.util
import json
import struct
import zlib
import zipfile
from pathlib import Path

import pytest

from src.wsi_pipeline import dhmc_ccrcc_readiness as D
from src.wsi_pipeline import pathobench_readiness as P
from tests.helpers.no_gpu import forbid_gpu


@pytest.fixture(autouse=True)
def _no_gpu(monkeypatch):
    with forbid_gpu(monkeypatch):
        yield


# ---------------------------------------------------------------- builders
def _chunk(typ, body):
    return struct.pack(">I", len(body)) + typ + body + struct.pack(">I", zlib.crc32(typ + body))


def make_png(w=4, h=3, phys=False):
    raw = b"".join(b"\x00" + b"\x80" * w for _ in range(h))
    out = D.PNG_SIG + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    if phys:
        out += _chunk(b"pHYs", struct.pack(">IIB", 3780, 3780, 1))
    return out + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")


def _el(g, e, vr, val):
    vr = vr.encode()
    if vr in (b"OB", b"OW", b"SQ", b"UN", b"UT"):
        return struct.pack("<HH2sHI", g, e, vr, 0, len(val)) + val
    return struct.pack("<HH2sH", g, e, vr, len(val)) + val


def _pad(s):
    b = s.encode()
    return b + (b" " if len(b) % 2 else b"")


def make_dicom(container, image_type="DERIVED\\PRIMARY\\VOLUME\\RESAMPLED", width=1000, height=800, ps="0.00025\\0.00025"):
    body = _el(0x0002, 0x0010, "UI", _pad("1.2.840.10008.1.2.1\0"))
    body += _el(0x0008, 0x0008, "CS", _pad(image_type))
    body += _el(0x0028, 0x0010, "US", struct.pack("<H", 256)) + _el(0x0028, 0x0011, "US", struct.pack("<H", 256))
    body += _el(0x0040, 0x0512, "SH", _pad(container))
    body += _el(0x0048, 0x0006, "UL", struct.pack("<I", width)) + _el(0x0048, 0x0007, "UL", struct.pack("<I", height))
    if ps:
        item = _el(0x0028, 0x0030, "DS", _pad(ps))
        pm = _el(0x0028, 0x9110, "SQ", struct.pack("<HHI", 0xFFFE, 0xE000, len(item)) + item)
        item2 = pm
        shared = _el(0x5200, 0x9229, "SQ", struct.pack("<HHI", 0xFFFE, 0xE000, len(item2)) + item2)
        body += shared
    body += _el(0x5200, 0x9230, "SQ", b"")
    body += _el(0x7FE0, 0x0010, "OB", b"\x00\x00")
    return b"\x00" * 128 + b"DICM" + body


def make_zip(path, files):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in files.items():
            z.writestr(n, b)


SPLIT_HDR = "case_id\tslide_id\tOncoTreeCode\tfold_0\tfold_1\tfold_2\tfold_3\tfold_4\n"


def make_split(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(SPLIT_HDR + "".join("\t".join(map(str, r)) + "\n" for r in rows))


def _fold(i):
    return ["train"] * 4 + ["test"]


ROWS = [("DHMC_0001", "DHMC_0001", 0), ("DHMC_0002", "DHMC_0002", 1), ("DHMC_0003", "DHMC_0003", 2),
        ("DHMC_0004", "DHMC_0004", 0),  # DHMC_0004 has no PNG
        ("C3L-00001", "C3L-00001-21", 0), ("C3L-00002", "C3L-00002-21", 0), ("C3N-00003", "C3N-00003-21", 0)]


def build_store(root: Path):
    wl = root / "datasets/downstream/wsi_level"
    make_split(wl / "pathobench_v1/splits/cptac_ccrcc_dhmc/OncoTreeCode/k=all.tsv", [(c, s, y, *_fold(0)) for c, s, y in ROWS])
    (wl / "pathobench_v1/splits/cptac_ccrcc_dhmc/OncoTreeCode/config.yaml").write_text(
        "label_dict:\n  0: CCRCC\n  1: PRCC\n  2: CHRCC\n")
    dh = wl / "dhmc_ccrcc_v1/wsi"
    dh.mkdir(parents=True)
    make_zip(dh / "DHMC_wsi_01.zip", {"DHMC_0001.png": make_png(5, 4), "DHMC_0002.png": make_png(6, 4)})
    make_zip(dh / "DHMC_wsi_02.zip", {"DHMC_0003.png": make_png(7, 4), "DHMC_0099.png": make_png(3, 3)})
    import hashlib
    (dh / "MD5SUMs.txt").write_text("".join(f"{hashlib.md5((dh / n).read_bytes()).hexdigest()}  {n}\n"
                                            for n in ("DHMC_wsi_01.zip", "DHMC_wsi_02.zip")))
    (dh / "MetaData_Release_1.1.csv").write_text(
        "File Name,Diagnosis,Slide Type,Data Split\nDHMC_0001.png,Clearcell,Resection,Train\nDHMC_0002.png,Papillary,Resection,Train\n"
        "DHMC_0003.png,Chromophobe,Resection,Test\nDHMC_0099.png,Oncocytoma,Resection,Test\n")
    raw = wl / "cptac_v1_ext/raw/cptac_ccrcc"
    for case, sid, image_type in (("C3L-00001", "C3L-00001-21", "DERIVED\\PRIMARY\\VOLUME\\RESAMPLED"),
                                  ("C3L-00002", "C3L-00002-21", "DERIVED\\PRIMARY\\OVERVIEW\\RESAMPLED")):
        s = raw / case / "2.25.1" / "SM_1.2.3"
        s.mkdir(parents=True)
        (s / "a.dcm").write_bytes(make_dicom(sid, image_type, 100, 80))
        (s / "b.dcm").write_bytes(make_dicom(sid, image_type, 1000, 800))
    return root


# ---------------------------------------------------------------- tests
def test_archive_listing_and_integrity(tmp_path):
    z = tmp_path / "a.zip"
    make_zip(z, {"x.png": make_png(), "y.png": make_png(2, 2)})
    mem = D.list_zip_members(z)
    assert [m["member"] for m in mem] == ["x.png", "y.png"]
    assert mem[0]["size"] == len(make_png()) and len(mem[0]["crc32"]) == 8
    (tmp_path / "MD5SUMs.txt").write_text(f"{D.md5_file(z)}  a.zip\n")
    rec = D.verify_archives([z], D.read_md5sums(tmp_path / "MD5SUMs.txt"))[0]
    assert rec["zip_readable"] and rec["md5_ok"] and rec["n_members"] == 2
    bad = tmp_path / "b.zip"
    bad.write_bytes(b"not a zip")
    assert D.verify_archives([bad], {}, compute_md5=False)[0]["zip_readable"] is False
    assert D.find_duplicates(mem + mem[:1])["duplicate_member_names"] == ["x.png"]


def test_format_classification_png_vs_wsi():
    png = make_png(9, 7)
    c = D.classify_format("a.png", png)
    assert c == {"format": "png", "is_pyramidal_wsi": False}
    info = D.png_info(png)
    assert (info["width"], info["height"]) == (9, 7)
    assert D.png_mpp_status(info) == (None, "missing")
    assert D.png_mpp_status(D.png_info(make_png(phys=True)))[1] == "png_phys_unverified"
    assert D.classify_format("s.svs", b"II*\x00")["is_pyramidal_wsi"] is True
    assert D.classify_format("d.dcm", make_dicom("X"))["format"] == "dicom_sm"
    assert D.classify_format("z.bin", b"abcd")["is_pyramidal_wsi"] is False


def test_dicom_header_parse_and_mpp(tmp_path):
    h = D.parse_dicom_header(make_dicom("C3L-00001-21", width=123, height=45))
    assert h["ContainerIdentifier"] == "C3L-00001-21" and h["TotalPixelMatrixColumns"] == 123
    assert D.mpp_from_pixel_spacing(h["PixelSpacing"]) == 0.25
    assert D.mpp_from_pixel_spacing(None) is None and D.mpp_from_pixel_spacing("0\\0") is None
    d = tmp_path / "S"
    d.mkdir()
    (d / "a.dcm").write_bytes(make_dicom("Q-1", width=10))
    (d / "b.dcm").write_bytes(make_dicom("Q-1", width=99))
    p = D.probe_dicom_series(d)
    assert p["is_volume"] and p["width"] == 99 and p["mpp_um"] == 0.25 and p["container_id"] == "Q-1"
    (d / "c.dcm").write_bytes(make_dicom("Q-2", ps=""))
    assert D.probe_dicom_series(d)["n_files"] == 3


def test_exact_id_mapping_and_cohort_coverage():
    split = [{"slide_id": s, "case_id": c, "OncoTreeCode": str(y), "source_cohort": D.source_cohort(s),
              **{f: ("test" if i == k else "train") for i, f in enumerate(D.FOLDS)}} for k, (c, s, y) in enumerate(ROWS)]
    dh = {"DHMC_0001": dict(member="DHMC_0001.png", archive_rel="a.zip", size=5, crc32="0", format="png", is_pyramidal_wsi=False,
                            width=5, height=4, mpp_um=None, mpp_status="missing"),
          "DHMC_9999": dict(member="DHMC_9999.png", archive_rel="a.zip", size=5, crc32="0", format="png", is_pyramidal_wsi=False,
                            width=5, height=4, mpp_um=None, mpp_status="missing")}
    cp = {"C3L-00001-21": dict(path=Path("/r/x"), n_files=2, bytes=10, width=1000, height=800, mpp_um=0.25)}
    rows = D.build_manifest_rows(split, {0: "CCRCC"}, dh, cp, rel=lambda p: "rel/" + Path(p).name)
    by = {r["slide_id"]: r for r in rows}
    assert by["DHMC_0001"]["mapped"] == "true" and by["DHMC_0001"]["usable_for_pipeline"] == "false"
    assert by["DHMC_0002"]["mapped"] == "false" and "DHMC_9999" not in by  # exact ids only, extras ignored
    assert by["C3L-00001-21"]["usable_for_pipeline"] == "true" and by["C3L-00001-21"]["raw_path"] == "rel/x"
    assert by["C3L-00002-21"]["mapped"] == "false"
    s = D.summarise_manifest(rows)
    assert s["mapped_by_cohort"]["DHMC"]["n_covered"] == 1 and s["mapped_by_cohort"]["DHMC"]["n"] == 4
    assert s["mapped_by_cohort"]["CPTAC"]["n_covered"] == 1 and s["mapped_by_cohort"]["CPTAC"]["n"] == 3
    assert s["n_mapped"] == 2 and s["n_usable"] == 1
    assert D.coverage_by([{"m": 1}, {"m": 0}], "m")["all"]["coverage"] == 0.5


def test_cramers_v_toy_tables():
    assert D.cramers_v([[10, 0], [0, 10]])["v"] == pytest.approx(1.0)
    assert D.cramers_v([[5, 5], [5, 5]])["v"] == pytest.approx(0.0)
    t = D.cramers_v([[50, 0], [20, 10], [0, 20]])  # 3x2: classes vs cohort, strongly associated
    assert 0.6 < t["v"] <= 1.0 and t["dof"] == 2
    assert D.cramers_v([[3, 4]])["v"] != D.cramers_v([[3, 4]])["v"]  # nan for degenerate table
    split = [{"case_id": f"c{i}", "slide_id": f"s{i}", "OncoTreeCode": str(y), "source_cohort": coh}
             for i, (y, coh) in enumerate([(0, "CPTAC")] * 4 + [(0, "DHMC")] * 2 + [(1, "DHMC")] * 2)]
    cd = D.class_distribution(split, {0: "a", 1: "b"})
    assert cd["cases"]["table"] == [[4, 2], [0, 2]] and cd["cases"]["DHMC_only_class_counts"] == {0: 2, 1: 2}


def test_blocked_data_decision_rule():
    assert D.decide_state(871, 404)[0] == "blocked_data"
    assert D.decide_state(100, 97)[0] == "blocked_data"
    assert D.decide_state(100, 98)[0] == "ready_for_gpu_extraction"
    assert D.decide_state(0, 0) == ("blocked_data", 0.0)


def test_manifest_determinism_and_relative_paths(tmp_path):
    rows = [{c: "" for c in D.MANIFEST_COLUMNS} | {"slide_id": s, "raw_path": f"datasets/x/{s}.zip"} for s in ("b", "a")]
    m1 = tmp_path / "m1.csv"
    m2 = tmp_path / "m2.csv"
    h1 = P.write_manifest(m1, rows, D.MANIFEST_COLUMNS)
    h2 = P.write_manifest(m2, list(reversed(rows)), D.MANIFEST_COLUMNS)
    assert h1 == h2 and m1.read_text().splitlines()[1].startswith("a,")
    assert not any(Path(r["raw_path"]).is_absolute() for r in rows)
    with pytest.raises(P.ReadinessError):
        P.write_manifest(m1, rows[:1], D.MANIFEST_COLUMNS)


def _load_script():
    spec = importlib.util.spec_from_file_location("prep_dhmc", Path(__file__).resolve().parents[2] / "scripts/evaluation/prepare_dhmc_ccrcc_readiness.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_end_to_end_blocked_and_no_writes_outside(tmp_path):
    root = build_store(tmp_path / "store")
    snap = {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
    mod = _load_script()
    done = mod.main(["--root", str(root), "--workers", "2"])
    assert done["cpu_only"] is True and done["gpu_used"] is False and done["raw_unchanged"] is True
    assert done["n_rows_split"] == 7 and done["n_mapped"] == 4 and done["n_usable"] == 1
    assert done["readiness"] == "blocked_data" and done["coverage"] == pytest.approx(1 / 7)
    audit = root / "results/audits/pathobench_readiness/dhmc_ccrcc"
    man = root / "manifests/pathobench_readiness_v1/dhmc_ccrcc/dhmc_ccrcc_manifest.csv"
    for name in ("pathobench_dataset_readiness.csv", "pathobench_task_readiness.csv", "pathobench_missing_data.csv",
                 "pathobench_manifest_index.csv", "RUN_COMPLETE.json"):
        assert (audit / name).exists()
    trow = P.validate_task_row(P.read_rows(audit / "pathobench_task_readiness.csv")[0])
    assert trow["readiness"] == "blocked_data" and "NO GPU" in trow["next_command"] and trow["blocker"]
    assert not Path(trow["manifest_path"]).is_absolute()
    rows = P.read_rows(man)
    assert len(rows) == 7 and not any(Path(r["raw_path"]).is_absolute() for r in rows if r["raw_path"])
    assert {r["slide_id"]: r["mapped"] for r in rows}["DHMC_0004"] == "false"
    miss = P.read_rows(audit / "pathobench_missing_data.csv")
    assert any(m["item_type"] == "format_class" for m in miss) and any(m["item_id"] == "C3N-00003-21" for m in miss)
    aud = json.loads((audit / "dhmc_ccrcc_audit.json").read_text())
    assert aud["dhmc_members_not_in_split"] == 1 and aud["archives"][0]["md5_ok"] is True
    # raw untouched; every new file lives under the two new output dirs of tmp store
    assert all(p.stat().st_mtime_ns == m for p, m in snap.items())
    new = {p for p in root.rglob("*") if p.is_file()} - set(snap)
    assert all(str(p).startswith((str(audit), str(man.parent))) for p in new)
    with pytest.raises(SystemExit):
        mod.main(["--root", str(root)])  # never overwrite

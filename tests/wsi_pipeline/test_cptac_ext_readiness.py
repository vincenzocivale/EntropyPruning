"""Synthetic-DICOM tests for the CPTAC-extended readiness audit (tmp_path only, header parsing, no GPU)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from src.wsi_pipeline import cptac_ext_readiness as ce
from src.wsi_pipeline import pathobench_readiness as pr
from tests.helpers.no_gpu import forbid_gpu

J2K = "1.2.840.10008.1.2.4.90"
_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/evaluation/prepare_cptac_ext_readiness.py"


@pytest.fixture(autouse=True)
def _no_gpu(monkeypatch):
    with forbid_gpu(monkeypatch):
        yield


def write_dcm(path: Path, *, patient="C3L-00001", series, container, image_type=("DERIVED", "PRIMARY", "VOLUME", "NONE"),
              tpm=(1000, 800), spacing_mm=0.00025, ts=J2K, study="1.2.3"):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.77.1.6"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.PatientID, ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.Modality = patient, study, series, "SM"
    ds.ImageType = list(image_type)
    ds.ContainerIdentifier = container
    sd = Dataset()
    sd.SpecimenIdentifier = container
    ds.SpecimenDescriptionSequence = Sequence([sd])
    ds.Rows = ds.Columns = 256
    ds.TotalPixelMatrixColumns, ds.TotalPixelMatrixRows = tpm
    ds.ImagedVolumeWidth = tpm[0] * spacing_mm
    ds.ImagedVolumeHeight = tpm[1] * spacing_mm
    ds.NumberOfFrames = 4
    ds.NumberOfOpticalPaths = 1
    op = Dataset()
    op.ObjectiveLensPower = 40
    ds.OpticalPathSequence = Sequence([op])
    pm = Dataset()
    pm.PixelSpacing = [spacing_mm, spacing_mm]
    sfg = Dataset()
    sfg.PixelMeasuresSequence = Sequence([pm])
    ds.SharedFunctionalGroupsSequence = Sequence([sfg])
    ds.save_as(str(path), enforce_file_format=False)
    # tag the transfer syntax the audit should report (file_meta only; pixels are never present)
    return path


def make_slide(raw: Path, coh: str, case: str, container: str, *, extra=(), spacing=0.00025, levels=2):
    series = generate_uid()
    d = raw / coh / case / "1.2.3" / f"SM_{series}"
    write_dcm(d / "base.dcm", patient=case, series=series, container=container, spacing_mm=spacing, tpm=(1000, 800))
    for i in range(1, levels):
        write_dcm(d / f"lvl{i}.dcm", patient=case, series=series, container=container,
                  image_type=("DERIVED", "PRIMARY", "VOLUME", "RESAMPLED"), tpm=(1000 // 4 ** i, 800 // 4 ** i),
                  spacing_mm=spacing * 4 ** i)
    write_dcm(d / "thumb.dcm", patient=case, series=series, container=container,
              image_type=("DERIVED", "PRIMARY", "THUMBNAIL", "RESAMPLED"), tpm=(100, 80), spacing_mm=spacing * 10)
    for role in extra:
        write_dcm(d / f"{role}.dcm", patient=case, series=series, container=container,
                  image_type=("DERIVED", "PRIMARY", role, "NONE"), tpm=(100, 80), spacing_mm=spacing * 10)
    return series, d


def write_nontissue_series(raw, coh, case, container):
    series = generate_uid()
    d = raw / coh / case / "1.2.3" / f"SM_{series}"
    write_dcm(d / "label.dcm", patient=case, series=series, container=container, image_type=("DERIVED", "PRIMARY", "LABEL", "NONE"))
    write_dcm(d / "ov.dcm", patient=case, series=series, container=container, image_type=("DERIVED", "PRIMARY", "OVERVIEW", "NONE"))
    return series


# ----------------------------------------------------------------- parsing
def test_classify_image_type():
    assert ce.classify_image_type(["DERIVED", "PRIMARY", "VOLUME", "NONE"]) == "VOLUME"
    assert ce.classify_image_type(["DERIVED", "PRIMARY", "OVERVIEW", "NONE"]) == "OVERVIEW"
    assert ce.classify_image_type(["DERIVED", "PRIMARY", "LABEL", "NONE"]) == "LABEL"
    assert ce.classify_image_type(["DERIVED", "PRIMARY", "THUMBNAIL", "RESAMPLED"]) == "THUMBNAIL"
    assert ce.classify_image_type([]) == "OTHER"


def test_mpp_from_pixel_spacing_and_status():
    mx, my, st = ce.mpp_from_header([0.00025, 0.0005], 1.0, 0.4, 2000, 1600)
    assert (round(mx, 4), round(my, 4), st) == (0.5, 0.25, "ok")  # PixelSpacing = [row, col]
    assert ce.mpp_from_header([0.05, 0.05], None, None, None, None)[2] == "implausible"  # 50 um
    assert ce.mpp_from_header([0.00025, 0.00025], 1.0, 1.0, 1000, 1000)[2] == "inconsistent_with_imaged_volume"
    assert ce.mpp_from_header([], None, None, None, None)[2] == "missing"
    assert ce.mpp_from_header([], 0.25, 0.2, 1000, 800)[2] == "ok"  # fallback from imaged volume
    assert ce.codec_of(J2K) == "jpeg2000" and ce.codec_of("1.2.840.10008.1.2.1") == "uncompressed"


def test_read_instance_header_and_series_grouping(tmp_path):
    raw = tmp_path / "raw"
    s1, d1 = make_slide(raw, "cptac_x", "C3L-00001", "C3L-00001-21", extra=("LABEL", "OVERVIEW"), levels=3)
    write_nontissue_series(raw, "cptac_x", "C3L-00001", "C3L-00001-22")
    h = ce.read_instance_header(d1 / "base.dcm", raw, "x")
    assert h["patient_id"] == "C3L-00001" and h["role"] == "VOLUME" and h["container_id"] == "C3L-00001-21"
    assert h["modality"] == "SM" and h["tpm_columns"] == 1000 and h["objective_power"] == 40.0
    assert h["mpp_x"] == pytest.approx(0.25) and not h["error"] and not h["rel_path"].startswith("/")
    assert ce.read_instance_header(d1 / "nonexistent.dcm", raw, "x")["error"]
    inst = ce.scan_cohort(raw, "ccrcc".replace("ccrcc", "ccrcc"), threads=4) if False else None
    files = ce.list_dicom_files(raw, "cptac_x")
    rows = sorted((ce.read_instance_header(p, raw, "x") for p in files), key=lambda r: r["rel_path"])
    series = ce.build_series(rows)
    assert len(series) == 2
    tissue = [s for s in series if s["is_tissue"]]
    assert len(tissue) == 1 and tissue[0]["n_volume"] == 3 and tissue[0]["n_label"] == 1 and tissue[0]["n_overview"] == 1
    assert tissue[0]["n_thumbnail"] == 1 and tissue[0]["n_instances"] == 6
    assert tissue[0]["width"] == 1000 and tissue[0]["base_image_type"].endswith("NONE")  # base = largest VOLUME, not RESAMPLED
    assert tissue[0]["base_rel_path"].endswith("base.dcm") and tissue[0]["mpp_status"] == "ok"
    assert tissue[0]["codec"] == "uncompressed"  # synthetic file is written explicit-VR (header-only test)
    non = [s for s in series if not s["is_tissue"]][0]
    assert non["mpp_status"] == "no_volume" and non["n_label"] == 1
    idx = ce.build_slide_index(series)
    assert set(idx["tissue"]) == {"C3L-00001-21"} and idx["nontissue"] == {"C3L-00001-22"}


# ----------------------------------------------------------------- mapping / coverage / eligibility / decisions
def _idx(ids_tissue, nontissue=(), mpp="ok", dup=()):
    tissue = {i: [dict(patient_id=i.rsplit("-", 1)[0], mpp_status=mpp)] for i in ids_tissue}
    for i in dup:
        tissue[i] = tissue[i] * 2
    return {"tissue": tissue, "nontissue": set(nontissue)}


def _rows(spec):
    # spec: list of (case, slide, label, test_fold0)
    return [{"case_id": c, "slide_id": s, "T": l, **{f"fold_{k}": ("test" if (i + k) % 5 == 0 else "train") for k in range(5)}}
            for i, (c, s, l) in enumerate(spec)]


def test_exact_mapping_ambiguity_and_unmatched():
    rows = _rows([("A", "A-1", "0"), ("A", "A-2", "0"), ("B", "B-1", "1"), ("C", "C-1", "1"), ("D", "D-1", "0"), ("E", "E-1", "1")])
    idx = _idx(["A-1", "A-2", "B-1", "D-1", "E-1"], nontissue=["C-1"], dup=["E-1"])
    m = ce.map_task(rows, idx, composite_ids={"C-1"})
    assert m["status_counts"] == {"ambiguous_multiple_series": 1, "matched": 4, "nontissue_only": 1}
    assert m["cases_matched"] == ["A", "B", "D"] and set(m["cases_unmatched"]) == {"C", "E"}
    assert m["coverage"] == pytest.approx(3 / 5)
    # partial slide coverage of a case does not make the case matched
    m2 = ce.map_task(rows, _idx(["A-1", "B-1", "C-1", "D-1", "E-1"]))
    assert "A" not in m2["cases_matched"] and "A" in m2["cases_any"]
    # invalid MPP is not a match
    assert ce.map_task(rows, _idx(["A-1"], mpp="implausible"))["slides_matched"] == 0
    # composite key is only a diagnostic, never a match
    m3 = ce.map_task([{"case_id": "P", "slide_id": "P-uuid", "T": "0"}], _idx([]), composite_ids={"P-uuid"})
    assert m3["slides_matched"] == 0 and m3["composite_key_hits"] == ["P-uuid"]


def test_per_fold_coverage_arithmetic():
    rows = _rows([(c, f"{c}-1", "0") for c in "ABCDEFGHIJ"])
    folds = ce.fold_coverage(rows, [f"fold_{k}" for k in range(5)], set("ABCDEFGH"))
    assert len(folds) == 5
    for f in folds:
        assert f["train_cases"] + f["test_cases"] == 10 and f["test_cases"] == 2
        assert f["test_mapped"] <= f["test_cases"]
    assert sum(f["test_mapped"] for f in folds) == 8 and sum(f["test_cases"] for f in folds) == 10
    assert folds[0]["test_coverage"] == pytest.approx(folds[0]["test_mapped"] / 2)


def test_eligibility_preview_thresholds():
    def rows_for(n0, n1):
        spec = [(f"c{i}", f"c{i}-1", "0") for i in range(n0)] + [(f"d{i}", f"d{i}-1", "1") for i in range(n1)]
        r = [dict(x, fold_0="test") for x in _rows(spec)]
        return ["case_id", "slide_id", "T", "fold_0"], r
    h, r = rows_for(50, 9)
    assert ce.eligibility(h, r, "T", "classification")[0] == "excluded"
    h, r = rows_for(50, 15)
    assert ce.eligibility(h, r, "T", "classification")[0] == "secondary_low_power"
    h, r = rows_for(50, 25)
    assert ce.eligibility(h, r, "T", "classification")[0] == "primary"


def test_decision_rules():
    kw = dict(mapped=10, split=10, n_unresolved_slides=0, n_split_slides=10, status_counts={})
    assert ce.decide_state(1.0, "primary", True, **kw) == ("ready_for_gpu_extraction", "")
    st, b = ce.decide_state(0.98, "secondary_low_power", True, **kw)
    assert st == "ready_for_gpu_extraction" and not b
    st, b = ce.decide_state(1.0, "excluded", True, **kw)
    assert st == "excluded_by_protocol" and b
    st, b = ce.decide_state(1.0, "primary", False, **kw)
    assert st == "blocked_data" and "no DICOM SM decoder in the pipeline" in b
    st, b = ce.decide_state(122 / 245, "primary", True, mapped=122, split=245, n_unresolved_slides=123, n_split_slides=245,
                            status_counts={"unmatched": 123, "matched": 122})
    assert st == "blocked_data" and "mapped 122/245 = 0.498 < 0.98" in b and "123 split slides" in b
    assert not ce.decoder_ok({"pipeline_dicom_adapter": False, "wsidicom": True})
    assert ce.PIPELINE_HAS_DICOM_ADAPTER is False


# ----------------------------------------------------------------- end to end on a synthetic store
def _load_script():
    spec = importlib.util.spec_from_file_location("prep_cptac_ext", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tsv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(["\t".join(header)] + ["\t".join(map(str, r)) for r in rows]) + "\n")


def _synthetic_store(tmp_path):
    root = tmp_path / "store"
    mod = _load_script()
    raw = root / mod.RAW_REL
    cases = [f"C3L-{i:05d}" for i in range(1, 41)]
    for c in cases[:38]:  # two split cases have no raw slides
        make_slide(raw, "cptac_ccrcc", c, f"{c}-21")
    fam = root / mod.SPLIT_REL / "cptac_ccrcc" / "BAP1_mutation"
    rows = []
    for i, c in enumerate(cases):
        lab = 1 if i < 25 else 0
        rows.append([c, f"{c}-21", lab] + ["test" if (i + k) % 5 == 0 else "train" for k in range(5)])
    _tsv(fam / "k=all.tsv", ["case_id", "slide_id", "BAP1_mutation"] + [f"fold_{k}" for k in range(5)], rows)
    (fam / "config.yaml").write_text("task_type: classification\ntask_col: BAP1_mutation\n")
    return root, mod


def test_end_to_end_synthetic_blocked_by_coverage_then_decoder(tmp_path, monkeypatch):
    root, mod = _synthetic_store(tmp_path)
    out, man = tmp_path / "out", tmp_path / "man"
    res = mod.audit(root, out, man, threads=4, cohorts=["ccrcc"])
    (row,) = res["task_rows"]
    assert row["mapped_cases"] == 38 and row["split_cases"] == 40 and float(row["coverage"]) == pytest.approx(0.95)
    assert row["readiness"] == "blocked_data" and "mapped 38/40 = 0.950 < 0.98" in row["blocker"]
    rc = json.loads((out / "RUN_COMPLETE.json").read_text())
    assert rc["cpu_only"] is True and rc["gpu_used"] is False and rc["raw_unchanged"] is True and rc["n_cohorts"] == 1
    assert rc["n_header_reads"] == 38 * 3
    # frozen manifest: relative paths, sorted, deterministic
    mtext = (man / "cptac_ext_ccrcc_manifest.csv").read_text()
    lines = mtext.splitlines()
    assert lines[0].split(",") == list(ce.MANIFEST_COLUMNS) and len(lines) == 1 + 38
    assert str(tmp_path) not in mtext and "/store/" not in mtext
    ids = [l.split(",")[0] for l in lines[1:]]
    assert ids == sorted(ids)
    assert pr.sha256_file(man / "cptac_ext_ccrcc_manifest.csv") == res["dataset_rows"][0]["manifest_sha256"]
    # contract files valid and re-readable
    for name in ("pathobench_dataset_readiness.csv", "pathobench_task_readiness.csv", "pathobench_missing_data.csv",
                 "pathobench_manifest_index.csv"):
        assert (out / name).is_file()
    for r in pr.read_rows(out / "pathobench_task_readiness.csv"):
        pr.validate_task_row(r)
    # determinism: a second run into fresh dirs freezes identical bytes
    res2 = mod.audit(root, tmp_path / "out2", tmp_path / "man2", threads=1, cohorts=["ccrcc"])
    assert res2["dataset_rows"][0]["manifest_sha256"] == res["dataset_rows"][0]["manifest_sha256"]
    assert (tmp_path / "man2/cptac_ext_series_index.csv").read_text() == (man / "cptac_ext_series_index.csv").read_text()
    # with full coverage but no decoder -> still blocked (decoder text); with a decoder -> ready_for_gpu_extraction
    fam = root / mod.SPLIT_REL / "cptac_ccrcc" / "BAP1_mutation"
    _tsv(fam / "k=all.tsv", ["case_id", "slide_id", "BAP1_mutation", "fold_0"],
         [[f"C3L-{i:05d}", f"C3L-{i:05d}-21", i % 2, "train" if i % 10 == 0 else "test"] for i in range(1, 39)])
    r3 = mod.audit(root, tmp_path / "out3", tmp_path / "man3", threads=2, cohorts=["ccrcc"])["task_rows"][0]
    assert r3["readiness"] == "blocked_data" and "no DICOM SM decoder in the pipeline" in r3["blocker"] and float(r3["coverage"]) == 1.0
    monkeypatch.setattr(ce, "PIPELINE_HAS_DICOM_ADAPTER", True)
    r4 = mod.audit(root, tmp_path / "out4", tmp_path / "man4", threads=2, cohorts=["ccrcc"])["task_rows"][0]
    assert r4["readiness"] == "ready_for_gpu_extraction" and r4["next_command"] and not r4["blocker"]


def test_no_writes_outside_outputs(tmp_path):
    root, mod = _synthetic_store(tmp_path)
    before = sorted(str(p) for p in (root).rglob("*"))
    mod.audit(root, tmp_path / "o", tmp_path / "m", threads=2, cohorts=["ccrcc"])
    assert sorted(str(p) for p in root.rglob("*")) == before  # store (raw + splits) untouched
    h1, n1 = ce.tree_listing_hash(root)
    h2, n2 = ce.tree_listing_hash(root)
    assert h1 == h2 and n1 == n2


def test_readiness_validation_rejects_bad_rows():
    bad = dict(dataset="d", task="t", raw_available="yes", raw_format="dicom", mapped_cases=1, split_cases=2, coverage=0.5,
               mpp_status="ok", manifest_path="m", cache_full_status="absent", cache_eaf_status="absent", blocker="",
               readiness="ready_for_gpu_extraction", next_command="x", disk_estimate_gb="", notes="")
    with pytest.raises(pr.ReadinessError):
        pr.validate_task_row(bad)

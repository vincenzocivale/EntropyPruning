"""CPU tests for src/wsi_pipeline/camelyon.py (labels, folds, annotations, retention, multiclass bootstrap)."""
import numpy as np
import pytest

pytest.importorskip("shapely")
pytest.importorskip("sklearn")

from src.wsi_pipeline import camelyon as cam  # noqa: E402

XML = """<?xml version="1.0"?><ASAP_Annotations><Annotations>
<Annotation Name="A" Type="Polygon" PartOfGroup="Tumor"><Coordinates>
<Coordinate Order="0" X="0" Y="0"/><Coordinate Order="1" X="200" Y="0"/><Coordinate Order="2" X="200" Y="100"/><Coordinate Order="3" X="0" Y="100"/>
</Coordinates></Annotation>
<Annotation Name="B" Type="Polygon" PartOfGroup="Exclusion"><Coordinates>
<Coordinate Order="0" X="150" Y="0"/><Coordinate Order="1" X="200" Y="0"/><Coordinate Order="2" X="200" Y="100"/><Coordinate Order="3" X="150" Y="100"/>
</Coordinates></Annotation>
<Annotation Name="C" Type="Dot" PartOfGroup="None"><Coordinates><Coordinate Order="0" X="5" Y="5"/></Coordinates></Annotation>
</Annotations></ASAP_Annotations>"""


def test_xml_geometry_and_tile_area(tmp_path):
    p = tmp_path / "tumor_001.xml"
    p.write_text(XML)
    ann = cam.parse_asap_xml(p)
    assert len(ann.tumour) == 1 and len(ann.exclusion) == 1
    g = cam.tumour_geometry(ann)
    assert g.area == pytest.approx(150 * 100)
    area = cam.tile_tumour_area(np.array([[0, 0], [100, 0], [200, 0], [0, 100]]), 100, g)
    assert area.tolist() == pytest.approx([10000, 5000, 0, 0])
    assert cam.max_diameter_um(g, 1.0) == pytest.approx(np.hypot(150, 100))


def test_tnm_classes():
    assert [cam.tnm_size_class(d) for d in (0, 150, 1000, 2500)] == ["negative", "itc", "micro", "macro"]


def test_retention_stats():
    area = np.array([100.0, 50.0, 0, 0])
    st = cam.retention_stats(area, np.array([0, 2]), 10)
    assert st["budget"] == 0.5 and st["tumour_tile_retention"] == 0.5
    assert st["tumour_area_retention"] == pytest.approx(100 / 150)
    assert st["tumour_tile_enrichment"] == pytest.approx(1.0)
    st2 = cam.retention_stats(area, np.array([0, 2]), 10, min_frac=0.6)  # only tile 0 (frac 1.0) is tumour
    assert st2["n_tumour_tiles"] == 1 and st2["tumour_tile_retention"] == 1.0
    with pytest.raises(ValueError):
        cam.retention_stats(area, np.array([7]), 10)


def test_folds_grouped_and_stratified():
    pats = [f"p{i // 5}" for i in range(100)]
    lab = [["negative", "itc", "micro", "macro", "negative"][i % 5] for i in range(100)]
    f = cam.patient_grouped_folds(lab, pats, seed=42)
    assert set(f) == set(range(5))
    for p in set(pats):
        assert len({f[i] for i in range(100) if pats[i] == p}) == 1
    assert not np.array_equal(f, cam.patient_grouped_folds(lab, pats, seed=43))


def test_labels(tmp_path):
    c16 = tmp_path / "c16"
    (c16 / "evaluation").mkdir(parents=True)
    (c16 / "annotations").mkdir()
    (c16 / "annotations" / "tumor_001.xml").write_text(XML)
    (c16 / "evaluation" / "reference.csv").write_text(
        "image,type,class,center\nnormal_001.tif,Normal,negative,0\ntumor_001.tif,Tumor,macro,1\ntest_001.tif,Tumor,micro,0\n")
    s = {x.slide_id: x for x in cam.c16_labels(c16)}
    assert s["tumor_001"].binary == 1 and s["tumor_001"].has_annotation and s["test_001"].split == "test"
    c17 = tmp_path / "c17"
    (c17 / "annotations").mkdir(parents=True)
    (c17 / "stages.csv").write_text("patient,stage,center\npatient_000.zip,pN1,0\npatient_000_node_0.tif,itc,0\n"
                                    "patient_000_node_1.tif,negative,0\n")
    s17 = cam.c17_labels(c17, ["patient_150_node_2.tif"])
    assert [x.lesion for x in s17] == ["itc", "negative", ""]
    assert s17[2].center == 2 and s17[0].patient_id == "patient_000"


def test_multiclass_bootstrap_identity():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(4), 10)
    p = rng.dirichlet(np.ones(4), size=40)
    p[np.arange(40), y] += 1
    p /= p.sum(1, keepdims=True)
    r = cam.paired_delta_multiclass_patient_clustered(y, [f"p{i // 2}" for i in range(40)], p, p, n_bootstrap=50)
    assert r["delta"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0 and r["value_a"] > 0.8


def test_non_inferiority():
    assert cam.non_inferiority(-0.019) == "pass" and cam.non_inferiority(-0.03) == "fail"
    assert cam.non_inferiority(float("nan")) == "na"

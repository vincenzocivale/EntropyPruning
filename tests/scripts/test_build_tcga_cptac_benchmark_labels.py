"""Synthetic tests for the CPTAC-harmonized TCGA label mode (no network, no real data)."""
from __future__ import annotations

import builtins
import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.wsi_pipeline import tcga_label_harmonization as th

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "data" / "build_tcga_cptac_benchmark_labels.py"
_spec = importlib.util.spec_from_file_location("build_tcga_cptac_labels_for_test", _PATH)
mod = importlib.util.module_from_spec(_spec)
sys.modules["build_tcga_cptac_labels_for_test"] = mod
_spec.loader.exec_module(mod)  # type: ignore[union-attr]

STUDY = "brca_tcga_pan_can_atlas_2018"


def _mut(patient, gene, cls):
    return {"patientId": patient, "sampleId": patient + "-01", "gene": {"hugoGeneSymbol": gene}, "mutationType": cls}


def _slides(n):
    return {f"TCGA-AA-{i:04d}-01Z-00-DX1.u": f"TCGA-AA-{i:04d}" for i in range(n)}


def _cache(tmp_path, *, rows, sequenced, scores=None):
    d = tmp_path / "cache"
    d.mkdir()
    (d / f"{STUDY}_mutations_PIK3CA.json").write_text(json.dumps(rows))
    (d / f"{STUDY}_sequenced_sample_ids.json").write_text(json.dumps({"sample_ids": [p + "-01" for p in sequenced]}))
    return d


def _std(tmp_path, cohort, task, labels):
    p = tmp_path / "std" / cohort / "labels" / f"{task}.csv"
    th.write_labels(p, labels)
    return tmp_path / "std", p


def test_variant_class_sets_per_gene():
    assert "Splice_Region" not in th.GENE_CLASSES["PIK3CA"] and "Splice_Site" in th.GENE_CLASSES["PIK3CA"]
    assert "Splice_Site" not in th.GENE_CLASSES["KRAS"] and "Missense_Mutation" in th.GENE_CLASSES["KRAS"]
    assert th.GENE_CLASSES["TP53"] == th.GENE_CLASSES["EGFR"] == th.GENE_CLASSES["STK11"]


def test_variant_class_filtering():
    rows = [_mut("P1", "PIK3CA", "Missense_Mutation"), _mut("P2", "PIK3CA", "Splice_Region"),
            _mut("P3", "PIK3CA", "Splice_Site"), _mut("P4", "TP53", "Missense_Mutation"), _mut("P5", "PIK3CA", "Silent")]
    assert th.mutated_patients(rows, "PIK3CA", th.GENE_CLASSES["PIK3CA"]) == {"P1", "P3"}
    assert th.mutated_patients([_mut("K1", "KRAS", "Splice_Site"), _mut("K2", "KRAS", "Frame_Shift_Del")], "KRAS",
                               th.GENE_CLASSES["KRAS"]) == {"K2"}


def test_sequenced_only_and_unsequenced_dropped_not_zero():
    slides = _slides(4)
    p = list(slides.values())
    labels, dropped = th.harmonize_mutation(slides, {p[0]}, {p[0], p[1]})
    assert labels == {list(slides)[0]: 1, list(slides)[1]: 0}
    assert sorted(dropped) == sorted(list(slides)[2:]) and not set(dropped) & set(labels)


def test_build_writes_only_new_root_and_provenance(tmp_path, monkeypatch):
    slides = _slides(6)
    p = list(slides.values())
    rows = [_mut(p[0], "PIK3CA", "Missense_Mutation"), _mut(p[1], "PIK3CA", "Splice_Region")]
    cache = _cache(tmp_path, rows=rows, sequenced=p[:4])
    old = {s: int(pid in (p[0], p[1])) for s, pid in slides.items()}
    std_root, std_file = _std(tmp_path, "TCGA-BRCA", "pik3ca_mutation", old)
    before = std_file.read_bytes()
    opened_w = []
    real_open = Path.open

    def spy(self, mode="r", *a, **k):
        if any(c in mode for c in "wax+"):
            opened_w.append(self.resolve())
        return real_open(self, mode, *a, **k)
    monkeypatch.setattr(Path, "open", spy)
    real_wt = Path.write_text
    monkeypatch.setattr(Path, "write_text", lambda self, *a, **k: (opened_w.append(self.resolve()), real_wt(self, *a, **k))[1])
    out = tmp_path / "harm"
    prov = th.build_harmonized(slides_of={"TCGA-BRCA": slides}, cache_dir=cache, standard_root=std_root, out_root=out,
                               git_sha="abc", pairs=[("TCGA-BRCA", "pik3ca_mutation")])
    monkeypatch.undo()
    assert std_file.read_bytes() == before                               # standard file untouched
    assert all(std_root.resolve() not in q.parents for q in opened_w) and opened_w
    new = th.read_labels(out / "TCGA-BRCA/labels/pik3ca_mutation.csv")
    assert set(new) == set(list(slides)[:4])                             # unsequenced dropped
    assert new[list(slides)[0]] == 1 and new[list(slides)[1]] == 0       # Splice_Region-only patient flipped 1 -> 0
    e = prov["tasks"]["TCGA-BRCA/pik3ca_mutation"]
    assert e["n_dropped_unsequenced"] == 2 and e["n_labels_flipped"] == 1 and e["n_slides_dropped_vs_standard"] == 2
    assert e["variant_classes"] == sorted(th.GENE_CLASSES["PIK3CA"]) and prov["git_sha"] == "abc" and not prov["network_used"]
    assert set(prov["api_response_sha256"]) == {f"{STUDY}_mutations_PIK3CA.json", f"{STUDY}_sequenced_sample_ids.json"}
    assert json.loads((out / th.PROVENANCE_NAME).read_text()) == prov
    assert th.provenance_sha(out)
    with (out / "TCGA-BRCA/labels/pik3ca_mutation.csv").open() as f:
        assert next(csv.reader(f)) == ["slide_id", "label"]


def test_refuses_output_into_standard_root(tmp_path):
    slides = _slides(2)
    cache = _cache(tmp_path, rows=[], sequenced=list(slides.values()))
    with pytest.raises(ValueError):
        th.build_harmonized(slides_of={"TCGA-BRCA": slides}, cache_dir=cache, standard_root=tmp_path / "s", out_root=tmp_path / "s",
                            pairs=[("TCGA-BRCA", "pik3ca_mutation")])


def test_msi_unchanged_definition():
    slides = _slides(3)
    p = list(slides.values())
    out = th.msi_labels(slides, {p[0]: "12.5", p[1]: "9.99"})
    assert out == {list(slides)[0]: 1, list(slides)[1]: 0}              # >= 10; no score -> absent (not dropped-as-0)


def test_cli_flag_harmonize_uses_cache_no_network(tmp_path, monkeypatch, capsys):
    root = tmp_path / "root"
    wl = root / "datasets/downstream/wsi_level"
    slides = _slides(4)
    man = wl / "tcga_v1/manifests"
    man.mkdir(parents=True)
    for cohort in sorted({c for c, _ in th.PAIRS}):
        (man / f"{cohort}_custom_list_of_wsis.csv").write_text("wsi\n" + "".join(f"x/{s}.svs\n" for s in slides))
    cache = root / "sources/cptac_molecular/tcga_cbioportal"
    cache.mkdir(parents=True)
    for cohort, task in th.PAIRS:
        study = th.STUDY_OF[cohort]
        if task == "msi_status":
            (cache / f"{study}_clinical_sample_msi.json").write_text(json.dumps(
                [{"patientId": q, "clinicalAttributeId": "MSI_SENSOR_SCORE", "value": "11"} for q in slides.values()]))
        else:
            g = th.gene_of(task)
            (cache / f"{study}_mutations_{g}.json").write_text("[]")
            (cache / f"{study}_sequenced_sample_ids.json").write_text(json.dumps({"sample_ids": [q + "-01" for q in list(slides.values())[:3]]}))
    monkeypatch.setenv("EAF_WSI_ROOT", str(root))
    monkeypatch.setattr(mod, "requests", None)                           # any network call would raise
    assert mod.main(["--harmonize-cptac"]) == 0
    hroot = wl / th.HARMONIZED_DIRNAME
    assert (hroot / "TCGA-LUAD/labels/tp53_mutation.csv").is_file() and (hroot / th.PROVENANCE_NAME).is_file()
    assert len(th.read_labels(hroot / "TCGA-LUAD/labels/tp53_mutation.csv")) == 3
    assert not (wl / "TCGA-LUAD").exists()                               # standard root untouched (never created)

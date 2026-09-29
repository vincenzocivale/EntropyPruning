"""CPTAC-harmonized TCGA labels for the six external_v1 tasks (pure logic + a small writer).

The standard TCGA builder (``scripts/data/build_tcga_cptac_benchmark_labels.py``) counts any cBioPortal MC3
mutation row (incl. ``Splice_Region``) and labels TCGA patients that are absent from the
``{study}_sequenced`` sample list as wildtype.  The CPTAC arm (official paper definitions, see
``label_equivalence.py`` and the audit under ``results/audits/cptac_label_equivalence``) uses a per-gene
variant-class set and EXCLUDES no-calls.  This module rebuilds the TCGA labels with the CPTAC definition and
writes them to a NEW root; the standard label files are only ever read.

No model performance is involved anywhere.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from src.wsi_pipeline.label_equivalence import NONSILENT_CODING, PROTEIN_ALTERING

HARMONIZED_DIRNAME = "tcga_v1_cptac_harmonized"
PROVENANCE_NAME = "harmonization_provenance.json"
MSI_THRESHOLD = 10.0

# (TCGA cohort, task) pairs of the six external tasks -> harmonization spec.
# KRAS: protein-altering only (Vasaikar-style); other genes: non-silent coding incl. Splice_Site/Nonstop/TSS, no Splice_Region.
STUDY_OF = {
    "TCGA-BRCA": "brca_tcga_pan_can_atlas_2018",
    "TCGA-COAD": "coadread_tcga_pan_can_atlas_2018",
    "TCGA-READ": "coadread_tcga_pan_can_atlas_2018",
    "TCGA-LUAD": "luad_tcga_pan_can_atlas_2018",
}
GENE_CLASSES: dict[str, frozenset[str]] = {
    "PIK3CA": NONSILENT_CODING, "KRAS": PROTEIN_ALTERING, "EGFR": NONSILENT_CODING,
    "STK11": NONSILENT_CODING, "TP53": NONSILENT_CODING,
}
PAIRS: tuple[tuple[str, str], ...] = (
    ("TCGA-BRCA", "pik3ca_mutation"),
    ("TCGA-COAD", "kras_mutation"), ("TCGA-READ", "kras_mutation"),
    ("TCGA-COAD", "msi_status"), ("TCGA-READ", "msi_status"),
    ("TCGA-LUAD", "egfr_mutation"), ("TCGA-LUAD", "stk11_mutation"), ("TCGA-LUAD", "tp53_mutation"),
)
DEFINITIONS = {
    "mutation": ("mutant = >=1 cBioPortal PanCanAtlas MC3 mutation row of the gene with mutationType in the listed classes "
                 "(CPTAC official definition, paper-only); wildtype = sequenced patient (in {study}_sequenced) without such a row; "
                 "unsequenced patients are DROPPED (no-call), never labelled 0"),
    "msi": ("UNCHANGED vs standard labels: MSIsensor score >= 10 (TCGA has no MSMuTect column; CPTAC uses MSMuTect >= 40 "
            "MS-INDELs) -- documented mismatch, kept by decision"),
}


def gene_of(task: str) -> str:
    return task.split("_")[0].upper()


def patient_of(barcode: str) -> str:
    return barcode[:12]


def sequenced_patients(sample_ids: Iterable[str]) -> set[str]:
    return {patient_of(s) for s in sample_ids}


def mutated_patients(rows: Iterable[Mapping[str, Any]], gene: str, classes: frozenset[str]) -> set[str]:
    """Patients with >=1 row of `gene` whose mutationType is in `classes`."""
    out = set()
    for r in rows:
        sym = (r.get("gene") or {}).get("hugoGeneSymbol") or r.get("hugoGeneSymbol")
        if sym == gene and r.get("mutationType") in classes:
            out.add(r.get("patientId") or patient_of(r["sampleId"]))
    return out


def harmonize_mutation(slide_to_patient: Mapping[str, str], mutated: set[str], sequenced: set[str]) -> tuple[dict[str, int], list[str]]:
    """(slide->label restricted to sequenced patients, dropped slide ids).  Mutant patients count as sequenced."""
    labels: dict[str, int] = {}
    dropped: list[str] = []
    for sid, pid in slide_to_patient.items():
        if pid in sequenced or pid in mutated:
            labels[sid] = int(pid in mutated)
        else:
            dropped.append(sid)
    return labels, sorted(dropped)


def msi_labels(slide_to_patient: Mapping[str, str], score_by_patient: Mapping[str, str]) -> dict[str, int]:
    """Identical to the standard builder: MSIsensor >= 10; patients without a parsable score are absent."""
    out = {}
    for sid, pid in slide_to_patient.items():
        s = score_by_patient.get(pid)
        if s is None:
            continue
        try:
            out[sid] = int(float(s) >= MSI_THRESHOLD)
        except ValueError:
            continue
    return out


def read_labels(path: Path) -> dict[str, int]:
    with Path(path).open() as f:
        return {r["slide_id"]: int(float(r["label"])) for r in csv.DictReader(f) if r.get("label") not in (None, "")}


def write_labels(path: Path, labels: Mapping[str, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slide_id", "label"])
        for sid, y in sorted(labels.items()):
            w.writerow([sid, y])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize(labels: Mapping[str, int]) -> dict[str, Any]:
    pats: dict[str, set[int]] = {}
    for sid, y in labels.items():
        pats.setdefault(patient_of(sid), set()).add(y)
    return {"n_slides": len(labels), "n_patients": len(pats),
            "slides_neg_pos": [sum(1 for y in labels.values() if y == 0), sum(1 for y in labels.values() if y == 1)],
            "patients_neg_pos": [sum(1 for s in pats.values() if s == {0}), sum(1 for s in pats.values() if s == {1})]}


def compare_to_standard(new: Mapping[str, int], old: Mapping[str, int] | None) -> dict[str, Any]:
    if old is None:
        return {"old": None, "n_labels_flipped": None, "n_slides_dropped_vs_standard": None, "n_slides_added_vs_standard": None,
                "n_patients_flipped": None}
    common = set(new) & set(old)
    flipped = [s for s in common if new[s] != old[s]]
    return {"old": summarize(old), "n_labels_flipped": len(flipped),
            "n_patients_flipped": len({patient_of(s) for s in flipped}),
            "flip_direction": {"1_to_0": sum(1 for s in flipped if old[s] == 1), "0_to_1": sum(1 for s in flipped if old[s] == 0)},
            "n_slides_dropped_vs_standard": len(set(old) - set(new)), "n_slides_added_vs_standard": len(set(new) - set(old))}


def provenance_sha(root: Path) -> str | None:
    p = Path(root) / PROVENANCE_NAME
    return sha256_file(p) if p.is_file() else None


def build_harmonized(*, slides_of: Mapping[str, Mapping[str, str]], cache_dir: Path, standard_root: Path, out_root: Path,
                     git_sha: str | None = None, pairs: Iterable[tuple[str, str]] = PAIRS) -> dict[str, Any]:
    """Build every (cohort, task) pair from the cached cBioPortal JSON (no network).  `slides_of[cohort]` = slide->patient.
    Reads `standard_root` only; writes only under `out_root` (must differ from `standard_root`)."""
    cache_dir, standard_root, out_root = Path(cache_dir), Path(standard_root), Path(out_root)
    if out_root.resolve() == standard_root.resolve():
        raise ValueError("harmonized root must be a NEW root distinct from the standard label root")
    api_sha: dict[str, str] = {}
    prov_tasks: dict[str, Any] = {}
    for cohort, task in pairs:
        study = STUDY_OF[cohort]
        slide_to_patient = slides_of[cohort]
        entry: dict[str, Any] = {"cohort": cohort, "task": task, "study": study}
        if task == "msi_status":
            f = cache_dir / f"{study}_clinical_sample_msi.json"
            api_sha[f.name] = sha256_file(f)
            scores: dict[str, str] = {}
            for r in json.loads(f.read_text()):
                if r["clinicalAttributeId"] == "MSI_SENSOR_SCORE":
                    scores.setdefault(r["patientId"], r["value"])
            labels = msi_labels(slide_to_patient, scores)
            entry.update(definition=DEFINITIONS["msi"], variant_classes=None, n_dropped_unsequenced=0, sources=[f.name])
        else:
            gene = gene_of(task)
            classes = GENE_CLASSES[gene]
            fm, fs = cache_dir / f"{study}_mutations_{gene}.json", cache_dir / f"{study}_sequenced_sample_ids.json"
            for f in (fm, fs):
                api_sha[f.name] = sha256_file(f)
            seq = sequenced_patients(json.loads(fs.read_text())["sample_ids"])
            mut = mutated_patients(json.loads(fm.read_text()), gene, classes)
            labels, dropped = harmonize_mutation(slide_to_patient, mut, seq)
            entry.update(definition=DEFINITIONS["mutation"], variant_classes=sorted(classes), n_dropped_unsequenced=len(dropped),
                         n_dropped_unsequenced_patients=len({slide_to_patient[s] for s in dropped}),
                         sources=[fm.name, fs.name])
        old_path = standard_root / cohort / "labels" / f"{task}.csv"
        entry["new"] = summarize(labels)
        entry.update(compare_to_standard(labels, read_labels(old_path) if old_path.is_file() else None))
        write_labels(out_root / cohort / "labels" / f"{task}.csv", labels)
        prov_tasks[f"{cohort}/{task}"] = entry
    prov = {"schema": "eaf.tcga_cptac_harmonized_labels.v1", "root": str(out_root), "standard_root": str(standard_root),
            "git_sha": git_sha, "api_response_sha256": api_sha, "cache_dir": str(cache_dir), "network_used": False,
            "tasks": prov_tasks}
    (out_root / PROVENANCE_NAME).write_text(json.dumps(prov, indent=2))
    return prov

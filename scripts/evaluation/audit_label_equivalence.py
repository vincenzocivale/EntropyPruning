#!/usr/bin/env python
"""TCGA <-> CPTAC label-equivalence audit for the six external_v1 tasks.

Regenerates the CPTAC labels from the ORIGINAL public molecular tables (CPTAC publications as
distributed through the cBioPortal datahub, plus the GDC-harmonised CPTAC studies as a secondary
check) and compares them case-by-case with the on-disk Patho-Bench-derived labels
(datasets/downstream/wsi_level/CPTAC-*/labels/*.csv, joined to case ids through the CPTAC manifest).
It also re-derives the TCGA labels from the cBioPortal PanCanAtlas data cached under
``sources/cptac_molecular/tcga_cbioportal`` and quantifies how many TCGA calls would change under
CPTAC semantics.

Read-only w.r.t. everything existing; writes only under
``$EAF_WSI_ROOT/results/audits/cptac_label_equivalence/``.  Model performance is never used.

Usage:  EAF_WSI_ROOT=... python scripts/evaluation/audit_label_equivalence.py [--out DIR]
Inputs are downloaded beforehand into $EAF_WSI_ROOT/sources/cptac_molecular/ (see SOURCES below;
the driver does not fetch anything -- missing files mark the task ``unreachable``).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.wsi_pipeline import label_equivalence as le  # noqa: E402

WSI_LEVEL = "datasets/downstream/wsi_level"
MOL = "sources/cptac_molecular"
DATAHUB = f"{MOL}/cbioportal_datahub"
TCGA_DIR = f"{MOL}/tcga_cbioportal"
OUT_SUBDIR = "results/audits/cptac_label_equivalence"

# --------------------------------------------------------------------------------------
# Task table.  ``primary_classes`` is fixed a priori from the documented official definition
# (never from agreement with Patho-Bench).
# --------------------------------------------------------------------------------------
TASKS: list[dict[str, Any]] = [
    dict(task_id="external_tcga_cptac_brca_pik3ca", gene="PIK3CA", kind="mut", cptac_cohort="CPTAC-BRCA",
         manifest_key="cptac_brca", pb_col="PIK3CA_mutation", pb_split="cptac_brca",
         tcga_cohorts=["TCGA-BRCA"], tcga_col="pik3ca_mutation", tcga_study="brca_tcga_pan_can_atlas_2018",
         official="krug_maf", primary_classes="nonsilent_coding", gdc="breast_cptac_gdc"),
    dict(task_id="external_tcga_cptac_crc_kras", gene="KRAS", kind="mut", cptac_cohort="CPTAC-COAD",
         manifest_key="cptac_coad", pb_col="KRAS_mutation", pb_split="cptac_coad",
         tcga_cohorts=["TCGA-COAD", "TCGA-READ"], tcga_col="kras_mutation",
         tcga_study="coadread_tcga_pan_can_atlas_2018", official="vasaikar_maf",
         primary_classes="protein_altering", gdc="coad_cptac_gdc"),
    dict(task_id="external_tcga_cptac_crc_msi", gene=None, kind="msi", cptac_cohort="CPTAC-COAD",
         manifest_key="cptac_coad", pb_col="MSI_H", pb_split="cptac_coad",
         tcga_cohorts=["TCGA-COAD", "TCGA-READ"], tcga_col="msi_status",
         tcga_study="coadread_tcga_pan_can_atlas_2018", official="vasaikar_msi", primary_classes=None, gdc=None),
    dict(task_id="external_tcga_cptac_luad_egfr", gene="EGFR", kind="mut", cptac_cohort="CPTAC-LUAD",
         manifest_key="cptac_luad", pb_col="EGFR_mutation", pb_split="cptac_luad",
         tcga_cohorts=["TCGA-LUAD"], tcga_col="egfr_mutation", tcga_study="luad_tcga_pan_can_atlas_2018",
         official="gillette_status", primary_classes="nonsilent_coding", gdc="luad_cptac_gdc"),
    dict(task_id="external_tcga_cptac_luad_stk11", gene="STK11", kind="mut", cptac_cohort="CPTAC-LUAD",
         manifest_key="cptac_luad", pb_col="STK11_mutation", pb_split="cptac_luad",
         tcga_cohorts=["TCGA-LUAD"], tcga_col="stk11_mutation", tcga_study="luad_tcga_pan_can_atlas_2018",
         official="gillette_status", primary_classes="nonsilent_coding", gdc="luad_cptac_gdc"),
    dict(task_id="external_tcga_cptac_luad_tp53", gene="TP53", kind="mut", cptac_cohort="CPTAC-LUAD",
         manifest_key="cptac_luad", pb_col="TP53_mutation", pb_split="cptac_luad",
         tcga_cohorts=["TCGA-LUAD"], tcga_col="tp53_mutation", tcga_study="luad_tcga_pan_can_atlas_2018",
         official="gillette_status", primary_classes="nonsilent_coding", gdc="luad_cptac_gdc"),
]

OFFICIAL_INFO = {
    "krug_maf": dict(
        study="brca_cptac_2020", pmid="33212010", pmc="PMC8077737",
        text=("Krug et al. 2020 Cell (CPTAC BRCA, 122 tumours): WES somatic mutations from the Broad CGA WES "
              "Characterization Pipeline on Terra (MuTect SNVs + Strelka INDELs, hg19, PoN filter); mutant = >=1 "
              "non-silent coding row (Missense/Nonsense/Frame_Shift/In_Frame/Splice_Site/Nonstop/Translation_Start_Site) "
              "in the gene of the study MAF (cBioPortal datahub brca_cptac_2020/data_mutations.txt); wildtype = "
              "sequenced tumour without such a row. The paper text gives no explicit variant-class filter, so this "
              "class set is the a-priori choice (any_row / protein_altering are reported as alternatives)."),
    ),
    "vasaikar_maf": dict(
        study="coad_cptac_2019", pmid="31031003", pmc="PMC6768830",
        text=("Vasaikar et al. 2019 Cell (CPTAC-2 prospective colon, 106 WXS tumours): MuTect2 SNVs/INDELs (short-"
              "tandem-repeat regions filtered) + MSMuTect MS-INDELs, annotated with ANNOVAR; STAR Methods: 'filtered "
              "for protein altering events including non-synonymous SNVs, frameshift INDELs, non-frameshift INDELs, "
              "and stop gains'. mutant = >=1 protein-altering row (Missense/Nonsense/Frame_Shift/In_Frame) in the gene "
              "of coad_cptac_2019/data_mutations.txt; wildtype = sequenced tumour without one."),
    ),
    "vasaikar_msi": dict(
        study="coad_cptac_2019", pmid="31031003", pmc="PMC6768830",
        text=("Vasaikar et al. 2019: MSMuTect-fisher (Fisher exact p<0.001 per microsatellite locus); 'Using 40 MS "
              "INDELs as a cutoff, we separated the samples into an MSI-high (MSI-H) group and a microsatellite stable "
              "(MSS) group' (bimodal; n=24 MSI-H, n=82 MSS; agreed 100% with PCR MSI testing in the 85 tested "
              "samples). Labels: coad_cptac_2019 clinical sample MSI_STATUS (MSI-H vs MSS; '[Not Available]' = no call)."),
    ),
    "gillette_status": dict(
        study="luad_cptac_2020", pmid="32649874", pmc="PMC7373300",
        text=("Gillette et al. 2020 Cell (CPTAC LUAD, 110 tumours): somatic calls from WES (SomaticWrapper/CPTAC "
              "pipeline, hg38); paper: 'After excluding silent mutations, samples were separated into mutated and WT "
              "groups'. Labels: Table S1 columns <GENE>_MUTATION_STATUS (1 = mutated) as redistributed in the cBioPortal "
              "datahub luad_cptac_2020 clinical sample file; the accompanying <GENE>_MUTATION column lists the classes "
              "(Missense, In_Frame_Del, Nonsense, Frame_Shift, Splice_Site)."),
    ),
}

SOURCE_URLS = {
    "krug_maf": ["https://datahub.assets.cbioportal.org/brca_cptac_2020.tar.gz",
                 "https://www.cbioportal.org/study/summary?id=brca_cptac_2020",
                 "https://pmc.ncbi.nlm.nih.gov/articles/PMC8077737/ (Krug 2020, via NCBI efetch db=pmc)"],
    "vasaikar_maf": ["https://datahub.assets.cbioportal.org/coad_cptac_2019.tar.gz",
                     "https://www.cbioportal.org/study/summary?id=coad_cptac_2019",
                     "https://pmc.ncbi.nlm.nih.gov/articles/PMC6768830/ (Vasaikar 2019, via NCBI efetch db=pmc)"],
    "vasaikar_msi": ["https://datahub.assets.cbioportal.org/coad_cptac_2019.tar.gz",
                     "https://pmc.ncbi.nlm.nih.gov/articles/PMC6768830/"],
    "gillette_status": ["https://datahub.assets.cbioportal.org/luad_cptac_2020.tar.gz",
                        "https://www.cbioportal.org/study/summary?id=luad_cptac_2020",
                        "https://pmc.ncbi.nlm.nih.gov/articles/PMC7373300/ (Gillette 2020, via NCBI efetch db=pmc)"],
}
GDC_URL = "https://datahub.assets.cbioportal.org/{}.tar.gz"


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_tsv(path: Path):
    import pandas as pd
    return pd.read_csv(path, sep="\t", comment="#", low_memory=False, dtype=str)


def load_patho_bench_case_labels(root: Path, t: dict) -> tuple[dict[str, int], dict[str, Any]]:
    wl = root / WSI_LEVEL
    manifest = wl / "cptac_v1" / "manifests" / f"{t['manifest_key']}_custom_list_of_wsis.csv"
    labels_csv = wl / t["cptac_cohort"] / "labels" / f"{t['pb_col']}.csv"
    slide_to_case = {le.slide_id_from_manifest_wsi(r["wsi"]): le.case_from_manifest_wsi(r["wsi"])
                     for r in read_csv_dicts(manifest)}
    slide_labels = {r["slide_id"]: int(float(r["label"])) for r in read_csv_dicts(labels_csv)}
    case_labels, conflicts, unresolved = le.slide_labels_to_case_labels(slide_labels, slide_to_case)
    info = {"labels_csv": str(labels_csv), "labels_csv_sha256": sha256(labels_csv), "manifest": str(manifest),
            "n_label_rows": len(slide_labels), "n_cases": len(case_labels), "conflicting_cases": conflicts,
            "unresolved_slide_ids": len(unresolved),
            "n_pos_cases": sum(case_labels.values())}
    # independent cross-check against the Patho-Bench split TSV (case-level column, k=all)
    tsv = wl / "pathobench_v1" / "splits" / t["pb_split"] / t["pb_col"] / "k=all.tsv"
    if tsv.exists():
        split = {}
        for r in csv.DictReader(tsv.open(newline="", encoding="utf-8"), delimiter="\t"):
            split.setdefault(r["case_id"], int(float(r[t["pb_col"]])))
        cmp_ = le.compare_labels(case_labels, split)
        info["split_tsv_crosscheck"] = {"tsv": str(tsv), "n_compared": cmp_.n_cases_compared,
                                        "n_match": cmp_.n_match, "n_disagree": cmp_.n_disagree,
                                        "n_only_disk_labels": cmp_.n_only_patho_bench,
                                        "n_only_split_tsv": cmp_.n_only_official}
    return case_labels, info


# ---------------- official-label regeneration -----------------
def maf_rows_and_universe(maf_dir: Path, sample_to_patient: dict[str, str] | None):
    df = read_tsv(maf_dir / "data_mutations.txt")[["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode"]]
    rows, universe = [], set()
    for g, vc, bar in zip(df.Hugo_Symbol, df.Variant_Classification, df.Tumor_Sample_Barcode):
        case = sample_to_patient.get(bar) if sample_to_patient else None
        if case is None:
            case = le.normalize_case_id(bar)
        rows.append((case, g, vc))
        universe.add(case)
    return rows, universe


def official_labels(root: Path, t: dict) -> dict[str, Any]:
    """Return dict(primary=..., alternatives={name: labels}, files=[paths], unmapped=[...], notes=[...])."""
    dh = root / DATAHUB
    kind = t["official"]
    res: dict[str, Any] = {"alternatives": {}, "files": [], "unmapped": [], "notes": []}

    if kind in ("krug_maf", "vasaikar_maf"):
        study = OFFICIAL_INFO[kind]["study"]
        d = dh / study
        if not (d / "data_mutations.txt").exists():
            return {"unreachable": f"{d}/data_mutations.txt missing"}
        rows, universe = maf_rows_and_universe(d, None)
        universe = {le.normalize_case_id(c) for c in universe}
        rows = [(le.normalize_case_id(c), g, v) for c, g, v in rows]
        if kind == "krug_maf":
            cpt = sorted(c for c in universe if c.startswith("CPT"))
            res["unmapped"] = cpt
            res["notes"].append(f"{len(cpt)} official samples carry CPT ids with no public CPT->case-id map here: {cpt}")
        for name, cls in le.VARIANT_CLASS_SETS.items():
            res["alternatives"][name] = le.mutation_labels(rows, t["gene"], cls, universe)
        res["primary"] = res["alternatives"][t["primary_classes"]]
        res["files"] += [d / "data_mutations.txt"]
        gene_rows = [(c, v) for c, g, v in rows if g == t["gene"]]
        res["variant_class_counts_gene"] = {}
        for _, v in gene_rows:
            res["variant_class_counts_gene"][v] = res["variant_class_counts_gene"].get(v, 0) + 1
    elif kind == "vasaikar_msi":
        d = dh / "coad_cptac_2019"
        if not (d / "data_clinical_sample.txt").exists():
            return {"unreachable": f"{d}/data_clinical_sample.txt missing"}
        cs = read_tsv(d / "data_clinical_sample.txt")
        status = dict(zip(cs.PATIENT_ID, cs.MSI_STATUS))
        res["primary"] = le.msi_labels_from_status(status)
        cp = read_tsv(d / "data_clinical_patient.txt")
        res["alternatives"]["mutation_phenotype_column"] = le.msi_labels_from_status(
            {p: {"MSS": "MSS", "MSI-H": "MSI-H"}.get(v, "NA") for p, v in zip(cp.PATIENT_ID, cp.MUTATION_PHENOTYPE)})
        res["files"] += [d / "data_clinical_sample.txt", d / "data_clinical_patient.txt"]
        res["notes"].append(f"{sum(1 for v in status.values() if le.msi_labels_from_status({'x': v}) == {})} patients with no MSI call in the source (dropped)")
    elif kind == "gillette_status":
        d = dh / "luad_cptac_2020"
        if not (d / "data_clinical_sample.txt").exists():
            return {"unreachable": f"{d}/data_clinical_sample.txt missing"}
        cs = read_tsv(d / "data_clinical_sample.txt")
        col = f"{t['gene']}_MUTATION_STATUS"
        res["primary"] = {le.normalize_case_id(p): int(float(v)) for p, v in zip(cs.PATIENT_ID, cs[col]) if v not in (None, "", "NA")}
        res["files"] += [d / "data_clinical_sample.txt"]
        res["notes"].append("MAF cross-check impossible: study MAF uses X<site><nnn> barcodes with no public map to C3N/C3L ids")
    # GDC-harmonised secondary source
    if t.get("gdc"):
        g = dh / t["gdc"]
        if (g / "data_mutations.txt").exists():
            cs = read_tsv(g / "data_clinical_sample.txt")
            s2p = {s[:30]: p for s, p in zip(cs.SAMPLE_ID, cs.PATIENT_ID)}
            df = read_tsv(g / "data_mutations.txt")[["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode"]]
            rows, uni = [], set()
            for gene, vc, bar in zip(df.Hugo_Symbol, df.Variant_Classification, df.Tumor_Sample_Barcode):
                case = le.normalize_case_id(bar) if bar.startswith("C3") else s2p.get(bar[:30])
                if case:
                    rows.append((case, gene, vc))
                    uni.add(case)
            res["gdc_secondary"] = {name: le.mutation_labels(rows, t["gene"], cls, uni)
                                    for name, cls in le.VARIANT_CLASS_SETS.items()}
            res["gdc_files"] = [g / "data_mutations.txt", g / "data_clinical_sample.txt"]
    return res


# ---------------- TCGA side -----------------
def tcga_side(root: Path, t: dict) -> dict[str, Any]:
    td = root / TCGA_DIR
    wl = root / WSI_LEVEL
    out: dict[str, Any] = {"study": t["tcga_study"]}
    disk: dict[str, int] = {}
    for c in t["tcga_cohorts"]:
        p = wl / c / "labels" / f"{t['tcga_col']}.csv"
        if not p.exists():
            out["unreachable"] = f"{p} missing"
            return out
        for r in read_csv_dicts(p):
            pid = r["slide_id"][:12]
            disk[pid] = max(disk.get(pid, 0), int(float(r["label"])))
    out["n_patients_disk"] = len(disk)
    out["n_pos_disk"] = sum(disk.values())
    if t["kind"] == "mut":
        mf = td / f"{t['tcga_study']}_mutations_{t['gene']}.json"
        sf = td / f"{t['tcga_study']}_sequenced_sample_ids.json"
        if not (mf.exists() and sf.exists()):
            out["unreachable"] = "TCGA cBioPortal cache missing"
            return out
        muts = json.load(mf.open())
        seq_patients = {s[:12] for s in json.load(sf.open())["sample_ids"]}
        cur = {m["patientId"] for m in muts}                                   # builder: any row
        def by_classes(classes):
            return {m["patientId"] for m in muts if classes is None or m["mutationType"] in classes}
        primary = le.VARIANT_CLASS_SETS[t["primary_classes"]]
        harm = by_classes(primary)
        types: dict[str, int] = {}
        for m in muts:
            types[m["mutationType"]] = types.get(m["mutationType"], 0) + 1
        repro = sum(int((p in cur) == bool(v)) for p, v in disk.items())
        unseq0 = sorted(p for p, v in disk.items() if v == 0 and p not in seq_patients)
        class_flips = sorted(p for p, v in disk.items() if v == 1 and p not in harm)
        out.update(
            mutation_type_counts=types, n_repro_match=repro, n_repro_total=len(disk),
            n_unsequenced_labelled_wildtype=len(unseq0), n_class_flips=len(class_flips),
            n_harmonized_positive=sum(1 for p in disk if p in harm),
            flip_fraction=(len(class_flips) + len(unseq0)) / max(len(disk), 1),
            classes_only_in_tcga=sorted(set(types) - set(le.VARIANT_CLASS_SETS[t["primary_classes"]])),
            prevalence_disk=out["n_pos_disk"] / max(len(disk), 1))
    else:  # msi
        cf = td / f"{t['tcga_study']}_clinical_sample_msi.json"
        if not cf.exists():
            out["unreachable"] = "TCGA MSI clinical cache missing"
            return out
        score = {}
        for r in json.load(cf.open()):
            if r["clinicalAttributeId"] == "MSI_SENSOR_SCORE":
                try:
                    score.setdefault(r["patientId"], float(r["value"]))
                except ValueError:
                    pass
        at10 = {p: int(s >= 10.0) for p, s in score.items()}
        at35 = {p: int(s >= 3.5) for p, s in score.items()}
        common = [p for p in disk if p in at10]
        out.update(
            n_repro_match=sum(int(at10[p] == disk[p]) for p in common), n_repro_total=len(common),
            n_disk_without_score=len(disk) - len(common),
            n_flips_thr10_to_3_5=sum(int(at10[p] != at35[p]) for p in common),
            flip_fraction=sum(int(at10[p] != at35[p]) for p in common) / max(len(common), 1),
            prevalence_disk=out["n_pos_disk"] / max(len(disk), 1))
    return out


TCGA_DEF = {
    "mut": ("cBioPortal REST API {study}: POST /molecular-profiles/{study}_mutations/mutations/fetch, "
            "sampleListId={study}_all, entrezGeneIds=[{gene}] (default SUMMARY projection). PanCanAtlas MC3 WES calls "
            "(hg19) as imported by cBioPortal. label 1 = patient has >=1 returned row for the gene of ANY mutationType "
            "returned (variant classes seen: {types}); label 0 = every other audited patient, INCLUDING patients "
            "with no sequencing data (no no-call state); patient level (first 12 barcode chars), any sample."),
    "msi": ("cBioPortal REST API {study}: SAMPLE clinical attribute MSI_SENSOR_SCORE (MSIsensor on TCGA WES), "
            "label 1 iff score >= 10.0, else 0; patients without a score are dropped; sample value attached to the patient "
            "(first value); COAD+READ pooled."),
}


def cptac_def_text(t: dict) -> str:
    return OFFICIAL_INFO[t["official"]]["text"]


def build_difference_notes(t: dict, tcga: dict, official: dict) -> tuple[list[str], bool, bool]:
    """(notes, definitions_differ, biological_differs). definitions_differ counts label-semantics only."""
    notes: list[str] = []
    differ = False
    bio = False
    if t["kind"] == "mut":
        classes = t["primary_classes"]
        only_tcga = tcga.get("classes_only_in_tcga") or []
        cur_types = tcga.get("mutation_type_counts", {})
        notes.append(f"variant-class filter: TCGA builder keeps every row cBioPortal returned "
                     f"(classes seen {sorted(cur_types)}) vs CPTAC '{classes}' "
                     f"(classes counted: {sorted(le.VARIANT_CLASS_SETS[classes])}); TCGA-only classes: {only_tcga or 'none'}; "
                     f"TCGA patients that flip 1->0 under CPTAC classes: {tcga.get('n_class_flips')}")
        if only_tcga or tcga.get("n_class_flips"):
            differ = True
        n_un = tcga.get("n_unsequenced_labelled_wildtype")
        notes.append(f"no-call vs wildtype: TCGA builder labels unsequenced patients 0 "
                     f"({n_un} such patients on disk); CPTAC wildtype = sequenced tumour only (all CPTAC tumours in the "
                     f"official tables are WES-sequenced)")
        if n_un:
            differ = True
        notes.append("hotspot vs any: neither side applies a hotspot/driver filter (any qualifying variant = mutant)")
        notes.append("sample vs case level: both effectively patient level; TCGA = any sample of the patient in the "
                     "coadread/brca/luad PanCanAtlas study, CPTAC = tumour of the case (multi-slide cases share one label)")
        notes.append("sequencing: both WES (TCGA MC3 ensemble, hg19; CPTAC MuTect/Strelka or MuTect2/SomaticWrapper, "
                     "hg19 or hg38) -- caller/genome differences are pipeline-level, not label semantics")
        if t["official"] == "gillette_status":
            notes.append("LUAD: CPTAC EGFR prevalence (~35%) vs TCGA (~12%) is far larger than any definition effect "
                         "measured here (<=3% of TCGA calls); population/ascertainment differences are the likely cause "
                         "(not verified in this audit)")
    else:
        notes.append("MSI caller: TCGA MSIsensor (score >= 10) vs CPTAC MSMuTect-fisher MS-INDEL count >= 40 (validated "
                     "100% vs PCR in 85 samples); different assays for the same phenotype (MSI-H), different thresholds")
        notes.append(f"TCGA MSIsensor 10 vs 3.5 threshold changes {tcga.get('n_flips_thr10_to_3_5')} calls "
                     f"({tcga.get('flip_fraction', float('nan')):.3f}) -- threshold sensitivity on TCGA only")
        notes.append("MSI-L handling: TCGA builder has no MSI-L class (score < 10 -> 0); CPTAC 'MSS' group contains all "
                     "non-MSI-H tumours (no MSI-L class) -> both binary MSI-H vs rest")
        notes.append("no-call: TCGA drops patients without MSIsensor score; CPTAC drops '[Not Available]' (5 patients)")
        notes.append("site: TCGA pooled COAD+READ (rectal included); CPTAC-COAD is colon only")
        differ = True  # different caller AND threshold define MSI-H differently
    return notes, differ, bio


# --------------------------------------------------------------------------------------
def audit(root: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "disagreements").mkdir(exist_ok=True)
    rows_csv, records = [], []
    for t in TASKS:
        tid = t["task_id"]
        rec: dict[str, Any] = {"task_id": tid, "gene": t["gene"], "access_date": date.today().isoformat()}
        pb, pb_info = load_patho_bench_case_labels(root, t)
        rec["patho_bench"] = pb_info
        off = official_labels(root, t)
        tcga = tcga_side(root, t)
        rec["tcga"] = tcga
        tcga_src = f"cBioPortal {t['tcga_study']} (PanCanAtlas 2018)"
        tcga_def = (TCGA_DEF["mut"].format(study=t["tcga_study"], gene=t["gene"],
                                           types=sorted(tcga.get("mutation_type_counts", {})))
                    if t["kind"] == "mut" else TCGA_DEF["msi"].format(study=t["tcga_study"]))
        if "unreachable" in off or "unreachable" in tcga:
            rec["unreachable"] = off.get("unreachable") or tcga.get("unreachable")
            status, reason = "unverifiable", rec["unreachable"]
            row = dict(task_id=tid, tcga_source=tcga_src, tcga_definition=tcga_def,
                       cptac_source="unreachable", cptac_definition="", cptac_source_urls="", cptac_source_sha256="",
                       n_cases_compared=0, n_match=0, n_disagree=0, n_only_patho_bench=len(pb), n_only_official=0,
                       definitions_differ="", difference_notes=reason, status=status, evidence_level="unreachable")
            rows_csv.append(row)
            records.append(rec)
            continue
        cmp_ = le.compare_labels(pb, off["primary"])
        alts = {}
        for name, lab in {**off["alternatives"], **{f"gdc:{k}": v for k, v in off.get("gdc_secondary", {}).items()}}.items():
            c = le.compare_labels(pb, lab)
            alts[name] = {"n_compared": c.n_cases_compared, "n_match": c.n_match, "n_disagree": c.n_disagree,
                          "n_only_patho_bench": c.n_only_patho_bench, "n_only_official": c.n_only_official}
        notes, differ, bio = build_difference_notes(t, tcga, off)
        pb1 = sum(1 for d in cmp_.disagreements if d["patho_bench_label"] == 1)
        notes.append(f"residual Patho-Bench vs official disagreements: {cmp_.n_disagree}/{cmp_.n_cases_compared} "
                     f"(Patho-Bench=1/official=0: {pb1}; Patho-Bench=0/official=1: {cmp_.n_disagree - pb1}); "
                     f"not explained by any tested variant-class set (see JSON 'alternatives') and cause "
                     f"undocumented (Patho-Bench publishes no generation code) -- left unresolved, not guessed")
        status, reason = le.classify_status(
            evidence_level="regenerated_from_primary", n_cases_compared=cmp_.n_cases_compared,
            n_disagree=cmp_.n_disagree, definitions_differ=differ,
            tcga_flip_fraction=tcga.get("flip_fraction") if t["kind"] == "mut" else None,
            biological_definition_differs=bio)
        files = off["files"]
        sha = {str(f.relative_to(root)): sha256(f) for f in files}
        tarball = root / DATAHUB / f"{OFFICIAL_INFO[t['official']]['study']}.tar.gz"
        if tarball.exists():
            sha[str(tarball.relative_to(root))] = sha256(tarball)
        gdc_sha = {str(f.relative_to(root)): sha256(f) for f in off.get("gdc_files", [])}
        if t.get("gdc"):
            gt = root / DATAHUB / f"{t['gdc']}.tar.gz"
            if gt.exists():
                gdc_sha[str(gt.relative_to(root))] = sha256(gt)
        urls = SOURCE_URLS[t["official"]] + ([GDC_URL.format(t["gdc"])] if t.get("gdc") else [])
        rec.update(official_primary={"source": OFFICIAL_INFO[t["official"]], "sha256": sha, "gdc_sha256": gdc_sha,
                                     "unmapped_official_ids": off["unmapped"], "notes": off["notes"],
                                     "variant_class_counts_gene": off.get("variant_class_counts_gene"),
                                     "n_official_cases": len(off["primary"]),
                                     "n_official_pos": sum(off["primary"].values())},
                   comparison={"n_cases_compared": cmp_.n_cases_compared, "n_match": cmp_.n_match,
                               "n_disagree": cmp_.n_disagree, "n_only_patho_bench": cmp_.n_only_patho_bench,
                               "n_only_official": cmp_.n_only_official, "agreement": cmp_.agreement,
                               "only_patho_bench": cmp_.only_patho_bench, "only_official": cmp_.only_official,
                               "disagreements": cmp_.disagreements},
                   alternatives=alts, difference_notes=notes, status=status, status_reason=reason,
                   thresholds={"agreement_equivalent": le.AGREEMENT_EQUIVALENT,
                               "agreement_partial_min": le.AGREEMENT_PARTIAL_MIN,
                               "harmonization_flip_material": le.HARMONIZATION_FLIP_MATERIAL,
                               "min_cases": le.MIN_CASES_COMPARED})
        with (out_dir / "disagreements" / f"{tid}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["case_id", "patho_bench_label", "official_label"])
            w.writeheader()
            w.writerows(cmp_.disagreements)
        rows_csv.append(dict(
            task_id=tid, tcga_source=tcga_src, tcga_definition=tcga_def,
            cptac_source=f"{OFFICIAL_INFO[t['official']]['study']} (PMID {OFFICIAL_INFO[t['official']]['pmid']})"
                         + (f" primary={t['primary_classes']}" if t["primary_classes"] else ""),
            cptac_definition=cptac_def_text(t), cptac_source_urls=" | ".join(urls),
            cptac_source_sha256=json.dumps(sha, sort_keys=True),
            n_cases_compared=cmp_.n_cases_compared, n_match=cmp_.n_match, n_disagree=cmp_.n_disagree,
            n_only_patho_bench=cmp_.n_only_patho_bench, n_only_official=cmp_.n_only_official,
            definitions_differ=differ, difference_notes=" || ".join(notes) + f" || status_reason: {reason}",
            status=status, evidence_level="regenerated_from_primary"))
        records.append(rec)
    cols = ["task_id", "tcga_source", "tcga_definition", "cptac_source", "cptac_definition", "cptac_source_urls",
            "cptac_source_sha256", "n_cases_compared", "n_match", "n_disagree", "n_only_patho_bench",
            "n_only_official", "definitions_differ", "difference_notes", "status", "evidence_level"]
    with (out_dir / "label_equivalence_audit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows_csv)
    doc = {"audit": "cptac_label_equivalence", "date": date.today().isoformat(), "eaf_wsi_root": str(root),
           "patho_bench_provenance": {
               "finding": "Patho-Bench (HF MahmoodLab/Patho-Bench, GitHub mahmoodlab/Patho-Bench, THREADS arXiv 2501.16652) "
                          "ships only split TSVs + config.yaml (task_col/label_dict/num_samples); no task-generation code, "
                          "no molecular table and no definition of mutant/wildtype or MSI-H is published. The case ids "
                          "(01BR001, 01CO005, C3N-01799) match the CPTAC paper cohorts, hence the paper tables are the "
                          "only candidate primary sources.",
               "urls_reached": ["https://huggingface.co/datasets/MahmoodLab/Patho-Bench (API tree listing: only config.yaml,k=all.tsv,viz)",
                                "https://github.com/mahmoodlab/Patho-Bench (GitHub tree API: no data-generation code)",
                                "https://arxiv.org/html/2501.16652v1 (no definition of CPTAC labels)",
                                "https://arxiv.org/pdf/2502.06750 (no label-source statement found in extracted text)"]},
           "tasks": records}
    (out_dir / "label_equivalence_audit.json").write_text(json.dumps(doc, indent=2, default=str))
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.environ.get("EAF_WSI_ROOT"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if not a.root:
        ap.error("EAF_WSI_ROOT not set")
    root = Path(a.root)
    out = Path(a.out) if a.out else root / OUT_SUBDIR
    doc = audit(root, out)
    for r in doc["tasks"]:
        c = r.get("comparison", {})
        print(r["task_id"], r.get("status"), c.get("n_match"), "/", c.get("n_cases_compared"),
              "disagree", c.get("n_disagree"))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

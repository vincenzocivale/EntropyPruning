"""Read-only disk audit of the TCGA -> CPTAC external validation (external_v1 analogue of tcga_audit).

Everything is derived from what is physically present under ``$EAF_WSI_ROOT``.
Registry declarations are only used to report discrepancies against the disk.
Nothing here writes, moves or deletes anything.

Identity conventions (verified against the CPTAC manifests, not assumed):
  * CPTAC slide id  = DICOM instance uuid (stem of the manifest ``.dcm``); this
    is the key of every label CSV and every cache entry.
  * CPTAC case id   = second path component of the manifest ``wsi`` column
    (``cptac_brca/<case>/<study>/<series>/<uuid>.dcm``); patient id = case id.
  * TCGA patient id = first two barcode groups (``slide_identity.patient_id_of``).
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from src.wsi_pipeline.slide_identity import patient_id_of
from src.wsi_pipeline.tcga_audit import (  # reused helpers
    CACHE_EXTS, FULL_TITAN_DIR as TCGA_FULL_TITAN_DIR, LABELS_TMPL, TILE_CACHE_DIR as TCGA_TILE_DIR,
    WSI_EAF_CACHE_DIR as TCGA_WSI_EAF_DIR, _read_csv, read_labels, scan_stems,
)

CPTAC_SOURCES = "sources/idc/cptac"
CPTAC_MANIFEST_DIR = "datasets/downstream/wsi_level/cptac_v1/manifests"
CPTAC_EXT_RAW = "datasets/downstream/wsi_level/cptac_v1_ext/raw"
CPTAC_FULL_TITAN_DIR = "caches/wsi_eaf/cptac_v1/titan"
CPTAC_TILE_DIR = "caches/tile_eaf/cptac_v1"
CPTAC_WSI_EAF_DIR = "caches/wsi_eaf/cptac_v1"
PATHOBENCH_SPLITS = "datasets/downstream/wsi_level/pathobench_v1/splits"
EAF_VARIANT = "src01_keep15"          # eaf_final alias
EAF_TILE_VARIANT = "src02_keep15"     # paired tile variant the WSI student was distilled against
DOC_DUPLICATE_ROWS = 1477             # docs/wsi_evaluation.md 16b: rows inflated by the (fixed) bug

# CPTAC test cohort -> TCGA train cohorts (registry external_v1 pairing; LSCC->LUSC is a
# heuristic pairing, no external_v1 task is declared for it).
DEFAULT_PAIRING = {
    "CPTAC-BRCA": ["TCGA-BRCA"],
    "CPTAC-COAD": ["TCGA-COAD", "TCGA-READ"],
    "CPTAC-LUAD": ["TCGA-LUAD"],
    "CPTAC-LSCC": ["TCGA-LUSC"],
}

_TASK_ALIASES = {"msi_h": "msi_status"}  # mirrors evaluate_wsi_downstream._TASK_ALIASES (fallback)


def canonical_task_name(name: str) -> str:
    """Use the evaluator's own function when importable; otherwise the same alias table."""
    try:
        from scripts.evaluation.evaluate_wsi_downstream import canonical_task_name as _c  # type: ignore
        return _c(name)
    except Exception:  # scripts/ is not a package on every checkout / heavy imports
        return _TASK_ALIASES.get(name.lower(), name.lower())


# ---------------------------------------------------------------- label semantics
MUTATION_GENES = {"pik3ca_mutation", "kras_mutation", "egfr_mutation", "stk11_mutation", "tp53_mutation",
                  "braf_mutation"}
TCGA_MUT_SEMANTICS = (
    "TCGA: cBioPortal PanCanAtlas '<study>_mutations' profile via build_tcga_cptac_benchmark_labels.py; "
    "label=1 iff the patient has ANY mutation record for the gene (no variant-class/silent/hotspot filter in the "
    "script), label=0 for every other audited slide of the patient (no-call is indistinguishable from wildtype).")
CPTAC_MUT_SEMANTICS = (
    "CPTAC: PathoBench cptac_* split column (build_cptac_pathobench_labels.py, patient-level, propagated to every "
    "slide of the case); the mutation-calling pipeline / variant filter behind the PathoBench column is not recorded "
    "in this repo.")
TCGA_MSI_SEMANTICS = (
    "TCGA: MSIsensor score (cBioPortal MSI_SENSOR_SCORE) >= 10 -> 1 (MSI-H), else 0 (MSS + MSI-L pooled); patients "
    "without a score are dropped.")
CPTAC_MSI_SEMANTICS = "CPTAC: PathoBench 'MSI_H' binary column; the MSI caller/threshold is not recorded in this repo."


def label_equivalence(canonical: str, tcga_columns: list[str], cptac_column: str,
                      pathobench_label_dict: dict | None, prevalence_ratio: float | None) -> dict[str, Any]:
    """Conservative judgement. `equivalent` requires documented identical semantics on both sides, which no
    task currently has; `not_equivalent` is reserved for a concrete semantic mismatch. When in doubt: uncertain."""
    notes: list[str] = []
    if canonical in MUTATION_GENES:
        verdict, reason = "uncertain", f"{TCGA_MUT_SEMANTICS} {CPTAC_MUT_SEMANTICS}"
    elif canonical == "msi_status":
        verdict, reason = "uncertain", f"{TCGA_MSI_SEMANTICS} {CPTAC_MSI_SEMANTICS}"
    else:
        verdict, reason = "uncertain", "no label-building semantics documented for this task on both sides"
    if pathobench_label_dict:
        notes.append(f"CPTAC PathoBench label_dict on disk: {pathobench_label_dict}")
    if prevalence_ratio is not None and (prevalence_ratio > 1.75 or prevalence_ratio < 1 / 1.75):
        notes.append(f"positive prevalence differs by x{prevalence_ratio:.2f} (CPTAC/TCGA): consistent with either a "
                     "real cohort difference or a definition mismatch; cannot be resolved from disk")
    return {"label_equivalence": verdict, "label_equivalence_reason": reason,
            "label_equivalence_notes": notes}


# ---------------------------------------------------------------- disk readers
def sha256_file(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def discover_cptac_cohorts(root: Path) -> list[str]:
    """CPTAC-* cohorts that have any footprint on disk (labels, IDC raw, manifests, caches)."""
    names: set[str] = set()
    lab = root / "datasets/downstream/wsi_level"
    if lab.is_dir():
        names |= {p.name for p in lab.glob("CPTAC-*") if p.is_dir()}
    for d in (root / CPTAC_SOURCES, root / CPTAC_MANIFEST_DIR):
        if d.is_dir():
            for p in d.iterdir():
                stem = p.name.removesuffix("_custom_list_of_wsis.csv")
                if stem.lower().startswith("cptac_") and (p.is_dir() or p.name.endswith("_custom_list_of_wsis.csv")):
                    names.add("CPTAC-" + stem.split("_", 1)[1].upper())
    for d in (root / CPTAC_FULL_TITAN_DIR,):
        if d.is_dir():
            names |= {p.name for p in d.iterdir() if p.is_dir() and p.name.startswith("CPTAC-")}
    return sorted(names)


def _key(cohort: str) -> str:
    return "cptac_" + cohort.split("-", 1)[1].lower()


def read_manifest(root: Path, cohort: str) -> dict[str, Any]:
    """slide(dcm uuid) -> case id, from the audited custom_list manifest."""
    path = root / CPTAC_MANIFEST_DIR / f"{_key(cohort)}_custom_list_of_wsis.csv"
    slide_case: dict[str, str] = {}
    dup = 0
    for r in _read_csv(path):
        wsi = r.get("wsi", "")
        parts = wsi.split("/")
        if len(parts) < 3:
            continue
        sid = Path(parts[-1]).stem
        if sid in slide_case:
            dup += 1
        slide_case[sid] = parts[1]
    return {"exists": path.is_file(), "slide_case": slide_case, "duplicate_slide_rows": dup}


def read_series_meta(root: Path, cohort: str) -> dict[str, Any]:
    rows = _read_csv(root / CPTAC_MANIFEST_DIR / _key(cohort) / "slides.csv")
    return {"n_series": len(rows), "n_cases": len({r.get("case_id") for r in rows if r.get("case_id")})}


def read_excluded(root: Path, cohort: str) -> int:
    rows = _read_csv(root / CPTAC_MANIFEST_DIR / "excluded_series_no_mpp.csv")
    return sum(1 for r in rows if r.get("collection") == _key(cohort))


def raw_inventory(root: Path, cohort: str) -> dict[str, Any]:
    d = root / CPTAC_SOURCES / _key(cohort) / _key(cohort)
    if not d.is_dir():
        return {"present": False, "cases": 0, "dcm_files": 0, "series_dirs": 0}
    cases = [p for p in d.iterdir() if p.is_dir()]
    dcm = 0
    series = set()
    for p in d.rglob("*.dcm"):
        dcm += 1
        series.add(p.parent)
    return {"present": True, "cases": len(cases), "dcm_files": dcm, "series_dirs": len(series)}


def pathobench_label_dict(root: Path, cohort: str, column: str) -> dict | None:
    cfg = root / PATHOBENCH_SPLITS / _key(cohort) / column / "config.yaml"
    try:
        import yaml  # type: ignore
        return (yaml.safe_load(cfg.read_text()) or {}).get("label_dict")
    except Exception:
        return None


def _cohort_slides(stems: dict[str, str | None], cohort: str, owners: dict[str, str]) -> set[str]:
    return {s for s, c in stems.items() if c == cohort or (c is None and owners.get(s) == cohort)}


# ---------------------------------------------------------------- label stats
def _dedup(rows: list[tuple[str, str]]) -> tuple[dict[str, str], int, int]:
    slides: dict[str, str] = {}
    dup = conflicts = 0
    for sid, lab in rows:
        if sid in slides:
            dup += 1
            if slides[sid] != lab:
                conflicts += 1
        slides[sid] = lab
    return slides, dup, conflicts


def _side_stats(slide_label: dict[str, str], patient_of, full: set[str], eaf: set[str],
                tile_pruned: set[str] | None = None) -> dict[str, Any]:
    ids = set(slide_label)
    n = len(ids)
    pat_labels: dict[str, set[str]] = defaultdict(set)
    for s, l in slide_label.items():
        pat_labels[patient_of(s)].add(l)
    pat_counts = Counter()
    for labs in pat_labels.values():
        if len(labs) == 1:
            pat_counts[next(iter(labs))] += 1
    slide_counts = Counter(slide_label.values())
    out = {
        "n_slides": n,
        "n_patients": len(pat_labels),
        "class_counts_slides": dict(sorted(slide_counts.items())),
        "class_counts_patients": dict(sorted(pat_counts.items())),
        "prevalence_slides": {k: round(v / n, 4) for k, v in sorted(slide_counts.items())} if n else {},
        "prevalence_patients": ({k: round(v / len(pat_labels), 4) for k, v in sorted(pat_counts.items())}
                                if pat_labels else {}),
        "patients_with_conflicting_slide_labels": sum(1 for v in pat_labels.values() if len(v) > 1),
        "n_classes": len(slide_counts),
        "single_class": len(slide_counts) < 2,
        "min_class_patients": min(pat_counts.values()) if len(pat_counts) >= 1 else 0,
        "n_slides_full_embedding": len(ids & full),
        "n_patients_full_embedding": len({patient_of(s) for s in ids & full}),
        "n_slides_missing_full_embedding": len(ids - full),
        "n_slides_eaf_embedding": len(ids & eaf),
        "n_patients_eaf_embedding": len({patient_of(s) for s in ids & eaf}),
        "n_slides_missing_eaf_embedding": len(ids - eaf),
    }
    if tile_pruned is not None:
        out["n_slides_pruned_tile"] = len(ids & tile_pruned)
        out["n_slides_missing_pruned_tile"] = len(ids - tile_pruned)
    return out


def _pos_prev(stats: dict[str, Any]) -> float | None:
    v = stats["prevalence_patients"].get("1")
    return v if stats["n_patients"] else None


# ---------------------------------------------------------------- readiness
def eaf_generation_readiness(root: Path, cohorts: list[str], full: dict[str, set[str]],
                             pruned: dict[str, set[str]], pruned_manifest_fail: int,
                             registry: dict[str, Any] | None) -> dict[str, Any]:
    reg = registry or {}
    wsi_ckpt = root / reg.get("wsi_eaf_checkpoint", f"checkpoints/frozen/conch15_titan/wsi_eaf/{EAF_VARIANT}/best.pt")
    tile_ckpt = root / reg.get("tile_eaf_checkpoint", f"checkpoints/frozen/conch15_titan/tile_eaf/{EAF_TILE_VARIANT}/best.pt")
    out: dict[str, Any] = {"variant": EAF_VARIANT, "paired_tile_variant": EAF_TILE_VARIANT}
    for name, path, exp in (("wsi_checkpoint", wsi_ckpt, reg.get("wsi_eaf_checkpoint_sha256")),
                            ("tile_checkpoint", tile_ckpt, reg.get("tile_eaf_checkpoint_sha256"))):
        actual = sha256_file(path) if path.is_file() else None
        out[name] = {"path": str(path), "present": path.is_file(), "sha256": actual, "registry_sha256": exp,
                     "sha_matches_registry": (actual == exp) if (actual and exp) else None}
    per = {}
    ready = True
    for c in cohorts:
        f, p = full.get(c, set()), pruned.get(c, set())
        missing = sorted(f - p)
        per[c] = {"full_titan_slides": len(f), "pruned_tile_slides": len(p),
                  "full_slides_missing_pruned_tile": len(missing), "missing_examples": missing[:3]}
        ready = ready and bool(f) and not missing
    out["per_cohort"] = per
    out["pruned_tile_manifest_failed_rows"] = pruned_manifest_fail
    out["pruned_tile_cache_complete_for_all_full_slides"] = ready
    eaf_dir = root / CPTAC_WSI_EAF_DIR / EAF_VARIANT
    out["existing_cptac_eaf_wsi_cache"] = {"path": str(eaf_dir), "exists": eaf_dir.is_dir()}
    out["ready_to_export"] = bool(out["wsi_checkpoint"]["present"] and out["tile_checkpoint"]["present"]
                                  and out["wsi_checkpoint"]["sha_matches_registry"] is not False
                                  and out["tile_checkpoint"]["sha_matches_registry"] is not False
                                  and ready)
    return out


# ---------------------------------------------------------------- main audit
def audit_cptac(root: Path, *, registry_tasks: list[dict[str, Any]] | None = None,
                registry_rep: dict[str, Any] | None = None, cohorts: Iterable[str] | None = None,
                pairing: dict[str, list[str]] | None = None, tiny_class_patients: int = 10) -> dict[str, Any]:
    """``registry_tasks``: [{task_id, train_cohorts, test_cohort, train_columns{cohort:col}, test_column}]
    (external_v1 declarations, cohorts as on-disk names). ``registry_rep``: the src01_keep15 representation dict."""
    root = Path(root)
    cohorts = list(cohorts) if cohorts else discover_cptac_cohorts(root)
    pairing = dict(DEFAULT_PAIRING) | (pairing or {})
    for t in registry_tasks or []:
        pairing[t["test_cohort"]] = list(t["train_cohorts"])
    tcga_all = sorted({t for c in cohorts for t in pairing.get(c, [])})

    # --- CPTAC side
    manifests = {c: read_manifest(root, c) for c in cohorts}
    owners = {s: c for c in cohorts for s in manifests[c]["slide_case"]}
    case_of = {s: cs for c in cohorts for s, cs in manifests[c]["slide_case"].items()}
    cptac_patient = lambda s: case_of.get(s, s)  # noqa: E731  (unmapped slide: id itself, flagged below)

    full_stems = scan_stems(root / CPTAC_FULL_TITAN_DIR, CACHE_EXTS, cohorts)
    full = {c: _cohort_slides(full_stems, c, owners) for c in cohorts}
    tile_variants: dict[str, dict[str, Any]] = {}
    tdir = root / CPTAC_TILE_DIR
    if tdir.is_dir():
        for v in sorted(p for p in tdir.iterdir() if p.is_dir()):
            st = scan_stems(v, CACHE_EXTS, cohorts)
            fails = sum(1 for r in _read_csv(v / "manifest.csv") if str(r.get("ok", "True")).lower() != "true")
            tile_variants[v.name] = {"stems": st, "failed": fails,
                                     "per_cohort": {c: _cohort_slides(st, c, owners) for c in cohorts}}
    pruned_name = next((n for n in tile_variants if n.endswith(f"__pruned_{EAF_TILE_VARIANT}")), None)
    pruned = tile_variants[pruned_name]["per_cohort"] if pruned_name else {c: set() for c in cohorts}

    eaf_dir = root / CPTAC_WSI_EAF_DIR / EAF_VARIANT
    eaf_stems = scan_stems(eaf_dir, CACHE_EXTS, cohorts) if eaf_dir.is_dir() else {}
    eaf = {c: _cohort_slides(eaf_stems, c, owners) for c in cohorts}

    cohort_reports: dict[str, Any] = {}
    cptac_labels: dict[str, dict[str, list[tuple[str, str]]]] = {}
    for c in cohorts:
        lab_dir = root / LABELS_TMPL.format(cohort=c)
        tasks = sorted(p.stem for p in lab_dir.glob("*.csv")) if lab_dir.is_dir() else []
        cptac_labels[c] = {t: read_labels(lab_dir / f"{t}.csv") for t in tasks}
        m = manifests[c]
        cases = defaultdict(list)
        for s, cs in m["slide_case"].items():
            cases[cs].append(s)
        raw = raw_inventory(root, c)
        series = read_series_meta(root, c)
        label_ids = {s for rows in cptac_labels[c].values() for s, _ in rows}
        cohort_reports[c] = {
            "raw": raw,
            "manifest_slides": len(m["slide_case"]),
            "manifest_exists": m["exists"],
            "manifest_duplicate_slide_rows": m["duplicate_slide_rows"],
            "manifest_cases": len(cases),
            "cases_with_multiple_slides": sum(1 for v in cases.values() if len(v) > 1),
            "max_slides_per_case": max((len(v) for v in cases.values()), default=0),
            "idc_series_in_slides_csv": series["n_series"],
            "idc_cases_in_slides_csv": series["n_cases"],
            "excluded_series_no_mpp": read_excluded(root, c),
            "patient_id_rule": "case id (manifest path component 2) == patient id",
            "full_titan_slides": len(full[c]),
            "full_titan_patients": len({cptac_patient(s) for s in full[c]}),
            "tile_cache_slides": {n: len(v["per_cohort"][c]) for n, v in tile_variants.items()},
            "pruned_tile_slides": len(pruned[c]),
            "eaf_wsi_slides": len(eaf[c]),
            "full_not_in_manifest": len(full[c] - set(m["slide_case"])),
            "manifest_not_in_full": len(set(m["slide_case"]) - full[c]),
            "manifest_not_in_pruned_tile": len(set(m["slide_case"]) - pruned[c]),
            "label_tasks_on_disk": tasks,
            "label_slides_not_in_manifest": len(label_ids - set(m["slide_case"])),
            "label_slides_without_full_embedding": len(label_ids - full[c]),
        }
    unassigned_full = sum(1 for s, c in full_stems.items() if c is None and s not in owners)
    ext_root = root / CPTAC_EXT_RAW
    ext = sorted(p.name for p in ext_root.iterdir() if p.is_dir()) if ext_root.is_dir() else []

    # --- TCGA side
    tcga_labels: dict[str, dict[str, list[tuple[str, str]]]] = {}
    for t in tcga_all:
        d = root / LABELS_TMPL.format(cohort=t)
        tcga_labels[t] = {p.stem: read_labels(p) for p in sorted(d.glob("*.csv"))} if d.is_dir() else {}
    tcga_full = {t: set(scan_stems(root / TCGA_FULL_TITAN_DIR / t, CACHE_EXTS, [t])) for t in tcga_all}
    tcga_eaf: dict[str, set[str]] = {t: set() for t in tcga_all}
    tdir_e = root / TCGA_WSI_EAF_DIR / EAF_VARIANT
    if tdir_e.is_dir():
        st = scan_stems(tdir_e, CACHE_EXTS, tcga_all)
        allowed = set(tcga_all)
        for s, c in st.items():
            if c in allowed:
                tcga_eaf[c].add(s)
    tcga_patient = lambda s: patient_id_of(None, s)  # type: ignore[arg-type]  # noqa: E731

    declared = {(t["test_cohort"], canonical_task_name(t["test_column"])): t for t in registry_tasks or []}

    # --- task rows
    task_rows: list[dict[str, Any]] = []
    for c in cohorts:
        pool = pairing.get(c, [])
        cpt_by_canon = {canonical_task_name(t): t for t in cptac_labels[c]}
        tcga_by_canon: dict[str, dict[str, str]] = defaultdict(dict)
        for t in pool:
            for name in tcga_labels.get(t, {}):
                tcga_by_canon[canonical_task_name(name)][t] = name
        for canon in sorted(set(cpt_by_canon) | set(tcga_by_canon) |
                            {k[1] for k in declared if k[0] == c}):
            row: dict[str, Any] = {"test_cohort": c, "train_cohorts": pool, "canonical_task": canon,
                                   "declared_task_id": (declared.get((c, canon)) or {}).get("task_id"),
                                   "pairing_source": "registry" if any(k[0] == c for k in declared) else "heuristic"}
            cpt_col = cpt_by_canon.get(canon)
            tcols = tcga_by_canon.get(canon, {})
            row["cptac_column"], row["tcga_columns"] = cpt_col, dict(tcols)
            reasons: list[str] = []
            if cpt_col is None:
                reasons.append("no CPTAC label file on disk for this task")
            if not tcols:
                reasons.append("no TCGA train label file on disk for this task")
            if pool and set(pool) - set(tcols) and tcols:
                reasons.append(f"TCGA cohorts without this label: {sorted(set(pool) - set(tcols))}")

            train_slides: dict[str, str] = {}
            tr_dup = tr_conf = 0
            for t, name in tcols.items():
                sl, d_, c_ = _dedup(tcga_labels[t][name])
                tr_dup += d_
                tr_conf += c_
                train_slides.update(sl)
            train = _side_stats(train_slides, tcga_patient,
                                set().union(*(tcga_full[t] for t in tcols)) if tcols else set(),
                                set().union(*(tcga_eaf[t] for t in tcols)) if tcols else set())
            test_slides: dict[str, str] = {}
            te_dup = te_conf = 0
            if cpt_col:
                test_slides, te_dup, te_conf = _dedup(cptac_labels[c][cpt_col])
            test = _side_stats(test_slides, cptac_patient, full[c], eaf[c], pruned[c])
            test["duplicate_label_rows"], test["conflicting_duplicate_rows"] = te_dup, te_conf
            test["slides_not_in_manifest"] = len(set(test_slides) - set(manifests[c]["slide_case"]))
            train["duplicate_label_rows"], train["conflicting_duplicate_rows"] = tr_dup, tr_conf
            row["train"], row["test"] = train, test

            tp, cp = _pos_prev(train), _pos_prev(test)
            ratio = (cp / tp) if (tp and cp is not None) else None
            row["positive_prevalence_ratio_cptac_over_tcga"] = round(ratio, 3) if ratio else None
            pb = pathobench_label_dict(root, c, cpt_col) if cpt_col else None
            row.update(label_equivalence(canon, sorted(set(tcols.values())), cpt_col or "", pb, ratio)
                       if (cpt_col and tcols) else
                       {"label_equivalence": "not_equivalent",
                        "label_equivalence_reason": "no label on one side, not a candidate task",
                        "label_equivalence_notes": []})
            candidate = bool(cpt_col and tcols)
            row["is_candidate"] = candidate
            if candidate:
                if train["single_class"]:
                    reasons.append(f"single-class TCGA train labels {train['class_counts_slides']}")
                if test["single_class"]:
                    reasons.append(f"single-class CPTAC test labels {test['class_counts_slides']}")
                elif test["min_class_patients"] < tiny_class_patients:
                    reasons.append(f"tiny CPTAC test class: min class has {test['min_class_patients']} patients "
                                   f"(< {tiny_class_patients})")
                if test["n_slides_full_embedding"] == 0:
                    reasons.append("no CPTAC test slide has a Full TITAN embedding")
                if train["n_slides_full_embedding"] == 0:
                    reasons.append("no TCGA train slide has a Full TITAN embedding")
                if test["n_slides_missing_full_embedding"]:
                    reasons.append(f"{test['n_slides_missing_full_embedding']} CPTAC test slides lack Full embedding")
                if test["n_slides_eaf_embedding"] == 0:
                    reasons.append("no CPTAC EAF WSI embeddings exist yet (EAF arm blocked until export)")
                elif test["n_slides_missing_eaf_embedding"]:
                    reasons.append(f"CPTAC EAF coverage partial: {test['n_slides_eaf_embedding']}/{test['n_slides']} "
                                   "test slides (export incomplete or in progress)")
                if train["n_slides_eaf_embedding"] < train["n_slides"]:
                    reasons.append(f"{train['n_slides_missing_eaf_embedding']} TCGA train slides lack EAF embedding "
                                   "(TCGA export incomplete)")
                if test["duplicate_label_rows"]:
                    reasons.append(f"{test['duplicate_label_rows']} duplicate CPTAC label rows (bug present)")
                if test["patients_with_conflicting_slide_labels"]:
                    reasons.append(f"{test['patients_with_conflicting_slide_labels']} CPTAC patients with "
                                   "conflicting slide labels")
                if row["label_equivalence"] != "equivalent":
                    reasons.append(f"label_equivalence={row['label_equivalence']}")
            row["exclusion_reasons"] = reasons
            row["evaluable_full_arm"] = candidate and not any(
                r.startswith(("single-class", "no CPTAC test slide", "no TCGA train slide")) for r in reasons)
            row["evaluable_eaf_arm"] = bool(row["evaluable_full_arm"] and test["n_slides"] > 0
                                            and test["n_slides_missing_eaf_embedding"] == 0
                                            and train["n_slides_missing_eaf_embedding"] == 0)
            task_rows.append(row)

    # --- discrepancies
    disc: list[str] = []
    for (c, canon), t in declared.items():
        r = next((x for x in task_rows if x["test_cohort"] == c and x["canonical_task"] == canon), None)
        if r is None or not r["is_candidate"]:
            disc.append(f"{t['task_id']}: declared but label files missing on disk")
    for c in cohorts:
        r = cohort_reports[c]
        if not r["raw"]["present"]:
            disc.append(f"{c}: no raw IDC directory on disk")
        if r["manifest_not_in_full"]:
            disc.append(f"{c}: {r['manifest_not_in_full']} manifest slides without Full TITAN embedding")
        if r["manifest_not_in_pruned_tile"]:
            disc.append(f"{c}: {r['manifest_not_in_pruned_tile']} manifest slides without pruned tile cache")
        if r["label_slides_not_in_manifest"]:
            disc.append(f"{c}: {r['label_slides_not_in_manifest']} label slides absent from manifest")
    if unassigned_full:
        disc.append(f"{unassigned_full} Full TITAN entries not attributable to any CPTAC cohort")
    dup_total = sum(x["test"].get("duplicate_label_rows", 0) for x in task_rows)
    dup_bug = {"documented_duplicate_rows_16b": DOC_DUPLICATE_ROWS, "duplicate_label_rows_on_disk": dup_total,
               "status": "fixed_on_disk" if dup_total == 0 else "PRESENT",
               "note": "docs/wsi_evaluation.md Section 3/16b N counts (e.g. CPTAC-LUAD 1697) predate the fix; "
                       "label CSVs regenerated by build_cptac_pathobench_labels.py (case-level dedup)"}
    if dup_total:
        disc.append(f"CPTAC duplicate label rows still present: {dup_total}")

    pruned_fail = tile_variants[pruned_name]["failed"] if pruned_name else 0
    readiness = eaf_generation_readiness(root, cohorts, full, pruned, pruned_fail, registry_rep)
    if not pruned_name:
        disc.append(f"no pruned tile cache '*__pruned_{EAF_TILE_VARIANT}' under {CPTAC_TILE_DIR}")

    return {
        "root": str(root), "cohorts": cohort_reports, "cptac_extended_raw_dirs_not_audited": ext,
        "tile_variants": {n: {"n_files": len(v["stems"]), "manifest_failed_rows": v["failed"]}
                          for n, v in tile_variants.items()},
        "pruned_tile_variant": pruned_name, "tasks": task_rows, "duplicate_row_bug": dup_bug,
        "eaf_generation": readiness, "pairing": pairing, "discrepancies": disc,
    }


# ---------------------------------------------------------------- CSV rows
COHORT_CSV_FIELDS = ["cohort", "raw_dcm_files", "raw_series_dirs", "raw_cases", "manifest_slides",
                     "manifest_cases", "cases_with_multiple_slides", "max_slides_per_case", "idc_series_in_slides_csv",
                     "excluded_series_no_mpp", "full_titan_slides", "full_titan_patients", "pruned_tile_slides",
                     "eaf_wsi_slides", "manifest_not_in_full", "manifest_not_in_pruned_tile", "label_tasks_on_disk"]
TASK_CSV_FIELDS = [
    "test_cohort", "train_cohorts", "canonical_task", "declared_task_id", "is_candidate", "tcga_columns",
    "cptac_column", "train_n_slides", "train_n_patients", "train_class_counts_slides", "train_prevalence_patients",
    "train_n_full", "train_n_eaf", "test_n_slides", "test_n_patients", "test_class_counts_slides",
    "test_class_counts_patients", "test_prevalence_patients", "test_n_full", "test_patients_full", "test_n_eaf",
    "test_n_pruned_tile", "test_missing_full", "test_duplicate_label_rows", "test_min_class_patients",
    "positive_prevalence_ratio", "label_equivalence", "evaluable_full_arm", "evaluable_eaf_arm",
    "exclusion_reasons", "label_equivalence_reason"]


def _fmt(d: dict) -> str:
    return ";".join(f"{k}={v}" for k, v in d.items())


def cohort_csv_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"cohort": c, "raw_dcm_files": r["raw"]["dcm_files"], "raw_series_dirs": r["raw"]["series_dirs"],
             "raw_cases": r["raw"]["cases"], "manifest_slides": r["manifest_slides"],
             "manifest_cases": r["manifest_cases"], "cases_with_multiple_slides": r["cases_with_multiple_slides"],
             "max_slides_per_case": r["max_slides_per_case"], "idc_series_in_slides_csv": r["idc_series_in_slides_csv"],
             "excluded_series_no_mpp": r["excluded_series_no_mpp"], "full_titan_slides": r["full_titan_slides"],
             "full_titan_patients": r["full_titan_patients"], "pruned_tile_slides": r["pruned_tile_slides"],
             "eaf_wsi_slides": r["eaf_wsi_slides"], "manifest_not_in_full": r["manifest_not_in_full"],
             "manifest_not_in_pruned_tile": r["manifest_not_in_pruned_tile"],
             "label_tasks_on_disk": ";".join(r["label_tasks_on_disk"])}
            for c, r in report["cohorts"].items()]


def task_csv_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for t in report["tasks"]:
        tr, te = t["train"], t["test"]
        rows.append({
            "test_cohort": t["test_cohort"], "train_cohorts": "+".join(t["train_cohorts"]),
            "canonical_task": t["canonical_task"], "declared_task_id": t["declared_task_id"] or "",
            "is_candidate": t["is_candidate"], "tcga_columns": _fmt(t["tcga_columns"]),
            "cptac_column": t["cptac_column"] or "", "train_n_slides": tr["n_slides"],
            "train_n_patients": tr["n_patients"], "train_class_counts_slides": _fmt(tr["class_counts_slides"]),
            "train_prevalence_patients": _fmt(tr["prevalence_patients"]),
            "train_n_full": tr["n_slides_full_embedding"], "train_n_eaf": tr["n_slides_eaf_embedding"],
            "test_n_slides": te["n_slides"], "test_n_patients": te["n_patients"],
            "test_class_counts_slides": _fmt(te["class_counts_slides"]),
            "test_class_counts_patients": _fmt(te["class_counts_patients"]),
            "test_prevalence_patients": _fmt(te["prevalence_patients"]),
            "test_n_full": te["n_slides_full_embedding"], "test_patients_full": te["n_patients_full_embedding"],
            "test_n_eaf": te["n_slides_eaf_embedding"], "test_n_pruned_tile": te.get("n_slides_pruned_tile", 0),
            "test_missing_full": te["n_slides_missing_full_embedding"],
            "test_duplicate_label_rows": te.get("duplicate_label_rows", 0),
            "test_min_class_patients": te["min_class_patients"],
            "positive_prevalence_ratio": t["positive_prevalence_ratio_cptac_over_tcga"] or "",
            "label_equivalence": t["label_equivalence"], "evaluable_full_arm": t["evaluable_full_arm"],
            "evaluable_eaf_arm": t["evaluable_eaf_arm"], "exclusion_reasons": " | ".join(t["exclusion_reasons"]),
            "label_equivalence_reason": t["label_equivalence_reason"]})
    return rows


def dumps(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=True, default=list)

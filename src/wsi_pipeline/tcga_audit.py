"""Read-only disk audit of the TCGA WSI cohorts (raw, manifests, caches, labels).

Everything is derived from what is physically present under ``$EAF_WSI_ROOT``;
registry declarations are only used to report discrepancies against the disk.
Nothing here writes, moves or deletes anything.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from src.data.wsi.layout import StoreLayout
from src.wsi_pipeline.slide_identity import patient_id_of

DEFAULT_COHORTS = ("TCGA-BRCA", "TCGA-COAD", "TCGA-READ", "TCGA-STAD", "TCGA-LUAD", "TCGA-LUSC")
CACHE_EXTS = (".npyd", ".h5")
EMBEDDING_EXTS = (".npyd", ".h5", ".pt", ".npy", ".npz")
WSI_EXTS = (".svs", ".ndpi", ".tif", ".tiff")

TCGA_SOURCES = "sources/gdc/tcga"
LABELS_TMPL = "datasets/downstream/wsi_level/{cohort}/labels"
MANIFEST_DIR = "datasets/downstream/wsi_level/tcga_v1/manifests"
FULL_TITAN_DIR = "caches/wsi_eaf/tcga_v1/titan"
TILE_CACHE_DIR = "caches/tile_eaf/tcga_v1"
WSI_EAF_CACHE_DIR = "caches/wsi_eaf/tcga_v1"
WSI_EAF_CKPT_DIR = "checkpoints/wsi_eaf/distillation"


def _stem(name: str, exts: Iterable[str]) -> str | None:
    for ext in exts:
        if name.endswith(ext):
            return name[: -len(ext)]
    return None


def _patient(slide_id: str) -> str:
    return patient_id_of(None, slide_id)  # type: ignore[arg-type]


def _valid_entry(path: Path, ext: str) -> bool:
    """An .npyd is a directory store (valid iff it has metadata.json); other
    extensions are plain non-empty files."""
    try:
        if ext == ".npyd":
            return path.is_dir() and (path / "metadata.json").is_file()
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def scan_stems(directory: Path, exts: Iterable[str], cohorts: Iterable[str]) -> dict[str, str | None]:
    """slide stem -> cohort (first path component below ``directory`` if it is a
    cohort dir) or None when the entry sits outside one. ``.npyd`` directories
    are treated as leaf entries (never descended into); symlinks are followed."""
    cohort_set = set(cohorts)
    found: dict[str, str | None] = {}
    if not directory.is_dir():
        return found
    exts = tuple(exts)

    def walk(d: Path, cohort: str | None) -> None:
        try:
            entries = sorted(d.iterdir())
        except OSError:
            return
        for e in entries:
            ext = next((x for x in exts if e.name.endswith(x)), None)
            if ext:
                stem = e.name[: -len(ext)]
                if stem != "manifest" and _valid_entry(e, ext):
                    if found.get(stem) is None:
                        found[stem] = cohort
            elif e.is_dir():
                walk(e, cohort)

    for top in sorted(directory.iterdir()):
        ext = next((x for x in exts if top.name.endswith(x)), None)
        if ext:
            stem = top.name[: -len(ext)]
            if _valid_entry(top, ext) and stem not in found:
                found[stem] = None
        elif top.is_dir():
            walk(top, top.name if top.name in cohort_set else None)
    return found


def _read_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(newline="") as fh:
            return list(csv.DictReader(fh))
    except OSError:
        return []


def read_labels(path: Path) -> list[tuple[str, str]]:
    rows = _read_csv(path)
    out = []
    for r in rows:
        sid = r.get("slide_id") or (next(iter(r.values()), "") if r else "")
        if sid:
            out.append((sid, str(r.get("label", ""))))
    return out


def discover_label_tasks(root: Path, cohorts: Iterable[str]) -> dict[str, list[str]]:
    result = {}
    for cohort in cohorts:
        d = root / LABELS_TMPL.format(cohort=cohort)
        result[cohort] = sorted(p.stem for p in d.glob("*.csv")) if d.is_dir() else []
    return result


def _manifest_slides(root: Path, cohort: str) -> tuple[set[str], set[str]]:
    base = root / MANIFEST_DIR
    audited = {Path(r["wsi"]).stem for r in _read_csv(base / f"{cohort}_custom_list_of_wsis.csv") if r.get("wsi")}
    excluded = {
        Path(r["wsi"]).stem
        for r in _read_csv(base / "excluded_slides_no_mpp.csv")
        if r.get("cohort") == cohort and r.get("wsi")
    }
    return audited, excluded


def _raw_slides(root: Path, cohort: str) -> set[str]:
    d = root / TCGA_SOURCES / cohort
    if not d.is_dir():
        return set()
    return {p.stem for p in d.rglob("*") if p.suffix.lower() in WSI_EXTS and p.is_file()}


def _manifest_failures(path: Path) -> int:
    return sum(1 for r in _read_csv(path) if str(r.get("ok", "True")).lower() != "true")


def _cohort_counts(stems: dict[str, str | None], cohort: str, owners: dict[str, str]) -> set[str]:
    return {s for s, c in stems.items() if c == cohort or (c is None and owners.get(s) == cohort)}


def _task_stats(cohort: str, task: str, rows: list[tuple[str, str]], full: set[str], eaf_tile: set[str],
                eaf_wsi: set[str] | None) -> dict[str, Any]:
    slides = {}
    dup = 0
    for sid, lab in rows:
        if sid in slides:
            dup += 1
        slides[sid] = lab
    counts = Counter(slides.values())
    n = len(slides)
    ids = set(slides)
    lower_full = {s.lower() for s in full}
    miss_full = ids - full
    recoverable = {s for s in miss_full if s.lower() in lower_full}
    return {
        "cohort": cohort,
        "task": task,
        "n_slides": n,
        "n_patients": len({_patient(s) for s in ids}),
        "duplicate_label_rows": dup,
        "class_counts": dict(sorted(counts.items())),
        "n_classes": len(counts),
        "single_class": len(counts) < 2,
        "prevalence": {k: round(v / n, 4) for k, v in sorted(counts.items())} if n else {},
        "positive_prevalence": round(counts.get("1", 0) / n, 4) if n else None,
        "n_missing_full_embedding": len(miss_full),
        "n_missing_full_case_recoverable": len(recoverable),
        "n_missing_eaf_tile_source": len(ids - eaf_tile),
        "n_missing_eaf_wsi_embedding": (len(ids - eaf_wsi) if eaf_wsi is not None else n),
        "missing_full_examples": sorted(miss_full)[:3],
    }


def discover_wsi_eaf_embedding_sets(root: Path, cohorts: Iterable[str]) -> dict[str, dict[str, Any]]:
    """Any on-disk EAF WSI embedding cache that holds TCGA slides: siblings of
    ``titan`` under caches/wsi_eaf/tcga_v1 and derived experiment caches."""
    sets: dict[str, dict[str, Any]] = {}
    candidates: list[Path] = []
    base = root / WSI_EAF_CACHE_DIR
    if base.is_dir():
        candidates += [p for p in sorted(base.iterdir()) if p.is_dir() and p.name != "titan"]
    exp = root / "caches" / "experiments"
    if exp.is_dir():
        candidates += sorted(exp.glob("wsi_*/*/seed_*"))
    for cand in candidates:
        stems = scan_stems(cand, EMBEDDING_EXTS, cohorts)
        tcga = {s: c for s, c in stems.items() if s.startswith("TCGA-")}
        if tcga:
            sets[str(cand.relative_to(root))] = {"stems": set(tcga), "cohort_of": tcga}
    return sets


def discover_wsi_eaf_checkpoints(root: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    base = root / WSI_EAF_CKPT_DIR
    if not base.is_dir():
        return out
    for best in sorted(base.glob("*/*/seed_*/best.pt")):
        variant = best.parents[1].name
        out.setdefault(variant, {"checkpoints": []})["checkpoints"].append(str(best.relative_to(root)))
    return out


def audit_tcga(
    root: Path,
    cohorts: Iterable[str] = DEFAULT_COHORTS,
    *,
    declared_tasks: dict[str, list[str]] | None = None,
    declared_variants: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    """``declared_tasks``: cohort -> label columns declared in tasks.toml.
    ``declared_variants``: wsi_eaf_variant_id -> paired tile variant id (registry)."""
    root = Path(root)
    cohorts = tuple(cohorts)
    raw = {c: _raw_slides(root, c) for c in cohorts}
    manifests = {c: _manifest_slides(root, c) for c in cohorts}
    label_tasks = discover_label_tasks(root, cohorts)
    labels = {c: {t: read_labels(root / LABELS_TMPL.format(cohort=c) / f"{t}.csv") for t in ts}
              for c, ts in label_tasks.items()}

    owners: dict[str, str] = {}
    for c in cohorts:
        for s in raw[c] | manifests[c][0] | {sid for rows in labels[c].values() for sid, _ in rows}:
            owners.setdefault(s, c)

    full_stems = {c: set(scan_stems(root / FULL_TITAN_DIR / c, CACHE_EXTS, cohorts)) for c in cohorts}
    for c in cohorts:
        for s in full_stems[c]:
            owners.setdefault(s, c)

    tile_root = root / TILE_CACHE_DIR
    tile_variants: dict[str, dict[str, Any]] = {}
    if tile_root.is_dir():
        for vdir in sorted(p for p in tile_root.iterdir() if p.is_dir()):
            stems = scan_stems(vdir, CACHE_EXTS, cohorts)
            tile_variants[vdir.name] = {
                "stems": stems,
                "per_cohort": {c: _cohort_counts(stems, c, owners) for c in cohorts},
                "n_total": len(stems),
                "n_unassigned": sum(1 for s, c in stems.items() if c is None and s not in owners),
                "n_manifest_failed_rows": _manifest_failures(vdir / "manifest.csv"),
            }

    eaf_wsi_sets = discover_wsi_eaf_embedding_sets(root, cohorts)
    ckpts = discover_wsi_eaf_checkpoints(root)
    pruned_names = sorted(n for n in tile_variants if "__pruned_" in n)

    def pruned_for(variant: str | None) -> str | None:
        if variant is None:
            return None
        return next((n for n in pruned_names if n.endswith(f"__pruned_{variant}")), None)

    # Default EAF tile source for per-task missing counts: the pruned cache
    # with the widest coverage (ties -> name order); recorded in the output.
    primary_pruned = max(pruned_names, key=lambda n: tile_variants[n]["n_total"], default=None)
    primary_eaf_wsi = max(eaf_wsi_sets, key=lambda k: len(eaf_wsi_sets[k]["stems"]), default=None)

    cohort_reports: dict[str, Any] = {}
    task_rows: list[dict[str, Any]] = []
    for c in cohorts:
        eaf_tile = tile_variants[primary_pruned]["per_cohort"][c] if primary_pruned else set()
        eaf_wsi = ({s for s in eaf_wsi_sets[primary_eaf_wsi]["stems"] if owners.get(s) == c}
                   if primary_eaf_wsi else None)
        tasks = {t: _task_stats(c, t, rows, full_stems[c], eaf_tile, eaf_wsi) for t, rows in labels[c].items()}
        task_rows.extend(tasks.values())
        universe = raw[c] | full_stems[c] | manifests[c][0]
        label_ids = {sid for rows in labels[c].values() for sid, _ in rows}
        cohort_reports[c] = {
            "raw_wsi_files": len(raw[c]),
            "manifest_audited_slides": len(manifests[c][0]),
            "manifest_excluded_slides": len(manifests[c][1]),
            "full_titan_cache_slides": len(full_stems[c]),
            "tile_eaf_cache_slides": {n: len(v["per_cohort"][c]) for n, v in tile_variants.items()},
            "wsi_eaf_embedding_cache_slides": {
                k: len([s for s in v["stems"] if owners.get(s) == c]) for k, v in eaf_wsi_sets.items()},
            "n_patients_universe": len({_patient(s) for s in universe}),
            "n_patients_raw": len({_patient(s) for s in raw[c]}),
            # per-stage patient counts, each comparable to the slide count of the SAME stage
            "n_patients_manifest_audited": len({_patient(s) for s in manifests[c][0]}),
            "n_patients_full_titan_cache": len({_patient(s) for s in full_stems[c]}),
            "n_patients_tile_eaf_pruned": len({_patient(s) for s in eaf_tile}),
            "patients_le_slides_per_stage": (
                len({_patient(s) for s in raw[c]}) <= len(raw[c])
                and len({_patient(s) for s in manifests[c][0]}) <= len(manifests[c][0])
                and len({_patient(s) for s in full_stems[c]}) <= len(full_stems[c])
                and len({_patient(s) for s in eaf_tile}) <= len(eaf_tile)),
            "n_patients_with_any_label": len({_patient(s) for s in label_ids}),
            "raw_not_in_full_titan": len(raw[c] - full_stems[c]),
            "full_titan_not_in_raw": len(full_stems[c] - raw[c]),
            "raw_not_in_pruned_tile_cache": len(raw[c] - (tile_variants[primary_pruned]["per_cohort"][c]
                                                          if primary_pruned else set())),
            "tasks_discovered": label_tasks[c],
            "tasks": tasks,
        }

    declared_tasks = declared_tasks or {}
    discrepancies = []
    task_cmp = {}
    for c in cohorts:
        disc = set(label_tasks[c])
        decl = set(declared_tasks.get(c, []))
        task_cmp[c] = {
            "discovered_from_labels": sorted(disc),
            "declared_in_tasks_toml": sorted(decl),
            "on_disk_not_declared": sorted(disc - decl),
            "declared_not_on_disk": sorted(decl - disc),
        }
        for t in sorted(decl - disc):
            discrepancies.append(f"{c}: task '{t}' declared in tasks.toml but no labels file on disk")
        if disc - decl:
            discrepancies.append(f"{c}: label tasks on disk not declared in tasks.toml: {sorted(disc - decl)}")
        if not decl and not disc:
            discrepancies.append(f"{c}: no labels and no declared tasks")
    for c in cohorts:
        for t, s in cohort_reports[c]["tasks"].items():
            if s["single_class"]:
                discrepancies.append(f"{c}/{t}: single-class labels {s['class_counts']} (not evaluable)")
            if s["n_missing_full_embedding"]:
                discrepancies.append(f"{c}/{t}: {s['n_missing_full_embedding']} label slides lack a full TITAN embedding")

    compat: dict[str, Any] = {}
    variants = set(ckpts) | set(declared_variants or {})
    for v in sorted(variants):
        tile_v = (declared_variants or {}).get(v)
        pname = pruned_for(tile_v)
        entry = {
            "checkpoint_on_disk": v in ckpts,
            "checkpoints": ckpts.get(v, {}).get("checkpoints", []),
            "declared_in_registry": v in (declared_variants or {}),
            "paired_tile_variant": tile_v,
            "pruned_tile_cache": pname,
            "pruned_tile_coverage_of_full_titan": (
                {c: f"{len(tile_variants[pname]['per_cohort'][c] & full_stems[c])}/{len(full_stems[c])}"
                 for c in cohorts} if pname else None),
        }
        full_cov = bool(pname) and all(
            full_stems[c] <= tile_variants[pname]["per_cohort"][c] for c in cohorts)
        entry["ready_to_infer_all_cohorts"] = bool(entry["checkpoint_on_disk"] and full_cov)
        entry["tcga_embeddings_precomputed"] = False
        compat[v] = entry
        if v in ckpts and v not in (declared_variants or {}) and declared_variants is not None:
            discrepancies.append(f"WSI-EAF checkpoint variant '{v}' on disk but not declared in representations.toml")
        if v not in ckpts and declared_variants is not None:
            discrepancies.append(f"WSI-EAF variant '{v}' declared but no distillation checkpoint on disk")

    return {
        "root": str(root),
        "cohorts": cohort_reports,
        "tile_eaf_variants": {n: {"n_total_files": v["n_total"], "n_unassigned_to_cohort": v["n_unassigned"],
                                  "manifest_failed_rows": v["n_manifest_failed_rows"]}
                              for n, v in tile_variants.items()},
        "primary_eaf_tile_source": primary_pruned,
        "wsi_eaf_embedding_caches_with_tcga": {k: len(v["stems"]) for k, v in eaf_wsi_sets.items()},
        "primary_eaf_wsi_embedding_cache": primary_eaf_wsi,
        "wsi_eaf_compat": compat,
        "task_registry_comparison": task_cmp,
        "discrepancies": discrepancies,
    }


COHORT_CSV_FIELDS = ["cohort", "raw_wsi_files", "manifest_audited_slides", "manifest_excluded_slides",
                     "full_titan_cache_slides", "tile_eaf_pruned_slides", "wsi_eaf_embedding_slides",
                     "n_patients_raw", "n_patients_manifest_audited", "n_patients_full_titan_cache",
                     "n_patients_tile_eaf_pruned", "n_patients_universe", "n_patients_with_any_label",
                     "n_tasks_on_disk", "patients_le_slides_per_stage"]
TASK_CSV_FIELDS = ["cohort", "task", "n_slides", "n_patients", "class_counts", "prevalence",
                   "positive_prevalence", "single_class", "duplicate_label_rows",
                   "n_missing_full_embedding", "n_missing_full_case_recoverable",
                   "n_missing_eaf_tile_source", "n_missing_eaf_wsi_embedding"]


def cohort_csv_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    pruned = report["primary_eaf_tile_source"]
    wsi = report["primary_eaf_wsi_embedding_cache"]
    rows = []
    for c, r in report["cohorts"].items():
        rows.append({
            "cohort": c, "raw_wsi_files": r["raw_wsi_files"],
            "manifest_audited_slides": r["manifest_audited_slides"],
            "manifest_excluded_slides": r["manifest_excluded_slides"],
            "full_titan_cache_slides": r["full_titan_cache_slides"],
            "tile_eaf_pruned_slides": r["tile_eaf_cache_slides"].get(pruned, 0) if pruned else 0,
            "wsi_eaf_embedding_slides": r["wsi_eaf_embedding_cache_slides"].get(wsi, 0) if wsi else 0,
            "n_patients_raw": r["n_patients_raw"],
            "n_patients_manifest_audited": r["n_patients_manifest_audited"],
            "n_patients_full_titan_cache": r["n_patients_full_titan_cache"],
            "n_patients_tile_eaf_pruned": r["n_patients_tile_eaf_pruned"],
            "patients_le_slides_per_stage": r["patients_le_slides_per_stage"],
            "n_patients_universe": r["n_patients_universe"],
            "n_patients_with_any_label": r["n_patients_with_any_label"],
            "n_tasks_on_disk": len(r["tasks_discovered"]),
        })
    return rows


def task_csv_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for r in report["cohorts"].values():
        for s in r["tasks"].values():
            row = {k: s[k] for k in TASK_CSV_FIELDS}
            row["class_counts"] = ";".join(f"{k}={v}" for k, v in s["class_counts"].items())
            row["prevalence"] = ";".join(f"{k}={v}" for k, v in s["prevalence"].items())
            rows.append(row)
    return rows

"""Read-only disk audit of the PathoBench downstream panel (Full CONCH1.5+TITAN vs frozen EAF src01_keep15).

Everything is derived from what is physically present under ``$EAF_WSI_ROOT``: raw
slides, the OFFICIAL PathoBench ``k=all.tsv`` split files, and the Full / EAF caches.
"Present" is never treated as "benchmarkable": every task is checked slide-by-slide
(exact-id joins only, never forced) and gets a precise readiness code.

No model performance is read or used. Registry declarations are used only to attach
registry task ids and to report discrepancies against the disk. Nothing here writes,
moves or deletes anything under the data root (the script writes new audit files only).

Definitions (frozen eligibility preview, applied WITHOUT performance):
  * sample unit      = one row of the official ``k=all.tsv``.
  * test-union cases = unique ``case_id`` that are ``test`` in at least one fold column.
  * class counts     = over distinct (case_id, label) pairs. Without label conflicts this is
                       exactly "per class over unique cases"; a case whose slides carry
                       different labels is counted once per label it carries and is flagged.
  * classification   : fewer than 2 classes among test-union cases -> excluded;
                       ``minority_test_cases`` = smallest per-class count (over every class
                       present anywhere in the file; a class absent from the test union counts
                       0) among test-union cases: <10 excluded, 10-19 secondary_low_power,
                       >=20 primary.
  * survival         : ``events_test_union`` = distinct (case, event=1) pairs among test-union
                       cases: <20 excluded, 20-39 secondary_low_power, >=40 primary.
"""
from __future__ import annotations

import csv
import json
import re
import statistics
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

SPLITS_REL = "datasets/downstream/wsi_level/pathobench_v1/splits"
DS_REL = "datasets/downstream/wsi_level"
TILE_EAF_SUBDIR = "conch_v15__pruned_src02_keep15"
FULL_TILE_SUBDIR = "conch_v15"
FULL_TITAN_SUBDIR = "titan"
EAF_WSI_SUBDIR = "src01_keep15"
PRUNED_REVISION = "pruned:src02_keep15"
FULL_TILE_REVISION = "titan-return_conch"

WSI_EXT_READABLE = (".svs", ".ndpi", ".tif", ".tiff")

# ---------------------------------------------------------------------------
# Frozen first tranche (13 tasks): (audit dataset key, split family, task dir, family, expected type)
# ---------------------------------------------------------------------------
FROZEN_TASKS: tuple[tuple[str, str, str, str, str], ...] = (
    ("bracs", "bracs", "slidelevel_coarse", "morphology", "multiclass"),
    ("bracs", "bracs", "slidelevel_fine", "morphology", "multiclass"),
    ("mut_het_rcc", "mut-het-rcc", "BAP1_mutation", "molecular", "binary"),
    ("mut_het_rcc", "mut-het-rcc", "PBRM1_mutation", "molecular", "binary"),
    ("mut_het_rcc", "mut-het-rcc", "SETD2_mutation", "molecular", "binary"),
    ("ucla_lung", "ucla_lung", "progression_regression", "progression_outcome", "binary"),
    ("valentino", "crc_outcomes", "valentino_msi", "molecular", "binary"),
    ("valentino", "crc_outcomes", "valentino_molecular_subtype", "molecular", "binary"),
    ("surgen_sr386", "sr386_", "braf_mutant_binary", "molecular", "binary"),
    ("surgen_sr386", "sr386_", "mmr_loss_binary", "molecular", "binary"),
    ("surgen_sr386", "sr386_", "ras_mutant_binary", "molecular", "binary"),
    ("surgen_sr386", "sr386_", "died_within_5_years", "progression_outcome", "binary"),
    ("surgen_sr386", "sr386_", "OS", "survival", "survival"),
)

# Valentino tasks that exist on disk but are outside the frozen tranche.
VALENTINO_OTHER_TASKS = (
    "braf_grading", "braf_lymphovas_invasion", "braf_mmr", "braf_synapto", "braf_tils",
    "OS_VALENTINO", "PFS_VALENTINO",
)

# Extension candidates (never part of the frozen tranche).
EXTENSION_DATASETS = ("cptac_ccrcc", "cptac_gbm", "cptac_hnscc", "cptac_ov", "cptac_pda", "cptac_ucec",
                      "dhmc_luad", "dhmc_ccrcc", "panda")

# audit dataset key -> spec. raw_kind: wsi | czi | dicom | zip_tif | zip_png | tiff_partial
DATASET_SPECS: dict[str, dict[str, Any]] = {
    "bracs": dict(label="BRACS", split_family="bracs", cache_key="bracs_v1", registry_id="bracs", raw_kind="wsi",
                  raw_fmt="svs", raw=[("datasets/downstream/wsi_level/bracs_v1/histoimage.na.icar.cnr.it/BRACS_WSI", (".svs",))],
                  patient_meta="datasets/downstream/wsi_level/bracs_v1/histoimage.na.icar.cnr.it/BRACS.xlsx"),
    "mut_het_rcc": dict(label="Mut-Het-RCC", split_family="mut-het-rcc", cache_key="mut_het_rcc_v1", registry_id="mut_het_rcc",
                        raw_kind="wsi", raw_fmt="svs", raw=[("datasets/downstream/wsi_level/mut_het_rcc_v1/wsi", (".svs",))]),
    "ucla_lung": dict(label="UCLA Lung", split_family="ucla_lung", cache_key="ucla_lung_v1", registry_id="ucla_lung",
                      raw_kind="wsi", raw_fmt="ndpi",
                      raw=[("datasets/downstream/wsi_level/ucla_lung_v1/wsi", (".ndpi",)),
                           ("datasets/downstream/wsi_level/ucla_lung_v1/wsi_early", (".ndpi",))]),
    "valentino": dict(label="VALENTINO (CRC outcomes, .tif subset)", split_family="crc_outcomes", cache_key="valentino_v1",
                      registry_id="valentino", raw_kind="wsi", raw_fmt="tif",
                      raw=[("datasets/downstream/wsi_level/valentino_v1/wsi/VALENTINO", (".tif",))]),
    "surgen_sr386": dict(label="SURGEN SR386", split_family="sr386_", cache_key=None, registry_id="surgen_sr386",
                         raw_kind="czi", raw_fmt="czi", raw=[("datasets/downstream/wsi_level/surgen_v1/wsi/SR386_WSIs", (".czi",)),
                                                              ("datasets/downstream/wsi_level/surgen_v1/wsi/Files/SR386_WSIs", (".czi",))],
                         labels_csv="datasets/downstream/wsi_level/surgen_v1/wsi/SR386_labels.csv"),
    "dhmc_luad": dict(label="DHMC LUAD", split_family="dhmc_luad", cache_key=None, registry_id="dhmc_luad", raw_kind="zip_tif",
                      raw_fmt="tif-in-zip", raw=[("datasets/downstream/wsi_level/dhmc_luad_v1/wsi", (".zip",))],
                      labels_csv="datasets/downstream/wsi_level/dhmc_luad_v1/wsi/MetaData_Release_1.0.csv"),
    "dhmc_ccrcc": dict(label="DHMC ccRCC (registry: cptac_ccrcc_dhmc)", split_family="cptac_ccrcc_dhmc", cache_key=None,
                       registry_id="dhmc_ccrcc", raw_kind="zip_png", raw_fmt="png-in-zip",
                       raw=[("datasets/downstream/wsi_level/dhmc_ccrcc_v1/wsi", (".zip",))]),
    "panda": dict(label="PANDA", split_family="panda", cache_key=None, registry_id="panda", raw_kind="tiff_partial",
                  raw_fmt="tiff", raw=[("datasets/downstream/wsi_level/panda_v1/wsi/train_images", (".tiff",))]),
}
for _c, _dir, _fam in (("cptac_ccrcc", "cptac_ccrcc", "cptac_ccrcc"), ("cptac_gbm", "cptac_gbm", "cptac_gbm"),
                       ("cptac_hnscc", "cptac_hnscc", "cptac_hnsc"), ("cptac_ov", "cptac_ov", "cptac_ov"),
                       ("cptac_pda", "cptac_pda", "cptac_pda"), ("cptac_ucec", "cptac_ucec", "cptac_ucec")):
    DATASET_SPECS[_c] = dict(label=f"CPTAC extended {_c[6:].upper()}", split_family=_fam, cache_key=None,
                             registry_id=_c, raw_kind="dicom", raw_fmt="dicom",
                             raw=[(f"datasets/downstream/wsi_level/cptac_v1_ext/raw/{_dir}", (".dcm",))])

EXTENSION_REASONS = {
    "dhmc_luad": "LUAD histologic growth-pattern (5-class morphology) on lung; adds a lung morphology axis distinct from the "
                 "molecular/outcome axes of the tranche; needs unzip + TRIDENT + caches",
    "dhmc_ccrcc": "RCC subtyping (ccRCC/pRCC/chRCC); the split mixes 467 DHMC PNG images (all 3 subtypes) with 404 CPTAC-CCRCC slides "
                  "(all clear-cell), so subtype is confounded with cohort/scanner; PNGs are not WSI; would need a DICOM+PNG ingestion path",
    "panda": "prostate ISUP grading, new organ and large N (9555 official rows); only a partial local download; single fold_0",
    "cptac_ccrcc": "kidney RCC molecular/outcome tasks; partially redundant with Mut-Het-RCC (BAP1/PBRM1 also there) and CPTAC_v1 cohorts",
    "cptac_gbm": "brain GBM molecular tasks; new organ but small cohort",
    "cptac_hnscc": "head-and-neck: new organ, grade + survival + CASP8; small cohort",
    "cptac_ov": "ovary: only Immune_class (transcriptomic proxy label); low incremental value",
    "cptac_pda": "pancreas: OS + SMAD4 + Immune_class; new organ, small cohort",
    "cptac_ucec": "uterine endometrial: CTNNB1/PTEN molecular tasks; new organ, small cohort",
}

NOT_IN_SCOPE_NON_PATHOBENCH = {
    "comet": ("datasets/downstream/wsi_level/comet_v1/wsi", (".ndpi", ".svs", ".tif", ".tiff", ".czi")),
    "multiscanner": ("datasets/downstream/wsi_level/multiscanner_v1/wsi", (".czi", ".svs", ".isyntax", ".ndpi")),
}

CSV_FIELDS = [
    "scope", "dataset", "split_family", "task", "registry_task_id", "task_type", "family",
    "raw_available", "raw_format", "mapped_slides", "split_samples", "overlap",
    "cache_full", "cache_eaf",
    "n_train", "n_val", "n_test", "n_train_min", "n_train_max", "n_val_min", "n_val_max", "n_test_min", "n_test_max",
    "n_test_union_cases", "n_cases_in_no_test_fold",
    "class_counts_cases", "minority_class", "minority_cases_all", "minority_test_cases", "minority_test_cases_per_fold_min_med_max",
    "events", "censored", "events_test_union", "time_unit", "time_range",
    "n_folds", "fold_semantics", "fold_partition_ok", "n_folds_with_case_leakage", "grouping_unit",
    "split_rows", "split_unique_cases", "split_unique_slides",
    "n_split_slides_with_raw", "n_split_slides_missing_raw", "n_raw_not_in_split", "n_ambiguous_raw_ids",
    "n_missing_full_titan", "n_missing_full_tile", "n_missing_eaf_tile", "n_missing_eaf_wsi",
    "cases_with_several_slides", "slides_with_several_cases", "duplicate_rows", "label_conflict_cases", "empty_labels",
    "readiness", "blocker", "eligibility_preview", "eligibility_reason", "candidate_extension", "candidate_extension_reason",
    "notes",
]
DATASET_CSV_FIELDS = [
    "dataset", "cache_key", "raw_kind", "raw_format", "raw_unique_slides", "raw_files_total", "split_slides_union",
    "coords_slides", "full_conch_tile_valid", "eaf_tile_pruned_valid", "full_titan_valid", "eaf_wsi_src01_valid",
    "eaf_tile_pruned_invalid_present", "full_titan_invalid_present", "manifest_error_slides",
    "missing_full_conch_tile", "missing_eaf_tile_pruned", "missing_full_titan", "missing_eaf_wsi_src01",
    "build_full_conch_tile", "build_eaf_tile_pruned", "build_full_titan", "build_eaf_wsi_src01",
]
MANIFEST_FIELDS = [
    "order", "dataset", "task", "registry_task_id", "family", "task_type", "readiness", "panel_status", "blocker",
    "eligibility_preview", "eligibility_reason", "split_unique_cases", "n_folds", "fold_semantics",
]


# ---------------------------------------------------------------------------
# generic helpers
# ---------------------------------------------------------------------------
def _read_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as fh:
            return list(csv.DictReader(fh))
    except OSError:
        return []


def _fold_sort_key(name: str) -> int:
    m = re.search(r"(\d+)$", name)
    return int(m.group(1)) if m else 0


def _mmm(values: list[float]) -> tuple[float, float, float] | None:
    if not values:
        return None
    return (min(values), statistics.median(values), max(values))


def _fmt(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:.1f}"


def _mmm_str(values: list[float]) -> str:
    m = _mmm(values)
    return "" if m is None else "/".join(_fmt(v) for v in m)


def parse_config(path: Path) -> dict[str, Any]:
    """Tiny YAML subset reader (top-level scalars only); falls back gracefully when yaml is missing."""
    try:
        text = path.read_text()
    except OSError:
        return {}
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        out: dict[str, Any] = {}
        for line in text.splitlines():
            m = re.match(r"^([A-Za-z_]+):\s*([^#\[\]{}]*?)\s*(#.*)?$", line)
            if m and m.group(2):
                out[m.group(1)] = m.group(2).strip().strip("'\"")
        return out


# ---------------------------------------------------------------------------
# raw slides
# ---------------------------------------------------------------------------
def scan_raw(root: Path, spec: dict[str, Any], probe_dicom: bool = False, max_dicom_series: int = 0) -> dict[str, Any]:
    """Enumerate raw slides by id. Returns ids -> [realpaths] (ambiguity = >1 distinct realpath), total files, notes."""
    kind = spec["raw_kind"]
    by_id: dict[str, set[str]] = defaultdict(set)
    case_of: dict[str, str] = {}
    total = 0
    notes: list[str] = []
    cases_dirs: set[str] = set()
    nonvolume: dict[str, str] = {}
    if kind in ("wsi", "czi", "tiff_partial"):
        for rel, exts in spec["raw"]:
            base = root / rel
            if not base.is_dir():
                notes.append(f"missing_dir:{rel}")
                continue
            for p in sorted(base.rglob("*")):
                if p.suffix.lower() in exts and (p.is_file() or p.is_symlink()):
                    total += 1
                    by_id[p.name[: -len(p.suffix)]].add(str(p.resolve()))
    elif kind in ("zip_tif", "zip_png"):
        base = root / spec["raw"][0][0]
        for z in sorted(base.glob("*.zip")) if base.is_dir() else []:
            try:
                names = zipfile.ZipFile(z).namelist()
            except (OSError, zipfile.BadZipFile) as exc:
                notes.append(f"bad_zip:{z.name}:{exc}")
                continue
            for n in names:
                if n.endswith("/"):
                    continue
                total += 1
                by_id[Path(n).stem].add(f"{z}::{n}")
        notes.append("slides are inside .zip archives (central directory listed only, archives not extracted, md5 not verified)")
    elif kind == "dicom":
        base = root / spec["raw"][0][0]
        series: list[tuple[str, Path]] = []
        if base.is_dir():
            for case_dir in sorted(p for p in base.iterdir() if p.is_dir()):
                cases_dirs.add(case_dir.name)
                for sm in sorted(case_dir.glob("*/SM_*")):
                    files = sorted(sm.glob("*.dcm"))
                    total += len(files)
                    if files:
                        series.append((case_dir.name, files[0]))
        spec_series = len(series)
        notes.append(f"{len(cases_dirs)} case dirs, {spec_series} DICOM series dirs, {total} .dcm files")
        if probe_dicom:
            probed = _probe_dicom_series(series, max_dicom_series)
            for case, sid, image_type, path in probed["items"]:
                if "VOLUME" in image_type:  # tissue pyramid; THUMBNAIL/LABEL/OVERVIEW are not slides
                    by_id[sid].add(str(path.parent.resolve()))
                    case_of[sid] = case
                else:
                    nonvolume[sid] = "/".join(image_type)
            notes.append(f"DICOM header probe: {probed['n_probed']}/{spec_series} series read, "
                         f"{probed['n_volume']} VOLUME series -> {len(by_id)} distinct ContainerIdentifier slide ids; "
                         f"{len(nonvolume)} series are OVERVIEW/LABEL/THUMBNAIL (not tissue slides)"
                         + (f", {probed['n_failed']} unreadable" if probed["n_failed"] else ""))
        else:
            notes.append("DICOM header probe not run: slide-level ids NOT derived (case-level only)")
    identical: dict[str, list[str]] = {}
    if kind in ("wsi", "czi", "tiff_partial"):
        for sid, paths in list(by_id.items()):
            if len(paths) > 1 and _same_content(sorted(paths)):
                identical[sid] = sorted(paths)
                by_id[sid] = {sorted(paths)[0]}  # byte-identical copies are one slide, not an ambiguity
        if identical:
            notes.append(f"{len(identical)} raw ids exist as byte-identical duplicate files (treated as one slide): {sorted(identical)[:5]}")
    return {"identical_duplicates": identical, "by_id": {k: sorted(v) for k, v in by_id.items()}, "total_files": total, "case_of": case_of,
            "cases": sorted(cases_dirs), "notes": notes, "nonvolume": nonvolume}


def _same_content(paths: list[str], full_hash_limit: int = 512 * 1024 * 1024, sample: int = 4 * 1024 * 1024) -> bool:
    """True iff all files have equal size and equal content (full md5 up to a size limit, else size + head/tail sample)."""
    import hashlib

    try:
        sizes = {Path(p).stat().st_size for p in paths}
        if len(sizes) != 1:
            return False
        size = sizes.pop()
        digests = set()
        for p in paths:
            h = hashlib.md5()
            with open(p, "rb") as fh:
                if size <= full_hash_limit:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
                else:
                    h.update(fh.read(sample))
                    fh.seek(max(size - sample, 0))
                    h.update(fh.read(sample))
            digests.add(h.hexdigest())
        return len(digests) == 1
    except OSError:
        return False


def _probe_dicom_series(series: list[tuple[str, Path]], cap: int) -> dict[str, Any]:
    try:
        import pydicom  # type: ignore
    except ImportError:
        return {"items": [], "n_probed": 0, "n_volume": 0, "n_failed": len(series)}
    items, failed, n_vol = [], 0, 0
    for case, f in (series[:cap] if cap else series):
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True, specific_tags=["ContainerIdentifier", "ImageType"])
            sid = str(ds.get("ContainerIdentifier", "") or "")
            it = [str(x) for x in ds.get("ImageType", [])]
        except Exception:  # noqa: BLE001
            failed += 1
            continue
        if sid:
            items.append((case, sid, it, f))
            n_vol += "VOLUME" in it
    return {"items": items, "n_probed": len(items) + failed, "n_volume": n_vol, "n_failed": failed}


# ---------------------------------------------------------------------------
# caches
# ---------------------------------------------------------------------------
def _entry_ok(entry: Path, required: tuple[str, ...], revision: str | None) -> tuple[bool, str]:
    if entry.name.endswith(".h5"):
        try:
            return (entry.is_file() and entry.stat().st_size > 0, "h5_empty")
        except OSError:
            return False, "h5_unreadable"
    if not entry.is_dir():
        return False, "not_a_dir"
    meta = entry / "metadata.json"
    try:
        m = json.loads(meta.read_text())
    except (OSError, ValueError):
        return False, "no_metadata"
    if m.get("complete") is False:
        return False, "incomplete"
    for r in required:
        if not (entry / r).exists():
            return False, f"missing_{r}"
    if revision:
        spec = m.get("spec_json")
        if isinstance(spec, str):
            try:
                spec = json.loads(spec)
            except ValueError:
                spec = {}
        if not isinstance(spec, dict) or spec.get("model_revision") != revision:
            return False, f"wrong_revision:{(spec or {}).get('model_revision') if isinstance(spec, dict) else None}"
    return True, ""


def scan_cache(directory: Path, required: tuple[str, ...], revision: str | None = None) -> dict[str, Any]:
    """slide stem -> valid?  Flat and one-level cohort-nested layouts are both handled."""
    valid: set[str] = set()
    invalid: dict[str, str] = {}
    if not directory.is_dir():
        return {"exists": False, "valid": valid, "invalid": invalid, "manifest_errors": []}

    def visit(d: Path, depth: int) -> None:
        try:
            entries = sorted(d.iterdir())
        except OSError:
            return
        for e in entries:
            if e.name.endswith(".npyd") or e.name.endswith(".h5"):
                stem = e.name.rsplit(".", 1)[0]
                ok, why = _entry_ok(e, required, revision)
                (valid.add(stem) if ok else invalid.__setitem__(stem, why))
            elif e.is_dir() and depth == 0:
                visit(e, 1)

    visit(directory, 0)
    invalid = {k: v for k, v in invalid.items() if k not in valid}
    errors = []
    for r in _read_csv(directory / "manifest.csv"):
        status = (r.get("status") or "").lower()
        ok_col = str(r.get("ok", "")).strip().lower()
        if status in ("error", "failed") or ok_col == "false":
            errors.append(r.get("slide_id", ""))
    return {"exists": True, "valid": valid, "invalid": invalid, "manifest_errors": errors}


def scan_coords(root: Path, cache_key: str | None) -> set[str]:
    if not cache_key:
        return set()
    d = root / DS_REL / cache_key / "artifacts" / "trident"
    out: set[str] = set()
    for p in d.glob("*/patches/*_patches.*") if d.is_dir() else []:
        if p.name.endswith((".npyd", ".h5")):
            out.add(p.name.rsplit("_patches.", 1)[0])
    return out


def scan_dataset_caches(root: Path, cache_key: str | None) -> dict[str, Any]:
    if not cache_key:
        empty = {"exists": False, "valid": set(), "invalid": {}, "manifest_errors": []}
        return {"full_tile": empty, "eaf_tile": empty, "full_titan": empty, "eaf_wsi": empty, "coords": set()}
    tile = root / "caches" / "tile_eaf" / cache_key
    wsi = root / "caches" / "wsi_eaf" / cache_key
    return {
        "full_tile": scan_cache(tile / FULL_TILE_SUBDIR, ("tile_embeddings.npy", "coords.npy"), FULL_TILE_REVISION),
        "eaf_tile": scan_cache(tile / TILE_EAF_SUBDIR, ("tile_embeddings.npy", "coords.npy"), PRUNED_REVISION),
        "full_titan": scan_cache(wsi / FULL_TITAN_SUBDIR, ("slide_embedding.npy",)),
        "eaf_wsi": scan_cache(wsi / EAF_WSI_SUBDIR, ("slide_embedding.npy",)),
        "coords": scan_coords(root, cache_key),
    }


# ---------------------------------------------------------------------------
# official split analysis
# ---------------------------------------------------------------------------
def read_split(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def classify_semantics(n_folds: int) -> str:
    try:
        from src.wsi_pipeline.pathobench_eval import classify_fold_semantics

        return classify_fold_semantics([f"fold_{i}" for i in range(n_folds)])
    except ValueError:
        return "single_split" if n_folds == 1 else f"unrecognized_{n_folds}_columns"
    except Exception:  # noqa: BLE001
        return {5: "k_fold", 50: "monte_carlo", 1: "single_split"}.get(n_folds, f"unrecognized_{n_folds}_columns")


def analyze_split(header: list[str], rows: list[dict[str, str]], task_col: str, cfg_task_type: str | None) -> dict[str, Any]:
    fold_cols = sorted([c for c in header if c.startswith("fold_")], key=_fold_sort_key)
    is_surv = (cfg_task_type == "survival") or (f"{task_col}_event" in header and f"{task_col}_days" in header)
    ev_col, tm_col = f"{task_col}_event", f"{task_col}_days"
    out: dict[str, Any] = {"fold_cols": fold_cols, "n_folds": len(fold_cols), "is_survival": is_surv,
                           "rows": len(rows), "header": header}
    cases = [r["case_id"] for r in rows]
    slides = [r["slide_id"] for r in rows]
    out["unique_cases"], out["unique_slides"] = len(set(cases)), len(set(slides))
    pair_counts = Counter(zip(cases, slides))
    out["duplicate_rows"] = sum(c - 1 for c in pair_counts.values() if c > 1)
    slides_per_case: dict[str, set[str]] = defaultdict(set)
    cases_per_slide: dict[str, set[str]] = defaultdict(set)
    for c, s in zip(cases, slides):
        slides_per_case[c].add(s)
        cases_per_slide[s].add(c)
    out["cases_with_several_slides"] = sum(1 for v in slides_per_case.values() if len(v) > 1)
    out["max_slides_per_case"] = max((len(v) for v in slides_per_case.values()), default=0)
    out["slides_with_several_cases"] = sorted(s for s, v in cases_per_slide.items() if len(v) > 1)
    out["grouping_unit"] = ("case (%d cases own >1 slide, max %d; sample rows are slides)" % (
        out["cases_with_several_slides"], out["max_slides_per_case"]) if out["cases_with_several_slides"]
        else "case (1 slide per case; case == slide)" if out["unique_cases"] == out["unique_slides"] else "case")

    # labels
    def lab(r: dict[str, str]) -> str:
        return (r.get(ev_col, "") if is_surv else r.get(task_col, "")).strip()

    out["empty_labels"] = sum(1 for r in rows if not lab(r))
    case_labels: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if lab(r):
            case_labels[r["case_id"]].add(_norm(lab(r)))
    conflict = sorted(c for c, v in case_labels.items() if len(v) > 1)
    out["label_conflict_cases"] = conflict
    slide_labels: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if lab(r):
            slide_labels[r["slide_id"]].add(_norm(lab(r)))
    out["label_conflict_slides"] = sorted(s for s, v in slide_labels.items() if len(v) > 1)
    all_pairs = {(c, l) for c, ls in case_labels.items() for l in ls}
    out["class_counts_cases"] = dict(sorted(Counter(l for _, l in all_pairs).items(), key=lambda kv: kv[0]))
    out["class_counts_slides"] = dict(sorted(Counter(_norm(lab(r)) for r in rows if lab(r)).items()))
    classes = list(out["class_counts_cases"])
    out["n_classes"] = len(classes)
    out["task_type"] = "survival" if is_surv else ("binary" if len(classes) == 2 else "multiclass" if len(classes) > 2 else "single_class")

    # folds
    per_fold: list[dict[str, Any]] = []
    other_vals: Counter = Counter()
    test_count_per_row = [0] * len(rows)
    test_cases_union: set[str] = set()
    train_cases_union: set[str] = set()
    leak_folds = 0
    for fc in fold_cols:
        tr, te, ot = [], [], []
        for i, r in enumerate(rows):
            v = (r.get(fc) or "").strip().lower()
            if v == "train":
                tr.append(i)
            elif v == "test":
                te.append(i)
                test_count_per_row[i] += 1
            else:
                ot.append(i)
                other_vals[v] += 1
        tc, trc = {cases[i] for i in te}, {cases[i] for i in tr}
        test_cases_union |= tc
        train_cases_union |= trc
        leak = tc & trc
        leak_folds += bool(leak)
        per_fold.append({"fold": fc, "train": len(tr), "test": len(te), "other": len(ot), "train_cases": len(trc),
                         "test_cases": len(tc), "leak_cases": len(leak), "test_idx": te})
    out["n_train"] = [f["train"] for f in per_fold]
    out["n_test"] = [f["test"] for f in per_fold]
    out["n_val"] = [f["other"] for f in per_fold]
    out["fold_other_values"] = dict(other_vals)
    out["n_test_cases_per_fold"] = [f["test_cases"] for f in per_fold]
    out["n_folds_with_case_leakage"] = leak_folds
    out["max_leaking_cases_in_a_fold"] = max((f["leak_cases"] for f in per_fold), default=0)
    out["fold_semantics"] = classify_semantics(len(fold_cols)) if fold_cols else "no_fold_columns"
    out["fold_partition_ok"] = bool(fold_cols) and all(c == 1 for c in test_count_per_row) if out["fold_semantics"] == "k_fold" else None
    out["test_union_cases"] = len(test_cases_union)
    out["test_union_slides"] = len({slides[i] for f in per_fold for i in f["test_idx"]})
    out["cases_in_no_test_fold"] = len(set(cases) - test_cases_union)
    out["cases_in_no_train_fold"] = len(set(cases) - train_cases_union)

    # class / event counts on the test union
    if is_surv:
        ev = {(c, l) for c, ls in case_labels.items() for l in ls if c in test_cases_union}
        out["events_all"] = sum(1 for _, l in all_pairs if l in ("1", "1.0"))
        out["censored_all"] = sum(1 for _, l in all_pairs if l in ("0", "0.0"))
        out["events_test_union"] = sum(1 for _, l in ev if l in ("1", "1.0"))
        out["censored_test_union"] = sum(1 for _, l in ev if l in ("0", "0.0"))
        times = []
        for r in rows:
            try:
                times.append(float(r.get(tm_col, "")))
            except ValueError:
                pass
        out["time_unit"] = "days" if tm_col in header else ""
        out["time_range"] = f"{_fmt(min(times))}-{_fmt(max(times))}" if times else ""
        out["time_missing_rows"] = len(rows) - len(times)
        pf_ev = []
        for f in per_fold:
            cs = {(cases[i], _norm(r_ev)) for i in f["test_idx"] for r_ev in [lab(rows[i])] if r_ev}
            pf_ev.append(sum(1 for _, l in cs if l in ("1", "1.0")))
        out["events_per_fold_test"] = pf_ev
        out["minority_class"] = ""
    else:
        test_pairs = {(c, l) for c, l in all_pairs if c in test_cases_union}
        test_counts = Counter(l for _, l in test_pairs)
        out["class_counts_test_union"] = {k: test_counts.get(k, 0) for k in classes}
        if classes:
            minority = min(classes, key=lambda k: (out["class_counts_cases"][k], k))
            out["minority_class"] = minority
            out["minority_cases_all"] = out["class_counts_cases"][minority]
            out["minority_test_cases"] = min(test_counts.get(k, 0) for k in classes)
            out["minority_test_class"] = min(classes, key=lambda k: (test_counts.get(k, 0), k))
            pf_min = []
            for f in per_fold:
                cs = {(cases[i], _norm(lab(rows[i]))) for i in f["test_idx"] if lab(rows[i])}
                pf_min.append(sum(1 for _, l in cs if l == minority))
            out["minority_test_cases_per_fold"] = pf_min
    return out


def _norm(v: str) -> str:
    """Normalise numeric-looking labels ('1.0' -> '1') so class keys are stable; leave others untouched."""
    try:
        f = float(v)
        return str(int(f)) if f.is_integer() else v
    except ValueError:
        return v


def eligibility_preview(stats: dict[str, Any]) -> tuple[str, str]:
    if stats.get("is_survival"):
        ev = stats.get("events_test_union", 0)
        if ev < 20:
            return "excluded", f"events_test_union={ev}<20"
        if ev < 40:
            return "secondary_low_power", f"events_test_union={ev} in 20-39"
        return "primary", f"events_test_union={ev}>=40"
    if stats.get("n_classes", 0) < 2 or sum(1 for v in stats.get("class_counts_test_union", {}).values() if v > 0) < 2:
        return "excluded", "single_class_in_test_union"
    m = stats["minority_test_cases"]
    cls = stats.get("minority_test_class", "")
    if m < 10:
        return "excluded", f"minority_test_cases={m}<10 (class {cls})"
    if m < 20:
        return "secondary_low_power", f"minority_test_cases={m} in 10-19 (class {cls})"
    return "primary", f"minority_test_cases={m}>=20 (class {cls})"


# ---------------------------------------------------------------------------
# joins and readiness
# ---------------------------------------------------------------------------
def _cov(slides: Iterable[str], valid: set[str]) -> tuple[int, list[str]]:
    miss = sorted(s for s in set(slides) if s not in valid)
    return len(set(slides)) - len(miss), miss


def readiness(spec: dict[str, Any], raw: dict[str, Any], stats: dict[str, Any] | None, cov: dict[str, Any],
              has_caches: bool) -> tuple[str, str]:
    kind = spec["raw_kind"]
    if stats is None:
        return "BLOCKED_NO_OFFICIAL_SPLIT", "k=all.tsv missing"
    n_slides = stats["unique_slides"]
    n_with_raw = cov["n_with_raw"]
    if kind == "czi":
        return "BLOCKED_RAW_FORMAT_CZI_NO_READER", (
            f"raw is .czi ({raw.get('n_unique', 0)} files); no CZI reader/tessellation path in this repo (openslide/TRIDENT cannot open "
            f"CZI); {n_with_raw}/{n_slides} split slides map to raw files, no caches")
    if kind == "zip_tif":
        return "BLOCKED_RAW_ARCHIVE_NOT_EXTRACTED", (
            f"{raw.get('n_unique', 0)} tif live inside .zip archives ({n_with_raw}/{n_slides} split slides matched by name); "
            "extract + TRIDENT + caches needed")
    if kind == "zip_png":
        return "BLOCKED_RAW_ARCHIVE_NOT_EXTRACTED_PNG_NOT_WSI", (
            f"{n_with_raw}/{n_slides} split slides (the DHMC_#### rows) match .png names inside .zip archives (not extracted); the PNGs are "
            "flat images without pyramid/MPP metadata (not openslide-readable WSI); the other split rows are CPTAC C3L/C3N slides "
            "that are not in dhmc_ccrcc_v1 (they live in cptac_v1_ext as DICOM)")
    if kind == "dicom":
        if not raw["by_id"]:
            return "BLOCKED_DICOM_SLIDE_MAPPING_UNRESOLVED", (
                f"{len(raw.get('cases', []))} case dirs of DICOM; slide-level (ContainerIdentifier) mapping not probed "
                f"(run with --probe-dicom); no manifest/caches")
        if n_with_raw < n_slides:
            nv = len(cov.get("nonvolume_in_split", []))
            return "BLOCKED_MAPPING_INCOMPLETE", (
                f"{n_slides - n_with_raw}/{n_slides} split slides have no DICOM VOLUME series ({nv} of them are official rows whose "
                f"ContainerIdentifier resolves only to an OVERVIEW/LABEL/THUMBNAIL series, not a tissue slide); no manifest/caches")
    if kind == "tiff_partial" and n_with_raw < n_slides:
        return "BLOCKED_RAW_PARTIAL_DOWNLOAD", f"only {n_with_raw}/{n_slides} official slides present locally ({n_slides - n_with_raw} missing)"
    if n_with_raw < n_slides:
        return "BLOCKED_MAPPING_INCOMPLETE", f"{n_slides - n_with_raw}/{n_slides} split slides have no raw file"
    if cov.get("ambiguous_in_split"):
        return "BLOCKED_MAPPING_AMBIGUOUS", f"{len(cov['ambiguous_in_split'])} split slide ids match >1 distinct raw file"
    if cov.get("case_mismatch"):
        return "BLOCKED_MAPPING_CASE_MISMATCH", f"{cov['case_mismatch']} split rows whose case_id disagrees with the raw-side case"
    if not has_caches:
        return "BLOCKED_NO_CACHES_PREPROCESS_NEEDED", (
            "raw complete and mappable but no Full-CONCH/Full-TITAN/Tile-EAF cache dir for this dataset "
            "(run TRIDENT seg+coords, then cache tile / cache_wsi_teacher / export_wsi_eaf_embeddings)")
    m_full, m_eaf, m_wsi = cov["n_missing_full_titan"], cov["n_missing_eaf_tile"], cov["n_missing_eaf_wsi"]
    if m_full:
        return f"BLOCKED_FULL_TITAN_INCOMPLETE_{m_full}", f"{m_full}/{n_slides} split slides lack a valid Full-TITAN slide embedding: {cov['miss_full_titan'][:5]}"
    if m_eaf:
        return f"BLOCKED_EAF_TILE_INCOMPLETE_{m_eaf}", f"{m_eaf}/{n_slides} split slides lack a valid pruned src02_keep15 tile cache: {cov['miss_eaf_tile'][:5]}"
    if m_wsi == 0:
        return "READY_FULL_AND_EAF", ""
    return "READY_FULL_ONLY_EAF_GENERATABLE", (
        f"Full TITAN + pruned src02_keep15 tile cache complete; {m_wsi}/{n_slides} src01_keep15 slide embeddings still to export "
        "(scripts/features/export_wsi_eaf_embeddings.py)")


def join_slides(spec: dict[str, Any], raw: dict[str, Any], rows: list[dict[str, str]], patient_map: dict[str, str] | None,
                surgen_case_check: bool) -> dict[str, Any]:
    by_id = raw["by_id"]
    slides = sorted({r["slide_id"] for r in rows})
    with_raw = [s for s in slides if s in by_id]
    ambiguous = [s for s in with_raw if len(by_id[s]) > 1]
    case_mismatch = 0
    checked = 0
    for r in rows:
        exp = None
        if patient_map is not None and r["slide_id"] in patient_map:
            exp = patient_map[r["slide_id"]]  # mapping already carries the split's "c<patient>" convention
        elif surgen_case_check:
            m = re.search(r"_T(\d+)_", r["slide_id"])
            if m:
                exp = str(int(m.group(1)))
                got = str(int(r["case_id"])) if r["case_id"].isdigit() else r["case_id"]
                checked += 1
                case_mismatch += got != exp
                continue
        elif raw.get("case_of") and r["slide_id"] in raw["case_of"]:
            exp = raw["case_of"][r["slide_id"]]
        if exp is not None:
            checked += 1
            case_mismatch += exp != r["case_id"]
    raw_not_in_split = sorted(set(by_id) - set(slides))
    nonvol = sorted(s for s in slides if s in raw.get("nonvolume", {}))
    return {"nonvolume_in_split": nonvol, "n_with_raw": len(with_raw), "missing_raw": sorted(set(slides) - set(with_raw)), "ambiguous_in_split": ambiguous,
            "case_checked": checked, "case_mismatch": case_mismatch, "raw_not_in_split": raw_not_in_split}


# ---------------------------------------------------------------------------
# registry helpers
# ---------------------------------------------------------------------------
def match_registry_task(index: list[dict[str, Any]], family_key: str, task_dir: str) -> tuple[str, dict[str, Any] | None]:
    for t in index or []:
        src = t.get("split_source") or ""
        if f"/splits/{family_key}/{task_dir}/" in src:
            return t["task_id"], t
        if family_key in t.get("pathobench_keys", ()) and task_dir in t.get("columns", ()):
            return t["task_id"], t
    return "", None


def _surgen_label_conflicts(root: Path, spec: dict[str, Any], task_dir: str, rows: list[dict[str, str]]) -> list[str]:
    """Compare official split labels with the source SR386_labels.csv where the mapping is direct."""
    src = _read_csv(root / spec["labels_csv"]) if spec.get("labels_csv") else []
    if not src:
        return []
    col = {"died_within_5_years": "died_within_5_years", "mmr_loss_binary": "mmr_loss_binary"}.get(task_dir)
    by_case = {r["case_id"].lstrip("0"): r for r in src}
    out = []
    if col is None and task_dir == "braf_mutant_binary":
        def truth(r): return None if (r.get("braf_mutant_status") or "").strip() in ("", "NA") else "0" if r["braf_mutant_status"].strip().upper() == "WT" else "1"
    elif col:
        def truth(r): return (r.get(col) or "").strip() or None
    else:
        return []
    for r in rows:
        s = by_case.get(r["case_id"].lstrip("0"))
        t = truth(s) if s else None
        if t is not None and _norm(t) != _norm(r.get(task_dir, "")):
            out.append(r["case_id"])
    return out


def _dhmc_label_conflicts(root: Path, spec: dict[str, Any], rows: list[dict[str, str]]) -> list[str]:
    src = _read_csv(root / spec["labels_csv"]) if spec.get("labels_csv") else []
    if not src:
        return []
    mp = {"acinar": "0", "lepidic": "1", "micropapillary": "2", "papillary": "3", "solid": "4"}
    truth = {Path(r["File Name"]).stem: mp.get(r["Class"].strip().lower()) for r in src}
    return [r["slide_id"] for r in rows if truth.get(r["slide_id"]) not in (None, _norm(r.get("label", "")))]


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------
def _list_task_dirs(root: Path, family: str) -> list[str]:
    d = root / SPLITS_REL / family
    return sorted(p.name for p in d.iterdir() if p.is_dir() and (p / "k=all.tsv").is_file()) if d.is_dir() else []


def audit_pathobench_panel(root: Path, registry_index: list[dict[str, Any]] | None = None,
                           registry_datasets: dict[str, dict[str, Any]] | None = None,
                           probe_dicom: bool = False, max_dicom_series: int = 0) -> dict[str, Any]:
    root = Path(root)
    registry_index = registry_index or []
    registry_datasets = registry_datasets or {}
    raws: dict[str, dict[str, Any]] = {}
    caches: dict[str, dict[str, Any]] = {}
    patient_maps: dict[str, dict[str, str] | None] = {}
    discrepancies: list[str] = []

    def get_raw(key: str) -> dict[str, Any]:
        if key not in raws:
            spec = DATASET_SPECS[key]
            raw = scan_raw(root, spec, probe_dicom=probe_dicom, max_dicom_series=max_dicom_series)
            raw["n_unique"] = len(raw["by_id"])
            raws[key] = raw
            caches[key] = scan_dataset_caches(root, spec["cache_key"])
            pm = None
            if spec.get("patient_meta") and (root / spec["patient_meta"]).is_file():
                try:
                    from src.wsi_pipeline.bracs_metadata import load_bracs_patient_mapping

                    pm = load_bracs_patient_mapping(root / spec["patient_meta"])
                except Exception as exc:  # noqa: BLE001
                    discrepancies.append(f"{key}: patient metadata unreadable: {exc}")
            patient_maps[key] = pm
        return raws[key]

    rows_out: list[dict[str, Any]] = []
    union_slides: dict[str, set[str]] = defaultdict(set)
    per_task_details: dict[str, Any] = {}

    def audit_task(scope: str, key: str, task_dir: str, family: str, exp_type: str) -> dict[str, Any]:
        spec = DATASET_SPECS[key]
        raw = get_raw(key)
        cache = caches[key]
        has_caches = bool(spec["cache_key"]) and any(cache[k]["exists"] for k in ("full_tile", "eaf_tile", "full_titan"))
        task_id, rtask = match_registry_task(registry_index, spec["split_family"], task_dir)
        split_path = root / SPLITS_REL / spec["split_family"] / task_dir / "k=all.tsv"
        row: dict[str, Any] = {f: "" for f in CSV_FIELDS}
        row.update(scope=scope, dataset=key, split_family=spec["split_family"], task=task_dir, registry_task_id=task_id,
                   family=family, raw_format=spec["raw_fmt"])
        notes: list[str] = []
        if not task_id:
            notes.append("task not registered in configs/registry/tasks.toml")
        if not split_path.is_file():
            row.update(task_type=exp_type, readiness="BLOCKED_NO_OFFICIAL_SPLIT", blocker=f"missing {split_path}",
                       eligibility_preview="excluded", eligibility_reason="no_split")
            row["notes"] = "; ".join(notes + ["task dir name does not exist on disk"])
            return row
        header, srows = read_split(split_path)
        cfg = parse_config(split_path.parent / "config.yaml")
        task_col = str(cfg.get("task_col") or task_dir)
        st = analyze_split(header, srows, task_col, str(cfg.get("task_type") or ""))
        if st["is_survival"] and not any(c.endswith("_event") for c in header):
            notes.append("survival event column missing")
        if scope != "not_in_scope":
            union_slides[key] |= {r["slide_id"] for r in srows}
        j = join_slides(spec, raw, srows, patient_maps.get(key), key == "surgen_sr386")
        slides = sorted({r["slide_id"] for r in srows})
        cov: dict[str, Any] = dict(j)
        for name, ck in (("full_titan", "full_titan"), ("full_tile", "full_tile"), ("eaf_tile", "eaf_tile"), ("eaf_wsi", "eaf_wsi")):
            n, miss = _cov(slides, cache[ck]["valid"])
            cov[f"n_missing_{name}"], cov[f"miss_{name}"], cov[f"n_have_{name}"] = len(miss), miss, n
        ready, blocker = readiness(spec, raw, st, cov, has_caches)
        elig, why = eligibility_preview(st)

        # label conflicts against source metadata
        src_conf: list[str] = []
        if key == "surgen_sr386":
            src_conf = _surgen_label_conflicts(root, spec, task_dir, srows)
        elif key == "dhmc_luad":
            src_conf = _dhmc_label_conflicts(root, spec, srows)
        if src_conf:
            notes.append(f"{len(src_conf)} split labels disagree with source metadata csv: {src_conf[:5]}")
        if key == "dhmc_ccrcc":
            by_src: dict[str, Counter] = defaultdict(Counter)
            for r in srows:
                by_src["DHMC" if r["slide_id"].startswith("DHMC") else "CPTAC"][r[task_col]] += 1
            notes.append(f"split mixes cohorts, label counts by source (rows): { {k: dict(v) for k, v in by_src.items()} } -> subtype is confounded with cohort")
        if st["is_survival"] and st.get("censored_all", 1) == 0:
            notes.append(f"WARNING no censored samples: all {st.get('events_all')} cases are events (event-only cohort; survival "
                         "metric is selection-biased / a Cox model has no censoring information); frozen rule still counts it as primary")
        if j["nonvolume_in_split"]:
            notes.append(f"{len(j['nonvolume_in_split'])} split slides resolve only to non-tissue DICOM series (OVERVIEW/LABEL/THUMBNAIL): {j['nonvolume_in_split'][:5]}")
        if st["label_conflict_cases"]:
            notes.append(f"{len(st['label_conflict_cases'])} cases carry >1 distinct label (kept, counted once per label): {st['label_conflict_cases'][:5]}")
        if st["label_conflict_slides"]:
            notes.append(f"{len(st['label_conflict_slides'])} slides carry >1 label")
        if st["slides_with_several_cases"]:
            notes.append(f"slides with several cases: {st['slides_with_several_cases'][:5]}")
        if st["duplicate_rows"]:
            notes.append(f"{st['duplicate_rows']} duplicate (case,slide) rows")
        if st["n_folds_with_case_leakage"]:
            notes.append(f"official folds are NOT case-disjoint: {st['n_folds_with_case_leakage']}/{st['n_folds']} folds have cases in both train and test (max {st['max_leaking_cases_in_a_fold']} cases)")
        if st["fold_other_values"]:
            notes.append(f"fold cells other than train/test: {st['fold_other_values']}")
        if st["fold_partition_ok"] is False:
            notes.append("k_fold columns are not a test partition (some sample is test 0 or >1 times)")
        if j["case_checked"]:
            notes.append(f"raw-side case id cross-check: {j['case_checked'] - j['case_mismatch']}/{j['case_checked']} rows agree")
        if raw["notes"]:
            notes.extend(raw["notes"])
        if exp_type and st["task_type"] != exp_type and scope == "frozen_tranche":
            notes.append(f"observed task_type={st['task_type']} != expected {exp_type}")
        if rtask:
            rt = str(rtask.get("task_type", ""))
            obs = st["task_type"]
            if obs == "binary" and rt != "binary_classification" or obs == "multiclass" and rt != "multiclass_classification" \
                    or obs == "survival" and rt != "survival":
                discrepancies.append(f"{task_id}: registry task_type={rt} but disk split is {obs} ({dict(list(st['class_counts_cases'].items())[:8])})")
            if rtask.get("split_source") and not (root / rtask["split_source"]).is_file():
                discrepancies.append(f"{task_id}: registry split_source does not exist: {rtask['split_source']}")
            if not rtask.get("split_source"):
                discrepancies.append(f"{task_id}: registry has no split_source; disk has {split_path.relative_to(root)}")

        n_slides = st["unique_slides"]
        cf, ce = cache["full_titan"], cache["eaf_tile"]
        row.update(
            task_type=st["task_type"],
            raw_available=f"{raw['n_unique']} {spec['raw_fmt']} ({raw['total_files']} files)" if raw["n_unique"] or raw["total_files"] else f"0 {spec['raw_fmt']}",
            mapped_slides=(f"slides {j['n_with_raw']}/{n_slides}; cases {st['unique_cases']} ; ambiguous={len(j['ambiguous_in_split'])}; "
                           f"case_check_mismatch={j['case_mismatch']}/{j['case_checked']}"),
            split_samples=f"rows={st['rows']}; cases={st['unique_cases']}; slides={n_slides}",
            overlap=f"rows_mapped_to_raw={sum(1 for r in srows if r['slide_id'] in raw['by_id'])}; rows_missing_raw={sum(1 for r in srows if r['slide_id'] not in raw['by_id'])}; "
                    f"slides_with_several_rows={sum(1 for c in Counter(r['slide_id'] for r in srows).values() if c > 1)}",
            cache_full=(f"titan {cov['n_have_full_titan']}/{n_slides}; tile {cov['n_have_full_tile']}/{n_slides}" if spec["cache_key"] else "no cache dir for this dataset"),
            cache_eaf=(f"tile_src02_keep15 {cov['n_have_eaf_tile']}/{n_slides}; wsi_src01_keep15 {cov['n_have_eaf_wsi']}/{n_slides}" if spec["cache_key"] else "no cache dir for this dataset"),
            n_train=_fmt(statistics.median(st["n_train"])) if st["n_train"] else "", n_train_min=_fmt(min(st["n_train"])) if st["n_train"] else "", n_train_max=_fmt(max(st["n_train"])) if st["n_train"] else "",
            n_val=_fmt(statistics.median(st["n_val"])) if st["n_val"] else "", n_val_min=_fmt(min(st["n_val"])) if st["n_val"] else "", n_val_max=_fmt(max(st["n_val"])) if st["n_val"] else "",
            n_test=_fmt(statistics.median(st["n_test"])) if st["n_test"] else "", n_test_min=_fmt(min(st["n_test"])) if st["n_test"] else "", n_test_max=_fmt(max(st["n_test"])) if st["n_test"] else "",
            n_test_union_cases=st["test_union_cases"], n_cases_in_no_test_fold=st["cases_in_no_test_fold"],
            n_folds=st["n_folds"], fold_semantics=st["fold_semantics"], fold_partition_ok=st["fold_partition_ok"],
            n_folds_with_case_leakage=st["n_folds_with_case_leakage"], grouping_unit=st["grouping_unit"],
            split_rows=st["rows"], split_unique_cases=st["unique_cases"], split_unique_slides=n_slides,
            n_split_slides_with_raw=j["n_with_raw"], n_split_slides_missing_raw=len(j["missing_raw"]),
            n_raw_not_in_split=len(j["raw_not_in_split"]), n_ambiguous_raw_ids=len(j["ambiguous_in_split"]),
            n_missing_full_titan=cov["n_missing_full_titan"] if spec["cache_key"] else n_slides,
            n_missing_full_tile=cov["n_missing_full_tile"] if spec["cache_key"] else n_slides,
            n_missing_eaf_tile=cov["n_missing_eaf_tile"] if spec["cache_key"] else n_slides,
            n_missing_eaf_wsi=cov["n_missing_eaf_wsi"] if spec["cache_key"] else n_slides,
            cases_with_several_slides=st["cases_with_several_slides"], slides_with_several_cases=len(st["slides_with_several_cases"]),
            duplicate_rows=st["duplicate_rows"], label_conflict_cases=len(st["label_conflict_cases"]) + len(src_conf), empty_labels=st["empty_labels"],
            readiness=ready, blocker=blocker, eligibility_preview=elig, eligibility_reason=why,
        )
        if st["is_survival"]:
            row.update(events=st["events_all"], censored=st["censored_all"], events_test_union=st["events_test_union"],
                       time_unit=st["time_unit"], time_range=st["time_range"],
                       class_counts_cases=json.dumps({"event": st["events_all"], "censored": st["censored_all"]}))
        else:
            row.update(class_counts_cases=json.dumps(st["class_counts_cases"]), minority_class=st.get("minority_class", ""),
                       minority_cases_all=st.get("minority_cases_all", ""), minority_test_cases=st.get("minority_test_cases", ""),
                       minority_test_cases_per_fold_min_med_max=_mmm_str(st.get("minority_test_cases_per_fold", [])))
        if scope == "candidate_extension":
            row["candidate_extension"] = "candidate_extension"
            reason = EXTENSION_REASONS.get(key, "")
            row["candidate_extension_reason"] = reason + ("" if ready.startswith("READY") else f"; NOT benchmarkable now: {ready}")
        row["notes"] = "; ".join(notes)
        per_task_details[f"{key}/{task_dir}"] = {
            "stats": {k: v for k, v in st.items() if k not in ("header",)},
            "missing_raw_slides": j["missing_raw"][:100], "raw_not_in_split": j["raw_not_in_split"][:100],
            "ambiguous": j["ambiguous_in_split"][:50],
            "missing_full_titan": cov["miss_full_titan"][:100], "missing_eaf_tile": cov["miss_eaf_tile"][:100],
            "missing_full_tile": cov["miss_full_tile"][:100], "missing_eaf_wsi_count": cov["n_missing_eaf_wsi"],
            "src_label_conflicts": src_conf[:50], "label_conflict_cases": st["label_conflict_cases"][:50],
        }
        return row

    # frozen tranche
    for key, fam_key, task_dir, family, exp in FROZEN_TASKS:
        rows_out.append(audit_task("frozen_tranche", key, task_dir, family, exp))
    # valentino others -> not in scope
    for t in VALENTINO_OTHER_TASKS:
        r = audit_task("not_in_scope", "valentino", t, "", "")
        r["notes"] = ("outside frozen tranche; " + r["notes"]).strip("; ")
        rows_out.append(r)
    # extension candidates: every task dir found on disk
    for key in EXTENSION_DATASETS:
        for t in _list_task_dirs(root, DATASET_SPECS[key]["split_family"]):
            rows_out.append(audit_task("candidate_extension", key, t, "", ""))
    # non-PathoBench / non-CRC-outcomes not-in-scope rows (raw counts only)
    for name, (rel, exts) in NOT_IN_SCOPE_NON_PATHOBENCH.items():
        base = root / rel
        cnt = Counter(p.suffix.lower() for p in base.rglob("*") if p.is_file() and p.suffix.lower() in exts) if base.is_dir() else Counter()
        row = {f: "" for f in CSV_FIELDS}
        row.update(scope="not_in_scope", dataset=name, task="(no PathoBench split)", raw_available=", ".join(f"{v} {k[1:]}" for k, v in sorted(cnt.items())) or "0",
                   readiness="NOT_IN_SCOPE", blocker="non-PathoBench dataset; no official split", notes="listed only")
        rows_out.append(row)
    vb = root / DS_REL / "valentino_v1/wsi"
    cz = Counter(p.parent.name for p in vb.rglob("*.czi")) if vb.is_dir() else Counter()
    row = {f: "" for f in CSV_FIELDS}
    row.update(scope="not_in_scope", dataset="valentino_braf_missoni", task="BRAF/MISSONI subsets (.czi)", raw_available=", ".join(f"{v} czi in {k}/" for k, v in sorted(cz.items())) or "0",
               raw_format="czi", readiness="NOT_IN_SCOPE", blocker="raw .czi (no CZI reader); outside frozen tranche", notes="listed only; braf_* crc_outcomes tasks audited in their own rows")
    rows_out.append(row)

    # dataset-level table
    datasets_out = []
    for key, raw in raws.items():
        spec = DATASET_SPECS[key]
        c = caches[key]
        u = union_slides.get(key, set())
        slides_cache = {"full_conch_tile": c["full_tile"]["valid"], "eaf_tile_pruned": c["eaf_tile"]["valid"],
                        "full_titan": c["full_titan"]["valid"], "eaf_wsi_src01": c["eaf_wsi"]["valid"]}
        miss = {k: sorted(u - v) for k, v in slides_cache.items()}
        ck = spec["cache_key"]
        rel = f"{DS_REL}/{ck}" if ck else ""
        manifest_err = sorted(set(c["full_titan"]["manifest_errors"]) | set(c["eaf_tile"]["manifest_errors"]) | set(c["full_tile"]["manifest_errors"]))
        datasets_out.append({
            "dataset": key, "cache_key": ck or "", "raw_kind": spec["raw_kind"], "raw_format": spec["raw_fmt"],
            "raw_unique_slides": raw["n_unique"], "raw_files_total": raw["total_files"], "split_slides_union": len(u),
            "coords_slides": len(c["coords"]), "full_conch_tile_valid": len(c["full_tile"]["valid"]),
            "eaf_tile_pruned_valid": len(c["eaf_tile"]["valid"]), "full_titan_valid": len(c["full_titan"]["valid"]),
            "eaf_wsi_src01_valid": len(c["eaf_wsi"]["valid"]),
            "eaf_tile_pruned_invalid_present": len(c["eaf_tile"]["invalid"]), "full_titan_invalid_present": len(c["full_titan"]["invalid"]),
            "manifest_error_slides": ";".join(manifest_err),
            "missing_full_conch_tile": len(miss["full_conch_tile"]), "missing_eaf_tile_pruned": len(miss["eaf_tile_pruned"]),
            "missing_full_titan": len(miss["full_titan"]), "missing_eaf_wsi_src01": len(miss["eaf_wsi_src01"]),
            "build_full_conch_tile": _cmd_tile(key, ck, pruned=False) if ck else "",
            "build_eaf_tile_pruned": _cmd_tile(key, ck, pruned=True) if ck else "",
            "build_full_titan": (f"python scripts/features/cache_wsi_teacher.py --tile-cache-dir $EAF_WSI_ROOT/caches/tile_eaf/{ck}/conch_v15 "
                                 f"--output-dir $EAF_WSI_ROOT/caches/wsi_eaf/{ck}/titan --model titan --storage-dtype float16 --patch-size-level0 512") if ck else "",
            "build_eaf_wsi_src01": (f"python scripts/features/export_wsi_eaf_embeddings.py --dataset-key {ck} --variant eaf_final --cohorts '' --device cuda:0") if ck else "",
        })
        disk_fmt = spec["raw_fmt"].split("-")[0]
        reg = registry_datasets.get(spec["registry_id"])
        if reg:
            if reg.get("raw_format") and reg["raw_format"] != disk_fmt and not (reg["raw_format"] == "archive_zip" and "zip" in spec["raw_fmt"]):
                discrepancies.append(f"dataset {spec['registry_id']}: registry raw_format={reg['raw_format']} but disk shows {spec['raw_fmt']}")
            if reg.get("availability") == "available" and not raw["n_unique"]:
                discrepancies.append(f"dataset {spec['registry_id']}: registry says available but no raw slides found")
        if ck and not c["full_titan"]["exists"] and reg and reg.get("availability") == "available":
            discrepancies.append(f"dataset {spec['registry_id']}: no Full-TITAN cache on disk")
    return {"root": str(root), "tasks": rows_out, "datasets": datasets_out, "discrepancies": discrepancies,
            "details": per_task_details, "probe_dicom": probe_dicom}


def _cmd_tile(key: str, ck: str, pruned: bool) -> str:
    base = ("python scripts/eaf.py cache tile --data-root $EAF_WSI_ROOT --slides <slides.csv:slide_id,wsi_path,case_id> "
            "--coords-registry <coords_registry.csv:slide_id,path from TRIDENT 20x_512px_0px_overlap/patches> ")
    common = "--input-mag 20 --patch-size 512 --stride 512 --input-mpp 0.5 --storage-dtype float16 --dataset " + ck
    if pruned:
        return (base + f"--output-dir $EAF_WSI_ROOT/caches/tile_eaf/{ck}/{TILE_EAF_SUBDIR} --pruned-adapter-ckpt "
                "$EAF_WSI_ROOT/checkpoints/frozen/conch15_titan/tile_eaf/src02_keep15/best.pt --prune-layer 2 --keep-ratio 0.15 " + common)
    return base + f"--output-dir $EAF_WSI_ROOT/caches/tile_eaf/{ck}/{FULL_TILE_SUBDIR} --encoder conch_v15 --early-layer 2 " + common


def panel_manifest_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    frozen = [r for r in report["tasks"] if r["scope"] == "frozen_tranche"]
    for i, r in enumerate(frozen, 1):
        out.append({
            "order": i, "dataset": r["dataset"], "task": r["task"], "registry_task_id": r["registry_task_id"], "family": r["family"],
            "task_type": r["task_type"], "readiness": r["readiness"],
            "panel_status": "READY" if str(r["readiness"]).startswith("READY_") else "NOT_READY", "blocker": r["blocker"],
            "eligibility_preview": r["eligibility_preview"], "eligibility_reason": r["eligibility_reason"],
            "split_unique_cases": r["split_unique_cases"], "n_folds": r["n_folds"], "fold_semantics": r["fold_semantics"],
        })
    return out


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

"""PANDA readiness under the shared PathoBench readiness contract (CPU-only, metadata / file-listing only).

Builds on :mod:`src.wsi_pipeline.panda_audit` (never duplicated): this module adds the frozen missing/local
manifests, the disk-footprint estimator from real local per-slide sizes, and the contract rows. The PANDA row is
``blocked_data`` by design: the local subset (a contiguous alphabetical id block) is NOT a benchmark.
"""
from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from src.wsi_pipeline import panda_audit as pa

DATASET = "panda"
TASK = "isup_grade"
CACHE_KEY = "panda_v1"
COMPETITION = "prostate-cancer-grade-assessment"
RAW_REL = "datasets/downstream/wsi_level/panda_v1/wsi/train_images"
TRAIN_CSV_REL = "datasets/downstream/wsi_level/panda_v1/train.csv"
SPLIT_REL = "datasets/downstream/wsi_level/pathobench_v1/splits/panda/isup_grade/k=all.tsv"
PREVIOUS_AUDIT_JSON_REL = "results/audits/panda_readiness/panda_readiness_audit.json"
PREVIOUS_MISSING_REL = "results/audits/panda_readiness/panda_missing_manifest.csv"
AUDIT_REL = Path("results/audits/pathobench_readiness/panda")
MANIFEST_REL = Path("manifests/pathobench_readiness_v1/panda")
MISSING_MANIFEST = "panda_missing_manifest.csv"
LOCAL_MANIFEST = "panda_local_manifest.csv"

DOWNLOAD_SOURCE_NOT_RECORDED = (
    "source not recorded in repo; documented convention: Kaggle competition "
    f"{COMPETITION}, file train_images/<slide_id>.tiff")

MISSING_MANIFEST_COLUMNS = (
    "slide_id", "official_split_role", "isup_grade", "gleason_score", "data_provider", "expected_size_mb",
    "size_estimate_basis", "source_relative_path", "download_source", "sha256_expected",
)
LOCAL_MANIFEST_COLUMNS = (
    "slide_id", "in_official_split", "official_split_role", "isup_grade", "gleason_score", "data_provider",
    "file_size_bytes", "relative_path", "status", "sha256",
)
SIZE_BASIS = "ESTIMATE: mean local file size of the same ISUP class"

CHECKSUM_NAME_HINTS = ("sha256", "checksum", "md5")


def blocker_text(n_local: int, n_official: int, test_cov: float, min_test: int, n_missing: int, full_gb: float) -> str:
    return (f"local subset {n_local}/{n_official} slides ({100 * n_local / n_official:.1f}% of official; "
            f"test coverage {100 * test_cov:.1f}%; smallest local test class {min_test} cases; contiguous alphabetical id "
            f"block) — full official split ({n_missing} slides, ~{full_gb:.0f} GB) required")


# ------------------------------------------------------------------------------------------- local scan

def scan_local_images(img_dir: Path) -> dict[str, int]:
    """slide id -> file size in bytes for every .tiff/.tif image (masks excluded). Names+sizes only."""
    out: dict[str, int] = {}
    if img_dir.is_dir():
        for e in os.scandir(img_dir):
            if e.is_file() and e.name.lower().endswith((".tiff", ".tif")):
                stem = e.name.rsplit(".", 1)[0]
                if not stem.endswith("_mask"):
                    out[stem] = e.stat().st_size
    return out


# ------------------------------------------------------------------------------------ size estimators

def size_stats(rows: list[dict], sizes: dict[str, int]) -> dict[str, Any]:
    """Real per-slide sizes (bytes) of LOCAL official slides: mean/sd/n overall, per ISUP class, per provider, per both."""
    def agg(keyf):
        g: dict[Any, list[int]] = defaultdict(list)
        for r in rows:
            if r["in_local"]:
                g[keyf(r)].append(sizes[r["slide_id"]])
        return {k: {"n": len(v), "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
                for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))}
    overall = agg(lambda r: "all")["all"]
    return {"overall": overall, "by_isup": agg(lambda r: r["isup"]), "by_provider": agg(lambda r: r["provider"]),
            "by_provider_isup": agg(lambda r: (r["provider"], r["isup"]))}


def estimate_bytes(stats: dict, isup: int, provider: str, method: str = "class") -> float:
    """method: class (mean of the ISUP class; the manifest value), overall, provider, provider_class."""
    if method == "overall":
        return stats["overall"]["mean"]
    if method == "provider":
        return stats["by_provider"].get(provider, stats["overall"])["mean"]
    if method == "provider_class":
        return stats["by_provider_isup"].get((provider, isup), stats["by_isup"].get(isup, stats["overall"]))["mean"]
    return stats["by_isup"].get(isup, stats["overall"])["mean"]


ESTIMATORS = ("class", "overall", "provider", "provider_class")


def footprint(missing: list[dict], stats: dict) -> dict[str, Any]:
    """Total GB (1 GB = 1e9 bytes) of the missing slides per scope (test/train/all) and per estimator.

    ``central`` = class-specific means (the manifest value); ``min``/``max`` = extremes over the four estimators;
    ``ci95`` = normal 95% interval of the class-mean sum from the standard errors of the class means (sampling
    uncertainty of the local sample only, slides independent).
    """
    out: dict[str, Any] = {}
    for scope in ("test", "train", "all"):
        sub = [m for m in missing if scope == "all" or m["role"] == scope]
        est = {e: sum(estimate_bytes(stats, m["isup"], m["provider"], e) for m in sub) / 1e9 for e in ESTIMATORS}
        n_by_c: dict[int, int] = defaultdict(int)
        for m in sub:
            n_by_c[m["isup"]] += 1
        var = sum(n ** 2 * (stats["by_isup"][c]["sd"] ** 2 / stats["by_isup"][c]["n"]) for c, n in n_by_c.items()
                  if c in stats["by_isup"])
        se = float(np.sqrt(var)) / 1e9
        out[scope] = {"n_slides": len(sub), "estimators_gb": est, "central_gb": est["class"], "min_gb": min(est.values()),
                      "max_gb": max(est.values()), "ci95_gb": [est["class"] - 1.96 * se, est["class"] + 1.96 * se],
                      "se_gb": se}
    return out


# ------------------------------------------------------------------------------------------ checksums

def find_checksum_list(root: Path, max_depth: int = 4) -> Path | None:
    """Look for a PANDA checksum list under ``sources/**`` and the PANDA raw dir (bounded depth). Never invents one."""
    for base in (root / "sources", root / "datasets/downstream/wsi_level/panda_v1"):
        if not base.is_dir():
            continue
        b = len(base.parts)
        for dp, dns, fns in os.walk(base):
            if len(Path(dp).parts) - b >= max_depth:
                dns[:] = []
            for fn in sorted(fns):
                low = fn.lower()
                if "panda" in low + dp.lower() and any(h in low for h in CHECKSUM_NAME_HINTS) and low.endswith((".txt", ".csv", ".tsv", ".sha256", ".md5")):
                    return Path(dp) / fn
    return None


def load_checksums(path: Path) -> dict[str, str]:
    """slide_id -> sha256 from ``<sha256>  <id>[.tiff]`` or ``<id>,<sha256>`` lines (64-hex only)."""
    out: dict[str, str] = {}
    for line in Path(path).read_text().splitlines():
        parts = line.replace(",", " ").replace("\t", " ").split()
        if len(parts) < 2:
            continue
        for h, name in ((parts[0], parts[1]), (parts[1], parts[0])):
            if len(h) == 64 and all(c in "0123456789abcdefABCDEF" for c in h):
                out[name.split("/")[-1].rsplit(".", 1)[0] if name.lower().endswith((".tiff", ".tif")) else name] = h.lower()
                break
    return out


# ------------------------------------------------------------------------------------------ manifests

def source_relative_path(slide_id: str) -> str:
    return f"{RAW_REL}/{slide_id}.tiff"


def build_missing_rows(rows: list[dict], stats: dict, checksums: dict[str, str] | None = None) -> list[dict]:
    checksums = checksums or {}
    out = []
    for r in rows:
        if r["in_local"]:
            continue
        out.append({
            "slide_id": r["slide_id"], "official_split_role": r["role"], "isup_grade": r["isup"],
            "gleason_score": r["gleason"], "data_provider": r["provider"],
            "expected_size_mb": f"{estimate_bytes(stats, r['isup'], r['provider']) / 1e6:.3f}",
            "size_estimate_basis": SIZE_BASIS, "source_relative_path": source_relative_path(r["slide_id"]),
            "download_source": (f"kaggle:{COMPETITION}/train_images/{r['slide_id']}.tiff "
                                "[source not recorded in repo; Kaggle name is a documented convention]"),
            "sha256_expected": checksums.get(r["slide_id"], ""),
        })
    return out


def build_local_rows(rows: list[dict], sizes: dict[str, int], meta: dict[str, dict]) -> list[dict]:
    """1827 official local slides + the local tiffs outside the official split (flagged)."""
    out, off_ids = [], set()
    for r in rows:
        off_ids.add(r["slide_id"])
        if r["in_local"]:
            out.append({"slide_id": r["slide_id"], "in_official_split": "yes", "official_split_role": r["role"],
                        "isup_grade": r["isup"], "gleason_score": r["gleason"], "data_provider": r["provider"],
                        "file_size_bytes": sizes[r["slide_id"]], "relative_path": source_relative_path(r["slide_id"]),
                        "status": "present_official", "sha256": ""})
    for sid in sorted(set(sizes) - off_ids):
        m = meta.get(sid, {})
        out.append({"slide_id": sid, "in_official_split": "no", "official_split_role": "", "isup_grade": m.get("isup", ""),
                    "gleason_score": m.get("gleason", ""), "data_provider": m.get("provider", ""),
                    "file_size_bytes": sizes[sid], "relative_path": source_relative_path(sid),
                    "status": "present_outside_official_split", "sha256": ""})
    return out


def missing_as_estimator_rows(missing_manifest_rows: Iterable[dict]) -> list[dict]:
    return [{"slide_id": m["slide_id"], "role": m["official_split_role"], "isup": int(m["isup_grade"]),
             "provider": m["data_provider"]} for m in missing_manifest_rows]


# --------------------------------------------------------------------------------- contract rows

def missing_data_rows(missing: list[dict], stats: dict) -> list[dict]:
    """Aggregated per role x ISUP (item_type slide) plus one summary row; sizes = class-mean estimates (GB)."""
    out = []
    g: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for m in missing:
        g[(m["role"], m["isup"])].append(m)
    for (role, c) in sorted(g):
        sub = g[(role, c)]
        gb = sum(estimate_bytes(stats, x["isup"], x["provider"]) for x in sub) / 1e9
        out.append({"dataset": DATASET, "task": TASK, "item_type": "slide", "item_id": f"{role}|isup{c}|n={len(sub)}",
                    "reason": f"official {role} slides of ISUP {c} absent from local train_images (partial download)",
                    "action": f"download {len(sub)} slides (DATA action; see {MISSING_MANIFEST})",
                    "size_gb_estimate": round(gb, 3)})
    tot = sum(estimate_bytes(stats, m["isup"], m["provider"]) for m in missing) / 1e9
    out.append({"dataset": DATASET, "task": TASK, "item_type": "slide", "item_id": f"SUMMARY|n={len(missing)}",
                "reason": "all official slides absent from local train_images: " + ", ".join(
                        f"{r}={sum(1 for m in missing if m['role'] == r)}" for r in sorted({m['role'] for m in missing})),
                "action": "download test first, then train (scripts/data/download_panda_resumable.py --execute)",
                "size_gb_estimate": round(tot, 3)})
    return out


def next_command() -> str:
    return ("python scripts/data/download_panda_resumable.py --role test --execute && "
            "python scripts/data/download_panda_resumable.py --role train --execute"
            "  # DATA action (Kaggle network download, needs ~/.kaggle/kaggle.json), NOT a GPU action")


def gpu_commands() -> list[str]:
    """Post-data-completion GPU sequence, mirrored from scripts/runs/run_pathobench_core_precompute.sh / the SURGEN recipe
    (flags copied verbatim; nothing invented). Run ONLY after the download is complete and re-audited."""
    W = "$EAF_WSI_ROOT"
    run = f"{W}/logs/{CACHE_KEY}_precompute"
    wsi = f"{W}/{RAW_REL}"
    lst = f"{W}/manifests/{CACHE_KEY}/panda_custom_list_of_wsis.csv  # column 'wsi' = <slide_id>.tiff for the 9555 official slides"
    job = f"{W}/datasets/downstream/wsi_level/{CACHE_KEY}/artifacts/trident"
    seg = ("python scripts/features/wsi_preprocess.py --trident-repo $TRIDENT_REPO "
           f"--wsi-dir {wsi} --job-dir {job} --stages {{stage}} --custom-list-of-wsis <custom_list> --segmenter grandqc "
           "--mag 20 --patch-size 512 --overlap 0 --max-workers 16 --clear-dead-locks --dead-lock-max-age-hours 1")
    return [
        "export EAF_WSI_ROOT=<store root> PYTHONPATH=$PWD && conda activate eaf_env",
        f"# custom list: {lst}",
        seg.format(stage="seg"), seg.format(stage="coords"),
        f"python scripts/runs/_precompute_helpers.py build-slides --manifest <custom_list> --wsi-dir {wsi} --out {run}/slides.csv",
        f"python scripts/runs/_precompute_helpers.py build-coords-registry --job-dir {job} --slides {run}/slides.csv "
        f"--out {run}/coords_registry.csv --allow-missing ''",
        f"python scripts/eaf.py cache tile --data-root {W} --slides {run}/slides.csv --coords-registry {run}/coords_registry.csv "
        f"--output-dir {W}/caches/tile_eaf/{CACHE_KEY}/conch_v15 --encoder conch_v15 --early-layer 2 --input-mag 20 "
        f"--patch-size 512 --stride 512 --input-mpp 0.5 --storage-dtype float16 --dataset {CACHE_KEY} --num-workers 8",
        f"python scripts/eaf.py cache tile --data-root {W} --slides {run}/slides.csv --coords-registry {run}/coords_registry.csv "
        f"--output-dir {W}/caches/tile_eaf/{CACHE_KEY}/conch_v15__pruned_src02_keep15 "
        f"--pruned-adapter-ckpt {W}/checkpoints/frozen/conch15_titan/tile_eaf/src02_keep15/best.pt --prune-layer 2 --keep-ratio 0.15 "
        f"--input-mag 20 --patch-size 512 --stride 512 --input-mpp 0.5 --storage-dtype float16 --dataset {CACHE_KEY} --num-workers 8",
        f"python scripts/features/cache_wsi_teacher.py --tile-cache-dir {W}/caches/tile_eaf/{CACHE_KEY}/conch_v15 "
        f"--output-dir {W}/caches/wsi_eaf/{CACHE_KEY}/titan --model titan --storage-dtype float16 --patch-size-level0 512",
    ]


GPU_UNDETERMINED = (
    "GPU sequence (after data completion + re-audit + a NEW frozen manifest of the full split) mirrors "
    "scripts/runs/run_pathobench_core_precompute.sh; NOT determinable from the repo: segmenter for PANDA biopsies "
    "(grandqc used by the script for the BRACS/MUT-HET-RCC H&E cohorts; hest is its fallback), per-scanner mpp of the "
    "Radboud/Karolinska TIFFs (resolution tags not read here; 20x input mag assumed by the recipe), and "
    "--patch-size-level0 for TITAN")


def task_row(*, n_local: int, n_official: int, min_test_local: int, min_test_official: int, tier_local: str,
             tier_official: str, test_cov: float, n_missing: int, full_gb: float, test_gb: float,
             manifest_rel: str, checksum_note: str) -> dict:
    return {
        "dataset": DATASET, "task": TASK, "raw_available": "partial", "raw_format": "tiff", "mapped_cases": n_local,
        "split_cases": n_official, "coverage": round(n_local / n_official, 5),
        "mpp_status": "not verified (audit reads file names/sizes only; no TIFF decoding)",
        "manifest_path": manifest_rel, "cache_full_status": "absent", "cache_eaf_status": "absent",
        "blocker": blocker_text(n_local, n_official, test_cov, min_test_local, n_missing, full_gb),
        "readiness": "blocked_data", "next_command": next_command(), "disk_estimate_gb": round(full_gb, 1),
        "notes": (f"multiclass ISUP 0-5. Frozen eligibility rule (minority test class): full official split "
                  f"{min_test_official} -> {tier_official}; local subset {min_test_local} -> {tier_local}. State is blocked_data "
                  f"because data is missing (NOT because of the tier); the local subset must never be used as a benchmark "
                  f"(contiguous alphabetical id block, id-prefix permutation p=0.0001; exploratory criteria C1,C2,C5,C6 fail). "
                  f"Missing-data download footprint (estimate): test-only ~{test_gb:.1f} GB, full ~{full_gb:.1f} GB. "
                  f"{checksum_note} {GPU_UNDETERMINED}. GPU sequence: " + " ;; ".join(gpu_commands())),
    }

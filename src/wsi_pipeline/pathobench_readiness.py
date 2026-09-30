"""Shared contract for the PathoBench dataset/task readiness registry (CPU-only infrastructure).

Every per-dataset audit writes four CSVs with these exact columns (see the *_COLUMNS tuples) and validates
its rows with :func:`validate_task_row`; :func:`merge_readiness` builds the unified registry from them.

Allowed final states (no ambiguous states exist):
  ready                    raw + mapping + frozen manifest + Full and EAF caches complete (coverage >= MIN_COVERAGE)
  ready_for_gpu_extraction raw + mapping + frozen manifest validated on the CPU; only GPU/tile extraction (caches) is missing
  blocked_data             raw data missing/insufficient/unmappable/truncated: nothing can run until data is completed
  excluded_by_protocol     a frozen protocol rule excludes the task (e.g. minority class < 10); readiness is not pursued
"""
from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path

STATES = ("ready", "ready_for_gpu_extraction", "blocked_data", "excluded_by_protocol")
CACHE_STATUSES = ("complete", "partial", "absent", "not_applicable")
MIN_COVERAGE = 0.98

TASK_COLUMNS = (
    "dataset", "task", "raw_available", "raw_format", "mapped_cases", "split_cases", "coverage", "mpp_status",
    "manifest_path", "cache_full_status", "cache_eaf_status", "blocker", "readiness", "next_command",
    "disk_estimate_gb", "notes",
)
DATASET_COLUMNS = (
    "dataset", "raw_available", "raw_format", "n_raw_slides", "n_raw_slides_readable", "n_split_slides",
    "mapped_slides", "coverage", "mpp_status", "manifest_path", "manifest_sha256", "cache_full_status",
    "cache_eaf_status", "blocker", "readiness", "next_command", "disk_estimate_gb", "notes",
)
MISSING_COLUMNS = ("dataset", "task", "item_type", "item_id", "reason", "action", "size_gb_estimate")
MANIFEST_INDEX_COLUMNS = ("dataset", "manifest_path", "n_rows", "sha256", "columns", "frozen_utc", "split_sha256")


class ReadinessError(ValueError):
    pass


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def validate_task_row(row: dict) -> dict:
    """Raise ReadinessError on any inconsistent row; return the row with all columns present (empty string default)."""
    missing = [c for c in TASK_COLUMNS if c not in row]
    if missing:
        raise ReadinessError(f"{row.get('dataset')}/{row.get('task')}: missing columns {missing}")
    r = dict(row)
    tag = f"{r['dataset']}/{r['task']}"
    if r["readiness"] not in STATES:
        raise ReadinessError(f"{tag}: readiness {r['readiness']!r} not in {STATES}")
    for k in ("cache_full_status", "cache_eaf_status"):
        if r[k] not in CACHE_STATUSES:
            raise ReadinessError(f"{tag}: {k}={r[k]!r} not in {CACHE_STATUSES}")
    blocker = str(r["blocker"]).strip()
    cov = _f(r["coverage"])
    st = r["readiness"]
    if st == "ready":
        if r["cache_full_status"] != "complete" or r["cache_eaf_status"] != "complete":
            raise ReadinessError(f"{tag}: 'ready' requires complete Full and EAF caches")
        if blocker:
            raise ReadinessError(f"{tag}: 'ready' must have an empty blocker")
    if st == "ready_for_gpu_extraction":
        if blocker:
            raise ReadinessError(f"{tag}: 'ready_for_gpu_extraction' must have an empty blocker (a blocker means blocked_data)")
        if cov is None or cov < MIN_COVERAGE:
            raise ReadinessError(f"{tag}: 'ready_for_gpu_extraction' requires coverage >= {MIN_COVERAGE}, got {r['coverage']!r}")
        if not str(r["manifest_path"]).strip():
            raise ReadinessError(f"{tag}: 'ready_for_gpu_extraction' requires a frozen manifest_path")
        if not str(r["next_command"]).strip():
            raise ReadinessError(f"{tag}: 'ready_for_gpu_extraction' requires the exact next_command")
        if r["cache_full_status"] == "complete" and r["cache_eaf_status"] == "complete":
            raise ReadinessError(f"{tag}: caches complete -> should be 'ready'")
    if st in ("blocked_data", "excluded_by_protocol") and not blocker:
        raise ReadinessError(f"{tag}: '{st}' requires a non-empty blocker/reason")
    return {c: ("" if r[c] is None else r[c]) for c in TASK_COLUMNS}


def validate_dataset_row(row: dict) -> dict:
    missing = [c for c in DATASET_COLUMNS if c not in row]
    if missing:
        raise ReadinessError(f"{row.get('dataset')}: missing dataset columns {missing}")
    if row["readiness"] not in STATES:
        raise ReadinessError(f"{row['dataset']}: readiness {row['readiness']!r} not in {STATES}")
    return {c: ("" if row[c] is None else row[c]) for c in DATASET_COLUMNS}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _render(rows, columns) -> str:
    import io

    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(columns)
    for r in rows:
        w.writerow([r.get(c, "") for c in columns])
    return buf.getvalue()


def write_manifest(path, rows, columns, *, sort_key=("slide_id",)) -> str:
    """Deterministic canonical manifest: rows sorted by ``sort_key``, LF line endings, fixed columns.

    Never overwrites: if the file exists with identical content it is left as is (idempotent); different
    content raises. Returns the sha256 of the frozen file.
    """
    path = Path(path)
    ordered = sorted(rows, key=lambda r: tuple(str(r.get(k, "")) for k in sort_key))
    text = _render(ordered, columns)
    if path.exists():
        if path.read_text() == text:
            return sha256_file(path)
        raise ReadinessError(f"{path} exists with different content; manifests are frozen (write a new versioned file)")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", newline="") as fh:
        fh.write(text)
    return sha256_file(path)


def write_readiness_outputs(out_dir, dataset_rows, task_rows, missing_rows=(), manifest_index_rows=()) -> dict:
    """Write the four per-dataset CSVs into a fresh directory (files opened exclusively)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    drows = [validate_dataset_row(r) for r in dataset_rows]
    trows = [validate_task_row(r) for r in task_rows]
    paths = {}
    for name, rows, cols in (("pathobench_dataset_readiness.csv", drows, DATASET_COLUMNS),
                             ("pathobench_task_readiness.csv", trows, TASK_COLUMNS),
                             ("pathobench_missing_data.csv", list(missing_rows), MISSING_COLUMNS),
                             ("pathobench_manifest_index.csv", list(manifest_index_rows), MANIFEST_INDEX_COLUMNS)):
        p = out / name
        with open(p, "x", newline="") as fh:
            fh.write(_render(rows, cols))
        paths[name] = p
    return paths


def read_rows(path) -> list:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def merge_readiness(per_dataset_dirs, out_dir) -> dict:
    """Merge per-dataset outputs into the unified registry (validates every row again)."""
    ds, tk, ms, mi = [], [], [], []
    for d in sorted(Path(p) for p in per_dataset_dirs):
        ds += [validate_dataset_row(r) for r in read_rows(d / "pathobench_dataset_readiness.csv")]
        tk += [validate_task_row(r) for r in read_rows(d / "pathobench_task_readiness.csv")]
        ms += read_rows(d / "pathobench_missing_data.csv")
        mi += read_rows(d / "pathobench_manifest_index.csv")
    seen = set()
    for r in tk:
        k = (r["dataset"], r["task"])
        if k in seen:
            raise ReadinessError(f"duplicate task row {k}")
        seen.add(k)
    ds.sort(key=lambda r: r["dataset"])
    tk.sort(key=lambda r: (r["dataset"], r["task"]))
    return write_readiness_outputs(out_dir, ds, tk, ms, mi)

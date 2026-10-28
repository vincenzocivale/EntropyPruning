"""Unified PathoBench readiness registry: merge per-dataset audits, normalise paths, verify frozen manifests.

CPU-only. Reads the per-dataset outputs written with ``pathobench_readiness.write_readiness_outputs``,
rewrites any absolute store/TRIDENT path to ``$EAF_WSI_ROOT`` / ``$TRIDENT_REPO`` (so the registry can be
tracked in git), checks that every frozen manifest exists with the recorded sha256 and row count, and renders
the human-readable README from the same rows (so docs and registry cannot drift).
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

from src.wsi_pipeline import pathobench_readiness as pr

# surgen_v2 / valentino_ready_v2 supersede surgen / valentino_ready (geometry verdict + corrected next commands; manifests byte-identical)
DEFAULT_DIRS = ("surgen_v2", "dhmc_luad", "dhmc_ccrcc", "cptac_ext", "panda", "valentino_ready_v3")
_TRIDENT_RE = re.compile(r"/[^\s'\"]*?/TRIDENT(?=[\s'\"]|$)")


class RegistryError(ValueError):
    pass


def normalize_text(text, root) -> str:
    s = "" if text is None else str(text)
    r = str(root).rstrip("/")
    if r:
        s = s.replace(r, "$EAF_WSI_ROOT")
    return _TRIDENT_RE.sub("$TRIDENT_REPO", s)


def _norm_rows(rows, root):
    return [{k: normalize_text(v, root) for k, v in r.items()} for r in rows]


def count_rows(path: Path) -> int:
    with open(path, newline="") as fh:
        return max(sum(1 for _ in csv.reader(fh)) - 1, 0)


def verify_manifest_index(index_rows, root) -> list:
    """Return a list of problems (empty = every manifest exists, sha256 and n_rows match the index)."""
    problems = []
    for r in index_rows:
        p = Path(root) / r["manifest_path"]
        tag = f"{r['dataset']}:{r['manifest_path']}"
        if not p.is_file():
            problems.append(f"{tag}: missing file")
            continue
        if pr.sha256_file(p) != r["sha256"]:
            problems.append(f"{tag}: sha256 mismatch")
        if str(count_rows(p)) != str(r["n_rows"]):
            problems.append(f"{tag}: n_rows {count_rows(p)} != index {r['n_rows']}")
    return problems


def check_states(task_rows, dataset_rows) -> list:
    problems = []
    for r in task_rows:
        pr.validate_task_row(r)  # raises on any inconsistent row
    allowed = set(pr.STATES)
    for r in dataset_rows:
        if r["readiness"] not in allowed:
            problems.append(f"dataset {r['dataset']}: state {r['readiness']!r}")
    by_ds = {}
    for r in task_rows:
        by_ds.setdefault(r["dataset"], set()).add(r["readiness"])
    for r in dataset_rows:
        ts = by_ds.get(r["dataset"])
        if ts and r["readiness"] == "ready" and ts != {"ready"} and "ready" not in ts:
            problems.append(f"dataset {r['dataset']} is 'ready' but no task is ready")
    return problems


def load_dirs(base, names):
    ds, tk, ms, mi = [], [], [], []
    for n in names:
        d = Path(base) / n
        if not d.is_dir():
            raise RegistryError(f"missing per-dataset readiness dir: {d}")
        ds += pr.read_rows(d / "pathobench_dataset_readiness.csv")
        tk += pr.read_rows(d / "pathobench_task_readiness.csv")
        ms += pr.read_rows(d / "pathobench_missing_data.csv")
        mi += pr.read_rows(d / "pathobench_manifest_index.csv")
    return ds, tk, ms, mi


# cptac_ext_ready_v2 (2026-10-22, scripts/evaluation/update_cptac_ext_readiness.py) supersedes cptac_ov_mapping_v2 for cptac_ov (it carries the v2 rows);
# extracted_ready_v1 (2026-10-22, scripts/evaluation/update_extracted_readiness.py) marks SURGEN and Valentino-BRAF `ready` once their caches are complete
DEFAULT_OVERRIDES = ("cptac_ext_ready_v2", "extracted_ready_v1")


def _apply_overrides(base, overrides, ds, tk, ms, mi):
    """Rows of an override dir REPLACE rows with the same (dataset, task) / dataset / manifest path; every replacement
    is returned so it can be recorded (no silent supersession)."""
    replaced = []
    if not overrides:
        return ds, tk, ms, mi, replaced
    ods, otk, oms, omi = load_dirs(base, overrides)
    keys = {(r["dataset"], r["task"]) for r in otk}
    dkeys = {r["dataset"] for r in ods}
    for r in tk:
        if (r["dataset"], r["task"]) in keys:
            replaced.append({"dataset": r["dataset"], "task": r["task"], "was": r["readiness"]})
    tk = [r for r in tk if (r["dataset"], r["task"]) not in keys] + otk
    ds = [r for r in ds if r["dataset"] not in dkeys] + ods
    ms = [r for r in ms if not any(r.get("dataset") == d for d in dkeys)] + oms
    mi = [r for r in mi if r.get("dataset") not in dkeys] + omi
    return ds, tk, ms, mi, replaced


def build_unified(base, out_dir, root, names=DEFAULT_DIRS, overrides=DEFAULT_OVERRIDES) -> dict:
    ds, tk, ms, mi = load_dirs(base, names)
    ds, tk, ms, mi, replaced = _apply_overrides(base, overrides, ds, tk, ms, mi)
    ds, tk, ms = _norm_rows(ds, root), _norm_rows(tk, root), _norm_rows(ms, root)
    ds = [pr.validate_dataset_row(r) for r in ds]
    tk = [pr.validate_task_row(r) for r in tk]
    keys = Counter((r["dataset"], r["task"]) for r in tk)
    dups = [k for k, c in keys.items() if c > 1]
    if dups:
        raise RegistryError(f"duplicate task rows: {dups}")
    ds.sort(key=lambda r: r["dataset"])
    tk.sort(key=lambda r: (r["dataset"], r["task"]))
    problems = check_states(tk, ds) + verify_manifest_index(mi, root)
    paths = pr.write_readiness_outputs(out_dir, ds, tk, ms, mi)
    return dict(paths=paths, dataset_rows=ds, task_rows=tk, missing_rows=ms, manifest_rows=mi, problems=problems,
                superseded=replaced, overrides=list(overrides or ()),
                counts=dict(Counter(r["readiness"] for r in tk)),
                dataset_counts=dict(Counter(r["readiness"] for r in ds)))


def write_snapshot(path, task_rows) -> str:
    """Tracked, deterministic snapshot of the task-level registry (paths already normalised).

    Unlike data manifests (frozen, immutable) the registry snapshot is a living document versioned by git: the file is
    rewritten with byte-identical content for identical rows (sorted, LF) and its sha256 is returned.
    """
    rows = sorted(task_rows, key=lambda r: (str(r["dataset"]), str(r["task"])))
    path = Path(path)
    path.write_text(pr._render(rows, pr.TASK_COLUMNS))
    return pr.sha256_file(path)


def render_readme(dataset_rows, task_rows) -> str:
    out = ["# PathoBench readiness registry", "",
           "Generated by `scripts/evaluation/build_pathobench_readiness.py` from the per-dataset audits "
           "(`results/audits/pathobench_readiness/`); the task-level snapshot is `configs/registry/pathobench_readiness_v1.csv`. "
           "Do not edit by hand: `tests/test_pathobench_readiness_docs.py` regenerates this file and compares.", "",
           "Final states (no others exist):", "",
           "- `ready`: raw, mapping, frozen manifest and complete Full + EAF caches.",
           "- `ready_for_gpu_extraction`: raw, mapping and frozen manifest validated on CPU; only GPU extraction is missing.",
           "- `blocked_data`: data missing, truncated, unmappable or lacking a decoder; nothing can run until it is completed.",
           "- `excluded_by_protocol`: a frozen protocol rule excludes the task (thresholds unchanged).", "",
           "## Datasets", "", "| dataset | state | raw format | slides readable / raw | coverage | next command |", "|---|---|---|---|---|---|"]
    for r in dataset_rows:
        nc = str(r["next_command"]).replace("|", "\\|").replace("\n", " ")
        nc = (nc[:140] + "…") if len(nc) > 140 else nc
        out.append(f"| {r['dataset']} | `{r['readiness']}` | {r['raw_format']} | {r['n_raw_slides_readable']} / {r['n_raw_slides']} | {r['coverage']} | {nc} |")
    out += ["", "## Tasks", "", "| dataset | task | state | mapped / split | coverage | blocker |", "|---|---|---|---|---|---|"]
    for r in task_rows:
        b = str(r["blocker"]).replace("|", "\\|").replace("\n", " ")
        b = (b[:150] + "…") if len(b) > 150 else b
        out.append(f"| {r['dataset']} | {r['task']} | `{r['readiness']}` | {r['mapped_cases']} / {r['split_cases']} | {r['coverage']} | {b} |")
    cnt = Counter(r["readiness"] for r in task_rows)
    out += ["", "## Counts (tasks)", ""] + [f"- `{s}`: {cnt.get(s, 0)}" for s in pr.STATES]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- catalog <-> registry consistency
_BLOCK_RE = re.compile(r"<!-- readiness:begin dataset=(?P<ds>[\w\-]+) -->\n(?P<body>.*?)<!-- readiness:end -->", re.S)


def render_catalog_block(dataset, task_rows) -> str:
    rows = sorted((r for r in task_rows if r["dataset"] == dataset), key=lambda r: r["task"])
    if not rows:
        raise RegistryError(f"catalog references dataset {dataset!r} that has no task in the registry")
    states = sorted({r["readiness"] for r in rows})
    head = states[0] if len(states) == 1 else "mixed"
    items = ", ".join(f"{r['task']}=`{r['readiness']}`" for r in rows)
    return (f"- **readiness (registry v1, generated)**: `{head}` -- {items}. "
            f"Source of truth: `configs/registry/pathobench_readiness_v1.csv`.\n")


def sync_catalog_text(text, task_rows) -> str:
    """Replace the generated body of every readiness marker block; unknown datasets raise."""
    def _sub(m):
        return (f"<!-- readiness:begin dataset={m.group('ds')} -->\n" + render_catalog_block(m.group("ds"), task_rows)
                + "<!-- readiness:end -->")
    return _BLOCK_RE.sub(_sub, text)


def catalog_blocks(text) -> dict:
    return {m.group("ds"): m.group("body") for m in _BLOCK_RE.finditer(text)}

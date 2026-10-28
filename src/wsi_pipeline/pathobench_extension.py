"""Frozen PathoBench EXTENSION benchmark `pathobench_extension_v1`: Full vs EAF on OFFICIAL splits, other tasks.

Protocol = `pathobench_panel_v1` (src/wsi_pipeline/pathobench_panel.py, closed and never edited): official splits only,
strict linear probe, slides mean-pooled per case identically for Full and EAF, case-clustered paired bootstrap with one
shared draw, delta = EAF - Full, same eligibility thresholds, survival through `pathobench_survival.run_survival_task`.
Everything shared is IMPORTED from the panel module; only what is specific to the extension lives here:

* task GROUPS (`valentino_surv`, `surgen`, `valentino_braf`): one experiment runs one group;
* survival targets are the split's (event, days) columns, never the integer display bucket;
* SURGEN case ids are taken from the readiness manifest joined on slide_id (split ids lost leading zeros);
* zero censoring (all analysed cases are events) -> tier `secondary_exploratory`, status
  `survival_uncensored_selected_on_event`, never primary;
* a task whose Full or EAF cache covers < 98% of its labelled split slides is excluded (`representation_cache_incomplete`);
  the sample set is the slides present in BOTH caches; every other labelled/unlabelled split slide is written to
  `dropped_slides.csv` with a machine-readable reason;
* provenance records the tile geometry (`patch_size_level0_used`) of the EAF cache and the cache / manifest sha256.
"""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from src.wsi_pipeline import external_benchmark as eb
from src.wsi_pipeline import pathobench_panel as pp
from src.wsi_pipeline.pathobench_eval import STRICT_LINEAR_PROBE_LOGREG_KWARGS, STRICT_LINEAR_PROBE_PREPROCESSING

REPO_ROOT = pp.REPO_ROOT
DEFAULT_CONFIG = REPO_ROOT / "configs" / "registry" / "pathobench_extension.toml"
RESULT_SUBPATH = Path("results") / "wsi_evaluation" / "pathobench_extension"

ELIG_EXPLORATORY = "secondary_exploratory"
STATUS_UNCENSORED = "survival_uncensored_selected_on_event"
R_GROUP = "unknown_task_group"
R_UNMAPPED = "slide_not_in_readiness_manifest"
R_UNLABELLED = "unlabelled_split_row"
R_INVALID_TIME = "invalid_survival_time"
R_EXCLUDED_READINESS = "readiness_excluded_slide"

DROPPED_FIELDS = ("dataset", "task", "slide_id", "case_id", "in_full_cache", "in_eaf_cache", "reason", "detail", "task_status")
STATUS_FIELDS = ("group", "dataset", "task", "family", "task_type", "tier", "status", "readiness", "blocker", "n_dropped_invalid_time")


class ExtensionError(pp.PanelError):
    pass


# ------------------------------------------------------------------------------------------------ config


@dataclass(frozen=True)
class ExtensionConfig:
    panel: pp.PanelConfig
    groups: Mapping[str, tuple[str, ...]]
    status_uncensored: str
    tier_exploratory: str
    builder_eligibility_exploratory: str


def load_extension_config(path: Path | None = None) -> ExtensionConfig:
    cfg = pp.load_panel_config(Path(path or DEFAULT_CONFIG))
    raw = cfg.raw
    ext = raw.get("extension", {})
    ids = {t.task_id for t in cfg.tasks}
    groups = {g: tuple(v["tasks"]) for g, v in raw.get("groups", {}).items()}
    if not groups:
        raise ExtensionError("no [groups.*] declared")
    for g, tl in groups.items():
        bad = [t for t in tl if t not in ids]
        if bad:
            raise ExtensionError(f"group {g}: unknown task id(s) {bad}")
    ungrouped = ids - {t for tl in groups.values() for t in tl}
    if ungrouped:
        raise ExtensionError(f"task(s) in no group: {sorted(ungrouped)}")
    for t in cfg.tasks:
        if t.is_survival and (t.event_col == t.split_task or t.time_col == t.split_task):
            raise ExtensionError(f"{t.task_id}: survival target must be the (event, days) columns, not the display column {t.split_task!r}")
    return ExtensionConfig(cfg, groups, ext.get("status_uncensored", STATUS_UNCENSORED), ext.get("tier_exploratory", ELIG_EXPLORATORY),
                           ext.get("builder_eligibility_exploratory", pp.ELIG_SECONDARY))


def select_group_tasks(ec: ExtensionConfig, group: str, tasks: Sequence[str] | None = None) -> list[pp.PanelTask]:
    if group not in ec.groups:
        raise ExtensionError(f"{R_GROUP}: {group!r} (known: {sorted(ec.groups)})")
    members = [t for t in ec.panel.tasks if t.task_id in ec.groups[group]]
    if tasks:
        want = set(tasks)
        known = {t.task_id for t in members} | {t.split_task for t in members} | {t.registry_task_id for t in members}
        unknown = want - known
        if unknown:
            raise ExtensionError(f"task(s) {sorted(unknown)} not in group {group!r}")
        members = [t for t in members if {t.task_id, t.split_task, t.registry_task_id} & want]
    return members


# ------------------------------------------------------------------------------------------ manifests


def _sha_or_none(p: Path) -> str | None:
    try:
        return pp.file_sha256(Path(p)) if Path(p).is_file() else None
    except OSError:
        return None


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@dataclass
class ManifestInfo:
    path: str = ""
    sha256: str | None = None
    rows: dict[str, dict[str, str]] = field(default_factory=dict)      # slide_id -> manifest row
    excluded: dict[str, str] = field(default_factory=dict)             # slide_id -> excluded reason
    excluded_case: dict[str, str] = field(default_factory=dict)
    present: bool = False


def load_manifest(data_root: Path, ds: Mapping[str, str], task: str) -> ManifestInfo:
    mdir, pat = ds.get("manifest_dir", ""), ds.get("manifest_pattern", "")
    if not mdir or not pat:
        return ManifestInfo()
    path = Path(data_root) / mdir / pat.format(task=task)
    info = ManifestInfo(path=str(path), sha256=_sha_or_none(path))
    if not path.is_file():
        return info
    info.present = True
    info.rows = {r["slide_id"]: r for r in read_csv_rows(path)}
    ex = ds.get("excluded_slides_file", "")
    if ex and (Path(data_root) / mdir / ex).is_file():
        for r in read_csv_rows(Path(data_root) / mdir / ex):
            tasks_aff = {t for t in (r.get("tasks_affected") or "").split(";") if t}
            if not tasks_aff or task in tasks_aff:
                info.excluded[r["slide_id"]] = r.get("excluded_reason", "") or "excluded_in_readiness"
                info.excluded_case[r["slide_id"]] = r.get("case_id", "")
    return info


def _same_case(a: str, b: str) -> bool:
    try:
        return int(a) == int(b)
    except ValueError:
        return a == b


def apply_manifest_case_ids(split: pp.OfficialSplit, man: ManifestInfo) -> tuple[pp.OfficialSplit, np.ndarray]:
    """Join on slide_id (exact). Returns (split with the manifest case ids, mapped mask). A joined slide whose manifest
    case id is not numerically/textually equal to the split case id is an ambiguous mapping (PanelError)."""
    cids, mapped = [], np.zeros(split.n_rows, bool)
    for i, (sid, cid) in enumerate(zip(split.slide_ids, split.case_ids)):
        row = man.rows.get(sid)
        if row is None:
            cids.append(cid)
            continue
        mc = row.get("case_id", "")
        if not mc or not _same_case(cid, mc):
            raise pp.PanelError(f"{pp.R_AMBIG}: slide {sid!r} split case_id {cid!r} != manifest case_id {mc!r}")
        cids.append(mc)
        mapped[i] = True
    return dataclasses.replace(split, case_ids=tuple(cids)), mapped


# ------------------------------------------------------------------------------------------ planning


@dataclass
class ExtPlan(pp.TaskPlan):
    group: str = ""
    status: str = ""
    labelled: np.ndarray | None = None
    mapped: np.ndarray | None = None
    have_full: np.ndarray | None = None
    have_eaf: np.ndarray | None = None
    manifest: ManifestInfo = field(default_factory=ManifestInfo)
    dropped: list[dict] = field(default_factory=list)
    case_from_manifest: bool = False
    invalid: np.ndarray | None = None      # survival rows with non-finite / <= 0 time or non-binary event (excluded, counted)


def zero_censoring(tbl: pp.SampleTable) -> bool:
    """True iff the tested cases contain events and NO censored case."""
    c = pp.event_counts(tbl)
    return c["events"] > 0 and c["censored"] == 0


def classify_tier(cfg: pp.PanelConfig, ec: ExtensionConfig, task: pp.PanelTask, tbl: pp.SampleTable | None) -> tuple[str, str, dict, str, str]:
    """-> (tier, reason, counts, minority_or_events, status). Label counts only."""
    elig, reason, counts, mn = pp.eligibility(cfg, task, tbl)
    status = ""
    if task.is_survival and tbl is not None and tbl.n and elig != pp.ELIG_EXCLUDED and zero_censoring(tbl):
        return ec.tier_exploratory, "", counts, mn, ec.status_uncensored
    return elig, reason, counts, mn, status


def _dropped_rows(plan: ExtPlan) -> list[dict]:
    s, rows = plan.split, []
    paired = plan.have_full & plan.have_eaf & plan.labelled & plan.mapped
    for i in range(s.n_rows):
        if paired[i]:
            continue
        sid = s.slide_ids[i]
        if plan.invalid is not None and plan.invalid[i]:
            reason = R_INVALID_TIME
        elif not plan.labelled[i]:
            reason = R_UNLABELLED
        elif not plan.mapped[i]:
            reason = R_EXCLUDED_READINESS if sid in plan.manifest.excluded else R_UNMAPPED
        else:
            f, e = bool(plan.have_full[i]), bool(plan.have_eaf[i])
            reason = ("missing_full_and_eaf_cache" if not f and not e else "missing_full_cache" if not f else "missing_eaf_cache")
        detail = []
        if reason == R_INVALID_TIME:
            detail.append(f"time={s.time[i]} event={s.event[i]}")
        mrow = plan.manifest.rows.get(sid)
        if mrow and (mrow.get("problem") or "").strip():
            detail.append(mrow["problem"].strip())
        if sid in plan.manifest.excluded:
            detail.append(f"readiness_excluded: {plan.manifest.excluded[sid]}")
        rows.append({"dataset": plan.task.dataset, "task": plan.task.split_task, "slide_id": sid, "case_id": s.case_ids[i],
                     "in_full_cache": bool(plan.have_full[i]), "in_eaf_cache": bool(plan.have_eaf[i]), "reason": reason,
                     "detail": " | ".join(detail), "task_status": "excluded" if plan.blocker else "run"})
    return rows


def plan_ext_task(task: pp.PanelTask, ec: ExtensionConfig, data_root: Path, *, probe: Callable[[str, str, str], bool],
                  tasks_table: Mapping[str, Any] | None = None, group: str = "") -> ExtPlan:
    cfg = ec.panel
    splits_root = Path(data_root) / cfg.splits_subdir
    ds = cfg.datasets[task.dataset]
    split_path = splits_root / ds["split_dataset"] / task.split_task / "k=all.tsv"
    plan = ExtPlan(task=task, split_path=split_path, group=group)
    plan.case_from_manifest = bool(ds.get("case_id_from_manifest", False))
    if not split_path.is_file():
        plan.blocker, plan.detail, plan.task_type = pp.R_SPLIT_MISSING, str(split_path), task.expected_type
        return plan
    try:
        split = pp.load_official_split(split_path, task.split_task if not task.is_survival else "",
                                       event_col=task.event_col, time_col=task.time_col)
    except (pp.PanelError, ValueError, KeyError) as exc:
        plan.blocker = pp.R_FOLDVALUES if pp.R_FOLDVALUES in str(exc) else pp.R_SPLIT_UNREADABLE
        plan.detail, plan.task_type = str(exc), task.expected_type
        return plan
    plan.manifest = man = load_manifest(data_root, ds, task.split_task)
    mapped = np.ones(split.n_rows, bool)
    if plan.case_from_manifest:
        if not man.present:
            plan.split = split
            plan.blocker, plan.detail, plan.task_type = pp.R_SPLIT_UNREADABLE, f"readiness manifest missing: {man.path}", task.expected_type
            return plan
        try:
            split, mapped = apply_manifest_case_ids(split, man)
        except pp.PanelError as exc:
            plan.blocker, plan.detail, plan.task_type = pp.R_AMBIG, str(exc), task.expected_type
            return plan
        plan.notes.append("case_id taken from the readiness manifest joined on slide_id (split case_id lost leading zeros)")
    plan.split = split
    plan.notes.append(f"official split {split.semantics} with {len(split.fold_columns)} fold columns; no validation column -> hyperparameters fixed a priori")
    reg_block, reg_detail, plan.task_type_registry = pp.registry_check(
        task, split_path, splits_root, tasks_table if tasks_table is not None else pp._load_toml_table(pp.TASKS_TOML, "tasks"))
    if task.is_survival:
        rt = (tasks_table if tasks_table is not None else pp._load_toml_table(pp.TASKS_TOML, "tasks")).get(task.registry_task_id) or {}
        for key, col in (("survival_event_field", task.event_col), ("survival_time_field", task.time_col)):
            if rt.get(key) and rt[key] != col and not reg_block:
                reg_block, reg_detail = pp.R_REGISTRY, f"registry {key}={rt[key]!r} != configured column {col!r}"
    surv = task.is_survival
    labelled = np.array([(not math.isnan(split.event[i]) and not math.isnan(split.time[i])) if surv else split.labels[i] != ""
                         for i in range(split.n_rows)])
    have = {rep: np.array([bool(mapped[i]) and probe(rep, task.dataset, s) for i, s in enumerate(split.slide_ids)]) for rep in cfg.rep_names}
    rep_a, rep_b = cfg.rep_names
    plan.invalid = np.zeros(split.n_rows, bool)
    if surv:
        plan.invalid = np.array([not (math.isfinite(split.time[i]) and split.time[i] > 0 and split.event[i] in (0.0, 1.0)) for i in range(split.n_rows)])
        labelled = ~plan.invalid
        if plan.invalid.any():
            plan.notes.append(f"n_dropped_invalid_time={int(plan.invalid.sum())} (time non-finite or <= 0, or event not in {{0,1}}): removed before "
                              "event counts / eligibility, never imputed; official folds otherwise unchanged")
    plan.labelled, plan.mapped, plan.have_full, plan.have_eaf = labelled, mapped, have[rep_a], have[rep_b]
    n_lab = int(labelled.sum())
    paired = have[rep_a] & have[rep_b] & labelled
    plan.cov = {"n_split_slides": split.n_rows, "n_split_cases": len(set(split.case_ids)), "n_labeled": n_lab,
                "full_n": int((have[rep_a] & labelled).sum()), "eaf_n": int((have[rep_b] & labelled).sum()),
                "paired_n": int(paired.sum()), "full_frac": (have[rep_a] & labelled).sum() / max(n_lab, 1),
                "eaf_frac": (have[rep_b] & labelled).sum() / max(n_lab, 1)}
    cache_ok = min(plan.cov["full_frac"], plan.cov["eaf_frac"]) >= cfg.min_cache_coverage and n_lab > 0
    plan.eligibility_basis = "analysed_paired_slides" if cache_ok else "all_labelled_split_rows"
    plan.keep = paired if cache_ok else (labelled & mapped)
    try:
        plan.table = pp.build_sample_table(split, plan.keep, task.sample_unit, survival=surv)
    except pp.PanelError as exc:
        plan.blocker, plan.detail, plan.task_type = pp.R_AMBIG, str(exc), task.expected_type
        plan.dropped = _dropped_rows(plan)
        return plan
    plan.task_type = pp.task_type_of(plan.table, task)
    for fi in range(len(split.fold_columns)):
        ov = pp.case_overlap(plan.table, fi)
        if ov:
            raise pp.SplitAuditError(f"{task.task_id} {split.fold_columns[fi]}: {ov} case(s) in both train and test of an official split")
    plan.eligibility, elig_reason, plan.counts, plan.minority_or_events, plan.status = classify_tier(cfg, ec, task, plan.table)
    if plan.status:
        plan.notes.append(f"status={plan.status}: 0 censored cases among tested cases -> {plan.eligibility}, excluded from every primary macro")
    if reg_block:
        plan.blocker, plan.detail = reg_block, reg_detail
    elif not cache_ok:
        plan.blocker = pp.R_CACHE
        plan.detail = (f"coverage of labelled split slides: {rep_a}={plan.cov['full_n']}/{n_lab} ({plan.cov['full_frac']:.3f}), "
                       f"{rep_b}={plan.cov['eaf_n']}/{n_lab} ({plan.cov['eaf_frac']:.3f}); required >= {cfg.min_cache_coverage}; "
                       f"label tier on all labelled rows: {plan.eligibility} {json.dumps(plan.counts)}")
    elif plan.eligibility == pp.ELIG_EXCLUDED:
        plan.blocker, plan.detail = elig_reason, f"counts={json.dumps(plan.counts)} basis={plan.eligibility_basis}"
    plan.dropped = _dropped_rows(plan)
    return plan


def plan_group(ec: ExtensionConfig, tasks: Sequence[pp.PanelTask], group: str, data_root: Path, res: Callable[[str, str], Path], *,
               tasks_table: Mapping[str, Any] | None = None) -> list[ExtPlan]:
    tt = tasks_table if tasks_table is not None else pp._load_toml_table(pp.TASKS_TOML, "tasks")
    probe = pp.make_probe(res)
    return [plan_ext_task(t, ec, data_root, probe=probe, tasks_table=tt, group=group) for t in tasks]


def format_ext_plan(plan: ExtPlan, ec: ExtensionConfig) -> str:
    base = pp.format_plan(plan, ec.panel).split("\n")
    out = []
    for ln in base:
        out.append(ln)
        if ln.strip().startswith("eligibility="):
            out[-1] = f"   eligibility={plan.eligibility}" + (f" status={plan.status}" if plan.status else "")
    if plan.split is not None:
        reasons: dict[str, int] = {}
        for d in plan.dropped:
            reasons[d["reason"]] = reasons.get(d["reason"], 0) + 1
        out.insert(len(out) - 1, f"   dropped slides: {len(plan.dropped)} {json.dumps(reasons, sort_keys=True)}")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------ provenance


def read_geometry(eaf_dir: Path, slide_ids: Sequence[str], limit: int = 2000) -> dict[str, Any]:
    """`patch_size_level0_used` of the EAF cache: from export_provenance.json and from the per-slide metadata."""
    eaf_dir = Path(eaf_dir)
    exp = None
    try:
        exp = json.loads((eaf_dir / "export_provenance.json").read_text()).get("patch_size_level0_used")
    except (OSError, ValueError):
        pass
    vals: set = set()
    checked = missing = 0
    for sid in list(slide_ids)[:limit]:
        p = eaf_dir / f"{sid}.npyd" / "metadata.json"
        if not p.is_file():
            continue
        checked += 1
        try:
            v = json.loads(p.read_text()).get("patch_size_level0_used")
        except (OSError, ValueError):
            v = None
        if v is None:
            missing += 1
        else:
            vals.add(int(v))
    return {"export_provenance": exp, "slide_metadata_values": sorted(vals), "n_slides_checked": checked, "n_slides_without_field": missing,
            "patch_size_level0_used": (exp if exp is not None else (sorted(vals)[0] if len(vals) == 1 else None)),
            # per-slide geometry (2026-10-09): every slide records its own step, which may legitimately differ
            "consistent": bool(exp == "per_slide_lattice_step" or (len(vals) <= 1 and (exp is None or not vals or {int(exp)} == vals)))}


def cache_fingerprint(cache_dir: Path) -> dict[str, Any]:
    cache_dir = Path(cache_dir)
    return {"dir": str(cache_dir), "exists": cache_dir.is_dir(),
            "export_provenance_sha256": _sha_or_none(cache_dir / "export_provenance.json"),
            "manifest_csv_sha256": _sha_or_none(cache_dir / "manifest.csv"),
            "pairing_audit_sha256": _sha_or_none(cache_dir / "pairing_audit.json")}


def slide_set_sha256(slide_ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(slide_ids)).encode()).hexdigest()


# ------------------------------------------------------------------------------------------ execution


def run_group(ec: ExtensionConfig, plans: Sequence[ExtPlan], *, group: str, out_dir: Path, data_root: Path, res: Callable[[str, str], Path],
              n_bootstrap: int, seeds: Sequence[int], load_embedding: Callable[[Path, str], np.ndarray | None] = pp.load_slide_embedding,
              survival_runner: Callable | None = None, command: str = "", tasks_table: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """RUN_COMPLETE.json LAST and only on success; RUN_ABORTED.json on ANY BaseException, then re-raise."""
    try:
        return _run(ec, plans, group, out_dir, data_root, res, n_bootstrap, seeds, load_embedding, survival_runner, command, tasks_table)
    except BaseException as exc:  # incl. SystemExit / KeyboardInterrupt
        pp.write_abort(out_dir, exc)
        raise


def _run(ec, plans, group, out_dir, data_root, res, n_bootstrap, seeds, load_embedding, survival_runner, command, tasks_table):
    cfg = ec.panel
    t0 = time.time()
    metrics_check = pp.validate_metrics()
    out = pp.RunOutputs()
    rep_a, rep_b = cfg.rep_names
    tt = tasks_table if tasks_table is not None else pp._load_toml_table(pp.TASKS_TOML, "tasks")
    ds_toml = pp._load_toml_table(pp.DATASETS_TOML, "datasets")
    planned_ids = [p.task.task_id for p in plans]
    final: list[ExtPlan] = []
    dropped_all: list[dict] = []
    status_rows: list[dict] = []
    for plan in plans:
        t = plan.task
        emb = {rep_a: {}, rep_b: {}}
        if plan.ready and t.is_survival and survival_runner is None:
            plan.blocker, plan.detail = pp.R_SURV_MODULE, "src/wsi_pipeline/pathobench_survival.run_survival_task not importable"
        if plan.ready:
            for rep in (rep_a, rep_b):
                d = res(rep, t.dataset)
                for s in plan.split.slide_ids:
                    if pp.embedding_available(d, s):
                        e = load_embedding(d, s)
                        if e is not None:
                            emb[rep][s] = np.asarray(e, dtype=np.float32).reshape(-1)
            plan = plan_ext_task(t, ec, data_root, probe=lambda rep, ds, sid, _e=emb: sid in _e[rep], tasks_table=tt, group=group)
            if plan.ready and t.is_survival and survival_runner is None:
                plan.blocker, plan.detail = pp.R_SURV_MODULE, "src/wsi_pipeline/pathobench_survival.run_survival_task not importable"
        final.append(plan)
        raw = (Path(data_root) / ds_toml.get(t.dataset, {}).get("raw_path", "__none__")).exists() if ds_toml.get(t.dataset, {}).get("raw_path") else False
        out.audit_rows.append(pp.audit_row(plan, cfg, raw))
        out.manifest.append({"panel_id": cfg.panel_id, "dataset": t.dataset, "task": t.split_task, "family": t.family,
                             "task_type_expected": t.expected_type, "sample_unit": t.sample_unit, "split_path": str(plan.split_path),
                             "status": "run" if plan.ready else "excluded", "reason": plan.blocker})
        if not plan.ready:
            out.exclusions.append({"dataset": t.dataset, "task": t.split_task, "reason": plan.blocker, "detail": plan.detail})
            continue
        true_tier = plan.eligibility
        if plan.status:
            plan.eligibility = ec.builder_eligibility_exploratory     # builder-compatible value in the result tables
        n_tr, n_pd = len(out.task_results), len(out.paired)
        try:
            if t.is_survival:
                why = pp.run_survival_task_rows(plan, cfg, emb, out, runner=survival_runner, seeds=seeds, n_bootstrap=n_bootstrap)
            else:
                pp.run_classification_task(plan, cfg, emb, out, n_bootstrap=n_bootstrap)
                why = ""
        finally:
            plan.eligibility = true_tier
        if why:
            plan.blocker, plan.detail = why, "survival evaluator returned no usable result (see run_provenance task_provenance)"
            out.audit_rows[-1].update({"readiness": "excluded", "blocker": why})
            out.manifest[-1].update({"status": "excluded", "reason": why})
            out.exclusions.append({"dataset": t.dataset, "task": t.split_task, "reason": why, "detail": plan.detail})
            continue
        out.executed.append(t.task_id)
        print(f"  done {t.task_id} ({time.time() - t0:.0f}s)", flush=True)
    ran = [p for p in final if p.ready and p.task.task_id in out.executed]
    ran_ids = {p.task.task_id for p in ran}
    for p in final:
        ok = p.task.task_id in ran_ids
        dropped_all += [{**d, "task_status": "run" if ok else "excluded"} for d in p.dropped]
        status_rows.append({"group": group, "dataset": p.task.dataset, "task": p.task.split_task, "family": p.task.family,
                            "task_type": p.task_type, "tier": p.eligibility if ok else "excluded", "status": p.status,
                            "readiness": "ran" if ok else "excluded", "blocker": "" if ok else p.blocker,
                            "n_dropped_invalid_time": int(p.invalid.sum()) if p.invalid is not None else 0})
    if not ran:
        raise pp.PanelError("no task ran (all excluded at run time)")
    split_ok = all(r["official_split_used"] and r["no_random_split"] for r in out.split_audit)
    audit_ok = all(r["passed"] for r in out.split_audit) and out.patient_pairing_ok
    fam = pp.family_summary(out.paired, final)
    eb.write_csv(out_dir / "panel_manifest.csv", pp.MANIFEST_FIELDS, out.manifest)
    eb.write_csv(out_dir / "pathobench_audit.csv", pp.AUDIT_FIELDS, out.audit_rows)
    eb.write_csv(out_dir / "split_audit.csv", pp.SPLIT_AUDIT_FIELDS, out.split_audit)
    eb.write_csv(out_dir / "predictions.csv", pp.PREDICTION_FIELDS, out.predictions)
    eb.write_csv(out_dir / "task_results.csv", pp.TASK_RESULT_FIELDS, out.task_results)
    eb.write_csv(out_dir / "paired_deltas.csv", pp.PAIRED_DELTA_FIELDS, out.paired)
    eb.write_csv(out_dir / "family_summary.csv", pp.FAMILY_FIELDS, fam)
    eb.write_csv(out_dir / "exclusions.csv", pp.EXCLUSION_FIELDS, out.exclusions)
    eb.write_csv(out_dir / "dropped_slides.csv", DROPPED_FIELDS, dropped_all)
    eb.write_csv(out_dir / "extension_task_status.csv", STATUS_FIELDS, status_rows)
    if not audit_ok:
        bad = [r for r in out.split_audit if not r["passed"]]
        raise pp.SplitAuditError(f"split audit failed ({len(bad)} row(s)), e.g. {bad[0]['dataset']}/{bad[0]['task']} {bad[0]['fold']}")
    datasets = sorted({p.task.dataset for p in final})
    kept_slides = {d: sorted({s for p in ran if p.task.dataset == d for sl in p.table.slide_ids for s in sl}) for d in datasets}
    geometry = {d: read_geometry(res(rep_b, d), kept_slides[d]) for d in datasets}
    exploratory = [p.task.task_id for p in ran if p.status]
    deviations = [{"task": p.task.task_id, "reason": "non_positive_survival_time", "n_cases_dropped": int(p.invalid.sum()),
                   "case_ids": [p.split.case_ids[i] for i in np.flatnonzero(p.invalid)]}
                  for p in ran if p.invalid is not None and p.invalid.any()]
    prov = {
        "schema": "eaf.pathobench_extension_run.v1", "panel_id": cfg.panel_id, "group": group, "git_sha": eb.git_sha(), "command": command,
        "config_path": cfg.path, "config_sha256": cfg.config_sha256, "representation_a": rep_a, "representation_b": rep_b,
        "protocol_reference": "pathobench_panel_v1 (closed; code imported, not copied)",
        "planned_task_ids": planned_ids, "planned_task_ids_sha256": hashlib.sha256(json.dumps(planned_ids).encode()).hexdigest(),
        "n_bootstrap": n_bootstrap, "bootstrap_seed": cfg.bootstrap_seed, "classification_seed": cfg.classification_seed,
        "survival_seeds": list(seeds),
        "bootstrap": "case-clustered, ONE shared case draw per replicate for Full and EAF (repeated_cv_bootstrap.draw_patient_weights), "
                     "percentile 2.5/97.5, delta = EAF - Full, replicates that lose a class recorded invalid",
        "aggregation_primary": "k_fold: pooled out-of-fold score per case; monte_carlo: per-case mean probability over held-out folds",
        "probe": {"kwargs": STRICT_LINEAR_PROBE_LOGREG_KWARGS, "preprocessing": STRICT_LINEAR_PROBE_PREPROCESSING},
        "eligibility": {"classification": [cfg.cls_min_excluded_below, cfg.cls_min_primary], "survival": [cfg.surv_min_excluded_below, cfg.surv_min_primary]},
        "min_cache_coverage": cfg.min_cache_coverage,
        "split_sha256": {p.task.task_id: (p.split.sha256 if p.split else None) for p in final},
        "split_paths": {p.task.task_id: str(p.split_path) for p in final},
        "readiness_manifest_sha256": {p.task.task_id: p.manifest.sha256 for p in final},
        "readiness_manifest_paths": {p.task.task_id: p.manifest.path for p in final},
        "cache_roots": {rep: {d: str(res(rep, d)) for d in datasets} for rep in (rep_a, rep_b)},
        "cache_fingerprints": {rep: {d: cache_fingerprint(res(rep, d)) for d in datasets} for rep in (rep_a, rep_b)},
        "analysed_slide_set_sha256": {d: slide_set_sha256(kept_slides[d]) for d in datasets},
        "geometry_eaf_cache": geometry,
        "cache_coverage": {p.task.task_id: p.cov for p in final},
        "n_dropped_slides": {p.task.task_id: len(p.dropped) for p in final},
        "checkpoint_sha256": {rep: eb.checkpoint_hashes(cfg.rep_registry_id.get(rep) or None) for rep in (rep_a, rep_b)},
        "task_tiers": {p.task.task_id: {"tier": p.eligibility, "status": p.status} for p in final if p.task.task_id in ran_ids},
        "exploratory_tasks": exploratory, "official_split_deviations": deviations,
        "task_provenance": out.provenance_tasks, "metrics_self_check": metrics_check, "library_versions": pp._versions(),
        "panel_notes": ["tasks are not exchangeable: family_summary is descriptive only; secondary_exploratory tasks are in no macro",
                        f"exploratory tasks appear as eligibility={ec.builder_eligibility_exploratory} in paired_deltas.csv/task_results.csv "
                        "(builder-compatible); their real tier is in pathobench_audit.csv / extension_task_status.csv"],
        "n_tasks_run": len(ran), "n_tasks_excluded": len(final) - len(ran), "timing_s": round(time.time() - t0, 1),
        "utc": datetime.now(timezone.utc).isoformat()}
    (out_dir / "run_provenance.json").write_text(json.dumps(prov, indent=2, default=str))
    complete = {"status": "complete", "completed_utc": datetime.now(timezone.utc).isoformat(), "panel_id": cfg.panel_id, "group": group,
                "audit_ok": audit_ok, "patient_pairing_ok": out.patient_pairing_ok, "official_split_ok": split_ok,
                "metrics_validated": bool(metrics_check["validated"]), "n_tasks_run": len(ran), "n_tasks_excluded": len(final) - len(ran),
                "exploratory_tasks": exploratory, "official_split_deviations": deviations, "representation": rep_b, "baseline": rep_a, "seeds": list(seeds), "n_bootstrap": n_bootstrap}
    (out_dir / "RUN_COMPLETE.json").write_text(json.dumps(complete, indent=2))      # LAST
    return complete


def new_run_dir(out_base: Path, ec: ExtensionConfig, group: str, timestamp: str | None = None) -> Path:
    ts = timestamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return eb.new_run_dir(Path(out_base), f"{ec.panel.panel_id}/{group}", f"full_vs_{ec.panel.representation}", ts)


def default_out_base(data_root: Path) -> Path:
    return Path(data_root) / RESULT_SUBPATH

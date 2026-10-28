#!/usr/bin/env python
"""FINAL_SUMMARY.md of the CPTAC extended (cptac_v1_ext) run: caches per arm (every skip + reason), tasks run/excluded, per-task primary metric of
Full / EAF / EAGLE-original (k25,k100,k400) / EAGLE+Virchow2-Tile-EAF (k25,k100,k400), paired deltas + CIs, paths. CPU only, read-only
(except the summary file and, optionally, a frontier regeneration). Nothing is invented: a missing run/cell is printed as `n/a`.

    python scripts/evaluation/summarize_cptac_ext.py --log-dir $EAF_WSI_ROOT/logs/wsi_baselines_v1/cptac_ext_<ts> [--frontier]

Runs are the COMPLETE evaluator runs under results/wsi_evaluation/pathobench_extension/pathobench_extension_v1/cptac_ext/ (RUN_COMPLETE.json);
the representation of a run is read from run_provenance.json `cache_roots` (EAF slot overridden with a `bl__*` dir, else the default EAF cache).
The primary metric per task is the evaluator's primary-tier metric (auroc binary, macro_auroc_ovr multiclass, uno_c survival).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.evaluation.audit_cptac_ext_caches import audit  # noqa: E402

PRIMARY = ("auroc", "macro_auroc_ovr", "uno_c")
COLS = [("full", "Full"), ("src01_keep15", "EAF")] + [(f"bl__eagle__k{k}_virchow2__none__meanpool", f"EAGLE-orig k{k}") for k in (25, 100, 400)] \
    + [(f"bl__eagle__k{k}_virchow2eaf__tile__meanpool", f"EAGLE+V2EAF k{k}") for k in (25, 100, 400)]


def rows(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def run_representation(run: Path) -> str:
    """'src01_keep15' for the default Full-vs-EAF run, else the bl__* id found in cache_roots[eaf slot]."""
    prov = json.loads((run / "run_provenance.json").read_text())
    eaf_slot = prov["representation_b"]
    leaves = list((prov.get("cache_roots", {}).get(eaf_slot) or {}).values())
    names = {Path(p).name for p in leaves}
    return names.pop() if len(names) == 1 else "mixed:" + ",".join(sorted(names))


def num(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def fmt(v, d=3):
    return "n/a" if v is None else f"{v:.{d}f}"


def collect_runs(base: Path) -> dict[str, Path]:
    """representation id -> LATEST complete run that scored it (run dirs start with a UTC timestamp)."""
    out: dict[str, Path] = {}
    if not base.is_dir():
        return out
    for run in sorted(p for p in base.iterdir() if (p / "RUN_COMPLETE.json").is_file() and (p / "task_results.csv").is_file()):
        out[run_representation(run)] = run
    return out


def primary_metric(task_rows: list[dict]) -> str | None:
    have = {r["metric"] for r in task_rows if r.get("metric_tier") == "primary"}
    return next((m for m in PRIMARY if m in have), None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log-dir", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("EAF_WSI_ROOT", "")))
    ap.add_argument("--eval-base", type=Path, default=None, help="override the evaluator group dir (tests)")
    ap.add_argument("--frontier", action="store_true", help="try to regenerate the frontier (only published when it picks the group up cleanly)")
    a = ap.parse_args(argv)
    root = a.root
    man = root / "manifests/cptac_v1_ext"
    base = a.eval_base or root / "results/wsi_evaluation/pathobench_extension/pathobench_extension_v1/cptac_ext"
    L: list[str] = [f"# CPTAC extended (cptac_v1_ext) -- final summary", "", f"Generated {time.strftime('%FT%TZ', time.gmtime())} by `scripts/evaluation/summarize_cptac_ext.py`.", ""]

    # 1. pipeline facts
    sp, gs = json.loads((man / "stage_provenance.json").read_text()), json.loads((man / "geometry_summary.json").read_text())
    L += ["## 1. Slides, geometry", "",
          f"- Expected slides (union of the official split slides of the 6 cohorts): {sp['n_expected']}; staged + verified {sp['n_ok']}; skipped {sp['n_skipped']}.",
          f"- Tiles (TRIDENT, GrandQC, 20x / 512 px): {gs['n_tiles_total']}; TITAN `patch_size_lv0` per slide: {gs['titan_patch_size_lv0_values']}.",
          f"- Dropped damaged coarse levels (level 0 never): {json.dumps({k: [d['level'] for d in v] for k, v in sp.get('dropped_levels', {}).items()})}.",
          f"- YBR_ICT colour fix applied to {sp.get('ybr_fix_slides')} slides.", "",
          "| cohort | slides | tiles | min tiles | max tiles |", "|---|---|---|---|---|"]
    L += [f"| {c} | {v['slides']} | {v['tiles']} | {v['min_tiles']} | {v['max_tiles']} |" for c, v in gs["by_cohort"].items()]

    # 2. caches
    res = audit(root)
    (man / "cache_completeness.json").write_text(json.dumps(res, indent=1))
    L += ["", "## 2. Caches per arm (expected vs present; every missing slide listed with the producer's reason)", "",
          "| arm | present / expected | missing |", "|---|---|---|"]
    L += [f"| {n} | {r['present']} / {r['expected']} | {r['n_missing']} |" for n, r in res.items()]
    skips = [(n, s, why) for n, r in res.items() for s, why in r["missing"].items()]
    if skips and len(skips) <= 400:
        L += ["", "Missing slides:", ""] + [f"- `{n}` `{s}`: {why}" for n, s, why in skips]
    elif skips:
        L += ["", f"{len(skips)} missing (arm, slide) pairs: see `{man / 'cache_completeness.json'}`."]
    arm_logs = sorted(a.log_dir.glob("gpu_*.log"))
    L += ["", f"GPU job logs: {', '.join(str(p) for p in arm_logs) or 'none'}."]

    # 3. runs / tasks
    runs = collect_runs(base)
    L += ["", "## 3. Evaluator runs (complete runs of group `cptac_ext`)", ""]
    L += [f"- `{rep}`: `{run}`" for rep, run in sorted(runs.items())] or ["- none"]
    default = runs.get("src01_keep15")
    status = rows(default / "extension_task_status.csv") if default else []
    L += ["", "### Tasks run vs excluded (default Full-vs-EAF run)", "", "| dataset | task | tier | status | blocker |", "|---|---|---|---|---|"]
    L += [f"| {r['dataset']} | {r['task']} | {r['tier']} | {r['readiness']} | {r['blocker'] or '-'} |" for r in status] or ["| n/a | n/a | n/a | no default run | |"]
    if default:
        ex = rows(default / "exclusions.csv")
        dr = rows(default / "dropped_slides.csv")
        reasons: dict = {}
        for r in dr:
            reasons[(r["task"], r["reason"])] = reasons.get((r["task"], r["reason"]), 0) + 1
        L += ["", f"Exclusions: {json.dumps(ex) if ex else 'none'}.", f"Dropped slides (task, reason) -> count: {json.dumps({f'{k[0]}|{k[1]}': v for k, v in reasons.items()})}."]

    # 4. per-task primary metric
    tasks: dict = {}
    for rep, run in runs.items():
        tr = rows(run / "task_results.csv")
        for (ds, task) in {(r["dataset"], r["task"]) for r in tr}:
            sel = [r for r in tr if r["dataset"] == ds and r["task"] == task]
            m = primary_metric(sel)
            if m is None:
                continue
            t = tasks.setdefault((ds, task), {"metric": m, "tier": sel[0]["eligibility"], "vals": {}, "n_cases": {}})
            for r in sel:
                if r["metric"] != m:
                    continue
                label = "full" if r["representation"] == "full" else rep
                v = num(r.get("mean_over_folds")) if num(r.get("mean_over_folds")) is not None else num(r.get("value_pooled"))
                if label == "full":   # Full of the default run (the baseline runs score Full on their own paired slide set: recorded below)
                    t["vals"].setdefault("full" if rep == "src01_keep15" else f"full@{rep}", v)
                else:
                    t["vals"][label] = v
                t["n_cases"][label if label != "full" else f"full@{rep}"] = r.get("n_test_cases")
    L += ["", "## 4. Primary metric per task (mean over folds/seeds as reported by the evaluator)", "",
          "| dataset | task | metric | tier | " + " | ".join(c[1] for c in COLS) + " |", "|---|---|---|---|" + "---|" * len(COLS)]
    for (ds, task), t in sorted(tasks.items()):
        L.append(f"| {ds} | {task} | {t['metric']} | {t['tier']} | " + " | ".join(fmt(t["vals"].get(k)) for k, _ in COLS) + " |")

    # 5. paired deltas
    L += ["", "## 5. Paired deltas (representation in the EAF slot minus Full of the SAME run) with 95% case-clustered bootstrap CI", "",
          "| dataset | task | metric | " + " | ".join(c[1] for c in COLS[1:]) + " |", "|---|---|---|" + "---|" * (len(COLS) - 1)]
    pd = {rep: rows(run / "paired_deltas.csv") for rep, run in runs.items()}
    for (ds, task), t in sorted(tasks.items()):
        cells = []
        for key, _ in COLS[1:]:
            r = next((x for x in pd.get(key, []) if x["dataset"] == ds and x["task"] == task and x["metric"] == t["metric"]), None)
            cells.append("n/a" if r is None else f"{float(r['delta']):+.3f} [{float(r['ci_low']):+.3f}, {float(r['ci_high']):+.3f}]")
        L.append(f"| {ds} | {task} | {t['metric']} | " + " | ".join(cells) + " |")
    L += ["", "n_test_cases may differ between runs when an arm's cache misses slides (the evaluator pairs on the slides both caches cover; coverage < 98% excludes the task).", ""]

    # 6. frontier
    frontier_msg = "not requested"
    if a.frontier:
        tmp = a.log_dir / "frontier_try"
        proc = subprocess.run([sys.executable, str(REPO / "scripts/evaluation/make_baseline_frontier.py"), "--out-dir", str(tmp)],
                              capture_output=True, text=True, env={**os.environ, "EAF_WSI_ROOT": str(root)})
        (a.log_dir / "frontier.log").write_text(proc.stdout + proc.stderr)
        try:
            new = rows(tmp / "frontier.csv")
            mine = {r["representation"] for r in new if r["benchmark"] == "pathobench_extension_v1/cptac_ext"}
            want = {"full__none__titan", "full__tile_wsi__titan"} | {c[0] for c in COLS[2:]}
            ok_rows = [r for r in new if r["benchmark"] == "pathobench_extension_v1/cptac_ext" and r["metric_mean"] not in ("", None)]
            cur_p = root / "results/wsi_baselines_v1/frontier/frontier.csv"
            cur = {(r["benchmark"], r["representation"]): r["metric_mean"] for r in rows(cur_p)} if cur_p.is_file() else {}
            others_same = all(cur.get((r["benchmark"], r["representation"])) == r["metric_mean"] for r in new
                              if r["benchmark"] != "pathobench_extension_v1/cptac_ext" and (r["benchmark"], r["representation"]) in cur) \
                and all(k in {(r["benchmark"], r["representation"]) for r in new} for k in cur)
            clean = proc.returncode == 0 and len(ok_rows) >= 2 and len(mine & want) >= 1 and others_same
            if clean:
                subprocess.run([sys.executable, str(REPO / "scripts/evaluation/make_baseline_frontier.py")], check=True,
                               env={**os.environ, "EAF_WSI_ROOT": str(root)}, capture_output=True)
                frontier_msg = f"regenerated ({len(ok_rows)} cptac_ext rows: {sorted(mine)}); other benchmarks unchanged"
            else:
                frontier_msg = (f"NOT regenerated (rc={proc.returncode}, cptac_ext rows with metric={len(ok_rows)}, representations {sorted(mine)}, "
                                f"other benchmarks unchanged={others_same}); candidate in {tmp}, log {a.log_dir / 'frontier.log'}")
        except Exception as exc:  # noqa: BLE001
            frontier_msg = f"NOT regenerated: {type(exc).__name__}: {exc}"
    L += ["## 6. Frontier", "", f"- {frontier_msg}", "", "## 7. Paths", "",
          f"- logs: `{a.log_dir}`", f"- manifests: `{man}`", f"- staged slides: `{root / 'datasets/downstream/wsi_level/cptac_v1_ext/wsi_stage'}`",
          f"- TRIDENT job dir: `{root / 'datasets/downstream/wsi_level/cptac_v1_ext/artifacts/trident'}`",
          f"- tile caches: `{root / 'caches/tile_eaf/cptac_v1_ext'}`", f"- slide caches: `{root / 'caches/wsi_eaf/cptac_v1_ext'}`",
          f"- evaluator runs: `{base}`", "",
          "Readiness registry refresh after the extraction (not automatic): `update_cptac_ext_readiness.py --name cptac_ext_ready_v2`, point "
          "`DEFAULT_OVERRIDES` at it, `build_pathobench_readiness.py --dirs surgen_v2 dhmc_luad dhmc_ccrcc cptac_ext panda valentino_ready_v3`.", ""]
    (a.log_dir / "FINAL_SUMMARY.md").write_text("\n".join(L))
    print(f"wrote {a.log_dir / 'FINAL_SUMMARY.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

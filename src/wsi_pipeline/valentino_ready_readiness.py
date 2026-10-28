"""VALENTINO (crc_outcomes) + already-ready datasets (BRACS, MUT-HET-RCC, UCLA-lung) readiness verification.

CPU-only, metadata-only. Nothing here opens a slide pixel, imports torch, runs inference/training or writes into a
cache, split or result directory. Everything is driven by a store ``root`` so tests run against a synthetic store in
``tmp_path``; :func:`build_all` is the only function that writes, and only into the two NEW directories it is given
(``out_audit`` for the four contract CSVs + RUN_COMPLETE.json, ``out_manifest`` for the frozen manifests).

Decision rules (all from the frozen panel / readiness contract, none invented here)
  * classification task with minority class < 10 unique cases        -> excluded_by_protocol
  * survival task with < 20 events                                    -> excluded_by_protocol (20-39 secondary, >= 40 primary)
  * Full and EAF embedding caches both cover >= MIN_COVERAGE of the split -> ready (only if every verification passes)
  * Full (and pruned tile) cache cover >= MIN_COVERAGE, EAF embeddings absent -> ready_for_gpu_extraction
  * anything else (raw missing / unmappable / coverage < MIN_COVERAGE / failed verification) -> blocked_data
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path

from src.wsi_pipeline.pathobench_readiness import (
    DATASET_COLUMNS, MIN_COVERAGE, ReadinessError, sha256_file, validate_task_row, write_manifest,
    write_readiness_outputs)

SPLITS_REL = "datasets/downstream/wsi_level/pathobench_v1/splits"
PANEL_RUN_REL = "results/wsi_evaluation/pathobench_panel/pathobench_panel_v1/20260930T082408Z__full_vs_eaf_keep15"
PANEL_ID = "pathobench_panel_v1"
AUDIT_REL = "results/audits/pathobench_readiness/valentino_ready"
MANIFEST_REL = "manifests/pathobench_readiness_v1/valentino_ready"
MIN_MINORITY_EXCLUDED_BELOW = 10
MIN_MINORITY_PRIMARY = 20
MIN_EVENTS_EXCLUDED_BELOW = 20
MIN_EVENTS_PRIMARY = 40
VALENTINO_NEXT_COMMAND = ("python scripts/features/export_wsi_eaf_embeddings.py --dataset-key valentino_v1 "
                          "--variant eaf_final --cohorts '' --device cuda:0   # TITAN patch_size_lv0 = per-slide lattice step (2026-10-09), "
                          "the same value the rebuilt Full TITAN cache records per slide")
DEFAULT_BYTES_PER_TILE = 3112.5   # measured on bracs_v1 (see surgen_readiness); labelled estimate only
TITAN_BYTES_PER_TILE = 717.0
CZI_MAGIC = b"ZISRAWFILE"

# Task B: datasets whose Full + EAF caches already exist and were used in the frozen panel run.
READY_DATASETS = {
    "bracs": dict(cache_key="bracs_v1", split_dir="bracs", raw_rel="datasets/downstream/wsi_level/bracs_v1/histoimage.na.icar.cnr.it/BRACS_WSI",
                  ext=".svs", fmt="svs", tasks=("slidelevel_coarse", "slidelevel_fine")),
    "mut_het_rcc": dict(cache_key="mut_het_rcc_v1", split_dir="mut-het-rcc", raw_rel="datasets/downstream/wsi_level/mut_het_rcc_v1/wsi",
                        ext=".svs", fmt="svs", tasks=("BAP1_mutation", "PBRM1_mutation", "SETD2_mutation")),
    "ucla_lung": dict(cache_key="ucla_lung_v1", split_dir="ucla_lung", raw_rel="datasets/downstream/wsi_level/ucla_lung_v1/wsi",
                      ext=".ndpi", fmt="ndpi", tasks=("progression_regression",)),
}
VALENTINO = dict(cache_key="valentino_v1", split_dir="crc_outcomes", raw_rel="datasets/downstream/wsi_level/valentino_v1/wsi/VALENTINO",
                 ext=".tif", fmt="tif")
# (task dir, kind, label columns) -- registry ids in configs/registry/tasks.toml (pathobench_valentino_*)
VALENTINO_TASKS = {
    "valentino_msi": ("classification", "valentino_msi"),
    "valentino_molecular_subtype": ("classification", "valentino_molecular_subtype"),
    "OS_VALENTINO": ("survival", "OS_VALENTINO"),
    "PFS_VALENTINO": ("survival", "PFS_VALENTINO"),
}
BRAF_DATASET = "valentino_braf_missoni"
BRAF_CACHE_KEY = "valentino_braf_v1"   # NOT existing on disk; the key a future extraction would use
BRAF_TASKS = ("braf_grading", "braf_mmr", "braf_tils", "braf_synapto", "braf_lymphovas_invasion")
BRAF_RAW_REL = "datasets/downstream/wsi_level/valentino_v1/wsi"
BRAF_SUBDIRS = ("BRAF", "MISSONI")

MANIFEST_COLUMNS = ("slide_id", "case_id", "raw_path", "format", "n_tiles", "full_cache_path", "eaf_cache_path",
                    "in_splits", "n_tiles_eaf", "problem")
CZI_MANIFEST_COLUMNS = ("slide_id", "case_id", "raw_path", "format", "size_bytes", "official_size_bytes", "czi_header_ok",
                        "czi_header_reason", "in_splits", "problem")
TASK_MANIFEST_COLUMNS = ("slide_id", "case_id", "raw_path", "target", "in_full_cache", "in_pruned_tile_cache",
                         "in_eaf_cache", "problem")


# ----------------------------------------------------------------------------------------------- generic helpers


def rel_to_root(path, root) -> str:
    return Path(os.path.relpath(str(path), str(root))).as_posix()


def read_split(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def cache_slides(d) -> set[str]:
    """Slides with a complete-looking ``<id>.npyd/metadata.json`` (same test as the exporter's ``_npyd_slides``)."""
    d = Path(d)
    return {p.name[:-5] for p in d.glob("*.npyd") if (p / "metadata.json").is_file()} if d.is_dir() else set()


def read_slide_meta(d, slide_id) -> dict:
    try:
        return read_json(Path(d) / f"{slide_id}.npyd" / "metadata.json")
    except (OSError, ValueError):
        return {}


def coverage(split_ids, present) -> tuple[int, int, float]:
    ids = set(split_ids)
    n = len(ids & set(present))
    return n, len(ids), (n / len(ids) if ids else 0.0)


def cache_status(n: int, total: int) -> str:
    """complete = coverage >= MIN_COVERAGE (contract definition), partial = some, absent = none."""
    if total <= 0 or n <= 0:
        return "absent"
    return "complete" if n / total >= MIN_COVERAGE else "partial"


def raw_index(raw_dir, ext) -> tuple[dict[str, str], list[str]]:
    """stem -> path (relative-to-raw_dir POSIX), plus the stems seen more than once (ambiguous, never forced)."""
    seen, dup = {}, set()
    raw_dir = Path(raw_dir)
    for dp, _dn, fns in os.walk(raw_dir):
        for fn in sorted(fns):
            if fn.lower().endswith(ext):
                stem = fn[: -len(ext)]
                if stem in seen:
                    dup.add(stem)
                seen[stem] = Path(os.path.relpath(os.path.join(dp, fn), raw_dir)).as_posix()
    return seen, sorted(dup)


# ------------------------------------------------------------------------------------------ frozen decision rules


def classification_info(rows, label_col) -> dict:
    cases = defaultdict(set)
    for r in rows:
        cases[r[label_col]].add(r["case_id"])
    per = {k: len(v) for k, v in sorted(cases.items())}
    minority = min(per.values()) if per else 0
    return {"class_cases": per, "minority_cases": minority, "n_classes": len(per),
            "n_cases": len({r["case_id"] for r in rows}), "n_slides": len({r["slide_id"] for r in rows})}


def survival_info(rows, event_col) -> dict:
    ev = {}
    for r in rows:
        ev[r["case_id"]] = int(float(r[event_col]))
    return {"n_cases": len(ev), "n_events": sum(ev.values()), "n_censored": len(ev) - sum(ev.values()),
            "n_slides": len({r["slide_id"] for r in rows})}


def classification_eligibility(minority_cases: int) -> str:
    if minority_cases < MIN_MINORITY_EXCLUDED_BELOW:
        return "excluded"
    return "primary" if minority_cases >= MIN_MINORITY_PRIMARY else "secondary_low_power"


def survival_eligibility(n_events: int) -> str:
    if n_events < MIN_EVENTS_EXCLUDED_BELOW:
        return "excluded"
    return "primary" if n_events >= MIN_EVENTS_PRIMARY else "secondary_low_power"


def decide_state(*, eligibility: str, split_cases: int, n_full: int, n_eaf: int, n_tile: int | None = None,
                 raw_ok: bool = True, mapping_ok: bool = True, protocol_reason: str = "",
                 extra_blockers: tuple = ()) -> tuple[str, str]:
    """(readiness, blocker) from coverage numbers. ``n_*`` count split cases with the artifact present.

    Order: protocol exclusion first (a frozen rule beats data state), then data blockers, then cache completeness.
    ``n_tile`` (pruned tile cache) is the input the EAF exporter reads, so GPU-readiness needs it >= MIN_COVERAGE too.
    """
    if eligibility == "excluded":
        return "excluded_by_protocol", protocol_reason or "excluded by a frozen protocol eligibility rule"
    blockers = list(extra_blockers)
    if not raw_ok:
        blockers.append("raw data missing")
    if not mapping_ok:
        blockers.append("raw<->split mapping not exact")
    if split_cases <= 0:
        blockers.append("empty split")
    if blockers:
        return "blocked_data", "; ".join(blockers)
    full_f, eaf_f = n_full / split_cases, n_eaf / split_cases
    if full_f >= MIN_COVERAGE and eaf_f >= MIN_COVERAGE:
        return "ready", ""
    tile_f = 1.0 if n_tile is None else n_tile / split_cases
    if full_f >= MIN_COVERAGE and tile_f >= MIN_COVERAGE:
        return "ready_for_gpu_extraction", ""
    return "blocked_data", (f"coverage below {MIN_COVERAGE}: Full {n_full}/{split_cases}={full_f:.3f}, "
                            f"pruned tile {('n/a' if n_tile is None else f'{n_tile}/{split_cases}')}, EAF {n_eaf}/{split_cases}")


def compare_split_hashes(current: dict, recorded: dict) -> dict:
    """Compare sha256 per task key. A key absent from ``recorded`` is ``not_recorded`` (not a mismatch)."""
    per = {}
    for k in sorted(current):
        rec = recorded.get(k)
        per[k] = {"current": current[k], "recorded": rec,
                  "status": "not_recorded" if rec is None else ("match" if rec == current[k] else "mismatch")}
    checked = [v for v in per.values() if v["status"] != "not_recorded"]
    return {"per_task": per, "n_checked": len(checked),
            "n_mismatch": sum(v["status"] == "mismatch" for v in checked),
            "match": bool(checked) and all(v["status"] == "match" for v in checked)}


def verify_single_sha(slide_shas, expected: str) -> dict:
    """All slides must carry exactly one wsi checkpoint sha and it must equal ``expected`` (mixed shas fail)."""
    vals = list(slide_shas)
    uniq = sorted({v for v in vals if v})
    n_missing = sum(1 for v in vals if not v)
    ok = bool(vals) and n_missing == 0 and uniq == [expected]
    return {"ok": ok, "n_slides": len(vals), "n_missing_sha": n_missing, "unique_shas": uniq,
            "n_mismatch": sum(1 for v in vals if v and v != expected)}


def verify_export_provenance(prov: dict, *, expected_wsi: str, expected_tile: str) -> dict:
    tile = prov.get("tile_checkpoint") or {}
    wsi = prov.get("wsi_distilled_checkpoint") or {}
    fc = prov.get("wsi_forecaster_checkpoint") or {}
    checks = {
        "tile_sha_matches": tile.get("sha256") == expected_tile and tile.get("registry_sha256") == expected_tile,
        "wsi_sha_matches": wsi.get("sha256") == expected_wsi and wsi.get("registry_sha256") == expected_wsi,
        "forecaster_sha_present": bool(fc.get("sha256")),
        "n_skipped_zero": prov.get("n_skipped") == 0,
        "one_to_one": prov.get("one_to_one_all_cohorts") is True,
        "finished": bool(prov.get("finished")),
    }
    return {"ok": all(checks.values()), "checks": checks, "forecaster_sha256": fc.get("sha256", "")}


def verify_pairing_audit(audit: dict) -> dict:
    cohorts = audit.get("cohorts") or {}
    bad = [c for c, v in cohorts.items() if not v.get("one_to_one")]
    return {"ok": audit.get("one_to_one_all_cohorts") is True and bool(cohorts) and not bad, "bad_cohorts": bad}


def czi_header_check(path) -> tuple[bool, str]:
    """Metadata-only truncation check for a CZI (no pylibCZIrw): ZISRAWFILE magic + ZISRAWDIRECTORY at DirectoryPosition."""
    p = Path(path)
    try:
        size = p.stat().st_size
        with open(p, "rb") as fh:
            head = fh.read(96)
            if head[:10] != CZI_MAGIC:
                return False, "not_a_czi:missing_ZISRAWFILE_magic"
            if len(head) < 92:
                return False, "truncated:header_shorter_than_directory_pointer"
            dpos = struct.unpack("<Q", head[84:92])[0]
            if dpos + 32 > size:
                return False, f"truncated:directory_offset_{dpos}_beyond_eof_{size}"
            fh.seek(dpos)
            if fh.read(16).rstrip(b"\0") != b"ZISRAWDIRECTORY":
                return False, "invalid:no_ZISRAWDIRECTORY_at_directory_offset"
    except OSError as exc:
        return False, f"cannot_read:{exc!r}"[:120]
    return True, ""


def cache_listing_hash(dirs, root) -> str:
    """sha256 over sorted (relpath, size, mtime_ns) of every metadata-like file (metadata.json, *.json, *.csv) in dirs."""
    entries = []
    for d in dirs:
        d = Path(d)
        if not d.is_dir():
            continue
        for dp, _dn, fns in os.walk(d):
            for fn in fns:
                if fn.endswith((".json", ".csv")):
                    fp = os.path.join(dp, fn)
                    st = os.stat(fp)
                    entries.append((rel_to_root(fp, root), st.st_size, st.st_mtime_ns))
    h = hashlib.sha256()
    for e in sorted(entries):
        h.update(repr(e).encode())
    return h.hexdigest()


def trident_empty_slides(*log_paths) -> dict[str, str]:
    """slide stem -> log line for 'Empty GeoDataFrame' / 'returned empty' TRIDENT messages (no usable tissue)."""
    out = {}
    rx = re.compile(r"^(?P<s>[^:\s]+)\.\w+:\s*(?P<m>.*(?:[Ee]mpty GeoDataFrame).*)$")
    for lp in log_paths:
        try:
            for line in Path(lp).read_text(errors="replace").splitlines():
                m = rx.match(line.strip())
                if m:
                    out[m.group("s")] = m.group("m")
        except OSError:
            continue
    return out


def _assert_relative(rows, cols, root):
    for r in rows:
        for c in cols:
            v = str(r.get(c, ""))
            if v and (v.startswith("/") or str(root) in v):
                raise ReadinessError(f"manifest column {c} holds an absolute path: {v}")


def _freeze(out_manifest: Path, name: str, rows, columns, root, dataset, split_sha, frozen_utc, index_rows, sort_key):
    _assert_relative(rows, [c for c in columns if c.endswith("_path")], root)
    path = out_manifest / name
    sha = write_manifest(path, rows, columns, sort_key=sort_key)
    index_rows.append({"dataset": dataset, "manifest_path": rel_to_root(path, root), "n_rows": len(rows), "sha256": sha,
                       "columns": ",".join(columns), "frozen_utc": frozen_utc, "split_sha256": split_sha})
    return rel_to_root(path, root), sha


def _guard_new_dir(p: Path, root: Path, kind: str):
    if p.exists():
        raise ReadinessError(f"{kind} output dir already exists (frozen; write a new one): {p}")
    if not str(p.resolve()).startswith(str(root.resolve())):
        raise ReadinessError(f"{kind} output dir must be inside the store root: {p}")


def _blank_task_row(dataset, task) -> dict:
    return {"dataset": dataset, "task": task}


# ---------------------------------------------------------------------------------------------- Task B (ready)


def _target_str(r, task, kind, cols) -> str:
    return r.get(cols) if kind == "cls" else f"{r.get(cols + '_event')}|{r.get(cols + '_days')}"


def verify_ready_dataset(root: Path, name: str, spec: dict, panel_prov: dict, expected_wsi: str, expected_tile: str,
                         frozen_utc: str, out_manifest: Path, index_rows: list) -> dict:
    """Verify one already-ready dataset and freeze its canonical manifest. Never re-runs anything."""
    ck = spec["cache_key"]
    full_dir = root / "caches/wsi_eaf" / ck / "titan"
    eaf_dir = root / "caches/wsi_eaf" / ck / "src01_keep15"
    tile_dir = root / "caches/tile_eaf" / ck / "conch_v15"
    split_dir = root / SPLITS_REL / spec["split_dir"]
    raw_dir = root / spec["raw_rel"]

    full, eaf, tile = cache_slides(full_dir), cache_slides(eaf_dir), cache_slides(tile_dir)
    raw, raw_dup = raw_index(raw_dir, spec["ext"])
    # ---- provenance
    problems = []
    eaf_meta = {s: read_slide_meta(eaf_dir, s) for s in sorted(eaf)}
    sha_check = verify_single_sha((m.get("wsi_checkpoint_sha256", "") for m in eaf_meta.values()), expected_wsi)
    if not sha_check["ok"]:
        problems.append(f"EAF slide metadata wsi_checkpoint_sha256 not a single frozen sha (unique={sha_check['unique_shas']}, "
                        f"missing={sha_check['n_missing_sha']}, mismatching={sha_check['n_mismatch']})")
    not_complete = [s for s, m in eaf_meta.items() if m.get("complete") is not True]
    if not_complete:
        problems.append(f"{len(not_complete)} EAF slides with metadata complete != true")
    try:
        prov = read_json(eaf_dir / "export_provenance.json")
        pv = verify_export_provenance(prov, expected_wsi=expected_wsi, expected_tile=expected_tile)
    except (OSError, ValueError) as exc:
        prov, pv = {}, {"ok": False, "checks": {"readable": False}, "forecaster_sha256": ""}
        problems.append(f"export_provenance.json unreadable: {exc!r}")
    if not pv["ok"]:
        problems.append(f"export_provenance checks failed: {[k for k, v in pv['checks'].items() if not v]}")
    try:
        pa = verify_pairing_audit(read_json(eaf_dir / "pairing_audit.json"))
    except (OSError, ValueError) as exc:
        pa = {"ok": False, "bad_cohorts": ["unreadable"]}
        problems.append(f"pairing_audit.json unreadable: {exc!r}")
    if not pa["ok"]:
        problems.append(f"pairing_audit one_to_one not true (bad cohorts {pa['bad_cohorts']})")
    try:
        skipped = read_json(eaf_dir / "export_skipped.json")
    except (OSError, ValueError):
        skipped = ["unreadable"]
    if skipped:
        problems.append(f"export_skipped.json not empty ({len(skipped)})")
    if raw_dup:
        problems.append(f"{len(raw_dup)} ambiguous raw stems (duplicated)")

    # ---- splits
    tasks, split_sha, all_split_slides, split_case = {}, {}, set(), {}
    task_rows_data = {}
    for t in spec["tasks"]:
        sp = split_dir / t / "k=all.tsv"
        rows = read_split(sp)
        sl = {r["slide_id"] for r in rows}
        all_split_slides |= sl
        for r in rows:
            split_case.setdefault(r["slide_id"], r["case_id"])
        split_sha[f"{name}/{t}"] = sha256_file(sp)
        task_rows_data[t] = (rows, sl)
    cmp_ = compare_split_hashes(split_sha, panel_prov.get("split_sha256", {}))

    # ---- canonical manifest (every slide present in raw or in a cache; sorted, relative paths)
    universe = sorted(set(raw) | full | eaf | tile | all_split_slides)
    mrows = []
    for s in universe:
        tm = read_slide_meta(tile_dir, s) if s in tile else {}
        rp = f"{spec['raw_rel']}/{raw[s]}" if s in raw else ""
        prob = []
        if s in all_split_slides and s not in raw:
            prob.append("split_slide_without_raw")
        if s in all_split_slides and s not in full:
            prob.append("split_slide_without_full_cache")
        if s in all_split_slides and s not in eaf:
            prob.append("split_slide_without_eaf_cache")
        mrows.append({
            "slide_id": s, "case_id": str(tm.get("case_id") or split_case.get(s, "")), "raw_path": rp, "format": spec["fmt"],
            "n_tiles": tm.get("n_tiles", ""), "full_cache_path": rel_to_root(full_dir / f"{s}.npyd", root) if s in full else "",
            "eaf_cache_path": rel_to_root(eaf_dir / f"{s}.npyd", root) if s in eaf else "",
            "in_splits": ";".join(t for t in spec["tasks"] if s in task_rows_data[t][1]),
            "n_tiles_eaf": eaf_meta.get(s, {}).get("n_tiles", ""), "problem": ";".join(prob)})
    man_rel, man_sha = _freeze(out_manifest, f"{ck}_canonical_manifest.csv", mrows, MANIFEST_COLUMNS, root, name,
                               ";".join(f"{k}={v}" for k, v in sorted(split_sha.items())), frozen_utc, index_rows, ("slide_id",))

    # ---- per task states
    trows, missing = [], []
    for t in spec["tasks"]:
        rows, sl = task_rows_data[t]
        nf, ns, ff = coverage(sl, full)
        ne, _, fe = coverage(sl, eaf)
        nr, _, fr = coverage(sl, set(raw))
        n_cases = len({r["case_id"] for r in rows})
        tp = list(problems)
        key = f"{name}/{t}"
        if cmp_["per_task"][key]["status"] != "match":
            tp.append(f"split sha256 {cmp_['per_task'][key]['status']} vs run_provenance.json")
        if ff < MIN_COVERAGE:
            tp.append(f"Full cache coverage {nf}/{ns}={ff:.3f} < {MIN_COVERAGE}")
        if fe < MIN_COVERAGE:
            tp.append(f"EAF cache coverage {ne}/{ns}={fe:.3f} < {MIN_COVERAGE}")
        if fr < MIN_COVERAGE:
            tp.append(f"raw coverage {nr}/{ns}={fr:.3f} < {MIN_COVERAGE}")
        state = "ready" if not tp else "blocked_data"
        for s in sorted(sl - full):
            missing.append({"dataset": name, "task": t, "item_type": "slide", "item_id": s, "reason": "no Full cache", "action": "none (verification failure)", "size_gb_estimate": ""})
        for s in sorted(sl - eaf):
            missing.append({"dataset": name, "task": t, "item_type": "slide", "item_id": s, "reason": "no EAF cache", "action": "none (verification failure)", "size_gb_estimate": ""})
        trows.append({
            "dataset": name, "task": t, "raw_available": "yes" if nr else "no", "raw_format": spec["fmt"], "mapped_cases": nf,
            "split_cases": ns, "coverage": round(min(ff, fe), 4), "mpp_status": "not_applicable_caches_exist_and_frozen",
            "manifest_path": man_rel, "cache_full_status": cache_status(nf, ns), "cache_eaf_status": cache_status(ne, ns),
            "blocker": "; ".join(tp), "readiness": state, "next_command": "", "disk_estimate_gb": 0,
            "notes": (f"VERIFICATION ONLY (no benchmark re-run, no GPU). Frozen panel run {PANEL_ID}/{Path(PANEL_RUN_REL).name}; "
                      f"the benchmark is closed (results frozen, do not re-run). unique_cases={n_cases}; split slides={ns}; "
                      f"raw {nr}/{ns}, Full {nf}/{ns}, EAF {ne}/{ns}; manifest_sha256={man_sha}")})
    return {"name": name, "spec": spec, "tasks": trows, "missing": missing, "manifest_rel": man_rel, "manifest_sha256": man_sha,
            "n_manifest_rows": len(mrows), "split_sha": split_sha, "split_compare": cmp_, "sha_check": sha_check,
            "export_provenance": pv, "pairing": pa, "n_skipped": len(skipped), "problems": problems,
            "n_raw": len(raw), "n_split_slides": len(all_split_slides), "coverage_full": coverage(all_split_slides, full),
            "coverage_eaf": coverage(all_split_slides, eaf), "n_full": len(full), "n_eaf": len(eaf), "n_tile": len(tile)}


# ----------------------------------------------------------------------------------------------- Valentino


def _valentino_problems(root: Path, raw: dict, tile_pruned: set, full: set, titan_manifest: list, tile_dir: Path) -> dict:
    """slide id -> {reason, action}: every raw slide that lacks the Full or pruned-tile cache."""
    empty = trident_empty_slides(
        root / "datasets/downstream/wsi_level/valentino_v1/artifacts/trident/_logs_segmentation.txt",
        root / "datasets/downstream/wsi_level/valentino_v1/artifacts/trident/20x_512px_0px_overlap/_logs_coords.txt")
    errs = {r["slide_id"]: r.get("error", "") for r in titan_manifest if r.get("status") != "complete"}
    probs = {}
    for s in sorted(raw):
        if s not in tile_pruned:
            why = empty.get(s, "no tile cache")
            probs[s] = {"reason": f"no usable tissue / no tile cache (TRIDENT: {why}); cannot be embedded",
                        "action": "excluded from Full/EAF pairing; no re-extraction (no tissue to extract)",
                        "n_tiles": ""}
        elif s not in full:
            n = read_slide_meta(tile_dir, s).get("n_tiles", "")
            probs[s] = {"reason": (f"{n}-tile slide: frozen TITAN crashed in the Full cache ({errs.get(s, 'no Full TITAN embedding')}); "
                                   "the EAF student (same TITAN grid code, frozen) cannot be assumed to embed it"),
                        "action": "excluded from Full/EAF pairing; frozen TITAN/tile pipeline not altered", "n_tiles": n}
    return probs


def build_valentino(root: Path, frozen_utc: str, out_manifest: Path, index_rows: list, panel_prov: dict) -> dict:
    spec = VALENTINO
    ck = spec["cache_key"]
    full_dir = root / "caches/wsi_eaf" / ck / "titan"
    eaf_dir = root / "caches/wsi_eaf" / ck / "src01_keep15"
    tile_dir = root / "caches/tile_eaf" / ck / "conch_v15"
    pruned_dir = root / "caches/tile_eaf" / ck / "conch_v15__pruned_src02_keep15"
    split_dir = root / SPLITS_REL / spec["split_dir"]
    full, eaf = cache_slides(full_dir), cache_slides(eaf_dir)
    tile, pruned = cache_slides(tile_dir), cache_slides(pruned_dir)
    raw, raw_dup = raw_index(root / spec["raw_rel"], spec["ext"])
    titan_manifest = []
    try:
        titan_manifest = list(csv.DictReader(open(full_dir / "manifest.csv", newline="")))
    except OSError:
        pass
    probs = _valentino_problems(root, raw, pruned, full, titan_manifest, pruned_dir)

    data, split_sha, union = {}, {}, set()
    for t, (kind, col) in VALENTINO_TASKS.items():
        sp = split_dir / t / "k=all.tsv"
        rows = read_split(sp)
        info = classification_info(rows, col) if kind == "classification" else survival_info(rows, col + "_event")
        data[t] = (rows, info)
        union |= {r["slide_id"] for r in rows}
        split_sha[f"valentino/{t}"] = sha256_file(sp)
    cmp_ = compare_split_hashes(split_sha, panel_prov.get("split_sha256", {}))

    # canonical dataset manifest: every raw slide
    mrows = []
    for s in sorted(set(raw) | union | full | pruned):
        tm = read_slide_meta(tile_dir, s) if s in tile else {}
        mrows.append({
            "slide_id": s, "case_id": str(tm.get("case_id") or next((r["case_id"] for rows, _ in data.values() for r in rows if r["slide_id"] == s), "")),
            "raw_path": f"{spec['raw_rel']}/{raw[s]}" if s in raw else "", "format": spec["fmt"], "n_tiles": tm.get("n_tiles", ""),
            "full_cache_path": rel_to_root(full_dir / f"{s}.npyd", root) if s in full else "",
            "eaf_cache_path": rel_to_root(eaf_dir / f"{s}.npyd", root) if s in eaf else "",
            "in_splits": ";".join(t for t in VALENTINO_TASKS if any(r["slide_id"] == s for r in data[t][0])),
            "n_tiles_eaf": read_slide_meta(eaf_dir, s).get("n_tiles", "") if s in eaf else "",
            "problem": probs.get(s, {}).get("reason", "")})
    man_rel, man_sha = _freeze(out_manifest, f"{ck}_canonical_manifest.csv", mrows, MANIFEST_COLUMNS, root, "valentino",
                               ";".join(f"{k}={v}" for k, v in sorted(split_sha.items())), frozen_utc, index_rows, ("slide_id",))

    avg_tiles = _mean([float(m["n_tiles"]) for m in mrows if m["n_tiles"] != ""])
    trows, missing, task_man = [], [], {}
    for t, (kind, col) in VALENTINO_TASKS.items():
        rows, info = data[t]
        sl = {r["slide_id"] for r in rows}
        nf, ns, ff = coverage(sl, full)
        nt, _, ft = coverage(sl, pruned)
        ne, _, fe = coverage(sl, eaf)
        nr, _, fr = coverage(sl, set(raw))
        bad = sorted(s for s in sl if s in probs)
        if kind == "classification":
            elig = classification_eligibility(info["minority_cases"])
            cnt = "vs".join(str(v) for v in sorted(info["class_cases"].values(), reverse=True))
            reason = (f"minority class {info['minority_cases']} < {MIN_MINORITY_EXCLUDED_BELOW} unique test cases (frozen rule, unchanged)")
            if bad:
                reason += (f"; additionally {len(bad)} slides block the split: "
                           + "; ".join(f"{s} {probs[s]['reason']}" for s in bad))
            desc = f"{cnt} unique cases (classes {info['class_cases']})"
        else:
            elig = survival_eligibility(info["n_events"])
            reason = f"only {info['n_events']} events < {MIN_EVENTS_EXCLUDED_BELOW} (frozen rule)"
            desc = f"{info['n_cases']} cases, {info['n_events']} events / {info['n_censored']} censored (eligibility {elig}; primary >= {MIN_EVENTS_PRIMARY})"
        state, blocker = decide_state(eligibility=elig, split_cases=ns, n_full=nf, n_eaf=ne, n_tile=nt, raw_ok=fr >= MIN_COVERAGE,
                                      mapping_ok=(nr == ns and not raw_dup), protocol_reason=reason)
        note = [desc, f"eligibility={elig}",
                f"raw {nr}/{ns}; Full TITAN {nf}/{ns}={ff:.3f}; pruned tile {nt}/{ns}; EAF src01_keep15 embeddings {ne}/{ns} (NOT generated: GPU)"]
        if bad:
            note.append(f"problematic slides in this split ({len(bad)}): " + ", ".join(f"{s} [{probs[s]['reason'].split(' (')[0]}]" for s in bad))
        if t == "valentino_molecular_subtype":
            note.append("registered discrepancy: registry says multiclass_classification but the disk split/config is binary (2 classes: 0 no RAS/BRAF, 1 RAS/BRAF); not edited here")
        if state == "ready_for_gpu_extraction":
            note.append("EAF export will contain at most " + f"{len(pruned - set(probs))} of {len(raw)} slides: "
                        + ", ".join(f"{s} missing ({'no pruned tile cache' if s not in pruned else 'unembeddable 1-tile slide'})" for s in sorted(probs))
                        + f"; achievable pairing {sum(1 for s in sl if s in pruned and s not in probs)}/{ns} cases. "
                        "RISK: exporter catches only ValueError('same TITAN grid cell'); a 1-tile slide raised IndexError in the Full TITAN cache, so the export may abort at "
                        "0004-020 with a non-caught exception (resumable; exporter not modified here)")
            note.append(f"survival: Full coverage {nf}/{ns}={ff:.3f} >= {MIN_COVERAGE}") if kind == "survival" else None
        if state in ("blocked_data", "excluded_by_protocol"):
            pass
        for s in bad:
            missing.append({"dataset": "valentino", "task": t, "item_type": "slide", "item_id": s, "reason": probs[s]["reason"],
                            "action": probs[s]["action"], "size_gb_estimate": ""})
        tm_rows = []
        for r in sorted(rows, key=lambda x: x["slide_id"]):
            tm_rows.append({"slide_id": r["slide_id"], "case_id": r["case_id"],
                            "raw_path": f"{spec['raw_rel']}/{raw[r['slide_id']]}" if r["slide_id"] in raw else "",
                            "target": r[col] if kind == "classification" else f"{r[col + '_event']}|{r[col + '_days']}",
                            "in_full_cache": r["slide_id"] in full, "in_pruned_tile_cache": r["slide_id"] in pruned,
                            "in_eaf_cache": r["slide_id"] in eaf, "problem": probs.get(r["slide_id"], {}).get("reason", "")})
        t_rel, _ = _freeze(out_manifest, f"valentino__{t}__task_manifest.csv", tm_rows, TASK_MANIFEST_COLUMNS, root, "valentino",
                           split_sha[f"valentino/{t}"], frozen_utc, index_rows, ("slide_id",))
        task_man[t] = t_rel
        est_gb = round(len(pruned - set(probs)) * 768 * 4 / 1e9 + 1e-3, 3)
        trows.append({
            "dataset": "valentino", "task": t, "raw_available": "yes", "raw_format": spec["fmt"], "mapped_cases": nr, "split_cases": ns,
            "coverage": round(ff, 4), "mpp_status": "catalog 0.44 um/px (tif, not re-read); tile caches built at input_mpp 0.5",
            "manifest_path": t_rel, "cache_full_status": cache_status(nf, ns), "cache_eaf_status": cache_status(ne, ns),
            "blocker": blocker, "readiness": state, "next_command": VALENTINO_NEXT_COMMAND if state == "ready_for_gpu_extraction" else "",
            "disk_estimate_gb": est_gb, "notes": " | ".join(n for n in note if n)})
    return {"tasks": trows, "missing": missing, "probs": probs, "manifest_rel": man_rel, "manifest_sha256": man_sha,
            "split_sha": split_sha, "split_compare": cmp_, "n_raw": len(raw), "union": union, "raw": raw, "full": full, "eaf": eaf,
            "pruned": pruned, "avg_tiles": avg_tiles, "task_manifests": task_man, "info": {t: v[1] for t, v in data.items()},
            "n_manifest_rows": len(mrows)}


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


# -------------------------------------------------------------------------------------------------- BRAF


def build_braf(root: Path, frozen_utc: str, out_manifest: Path, index_rows: list, avg_tiles: float) -> dict:
    base = root / BRAF_RAW_REL
    split_dir = root / SPLITS_REL / VALENTINO["split_dir"]
    official = {}
    try:
        official = {r["path"]: r["size"] for r in read_json(base / "CRC_files.json")}   # JSON top-level `size` (the TSV size column is misaligned)
    except (OSError, ValueError):
        pass
    files = {}
    dup = set()
    for sub in BRAF_SUBDIRS:
        d = base / sub
        if not d.is_dir():
            continue
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith(".czi"):
                stem = fn[:-4]
                if stem in files:
                    dup.add(stem)
                ok, why = czi_header_check(d / fn)
                files[stem] = {"rel": f"{BRAF_RAW_REL}/{sub}/{fn}", "sub": sub, "size": (d / fn).stat().st_size,
                               "official": official.get(f"{sub}/{fn}", ""), "ok": ok, "why": why}
    split_data, split_sha, union = {}, {}, set()
    for t in BRAF_TASKS:
        sp = split_dir / t / "k=all.tsv"
        if not sp.is_file():
            split_data[t] = None
            continue
        rows = read_split(sp)
        split_data[t] = rows
        split_sha[f"{BRAF_DATASET}/{t}"] = sha256_file(sp)
        union |= {r["slide_id"] for r in rows}
    in_splits = defaultdict(list)
    for t, rows in split_data.items():
        for r in rows or []:
            in_splits[r["slide_id"]].append(t)
    case_of = {r["slide_id"]: r["case_id"] for rows in split_data.values() for r in rows or []}
    mrows = []
    for stem, f in sorted(files.items()):
        prob = []
        if not f["ok"]:
            prob.append(f["why"])
        if f["official"] != "" and int(f["official"]) != f["size"]:
            prob.append(f"size {f['size']} != official {f['official']}")
        mrows.append({"slide_id": stem, "case_id": case_of.get(stem, ""), "raw_path": f["rel"], "format": "czi", "size_bytes": f["size"],
                      "official_size_bytes": f["official"], "czi_header_ok": f["ok"], "czi_header_reason": f["why"],
                      "in_splits": ";".join(sorted(in_splits.get(stem, []))), "problem": ";".join(prob)})
    man_rel, man_sha = _freeze(out_manifest, "valentino_braf_missoni_canonical_manifest.csv", mrows, CZI_MANIFEST_COLUMNS, root,
                               BRAF_DATASET, ";".join(f"{k}={v}" for k, v in sorted(split_sha.items())), frozen_utc, index_rows, ("slide_id",))
    trows, missing = [], []
    for t in BRAF_TASKS:
        rows = split_data[t]
        if rows is None:
            trows.append({"dataset": BRAF_DATASET, "task": t, "raw_available": "yes" if files else "no", "raw_format": "czi",
                          "mapped_cases": 0, "split_cases": 0, "coverage": 0, "mpp_status": "unknown", "manifest_path": "",
                          "cache_full_status": "absent", "cache_eaf_status": "absent",
                          "blocker": f"official split crc_outcomes/{t}/k=all.tsv absent on disk", "readiness": "blocked_data",
                          "next_command": "", "disk_estimate_gb": "", "notes": "no split -> nothing to map"})
            continue
        info = classification_info(rows, t)
        cases = {r["case_id"] for r in rows}
        sl = {r["slide_id"] for r in rows}
        missing_raw = sorted(s for s in sl if s not in files)
        unreadable = sorted(s for s in sl if s in files and not files[s]["ok"])
        readable = sl - set(missing_raw) - set(unreadable)
        mapped_cases = {r["case_id"] for r in rows if r["slide_id"] in readable}
        cov = len(mapped_cases) / len(cases) if cases else 0.0
        # minority recomputed on the cases that stay usable (frozen rule applied to what can actually run)
        usable = [r for r in rows if r["slide_id"] in readable]
        elig = classification_eligibility(classification_info(usable, t)["minority_cases"]) if usable else "excluded"
        state, blocker = decide_state(
            eligibility=elig, split_cases=len(cases), n_full=len(cases), n_eaf=0, n_tile=len(mapped_cases), raw_ok=bool(files),
            mapping_ok=not missing_raw and not dup,
            protocol_reason=f"minority < {MIN_MINORITY_EXCLUDED_BELOW} usable unique cases (frozen rule, unchanged)")
        # coverage is judged on cases with a readable raw slide (nothing is cached yet)
        if state != "excluded_by_protocol":
            if missing_raw or dup:
                state, blocker = "blocked_data", f"{len(missing_raw)} split slides without exact raw id match: {missing_raw[:6]}"
            elif cov < MIN_COVERAGE:
                state, blocker = "blocked_data", (f"raw coverage {len(mapped_cases)}/{len(cases)}={cov:.3f} < {MIN_COVERAGE}; "
                                                  f"unreadable/truncated CZI: {unreadable}")
            else:
                state, blocker = "ready_for_gpu_extraction", ""
        for s in unreadable:
            missing.append({"dataset": BRAF_DATASET, "task": t, "item_type": "slide", "item_id": s,
                            "reason": f"raw CZI unusable: {files[s]['why']}", "action": "excluded from the task manifest; re-download from BioStudies/Zenodo source needed",
                            "size_gb_estimate": round(int(files[s]["official"]) / 1e9, 3) if files[s]["official"] != "" else ""})
        for s in missing_raw:
            missing.append({"dataset": BRAF_DATASET, "task": t, "item_type": "slide", "item_id": s, "reason": "no exact raw id match",
                            "action": "none", "size_gb_estimate": ""})
        tm_rows = [{"slide_id": r["slide_id"], "case_id": r["case_id"], "raw_path": files[r["slide_id"]]["rel"] if r["slide_id"] in files else "",
                    "target": r[t], "in_full_cache": False, "in_pruned_tile_cache": False, "in_eaf_cache": False,
                    "problem": files[r["slide_id"]]["why"] if r["slide_id"] in files and not files[r["slide_id"]]["ok"] else ""}
                   for r in sorted(rows, key=lambda x: x["slide_id"])]
        t_rel, _ = _freeze(out_manifest, f"{BRAF_DATASET}__{t}__task_manifest.csv", tm_rows, TASK_MANIFEST_COLUMNS, root, BRAF_DATASET,
                           split_sha[f"{BRAF_DATASET}/{t}"], frozen_utc, index_rows, ("slide_id",))
        est = len(readable) * avg_tiles * (2 * DEFAULT_BYTES_PER_TILE + TITAN_BYTES_PER_TILE) / 1e9
        notes = (f"exact slide-id mapping to raw BRAF/*.czi: {len(sl) - len(missing_raw)}/{len(sl)} split slides, "
                 f"{len(mapped_cases)}/{len(cases)} cases with a header-valid CZI; classes {info['class_cases']}; "
                 f"unreadable/truncated in this split: {unreadable or 'none'}; NOT in the frozen panel (pathobench_panel_v1 closed); "
                 "no caches in the repo snapshot (TRIDENT seg+coords done 2026-10-20 for 136 slides, tile/slide caches in progress); pylibCZIrw 6.1.0 is installed in eaf_env; "
                 f"mpp 0.1111 um/px read from the CZI header (verified 2026-10-20); "
                 f"disk estimate is a rough extrapolation (Valentino mean {avg_tiles:.0f} tiles/slide x BRACS bytes/tile)")
        trows.append({
            "dataset": BRAF_DATASET, "task": t, "raw_available": "yes", "raw_format": "czi", "mapped_cases": len(mapped_cases),
            "split_cases": len(cases), "coverage": round(cov, 4),
            "mpp_status": "0.1111 um/px read from the CZI header of all 229 openable BRAF CZI (isotropic, Bgr24; audit 2026-10-20); TRIDENT buckets 80x, "
                          "so the 20x/512 px window is 2048 px at level 0 (effective 0.445 um/px, same convention as SURGEN/Valentino)",
            "manifest_path": t_rel, "cache_full_status": "absent", "cache_eaf_status": "absent", "blocker": blocker, "readiness": state,
            "next_command": BRAF_NEXT_COMMAND if state == "ready_for_gpu_extraction" else "", "disk_estimate_gb": round(est, 1), "notes": notes})
    return {"tasks": trows, "missing": missing, "manifest_rel": man_rel, "manifest_sha256": man_sha, "split_sha": split_sha,
            "n_raw": len(files), "n_raw_ok": sum(f["ok"] for f in files.values()), "union": union, "files": files,
            "n_manifest_rows": len(mrows)}


BRAF_NEXT_COMMAND = (
    "conda activate eaf_env && python -m pip install pylibCZIrw==6.1.0 && python scripts/features/wsi_preprocess.py --trident-repo "
    "${TRIDENT_REPO:?set TRIDENT_REPO to your TRIDENT checkout} --wsi-dir $EAF_WSI_ROOT/datasets/downstream/wsi_level/valentino_v1/wsi/BRAF --job-dir "
    "$EAF_WSI_ROOT/datasets/downstream/wsi_level/valentino_braf_v1/artifacts/trident --stages seg --segmenter grandqc --mag 20 "
    "--patch-size 512 --overlap 0 && (then coords, `scripts/eaf.py cache tile` full+pruned [CZI read path validated for SURGEN], `cache_wsi_teacher.py --patch-size-level0 2048`, and "
    "`export_wsi_eaf_embeddings.py --dataset-key valentino_braf_v1 --variant eaf_final --cohorts '' --device cuda:0 --patch-size-level0 2048`, "
    "same sequence as SURGEN; the 2048 window assumes MPP~0.11 (UNVERIFIED for these files: run audit_surgen_patch_geometry-style check first))")


# ------------------------------------------------------------------------------------------------ orchestrator


def build_all(root, *, expected_wsi_sha: str, expected_tile_sha: str, panel_run_rel: str = PANEL_RUN_REL,
              out_audit=None, out_manifest=None, now_utc: str | None = None) -> dict:
    root = Path(root)
    out_audit = Path(out_audit) if out_audit else root / AUDIT_REL
    out_manifest = Path(out_manifest) if out_manifest else root / MANIFEST_REL
    _guard_new_dir(out_audit, root, "audit")
    _guard_new_dir(out_manifest, root, "manifest")
    frozen_utc = now_utc or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    panel_prov = read_json(root / panel_run_rel / "run_provenance.json")
    watch = [root / "caches/wsi_eaf" / spec["cache_key"] / sub for spec in list(READY_DATASETS.values()) + [VALENTINO]
             for sub in ("titan", "src01_keep15")]
    watch += [root / "caches/tile_eaf" / spec["cache_key"] / sub for spec in list(READY_DATASETS.values()) + [VALENTINO]
              for sub in ("conch_v15", "conch_v15__pruned_src02_keep15")]
    before = cache_listing_hash(watch, root)

    out_manifest.mkdir(parents=True, exist_ok=False)
    index_rows: list = []
    ready = {n: verify_ready_dataset(root, n, s, panel_prov, expected_wsi_sha, expected_tile_sha, frozen_utc, out_manifest, index_rows)
             for n, s in READY_DATASETS.items()}
    val = build_valentino(root, frozen_utc, out_manifest, index_rows, panel_prov)
    braf = build_braf(root, frozen_utc, out_manifest, index_rows, val["avg_tiles"])

    task_rows = [validate_task_row(r) for d in ready.values() for r in d["tasks"]] + \
                [validate_task_row(r) for r in val["tasks"] + braf["tasks"]]
    missing = [m for d in ready.values() for m in d["missing"]] + val["missing"] + braf["missing"]
    # slide-level problem list for the two Valentino slides is complete via the per-task rows above; add dataset-level ones
    for s, p in sorted(val["probs"].items()):
        if not any(m["item_id"] == s and m["task"] == "" for m in missing):
            tasks_aff = sorted(t["task"] for t in val["tasks"] if s in {m["item_id"] for m in val["missing"] if m["task"] == t["task"]})
            missing.append({"dataset": "valentino", "task": "", "item_type": "slide", "item_id": s, "reason": p["reason"],
                            "action": f"{p['action']}; tasks affected: {','.join(tasks_aff) or 'none in a frozen split'}", "size_gb_estimate": ""})
    for s, f in sorted(braf["files"].items()):
        if not f["ok"] and s not in braf["union"]:
            missing.append({"dataset": BRAF_DATASET, "task": "", "item_type": "slide", "item_id": s,
                            "reason": f"raw CZI unusable ({f['sub']}): {f['why']}; slide is in no official split",
                            "action": "none needed for any registered task; informational", "size_gb_estimate": ""})

    ds_rows = []
    for n, d in ready.items():
        st = "ready" if all(t["readiness"] == "ready" for t in d["tasks"]) else "blocked_data"
        nf, ns, ff = d["coverage_full"]
        ne, _, fe = d["coverage_eaf"]
        ds_rows.append({
            "dataset": n, "raw_available": "yes", "raw_format": d["spec"]["fmt"], "n_raw_slides": d["n_raw"], "n_raw_slides_readable": "",
            "n_split_slides": ns, "mapped_slides": nf, "coverage": round(min(ff, fe), 4), "mpp_status": "not_applicable_caches_exist_and_frozen",
            "manifest_path": d["manifest_rel"], "manifest_sha256": d["manifest_sha256"], "cache_full_status": cache_status(nf, ns),
            "cache_eaf_status": cache_status(ne, ns), "blocker": "; ".join(d["problems"]), "readiness": st, "next_command": "",
            "disk_estimate_gb": 0,
            "notes": (f"verification only; frozen panel run {Path(panel_run_rel).name} ({PANEL_ID}); benchmark closed; "
                      f"Full {d['n_full']} / EAF {d['n_eaf']} / tile {d['n_tile']} cache slides; split sha match={d['split_compare']['match']}; "
                      f"single wsi sha={d['sha_check']['ok']}; pairing one_to_one={d['pairing']['ok']}; skipped={d['n_skipped']}")})
    v_states = {t["readiness"] for t in val["tasks"]}
    v_state = ("ready_for_gpu_extraction" if "ready_for_gpu_extraction" in v_states else "ready" if "ready" in v_states
               else "excluded_by_protocol" if v_states == {"excluded_by_protocol"} else "blocked_data")
    union = val["union"]
    nf, ns, ff = coverage(union, val["full"])
    nt, _, _ = coverage(union, val["pruned"])
    ds_rows.append({
        "dataset": "valentino", "raw_available": "yes", "raw_format": "tif", "n_raw_slides": val["n_raw"], "n_raw_slides_readable": "",
        "n_split_slides": ns, "mapped_slides": len(union & set(val["raw"])), "coverage": round(ff, 4),
        "mpp_status": "catalog 0.44 um/px (tif)", "manifest_path": val["manifest_rel"], "manifest_sha256": val["manifest_sha256"],
        "cache_full_status": cache_status(nf, ns), "cache_eaf_status": cache_status(len(union & val["eaf"]), ns),
        "blocker": "", "readiness": v_state, "next_command": VALENTINO_NEXT_COMMAND if v_state == "ready_for_gpu_extraction" else "",
        "disk_estimate_gb": 0.001,
        "notes": (f"union of 4 crc_outcomes splits; Full TITAN {nf}/{ns}, pruned tile {nt}/{ns}, EAF embeddings 0 (GPU); problem slides: "
                  f"{', '.join(sorted(val['probs']))}; task states " + ", ".join(f"{t['task']}={t['readiness']}" for t in val["tasks"]))})
    b_states = {t["readiness"] for t in braf["tasks"]}
    b_state = "ready_for_gpu_extraction" if "ready_for_gpu_extraction" in b_states else \
        "excluded_by_protocol" if b_states == {"excluded_by_protocol"} else "blocked_data"
    b_cov = _mean([float(t["coverage"] or 0) for t in braf["tasks"]])
    ds_rows.append({
        "dataset": BRAF_DATASET, "raw_available": "yes", "raw_format": "czi", "n_raw_slides": braf["n_raw"], "n_raw_slides_readable": braf["n_raw_ok"],
        "n_split_slides": len(braf["union"]), "mapped_slides": len([s for s in braf["union"] if s in braf["files"] and braf["files"][s]["ok"]]),
        "coverage": round(b_cov, 4), "mpp_status": "catalog 0.11 um/px (not read from file)", "manifest_path": braf["manifest_rel"],
        "manifest_sha256": braf["manifest_sha256"], "cache_full_status": "absent", "cache_eaf_status": "absent",
        "blocker": "; ".join(sorted({t["blocker"] for t in braf["tasks"] if t["blocker"]})), "readiness": b_state,
        "next_command": BRAF_NEXT_COMMAND if b_state == "ready_for_gpu_extraction" else "", "disk_estimate_gb": "",
        "notes": ("raw BRAF+MISSONI .czi header-checked (no pixel read); all 5 braf_* splits map exactly to BRAF/ ids; MISSONI slides appear in no "
                  "split; not in the frozen panel")})
    for r in ds_rows:
        assert set(r) == set(DATASET_COLUMNS), set(r) ^ set(DATASET_COLUMNS)

    write_readiness_outputs(out_audit, ds_rows, task_rows, missing, index_rows)
    after = cache_listing_hash(watch, root)
    cmp_all = {}
    for d in [*ready.values(), val]:
        cmp_all.update(d["split_compare"]["per_task"])
    non_ok = [k for k, v in cmp_all.items() if v["status"] == "mismatch"]
    all_match = not non_ok and all(d["split_compare"]["match"] for d in [*ready.values(), val])
    complete = {"status": "complete", "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cpu_only": True,
                "gpu_used": False, "caches_unchanged": before == after, "cache_listing_sha256_before": before,
                "cache_listing_sha256_after": after, "split_hashes_match": all_match, "split_hash_mismatches": non_ok,
                "n_tasks": len(task_rows), "n_datasets": len(ds_rows), "panel_run": Path(panel_run_rel).name,
                "task_states": {f"{r['dataset']}/{r['task']}": r["readiness"] for r in task_rows}}
    with open(out_audit / "RUN_COMPLETE.json", "x") as fh:
        json.dump(complete, fh, indent=2)
    return {"complete": complete, "ready": ready, "valentino": val, "braf": braf, "task_rows": task_rows, "dataset_rows": ds_rows,
            "missing": missing, "index_rows": index_rows, "out_audit": out_audit, "out_manifest": out_manifest}

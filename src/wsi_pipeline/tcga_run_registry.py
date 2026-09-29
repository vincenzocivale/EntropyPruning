"""Registry of `tcga_wsi_v1` classification run directories.

A run is VALID only if it contains RUN_COMPLETE.json with status "complete".
Runs with RUN_ABORTED.json or with no marker are never aggregated.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

COMPLETE_NAME = "RUN_COMPLETE.json"
ABORTED_NAME = "RUN_ABORTED.json"
DEFAULT_SUBPATH = Path("results/wsi_evaluation/tcga_classification/tcga_wsi_v1")

COMPLETE = "complete"
ABORTED = "aborted"
INCOMPLETE = "incomplete"
LEGACY = "legacy_no_marker"


@dataclass(frozen=True)
class RunInfo:
    path: Path
    name: str
    representation: str | None
    status: str
    reason: str = ""
    audit_ok: bool | None = None

    @property
    def valid(self) -> bool:
        return self.status == COMPLETE and self.audit_ok is True


def default_root() -> Path:
    return Path(os.environ["EAF_WSI_ROOT"]) / DEFAULT_SUBPATH


def parse_representation(name: str) -> str | None:
    return name.split("__full_vs_", 1)[1] if "__full_vs_" in name else None


def _read_json(p: Path):
    try:
        return json.loads(p.read_text()), None
    except Exception as exc:  # noqa: BLE001
        return None, f"unreadable {p.name}: {exc}"


def classify_run(run_dir: Path) -> RunInfo:
    run_dir = Path(run_dir)
    rep = parse_representation(run_dir.name)
    complete, aborted = run_dir / COMPLETE_NAME, run_dir / ABORTED_NAME
    if complete.exists():
        data, err = _read_json(complete)
        if err or not isinstance(data, dict):
            return RunInfo(run_dir, run_dir.name, rep, INCOMPLETE, err or "marker not an object")
        if data.get("status") != "complete":
            return RunInfo(run_dir, run_dir.name, rep, INCOMPLETE,
                           f"status={data.get('status')!r}")
        audit_ok = data.get("audit_ok")
        if audit_ok is not True:
            return RunInfo(run_dir, run_dir.name, rep, INCOMPLETE,
                           f"audit_ok={audit_ok!r}", audit_ok=False)
        return RunInfo(run_dir, run_dir.name, rep, COMPLETE, audit_ok=True)
    if aborted.exists():
        data, _ = _read_json(aborted)
        reason = data.get("reason", "") if isinstance(data, dict) else ""
        return RunInfo(run_dir, run_dir.name, rep, ABORTED, reason)
    if (run_dir / "run_provenance.json").exists() or (run_dir / "metrics_long.csv").exists():
        return RunInfo(run_dir, run_dir.name, rep, LEGACY,
                       "pre-contract run: no RUN_COMPLETE.json/RUN_ABORTED.json")
    return RunInfo(run_dir, run_dir.name, rep, INCOMPLETE, "no marker and no result files")


def list_runs(root: str | Path | None = None) -> list[RunInfo]:
    root = Path(root) if root is not None else default_root()
    if not root.is_dir():
        return []
    return [classify_run(d) for d in sorted(root.iterdir()) if d.is_dir()]


def latest_complete_run(root: str | Path | None = None,
                        representation: str | None = None) -> RunInfo | None:
    """Latest (by UTC timestamp prefix) valid run; ignores everything else."""
    ok = [r for r in list_runs(root)
          if r.valid and (representation is None or r.representation == representation)]
    return ok[-1] if ok else None  # names sort by UTC timestamp


def mark_aborted(run_dir: str | Path, reason: str) -> Path:
    """Write RUN_ABORTED.json only. Refuses if RUN_COMPLETE.json exists."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    if (run_dir / COMPLETE_NAME).exists():
        raise RuntimeError(f"refusing to mark completed run aborted: {run_dir}")
    target = run_dir / ABORTED_NAME
    if target.exists():
        raise FileExistsError(target)
    payload = {"status": "aborted", "reason": reason,
               "marked_at_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}
    target.write_text(json.dumps(payload, indent=2) + "\n")
    return target

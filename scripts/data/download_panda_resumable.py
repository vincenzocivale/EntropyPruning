#!/usr/bin/env python
"""Resumable, integrity-checked downloader for the MISSING official PANDA slides (DATA action, never a GPU action).

Reads the frozen ``panda_missing_manifest.csv`` and downloads ONLY the files absent from
``$EAF_WSI_ROOT/datasets/downstream/wsi_level/panda_v1/wsi/train_images/``.

SAFETY
  * default is ``--dry-run``: prints the plan, the exact commands and the total size, does nothing, touches no network;
  * real downloads need BOTH ``$EAF_WSI_ROOT`` and the explicit ``--execute`` flag;
  * refuses when free disk space < 1.1 x the estimated size of the files still to fetch;
  * never modifies/overwrites/deletes an existing file (existing destination -> skipped). A file that fails
    verification is MOVED to ``quarantine/`` (never deleted).

RESUMABILITY
  * each file is written to ``<id>.tiff.part`` and renamed atomically (``os.replace``) only after verification;
  * ``--transport http`` resumes a ``.part`` with an HTTP ``Range`` request; ``--transport kaggle`` (default) has no
    byte-level resume (the Kaggle CLI restarts the file) but is file-level resumable: verified files are skipped;
  * an append-only JSONL ledger (default ``$EAF_WSI_ROOT/logs/panda_download/ledger.jsonl``) records every event.

INTEGRITY: (a) size plausibility (or exact size if the manifest carries ``expected_size_bytes``); (b) TIFF header
validity (byte order/magic, first IFD inside the file, plausible width/height; header read only); (c) sha256 computed
after download and recorded in the ledger, verified against ``sha256_expected`` when the manifest provides one.

CREDENTIALS (kaggle transport): the standard Kaggle API token ``~/.kaggle/kaggle.json`` (chmod 600) or the
environment variables ``KAGGLE_USERNAME``/``KAGGLE_KEY``; you must also have accepted the competition rules on
kaggle.com. Credentials are never read, copied or stored by this script or the repo.

    python scripts/data/download_panda_resumable.py                       # dry-run plan (default)
    python scripts/data/download_panda_resumable.py --role test --execute
    python scripts/data/download_panda_resumable.py --role train --execute
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.wsi_pipeline.cpu_only import enforce_cpu_only  # noqa: E402

enforce_cpu_only()

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shlex  # noqa: E402
import shutil  # noqa: E402
import struct  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from typing import Callable  # noqa: E402

COMPETITION = "prostate-cancer-grade-assessment"
RAW_REL = "datasets/downstream/wsi_level/panda_v1/wsi/train_images"
MANIFEST_REL = "manifests/pathobench_readiness_v1/panda/panda_missing_manifest.csv"
LEDGER_REL = "logs/panda_download/ledger.jsonl"
QUARANTINE_REL = "datasets/downstream/wsi_level/panda_v1/quarantine"
DISK_MARGIN = 1.1
SIZE_TOL = 20.0  # plausibility factor around an ESTIMATED size (real slides vary a lot within a class)
MIN_DIM, MAX_DIM = 64, 400_000

Transport = Callable[[dict, Path, int], None]  # (spec, part_path, resume_from_bytes) -> writes/appends to part_path


class DownloadError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------ integrity

def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_tiff_header(path) -> tuple[bool, str, tuple[int, int] | None]:
    """Header-only TIFF/BigTIFF check (pure stdlib): magic, first IFD inside the file, plausible image width/height."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as fh:
            head = fh.read(16)
            if len(head) < 8 or head[:2] not in (b"II", b"MM"):
                return False, "not a TIFF (bad byte-order mark)", None
            e = "<" if head[:2] == b"II" else ">"
            magic = struct.unpack(e + "H", head[2:4])[0]
            if magic == 42:
                off = struct.unpack(e + "I", head[4:8])[0]
                cnt_fmt, cnt_sz, ent_sz, val_off = e + "H", 2, 12, 8
            elif magic == 43:
                off = struct.unpack(e + "Q", head[8:16])[0]
                cnt_fmt, cnt_sz, ent_sz, val_off = e + "Q", 8, 20, 12
            else:
                return False, f"bad TIFF magic {magic}", None
            if off < 8 or off >= size:
                return False, "first IFD offset outside the file (truncated?)", None
            fh.seek(off)
            raw = fh.read(cnt_sz)
            if len(raw) < cnt_sz:
                return False, "truncated IFD", None
            n = struct.unpack(cnt_fmt, raw)[0]
            if n < 1 or n > 4096:
                return False, f"implausible IFD entry count {n}", None
            dims: dict[int, int] = {}
            for _ in range(n):
                ent = fh.read(ent_sz)
                if len(ent) < ent_sz:
                    return False, "truncated IFD entries", None
                tag, typ = struct.unpack(e + "HH", ent[:4])
                if tag in (256, 257):
                    if typ == 3:
                        dims[tag] = struct.unpack(e + "H", ent[val_off:val_off + 2])[0]
                    elif typ == 4:
                        dims[tag] = struct.unpack(e + "I", ent[val_off:val_off + 4])[0]
                    elif typ == 16:
                        dims[tag] = struct.unpack(e + "Q", ent[val_off:val_off + 8])[0]
            if 256 not in dims or 257 not in dims:
                return False, "first IFD lacks ImageWidth/ImageLength", None
            w, h = dims[256], dims[257]
            if not (MIN_DIM <= w <= MAX_DIM and MIN_DIM <= h <= MAX_DIM):
                return False, f"implausible dimensions {w}x{h}", (w, h)
            return True, "ok", (w, h)
    except (OSError, struct.error) as exc:
        return False, f"header read failed: {exc!r}", None


def check_size(size: int, row: dict) -> tuple[bool, str]:
    exact = str(row.get("expected_size_bytes", "") or "").strip()
    if exact:
        return (size == int(exact), f"size {size} vs expected {exact}")
    est = float(row.get("expected_size_mb") or 0) * 1e6
    if size <= 0:
        return False, "empty file"
    if est and not (est / SIZE_TOL <= size <= est * SIZE_TOL):
        return False, f"size {size} implausible for estimate {est:.0f} (x{SIZE_TOL:g} tolerance)"
    return True, "ok"


# ------------------------------------------------------------------------------------------- plan

def read_manifest(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def select_rows(rows: list[dict], role: str, limit: int | None, root: Path) -> list[dict]:
    """Missing rows in download order (test first, then train; sorted by id); files that already exist are dropped."""
    order = {"test": 0, "train": 1}
    sel = [r for r in rows if role == "all" or r["official_split_role"] == role]
    sel.sort(key=lambda r: (order.get(r["official_split_role"], 9), r["slide_id"]))
    sel = [r for r in sel if not (root / r["source_relative_path"]).exists()]
    return sel[:limit] if limit is not None else sel


def remote_file(row: dict) -> str:
    return f"train_images/{row['slide_id']}.tiff"


def kaggle_command(row: dict, scratch: str) -> list[str]:
    return ["kaggle", "competitions", "download", "-c", COMPETITION, "-f", remote_file(row), "-p", scratch]


def plan_summary(sel: list[dict]) -> dict:
    by: dict[str, dict] = {}
    for r in sel:
        d = by.setdefault(r["official_split_role"], {"n": 0, "est_mb": 0.0})
        d["n"] += 1
        d["est_mb"] += float(r.get("expected_size_mb") or 0)
    return {"n_files": len(sel), "est_total_gb": sum(d["est_mb"] for d in by.values()) / 1e3,
            "by_role": {k: {"n": v["n"], "est_gb": v["est_mb"] / 1e3} for k, v in sorted(by.items())}}


# ------------------------------------------------------------------------------------------ ledger

class Ledger:
    """Append-only JSONL. Never rewritten; state is recovered by replaying it."""

    def __init__(self, path: Path):
        self.path = path

    def append(self, event: str, slide_id: str, **kw) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"ts": datetime.now(timezone.utc).isoformat(), "event": event, "slide_id": slide_id, **kw}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def done_ids(self) -> set[str]:
        out: set[str] = set()
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue  # a torn last line from an interrupted run is ignored
                if r.get("event") == "done":
                    out.add(r["slide_id"])
        return out


# -------------------------------------------------------------------------------------- transports

def kaggle_transport(spec: dict, part: Path, resume_from: int) -> None:  # pragma: no cover - network
    """Kaggle CLI: no byte-level resume (restarts this file). Handles the CLI's optional .zip wrapping."""
    if shutil.which("kaggle") is None:
        raise DownloadError("kaggle CLI not found (pip install kaggle; token in ~/.kaggle/kaggle.json)")
    scratch = part.parent / f".kaggle_tmp_{spec['slide_id']}"
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(kaggle_command(spec, str(scratch)), check=True)
        got = scratch / f"{spec['slide_id']}.tiff"
        zipped = scratch / f"{spec['slide_id']}.tiff.zip"
        if not got.exists() and zipped.exists():
            with zipfile.ZipFile(zipped) as z:
                z.extract(f"{spec['slide_id']}.tiff", scratch)
        if not got.exists():
            raise DownloadError(f"kaggle CLI produced no {got.name}")
        if part.exists():
            part.unlink()  # our own stale temp file, never a finished slide
        os.replace(got, part)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def make_http_transport(base_url: str) -> Transport:  # pragma: no cover - network
    def http_transport(spec: dict, part: Path, resume_from: int) -> None:
        import urllib.request

        req = urllib.request.Request(f"{base_url.rstrip('/')}/{spec['slide_id']}.tiff")
        if resume_from:
            req.add_header("Range", f"bytes={resume_from}-")
        with urllib.request.urlopen(req, timeout=120) as resp:
            mode = "ab" if resume_from and getattr(resp, "status", 200) == 206 else "wb"
            with open(part, mode) as fh:
                shutil.copyfileobj(resp, fh, 1 << 20)
    return http_transport


# ------------------------------------------------------------------------------------- one file

def quarantine(path: Path, qdir: Path, reason: str) -> Path:
    qdir.mkdir(parents=True, exist_ok=True)
    dest = qdir / (path.name.replace(".part", "") + f".{int(time.time())}.bad")
    i = 0
    while dest.exists():
        i += 1
        dest = qdir / (path.name.replace(".part", "") + f".{int(time.time())}.{i}.bad")
    os.replace(path, dest)
    return dest


def fetch_one(row: dict, root: Path, transport: Transport, ledger: Ledger, qdir: Path, *, retries: int = 3,
              backoff: float = 5.0, sleep: Callable[[float], None] = time.sleep) -> str:
    """Returns one of: skipped_exists | done | quarantined | failed. Never touches an existing destination."""
    sid = row["slide_id"]
    dest = root / row["source_relative_path"]
    if dest.exists():
        ledger.append("skipped_exists", sid, size=dest.stat().st_size)
        return "skipped_exists"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last = ""
    for attempt in range(1, retries + 1):
        resume = part.stat().st_size if part.exists() else 0
        ledger.append("start", sid, attempt=attempt, resume_from=resume)
        try:
            transport({**row, "remote_file": remote_file(row)}, part, resume)
            if not part.exists():
                raise DownloadError("transport returned without producing the .part file")
        except Exception as exc:  # noqa: BLE001 - any transport failure is retried; the .part stays for resume
            last = repr(exc)[:300]
            ledger.append("attempt_failed", sid, attempt=attempt, error=last)
            if attempt < retries:
                sleep(backoff * 2 ** (attempt - 1))
            continue
        size = part.stat().st_size
        ok_size, msg_size = check_size(size, row)
        ok_hdr, msg_hdr, dims = check_tiff_header(part)
        sha = sha256_file(part)
        expected = (row.get("sha256_expected") or "").strip().lower()
        ok_sha = (not expected) or sha == expected
        if ok_size and ok_hdr and ok_sha:
            if dest.exists():  # appeared meanwhile: never overwrite
                ledger.append("skipped_exists", sid, size=dest.stat().st_size)
                return "skipped_exists"
            os.replace(part, dest)  # atomic, only after verification
            ledger.append("done", sid, size=size, sha256=sha, sha256_verified=bool(expected), dims=dims, attempts=attempt)
            return "done"
        reason = "; ".join(m for ok, m in ((ok_size, msg_size), (ok_hdr, msg_hdr),
                                           (ok_sha, f"sha256 {sha} != expected {expected}")) if not ok)
        q = quarantine(part, qdir, reason)
        ledger.append("quarantined", sid, reason=reason, size=size, sha256=sha, quarantined_to=str(q))
        return "quarantined"
    ledger.append("failed", sid, error=last, attempts=retries)
    return "failed"


# ------------------------------------------------------------------------------------------- main

def print_plan(sel: list[dict], root: Path, args, out=print) -> None:
    s = plan_summary(sel)
    out(f"PANDA download plan ({'EXECUTE' if args.execute else 'DRY-RUN: nothing is downloaded, no network'})")
    out(f"  competition : {COMPETITION}")
    out(f"  destination : {root / RAW_REL}")
    out(f"  files       : {s['n_files']} still missing (role={args.role}, limit={args.limit})")
    for k, v in s["by_role"].items():
        out(f"    {k:5s}: {v['n']:5d} files, ~{v['est_gb']:.1f} GB (ESTIMATE, class-mean sizes)")
    out(f"  total       : ~{s['est_total_gb']:.1f} GB (ESTIMATE); needs >= {s['est_total_gb'] * DISK_MARGIN:.1f} GB free")
    out("  commands (one per file, transport=%s):" % args.transport)
    show = sel if (args.print_all or len(sel) <= 6) else sel[:4] + [None] + sel[-1:]
    for r in show:
        if r is None:
            out(f"    ... ({len(sel) - 5} more) ...")
        elif args.transport == "kaggle":
            out("    " + shlex.join(kaggle_command(r, "<scratch>")) + f"   # then verify + mv -> {r['source_relative_path']}")
        else:
            out(f"    GET {args.base_url}/{r['slide_id']}.tiff (Range resume) -> {r['source_relative_path']}.part")
    out("  DATA action, not a GPU action. Add --execute to run it.")


def main(argv=None, *, transport: Transport | None = None, sleep: Callable[[float], None] = time.sleep,
         disk_free: Callable[[Path], int] | None = None, env=None, out=print) -> int:
    env = os.environ if env is None else env
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=None, help=f"missing manifest (default: $EAF_WSI_ROOT/{MANIFEST_REL})")
    ap.add_argument("--role", choices=("test", "train", "all"), default="all")
    ap.add_argument("--limit", type=int, default=None, help="download at most N files")
    ap.add_argument("--dry-run", action="store_true", help="print the plan only (this is the default)")
    ap.add_argument("--execute", action="store_true", help="actually download (required)")
    ap.add_argument("--transport", choices=("kaggle", "http"), default="kaggle")
    ap.add_argument("--base-url", default=None, help="http transport: base URL serving <slide_id>.tiff (Range supported)")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--backoff", type=float, default=5.0, help="seconds; doubled after each failed attempt")
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--quarantine-dir", default=None)
    ap.add_argument("--print-all", action="store_true", help="dry-run: print every command")
    args = ap.parse_args(argv)
    if args.execute and args.dry_run:
        out("--execute and --dry-run are mutually exclusive")
        return 2
    root_s = env.get("EAF_WSI_ROOT")
    if not root_s:
        out("REFUSING: EAF_WSI_ROOT is not set")
        return 2
    root = Path(root_s).expanduser()
    if not root.is_dir():
        out(f"REFUSING: EAF_WSI_ROOT={root} is not a directory")
        return 2
    manifest = Path(args.manifest) if args.manifest else root / MANIFEST_REL
    if not manifest.is_file():
        out(f"REFUSING: missing manifest {manifest} (run scripts/evaluation/prepare_panda_readiness.py first)")
        return 2
    if args.transport == "http" and not args.base_url:
        out("REFUSING: --transport http needs --base-url")
        return 2
    rows = read_manifest(manifest)
    sel = select_rows(rows, args.role, args.limit, root)
    if not args.execute:
        print_plan(sel, root, args, out)
        return 0
    summary = plan_summary(sel)
    need = summary["est_total_gb"] * 1e9 * DISK_MARGIN
    free = (disk_free or (lambda p: shutil.disk_usage(p).free))(root)
    if free < need:
        out(f"REFUSING: free disk {free / 1e9:.1f} GB < {need / 1e9:.1f} GB (= estimated {summary['est_total_gb']:.1f} GB x {DISK_MARGIN})")
        return 3
    if transport is None:
        transport = make_http_transport(args.base_url) if args.transport == "http" else kaggle_transport
        if args.transport == "kaggle" and not (Path("~/.kaggle/kaggle.json").expanduser().is_file()
                                               or (env.get("KAGGLE_USERNAME") and env.get("KAGGLE_KEY"))):
            out("REFUSING: no Kaggle credentials (~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY)")
            return 4
    ledger = Ledger(Path(args.ledger) if args.ledger else root / LEDGER_REL)
    qdir = Path(args.quarantine_dir) if args.quarantine_dir else root / QUARANTINE_REL
    print_plan(sel, root, args, out)
    counts: dict[str, int] = {}
    for r in sel:
        res = fetch_one(r, root, transport, ledger, qdir, retries=args.retries, backoff=args.backoff, sleep=sleep)
        counts[res] = counts.get(res, 0) + 1
        out(f"{r['slide_id']}: {res}")
    out(f"summary: {json.dumps(counts, sort_keys=True)}")
    return 0 if not (counts.get("failed") or counts.get("quarantined")) else 1


if __name__ == "__main__":
    raise SystemExit(main())

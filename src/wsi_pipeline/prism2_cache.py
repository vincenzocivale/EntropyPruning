"""Names and the Full-vs-Tile-EAF pairing audit of the PRISM2 Virchow2 tile caches (224 px @ 0.5 mpp).

Layout under ``$EAF_WSI_ROOT/caches/tile_eaf/<cache_key>/``:
  virchow2@224px_0.5mpp/                          Full Virchow2 CLS (1280-d, fp16)    + _coords/ (make_prism2_coords.py)
  virchow2__pruned_src02_keep15@224px_0.5mpp/     Tile-EAF Virchow2 CLS (1280-d, fp16)
both written in ONE WSI read by scripts/features/cache_tile_dual.py, so the coordinates must be identical.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .numpy_store import read_array, read_metadata

GRID = "224px_0.5mpp"
FULL_DIR = f"virchow2@{GRID}"
EAF_DIR = f"virchow2__pruned_src02_keep15@{GRID}"
REP_FULL, REP_EAF = "prism2__virchow2_full", "prism2__virchow2_eaf_src02_keep15"  # caches/wsi_eaf/<key>/<rep>/
DIM = 1280


def pairing_audit(full_dir: Path, eaf_dir: Path, *, deep: bool = False) -> dict:
    """One-to-one check of the two caches: same slide set, both complete, identical coords, (N, 1280) fp16 embeddings.

    ``deep`` also reads every embedding and checks it is finite (reads the whole cache)."""
    ids = {a: {p.name.removesuffix(".npyd") for p in Path(d).glob("*.npyd")} for a, d in (("full", full_dir), ("eaf", eaf_dir))}
    problems: list[str] = [f"{s}: only in {a}" for a, b in (("full", "eaf"), ("eaf", "full")) for s in sorted(ids[a] - ids[b])]
    n_tiles = 0
    for sid in sorted(ids["full"] & ids["eaf"]):
        paths = {"full": Path(full_dir) / f"{sid}.npyd", "eaf": Path(eaf_dir) / f"{sid}.npyd"}
        if not all(read_metadata(p).get("complete") for p in paths.values()):
            problems.append(f"{sid}: incomplete")
            continue
        coords = {a: read_array(p, "coords") for a, p in paths.items()}
        if not np.array_equal(coords["full"], coords["eaf"]):
            problems.append(f"{sid}: coords differ")
        for a, p in paths.items():
            emb = read_array(p, "tile_embeddings", mmap=True)
            if emb.shape != (len(coords[a]), DIM) or emb.dtype != np.float16:
                problems.append(f"{sid}: {a} embeddings {emb.dtype}{emb.shape}, expected float16 ({len(coords[a])}, {DIM})")
            elif deep and not np.isfinite(emb).all():
                problems.append(f"{sid}: {a} embeddings not finite")
        n_tiles += len(coords["full"])
    return {"ok": not problems, "n_full": len(ids["full"]), "n_eaf": len(ids["eaf"]),
            "n_paired": len(ids["full"] & ids["eaf"]), "n_tiles": n_tiles, "deep": deep, "problems": problems[:50],
            "n_problems": len(problems)}


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Pairing audit of the PRISM2 Full / Tile-EAF Virchow2 tile caches")
    ap.add_argument("--cache-key", required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--deep", action="store_true", help="read all embeddings (finite check)")
    args = ap.parse_args(argv)
    base = args.data_root / "caches/tile_eaf" / args.cache_key
    report = pairing_audit(base / FULL_DIR, base / EAF_DIR, deep=args.deep)
    (base / FULL_DIR / "pairing_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "problems"}), *report["problems"][:10], sep="\n")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

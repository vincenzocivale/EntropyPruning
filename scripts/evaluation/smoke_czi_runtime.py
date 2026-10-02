#!/usr/bin/env python
"""CPU smoke: open real SURGEN CZI slides in the CURRENT interpreter and check that this repo's metadata
interpretation (src.wsi_pipeline.czi_reader) equals the one TRIDENT's CZIWSI uses (width/height from the total
bounding rectangle, origin, MPP = mean(X, Y scaling Distance) * 1e6). Metadata + one tiny thumbnail only: no tile
extraction, no GPU. Run before any SURGEN GPU job:

    export EAF_WSI_ROOT=<path-to-WSI-store> TRIDENT_REPO=<TRIDENT checkout>
    python scripts/evaluation/smoke_czi_runtime.py            # exit 0 = interpretations agree on every sampled slide
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.wsi_pipeline.cpu_only import enforce_cpu_only  # noqa: E402

enforce_cpu_only()

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

from src.wsi_pipeline import czi_reader  # noqa: E402

QUANTILES = (0.0, 0.25, 0.5, 0.75, 1.0)
REL_TOL = 1e-9


def pick_slides(manifest_rows, quantiles=QUANTILES):
    """Deterministic sample of readable slides by pixel count (smallest, quartiles, largest)."""
    rows = sorted((r for r in manifest_rows if str(r.get("readable")).lower() == "true"),
                  key=lambda r: (int(r["width"]) * int(r["height"]), r["slide_id"]))
    if not rows:
        return []
    idx = sorted({min(int(round(q * (len(rows) - 1))), len(rows) - 1) for q in quantiles})
    return [rows[i] for i in idx]


def compare(ours: dict, trident: dict) -> dict:
    """Pure comparison of the two interpretations; every field reported, ok only if all agree."""
    mpp_t = trident.get("mpp")
    mpp_o = None
    if ours.get("mpp_x") is not None and ours.get("mpp_y") is not None:
        mpp_o = (ours["mpp_x"] + ours["mpp_y"]) / 2.0
    elif ours.get("mpp") is not None:
        mpp_o = ours["mpp"]
    checks = {
        "width_equal": ours.get("width") == trident.get("width"),
        "height_equal": ours.get("height") == trident.get("height"),
        "origin_equal": (ours.get("origin_x"), ours.get("origin_y")) == (trident.get("x0"), trident.get("y0")),
        "mpp_equal": (mpp_o is not None and mpp_t is not None and math.isclose(mpp_o, mpp_t, rel_tol=REL_TOL)),
    }
    return {**checks, "mpp_ours": mpp_o, "mpp_trident": mpp_t, "ok": all(checks.values())}


def trident_view(path, trident_repo):
    sys.path.insert(0, str(trident_repo))
    from trident.wsi_objects.CZIWSI import CZIWSI  # TRIDENT's own CZI interpretation

    w = CZIWSI(slide_path=str(path), lazy_init=True)
    try:
        w._lazy_initialize()
        return {"width": int(w.width), "height": int(w.height), "mpp": float(w.mpp), "mag": w.mag,
                "x0": int(w._x0), "y0": int(w._y0), "level_count_trident_synthetic": int(w.level_count)}
    finally:
        w.release()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=os.environ.get("EAF_WSI_ROOT"))
    ap.add_argument("--trident-repo", default=os.environ.get("TRIDENT_REPO"))
    ap.add_argument("--manifest", default=None, help="default: <root>/manifests/pathobench_readiness_v1/surgen/surgen_manifest.csv")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    if not a.root or not a.trident_repo:
        ap.error("EAF_WSI_ROOT and TRIDENT_REPO (TRIDENT checkout) are required")
    root = Path(a.root)
    if not czi_reader.backend_available():
        print("pylibCZIrw NOT importable in this interpreter:", czi_reader.INSTALL_HINT)
        return 2
    man = Path(a.manifest) if a.manifest else root / "manifests/pathobench_readiness_v1/surgen/surgen_manifest.csv"
    with open(man, newline="") as fh:
        rows = list(csv.DictReader(fh))
    sample = pick_slides(rows)
    results = []
    for r in sample:
        p = root / r["raw_path"]
        ours = czi_reader.read_czi_metadata(p)
        tv = trident_view(p, a.trident_repo)
        cmp_ = compare(ours, tv)
        thumb = czi_reader.read_thumbnail(p)
        results.append({"slide_id": r["slide_id"], "width": ours["width"], "height": ours["height"],
                        "mpp": cmp_["mpp_ours"], "n_levels_real_czi": ours["n_levels"], "n_scenes": ours.get("n_scenes"),
                        "trident_mag": tv["mag"], "trident_levels_synthetic": tv["level_count_trident_synthetic"],
                        "thumbnail_shape": list(thumb.shape), "thumbnail_nonblank": bool(thumb.max() > thumb.min()),
                        **{k: cmp_[k] for k in ("width_equal", "height_equal", "origin_equal", "mpp_equal", "ok")}})
    ok = bool(results) and all(r["ok"] and r["thumbnail_nonblank"] for r in results)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(a.out_dir) if a.out_dir else root / "results/audits/czi_runtime_smoke" / ts
    out.mkdir(parents=True, exist_ok=False)
    with open(out / "czi_runtime_smoke.csv", "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0].keys()) if results else ["slide_id"])
        w.writeheader()
        w.writerows(results)
    (out / "RUN_COMPLETE.json").write_text(json.dumps({
        "status": "complete" if ok else "failed", "completed_utc": datetime.now(timezone.utc).isoformat(), "cpu_only": True,
        "gpu_used": False, "extraction_run": False, "n_slides": len(results), "all_interpretations_agree": ok,
        "backend_versions": czi_reader.backend_versions(), "note": "TRIDENT's synthetic power-of-2 pyramid differs from the real CZI "
        "levels by design; only width/height/origin/MPP are compared"}, indent=2, default=str))
    print(json.dumps({"out_dir": str(out), "ok": ok, "n_slides": len(results)}, indent=2))
    for r in results:
        print(r["slide_id"], r["width"], "x", r["height"], "mpp", round(r["mpp"], 5), "ok" if r["ok"] else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

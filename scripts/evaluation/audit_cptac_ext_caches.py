#!/usr/bin/env python
"""Completeness of every ``cptac_v1_ext`` arm cache against the expected slides (``manifests/cptac_v1_ext/slides.csv``), CPU only.

Per arm: slides present / expected, and EVERY missing slide with the reason recorded by the producer (cache manifest ``status``/``error`` or
the baseline ``selection.csv`` status; ``no_record`` when the producer wrote nothing). Writes ``manifests/cptac_v1_ext/cache_completeness.json``.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

ARMS_BUDGETS = (25, 100, 400)


def arm_table(root: Path) -> dict:
    d, t = root / "caches/wsi_eaf/cptac_v1_ext", root / "caches/tile_eaf/cptac_v1_ext"
    arms = {"tile_full_conch_v15": (t / "conch_v15", "tile"), "tile_eaf_src02_keep15": (t / "conch_v15__pruned_src02_keep15", "tile"),
            "A_full_titan": (d / "titan", "wsi"), "B_eaf_src01_keep15": (d / "src01_keep15", "wsi")}
    for k in ARMS_BUDGETS:
        arms[f"C_eagle_orig_k{k}"] = (d / f"bl__eagle__k{k}_virchow2__none__meanpool", "wsi")
        arms[f"D_eagle_v2eaf_k{k}"] = (d / f"bl__eagle__k{k}_virchow2eaf__tile__meanpool", "wsi")
    return arms


def _complete(kind: str, cache: Path, sid: str) -> bool:
    p = cache / f"{sid}.npyd"
    try:
        if kind == "tile":
            return (p / "metadata.json").is_file()
        return bool(json.loads((p / "metadata.json").read_text()).get("complete", False)) and (p / "slide_embedding.npy").is_file()
    except (OSError, ValueError):
        return False


def audit(root: Path) -> dict:
    expected = [r["slide_id"] for r in csv.DictReader(open(root / "manifests/cptac_v1_ext/slides.csv"))]
    out = {}
    for name, (cache, kind) in arm_table(root).items():
        have = {s for s in expected if cache.is_dir() and _complete(kind, cache, s)}
        missing = [s for s in expected if s not in have]
        rec: dict = {}
        for f, key in (("manifest.csv", "status"), ("selection.csv", "status")):
            if (cache / f).is_file():
                last = {r["slide_id"]: r for r in csv.DictReader(open(cache / f))}
                rec.update({s: " ".join(x for x in (last[s].get(key, ""), last[s].get("error", "") or "") if x)[:200] for s in missing if s in last})
        out[name] = {"cache_dir": str(cache), "present": len(have), "expected": len(expected), "n_missing": len(missing),
                     "missing": {s: rec.get(s, "no_record") for s in missing}}
    return out


def main() -> int:
    root = Path(os.environ["EAF_WSI_ROOT"])
    res = audit(root)
    (root / "manifests/cptac_v1_ext/cache_completeness.json").write_text(json.dumps(res, indent=1))
    for name, r in res.items():
        print(f"{name:26s} {r['present']:5d} / {r['expected']}  missing {r['n_missing']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

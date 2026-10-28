#!/usr/bin/env python
"""Build CAMELYON16/17 manifests (CPU, no torch): slides.csv, TRIDENT custom list, labels/tasks/folds, lesion strata.

    python scripts/data/build_camelyon_manifests.py --dataset camelyon16 --out $EAF_WSI_ROOT/manifests/camelyon16_v1
    python scripts/data/build_camelyon_manifests.py --dataset camelyon17 --labelled-only --out $EAF_WSI_ROOT/manifests/camelyon17_v1

Writes into --out:
  slides.csv               slide_id,wsi_path,case_id,cohort      (input of eaf.py cache tile / helpers)
  trident_custom_list.csv  wsi                                    (TRIDENT --custom_list_of_wsis, relative to raw/images)
  labels.csv               slide_id,patient_id,center,split,lesion,binary,has_annotation,lesion_idx[,fold_s42..s46]
  annotation_strata.csv    per annotated slide: n_lesions, tumour area (mm^2), largest lesion (um), TNM size class
  manifest_provenance.json
C17 folds: patient-grouped stratified 5-fold (stratified on the 4-class label), seeds 42..46 (repeated CV).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402

from src.wsi_pipeline import camelyon as cam  # noqa: E402

SEEDS = (42, 43, 44, 45, 46)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=("camelyon16", "camelyon17"), required=True)
    ap.add_argument("--data-root", type=Path, default=Path(os.environ.get("EAF_WSI_ROOT", "")))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--labelled-only", action="store_true", help="C17: only the 500 labelled training slides")
    ap.add_argument("--expected", type=int, default=0, help="fail unless exactly this many slides are on disk")
    a = ap.parse_args(argv)
    key = f"{a.dataset}_v1"
    raw = a.data_root / "datasets/downstream/wsi_level" / key / "raw"
    imgs = raw / "images"
    on_disk = sorted(p.name for p in imgs.glob("*.tif"))  # in-flight aws temporaries are not *.tif
    labels = cam.c16_labels(raw) if a.dataset == "camelyon16" else cam.c17_labels(raw, on_disk)
    if a.labelled_only:
        labels = [s for s in labels if s.lesion]
    missing = [s.slide_id for s in labels if f"{s.slide_id}.tif" not in set(on_disk)]
    if missing:
        raise SystemExit(f"{len(missing)} labelled slides not on disk (download incomplete?): {missing[:5]}")
    if a.expected and len(labels) != a.expected:
        raise SystemExit(f"expected {a.expected} slides, got {len(labels)}")
    a.out.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({"slide_id": [s.slide_id for s in labels], "wsi_path": [str(imgs / f"{s.slide_id}.tif") for s in labels],
                  "case_id": [s.patient_id for s in labels], "cohort": a.dataset}).to_csv(a.out / "slides.csv", index=False)
    pd.DataFrame({"wsi": [f"{s.slide_id}.tif" for s in labels]}).to_csv(a.out / "trident_custom_list.csv", index=False)

    order = cam.C16_LABELS if a.dataset == "camelyon16" else cam.C17_LABELS
    df = pd.DataFrame([{"slide_id": s.slide_id, "patient_id": s.patient_id, "center": s.center, "split": s.split,
                        "lesion": s.lesion, "binary": s.binary, "has_annotation": s.has_annotation,
                        "lesion_idx": order.index(s.lesion) if s.lesion else -1} for s in labels])
    if a.dataset == "camelyon17":
        lab = df[df.lesion != ""]
        for seed in SEEDS:
            f = cam.patient_grouped_folds(lab.lesion.tolist(), lab.patient_id.tolist(), seed=seed)
            df.loc[lab.index, f"fold_s{seed}"] = f
            df[f"fold_s{seed}"] = df[f"fold_s{seed}"].astype("Int64")
    df.to_csv(a.out / "labels.csv", index=False)

    # annotation strata (lesion size from the polygons; mpp read from the slide)
    import openslide

    rows = []
    for s in labels:
        if not s.has_annotation:
            continue
        geom = cam.tumour_geometry(cam.parse_asap_xml(raw / "annotations" / f"{s.slide_id}.xml"))
        mpp = float(openslide.OpenSlide(str(imgs / f"{s.slide_id}.tif")).properties.get("openslide.mpp-x", "nan"))
        diam = cam.max_diameter_um(geom, mpp)
        rows.append({"slide_id": s.slide_id, "lesion": s.lesion, "mpp": mpp, "n_lesions": len(cam.lesion_components(geom)),
                     "tumour_area_mm2": geom.area * mpp * mpp / 1e6, "max_lesion_diameter_um": diam,
                     "tnm_size_class_from_polygons": cam.tnm_size_class(diam),
                     "c16_non_exhaustive": s.slide_id in cam.C16_NON_EXHAUSTIVE})
    pd.DataFrame(rows).to_csv(a.out / "annotation_strata.csv", index=False)

    counts = df.groupby(["split", "lesion"]).size().reset_index(name="n").to_dict("records")
    (a.out / "manifest_provenance.json").write_text(json.dumps({
        "utc": datetime.now(timezone.utc).isoformat(), "dataset": a.dataset, "cache_key": key, "raw": str(raw),
        "n_slides": len(labels), "n_on_disk": len(on_disk), "labelled_only": a.labelled_only, "counts": counts,
        "n_annotated": len(rows), "fold_seeds": list(SEEDS) if a.dataset == "camelyon17" else None,
        "split_rule": "official: C16 train=normal_*/tumor_*, test=test_*; C17 labelled = patients 000-099",
    }, indent=2))
    print(json.dumps({"n_slides": len(labels), "n_annotated": len(rows), "counts": counts}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

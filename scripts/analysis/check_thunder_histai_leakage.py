#!/usr/bin/env python
"""Leakage audit: THUNDER SPIDER datasets vs the HISTAI EAF training corpus (CPU only, read-only).

SPIDER (HistAI, arXiv:2503.02876) is built from HISTAI slides: the HISTAI dataset paper
(arXiv:2505.12120, Sec. 3) says SPIDER "utilizes slides from the HISTAI dataset". EAF trains on
unlabeled HISTAI slides (manifest ``slides.csv``), so SPIDER test patches may come from slides
the EAF forecaster/distillation saw.

What this script does, per ``spider_*`` dataset and THUNDER split (train / val / test):
  * parses the SPIDER slide IDs from the THUNDER split file (``<split>/<class>/<slide_id>/<patch>``);
  * counts patches and slides, and checks that the THUNDER splits are slide-disjoint;
  * reports how many EAF-corpus slides/cases come from the organ-matched HISTAI cohorts (exposure);
  * if a SPIDER->HISTAI mapping CSV is given (``--mapping-csv``; columns ``spider_dataset,
    spider_slide_id`` plus ``histai_slide_id`` and/or ``histai_case_id``), it reports exact slide- and
    case-level overlap with the EAF corpus. Without such a mapping the verdict is ``undeterminable``:
    SPIDER slide IDs (``slide_0006``) are anonymised per-dataset indices and share no namespace with
    HISTAI ``case_XXXX`` IDs, so numeric coincidences are NOT treated as matches.

Writes JSON to ``--out`` (default: stdout). Exit code 0 whatever the verdict.

  python scripts/analysis/check_thunder_histai_leakage.py --out /path/to/leakage.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # nothing here needs a GPU

SPIDER_DATASETS = ("spider_breast", "spider_colorectal", "spider_skin", "spider_thorax")
# Organ-matched HISTAI cohorts (HISTAI public dataset names).
ORGAN_COHORTS = {
    "spider_breast": ("HISTAI-breast",),
    "spider_colorectal": ("HISTAI-colorectal-b1", "HISTAI-colorectal-b2"),
    "spider_skin": ("HISTAI-skin-b1", "HISTAI-skin-b2"),
    "spider_thorax": ("HISTAI-thorax",),
}
SPLITS = ("train", "val", "test")
DEFAULT_MANIFEST = "datasets/pretraining/histai_eaf_wsi_v1/manifests/conch_v15_complete_v1/slides.csv"


def default_thunder_datasets() -> Path:
    base = os.environ.get("THUNDER_BASE_DATA_FOLDER")
    if base:
        return Path(base) / "datasets"
    root = os.environ.get("EAF_WSI_ROOT", "/data2/home/vcivale/data/WSI")
    return Path(root).parent / "thunder-tiles" / "datasets"


def slide_of(image_path: str) -> str:
    """``center_crop/<split>/<class>/<slide_id>/<patch>.png`` -> ``<slide_id>``."""
    parts = Path(image_path).parts
    if len(parts) < 2:
        raise ValueError(f"unexpected SPIDER image path: {image_path!r}")
    return parts[-2]


def load_split_slides(split_json: Path) -> dict[str, dict]:
    data = json.loads(split_json.read_text())
    out = {}
    for split in SPLITS:
        images = data.get(split, {}).get("images", [])
        slides = defaultdict(int)
        for p in images:
            slides[slide_of(p)] += 1
        out[split] = {"n_patches": len(images), "slides": dict(slides)}
    return out


def load_manifest(path: Path) -> tuple[set[str], set[tuple[str, str]], dict[str, dict]]:
    slide_ids, cases = set(), set()
    by_cohort: dict[str, dict] = defaultdict(lambda: {"slides": 0, "cases": set()})
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            slide_ids.add(row["slide_id"])
            cases.add((row["cohort"], row["case_id"]))
            by_cohort[row["cohort"]]["slides"] += 1
            by_cohort[row["cohort"]]["cases"].add(row["case_id"])
    return slide_ids, cases, {k: {"slides": v["slides"], "cases": len(v["cases"])} for k, v in by_cohort.items()}


def load_mapping(path: Path) -> dict[tuple[str, str], dict]:
    mapping = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            mapping[(row["spider_dataset"], row["spider_slide_id"])] = row
    return mapping


def audit(thunder_datasets: Path, manifest: Path, datasets, mapping_csv: Path | None) -> dict:
    eaf_slides, eaf_cases, cohort_counts = load_manifest(manifest)
    mapping = load_mapping(mapping_csv) if mapping_csv else None
    report = {
        "thunder_datasets": str(thunder_datasets),
        "manifest": str(manifest),
        "eaf_corpus": {"n_slides": len(eaf_slides), "n_cases": len(eaf_cases), "by_cohort": cohort_counts},
        "mapping_csv": str(mapping_csv) if mapping_csv else None,
        "provenance": "HISTAI dataset paper (arXiv:2505.12120, Sec. 3): SPIDER 'utilizes slides from the HISTAI dataset'.",
        "datasets": {},
    }
    any_overlap, all_mapped = False, mapping is not None
    for ds in datasets:
        split_json = thunder_datasets / "data_splits" / f"{ds}.json"
        if not split_json.exists():
            report["datasets"][ds] = {"error": f"missing {split_json}"}
            all_mapped = False
            continue
        splits = load_split_slides(split_json)
        slide_sets = {s: set(v["slides"]) for s, v in splits.items()}
        cross = {f"{a}&{b}": len(slide_sets[a] & slide_sets[b])
                 for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]}
        cohorts = ORGAN_COHORTS.get(ds, ())
        entry = {
            "organ_matched_histai_cohorts": list(cohorts),
            "eaf_exposure": {c: cohort_counts.get(c, {"slides": 0, "cases": 0}) for c in cohorts},
            "thunder_split_slide_intersections": cross,
            "has_raw_spider_metadata": (thunder_datasets / ds / "metadata.json").exists(),
            "splits": {},
        }
        for split in SPLITS:
            sl = slide_sets[split]
            s_entry = {"n_patches": splits[split]["n_patches"], "n_slides": len(sl)}
            if mapping is not None:
                hit_slides, hit_cases, hit_patches, unmapped = set(), set(), 0, 0
                for sid in sl:
                    row = mapping.get((ds, sid))
                    if row is None:
                        unmapped += 1
                        continue
                    hs, hc = row.get("histai_slide_id") or "", row.get("histai_case_id") or ""
                    hcoh = row.get("histai_cohort") or ""
                    slide_hit = bool(hs) and hs in eaf_slides
                    case_hit = bool(hc) and any((c, hc) in eaf_cases for c in ((hcoh,) if hcoh else cohorts))
                    if slide_hit:
                        hit_slides.add(sid)
                    if case_hit or slide_hit:
                        hit_cases.add(sid)
                        hit_patches += splits[split]["slides"][sid]
                s_entry.update({
                    "n_slides_unmapped": unmapped,
                    "n_slides_in_eaf_corpus_slide_level": len(hit_slides),
                    "n_slides_in_eaf_corpus_case_level": len(hit_cases),
                    "n_patches_from_overlapping_cases": hit_patches,
                    "frac_patches_from_overlapping_cases": hit_patches / max(1, splits[split]["n_patches"]),
                })
                any_overlap |= bool(hit_cases)
                all_mapped &= unmapped == 0
            entry["splits"][split] = s_entry
        report["datasets"][ds] = entry
    if mapping is None:
        report["mapping_available"] = False
        report["verdict"] = "undeterminable"
        report["reason"] = ("No SPIDER->HISTAI slide/case mapping: SPIDER IDs are anonymised per-dataset "
                            "indices (slide_NNNN), HISTAI public metadata has no SPIDER field. Provenance "
                            "says SPIDER uses HISTAI slides, so overlap is plausible but unquantified.")
    else:
        report["mapping_available"] = True
        report["verdict"] = "overlap" if any_overlap else ("no_overlap" if all_mapped else "no_overlap_among_mapped")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thunder-datasets", type=Path, default=None,
                    help="THUNDER datasets dir (default: $THUNDER_BASE_DATA_FOLDER/datasets or "
                         "dirname($EAF_WSI_ROOT)/thunder-tiles/datasets)")
    ap.add_argument("--manifest", type=Path, default=None, help=f"EAF corpus slides.csv (default: $EAF_WSI_ROOT/{DEFAULT_MANIFEST})")
    ap.add_argument("--datasets", nargs="+", default=list(SPIDER_DATASETS))
    ap.add_argument("--mapping-csv", type=Path, default=None,
                    help="optional SPIDER->HISTAI map: spider_dataset,spider_slide_id,histai_slide_id,histai_case_id[,histai_cohort]")
    ap.add_argument("--out", type=Path, default=None, help="JSON output path (default: stdout)")
    args = ap.parse_args(argv)
    thunder = args.thunder_datasets or default_thunder_datasets()
    manifest = args.manifest or Path(os.environ.get("EAF_WSI_ROOT", "/data2/home/vcivale/data/WSI")) / DEFAULT_MANIFEST
    report = audit(thunder, manifest, args.datasets, args.mapping_csv)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
        print(f"verdict={report['verdict']} -> {args.out}", file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

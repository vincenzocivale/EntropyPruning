#!/usr/bin/env python
"""CPU-only audit of the materialized paired Full <-> EAF slide embeddings (read-only on caches/splits)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.wsi_pipeline.cpu_only import enforce_cpu_only  # noqa: E402

enforce_cpu_only()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import numpy as np  # noqa: E402

from src.wsi_pipeline.repr_analysis_io import load_paired_embeddings  # noqa: E402
from src.wsi_pipeline.repr_geometry import DATASETS, read_panel_splits, write_csv_exclusive  # noqa: E402

FROZEN_SHA_PREFIX = "507d480e"


def audit_dataset(root: Path, key: str, split_dir: str, pe=None) -> dict:
    pe = pe or load_paired_embeddings(key, root)
    splits = read_panel_splits(root, split_dir)
    ids = pe.slide_ids
    in_split = [s in splits for s in ids]
    nt = pe.n_tiles
    known = nt[nt >= 0]
    nF, nE = np.linalg.norm(pe.full, axis=1), np.linalg.norm(pe.eaf, axis=1)
    sF, sE = pe.full.std(0), pe.eaf.std(0)
    prov_path = root / "caches" / "wsi_eaf" / key / "src01_keep15" / "export_provenance.json"
    prov = json.loads(prov_path.read_text()) if prov_path.is_file() else {}
    case_ids = {splits[s] for s in ids if s in splits}
    q = (lambda a, p: float(np.percentile(a, p))) if len(known) else (lambda a, p: None)
    shas = pe.provenance["eaf_checkpoint_sha256"]
    row = dict(
        dataset=key, n_slides_full=len(ids), n_slides_eaf=len(ids), pairing_1to1_exact=True, dim=int(pe.full.shape[1]),
        n_slides_in_panel_splits=int(sum(in_split)), n_slides_cached_not_in_splits=int(len(ids) - sum(in_split)),
        n_split_slides_missing_from_cache=int(len(set(splits) - set(ids))), n_split_slides_total=len(splits),
        n_cases_panel_splits=len(case_ids), n_tiles_known=int(len(known)), n_tiles_unknown=int((nt < 0).sum()),
        n_tiles_min=int(known.min()) if len(known) else None, n_tiles_median=q(known, 50) if len(known) else None,
        n_tiles_max=int(known.max()) if len(known) else None,
        n_tiles_q05=q(known, 5) if len(known) else None, n_tiles_q25=q(known, 25) if len(known) else None,
        n_tiles_q75=q(known, 75) if len(known) else None, n_tiles_q95=q(known, 95) if len(known) else None,
        n_tiles_meta_vs_coords_disagree=pe.provenance["n_tiles_meta_vs_coords_disagree"],
        nonfinite_full=int((~np.isfinite(pe.full)).sum()), nonfinite_eaf=int((~np.isfinite(pe.eaf)).sum()),
        zero_norm_full=int((nF == 0).sum()), zero_norm_eaf=int((nE == 0).sum()),
        norm_mean_full=float(nF.mean()), norm_std_full=float(nF.std()), norm_mean_eaf=float(nE.mean()), norm_std_eaf=float(nE.std()),
        mean_norm_ratio_eaf_over_full=float((nE / nF).mean()),
        perdim_std_mean_full=float(sF.mean()), perdim_std_mean_eaf=float(sE.mean()),
        perdim_std_ratio_median_eaf_over_full=float(np.median(sE / np.where(sF == 0, np.nan, sF))),
        perdim_std_corr_full_eaf=float(np.corrcoef(sF, sE)[0, 1]),
        perdim_mean_abs_full=float(np.abs(pe.full.mean(0)).mean()), perdim_mean_abs_eaf=float(np.abs(pe.eaf.mean(0)).mean()),
        eaf_wsi_checkpoint_sha256_set=";".join(shas), single_frozen_sha=bool(len(shas) == 1 and shas[0].startswith(FROZEN_SHA_PREFIX)),
        exporter_wsi_distilled_sha256=(prov.get("wsi_distilled_checkpoint") or {}).get("sha256"),
        exporter_tile_checkpoint_sha256=(prov.get("tile_checkpoint") or {}).get("sha256"),
        exporter_forecaster_sha256=(prov.get("wsi_forecaster_checkpoint") or {}).get("sha256"),
        exporter_git_commit=(prov.get("repo") or {}).get("git_commit"), exporter_git_dirty=(prov.get("repo") or {}).get("git_dirty"),
        pruned_tile_cache_ref=prov.get("tile_root"), full_cache_ref=prov.get("full_root"), eaf_out_root=prov.get("out_root"),
        exporter_one_to_one_all_cohorts=prov.get("one_to_one_all_cohorts"),
    )
    return row


def run_audit(root: Path, out_dir: Path, loaded: dict | None = None) -> list:
    rows = [audit_dataset(root, k, d, (loaded or {}).get(k)) for k, d in DATASETS.items()]
    write_csv_exclusive(out_dir / "embedding_audit.csv", rows)
    with open(out_dir / "embedding_audit.json", "x") as f:
        json.dump(rows, f, indent=2)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=None, help="fresh dir (default: new results/analysis/representation_geometry/<UTC-ts>_audit)")
    a = ap.parse_args(argv)
    root = Path(os.environ["EAF_WSI_ROOT"])
    out = Path(a.out_dir) if a.out_dir else root / "results/analysis/representation_geometry" / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_audit")
    out.mkdir(parents=True, exist_ok=False)
    for r in run_audit(root, out):
        print(r["dataset"], r["n_slides_full"], r["dim"], r["single_frozen_sha"], r["n_tiles_median"])
    print(out)


if __name__ == "__main__":
    main()

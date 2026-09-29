"""Read-only disk audit of the HEST biological/spatial benchmark.

Compares what physically exists under ``$EAF_WSI_ROOT`` for the Full CONCH v1.5
(+ Full TITAN) versus the EAF final (Tile-EAF src02_keep15 + WSI-EAF src01_keep15)
representations on the prepared HEST spot dataset (protocol
``spatial_biology_hest_breast_v1``).  Registry / provenance declarations are only
used to report discrepancies against the disk.  Nothing here writes, moves or
deletes anything; no model performance is computed or used.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import zipfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

DATASET_ID = "hest_biology_hest1k_breast_v1"
EXPERIMENT_ID = "hest_biological_conch15_titan"
EXPLORATORY_EXPERIMENT_ID = "hest_biological_conch15_titan_tile_exploratory"
VARIANT_ID = "final"
SEED = 42
SPLITS = ("train", "validation", "test")
TILE_FULL_REL = "caches/spatial/{dataset}/conch_v15/tile/full.npz"
WSI_FULL_REL = "caches/spatial/{dataset}/conch_v15_titan/wsi/full.npz"
EXP_SPATIAL_REL = "caches/experiments/{exp}/{variant}/seed_{seed}/spatial"
TILE_CKPT_REL = "checkpoints/tile_eaf/distillation/tile_joint_source_keep_conch15/src02_keep15/seed_{seed}/best.pt"
WSI_CKPT_REL = "checkpoints/wsi_eaf/distillation/wsi_joint_source_keep_conch15_titan/src01_keep15/seed_{seed}/best.pt"
HEST_WSI_REL = "sources/huggingface/hest/v1.3.0/wsis"
HEST_PRETRAIN_REL = "datasets/pretraining/hest_eaf_thunder_clean_v1"
HEST_PRETRAIN_TILE_CACHE_REL = "caches/tile_eaf/hest_eaf_thunder_clean_v1"
PROGRAM_DEFINITION = (
    "evaluation.spatial.data.program_targets: expression -> per-spot counts-per-10,000 -> log1p; gene mean/std fitted on "
    "TRAIN spots only (all train cohorts pooled); a program is the mean of the standardized usable genes "
    "(present in expression and train std > 1e-12); program included iff usable/declared >= min_signature_coverage "
    "(0.8), otherwise skipped; all-programs-skipped stops the evaluation; symbols are not mapped to Ensembl."
)
LOW_LIBRARY_THRESHOLDS = (50, 100, 500)


# ----------------------------------------------------------------------------- helpers
def sha256(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_info(path: Path, with_sha: bool = False) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {"path": str(path), "exists": False}
    if path.is_dir():
        return {"path": str(path), "exists": True, "is_dir": True}
    st = path.stat()
    info: dict[str, Any] = {"path": str(path), "exists": True, "size_bytes": st.st_size, "mtime_utc": _utc(st.st_mtime)}
    if with_sha:
        info["sha256"] = sha256(path)
    return info


def _utc(ts: float) -> str:
    import datetime as dt

    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text())
    except Exception as exc:  # noqa: BLE001 - audit must not crash on a bad file
        return {"_error": f"{type(exc).__name__}: {exc}"}


def _clean(obj: Any) -> Any:
    """Make numpy / pandas values JSON serialisable (NaN -> None)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return _clean(obj.item())
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def _counts_by(series: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in series.value_counts(dropna=False).sort_index().items()}


def sample_ids_from_barcode_spot(spot_ids: Iterable[str]) -> list[str]:
    return sorted({s.split(":", 1)[0] for s in spot_ids})


# ----------------------------------------------------------------------------- spots / split
def read_spots_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def audit_split(spots: pd.DataFrame, split_json: dict | None) -> dict[str, Any]:
    """Patient-disjointness verified from the actual ids (not from the split file alone)."""
    out: dict[str, Any] = {}
    out["columns"] = list(spots.columns)
    out["duplicate_spot_ids"] = int(spots.spot_id.duplicated().sum())
    out["duplicate_slide_xy"] = int(spots.duplicated(["slide_id", "x", "y"]).sum()) if {"x", "y"} <= set(spots) else None
    out["empty_required_fields"] = {c: int((spots[c] == "").sum()) for c in ("spot_id", "slide_id", "patient_id", "split", "x", "y") if c in spots}
    p2s = spots.groupby("patient_id").split.nunique()
    s2p = spots.groupby("slide_id").patient_id.nunique()
    s2s = spots.groupby("slide_id").split.nunique()
    out["patients_in_more_than_one_split"] = sorted(p2s[p2s > 1].index)
    out["slides_with_more_than_one_patient"] = sorted(s2p[s2p > 1].index)
    out["slides_in_more_than_one_split"] = sorted(s2s[s2s > 1].index)
    per_split_patients = {s: set(spots.loc[spots.split == s, "patient_id"]) for s in SPLITS}
    per_split_slides = {s: set(spots.loc[spots.split == s, "slide_id"]) for s in SPLITS}
    out["patient_overlap_train_val"] = sorted(per_split_patients["train"] & per_split_patients["validation"])
    out["patient_overlap_train_test"] = sorted(per_split_patients["train"] & per_split_patients["test"])
    out["patient_overlap_val_test"] = sorted(per_split_patients["validation"] & per_split_patients["test"])
    out["slide_overlap_across_splits"] = sorted(
        (per_split_slides["train"] & per_split_slides["validation"])
        | (per_split_slides["train"] & per_split_slides["test"])
        | (per_split_slides["validation"] & per_split_slides["test"])
    )
    out["unexpected_split_labels"] = sorted(set(spots.split) - set(SPLITS))
    out["patient_disjoint_verified"] = bool(
        not out["patients_in_more_than_one_split"] and not out["patient_overlap_train_val"]
        and not out["patient_overlap_train_test"] and not out["patient_overlap_val_test"]
        and not out["slides_with_more_than_one_patient"] and not out["slides_in_more_than_one_split"]
        and not out["unexpected_split_labels"]
    )
    # split.json vs the actual spots table
    if split_json is None or "patient_to_split" not in (split_json or {}):
        out["split_json"] = {"present": False}
    else:
        p2s_json = split_json["patient_to_split"]
        actual = spots.drop_duplicates("patient_id").set_index("patient_id").split.to_dict()
        out["split_json"] = {
            "present": True,
            "seed": split_json.get("seed"),
            "n_patients": len(p2s_json),
            "patients_in_json_not_in_spots": sorted(set(p2s_json) - set(actual)),
            "patients_in_spots_not_in_json": sorted(set(actual) - set(p2s_json)),
            "patients_with_conflicting_split": sorted(p for p in set(actual) & set(p2s_json) if actual[p] != p2s_json[p]),
            "consistent_with_spots": bool(set(p2s_json) == set(actual) and all(actual[p] == p2s_json[p] for p in actual)),
            "split_labels_in_json": sorted(set(p2s_json.values())),
        }
    return out


def split_counts(spots: pd.DataFrame, by_cohort: bool = True) -> pd.DataFrame:
    """N patients / slides / spots per (cohort,) split."""
    rows = []
    groups: list[tuple[str, pd.DataFrame]] = [("ALL", spots)]
    if by_cohort and "cohort" in spots:
        groups += [(c, g) for c, g in spots.groupby("cohort", sort=True)]
    for cohort, g in groups:
        for split in (*SPLITS, "ALL"):
            h = g if split == "ALL" else g[g.split == split]
            rows.append(dict(cohort=cohort, split=split, n_patients=int(h.patient_id.nunique()),
                             n_slides=int(h.slide_id.nunique()), n_spots=int(len(h))))
    return pd.DataFrame(rows)


def per_slide_table(spots: pd.DataFrame) -> pd.DataFrame:
    g = spots.groupby("slide_id", sort=True)
    return pd.DataFrame({
        "slide_id": list(g.groups),
        "patient_id": g.patient_id.first().to_numpy(),
        "cohort": g.cohort.first().to_numpy() if "cohort" in spots else "",
        "split": g.split.first().to_numpy(),
        "n_spots": g.size().to_numpy(),
    })


# ----------------------------------------------------------------------------- geometry / metadata
def knn_graph_stats(xy: np.ndarray, neighbors: int = 6) -> dict[str, Any]:
    """Mirror of evaluation.spatial.metrics.spatial_edges (6-NN, edges > 2x median NN dropped)."""
    from scipy.spatial import cKDTree

    n = len(xy)
    if n < 2:
        return {"n": n, "median_nn_px": None, "n_edges": 0, "isolated_spots": n}
    dist, idx = cKDTree(xy).query(xy, k=min(neighbors + 1, n))
    cutoff = 2.0 * float(np.median(dist[:, 1]))
    edges = set()
    for i in range(n):
        for d, j in zip(dist[i, 1:], idx[i, 1:]):
            if d <= cutoff:
                edges.add((min(i, int(j)), max(i, int(j))))
    deg = np.zeros(n, dtype=int)
    for a, b in edges:
        deg[a] += 1
        deg[b] += 1
    return {"n": n, "median_nn_px": float(np.median(dist[:, 1])), "n_edges": len(edges), "isolated_spots": int((deg == 0).sum())}


def _h5ad_obs_info(path: Path) -> dict[str, Any]:
    """Barcodes, array_row/col and obsm['spatial'] straight from the h5ad (no X read)."""
    import h5py

    info: dict[str, Any] = {"path": str(path), "exists": Path(path).exists()}
    if not info["exists"]:
        return info
    try:
        with h5py.File(path, "r") as f:
            obs = f["obs"]
            index_key = obs.attrs.get("_index", "_index")
            if isinstance(index_key, bytes):
                index_key = index_key.decode()
            idx = obs[index_key][()]
            info["barcodes"] = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in idx])
            for col in ("array_row", "array_col", "pxl_col_in_fullres", "pxl_row_in_fullres", "in_tissue"):
                info[col] = np.asarray(obs[col][()]) if col in obs else None
            info["spatial"] = np.asarray(f["obsm"]["spatial"][()]) if "obsm" in f and "spatial" in f["obsm"] else None
            info["n_vars"] = int(f["X"].attrs["shape"][1]) if "shape" in f["X"].attrs else (int(f["X"].shape[1]) if hasattr(f["X"], "shape") and len(f["X"].shape) == 2 else None)
            info["has_gene_ids_col"] = "gene_ids" in f["var"]
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def _patch_info(path: Path) -> dict[str, Any]:
    import h5py

    info: dict[str, Any] = {"path": str(path), "exists": Path(path).exists()}
    if not info["exists"]:
        return info
    try:
        with h5py.File(path, "r") as f:
            info["barcodes"] = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in np.asarray(f["barcode"]).reshape(-1)])
            info["coords"] = np.asarray(f["coords"])
            info["img_shape"] = tuple(f["img"].shape)
            info["img_attrs"] = {k: (v.item() if hasattr(v, "item") else v) for k, v in dict(f["img"].attrs).items()}
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def audit_slide_geometry(dataset_dir: Path, spots: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Per-slide: metadata (organ/tech/resolution), spot/patch/ST counts, coordinate identity, graph stats."""
    rows = []
    for slide_id, g in spots.groupby("slide_id", sort=True):
        meta = _read_json(dataset_dir / "metadata" / f"{slide_id}.json")
        if "_error" in meta:
            meta = {}
        patch = _patch_info(dataset_dir / "patches" / f"{slide_id}.h5")
        st = _h5ad_obs_info(dataset_dir / "st" / f"{slide_id}.h5ad")
        xy = g[["x", "y"]].astype(float).to_numpy()
        row: dict[str, Any] = dict(
            slide_id=slide_id, cohort=g.cohort.iloc[0] if "cohort" in g else "", split=g.split.iloc[0], patient_id=g.patient_id.iloc[0],
            n_spots_csv=len(g), organ=meta.get("organ"), tissue=meta.get("tissue"), st_technology=meta.get("st_technology"),
            oncotree_code=meta.get("oncotree_code"), disease_state=meta.get("disease_state"), magnification=meta.get("magnification"),
            dataset_title=meta.get("dataset_title"), metadata_patient=meta.get("patient"),
            pixel_size_um_embedded=meta.get("pixel_size_um_embedded"), pixel_size_um_estimated=meta.get("pixel_size_um_estimated"),
            spot_diameter_um=meta.get("spot_diameter"), inter_spot_dist_um=meta.get("inter_spot_dist"),
            spots_under_tissue_meta=meta.get("spots_under_tissue"), fullres_width=meta.get("fullres_width"), fullres_height=meta.get("fullres_height"),
            patch_store_exists=patch.get("exists"), st_h5ad_exists=st.get("exists"), metadata_exists=bool(meta),
        )
        row["patch_store_error"] = patch.get("error")
        row["st_h5ad_error"] = st.get("error")
        if patch.get("exists") and "barcodes" in patch:
            row["n_patches"] = len(patch["barcodes"])
            row["patch_size_target_px"] = patch["img_attrs"].get("patch_size_target")
            row["patch_size_src_px_level0"] = patch["img_attrs"].get("patch_size_src")
            row["patch_downsample"] = patch["img_attrs"].get("downsample")
            row["patch_pixel_size_um"] = patch["img_attrs"].get("pixel_size")
            row["patch_img_shape"] = "x".join(map(str, patch["img_shape"]))
            # spots.csv rows <-> patch store rows (same order, same coords)
            if "patch_index" in g:
                pidx = g.patch_index.astype(int).to_numpy()
                ok_idx = bool(len(pidx) and pidx.min() >= 0 and pidx.max() < len(patch["barcodes"]))
                row["patch_index_in_range"] = ok_idx
                if ok_idx:
                    barcodes_from_id = g.spot_id.map(lambda s: s.split(":", 1)[1] if ":" in s else s).to_numpy()
                    row["patch_barcode_matches_spot_id"] = bool((patch["barcodes"][pidx] == barcodes_from_id).all())
                    pc = patch["coords"][pidx]
                    row["coords_equal_patch_store"] = bool(np.array_equal(pc.astype(float), xy))
            row["patches_not_in_spots_csv"] = int(len(patch["barcodes"]) - len(g))
        if st.get("exists") and "barcodes" in st:
            row["n_st_spots"] = len(st["barcodes"])
            row["st_n_genes"] = st.get("n_vars")
            row["st_has_gene_ids_col"] = st.get("has_gene_ids_col")
            barcode_of = g.spot_id.map(lambda s: s.split(":", 1)[1] if ":" in s else s).to_numpy()
            pos = {b: i for i, b in enumerate(st["barcodes"])}
            missing = [b for b in barcode_of if b not in pos]
            row["spots_missing_in_st_h5ad"] = len(missing)
            row["st_spots_not_in_spots_csv"] = int(len(st["barcodes"]) - (len(barcode_of) - len(missing)))
            row["st_array_row_col_available"] = st.get("array_row") is not None and st.get("array_col") is not None
            if st.get("spatial") is not None and not missing:
                sp = st["spatial"][[pos[b] for b in barcode_of]].astype(float)
                row["st_spatial_shape"] = "x".join(map(str, st["spatial"].shape))
                row["coords_equal_st_obsm_spatial"] = bool(np.allclose(sp, xy, atol=0.5))
                row["max_abs_diff_vs_st_spatial_px"] = float(np.abs(sp - xy).max())
                # obsm['spatial'] is (x=col, y=row) in HEST; also test swapped
                row["coords_equal_st_obsm_spatial_swapped"] = bool(np.allclose(sp[:, ::-1], xy, atol=0.5))
                diff = sp - xy
                off = np.median(diff, axis=0)
                row["st_spatial_minus_csv_dx_px"], row["st_spatial_minus_csv_dy_px"] = float(off[0]), float(off[1])
                row["st_spatial_minus_csv_residual_max_px"] = float(np.abs(diff - off).max())
                row["coords_equal_st_obsm_spatial_up_to_constant_offset"] = bool(np.abs(diff - off).max() <= 1.5)
                half = float(row.get("patch_size_src_px_level0") or np.nan) / 2.0
                row["offset_equals_half_patch_src_px"] = bool(np.isfinite(half) and np.allclose(off, half, atol=1.5))
        graph = knn_graph_stats(xy)
        row.update(median_nn_px=graph["median_nn_px"], graph_edges_6nn=graph["n_edges"], graph_isolated_spots=graph["isolated_spots"])
        pix = row.get("patch_pixel_size_um") or row.get("pixel_size_um_embedded") or row.get("pixel_size_um_estimated")
        try:
            pix = float(pix)
        except (TypeError, ValueError):
            pix = float("nan")
        if np.isfinite(pix) and graph["median_nn_px"]:
            row["median_nn_um"] = graph["median_nn_px"] * pix
        if np.isfinite(pix) and row.get("patch_size_src_px_level0"):
            row["patch_edge_um"] = float(row["patch_size_src_px_level0"]) * pix
        rows.append(row)
    table = pd.DataFrame(rows)
    summary: dict[str, Any] = {"n_slides": len(table)}
    for col in ("metadata_exists", "patch_store_exists", "st_h5ad_exists"):
        summary[f"slides_with_{col}"] = int(table[col].fillna(False).sum())
    for col in ("patch_index_in_range", "patch_barcode_matches_spot_id", "coords_equal_patch_store", "coords_equal_st_obsm_spatial",
                "coords_equal_st_obsm_spatial_swapped", "st_array_row_col_available",
                "coords_equal_st_obsm_spatial_up_to_constant_offset", "offset_equals_half_patch_src_px"):
        if col in table:
            summary[f"slides_true_{col}"] = int(table[col].fillna(False).astype(bool).sum())
    for col in ("spots_missing_in_st_h5ad", "patches_not_in_spots_csv", "st_spots_not_in_spots_csv"):
        if col in table:
            summary[f"total_{col}"] = int(table[col].fillna(0).sum())
    summary["n_spots_csv_equals_n_patches_slides"] = int((table.get("n_patches", pd.Series(dtype=float)) == table.n_spots_csv).sum()) if "n_patches" in table else 0
    summary["organ_counts_by_cohort"] = {c: _counts_by(g.organ) for c, g in table.groupby("cohort")}
    summary["tissue_counts_by_cohort"] = {c: _counts_by(g.tissue) for c, g in table.groupby("cohort")}
    summary["st_technology_by_cohort"] = {c: _counts_by(g.st_technology) for c, g in table.groupby("cohort")}
    summary["oncotree_by_cohort"] = {c: _counts_by(g.oncotree_code) for c, g in table.groupby("cohort")}
    summary["magnification_by_cohort"] = {c: _counts_by(g.magnification) for c, g in table.groupby("cohort")}
    summary["dataset_title_by_cohort"] = {c: _counts_by(g.dataset_title) for c, g in table.groupby("cohort")}
    summary["resolution_summary_by_cohort"] = {}
    for c, g in table.groupby("cohort"):
        def rng(col: str) -> list[float] | None:
            v = pd.to_numeric(g[col], errors="coerce").dropna() if col in g else pd.Series(dtype=float)
            return [float(v.min()), float(v.max())] if len(v) else None
        summary["resolution_summary_by_cohort"][c] = {
            "patch_pixel_size_um_min_max": rng("patch_pixel_size_um"), "spot_diameter_um_min_max": rng("spot_diameter_um"),
            "inter_spot_dist_um_min_max": rng("inter_spot_dist_um"), "patch_edge_um_min_max": rng("patch_edge_um"),
            "median_nn_um_min_max": rng("median_nn_um"), "median_nn_px_min_max": rng("median_nn_px"),
            "patch_size_target_px_values": sorted(set(pd.to_numeric(g["patch_size_target_px"], errors="coerce").dropna().astype(int))) if "patch_size_target_px" in g else [],
        }
    # patient id integrity: same HEST 'patient' string reused across different publications?
    if "metadata_patient" in table and "dataset_title" in table:
        multi = table.groupby(["cohort", "metadata_patient"]).dataset_title.nunique()
        summary["patients_spanning_multiple_source_datasets"] = [list(map(str, k)) for k in multi[multi > 1].index]
        expected = table.cohort + ":" + table.metadata_patient.astype(str)
        summary["slides_where_patient_id_differs_from_metadata"] = sorted(table.slide_id[expected != table.patient_id])
    return table, summary


# ----------------------------------------------------------------------------- expression (streamed)
def _npz_member_reader(npz_path: Path, key: str):
    """Open one .npy member of an npz for chunked reading. Returns (fh, shape, dtype)."""
    zf = zipfile.ZipFile(npz_path)
    fh = zf.open(f"{key}.npy")
    version = np.lib.format.read_magic(fh)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(fh)
    else:
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(fh)
    return zf, fh, shape, fortran, dtype


def read_gmt(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("\t")
        out[fields[0]] = {"source": fields[1] if len(fields) > 1 else "", "genes": sorted(set(fields[2:])), "n_declared_raw": len(fields) - 2}
    return out


def stream_expression(path: Path, spot_ids_csv: np.ndarray | None, spots: pd.DataFrame | None, gmt_genes: Iterable[str],
                      chunk_rows: int = 2048) -> dict[str, Any]:
    """One streamed pass over the (possibly 25+ GB) dense matrix: alignment + QC + signature columns.

    Never materialises the full matrix.  Returns raw counts for signature genes only.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        spot_id = np.asarray(z["spot_id"]).astype(str) if "spot_id" in keys else None
        genes = np.asarray(z["genes"]).astype(str) if "genes" in keys else None
    res: dict[str, Any] = {"keys": sorted(keys)}
    if spot_id is None or genes is None or "expression" not in keys:
        res["error"] = "npz needs spot_id, genes, expression"
        return res
    zf, fh, shape, fortran, dtype = _npz_member_reader(path, "expression")
    res.update(shape=list(shape), dtype=str(dtype), fortran_order=bool(fortran))
    n, g = shape
    res["n_spot_ids"], res["n_genes"] = len(spot_id), len(genes)
    res["shape_consistent_with_ids_genes"] = bool(n == len(spot_id) and g == len(genes))
    res["duplicate_spot_ids"] = int(len(spot_id) - len(set(spot_id)))
    res["duplicate_genes"] = int(len(genes) - len(set(genes)))
    res["genes_ensembl_fraction"] = float(np.mean([x.startswith("ENSG") for x in genes]))
    gene_pos = {x: i for i, x in enumerate(genes)}
    wanted = sorted({x for x in gmt_genes if x in gene_pos}, key=lambda x: gene_pos[x])
    cols = np.asarray([gene_pos[x] for x in wanted], dtype=int)
    res["signature_genes_present"] = wanted
    if fortran:
        res["error"] = "fortran-ordered matrix; streaming not supported"
        return res
    cohort_of = np.asarray(spots.set_index("spot_id").reindex(spot_id).cohort.fillna("").to_numpy()) if spots is not None and "cohort" in spots else np.array([""] * n)
    cohorts = sorted(set(cohort_of))
    total = np.zeros(n)
    nnz = np.zeros(n, dtype=np.int64)
    sig = np.zeros((n, len(cols)), dtype=np.float64)
    bad_nonfinite = bad_neg = non_integer = 0
    vmin, vmax = np.inf, -np.inf
    gene_any = {c: np.zeros(g, dtype=bool) for c in cohorts}
    gene_sum = np.zeros(g)
    itemsize = np.dtype(dtype).itemsize
    row = 0
    while row < n:
        k = min(chunk_rows, n - row)
        buf = fh.read(k * g * itemsize)
        chunk = np.frombuffer(buf, dtype=dtype, count=k * g).reshape(k, g)
        finite = np.isfinite(chunk)
        bad_nonfinite += int((~finite).sum())
        c0 = np.where(finite, chunk, 0.0)
        bad_neg += int((c0 < 0).sum())
        non_integer += int((c0 != np.round(c0)).sum())
        vmin, vmax = min(vmin, float(c0.min())), max(vmax, float(c0.max()))
        total[row:row + k] = c0.sum(axis=1, dtype=np.float64)
        nnz[row:row + k] = (c0 > 0).sum(axis=1)
        gene_sum += c0.sum(axis=0, dtype=np.float64)
        if len(cols):
            sig[row:row + k] = chunk[:, cols]
        cc = cohort_of[row:row + k]
        for c in cohorts:
            m = cc == c
            if m.any():
                gene_any[c] |= (c0[m] > 0).any(axis=0)
        row += k
    fh.close()
    zf.close()
    res.update(spot_id=spot_id, genes=genes, total_counts=total, nnz_genes=nnz, sig_matrix=sig, sig_gene_names=wanted,
               nonfinite_values=bad_nonfinite, negative_values=bad_neg, non_integer_values=non_integer,
               value_min=vmin, value_max=vmax, cohort_of=cohort_of,
               genes_measured_per_cohort={c: int(gene_any[c].sum()) for c in cohorts},
               genes_all_zero_globally=int((gene_sum == 0).sum()))
    return res


def audit_expression(expr: dict[str, Any], spots: pd.DataFrame, normalization: str = "counts") -> dict[str, Any]:
    if "error" in expr:
        return {k: v for k, v in expr.items() if k not in ("spot_id", "genes", "sig_matrix", "total_counts", "nnz_genes", "cohort_of")}
    spot_id = expr["spot_id"]
    csv_ids = spots.spot_id.to_numpy(dtype=str)
    out: dict[str, Any] = {k: expr[k] for k in ("keys", "shape", "dtype", "n_spot_ids", "n_genes", "shape_consistent_with_ids_genes",
                                                 "duplicate_spot_ids", "duplicate_genes", "genes_ensembl_fraction", "nonfinite_values",
                                                 "negative_values", "non_integer_values", "value_min", "value_max",
                                                 "genes_measured_per_cohort", "genes_all_zero_globally")}
    out["rows_equal_spots_csv_in_order"] = bool(len(spot_id) == len(csv_ids) and np.array_equal(spot_id, csv_ids))
    out["same_id_set_as_spots_csv"] = bool(set(spot_id) == set(csv_ids))
    out["ids_in_expression_not_in_spots_csv"] = int(len(set(spot_id) - set(csv_ids)))
    out["ids_in_spots_csv_not_in_expression"] = int(len(set(csv_ids) - set(spot_id)))
    out["normalization_state"] = ("raw integer counts" if expr["non_integer_values"] == 0 and expr["negative_values"] == 0
                                  else "non-integer values present (already normalised or imputed)")
    out["protocol_normalization"] = normalization
    out["protocol_normalization_note"] = ("counts -> per-spot CP10k + log1p applied at read time (data.read_expression); "
                                          "zero-library spots make the evaluator raise")
    tot, nnz = expr["total_counts"], expr["nnz_genes"]
    split_of = spots.set_index("spot_id").reindex(spot_id).split.fillna("").to_numpy()
    cohort_of = expr["cohort_of"]
    out["zero_library_spots"] = int((tot <= 0).sum())
    out["zero_library_spots_ids_head"] = [str(x) for x in spot_id[tot <= 0][:10]]
    out["library_size_quantiles"] = {q: float(np.quantile(tot, q)) for q in (0, 0.01, 0.05, 0.5, 0.95, 1)}
    out["genes_detected_quantiles"] = {q: float(np.quantile(nnz, q)) for q in (0, 0.01, 0.05, 0.5, 0.95, 1)}
    out["low_quality_by_split"] = {}
    for split in (*SPLITS, "ALL"):
        m = np.ones(len(tot), bool) if split == "ALL" else split_of == split
        out["low_quality_by_split"][split] = {
            "n": int(m.sum()), "zero_library": int(((tot <= 0) & m).sum()),
            **{f"library_lt_{t}": int(((tot < t) & m).sum()) for t in LOW_LIBRARY_THRESHOLDS},
            "genes_detected_lt_50": int(((nnz < 50) & m).sum()),
        }
    out["low_quality_by_cohort"] = {}
    for c in sorted(set(cohort_of)):
        m = cohort_of == c
        out["low_quality_by_cohort"][c] = {"n": int(m.sum()), "zero_library": int(((tot <= 0) & m).sum()),
                                           "library_median": float(np.median(tot[m])), "genes_detected_median": float(np.median(nnz[m])),
                                           **{f"library_lt_{t}": int(((tot < t) & m).sum()) for t in LOW_LIBRARY_THRESHOLDS}}
    return out


def program_audit(gmt_path: Path, expr: dict[str, Any], spots: pd.DataFrame, min_coverage: float = 0.8) -> dict[str, Any]:
    """Program definition, gene overlap, usability and target distribution, computed exactly as program_targets does."""
    gmt = read_gmt(gmt_path)
    genes = set(map(str, expr.get("genes", [])))
    spot_id = expr["spot_id"]
    tot = expr["total_counts"]
    sig_names = list(expr["sig_gene_names"])
    sig_idx = {g: i for i, g in enumerate(sig_names)}
    split_of = spots.set_index("spot_id").reindex(spot_id).split.fillna("").to_numpy()
    cohort_of = expr["cohort_of"]
    slide_of = spots.set_index("spot_id").reindex(spot_id).slide_id.fillna("").to_numpy()
    train = split_of == "train"
    with np.errstate(divide="ignore", invalid="ignore"):
        logn = np.log1p(expr["sig_matrix"] / np.where(tot > 0, tot, np.nan)[:, None] * 10000.0)
    out: dict[str, Any] = {"gmt": str(gmt_path), "n_programs": len(gmt), "programs": {}}
    for name, spec in gmt.items():
        declared = spec["genes"]
        present = [x for x in declared if x in genes]
        present_sig = [x for x in present if x in sig_idx]
        info: dict[str, Any] = {"source": spec["source"], "n_genes_declared": len(declared), "n_present_in_expression": len(present),
                                "overlap_fraction": len(present) / len(declared) if declared else 0.0,
                                "missing_genes": sorted(set(declared) - set(present))}
        if present_sig:
            cols = [sig_idx[x] for x in present_sig]
            m = logn[:, cols]
            tr = m[train & np.isfinite(m).all(axis=1)]
            std = tr.std(axis=0) if len(tr) else np.zeros(len(cols))
            mean = tr.mean(axis=0) if len(tr) else np.zeros(len(cols))
            usable = [g for g, s in zip(present_sig, std) if s > 1e-12]
            info["constant_in_train"] = sorted(set(present_sig) - set(usable))
            info["n_usable"] = len(usable)
            info["coverage"] = len(usable) / len(declared)
            info["status"] = "included" if info["coverage"] >= min_coverage else "skipped_insufficient_coverage"
            # per-cohort fraction of spots with a nonzero raw count in >=1 program gene / genes all-zero within cohort
            raw = expr["sig_matrix"][:, cols]
            info["gene_nonzero_fraction_by_cohort"] = {}
            info["genes_all_zero_in_cohort"] = {}
            for c in sorted(set(cohort_of)):
                mc = cohort_of == c
                nz = (raw[mc] > 0).mean(axis=0)
                info["gene_nonzero_fraction_by_cohort"][c] = {"mean": float(nz.mean()), "min": float(nz.min()), "max": float(nz.max())}
                info["genes_all_zero_in_cohort"][c] = int((nz == 0).sum())
            # program-score target distribution (uses only expression, never an embedding)
            if usable:
                ui = [present_sig.index(g) for g in usable]
                z = (m[:, ui] - mean[ui]) / std[ui]
                score = z.mean(axis=1)
                info["score_nonfinite_spots"] = int((~np.isfinite(score)).sum())
                info["score_by_split"] = {s: {"n": int((split_of == s).sum()), "mean": float(np.nanmean(score[split_of == s])),
                                              "std": float(np.nanstd(score[split_of == s]))} for s in SPLITS}
                info["score_by_cohort_split"] = {f"{c}|{s}": {"n": int(((cohort_of == c) & (split_of == s)).sum()),
                                                            "mean": float(np.nanmean(score[(cohort_of == c) & (split_of == s)])) if ((cohort_of == c) & (split_of == s)).any() else None,
                                                            "std": float(np.nanstd(score[(cohort_of == c) & (split_of == s)])) if ((cohort_of == c) & (split_of == s)).any() else None}
                                                 for c in sorted(set(cohort_of)) for s in SPLITS}
                # slides whose target is constant / too short -> per-slide Pearson undefined in the evaluator
                sc = pd.DataFrame({"slide": slide_of, "score": score, "split": split_of})
                gs = sc.groupby("slide").agg(n=("score", "size"), std=("score", "std"), split=("split", "first"))
                undefined = gs[(gs.n < 3) | (gs["std"].fillna(0) <= 1e-12)]
                info["slides_target_undefined_by_split"] = {s: int((undefined.split == s).sum()) for s in SPLITS}
        else:
            info.update(n_usable=0, coverage=0.0, status="skipped_insufficient_coverage", constant_in_train=[])
        out["programs"][name] = info
    out["all_programs_skipped"] = all(p["status"] != "included" for p in out["programs"].values())
    return out


# ----------------------------------------------------------------------------- embeddings
def audit_embedding_npz(path: Path, key: str, ids_csv: np.ndarray | None, spots: pd.DataFrame | None) -> dict[str, Any]:
    info = _file_info(path)
    if not info["exists"]:
        return info
    try:
        with np.load(path, allow_pickle=False) as z:
            files = list(z.files)
            info["keys"] = {k: {"shape": list(z[k].shape), "dtype": str(z[k].dtype)} for k in files}
            ids = np.asarray(z[key]).astype(str) if key in files else None
            emb = np.asarray(z["embeddings"]) if "embeddings" in files else None
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info
    if ids is None or emb is None:
        info["error"] = f"npz lacks {key!r} or 'embeddings'"
        return info
    info["n_rows"], info["dim"] = int(emb.shape[0]), int(emb.shape[1]) if emb.ndim == 2 else None
    info["duplicate_ids"] = int(len(ids) - len(set(ids)))
    finite = np.isfinite(emb).all(axis=1) if emb.ndim == 2 else np.array([])
    info["rows_nonfinite"] = int((~finite).sum())
    norms = np.linalg.norm(np.where(np.isfinite(emb), emb, 0.0).astype(np.float64), axis=1)
    info["rows_zero_norm"] = int((norms == 0).sum())
    info["l2_norm_min_mean_max"] = [float(norms.min()), float(norms.mean()), float(norms.max())]
    if ids_csv is not None:
        info["rows_equal_csv_in_order"] = bool(len(ids) == len(ids_csv) and np.array_equal(ids, ids_csv))
        info["same_id_set_as_csv"] = bool(set(ids) == set(ids_csv))
        info["csv_ids_missing_from_embeddings"] = int(len(set(ids_csv) - set(ids)))
        info["embedding_ids_not_in_csv"] = int(len(set(ids) - set(ids_csv)))
        if spots is not None:
            missing = set(ids_csv) - set(ids)
            m = spots[spots.spot_id.isin(missing)]
            info["missing_by_split"] = {s: int((m.split == s).sum()) for s in SPLITS}
    info["_ids"] = ids
    info["_norms"] = norms
    return info


def pair_full_vs_eaf(full: dict[str, Any], eaf: dict[str, Any], full_path: Path, eaf_path: Path,
                     spots: pd.DataFrame, key: str = "spot_id") -> dict[str, Any]:
    """Row-level identity pairing of two embedding exports keyed by ``key`` (spot_id or slide_id)."""
    out: dict[str, Any] = {}
    if "_ids" not in full or "_ids" not in eaf:
        return {"paired": False, "reason": "one of the exports is missing or unreadable"}
    fi, ei = full["_ids"], eaf["_ids"]
    out["n_full"], out["n_eaf"] = len(fi), len(ei)
    out["ids_identical_and_same_order"] = bool(len(fi) == len(ei) and np.array_equal(fi, ei))
    both = set(fi) & set(ei)
    out["n_paired_ids"] = len(both)
    out["only_in_full"], out["only_in_eaf"] = int(len(set(fi) - set(ei))), int(len(set(ei) - set(fi)))
    if key == "spot_id":
        t = spots[spots.spot_id.isin(both)]
        out["paired_by_split"] = {s: int((t.split == s).sum()) for s in SPLITS}
        out["paired_slides_by_split"] = {s: int(t.loc[t.split == s, "slide_id"].nunique()) for s in SPLITS}
        out["paired_patients_by_split"] = {s: int(t.loc[t.split == s, "patient_id"].nunique()) for s in SPLITS}
        # slides where every spot is paired
        tot = spots.groupby("slide_id").size()
        got = t.groupby("slide_id").size().reindex(tot.index).fillna(0)
        out["slides_fully_paired"] = int((got == tot).sum())
        out["slides_not_fully_paired"] = sorted(map(str, tot.index[got != tot]))
    # integrity only (not performance): do the two exports contain byte-identical rows?
    try:
        with np.load(full_path) as a, np.load(eaf_path) as b:
            A, B = np.asarray(a["embeddings"]), np.asarray(b["embeddings"])
        if out["ids_identical_and_same_order"] and A.shape == B.shape:
            out["rows_exactly_equal_between_full_and_eaf"] = int((A == B).all(axis=1).sum())
        out["dims_equal"] = bool(A.shape[1] == B.shape[1])
    except Exception as exc:  # noqa: BLE001
        out["compare_error"] = f"{type(exc).__name__}: {exc}"
    out["coordinates"] = ("Neither export stores coordinates: both are keyed by spot_id into the single spots.csv "
                          "(x,y level-0 px). Identity of coordinates therefore reduces to identity of spot_id keys + one spots.csv.")
    return out


def _strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


# ----------------------------------------------------------------------------- roots / WSI-level presence
def scan_names(directory: Path, max_depth: int = 4, limit: int = 2_000_000) -> set[str]:
    """Names (files and dirs, plus stems without extension) below ``directory``; symlinks not followed for dirs."""
    names: set[str] = set()
    if not Path(directory).is_dir():
        return names
    stack = [(Path(directory), 0)]
    count = 0
    while stack and count < limit:
        d, depth = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    count += 1
                    names.add(e.name)
                    names.add(e.name.split(".")[0])
                    if e.is_dir(follow_symlinks=False) and depth < max_depth and not e.name.endswith(".npyd"):
                        stack.append((Path(e.path), depth + 1))
        except OSError:
            continue
    return names


def _slide_matches(names: set[str], slide_ids: Iterable[str]) -> list[str]:
    out = []
    for s in slide_ids:
        if s in names or f"HEST__{s}" in names:
            out.append(s)
    return sorted(out)


def audit_wsi_level(root: Path, dataset_id: str, experiment_id: str, variant: str, seed: int, slide_ids: list[str],
                    spots: pd.DataFrame, exploratory_id: str = EXPLORATORY_EXPERIMENT_ID) -> dict[str, Any]:
    out: dict[str, Any] = {}
    spatial = root / EXP_SPATIAL_REL.format(exp=experiment_id, variant=variant, seed=seed)
    out["full_titan_slide_embeddings"] = audit_embedding_npz(root / WSI_FULL_REL.format(dataset=dataset_id), "slide_id", np.asarray(slide_ids), None)
    out["eaf_wsi_slide_embeddings"] = audit_embedding_npz(spatial / "wsi/eaf.npz", "slide_id", np.asarray(slide_ids), None)
    out["eaf_wsi_selection_csv"] = _file_info(spatial / "wsi/selection.csv")
    out["eaf_wsi_provenance"] = _file_info(spatial / "wsi/provenance.json")
    for k in ("full_titan_slide_embeddings", "eaf_wsi_slide_embeddings"):
        out[k] = _strip_private(out[k])
    out["exploratory_experiment_cache_dir_contents"] = sorted(p.name for p in (root / "caches/experiments" / exploratory_id / variant / f"seed_{seed}").glob("*")) \
        if (root / "caches/experiments" / exploratory_id / variant / f"seed_{seed}").exists() else "dir absent"
    out["wsi_eaf_src01_keep15_checkpoint"] = _file_info(root / WSI_CKPT_REL.format(seed=seed))
    # raw H&E images of the evaluation slides (needed to build a tile grid)
    wsi_dir = root / HEST_WSI_REL
    found = {s: _file_info(wsi_dir / f"{s}.tif") for s in slide_ids}
    have = [s for s, i in found.items() if i["exists"]]
    out["hest_raw_wsi_dir"] = str(wsi_dir)
    out["raw_wsi_present"] = {"n_present": len(have), "n_expected": len(slide_ids), "missing": sorted(set(slide_ids) - set(have)),
                              "total_gb_present": round(sum(found[s].get("size_bytes", 0) for s in have) / 1e9, 2)}
    by_split = spots.drop_duplicates("slide_id").set_index("slide_id").split
    out["raw_wsi_present"]["by_split"] = {s: int(sum(1 for x in have if by_split.get(x) == s)) for s in SPLITS}
    # existing tile / WSI caches on the tile grid for these slides (any dataset)
    caches: dict[str, Any] = {}
    for family in ("tile_eaf", "wsi_eaf"):
        base = root / "caches" / family
        if not base.is_dir():
            continue
        for ds in sorted(p for p in base.iterdir() if p.is_dir()):
            names = scan_names(ds, max_depth=3)
            hit = _slide_matches(names, slide_ids)
            if hit:
                caches[f"{family}/{ds.name}"] = {"n_eval_slides_matched": len(hit), "examples": hit[:5]}
    out["grid_caches_containing_eval_slides"] = caches or "none"
    out["source_pruned_tile_cache_for_eval_slides"] = "absent" if not any("tile_eaf" in k for k in caches) else "see grid_caches_containing_eval_slides"
    out["full_titan_teacher_cache_for_eval_slides"] = "absent" if not any(k.startswith("wsi_eaf/") for k in caches) else "see grid_caches_containing_eval_slides"
    return out


def leakage_audit(root: Path, slide_ids: list[str], patients: list[str], tile_ckpt_manifest: str | None) -> dict[str, Any]:
    """Declared-overlap audit against the HEST-derived pretraining corpora and the EAF training manifest (not the FM pretraining)."""
    out: dict[str, Any] = {}
    pre = root / HEST_PRETRAIN_REL / "manifests"
    ids = set(slide_ids)
    bench = pre / "hest_benchmark_ids.txt"
    if bench.exists():
        b = {x.strip() for x in bench.read_text().splitlines() if x.strip()}
        out["hest_benchmark_ids_txt"] = {"n_ids": len(b), "eval_slides_in_list": len(ids & b)}
    elig = pre / "eligible.csv"
    if elig.exists():
        e = pd.read_csv(elig, dtype=str, keep_default_na=False, usecols=lambda c: c in {"id", "organ", "patient_id"})
        out["hest_eaf_pretraining_eligible_csv"] = {"n_rows": len(e), "eval_slides_in_eligible": int(e["id"].isin(ids).sum()),
                                                    "note": "eval slides listed as eligible in the HEST-derived EAF pretraining corpus must be excluded from any EAF training that uses it"}
    tile_cache = root / HEST_PRETRAIN_TILE_CACHE_REL / "conch_v15"
    hits = 0
    if tile_cache.is_dir():
        names = scan_names(tile_cache, max_depth=2)
        hits = len(_slide_matches(names, slide_ids))
    out["hest_pretraining_tile_cache_entries_for_eval_slides"] = hits
    if tile_ckpt_manifest and Path(tile_ckpt_manifest).exists():
        m = pd.read_csv(tile_ckpt_manifest, dtype=str, keep_default_na=False)
        cols = [c for c in ("slide_id", "case_id", "patient_id", "source", "cohort") if c in m]
        blob = set()
        for c in cols:
            blob |= set(m[c])
        hest_like = int(m["source"].str.lower().str.contains("hest").sum()) if "source" in m else None
        out["tile_eaf_training_manifest"] = {"path": str(tile_ckpt_manifest), "n_slides": len(m),
                                             "cohorts": _counts_by(m["cohort"]) if "cohort" in m else None,
                                             "sources": _counts_by(m["source"]) if "source" in m else None,
                                             "rows_with_hest_source": hest_like,
                                             "eval_slide_ids_present": sorted(ids & blob)[:10],
                                             "eval_patient_ids_present": sorted(set(patients) & blob)[:10]}
    else:
        out["tile_eaf_training_manifest"] = "not found"
    out["caveat"] = ("Only declared-ID overlap with the EAF training/pretraining manifests is audited; CONCH v1.5 / TITAN "
                     "foundation-model pretraining data cannot be audited from disk.")
    return out


# ----------------------------------------------------------------------------- protocol / config
def load_protocol(path: Path, root: Path) -> dict[str, Any]:
    import tomllib

    out: dict[str, Any] = {"path": str(path), "exists": Path(path).exists()}
    if not out["exists"]:
        return out
    raw = Path(path).read_bytes()
    out["sha256"] = hashlib.sha256(raw).hexdigest()
    cfg = tomllib.loads(raw.decode())
    exp = lambda s: Path(os.path.expandvars(str(s)).replace("$EAF_WSI_ROOT", str(root)))  # noqa: E731
    out["config"] = {k: v for k, v in cfg.items() if k != "methods"}
    methods = []
    for m in cfg.get("methods", []):
        item = {"name": m["name"]}
        for key in ("embeddings", "slide_embeddings", "selection", "provenance", "predictions"):
            if key in m:
                p = exp(m[key])
                item[key] = {"path": str(p), "exists": p.exists()}
        methods.append(item)
    out["methods"] = methods
    return out


def registry_entry(registry_path: Path, exp_id: str) -> dict[str, Any]:
    import tomllib

    if not Path(registry_path).exists():
        return {"_error": "registry not found"}
    reg = tomllib.loads(Path(registry_path).read_text())
    return reg.get("experiments", {}).get(exp_id, {})


def source_evidence(repo: Path) -> dict[str, Any]:
    """Verify, from the code, what the WSI export produces (per-slide vs per-spot)."""
    checks = {
        "wsi_export_writes_one_slide_embedding_per_slide": (
            "src/evaluation/spatial/extract.py", r'np\.savez_compressed\(out / "eaf\.npz", slide_id='),
        "wsi_export_selection_is_tile_retention_rectangles": (
            "src/evaluation/spatial/extract.py", r"rectangles\.extend\(dict\(slide_id=row\.slide_id"),
        "titan_encode_with_selection_returns_slide_embedding_and_kept_indices": (
            "src/models/wsi/pruned_titan.py", r"return embedding\.reshape\(-1\), order\[selections\[0\]\[0\]\]"),
        "titan_encode_slide_from_patch_features_pooled_output": (
            "src/models/wsi/pruned_titan.py", r"encode_slide_from_patch_features"),
        "tile_export_reads_spot_centred_224px_patches_from_h5": (
            "src/evaluation/spatial/extract.py", r'stores\[store\]\["img"\]\[index\]'),
        "slide_level_protocol_uses_slide_id_embeddings_and_section_aggregates": (
            "src/evaluation/spatial/protocol.py", r'values = \[\*targets\[mask\]\.mean\(axis=0\), \*targets\[mask\]\.std\(axis=0\)\]'),
        "titan_hidden_token_capture_is_a_diagnostic_not_an_export": (
            "src/wsi_pipeline/wsi_models/titan_attention.py", r"hidden_layers: tuple\[int, \.\.\.\]"),
    }
    out = {}
    for name, (rel, pattern) in checks.items():
        p = repo / rel
        if not p.exists():
            out[name] = {"file": rel, "found": False, "reason": "file missing"}
            continue
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if re.search(pattern, line):
                out[name] = {"file": rel, "line": i, "found": True}
                break
        else:
            out[name] = {"file": rel, "found": False}
    return out


# ----------------------------------------------------------------------------- previous results
def previous_results_audit(root: Path, repo: Path) -> dict[str, Any]:
    """Inventory of earlier HEST results and the probe *design* they used. Metric values are deliberately not read."""
    out: dict[str, Any] = {"note": "metric values deliberately NOT extracted or used"}
    files = []
    pr = repo / "performance_report/08_spatial_biology_signal"
    candidates = [pr / "raw/hotspot_auroc.csv", pr / "raw/local_aggregation_regression.csv", pr / "raw/hest_biological_run.json",
                  pr / "plot_spatial_signal.png",
                  root / "results/wsi_eaf/evaluation/spatial_biology_granularity_diagnostic/conch_v15_full/hotspot_auroc.csv",
                  root / "results/wsi_eaf/evaluation/spatial_biology_granularity_diagnostic/conch_v15_full/local_aggregation_regression.csv",
                  root / "results/wsi_eaf/evaluation/hest_biological_conch15_titan/final/seed_42/run.json"]
    for c in candidates:
        files.append(_file_info(c))
    out["files"] = files
    designs = {}
    for c in candidates:
        if c.suffix != ".csv" or not c.exists():
            continue
        df = pd.read_csv(c)
        d: dict[str, Any] = {"columns": list(df.columns), "n_rows": len(df)}
        for col in ("ridge_alpha", "logreg_c", "fraction", "k", "neighborhood", "program", "n_test_spots", "n_test_hotspot_spots", "test"):
            if col in df:
                d[f"unique_{col}"] = sorted(set(map(str, df[col].unique())))
        designs[str(c)] = d
    out["csv_probe_designs"] = designs
    scripts = {
        "scripts/evaluation/evaluate_spatial_biology_granularity.py": ("Ridge (single validation split, alpha picked on validation MSE), LogisticRegression hotspot AUROC; "
                                                                        "local 3x3/5x5 neighbourhood aggregation", [r"Ridge\(alpha=alpha", r"LogisticRegression\(C=c", r"ridge_alphas = \[0\.01"]),
        "scripts/evaluation/evaluate_spatial_biology_patient_cv.py": ("patient-rotation CV, same StandardScaler->PCA->ridge head, --n-folds 5, --n-validation-patients 2, seed 42",
                                                                      [r"--n-folds", r"--n-validation-patients", r"fit_predict"]),
        "src/evaluation/spatial/protocol.py": ("frozen protocol: StandardScaler -> PCA(<=256) -> Ridge, patient-balanced sample weights, alpha per model/program "
                                               "by patient-balanced validation MSE over [0.01..1000]", [r"Ridge\(alpha=alpha\)\.fit\(xtrain", r"sample_weight"]),
    }
    out["probe_definitions"] = {}
    for rel, (desc, pats) in scripts.items():
        p = repo / rel
        txt = p.read_text() if p.exists() else ""
        out["probe_definitions"][rel] = {"description": desc, "patterns_verified": {pt: bool(re.search(pt, txt)) for pt in pats}}
    out["results_dirs"] = {
        "hest_biological_conch15_titan/final/seed_42": sorted(p.name for p in (root / "results/wsi_eaf/evaluation/hest_biological_conch15_titan/final/seed_42").glob("*"))
        if (root / "results/wsi_eaf/evaluation/hest_biological_conch15_titan/final/seed_42").exists() else "absent",
    }
    hits = []
    res = root / "results"
    if res.exists():
        for p in res.rglob("*"):
            if p.is_file() and re.search(r"hest|spatial", str(p.relative_to(res)), re.I):
                hits.append(str(p))
                if len(hits) > 200:
                    break
    out["all_result_files_matching_hest_or_spatial"] = sorted(hits)
    out["frozen_protocol_completed"] = bool(((root / "results/wsi_eaf/evaluation/hest_biological_conch15_titan/final/seed_42/summary.json")).exists())
    return out


# ----------------------------------------------------------------------------- top-level
def audit_hest(root: Path, repo: Path, *, dataset_id: str = DATASET_ID, experiment_id: str = EXPERIMENT_ID, variant: str = VARIANT_ID,
               seed: int = SEED, protocol_rel: str = "configs/evaluation/spatial_biology_hest_breast_v1.toml",
               exploratory_protocol_rel: str = "configs/evaluation/spatial_biology_hest_breast_v1_tile_exploratory.toml",
               registry_rel: str = "configs/experiments/registry.toml", skip_expression: bool = False, verbose: bool = True,
               with_checkpoint_sha: bool = True) -> dict[str, Any]:
    root, repo = Path(root), Path(repo)
    log = (lambda m: print(f"[hest-audit] {m}", flush=True)) if verbose else (lambda m: None)
    D = root / "datasets" / dataset_id
    report: dict[str, Any] = {"root": str(root), "dataset_dir": str(D), "protocol_id": "spatial_biology_hest_breast_v1",
                              "experiment_id": experiment_id, "variant": variant, "seed": seed}
    blockers: list[str] = []
    discrepancies: list[str] = []

    # ---- (1) dataset
    log("dataset files")
    files = {n: _file_info(D / n) for n in ("spots.csv", "expression.npz", "split.json", "provenance.json", "HEST_v1_3_0.csv")}
    gmts = sorted(D.glob("*.gmt"))
    files.update({p.name: _file_info(p) for p in gmts})
    report["files"] = files
    if not (D / "spots.csv").exists():
        report["blockers"] = [f"spots.csv missing under {D}"]
        return _clean(report)
    spots = read_spots_table(D / "spots.csv")
    prov = _read_json(D / "provenance.json") if (D / "provenance.json").exists() else {}
    split_json = _read_json(D / "split.json") if (D / "split.json").exists() else None
    # provenance checksums vs current files
    prov_files = prov.get("files", {}) if isinstance(prov, dict) else {}
    checks = {}
    for name, expected in prov_files.items():
        p = D / name
        checks[name] = {"recorded": expected, "current": sha256(p) if p.exists() else None}
        checks[name]["match"] = checks[name]["current"] == expected
    stale = [n for n, c in checks.items() if not c["match"]]
    report["provenance"] = {"release": prov.get("release"), "revision": prov.get("revision"), "repo_id": prov.get("repo_id"),
                            "n_sample_ids_recorded": len(prov.get("sample_ids", [])), "downloaded_groups": prov.get("downloaded_groups"),
                            "file_checksums": checks, "stale_files": stale}
    slide_set = set(spots.slide_id)
    if prov.get("sample_ids") and set(prov["sample_ids"]) != slide_set:
        discrepancies.append(f"provenance.json lists {len(prov['sample_ids'])} sample_ids but spots.csv has {len(slide_set)} slides "
                             f"(dataset was extended after provenance was written; provenance is stale)")
    if stale:
        discrepancies.append(f"provenance.json checksums stale for: {stale}")
    meta_csv = D / "HEST_v1_3_0.csv"
    if meta_csv.exists():
        mm = pd.read_csv(meta_csv, dtype=str, keep_default_na=False, usecols=lambda c: c in {"id"})
        report["provenance"]["hest_release_csv_rows"] = len(mm)
        report["provenance"]["eval_slides_missing_from_release_csv"] = sorted(slide_set - set(mm["id"]))
    report["split"] = audit_split(spots, split_json if isinstance(split_json, dict) else None)
    if not report["split"]["patient_disjoint_verified"]:
        blockers.append("patient/slide disjointness violated in spots.csv")
    counts = split_counts(spots)
    report["split_counts"] = counts.to_dict("records")
    report["per_slide_spot_counts"] = per_slide_table(spots).to_dict("records")
    report["totals"] = {"n_patients": int(spots.patient_id.nunique()), "n_slides": int(spots.slide_id.nunique()), "n_spots": int(len(spots)),
                        "cohorts": _counts_by(spots.cohort) if "cohort" in spots else None, "niche_annotated_spots": int((spots.niche != "").sum()) if "niche" in spots else 0}
    log("per-slide geometry / ST / patches")
    geo, geo_summary = audit_slide_geometry(D, spots)
    report["geometry"] = geo_summary
    report["_geometry_table"] = geo
    report["neighbourhood_graph"] = {
        "precomputed_graph_on_disk": False,
        "array_row_col_in_spots_csv": False,
        "array_row_col_in_st_h5ad": bool(geo.get("st_array_row_col_available", pd.Series(dtype=bool)).fillna(False).all()) if "st_array_row_col_available" in geo else False,
        "evaluator_graph": "symmetric 6-NN per (section, stratum) on level-0 pixel x,y; edges longer than 2x median first-NN distance dropped (src/evaluation/spatial/metrics.py:spatial_edges)",
        "total_isolated_spots_under_evaluator_rule": int(geo.graph_isolated_spots.sum()),
        "slides_with_zero_edges": int((geo.graph_edges_6nn == 0).sum()),
    }
    if geo_summary.get("slides_true_coords_equal_patch_store", 0) != len(geo):
        discrepancies.append("spots.csv x,y differ from patch-store coords for some slides")
    if geo_summary.get("slides_true_coords_equal_st_obsm_spatial", 0) != len(geo):
        if geo_summary.get("slides_true_offset_equals_half_patch_src_px", 0) == len(geo):
            discrepancies.append("spots.csv x,y are the patch-store TOP-LEFT corners: they equal the ST spot centres (obsm['spatial']) minus "
                                 "patch_size_src/2 on every slide (constant per-slide translation), not spot centres as docs/spatial_biology.md states. "
                                 "Neutral for translation-invariant graph metrics; matters for coverage/selection rectangles and any WSI-grid mapping.")
        else:
            discrepancies.append("spots.csv x,y differ from ST obsm['spatial'] on some slides beyond a half-patch offset")
    if geo_summary.get("slides_true_coords_equal_patch_store", 0) != len(geo):
        discrepancies.append("spots.csv x,y differ from patch-store coords for some slides")

    # ---- expression / programs
    prot = load_protocol(repo / protocol_rel, root)
    expl = load_protocol(repo / exploratory_protocol_rel, root)
    report["protocol"] = prot
    report["protocol_exploratory"] = expl
    entry = registry_entry(repo / registry_rel, experiment_id)
    exp_entry = registry_entry(repo / registry_rel, EXPLORATORY_EXPERIMENT_ID)
    report["registry"] = {"entry": {k: entry.get(k) for k in ("status", "protocol", "protocol_sha256", "tile_checkpoint", "tile_checkpoint_sha256", "blockers", "dataset_id") if k in entry},
                          "exploratory_entry": {k: exp_entry.get(k) for k in ("status", "protocol", "protocol_sha256", "blockers") if k in exp_entry}}
    for nm, p, e in (("frozen", prot, entry), ("exploratory", expl, exp_entry)):
        if p.get("sha256") and e.get("protocol_sha256") and p["sha256"] != e["protocol_sha256"]:
            discrepancies.append(f"{nm} protocol toml sha256 differs from registry protocol_sha256 (toml edited after freezing)")
    for b in entry.get("blockers", []) or []:
        blockers.append(f"registry blocker ({experiment_id}): {b}")

    gmt_genes: set[str] = set()
    gmt_specs = {}
    for p in gmts:
        gmt_specs[p.name] = read_gmt(p)
        for spec in gmt_specs[p.name].values():
            gmt_genes |= set(spec["genes"])
    expr_audit: dict[str, Any] = {"skipped": True}
    programs: dict[str, Any] = {}
    if not skip_expression and (D / "expression.npz").exists():
        log("streaming expression.npz (dense matrix; decompressing)")
        expr = stream_expression(D / "expression.npz", None, spots, gmt_genes)
        expr_audit = audit_expression(expr, spots, prot.get("config", {}).get("normalization", "counts"))
        if "error" not in expr:
            for p in gmts:
                programs[p.name] = program_audit(p, expr, spots, prot.get("config", {}).get("min_signature_coverage", 0.8))
            report["expression_gene_format_examples"] = [str(x) for x in expr["genes"][:3]]
    report["expression"] = expr_audit
    report["programs"] = programs
    report["program_score_definition"] = PROGRAM_DEFINITION
    report["gmt_files"] = {n: {p: {"source": s["source"], "n_genes": len(s["genes"])} for p, s in specs.items()} for n, specs in gmt_specs.items()}
    if programs:
        frozen_gmt = Path(str(prot.get("config", {}).get("signatures", ""))).name if prot.get("config") else ""
        frozen_gmt = frozen_gmt.replace("$EAF_WSI_ROOT/", "")
        for name, pa in programs.items():
            if pa["all_programs_skipped"]:
                msg = f"GMT {name}: zero usable programs against expression.npz gene identifiers (identifier namespace mismatch)"
                discrepancies.append(msg)
                if name == frozen_gmt:
                    blockers.append(f"frozen protocol signatures={name}: no program reaches min coverage on expression.npz (gene columns are mostly Ensembl IDs, "
                                    f"ensembl fraction={expr_audit.get('genes_ensembl_fraction', 0):.3f}; symbol columns are present but mostly zero-filled); "
                                    f"the exploratory protocol uses immune_stromal_programs_v1_ensembl.gmt instead")
    if expr_audit.get("zero_library_spots"):
        blockers.append(f"{expr_audit['zero_library_spots']} zero-library spots in expression.npz (evaluator raises)")

    # ---- (2)/(3) representations + pairing
    log("tile-level embeddings")
    csv_ids = spots.spot_id.to_numpy(dtype=str)
    spatial = root / EXP_SPATIAL_REL.format(exp=experiment_id, variant=variant, seed=seed)
    full_p = root / TILE_FULL_REL.format(dataset=dataset_id)
    eaf_p = spatial / "tile/eaf.npz"
    full = audit_embedding_npz(full_p, "spot_id", csv_ids, spots)
    eaf = audit_embedding_npz(eaf_p, "spot_id", csv_ids, spots)
    pairing = pair_full_vs_eaf(full, eaf, full_p, eaf_p, spots)
    tile_prov = _read_json(spatial / "tile/provenance.json") if (spatial / "tile/provenance.json").exists() else {}
    ckpt = Path(tile_prov.get("checkpoint", root / TILE_CKPT_REL.format(seed=seed))) if tile_prov else root / TILE_CKPT_REL.format(seed=seed)
    prov_block: dict[str, Any] = {"provenance_json": _file_info(spatial / "tile/provenance.json"), "run_json": _file_info(spatial / "tile/run.json")}
    if isinstance(tile_prov, dict) and tile_prov:
        cur = sha256(D / "spots.csv")
        prov_block["export_manifest_sha256"] = tile_prov.get("manifest_sha256")
        prov_block["current_spots_csv_sha256"] = cur
        prov_block["export_manifest_matches_current_spots_csv"] = tile_prov.get("manifest_sha256") == cur
        if not prov_block["export_manifest_matches_current_spots_csv"]:
            discrepancies.append("Tile-EAF export provenance manifest_sha256 != current spots.csv sha256 (spots/embeddings edited after export; row ids must be re-verified - they are, see rows_equal_csv_in_order)")
        prov_block["export_checkpoint"] = str(ckpt)
        prov_block["export_checkpoint_exists"] = ckpt.exists()
        if ckpt.exists() and with_checkpoint_sha:
            prov_block["export_checkpoint_sha256_now"] = sha256(ckpt)
            prov_block["checkpoint_sha256_matches_export_provenance"] = prov_block["export_checkpoint_sha256_now"] == tile_prov.get("checkpoint_sha256")
            prov_block["checkpoint_sha256_matches_registry"] = prov_block["export_checkpoint_sha256_now"] == entry.get("tile_checkpoint_sha256")
        cc = tile_prov.get("checkpoint_config", {})
        prov_block["tile_eaf_variant"] = {k: cc.get(k) for k in ("experiment_id", "variant_id", "prune_layer", "keep_ratio", "manifest", "exclude_cohort")}
        prov_block["encoder_forward_seconds"] = {"full": tile_prov.get("full_seconds"), "eaf": tile_prov.get("eaf_seconds")}
    tile_ckpt_manifest = (tile_prov.get("checkpoint_config", {}) or {}).get("manifest") if isinstance(tile_prov, dict) else None
    tile = {
        "full_conch_v15_tile": _strip_private(full),
        "eaf_tile_src02_keep15": _strip_private(eaf),
        "tile_exploratory_experiment_dir": sorted(p.name for p in (root / "caches/experiments" / EXPLORATORY_EXPERIMENT_ID / variant / f"seed_{seed}").glob("*"))
        if (root / "caches/experiments" / EXPLORATORY_EXPERIMENT_ID / variant / f"seed_{seed}").exists() else "absent",
        "eaf_export_provenance": prov_block,
        "patches_per_slide_vs_spots": {"slides_where_n_patches_equals_n_spots": geo_summary.get("n_spots_csv_equals_n_patches_slides"),
                                       "n_slides": geo_summary["n_slides"],
                                       "note": "spot embeddings are computed one-per-spot from the 224px HEST spot-centred patch (patch_store/patch_index in spots.csv)"},
    }
    report["representations_tile"] = tile
    report["pairing_tile"] = pairing
    for nm, e in (("Full CONCH tile", full), ("Tile-EAF src02_keep15", eaf)):
        if not e.get("exists"):
            blockers.append(f"{nm} embeddings missing")
        elif not e.get("rows_equal_csv_in_order", False):
            blockers.append(f"{nm} embeddings not row-aligned with spots.csv")
        elif e.get("rows_nonfinite", 0) or e.get("rows_zero_norm", 0):
            blockers.append(f"{nm} embeddings contain non-finite or zero rows")
    log("WSI-level presence, leakage")
    slide_ids = sorted(slide_set)
    report["representations_wsi"] = audit_wsi_level(root, dataset_id, experiment_id, variant, seed, slide_ids, spots)
    report["wsi_spot_level_evidence"] = source_evidence(repo)
    report["leakage_audit"] = leakage_audit(root, slide_ids, sorted(set(spots.patient_id)), tile_ckpt_manifest)
    # protocol declared inputs vs disk
    report["protocol_declared_inputs_missing"] = {
        p.get("path", "?"): [f"{m['name']}.{k}: {v['path']}" for m in p.get("methods", []) for k, v in m.items() if isinstance(v, dict) and not v.get("exists")]
        for p in (prot, expl)}

    # ---- (5) evaluation table + (4)/(6)
    report["evaluation_table"] = _evaluation_table(counts, geo, programs, prot, spots)
    report["previous_results"] = previous_results_audit(root, repo)
    report["feasibility"] = _feasibility(report, blockers)
    report["discrepancies"] = discrepancies
    report["blockers"] = blockers
    return _clean(report)


def _evaluation_table(counts: pd.DataFrame, geo: pd.DataFrame, programs: dict[str, Any], prot: dict[str, Any], spots: pd.DataFrame) -> dict[str, Any]:
    table = {"spot_level_tile": counts.to_dict("records")}
    slide_rows = []
    for cohort, g in [("ALL", geo), *[(c, x) for c, x in geo.groupby("cohort")]]:
        for split in (*SPLITS, "ALL"):
            h = g if split == "ALL" else g[g.split == split]
            slide_rows.append(dict(cohort=cohort, split=split, n_patients=int(h.patient_id.nunique()), n_slides_slide_level_eval=int(len(h)),
                                   n_slides_ge_3_spots=int((h.n_spots_csv >= 3).sum())))
    table["slide_level_wsi"] = slide_rows
    table["niche_stratified_analyses"] = {"available": int((spots.niche != "").sum()) > 0 if "niche" in spots else False,
                                          "annotated_spots": int((spots.niche != "").sum()) if "niche" in spots else 0,
                                          "consequence": "niche strata, niche coverage and slide-level niche proportions are undefined (no annotations)"}
    table["primary_programs"] = prot.get("config", {}).get("primary_programs")
    table["pearson_undefined_test_slides"] = {n: {p: pa.get("slides_target_undefined_by_split", {}).get("test") for p, pa in pr["programs"].items()} for n, pr in programs.items()}
    return table


def _feasibility(report: dict[str, Any], blockers: list[str]) -> dict[str, Any]:
    tile = report["representations_tile"]
    pairing = report["pairing_tile"]
    wsi = report["representations_wsi"]
    tile_ok = bool(tile["full_conch_v15_tile"].get("rows_equal_csv_in_order") and tile["eaf_tile_src02_keep15"].get("rows_equal_csv_in_order")
                   and pairing.get("ids_identical_and_same_order") and not tile["full_conch_v15_tile"].get("rows_nonfinite")
                   and not tile["eaf_tile_src02_keep15"].get("rows_nonfinite"))
    prog_ok = any(not p["all_programs_skipped"] for p in report.get("programs", {}).values())
    ev = report["wsi_spot_level_evidence"]
    defined = all(ev.get(k, {}).get("found") for k in ("wsi_export_writes_one_slide_embedding_per_slide", "titan_encode_with_selection_returns_slide_embedding_and_kept_indices"))
    raw = wsi["raw_wsi_present"]
    return {
        "tile_level_spot_full_conch_vs_tile_eaf_src02_keep15": {
            "feasible_now": bool(tile_ok and prog_ok),
            "reason": "both spot-level embedding caches exist, are finite, row-identical to spots.csv order; expression + a GMT with usable programs exist"
            if tile_ok and prog_ok else "see blockers"},
        "wsi_level_spot_resolved_titan_or_wsi_eaf": {
            "feasible_now": False,
            "defined_by_current_code": False if defined else "unknown",
            "reason": "TITAN / WSI-EAF export yields ONE pooled slide embedding per slide (+ tile-retention rectangles); no per-spot / per-region "
                      "representation is defined or exported. Intermediate TITAN token states exist only as a diagnostic capture (titan_attention hidden_layers) and are not the WSI-FM representation.",
        },
        "wsi_level_section_level_slide_embedding": {
            "feasible_now": bool(wsi["full_titan_slide_embeddings"].get("exists") and wsi["eaf_wsi_slide_embeddings"].get("exists")),
            "requires_new_extraction": True,
            "raw_hest_wsis_on_disk": f"{raw['n_present']}/{raw['n_expected']}",
            "what_is_missing": [
                "grid tile cache (CONCH v1.5, 20x 512px) of the HEST slides -> Full",
                "pruned source cache of the same grid from Tile-EAF src02_keep15 -> EAF source",
                "full TITAN teacher slide embeddings (cache_wsi_teacher) -> Full TITAN",
                "WSI-EAF src01_keep15 export (export_spatial_eaf.py wsi) with manifest slide_id,source_path,teacher_path -> EAF WSI",
                "frozen registry: hest_biological_conch15_titan has no wsi checkpoint declared and status blockers",
            ],
        },
    }


# ----------------------------------------------------------------------------- csv rows / printing
def flat_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Long-format (section, key, value) rows for a CSV of all scalar findings."""
    rows: list[dict[str, Any]] = []

    def walk(prefix: str, obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(f"{prefix}.{k}" if prefix else str(k), v)
        elif isinstance(obj, list) and (len(obj) > 25 or any(isinstance(x, (dict, list)) for x in obj)):
            if len(obj) <= 25:
                for i, v in enumerate(obj):
                    walk(f"{prefix}[{i}]", v)
            else:
                rows.append({"key": prefix, "value": f"<list of {len(obj)}>"})
        else:
            rows.append({"key": prefix, "value": json.dumps(obj) if isinstance(obj, list) else obj})

    walk("", {k: v for k, v in report.items() if not k.startswith("_") and k not in ("per_slide_spot_counts",)})
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    fields = fields or sorted({k for r in rows for k in r})
    with Path(path).open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

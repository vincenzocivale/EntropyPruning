"""Shared, CPU-only loader of paired Full <-> EAF slide embeddings for representation analyses.

Reads only materialized caches (``caches/wsi_eaf/<dataset_key>/{titan,src01_keep15}/<slide>.npyd``); it never
computes an embedding. Slide ids are matched exactly and the result is sorted by slide id (deterministic).
``n_tiles`` comes from the EAF export metadata and is cross-checked against the number of coordinates stored in
the Full cache; if a slide lacks either source it is ``-1`` (never invented).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FULL_SUBDIR = "titan"
EAF_SUBDIR = "src01_keep15"
SCHEMA_KEY = "slide_embedding"


class PairingError(ValueError):
    pass


@dataclass
class PairedEmbeddings:
    dataset_key: str
    slide_ids: list
    full: np.ndarray
    eaf: np.ndarray
    n_tiles: np.ndarray                     # int64, -1 where unknown
    n_tiles_source: str
    provenance: dict = field(default_factory=dict)

    def index_of(self) -> dict:
        return {s: i for i, s in enumerate(self.slide_ids)}


def _stems(d: Path) -> list:
    return sorted(p.stem for p in d.glob("*.npyd") if (p / "metadata.json").is_file())


def _read(d: Path, name: str) -> np.ndarray:
    return np.asarray(np.load(d / f"{name}.npy"), dtype=np.float32).reshape(-1)


def _meta(d: Path) -> dict:
    return json.loads((d / "metadata.json").read_text())


def load_paired_embeddings(dataset_key: str, root=None, *, slide_ids=None) -> PairedEmbeddings:
    from src.data.wsi.layout import StoreLayout

    base = Path(StoreLayout.from_root(root).root) / "caches" / "wsi_eaf" / dataset_key
    full_dir, eaf_dir = base / FULL_SUBDIR, base / EAF_SUBDIR
    for d in (full_dir, eaf_dir):
        if not d.is_dir():
            raise FileNotFoundError(f"missing embedding cache directory: {d}")
    full_ids, eaf_ids = set(_stems(full_dir)), set(_stems(eaf_dir))
    if slide_ids is None:
        if full_ids != eaf_ids:
            raise PairingError(f"{dataset_key}: Full/EAF slide sets differ (only Full: {len(full_ids - eaf_ids)}, "
                               f"only EAF: {len(eaf_ids - full_ids)})")
        ids = sorted(full_ids)
    else:
        ids = sorted(set(slide_ids))
        missing = [s for s in ids if s not in full_ids or s not in eaf_ids]
        if missing:
            raise PairingError(f"{dataset_key}: {len(missing)} requested slides lack Full or EAF embeddings, e.g. {missing[:3]}")
    fulls, eafs, nt, shas, n_disagree = [], [], [], set(), 0
    for s in ids:
        f, e = full_dir / f"{s}.npyd", eaf_dir / f"{s}.npyd"
        a, b = _read(f, SCHEMA_KEY), _read(e, SCHEMA_KEY)
        if a.shape != b.shape:
            raise PairingError(f"{dataset_key}/{s}: dimension mismatch {a.shape} vs {b.shape}")
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise PairingError(f"{dataset_key}/{s}: non-finite embedding")
        fulls.append(a)
        eafs.append(b)
        m = _meta(e)
        shas.add(str(m.get("wsi_checkpoint_sha256")))
        n_meta = m.get("n_tiles")
        n_coord = None
        cp = f / "coords.npy"
        if cp.is_file():
            n_coord = int(np.load(cp, mmap_mode="r").shape[0])
        if n_meta is not None and n_coord is not None and int(n_meta) != n_coord:
            n_disagree += 1
        nt.append(int(n_meta) if n_meta is not None else (n_coord if n_coord is not None else -1))
    n_tiles = np.asarray(nt, dtype=np.int64)
    return PairedEmbeddings(
        dataset_key, ids, np.stack(fulls), np.stack(eafs), n_tiles,
        "eaf_export_metadata.n_tiles (fallback: len(full coords))",
        provenance=dict(n_slides=len(ids), dim=int(fulls[0].shape[0]), eaf_checkpoint_sha256=sorted(shas),
                        n_tiles_known=int((n_tiles >= 0).sum()), n_tiles_meta_vs_coords_disagree=n_disagree,
                        full_dir=str(full_dir), eaf_dir=str(eaf_dir)))

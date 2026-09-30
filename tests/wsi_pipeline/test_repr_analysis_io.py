import json

import numpy as np
import pytest

from src.wsi_pipeline.repr_analysis_io import PairingError, load_paired_embeddings


def _mk(root, key, sub, sid, vec, n_tiles=None, coords=None):
    d = root / "caches" / "wsi_eaf" / key / sub / f"{sid}.npyd"
    d.mkdir(parents=True)
    np.save(d / "slide_embedding.npy", np.asarray(vec, dtype=np.float32))
    meta = {"complete": True}
    if n_tiles is not None:
        meta.update(n_tiles=n_tiles, wsi_checkpoint_sha256="abc")
    (d / "metadata.json").write_text(json.dumps(meta))
    if coords is not None:
        np.save(d / "coords.npy", np.zeros((coords, 2)))


def test_pairs_sorted_and_reads_n_tiles(tmp_path):
    for sid, nt in (("b", 7), ("a", 5)):
        _mk(tmp_path, "k", "titan", sid, [1, 2, 3], coords=nt)
        _mk(tmp_path, "k", "src01_keep15", sid, [1, 2, 4], n_tiles=nt)
    p = load_paired_embeddings("k", tmp_path)
    assert p.slide_ids == ["a", "b"] and p.full.shape == (2, 3) and list(p.n_tiles) == [5, 7]
    assert p.provenance["eaf_checkpoint_sha256"] == ["abc"] and p.provenance["n_tiles_meta_vs_coords_disagree"] == 0


def test_unknown_n_tiles_is_minus_one_not_invented(tmp_path):
    _mk(tmp_path, "k", "titan", "a", [1, 2])
    _mk(tmp_path, "k", "src01_keep15", "a", [1, 2])
    assert list(load_paired_embeddings("k", tmp_path).n_tiles) == [-1]


def test_mismatched_sets_or_dims_raise(tmp_path):
    _mk(tmp_path, "k", "titan", "a", [1, 2])
    _mk(tmp_path, "k", "titan", "b", [1, 2])
    _mk(tmp_path, "k", "src01_keep15", "a", [1, 2])
    with pytest.raises(PairingError):
        load_paired_embeddings("k", tmp_path)
    _mk(tmp_path, "j", "titan", "a", [1, 2])
    _mk(tmp_path, "j", "src01_keep15", "a", [1, 2, 3])
    with pytest.raises(PairingError):
        load_paired_embeddings("j", tmp_path)


def test_subset_request_and_missing(tmp_path):
    for sid in "abc":
        _mk(tmp_path, "k", "titan", sid, [1])
        _mk(tmp_path, "k", "src01_keep15", sid, [1])
    assert load_paired_embeddings("k", tmp_path, slide_ids=["c", "a"]).slide_ids == ["a", "c"]
    with pytest.raises(PairingError):
        load_paired_embeddings("k", tmp_path, slide_ids=["a", "zzz"])

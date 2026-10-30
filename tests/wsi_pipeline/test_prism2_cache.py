"""PRISM2 224 px grid derivation, Full/Tile-EAF pairing audit and slide export (CPU, synthetic data)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.features import export_prism2_embeddings as ex  # noqa: E402
from scripts.features.make_prism2_coords import derive_224_grid  # noqa: E402
from src.models.wsi import prism2_encoder as pe  # noqa: E402
from src.wsi_pipeline import prism2_cache as pc  # noqa: E402
from src.wsi_pipeline.numpy_store import NumpyStoreWriter  # noqa: E402


def test_grid_geometry_and_tissue_membership():
    S = 1024  # a 40x slide: 512 px @ 20x = 1024 level-0 px, so a 224 px @ 0.5 mpp tile is 448 level-0 px
    tiles = np.array([[5000 + S * i, 7000 + S * j] for i in range(4) for j in range(3) if (i, j) != (1, 1)])
    grid, ps = derive_224_grid(tiles, S)
    assert ps == 448
    assert len(np.unique(grid, axis=0)) == len(grid) and (np.lexsort((grid[:, 0], grid[:, 1])) == np.arange(len(grid))).all()
    centre = grid + ps / 2
    inside = {tuple(t) for t in tiles}
    owner = (np.floor((centre - tiles.min(0)) / S) * S + tiles.min(0)).astype(int)
    assert all(tuple(o) in inside for o in owner)  # every cell centre lies in a TRIDENT tissue tile
    gx = np.unique(grid[:, 0])
    assert (np.diff(gx) >= ps - 1).all()  # non-overlapping lattice
    assert 4.0 < len(grid) / len(tiles) < 6.0  # ~ (512/224)^2 = 5.2 cells per TRIDENT tile
    assert not any(((centre[:, 0] >= 5000 + S) & (centre[:, 0] < 5000 + 2 * S) & (centre[:, 1] >= 7000 + S) & (centre[:, 1] < 7000 + 2 * S)))  # hole stays empty


def test_grid_rejects_off_lattice_coords():
    with pytest.raises(ValueError):
        derive_224_grid(np.array([[0, 0], [700, 0]]), 512)


def _write_tile_cache(path, coords, dim=pc.DIM, complete=True, dtype=np.float16, seed=0):
    rng = np.random.default_rng(seed)
    with NumpyStoreWriter(path, {"complete": complete, "kind": "tile_eaf"}, replace=True) as w:
        w.write("coords", np.asarray(coords, np.int64))
        w.write("tile_embeddings", rng.normal(size=(len(coords), dim)).astype(dtype))


def _pair(tmp_path, n_slides=2, n=7):
    full, eaf = tmp_path / pc.FULL_DIR, tmp_path / pc.EAF_DIR
    for i in range(n_slides):
        coords = np.stack([np.arange(n) * 224, np.full(n, i * 224)], 1)
        _write_tile_cache(full / f"s{i}.npyd", coords, seed=i)
        _write_tile_cache(eaf / f"s{i}.npyd", coords, seed=10 + i)
    return full, eaf


def test_pairing_audit_ok_and_failures(tmp_path):
    full, eaf = _pair(tmp_path)
    assert pc.pairing_audit(full, eaf, deep=True)["ok"]
    _write_tile_cache(eaf / "s1.npyd", np.stack([np.arange(7) * 224 + 1, np.full(7, 224)], 1))  # shifted coords
    _write_tile_cache(full / "extra.npyd", np.zeros((2, 2)))  # unpaired slide
    _write_tile_cache(eaf / "s0.npyd", np.stack([np.arange(7) * 224, np.zeros(7)], 1), dim=768)  # wrong dim
    report = pc.pairing_audit(full, eaf)
    text = " ".join(report["problems"])
    assert not report["ok"] and "s1: coords differ" in text and "extra: only in full" in text and "s0: eaf embeddings" in text


def test_export_slide_matches_direct_forward_and_main_dry_run(tmp_path, monkeypatch):
    monkeypatch.setenv("EAF_WSI_ROOT", str(tmp_path))
    base = tmp_path / "caches/tile_eaf/k"
    full, eaf = _pair(base)
    cfg = dict(latent_dim=64, latent_seq=8, context_dim=pc.DIM, mhsa_heads=4, perceiver_depth=1, transformer_depth=1,
               xattn_heads=4, xattn_kv_heads=2, mlp_mult=2, pooler="xattn", pooler_tokens=["contrastive"])
    enc = pe.Prism2SlideEncoder(cfg).eval()
    tiles = np.random.default_rng(0).normal(size=(9, pc.DIM)).astype(np.float16)
    got = ex.embed_slide(enc, tiles, torch.device("cpu"), autocast=False)
    ref = enc.get_base_embedding(torch.from_numpy(tiles).float()[None])[0].numpy()
    np.testing.assert_allclose(got, ref, atol=1e-6)
    assert ex.main(["--cache-key", "k", "--data-root", str(tmp_path), "--dry-run"]) == 0
    _write_tile_cache(eaf / "s0.npyd", np.zeros((3, 2)))  # break the pairing: the export must refuse
    assert ex.main(["--cache-key", "k", "--data-root", str(tmp_path), "--dry-run"]) == 2


def test_export_main_real_weights_cpu(tmp_path):
    try:
        snap = pe.find_snapshot()
    except FileNotFoundError:
        pytest.skip("PRISM2 snapshot not in the HF cache")
    from src.wsi_pipeline.io import output_is_complete
    from src.wsi_pipeline.numpy_store import read_array

    base = tmp_path / "caches/tile_eaf/k"
    _pair(base, n_slides=2, n=40)
    argv = ["--cache-key", "k", "--data-root", str(tmp_path), "--device", "cpu", "--snapshot", str(snap)]
    assert ex.main(argv) == 0
    for rep in (pc.REP_FULL, pc.REP_EAF):
        for s in ("s0", "s1"):
            p = tmp_path / "caches/wsi_eaf/k" / rep / f"{s}.npyd"
            assert output_is_complete(p, ex.SCHEMA)
            emb = read_array(p, "slide_embedding")
            assert emb.shape == (2560,) and np.isfinite(emb).all()
    assert ex.main(argv) == 0  # resume: nothing recomputed, still fine

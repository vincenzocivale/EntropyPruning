"""GigaPath chain entry points: 2x2 coords, teacher-cache record via cache_wsi_teacher.extract_one, distill shim."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
h5py = pytest.importorskip("h5py")

REPO = Path(__file__).resolve().parents[2]


def _load(rel: str):
    spec = importlib.util.spec_from_file_location(Path(rel).stem, REPO / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_make_gigapath_coords_splits_trident_tiles(tmp_path, monkeypatch):
    from src.wsi_pipeline.numpy_store import read_array, read_metadata

    mod = _load("scripts/features/make_gigapath_coords.py")
    sub, h = mod.split_2x2(np.array([[1000, 2000]]), 1024)  # 40x slide: 512 px @ 20x == 1024 px level 0
    assert h == 512 and sub.tolist() == [[1000, 2000], [1512, 2000], [1000, 2512], [1512, 2512]]
    with pytest.raises(ValueError):
        mod.split_2x2(np.zeros((1, 2)), 511)
    trident = tmp_path / "s1_patches.h5"
    with h5py.File(trident, "w") as handle:
        handle.create_dataset("coords", data=np.array([[0, 0], [512, 0]], dtype=np.int64)).attrs["patch_size_level0"] = 512
    registry = tmp_path / "reg.csv"
    registry.write_text(f"slide_id,path\ns1,{trident}\n")
    monkeypatch.setattr("sys.argv", ["x", "--coords-registry", str(registry), "--output-dir", str(tmp_path / "out")])
    assert mod.main() == 0
    out = tmp_path / "out" / "s1_patches.npyd"
    assert read_array(out, "coords").shape == (8, 2)
    assert int(read_metadata(out)["patch_size_level0"]) == 256


def test_teacher_record_via_shared_extract_one(tmp_path):
    pytest.importorskip("gigapath")
    from src.wsi_pipeline.cache_contracts import TileCacheSpec
    from src.wsi_pipeline.cache_io import TileCacheWriter
    from src.wsi_pipeline.numpy_store import read_array
    from src.wsi_pipeline.wsi_models.gigapath_attention import GigaPathAttentionAdapter
    from tests.models.test_gigapath_longnet import IN, _tiny

    n = 64
    rng = np.random.default_rng(0)
    cells = rng.permutation(20 * 20)[:n]
    coords = np.stack((cells // 20, cells % 20), 1) * 256  # 20x slide, 256 px GigaPath grid
    cache = tmp_path / "tiles" / "slide.npyd"
    cache.parent.mkdir()
    with TileCacheWriter(cache, TileCacheSpec(tile_encoder="provgigapath", patch_size=256, stride=256),
                         slide_id="slide", case_id="case", expected_n=n) as writer:
        writer.append(coords=coords, final_attention=np.full((n, 196), 1 / 196),
                      tile_embeddings=rng.standard_normal((n, IN)).astype(np.float32))
    teacher = _load("scripts/features/cache_wsi_teacher_gigapath.py")
    extract_one = teacher._extract_one()
    adapter = GigaPathAttentionAdapter(model=_tiny(), hidden_layers=(1,))
    row = extract_one(cache, model=adapter, output_dir=tmp_path / "wsi", device=torch.device("cpu"),
                      storage_dtype="float16", compression=None, patch_size_level0=None, overwrite=True,
                      max_full_attention_tiles=2048)
    assert row["status"] == "complete" and row["patch_size_level0"] == 256
    out = Path(row["path"])
    assert read_array(out, "attention/global_to_tiles_mass_share").shape == (1, 16, n)
    assert read_array(out, "auxiliary/hidden_layer_001").shape == (n, 384)
    assert read_array(out, "slide_embedding").reshape(-1).shape == (384,)


def test_distill_shim_patches_the_names_distill_wsi_titan_uses():
    pytest.importorskip("wandb")
    pytest.importorskip("gigapath")
    from src.models.wsi.dense_forecaster import WSIDenseForecaster
    from src.models.wsi.pruned_gigapath import PrunedLoRAGigaPathSlideEncoder
    from tests.models.test_gigapath_longnet import _tiny

    shim = _load("scripts/training/distill_wsi_gigapath.py")
    titan = shim._load_titan_script()
    for name in ("TitanAdapter", "PrunedLoRATitanEncoder", "_load_forecaster", "_run_epoch", "main"):
        assert hasattr(titan, name), f"distill_wsi_titan.py no longer defines {name}; update distill_wsi_gigapath.py"
    shim.patch_module(titan, tile_px_level0=256, readout="encoder_out", slide_encoder_path=None)
    student = titan.PrunedLoRATitanEncoder(
        _tiny(), WSIDenseForecaster(embed_dim=384, hidden=16, n_heads=2, n_layers=1, dropout=0.0),
        prune_layer=1, keep_ratio=0.5, patch_size_level0=512, lora_r=2, lora_alpha=4, lora_dropout=0.0,
    )
    assert isinstance(student, PrunedLoRAGigaPathSlideEncoder) and student.tile_px_level0 == 256


def test_make_gigapath_coords_manifest_mode(tmp_path, monkeypatch):
    import pandas as pd

    mod = _load("scripts/features/make_gigapath_coords.py")
    trident = tmp_path / "s1_patches.h5"
    with h5py.File(trident, "w") as handle:
        handle.create_dataset("coords", data=np.array([[0, 0]], dtype=np.int64)).attrs["patch_size_level0"] = 512
    manifest = tmp_path / "slides.csv"
    pd.DataFrame([{"slide_id": "s1", "case_id": "c1", "raw_path": "/x/s1.tiff", "coords_path": str(trident), "cohort": "A"}]).to_csv(manifest, index=False)
    monkeypatch.setattr("sys.argv", ["x", "--manifest", str(manifest), "--output-dir", str(tmp_path / "out")])
    assert mod.main() == 0
    derived = pd.read_csv(tmp_path / "out" / "manifest_2x2.csv")
    assert derived.loc[0, "coords_path"].endswith("s1_patches.npyd") and derived.loc[0, "raw_path"] == "/x/s1.tiff"


def test_gigapath_eaf_adapter_roundtrip(tmp_path):
    pytest.importorskip("gigapath")
    from src.models.wsi.dense_forecaster import WSIDenseForecaster
    from src.models.wsi.pruned_gigapath import PrunedLoRAGigaPathSlideEncoder
    from src.wsi_pipeline.wsi_models.gigapath_attention import GigaPathEAFAdapter
    from tests.models.test_gigapath_longnet import _bag, _tiny

    torch.manual_seed(3)
    forecaster = WSIDenseForecaster(embed_dim=384, hidden=16, n_heads=2, n_layers=1, dropout=0.0)
    student = PrunedLoRAGigaPathSlideEncoder(_tiny(), forecaster, prune_layer=1, keep_ratio=0.2, lora_r=2, lora_alpha=4)
    with torch.no_grad():
        for name, p in student.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.1)
    ckpt = tmp_path / "best.pt"
    torch.save({"model": student.trainable_state_dict(),
                "args": {"keep_ratio": 0.2, "prune_layer": 1, "lora_r": 2, "lora_alpha": 4, "lora_dropout": 0.05}}, ckpt)
    x, xy = _bag(150)
    student.eval()
    expected, kept = student.encode_with_selection(x[0], xy[0].long())
    adapter = GigaPathEAFAdapter(checkpoint=str(ckpt), model=_tiny(), forecaster=forecaster)
    out = adapter.encode(x[0], xy[0].long(), 256)
    torch.testing.assert_close(out.slide_embedding[0], expected, atol=1e-5, rtol=1e-4)
    assert torch.equal(out.auxiliary["kept_index"], kept)

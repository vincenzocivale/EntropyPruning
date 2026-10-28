"""Single-pass FF + EE tile cache: equivalence to the two separate adapters, cache identity, resume, atomicity."""

from __future__ import annotations

import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("peft")
h5py = pytest.importorskip("h5py")

from src.models import AttentionForecaster, ThunderBackboneAdapter  # noqa: E402
from src.models.online_tile_eaf import PrunedLoRAEncoder  # noqa: E402
from src.wsi_pipeline import dual_tile_cache as dtc  # noqa: E402
from src.wsi_pipeline.cache_contracts import TileCacheSpec  # noqa: E402
from src.wsi_pipeline.cache_io import validate_cache  # noqa: E402
from src.wsi_pipeline.model_adapters import HookedViTTileTeacherAdapter  # noqa: E402
from src.wsi_pipeline.tile_cache_pipeline import THUNDER_REVISION, TileCacheItem  # noqa: E402
from tests.models.test_gigapath_tile import _tiny  # noqa: E402


def _dual(perturb_lora: bool = True):
    model, transform = _tiny()
    frozen = copy.deepcopy(model)
    adapter = ThunderBackboneAdapter(model, transform=transform)
    forecaster = AttentionForecaster(embed_dim=48, hidden=16, n_heads=2, n_layers=1, dropout=0.0)
    encoder = PrunedLoRAEncoder(model, adapter, forecaster, prune_layer=2, keep_ratio=0.25, lora_r=2).eval()
    if perturb_lora:  # make the LoRA branch non-zero so "adapters disabled" is actually tested
        with torch.no_grad():
            for name, p in encoder.named_parameters():
                if "lora_B" in name:
                    p.normal_(0, 0.5)
    dual = dtc.DualTileTeacher(encoder, n_patches=16, transform=transform, input_size=32, full_name="tinygp",
                               pruned_revision="pruned:test")
    return dual, frozen, encoder


def test_dual_outputs_equal_separate_full_and_pruned_paths():
    dual, frozen, encoder = _dual()
    images = torch.randn(3, 3, 32, 32)
    full = dual.extract_full(images)
    reference = HookedViTTileTeacherAdapter(frozen, name="tinygp").extract_final(images)
    torch.testing.assert_close(full.tile_embeddings, reference.tile_embeddings)
    torch.testing.assert_close(full.final_attention, reference.final_attention)
    pruned = dual.extract_pruned(images)
    with torch.no_grad():
        torch.testing.assert_close(pruned.tile_embeddings, encoder(images).to(torch.float16))
    assert not torch.allclose(pruned.tile_embeddings.float(), full.tile_embeddings.float(), atol=1e-3)
    # adapters are re-enabled after the full arm
    assert all(not getattr(m, "disable_adapters", False) for m in encoder.modules() if hasattr(m, "lora_A"))


def test_specs_match_eaf_cache_tile_identity():
    dual, _, _ = _dual(perturb_lora=False)
    full, pruned = dual.specs(patch_size=256, stride=256, dataset="d")
    assert full.cache_id == TileCacheSpec(tile_encoder="tinygp", model_revision=THUNDER_REVISION, patch_size=256,
                                          stride=256, dataset="d").cache_id
    assert pruned.cache_id == TileCacheSpec(tile_encoder="tinygp", model_revision="pruned:test", patch_size=256,
                                            stride=256, dataset="d").cache_id
    assert full.cache_id != pruned.cache_id


class _FakeSlideDataset(torch.utils.data.Dataset):
    def __init__(self, wsi_path, coords_path, transform, *, output_size, openslide_cache_bytes=0):
        with h5py.File(coords_path, "r") as f:
            self.coords = f["coords"][:]
        self.g = torch.Generator().manual_seed(0)
        self.images = torch.randn(len(self.coords), 3, output_size, output_size, generator=self.g)

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        return self.images[i], torch.as_tensor(self.coords[i])


def _item(tmp_path, n=10):
    coords = tmp_path / "s_patches.h5"
    with h5py.File(coords, "w") as f:
        f.create_dataset("coords", data=np.arange(2 * n).reshape(n, 2) * 256).attrs["patch_size_level0"] = 256
    return TileCacheItem(slide_id="s", case_id="c", wsi_path=tmp_path / "s.svs", coords_path=coords)


def test_cache_slide_dual_writes_resumes_and_is_atomic(tmp_path, monkeypatch):
    monkeypatch.setattr(dtc, "OpenSlideCoordinateDataset", _FakeSlideDataset)
    dual, frozen, _ = _dual()
    full_spec, pruned_spec = dual.specs(patch_size=256, stride=256)
    config = dtc.DualCacheConfig(full_dir=tmp_path / "full", pruned_dir=tmp_path / "pruned", batch_size=4,
                                 num_workers=0, device="cpu", compression=None)
    item = _item(tmp_path)
    row = dtc.cache_slide_dual(item, dual=dual, full_spec=full_spec, pruned_spec=pruned_spec, config=config)
    assert row["full_status"] == row["pruned_status"] == "built" and row["n_tiles"] == 10
    full_info = validate_cache(row["full_path"], expected_kind="tile_eaf")
    assert full_info["spec"]["cache_id"] == full_spec.cache_id and full_info["n_tiles"] == 10
    from src.wsi_pipeline.numpy_store import read_array

    emb = read_array(row["full_path"], "tile_embeddings")
    ref = HookedViTTileTeacherAdapter(frozen, name="tinygp").extract_final(_FakeSlideDataset(None, item.coords_path, None, output_size=32).images)
    np.testing.assert_allclose(emb, ref.tile_embeddings.numpy(), atol=1e-3)
    # resume: both valid -> nothing recomputed
    calls = {"full": 0}
    orig = dual.extract_full
    dual.extract_full = lambda images: (calls.__setitem__("full", calls["full"] + 1), orig(images))[1]
    again = dtc.cache_slide_dual(item, dual=dual, full_spec=full_spec, pruned_spec=pruned_spec, config=config)
    assert again["full_status"] == again["pruned_status"] == "skipped_valid" and calls["full"] == 0
    # only the missing arm is rebuilt
    import shutil

    shutil.rmtree(row["pruned_path"])
    third = dtc.cache_slide_dual(item, dual=dual, full_spec=full_spec, pruned_spec=pruned_spec, config=config)
    assert third["full_status"] == "skipped_valid" and third["pruned_status"] == "built" and calls["full"] == 0
    # atomic failure: an error mid-slide leaves neither arm's file behind
    config2 = dtc.DualCacheConfig(full_dir=tmp_path / "f2", pruned_dir=tmp_path / "p2", batch_size=4, num_workers=0,
                                  device="cpu", compression=None)
    seen = {"n": 0}
    orig_pruned = dual.extract_pruned

    def boom(images):
        seen["n"] += 1
        if seen["n"] == 2:
            raise RuntimeError("boom")
        return orig_pruned(images)

    dual.extract_pruned = boom
    rows = dtc.cache_many_slides_dual([item], dual=dual, full_spec=full_spec, pruned_spec=pruned_spec, config=config2)
    assert rows[0]["status"] == "error" and "boom" in rows[0]["error"]
    assert not (tmp_path / "f2" / "s.npyd").exists() and not (tmp_path / "p2" / "s.npyd").exists()

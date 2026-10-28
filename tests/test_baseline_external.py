"""CPU tests for src/wsi_pipeline/baseline_external.py (Virchow2 / GigaPath-Flash plumbing, no download)."""
import pytest

torch = pytest.importorskip("torch")

from src.wsi_pipeline import baseline_external as bx  # noqa: E402


def test_virchow2_adapter_plumbing_with_random_vit(monkeypatch):
    """load_tile_encoder('virchow2') -> repo adapter; tile_embed_fn = class token (EAGLE output[:, 0]); no download."""
    timm = pytest.importorskip("timm")
    from timm.data import create_transform, resolve_data_config

    vit = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0, global_pool="", reg_tokens=4)
    tf = create_transform(**resolve_data_config(vit.pretrained_cfg, model=vit))
    monkeypatch.setattr(bx, "_virchow2_model", lambda: (vit, tf, 224))
    ad = bx.load_tile_encoder("virchow2", device="cpu")
    assert ad.revision.startswith("hf:paige-ai/Virchow2@31586458") and ad.input_size == 224
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = bx.tile_embed_fn(ad)(x)
        assert torch.equal(out, vit(x)[:, 0]) and out.shape == (2, 192)


def test_split_2x2_is_exact_quarter_grid():
    import numpy as np

    sub, h = bx.split_2x2(np.array([[0, 0], [512, 1024]]), 512)
    assert h == 256 and sub.tolist() == [[0, 0], [256, 0], [0, 256], [256, 256],
                                         [512, 1024], [768, 1024], [512, 1280], [768, 1280]]


def test_gigapath_flash_tile_adapter_plumbing_with_random_vit(monkeypatch):
    """load_tile_encoder('gigapath_flash') -> adapter with the official 256 -> crop 224 transform; CLS 384-d."""
    timm = pytest.importorskip("timm")
    from PIL import Image

    vit = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=0, depth=2)
    monkeypatch.setattr(bx, "_hf_file", lambda name: "/nonexistent/" + name)  # must never be reached
    tf = __import__("torchvision").transforms
    transform = tf.Compose([tf.Resize(256, interpolation=tf.InterpolationMode.BICUBIC), tf.CenterCrop(224),
                            tf.ToTensor(), tf.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    monkeypatch.setattr(bx, "_gigapath_flash_model", lambda: (vit, transform, bx.GIGAPATH_TILE_PX))
    ad = bx.load_tile_encoder("gigapath_flash", device="cpu")
    assert ad.revision == "hf:prov-gigapath/prov-gigapath-flash@685a3c816fb7" and ad.input_size == 256
    x = ad.transform(Image.new("RGB", (256, 256))).unsqueeze(0)
    assert x.shape == (1, 3, 224, 224)
    with torch.no_grad():
        assert torch.equal(bx.tile_embed_fn(ad)(x), vit(x)) and vit(x).shape == (1, 384)


def test_uni_tile_encoder_official_recipe(monkeypatch, tmp_path):
    """TC-SSA's UNI v1: ABMILX uni_v1 kwargs, strict load of the pinned file, Resize 224 + ImageNet norm, pooled CLS."""
    timm = pytest.importorskip("timm")
    import huggingface_hub
    from PIL import Image

    seen, create = {}, timm.create_model

    def tiny(name, **kw):  # same kwargs, ViT-L swapped for a 2-block tiny ViT (no download)
        seen.update(name=name, **kw)
        return create("vit_tiny_patch16_224", depth=2, **kw)

    torch.save(tiny("x", init_values=1e-5, num_classes=0, dynamic_img_size=True).state_dict(), tmp_path / "w.bin")
    monkeypatch.setattr(timm, "create_model", tiny)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda repo, f, revision: seen.update(repo=repo, rev=revision) or str(tmp_path / "w.bin"))
    ad = bx.load_tile_encoder("uni", device="cpu")
    assert seen["name"] == "vit_large_patch16_224" and seen["init_values"] == 1e-5 and seen["num_classes"] == 0
    assert seen["repo"] == "MahmoodLab/UNI" and seen["rev"] == bx.REFERENCES["uni"]["weights_revision"]
    assert ad.revision == "hf:MahmoodLab/UNI@b55a5ec6cade" and ad.input_size == bx.UNI_TILE_PX == 256
    x = ad.transform(Image.new("RGB", (256, 256), (255, 255, 255))).unsqueeze(0)
    assert x.shape == (1, 3, 224, 224) and torch.allclose(x[0, :, 0, 0], torch.tensor([(1 - .485) / .229, (1 - .456) / .224, (1 - .406) / .225]))
    with torch.no_grad():
        assert bx.tile_embed_fn(ad)(x).shape == (1, 192)


def test_gigapath_flash_slide_embed_fn_coords_in_20x_pixels():
    """Mocked LongNetViT: batch dim added, coords level-0 -> 20x px (x 256 / sub-tile size), last-layer CLS out."""
    seen = {}

    def model(f, xy):
        seen.update(f=f, xy=xy)
        return [f.sum(1)]  # LongNetViT returns a list of [B, D] outcomes

    fn = bx.slide_embed_fn(model)
    feats, xy = torch.randn(4, 384), torch.tensor([[0, 0], [512, 0], [0, 512], [512, 512]])  # 40x: sub-tile = 512 l0
    out = fn(feats, xy, 512)
    assert out.shape == (384,) and seen["f"].shape == (1, 4, 384)
    assert seen["xy"][0].tolist() == [[0, 0], [256, 0], [0, 256], [256, 256]]  # -> pos = floor(xy/256) adjacent


def test_attn_lse_matches_softmax_attention():
    q, k, v = (torch.randn(2, 7, 3, 8) for _ in range(3))
    out, lse = bx._attn_lse(q, k, v)
    ref = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    assert torch.allclose(out, ref.transpose(1, 2), atol=1e-5) and lse.shape == (2, 3, 7)
    s = (q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2)) * 8 ** -0.5
    assert torch.allclose(lse, s.logsumexp(-1), atol=1e-5)


def test_gigapath_flash_official_longnet_random_init_cpu():
    """The official gigapath_slide_enc12l384d (random init, no download) runs through the attention stand-in."""
    pytest.importorskip("gigapath")
    bx.attention_kernel()
    import timm

    m = timm.create_model("gigapath_slide_enc12l384d", pretrained=False, in_chans=384, slide_ngrids=64).eval()
    sub, h = bx.split_2x2(torch.tensor([[0, 0], [512, 0], [512, 512]]).numpy(), 512)
    with torch.no_grad():
        out = bx.slide_embed_fn(m)(torch.randn(len(sub), 384), torch.from_numpy(sub), h)
    assert out.shape == (384,) and torch.isfinite(out).all()


def test_gigapath_flash_timing_arm_parse_run_and_skip(monkeypatch, tmp_path):
    import numpy as np

    from src.wsi_pipeline import efficiency as ef

    arm = ef.parse_arm("bl__gigapath_flash__all__none__longnet")
    assert (arm.method, arm.knob, arm.eaf, arm.readout) == ("gigapath_flash", "all", "none", "longnet")
    for bad in ("bl__gigapath_flash__all__tile_wsi__titan", "bl__gigapath_flash__all__none__titan",
                "bl__gigapath_flash__r0.10__none__longnet", "bl__random_k__r0.10_s0__none__longnet"):
        with pytest.raises(ValueError):
            ef.parse_arm(bad)
    coords, _ = bx.split_2x2(np.array([[0, 0], [512, 0]]), 512)
    m = ef.ArmModels(tile_encoder=lambda x: x.flatten(1)[:, :384], slide_encoder=lambda f, xy: f.mean(0))
    r = ef.run_arm_once(arm, m, coords=coords, slide_row={"slide_id": "s"}, device=torch.device("cpu"),
                        batches_for=lambda idx: [torch.randn(len(idx), 3, 16, 16)], amp_dtype=None)
    assert r["n_tiles_encoded"] == 8 and r["n_tiles_selected"] == 8
    # gated / missing weights -> RuntimeError at load time (the benchmark records a 'skipped:' row)
    monkeypatch.setattr(bx, "load_slide_encoder", lambda **k: (_ for _ in ()).throw(OSError("403 gated")))
    with pytest.raises(RuntimeError, match="gated"):
        ef.ModelBank(eaf_wsi_root=tmp_path, device="cpu").arm_models(arm)


def test_gigapath_flash_exporter_cpu_mocked(monkeypatch, tmp_path):
    """export_baseline_embeddings --method gigapath_flash: every native tile -> mocked LongNet -> fm_output.v1."""
    import json

    import numpy as np

    from scripts.features import export_baseline_embeddings as ex
    from src.wsi_pipeline.io import output_is_complete
    from src.wsi_pipeline.numpy_store import NumpyStoreWriter

    root = tmp_path / "gpf"
    cache = tmp_path / "caches/tile_eaf/smoke_v1/gigapath_flash@0.5mpp"
    coords, h = bx.split_2x2(np.array([[0, 0], [1024, 0]]), 1024)  # a 40x slide: sub-tile = 512 l0 px
    with NumpyStoreWriter(cache / "s1.npyd", {"complete": True}) as st:
        st.write("coords", coords)
        st.write("tile_embeddings", np.random.rand(len(coords), 384).astype(np.float16))
    with NumpyStoreWriter(cache / "_coords" / "s1.npyd", {"patch_size_level0": h}) as st:
        st.write("coords", coords)
    seen = {}
    monkeypatch.setenv("EAF_WSI_ROOT", str(tmp_path))
    monkeypatch.setattr(bx, "load_slide_encoder", lambda **k: "model")
    monkeypatch.setattr(bx, "slide_embed_fn", lambda m: lambda f, xy, sub: seen.update(sub=sub, n=len(f)) or f.mean(0))
    monkeypatch.setattr(bx, "attention_kernel", lambda: "mock")
    for bad in (["--eaf", "tile", "--readout", "longnet"], ["--eaf", "none", "--readout", "titan"],
                ["--eaf", "none", "--readout", "longnet", "--budgets", "0.1"]):
        with pytest.raises(SystemExit):
            ex.main(["--cache-key", "smoke_v1", "--method", "gigapath_flash", *bad, "--device", "cpu"])
    assert ex.main(["--cache-key", "smoke_v1", "--method", "gigapath_flash", "--eaf", "none", "--readout", "longnet",
                    "--device", "cpu", "--out-root", str(root)]) == 0
    rep = root / "bl__gigapath_flash__all__none__longnet"
    assert output_is_complete(rep / "s1.npyd", ex.SCHEMA) and seen == {"sub": 512, "n": 8}
    prov = json.loads((rep / "provenance.json").read_text())
    assert prov["reference"]["commit"].startswith("55431e0") and prov["n_slides_complete"] == 1
    assert (rep / "selection.csv").read_text().count("complete") == 1

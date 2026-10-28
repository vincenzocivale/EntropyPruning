"""Prov-GigaPath LongNet re-implementation, CLS-attention target and pruned LoRA encoder.

Tiny random ``LongNetViT`` built from the installed official package (3 layers, 384-d, 16 heads), with small
segment lengths so the tests exercise segmentation, dilation and head grouping. CPU only, no weights needed.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gigapath")
pytest.importorskip("peft")

from src.models.wsi.dense_forecaster import WSIDenseForecaster, WSIDenseForecasterALiBi  # noqa: E402
from src.models.wsi.gigapath_longnet import (  # noqa: E402
    LongNetGeometry,
    cls_attention_from_layer_input,
    cls_key_multiplicity,
    exact_attn_lse,
    install_exact_attention_kernel,
    longnet_geometry,
    run_longnet_vit,
    to_gigapath_coords,
)
from src.models.wsi.pruned_gigapath import PrunedLoRAGigaPathSlideEncoder  # noqa: E402

IN = 32
GEOMETRIES = {
    "gigapath_ratios": ([16, 32, 64, 128, 256], [1, 2, 4, 8, 16]),  # official ratios, shrunk segments
    "non_divisor_ratio": ([24, 48], [1, 3]),  # 16 heads % 3 != 0 -> head padding path
}


def _tiny(geometry="gigapath_ratios", seed=0):
    install_exact_attention_kernel()
    from gigapath.slide_encoder import LongNetViT

    torch.manual_seed(seed)
    model = LongNetViT(in_chans=IN, embed_dim=384, depth=3, slide_ngrids=64, tile_size=256,
                       dropout=0.0, drop_path_rate=0.0, global_pool=False)
    sl, dr = GEOMETRIES[geometry]
    model.encoder.args.segment_length = list(sl)
    model.encoder.args.dilated_ratio = list(dr)
    for layer in model.encoder.layers:  # peakier attention than xavier init
        layer.self_attn.q_proj.weight.data.mul_(3.0)
    return model.eval()


def _bag(n, seed=1):
    g = torch.Generator().manual_seed(seed)
    cells = torch.randperm(40 * 40, generator=g)[:n]
    grid = torch.stack((cells // 40, cells % 40), dim=1)
    coords20 = (grid * 256).float()[None]
    return torch.randn(1, n, IN, generator=g), coords20


@pytest.mark.parametrize("geometry", sorted(GEOMETRIES))
@pytest.mark.parametrize("n", [10, 200])
def test_reimplementation_matches_official_forward(geometry, n):
    model = _tiny(geometry)
    x, xy = _bag(n)
    with torch.no_grad():
        official = model(x, xy)[0]
        official_all = model(x, xy, all_layer_embed=True)
        ours = run_longnet_vit(model, x, xy, hidden_layers=(0, 1, -1))
        ours_last = run_longnet_vit(model, x, xy, readout="last_layer_embed")
        states = model.encoder(src_tokens=None, token_embeddings=_embedded(model, x, xy),
                               return_all_hiddens=True)["encoder_states"]
    torch.testing.assert_close(ours.embedding, official, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(ours_last.embedding, official_all[-1], atol=1e-5, rtol=1e-4)
    for layer in (0, 1, 2):
        torch.testing.assert_close(ours.hidden[layer], states[layer + 1][:, 1:], atol=1e-5, rtol=1e-4)


def _embedded(model, x, xy):
    from src.models.wsi.gigapath_longnet import _embed

    return _embed(model, x, xy)


def test_multiplicity_matches_dilated_geometry():
    geo = LongNetGeometry(segment_lengths=(1024, 5792, 32768), dilated_ratios=(1, 2, 4), num_heads=16, head_dim=48)
    m = cls_key_multiplicity(3000, geo)
    assert m.shape == (16, 3000)
    assert (m[:, :1024] >= 1).all()  # branch 0: every head sees the first segment densely
    assert torch.equal(m[0, [0, 2, 4, 1024, 1025, 1026, 1028]], torch.tensor([3.0, 2, 3, 2, 0, 1, 2]))  # 1024: br1+br2; 1026: br1 only
    assert (m[8:, 1024:] == 0).all()  # heads 8..15 never see past the first 1024 tokens
    assert (m[:, 1025::2] == 0).all()  # odd positions beyond segment 0 are invisible to CLS
    # head grouping with padding: 16 heads, dr=3 -> groups of ceil(16/3)=6 heads
    m3 = cls_key_multiplicity(30, LongNetGeometry((10, 30), (1, 3), 16, 24))
    assert (m3[:, 3] == 2).sum() == 6 and (m3[:6, 12] == 1).all() and (m3[6:, 12] == 0).all() and (m3[:, 13] == 0).all()


@pytest.mark.parametrize("geometry", sorted(GEOMETRIES))
@pytest.mark.parametrize("n", [12, 300])
def test_effective_cls_attention_reconstructs_the_real_cls_output(geometry, n):
    """sum_j p_h(j) v_h(j) -> inner LN -> out_proj must equal the dilated layer's actual CLS output."""
    model = _tiny(geometry)
    x, xy = _bag(n)
    layer = model.encoder.layers[-1]
    seen = {}
    def grab_input(_m, _a, kwargs):
        seen["x"] = kwargs["query"]

    def grab_output(_m, _a, _k, out):
        seen["out"] = out[0]

    pre = layer.self_attn.register_forward_pre_hook(grab_input, with_kwargs=True)
    post = layer.self_attn.register_forward_hook(grab_output, with_kwargs=True)
    try:
        with torch.no_grad():
            model(x, xy)
    finally:
        pre.remove()
        post.remove()
    attn = layer.self_attn
    geo = longnet_geometry(model)
    with torch.no_grad():
        probs = cls_attention_from_layer_input(attn, seen["x"], geo)
        v = attn.v_proj(seen["x"]).view(1, n + 1, geo.num_heads, geo.head_dim)
        mixed = torch.einsum("bhl,blhd->bhd", probs["dilated_effective"], v).reshape(1, 1, -1)
        if attn.inner_attn_ln is not None:
            mixed = attn.inner_attn_ln(mixed)
        rebuilt = attn.out_proj(mixed)[:, 0]
    torch.testing.assert_close(rebuilt, seen["out"][:, 0], atol=1e-5, rtol=1e-4)
    for value in probs.values():
        torch.testing.assert_close(value.sum(-1), torch.ones(1, geo.num_heads))
    if geometry == "gigapath_ratios" and n > 16:  # beyond segment 0 the dilated pattern zeroes odd positions; the dense-equivalent target does not
        assert (probs["dilated_effective"][0, :, 17::2] == 0).all()
        assert (probs["dense_equiv"] > 0).all()


def test_exact_attn_lse_cpu_matches_reference():
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, 37, 4, 8, generator=g) for _ in range(3))
    out, lse = exact_attn_lse(q, k, v)
    s = torch.einsum("blhd,bmhd->bhlm", q, k) / 8 ** 0.5
    torch.testing.assert_close(lse, s.logsumexp(-1))
    torch.testing.assert_close(out, torch.einsum("bhlm,bmhd->blhd", s.softmax(-1), v), atol=1e-5, rtol=1e-5)


def test_coords_conversion_matches_gigapath_grid():
    coords_l0 = torch.tensor([[0, 0], [512, 0], [1024, 1536]])  # 40x scan: one 256 px @ 20x tile = 512 px level 0
    xy = to_gigapath_coords(coords_l0, 512)
    assert torch.equal(torch.floor(xy / 256), torch.tensor([[0.0, 0], [1, 0], [2, 3]]))


@pytest.mark.parametrize("forecaster_cls", [WSIDenseForecaster, WSIDenseForecasterALiBi])
def test_pruned_lora_gigapath_encoder(forecaster_cls):
    model = _tiny()
    n = 300
    x, xy20 = _bag(n)
    coords_l0 = xy20[0].long()  # 20x scan: level-0 == 20x pixels, tile pitch 256
    with torch.no_grad():
        reference = model(x, xy20)[0][0]
        hidden1 = run_longnet_vit(model, x, xy20, hidden_layers=(1,)).hidden[1]
    forecaster = forecaster_cls(embed_dim=384, hidden=32, n_heads=2, n_layers=1, dropout=0.0)
    student = PrunedLoRAGigaPathSlideEncoder(model, forecaster, prune_layer=1, keep_ratio=0.15, lora_r=2)
    student.eval()
    embedding, kept = student.encode_with_selection(x[0], coords_l0)
    assert embedding.shape == (384,) and kept.shape == (45,)  # round(300 * 0.15)
    assert torch.equal(kept, kept.sort().values)  # input order preserved for LongNet's dilation
    with torch.no_grad():
        scores = forecaster(hidden1, xy20) if forecaster_cls is WSIDenseForecasterALiBi else forecaster(hidden1)
    assert set(kept.tolist()) == set(scores[0].topk(45).indices.tolist())
    # LoRA B == 0 at init and keep=1: the student is exactly the frozen encoder.
    student.keep_ratio = 1.0
    torch.testing.assert_close(student(x[0], coords_l0), reference, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(student.full_teacher_embedding(x[0], coords_l0), reference, atol=1e-5, rtol=1e-4)
    student.keep_ratio = 0.15
    student.train()
    base_dropouts = [m for name, m in student.raw_model.named_modules()
                     if "lora_" not in name and (isinstance(m, torch.nn.Dropout) or type(m).__name__ == "DropPath")]
    assert base_dropouts and not any(m.training for m in base_dropouts)
    student(x[0], coords_l0).pow(2).sum().backward()
    grads = {name: p.grad for name, p in student.named_parameters() if p.requires_grad}
    assert grads and all("lora_" in name for name in grads)
    assert any(g is not None and float(g.abs().sum()) > 0 for g in grads.values())
    state = student.trainable_state_dict()
    student.load_trainable_state_dict(state)
    assert not any("patch_embed" in name for name in state)


def test_attention_adapter_record_shapes(tmp_path):
    from src.wsi_pipeline.io import WSIOutputRecord, write_wsi_output_record
    from src.wsi_pipeline.numpy_store import read_array
    from src.wsi_pipeline.wsi_models.gigapath_attention import GigaPathAttentionAdapter

    model = _tiny()
    n = 120
    x, xy20 = _bag(n)
    adapter = GigaPathAttentionAdapter(model=model, hidden_layers=(1,))
    out = adapter.encode(x[0], xy20[0].long(), 256)
    assert out.slide_embedding.shape == (1, 384)
    for key in ("global_to_tiles_mass_share", "global_to_tiles_dilated_effective"):
        assert out.attention[key].shape == (1, 16, n)
        assert float(out.attention[key].sum(-1).max()) <= 1.0 + 1e-5
    assert out.auxiliary["hidden_layer_001"].shape == (n, 384)
    path = tmp_path / "slide.npyd"
    write_wsi_output_record(path, WSIOutputRecord(
        slide_id="slide", slide_embedding=out.slide_embedding.numpy(), coords=xy20[0].numpy().astype(np.int64),
        attention={k: v.numpy() for k, v in out.attention.items()},
        auxiliary={k: v.numpy() for k, v in out.auxiliary.items()}, metadata=dict(out.metadata)))
    target = read_array(path, "attention/global_to_tiles_mass_share")
    assert target.shape == (1, 16, n)  # [layers, heads, tiles]: WSIForecasterDataset selects layer -1, mean heads
    assert read_array(path, "auxiliary/hidden_layer_001").shape == (n, 384)

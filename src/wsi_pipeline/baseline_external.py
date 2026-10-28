"""External encoders of the wsi_baselines_v1 competitors (docs/wsi_baselines.md).

Virchow2: EAGLE's re-encoder for the original-EAGLE arm (``eagle k<k>_virchow2``).
GigaPath-Flash: its own original pipeline (ViT-S/16 384-d tile encoder -> LongNet 12L/384d slide encoder, CLS).
UNI (v1, ViT-L/16, 1024-d): TC-SSA's MIL feature extractor (256 px @ 20x, CLAM-style, ABMILX's uni_v1 extraction).

    load_tile_encoder("virchow2" | "gigapath_flash" | "uni", *, device, hf_token=None) -> HookedViTTileTeacherAdapter
        .transform (PIL -> tensor), .input_size (224 | 256), .model
    tile_embed_fn(adapter) -> fn(images[B,3,H,W] on device) -> tensor[B,D]   (class token)
    load_slide_encoder("gigapath_flash", *, device) -> LongNetViT;  slide_embed_fn(model) -> fn(feats, coords_l0, sub_l0)
    split_2x2(coords, patch_size_level0) -> (sub-tile coords, sub-tile level-0 size)
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

# Exact reference used for re-implementation; recorded verbatim in every provenance.json.
REFERENCES: dict[str, dict[str, Any]] = {
    "virchow2": {
        "weights": "https://huggingface.co/paige-ai/Virchow2",
        "weights_revision": "3158645804b69e3f3bc4439d4116edddf0840a72",
        "paper": "arXiv:2408.00738",
        "license": "CC-BY-NC-ND-4.0 (gated; non-commercial, no derivatives/redistribution)",
        "usage_reference": "KatherLab/EAGLE@8d6af5a eagle/main_feature_extraction.py L54-85 (timm hf-hub, "
                           "mlp_layer=SwiGLUPacked, act_layer=SiLU, resolve_data_config transform) and L374-386 "
                           "(fp16 autocast on CUDA, fp32 on CPU, class token output[:, 0], 1280-d)",
    },
    "gigapath_flash": {
        "repo": "https://github.com/prov-gigapath/prov-gigapath",
        "commit": "55431e04ff853a08f752a0ba42e6e9c48e60c776",
        "weights": "https://huggingface.co/prov-gigapath/prov-gigapath-flash",
        "weights_revision": "685a3c816fb7bfd4fec697d7f1ed7da57f2e8e86",
        "paper": "Usuyama et al., GigaPath-Flash and GigaTIME-Flash, arXiv:2607.18218 (2026)",
        "license": "Apache-2.0 (code and weights); model card: research use only, no deployed/clinical use; gated (auto)",
        "usage_reference": "gigapath/tile_encoder.py L26-52 (gigapath_tile_enc_dinov2s, ViT-S/16 SwiGLU, 384-d CLS) and "
                           "L55-95 (create_model); gigapath/pipeline.py L106-115 (Resize 256 bicubic, CenterCrop 224, "
                           "ImageNet norm), L158 / L186 (fp16 autocast); gigapath/slide_encoder.py L167-180 "
                           "(pos = floor(coord/256)), L215-221 (global_pool=False -> last-layer norm CLS), L274-279 "
                           "(gigapath_slide_enc12l384d); demo/1_slide_mpp_check.py L12-14 (0.5 MPP)",
    },
    "uni": {
        "weights": "https://huggingface.co/MahmoodLab/UNI (UNI v1, ViT-L/16, Mass-100K, 1024-d; not UNI2-h)",
        "weights_revision": "b55a5ec6cade1a39edfe6534189a9b8ca7a022f0",
        "paper": "Chen et al., Nat Med 2024 (UNI)",
        "license": "CC-BY-NC-ND-4.0 (gated; non-commercial, no derivatives/redistribution)",
        "usage_reference": "TC-SSA@fbadc98 README L157-172 (MIL baselines = ABMILX Table 1/2 UNI rows) and L188 "
                           "('UNI (MIL/PANDA)'), tools/eval.py L12 + tools/preprocess/prepare_data.py L6 "
                           "(features = Dearcat/CPathPatchFeature <ds>/uni/pt_files); ABMILX (arXiv:2506.02408) App. B.2 "
                           "(256x256 non-overlapping, 20x, CLAM tissue patching) and DearCaat/E2E-WSI-ABMILX@cb0fd82 "
                           "CLAM/models/builder.py L48-55 (timm vit_large_patch16_224, init_values=1e-5, num_classes=0, "
                           "dynamic_img_size=True -> pooled CLS), CLAM/utils/transform_utils.py L3-12 + constants.py L1-2, L17-21 "
                           "(Resize(224), ToTensor, ImageNet mean/std), extract_features_fp.py L76 (target_patch_size 224)",
    },
}
UNI_HF = "MahmoodLab/UNI"
UNI_TILE_PX = 256  # 256 px @ 20x (= one quarter of a TRIDENT 512 px @ 20x tile, split_2x2)
GIGAPATH_FLASH_HF = "prov-gigapath/prov-gigapath-flash"
GIGAPATH_TILE_PX = 256  # official tile: 256 px at 0.5 MPP (= one quarter of a TRIDENT 512 px @ 20x tile)


def split_2x2(coords, patch_size_level0: int) -> tuple[np.ndarray, int]:
    """Exact 2x2 split of square tiles: [N,2] level-0 xy -> ([4N,2] sub-tile xy, sub-tile level-0 size).

    GigaPath-Flash's native grid (256 px at 0.5 MPP) from the TRIDENT 512 px @ 20x tissue tiles, so every arm shares
    one tissue mask. Order: per tile (0,0), (h,0), (0,h), (h,h)."""
    h = int(patch_size_level0) // 2
    off = np.array([[0, 0], [h, 0], [0, h], [h, h]], dtype=np.int64)
    return (np.asarray(coords, np.int64)[:, None, :2] + off[None]).reshape(-1, 2), h


def _hf_file(name: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(GIGAPATH_FLASH_HF, name, revision=REFERENCES["gigapath_flash"]["weights_revision"])


def _gigapath_flash_model():
    """Official tile_encoder.create_model on the pinned pytorch_model.bin + the pipeline.py L106-115 transform."""
    from gigapath import tile_encoder as te
    from torchvision import transforms

    model = te.create_model(_hf_file("pytorch_model.bin"))
    transform = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(224),
        transforms.ToTensor(), transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])
    return model, transform, GIGAPATH_TILE_PX


def _attn_lse(q, k, v, dropout=0.0, bias=None, softmax_scale=None, is_causal=False):
    """Exact (non-fused) stand-in for flash_attn_func as torchscale calls it: q/k/v [B,L,H,D] -> (out, lse[B,H,L])."""
    assert bias is None and not is_causal and not dropout
    qh, kh, vh = (t.transpose(1, 2).float() for t in (q, k, v))
    s = (qh @ kh.transpose(-1, -2)) * (softmax_scale or qh.shape[-1] ** -0.5)
    return (s.softmax(-1) @ vh).transpose(1, 2).to(q.dtype), s.logsumexp(-1)


def attention_kernel() -> str:
    """LongNet's dilated attention requires flash_attn_func (official config flash_attention=True). Without the
    flash_attn package (CPU, or eaf_env without it) install the exact torch stand-in above."""
    import gigapath.slide_encoder  # noqa: F401  (puts the vendored torchscale on sys.path)
    from torchscale.component import multihead_attention as mha

    if mha.flash_attn_func is None:
        mha.flash_attn_func = _attn_lse
    return "flash_attn" if mha.flash_attn_func is not _attn_lse else "torch_exact_softmax_lse (flash_attn not installed)"


def load_slide_encoder(method: str = "gigapath_flash", *, device: Any = "cpu"):
    """Official slide_encoder.create_model(slide_encoder.pth, "gigapath_slide_enc12l384d", 384), global_pool=False."""
    if method != "gigapath_flash":
        raise ValueError(f"no slide encoder for {method!r}")
    attention_kernel()
    from gigapath import slide_encoder as se

    return se.create_model(_hf_file("slide_encoder.pth"), "gigapath_slide_enc12l384d", 384).to(device).eval()


def slide_embed_fn(model) -> Callable:
    """fn(feats[N,384], coords_l0[N,2] sub-tile xy, sub_l0 = sub-tile level-0 size) -> [384] last-layer CLS.
    Coords go in 20x pixels (level-0 * 256 / sub_l0), so pos = floor(coord / 256) is the native tile index."""
    def fn(feats, coords_l0, sub_l0: int):
        xy = coords_l0.float() * (GIGAPATH_TILE_PX / float(sub_l0))
        return model(feats[None], xy[None])[0][0]

    return fn


def _virchow2_model():
    """EAGLE ``load_virchow2_model`` (main_feature_extraction.py L54-85) = Virchow2 model card, revision pinned."""
    import timm
    import torch
    from timm.data import create_transform, resolve_data_config

    rev = REFERENCES["virchow2"]["weights_revision"]
    model = timm.create_model(f"hf-hub:paige-ai/Virchow2@{rev}", pretrained=True,
                              mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU)
    transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    return model, transform, 224


def _uni_model():
    """ABMILX ``get_encoder('uni_v1')`` + ``get_eval_transforms`` (= UNI model card) on the pinned local weights."""
    import timm
    import torch
    from huggingface_hub import hf_hub_download
    from torchvision import transforms

    model = timm.create_model("vit_large_patch16_224", init_values=1e-5, num_classes=0, dynamic_img_size=True)
    ckpt = hf_hub_download(UNI_HF, "pytorch_model.bin", revision=REFERENCES["uni"]["weights_revision"])
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
    transform = transforms.Compose([transforms.Resize(224), transforms.ToTensor(),
                                    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])
    return model, transform, UNI_TILE_PX


def load_tile_encoder(method: str, *, device: Any, hf_token: str | None = None):
    """Frozen Virchow2 / GigaPath-Flash / UNI tile encoder in the repo's HookedViTTileTeacherAdapter (gated HF; no bypass)."""
    from .model_adapters import HookedViTTileTeacherAdapter

    if method not in REFERENCES:
        raise ValueError(f"no tile encoder for {method!r} (only {sorted(REFERENCES)})")
    if hf_token:
        import os
        os.environ.setdefault("HF_TOKEN", hf_token)
    model, transform, size = {"virchow2": _virchow2_model, "gigapath_flash": _gigapath_flash_model, "uni": _uni_model}[method]()
    hub = {"virchow2": "paige-ai/Virchow2", "gigapath_flash": GIGAPATH_FLASH_HF, "uni": UNI_HF}[method]
    revision = f"hf:{hub}@" + REFERENCES[method]["weights_revision"][:12]
    return HookedViTTileTeacherAdapter(model, name=method, revision=revision, device=device,
                                       transform=transform, input_size=size)


def tile_embed_fn(adapter) -> Callable:
    """Plain forward: images -> [B, D] (class token)."""
    model = adapter.model

    def fn(images):
        out = model(images)
        return out[:, 0] if out.ndim == 3 else out

    return fn

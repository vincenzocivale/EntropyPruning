"""Prov-GigaPath slide-encoder teacher with native final-layer CLS attention (WSI-EAF target).

The existing ``ProvGigaPathAdapter`` (``gigapath.py``) is embedding-only and loads through
``create_model("hf_hub:...")``. That loader force-downloads into ``~/.cache/slide_encoder.pth``,
the same filename GigaPath-Flash uses. This adapter loads pinned, HF-cached weights and runs
``src.models.wsi.gigapath_longnet.run_longnet_vit``, so a single forward returns:

* ``slide_embedding`` [1,768]: same readout as ``ProvGigaPathAdapter`` by default (``encoder_out``);
* ``attention/global_to_tiles_mass_share`` [1,H,N]: the canonical WSI-EAF target, the
  dense-equivalent final-layer CLS->tile attention per head (CLS column dropped, not renormalised;
  ``WSIForecasterDataset`` renormalises after the head mean). The key name is kept so
  ``train_wsi_eaf.py`` reads it by default;
* ``attention/global_to_tiles_dilated_effective`` [1,H,N]: what the dilated layer really computes;
* ``auxiliary/hidden_layer_{L:03d}`` [N,768] fp16: layer-L output tile tokens in input order
  (the WSI-EAF source representation, same key convention as TITAN).
"""

from __future__ import annotations

import os
from typing import Any, Sequence

import torch

from .base import WSIModelAdapter, WSIModelOutput

GIGAPATH_HF_REPO = "prov-gigapath/prov-gigapath"
#: Snapshot whose gated files were verified on hal (2026-10-20): config.json, pytorch_model.bin, slide_encoder.pth.
GIGAPATH_HF_REVISION = "64f9e26c15019f2d4f6d9113c6822f88bb16b01b"
GIGAPATH_SLIDE_ARCH = "gigapath_slide_enc12l768d"


def gigapath_hf_file(name: str, revision: str = GIGAPATH_HF_REVISION) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(GIGAPATH_HF_REPO, name, revision=revision)


def load_gigapath_slide_encoder(
    *, path: str | None = None, revision: str = GIGAPATH_HF_REVISION, device: Any = "cpu",
    global_pool: bool = False, dropout: float = 0.0, drop_path_rate: float = 0.0,
):
    """Official ``slide_encoder.create_model`` on a local, pinned ``slide_encoder.pth`` (strict key check).

    Dropout/drop-path default to 0: the encoder is only ever used in eval mode (teacher) or as a frozen
    base under LoRA (student). Both rates are inactive in eval, so the teacher outputs are unchanged.
    """
    from src.models.wsi.gigapath_longnet import check_longnet_contract, install_exact_attention_kernel

    install_exact_attention_kernel()
    from gigapath import slide_encoder as se

    local = path or gigapath_hf_file("slide_encoder.pth", revision)
    if not os.path.exists(local):
        raise FileNotFoundError(local)
    import timm

    model = timm.create_model(GIGAPATH_SLIDE_ARCH, pretrained=False, in_chans=1536, global_pool=global_pool,
                              dropout=dropout, drop_path_rate=drop_path_rate)
    state = torch.load(local, map_location="cpu", weights_only=False)["model"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    # pos_embed is a non-persistent buffer rebuilt at init; anything else missing is an error.
    missing = [k for k in missing if k != "pos_embed"]
    if missing or unexpected:
        raise RuntimeError(f"GigaPath slide checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    check_longnet_contract(model)
    del se
    return model.to(device).eval()


class GigaPathAttentionAdapter(WSIModelAdapter):
    name = "prov-gigapath"
    required_feature_key = "final"
    required_feature_dim = 1536
    native_attention = True

    def __init__(
        self, *, model: Any = None, path: str | None = None, revision: str = GIGAPATH_HF_REVISION,
        hidden_layers: Sequence[int] = (), readout: str = "encoder_out",
    ) -> None:
        self.model = model if model is not None else load_gigapath_slide_encoder(path=path, revision=revision)
        self.required_feature_dim = int(self.model.patch_embed.proj.in_features)  # 1536 for the real checkpoint
        self.revision = revision
        self.hidden_layers = tuple(int(x) for x in hidden_layers)
        self.readout = readout

    def to(self, device: torch.device) -> "GigaPathAttentionAdapter":
        self.model = self.model.to(device)
        return self

    def eval(self) -> "GigaPathAttentionAdapter":
        self.model.eval()
        return self

    def encode(self, features: torch.Tensor, coords: torch.Tensor, patch_size_level0: int) -> WSIModelOutput:
        """features [N,1536]; coords [N,2] level-0; patch_size_level0 = level-0 size of ONE GigaPath tile
        (the 256 px @ 20x sub-tile, i.e. the coords' lattice step), as in ``cache_wsi_teacher.extract_one``."""
        from src.models.wsi.gigapath_longnet import longnet_geometry, run_longnet_vit, to_gigapath_coords

        if features.shape[-1] != self.required_feature_dim:
            raise ValueError(f"Prov-GigaPath expects D={self.required_feature_dim}, got {features.shape[-1]}")
        coords20 = to_gigapath_coords(coords, patch_size_level0)
        with torch.inference_mode():
            run = run_longnet_vit(
                self.model, features.unsqueeze(0), coords20.unsqueeze(0), readout=self.readout,
                hidden_layers=self.hidden_layers, capture_cls_attention=True,
            )
        geometry = longnet_geometry(self.model)
        attention = {
            "global_to_tiles_mass_share": run.cls_attention["dense_equiv"].float(),
            "global_to_tiles_dense_equiv": run.cls_attention["dense_equiv"].float(),
            "global_to_tiles_dilated_effective": run.cls_attention["dilated_effective"].float(),
        }
        auxiliary = {f"hidden_layer_{layer:03d}": hidden[0].to(torch.float16) for layer, hidden in run.hidden.items()}
        return WSIModelOutput(
            slide_embedding=run.embedding,
            attention=attention,
            auxiliary=auxiliary,
            metadata={
                "attention_is_native": True,
                "attention_source": "gigapath_longnet_final_layer_cls_query",
                "attention_target_definition": (
                    "global_to_tiles_mass_share == dense_equiv: softmax over all tokens of the final layer's CLS q.k "
                    "logits per head; dilated_effective: exact LSE-merged dilated attention (see gigapath_longnet.py)"
                ),
                "attention_layers": 1,
                "attention_tokens": int(features.shape[0]) + 1,
                "segment_lengths": list(geometry.segment_lengths),
                "dilated_ratios": list(geometry.dilated_ratios),
                "slide_readout": self.readout,
                "gigapath_revision": self.revision,
                "gigapath_tile_px_level0": int(patch_size_level0),
            },
        )


class GigaPathEAFAdapter(WSIModelAdapter):
    """EE arm: Tile-EAF-pruned tile embeddings -> WSI-EAF pruned + LoRA GigaPath (``PrunedLoRAGigaPathSlideEncoder``).

    Loads a ``distill_wsi_gigapath.py`` checkpoint (``model`` = LoRA state, ``args`` = its CLI, including
    ``forecaster_checkpoint``, ``keep_ratio`` and ``lora_*``). Writes the slide embedding plus the kept input rows
    (``auxiliary/kept_index``) for the spatial audit.
    """

    name = "prov-gigapath-eaf"
    required_feature_key = "final"
    native_attention = False

    def __init__(self, *, checkpoint: str, model: Any = None, forecaster: Any = None, path: str | None = None,
                 revision: str = GIGAPATH_HF_REVISION) -> None:
        from src.models.wsi.dense_forecaster import WSIDenseForecaster, WSIDenseForecasterALiBi
        from src.models.wsi.pruned_gigapath import PrunedLoRAGigaPathSlideEncoder

        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        args = payload["args"]
        if forecaster is None:
            fpayload = torch.load(args["forecaster_checkpoint"], map_location="cpu", weights_only=False)
            fargs = fpayload["args"]
            embed_dim = int(fpayload["model"]["input_proj.weight"].shape[1])
            cls = WSIDenseForecasterALiBi if fargs.get("architecture") == "dense_alibi" else WSIDenseForecaster
            forecaster = cls(embed_dim=embed_dim, hidden=fargs["hidden"], n_heads=fargs["n_heads"],
                             n_layers=fargs["n_layers"], dropout=0.0)
            forecaster.load_state_dict(fpayload["model"])
            prune_layer = int(fargs["titan_hidden_layer"])
        else:
            prune_layer = int(args["prune_layer"])
        model = model if model is not None else load_gigapath_slide_encoder(path=path, revision=revision)
        self.student = PrunedLoRAGigaPathSlideEncoder(
            model, forecaster, prune_layer=prune_layer, keep_ratio=float(args["keep_ratio"]),
            tile_px_level0=args.get("gigapath_tile_px_level0"), readout=args.get("gigapath_readout", "encoder_out"),
            lora_r=int(args["lora_r"]), lora_alpha=int(args["lora_alpha"]), lora_dropout=float(args["lora_dropout"]),
        )
        self.student.load_trainable_state_dict(payload["model"])
        self.student.eval()
        self.required_feature_dim = int(model.patch_embed.proj.in_features)
        self.checkpoint = str(checkpoint)

    def to(self, device: torch.device) -> "GigaPathEAFAdapter":
        self.student = self.student.to(device)
        return self

    def eval(self) -> "GigaPathEAFAdapter":
        self.student.eval()
        return self

    def encode(self, features: torch.Tensor, coords: torch.Tensor, patch_size_level0: int) -> WSIModelOutput:
        self.student.tile_px_level0 = int(patch_size_level0)
        embedding, kept = self.student.encode_with_selection(features, coords)
        return WSIModelOutput(
            slide_embedding=embedding.unsqueeze(0), auxiliary={"kept_index": kept.to(torch.int64)},
            metadata={"wsi_eaf_checkpoint": self.checkpoint, "prune_layer": self.student.prune_layer,
                      "keep_ratio": self.student.keep_ratio, "slide_readout": self.student.readout},
        )

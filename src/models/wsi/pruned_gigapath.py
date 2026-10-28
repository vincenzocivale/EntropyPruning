"""LoRA-adapted, forecaster-pruned Prov-GigaPath slide encoder (WSI-EAF, second slide FM).

GigaPath counterpart of ``src/models/wsi/pruned_titan.py::PrunedLoRATitanEncoder``:

* layers ``0..prune_layer`` run on ALL tile tokens;
* a frozen WSI-EAF forecaster scores the tile tokens of layer ``prune_layer``'s output
  (the same tensor cached as ``auxiliary/hidden_layer_{prune_layer:03d}`` by
  ``scripts/features/cache_wsi_teacher_gigapath.py``) and the top ``keep_ratio`` tiles
  are kept (CLS always kept), re-sorted to their input order;
* the remaining layers run on the kept tokens only, with LoRA adapters.

Differences from TITAN that matter here (see ``docs/gigapath_chain.md``):

* GigaPath keeps tiles in INPUT order (no grid scatter), so kept indices are input rows.
* Positions enter once, as an additive 2D sin-cos embedding at the input. Nothing
  positional has to be re-sliced after pruning (TITAN must re-slice its ALiBi bias).
* Attention is dilated, and the dilation pattern depends on sequence position. Pruning
  keeps the pretrained segment lengths and dilation ratios unchanged. With far fewer tokens,
  each segment covers more of the slide, and once fewer than 1024 tokens remain the
  segment-0 branch is dense.

LoRA targets ``q_proj/k_proj/v_proj/out_proj/fc1/fc2``, the LongNet names of the same
``qkv/proj/fc1/fc2`` convention used by ``distill_wsi_titan.py``. These names occur only
inside ``encoder.layers``, so ``patch_embed`` and the final norms stay frozen. The base
encoder's own Dropout/DropPath (``LongNetViT`` defaults 0.25 / 0.1) stay in eval mode
during training. The teacher cache is computed in eval mode, and TITAN has no active
dropout either.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from peft import LoraConfig
from peft.tuners.lora import LoraModel

from src.models.wsi.alibi import _infer_tile_pitch
from src.models.wsi.dense_forecaster import WSIDenseForecasterALiBi
from src.models.wsi.gigapath_longnet import LongNetRun, run_longnet_vit, to_gigapath_coords

GIGAPATH_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]


def gigapath_coords_from_level0(coords: torch.Tensor, tile_px_level0: int | None) -> torch.Tensor:
    """Level-0 coords [N,2] -> GigaPath 20x-pixel coords. ``None`` = per-slide lattice step (min positive gap)."""
    xy = coords[..., :2].float()
    step = float(tile_px_level0) if tile_px_level0 is not None else _infer_tile_pitch(xy.reshape(-1, 2))
    return to_gigapath_coords(xy, step)


class PrunedLoRAGigaPathSlideEncoder(nn.Module):
    """LoRA GigaPath LongNet with forecaster-guided tile pruning after ``prune_layer``.

    ``forward(tile_embeddings [N,1536], coords [N,>=2] level-0) -> [768]``, the same un-batched
    convention as ``PrunedLoRATitanEncoder``, so ``distill_wsi_titan._run_epoch`` drives it unchanged.
    """

    def __init__(
        self,
        slide_model: nn.Module,
        forecaster: nn.Module,
        *,
        prune_layer: int,
        keep_ratio: float,
        tile_px_level0: int | None = None,
        readout: str = "encoder_out",
        preserve_order: bool = True,
        lora_r: int = 8,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if not 0.0 < keep_ratio <= 1.0:
            raise ValueError("keep_ratio must be in (0, 1]")
        n_layers = len(slide_model.encoder.layers)
        if not 0 <= prune_layer < n_layers - 1:
            raise ValueError(f"prune_layer={prune_layer} must leave at least one of {n_layers} layers after it")
        self.prune_layer = prune_layer
        self.keep_ratio = keep_ratio
        self.tile_px_level0 = tile_px_level0
        self.readout = readout
        self.preserve_order = preserve_order
        config = LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, target_modules=list(GIGAPATH_LORA_TARGETS),
            lora_dropout=lora_dropout, bias="none",
        )
        self.gigapath = LoraModel(slide_model, config, adapter_name="default")
        self.forecaster = forecaster
        self.forecaster.eval()
        for parameter in self.forecaster.parameters():
            parameter.requires_grad_(False)
        self.forecaster_needs_coords = isinstance(forecaster, WSIDenseForecasterALiBi)

    @property
    def raw_model(self) -> nn.Module:
        return self.gigapath.model

    def train(self, mode: bool = True) -> "PrunedLoRAGigaPathSlideEncoder":
        super().train(mode)
        self.forecaster.eval()
        for name, module in self.raw_model.named_modules():
            if "lora_" in name:
                continue
            if isinstance(module, nn.Dropout) or type(module).__name__ == "DropPath":
                module.eval()
        return self

    def _scorer(self, tiles: torch.Tensor, coords20: torch.Tensor) -> torch.Tensor:
        if self.forecaster_needs_coords:
            return self.forecaster(tiles, coords20)
        return self.forecaster(tiles)

    def _run(self, tile_embeddings: torch.Tensor, coords: torch.Tensor, *, prune: bool) -> LongNetRun:
        feats = tile_embeddings if tile_embeddings.ndim == 3 else tile_embeddings.unsqueeze(0)
        xy = coords if coords.ndim == 3 else coords.unsqueeze(0)
        coords20 = gigapath_coords_from_level0(xy, self.tile_px_level0)
        return run_longnet_vit(
            self.raw_model, feats, coords20, readout=self.readout,
            prune_layer=self.prune_layer if prune else None,
            keep_ratio=self.keep_ratio if prune else None,
            scorer=self._scorer if prune else None,
            preserve_order=self.preserve_order,
        )

    def forward(self, tile_embeddings: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        return self._run(tile_embeddings, coords, prune=True).embedding.reshape(-1)

    @torch.inference_mode()
    def encode_with_selection(self, tile_embeddings: torch.Tensor, coords: torch.Tensor):
        """(embedding [768], kept input-row indices [K]) -- GigaPath keeps input order, no remapping needed."""
        if self.training:
            raise RuntimeError("Selection export requires model.eval()")
        run = self._run(tile_embeddings, coords, prune=True)
        return run.embedding.reshape(-1), run.kept_index[0]

    @torch.no_grad()
    def full_teacher_embedding(self, tile_embeddings: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Frozen, unpruned GigaPath (LoRA disabled) on the same inputs, for sanity checks only.

        The distillation target comes from the cached full-tile + full-slide teacher instead."""
        was_training = self.training
        self.eval()
        self.gigapath.disable_adapter_layers()
        try:
            return self._run(tile_embeddings, coords, prune=False).embedding.reshape(-1)
        finally:
            self.gigapath.enable_adapter_layers()
            self.train(was_training)

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {name: p.detach().cpu().clone() for name, p in self.named_parameters() if p.requires_grad}

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        parameters = dict(self.named_parameters())
        unknown = sorted(set(state) - set(parameters))
        if unknown:
            raise KeyError(f"Unknown trainable keys: {unknown[:5]}")
        missing = sorted(n for n, p in parameters.items() if p.requires_grad and n not in state)
        if missing:
            raise KeyError(f"Missing trainable keys: {missing[:5]}")
        with torch.no_grad():
            for name, value in state.items():
                parameter = parameters[name]
                if tuple(parameter.shape) != tuple(value.shape):
                    raise ValueError(f"Shape mismatch for {name}: {tuple(value.shape)} != {tuple(parameter.shape)}")
                parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))

"""Single-pass FULL + PRUNED tile caches: one pixel read, two forwards, one resident backbone.

Downstream evaluation needs two tile caches per cohort, and both are read-bound on this machine:

* FF arm: the frozen full encoder. Same bytes and same ``cache_id`` as ``eaf.py cache tile --encoder <name>``,
  so the result is interchangeable with a separately built cache.
* EE arm: the Tile-EAF pruned + LoRA encoder. Same bytes and same ``cache_id`` as
  ``eaf.py cache tile --pruned-adapter-ckpt <ckpt>`` (placeholder ``final_attention``, see
  ``PrunedLoRATileTeacherAdapter``).

Building them separately reads every WSI region twice. ``DualTileTeacher`` keeps ONE backbone on the GPU,
the one already wrapped by ``PrunedLoRAEncoder`` (LoRA injected in place):

* full arm: LoRA adapters disabled and no pruning hook. That is exactly the frozen encoder, and the final-layer
  CLS target comes from the standard ``HookedViTTileTeacherAdapter`` pre-hook;
* pruned arm: ``PrunedLoRAEncoder.forward`` (adapters on, forecaster pruning).

``cache_slide_dual`` writes both caches through two atomic ``TileCacheWriter``s. Resume is per arm: a valid
existing cache is kept and only the missing arm is computed. It is a plain per-slide loop: the multi-slide
chunked loader of ``tile_cache_pipeline.cache_many_slides`` is not replicated.
"""

from __future__ import annotations

import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .cache_contracts import TileCacheSpec
from .cache_io import TileCacheWriter, tile_cache_status
from .model_adapters import HookedViTTileTeacherAdapter, TileTeacherFinalOutput
from .patch_dataset import OpenSlideCoordinateDataset
from .tile_cache_pipeline import THUNDER_REVISION, TileCacheItem, _resume_path, cache_path_for


class DualTileTeacher:
    """Full (frozen) and pruned (LoRA + EAF) tile outputs from one backbone, for the same image batch."""

    def __init__(
        self,
        pruned_encoder: Any,
        *,
        n_patches: int,
        transform: Any,
        input_size: int | None,
        full_name: str,
        full_revision: str = THUNDER_REVISION,
        pruned_name: str | None = None,
        pruned_revision: str = "pruned:unknown",
    ) -> None:
        self.encoder = pruned_encoder.eval()
        self.n_patches = int(n_patches)
        self.transform = transform
        self.input_size = input_size
        self.full = HookedViTTileTeacherAdapter(
            pruned_encoder.raw_backbone, name=full_name, revision=full_revision,
            forward_fn=lambda images: pruned_encoder.backbone(images), transform=transform, input_size=input_size,
            num_prefix_tokens=pruned_encoder.adapter.num_prefix_tokens,
        )
        self.full_name, self.full_revision = full_name, full_revision
        self.pruned_name, self.pruned_revision = pruned_name or full_name, pruned_revision

    @classmethod
    def from_pruned_adapter(cls, adapter: Any, *, full_revision: str = THUNDER_REVISION) -> "DualTileTeacher":
        """Wrap an existing ``PrunedLoRATileTeacherAdapter`` (same checkpoint resolution as ``eaf.py cache tile``)."""
        return cls(adapter.pruned_encoder, n_patches=adapter.n_patches, transform=adapter.transform,
                   input_size=adapter.input_size, full_name=adapter.name, full_revision=full_revision,
                   pruned_name=adapter.name, pruned_revision=adapter.revision)

    def to(self, device: Any) -> "DualTileTeacher":
        self.encoder = self.encoder.to(device)
        return self

    def extract_full(self, images: torch.Tensor) -> TileTeacherFinalOutput:
        backbone = self.encoder.backbone
        backbone.disable_adapter_layers()
        try:
            return self.full.extract_final(images)
        finally:
            backbone.enable_adapter_layers()

    def extract_pruned(self, images: torch.Tensor) -> TileTeacherFinalOutput:
        with torch.inference_mode():
            embeddings = self.encoder(images)
        batch = int(images.shape[0])
        return TileTeacherFinalOutput(
            final_attention=torch.full((batch, self.n_patches), 1.0 / self.n_patches, dtype=torch.float16),
            tile_embeddings=embeddings.detach().to("cpu", dtype=torch.float16),
        )

    def specs(self, **geometry: Any) -> tuple[TileCacheSpec, TileCacheSpec]:
        """(full_spec, pruned_spec) with the same identity fields ``eaf.py cache tile`` would record."""
        return (TileCacheSpec(tile_encoder=self.full_name, model_revision=self.full_revision, **geometry),
                TileCacheSpec(tile_encoder=self.pruned_name, model_revision=self.pruned_revision, **geometry))


@dataclass(frozen=True)
class DualCacheConfig:
    full_dir: Path
    pruned_dir: Path
    batch_size: int = 64
    num_workers: int = 8
    prefetch_factor: int = 2
    device: str = "cuda"
    compression: str | None = "lzf"
    overwrite: bool = False
    openslide_cache_bytes: int = 0
    amp_dtype: torch.dtype = torch.float16  # same autocast as tile_cache_pipeline.cache_one_slide


def cache_slide_dual(item: TileCacheItem, *, dual: DualTileTeacher, full_spec: TileCacheSpec,
                     pruned_spec: TileCacheSpec, config: DualCacheConfig) -> dict[str, Any]:
    arms = {"full": (config.full_dir, full_spec, dual.extract_full),
            "pruned": (config.pruned_dir, pruned_spec, dual.extract_pruned)}
    todo = {}
    row: dict[str, Any] = {"slide_id": item.slide_id}
    for arm, (out_dir, spec, fn) in arms.items():
        existing = _resume_path(out_dir, item.slide_id)
        if not config.overwrite and tile_cache_status(existing, coords_path=item.coords_path, spec=spec)["ok"]:
            row[f"{arm}_status"] = "skipped_valid"
            row[f"{arm}_path"] = str(existing)
        else:
            todo[arm] = (cache_path_for(out_dir, item.slide_id), spec, fn)
    if not todo:
        return row
    device = torch.device(config.device)
    dataset = OpenSlideCoordinateDataset(item.wsi_path, item.coords_path, dual.transform, output_size=dual.input_size,
                                         openslide_cache_bytes=config.openslide_cache_bytes)
    if len(dataset) == 0:
        raise RuntimeError(f"{item.slide_id}: coords registry has zero tiles: {item.coords_path}")
    kwargs: dict[str, Any] = dict(dataset=dataset, batch_size=config.batch_size, shuffle=False,
                                  num_workers=config.num_workers, pin_memory=device.type == "cuda")
    if config.num_workers > 0:
        kwargs["prefetch_factor"] = config.prefetch_factor
    started = time.perf_counter()
    with ExitStack() as stack:  # every writer is atomic; ExitStack closes all of them on any exception
        writers = {arm: stack.enter_context(TileCacheWriter(path, spec, slide_id=item.slide_id, case_id=item.case_id,
                                                            compression=config.compression, expected_n=len(dataset)))
                   for arm, (path, spec, _) in todo.items()}
        for images, coords in tqdm(DataLoader(**kwargs), desc=item.slide_id, leave=False):
            images = images.to(device, non_blocking=True)
            for arm, (_, _, fn) in todo.items():
                with torch.autocast(device_type=device.type, dtype=config.amp_dtype, enabled=device.type == "cuda"):
                    out = fn(images)
                writers[arm].append(coords=coords.numpy(), final_attention=out.final_attention.numpy(),
                                    tile_embeddings=out.tile_embeddings.numpy())
    for arm, (path, spec, _) in todo.items():
        status = tile_cache_status(path, coords_path=item.coords_path, spec=spec)
        if not status["ok"]:
            raise RuntimeError(f"{item.slide_id}: {arm} cache failed post-write integrity check: {status['reason']}")
        row[f"{arm}_status"] = "built"
        row[f"{arm}_path"] = str(path)
    row["n_tiles"] = len(dataset)
    row["elapsed_seconds"] = time.perf_counter() - started
    row["tiles_per_second"] = len(dataset) / max(row["elapsed_seconds"], 1e-9)
    return row


def cache_many_slides_dual(items: Iterable[TileCacheItem], **kwargs: Any) -> list[dict[str, Any]]:
    rows = []
    for item in items:
        try:
            rows.append(cache_slide_dual(item, **kwargs))
        except Exception as exc:  # noqa: BLE001 - record and continue, like the single-arm pipeline
            rows.append({"slide_id": item.slide_id, "status": "error", "error": repr(exc)})
    return rows

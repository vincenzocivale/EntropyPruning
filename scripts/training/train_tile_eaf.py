#!/usr/bin/env python
"""Train tile-level EAF directly from WSI pixels without feature caches."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
import wandb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from thunder.models.pretrained_models import get_model_from_name
from src.data.wsi_tile_stream import build_online_tile_loaders, load_wsi_manifest
from src.wsi_pipeline.cache_index import read_tile_cache_index
from src.wsi_pipeline.cache_io import validate_cache
from src.wsi_pipeline.compact_cache_dataset import build_compact_cache_tile_loaders
from src.models import AttentionForecaster, ThunderBackboneAdapter
from src.models.online_tile_eaf import OnlineAttentionTeacher, load_checkpoint_flexibly
from src.training.tile_eaf_profile import build_tile_eaf_profile
from src.wsi_pipeline.experiment_results import publish_run_summary
from src.wsi_pipeline.experiment_registry import add_experiment_arguments, prepare_experiment_run
from src.utils import default_checkpoint_root, set_seed, tile_encoder_dir_name


def _autocast(device: torch.device, amp_dtype: str):
    enabled = device.type == "cuda"
    dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled)


def _spearman(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_rank = prediction.argsort(-1).argsort(-1).float()
    target_rank = target.argsort(-1).argsort(-1).float()
    pred_rank -= pred_rank.mean(-1, keepdim=True)
    target_rank -= target_rank.mean(-1, keepdim=True)
    denominator = torch.sqrt(
        pred_rank.square().sum(-1) * target_rank.square().sum(-1)
    ).clamp_min(1e-8)
    return (pred_rank * target_rank).sum(-1) / denominator


def _topk_recall(prediction: torch.Tensor, target: torch.Tensor, ratio: float) -> torch.Tensor:
    count = max(1, int(round(prediction.shape[-1] * ratio)))
    pred_indices = prediction.topk(count, dim=-1).indices
    target_indices = target.topk(count, dim=-1).indices
    pred_mask = torch.zeros_like(prediction, dtype=torch.bool)
    pred_mask.scatter_(1, pred_indices, True)
    return pred_mask.gather(1, target_indices).float().mean(dim=-1)


def _rank_alignment_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target_score = target.clamp_min(1e-8).log()
    logits_centered = logits - logits.mean(dim=-1, keepdim=True)
    target_centered = target_score - target_score.mean(dim=-1, keepdim=True)
    return 1.0 - F.cosine_similarity(logits_centered, target_centered, dim=-1).mean()


def _run_epoch(
    *,
    forecaster: AttentionForecaster,
    teacher: OnlineAttentionTeacher,
    loader,
    optimizer,
    scaler,
    device: torch.device,
    amp_dtype: str,
    kl_weight: float,
    rank_loss_weight: float,
    keep_ratio_metric: float,
    grad_accum: int,
    train: bool,
    log_every: int,
    global_step: int,
    use_wandb: bool,
    cached_targets: bool,
    train_ranking_every: int = 0,
    profile: bool = False,
    skip_batches: int = 0,
    on_step: Callable[[int, int], None] | None = None,
) -> tuple[dict[str, float], int]:
    forecaster.train(train)
    total = 0
    ranking_total = 0
    sums = {
        key: torch.zeros((), device=device)
        for key in ("loss", "kl", "rank", "rho", "topk_recall")
    }
    phase_seconds = {"data_wait": 0.0, "teacher": 0.0, "forecaster": 0.0, "backward": 0.0, "metrics": 0.0}
    start = time.perf_counter()
    if train:
        optimizer.zero_grad(set_to_none=True)

    # Note: `enumerate(iterator)` below still pulls every item from `loader`
    # (all len(loader) of them) even when the first `skip_batches` are
    # skipped via `continue` -- tqdm's own counter therefore already runs
    # 0..len(loader) correctly on its own. Passing `initial=skip_batches`
    # here would double-count (tqdm adds its per-pull increments on top of
    # that initial offset instead of replacing them), overshooting the true
    # total and breaking the percentage display once n > total.
    iterator = tqdm(loader, leave=False, desc="train" if train else "val")
    data_ready = time.perf_counter()
    for batch_index, (images, batch_target) in enumerate(iterator):
        phase_seconds["data_wait"] += time.perf_counter() - data_ready
        # Fast-forward through an epoch resumed mid-way: the custom
        # WSIBalancedBatchSampler is deterministic given set_epoch(), so
        # re-iterating from batch 0 and skipping already-completed batches
        # (rather than trying to seek the sampler/DataLoader workers
        # directly) reproduces the same batch order. This still pays the
        # data-loading cost for skipped batches but skips all forward/
        # backward/optimizer compute for them.
        if train and batch_index < skip_batches:
            data_ready = time.perf_counter()
            continue
        images = images.to(device, non_blocking=True)
        if profile:
            torch.cuda.synchronize(device)
        phase_start = time.perf_counter()
        with torch.no_grad(), _autocast(device, amp_dtype):
            if cached_targets:
                source_tokens = teacher.extract_early(images)
                target_attention = batch_target.to(device, non_blocking=True)
            else:
                source_tokens, target_attention = teacher.extract(images)
        if profile:
            torch.cuda.synchronize(device)
        phase_seconds["teacher"] += time.perf_counter() - phase_start
        phase_start = time.perf_counter()
        with torch.set_grad_enabled(train), _autocast(device, amp_dtype):
            logits = forecaster(source_tokens)
            kl = F.kl_div(
                logits.log_softmax(dim=-1),
                target_attention,
                reduction="batchmean",
            )
            rank_loss = _rank_alignment_loss(logits, target_attention)
            loss = kl_weight * kl + rank_loss_weight * rank_loss
        if profile:
            torch.cuda.synchronize(device)
        phase_seconds["forecaster"] += time.perf_counter() - phase_start

        if train:
            phase_start = time.perf_counter()
            scaled_loss = loss / grad_accum
            scaler.scale(scaled_loss).backward()
            should_step = (batch_index + 1) % grad_accum == 0 or batch_index + 1 == len(loader)
            if should_step:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(forecaster.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if on_step is not None:
                    on_step(batch_index, global_step)
                if use_wandb and global_step % log_every == 0:
                    elapsed = max(time.perf_counter() - start, 1e-6)
                    wandb.log(
                        {
                            "step/loss": float(loss.detach()),
                            "step/kl": float(kl.detach()),
                            "step/rank": float(rank_loss.detach()),
                            "step/grad_norm": float(grad_norm),
                            "step/tiles_per_second": total / elapsed,
                            "trainer/global_step": global_step,
                        },
                        step=global_step,
                    )
            if profile:
                torch.cuda.synchronize(device)
            phase_seconds["backward"] += time.perf_counter() - phase_start

        batch_size = images.shape[0]
        measure_ranking = not train or (
            train_ranking_every > 0 and batch_index % train_ranking_every == 0
        )
        phase_start = time.perf_counter()
        if measure_ranking:
            with torch.no_grad():
                rho = _spearman(logits.float(), target_attention.float()).mean()
                recall = _topk_recall(
                    logits.float(), target_attention.float(), keep_ratio_metric
                ).mean()
            sums["rho"] += rho.detach() * batch_size
            sums["topk_recall"] += recall.detach() * batch_size
            ranking_total += batch_size
        if profile:
            torch.cuda.synchronize(device)
        phase_seconds["metrics"] += time.perf_counter() - phase_start
        total += batch_size
        sums["loss"] += loss.detach() * batch_size
        sums["kl"] += kl.detach() * batch_size
        sums["rank"] += rank_loss.detach() * batch_size
        data_ready = time.perf_counter()

    elapsed = max(time.perf_counter() - start, 1e-6)
    metrics = {
        key: float(value / max(total, 1)) for key, value in sums.items()
    }
    metrics["rho"] = float(sums["rho"] / max(ranking_total, 1))
    metrics["topk_recall"] = float(
        sums["topk_recall"] / max(ranking_total, 1)
    )
    metrics["ranking_tiles"] = float(ranking_total)
    metrics["tiles"] = float(total)
    metrics["tiles_per_second"] = total / elapsed
    metrics["elapsed_seconds"] = elapsed
    metrics["phase_seconds"] = phase_seconds
    return metrics, global_step


def _checkpoint_payload(model: AttentionForecaster, args: argparse.Namespace, adapter) -> dict[str, Any]:
    return {
        "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "config": vars(args),
        "encoder": {
            "embed_dim": adapter.embed_dim,
            "n_blocks": adapter.n_blocks,
            "n_patches": adapter.n_patches,
            "num_prefix_tokens": adapter.num_prefix_tokens,
        },
    }


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    """Write via a temp file + rename so a kill mid-save can't corrupt the checkpoint."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def _to_cpu_clone(value: Any) -> Any:
    """Recursively detach+clone tensors to CPU so a background thread can
    serialize them to disk without racing the training thread's in-place
    updates (optimizer step, autograd) on the live GPU tensors."""
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {key: _to_cpu_clone(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        cloned = [_to_cpu_clone(item) for item in value]
        return type(value)(cloned) if isinstance(value, tuple) else cloned
    return value


class _AsyncCheckpointWriter:
    """Serializes checkpoint writes onto a single background thread.

    The (fast) GPU->CPU tensor copy still happens synchronously on the
    training thread -- avoiding a race with the next optimizer step -- but
    the (slow, disk-I/O-bound) `torch.save` + atomic rename is handed off,
    so a mid-epoch checkpoint no longer stalls the training loop while the
    shared filesystem is busy.
    """

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._pending: Any = None

    def save(self, payload: dict[str, Any], path: Path) -> None:
        cpu_payload = _to_cpu_clone(payload)
        if self._pending is not None:
            # Bound the queue to one in-flight write: block briefly here only
            # if the previous save (e.g. from the last checkpoint interval)
            # hasn't finished yet, rather than piling up writes.
            self._pending.result()
        self._pending = self._executor.submit(_atomic_torch_save, cpu_payload, path)

    def flush(self) -> None:
        if self._pending is not None:
            self._pending.result()
            self._pending = None

    def close(self) -> None:
        self.flush()
        self._executor.shutdown(wait=True)


def _rng_state_payload() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: dict[str, Any]) -> None:
    # Best-effort only: main-process RNG state is restored exactly, but the
    # DataLoader's per-tile augmentation (random flips/rotations in
    # WSITileDataset) runs in forked worker processes that PyTorch never
    # deterministically reseeds from this state either way -- that's a
    # pre-existing property of the pipeline, not something resume changes.
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch") is not None:
        # torch.{get,set}_rng_state always deal in CPU ByteTensors, but the
        # checkpoint may have been loaded with map_location=cuda (to place
        # the model/optimizer tensors on-device), which also silently moves
        # this state tensor to CUDA -- set_rng_state then rejects it. Force
        # it back to CPU regardless of how the checkpoint was loaded.
        torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in state["cuda"]])


def _resume_checkpoint_payload(
    *,
    forecaster: AttentionForecaster,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    args: argparse.Namespace,
    adapter,
    resume_epoch: int,
    resume_skip_batches: int,
    global_step: int,
    best_val: float,
    epochs_without_improvement: int,
    history: list[dict[str, Any]],
    wandb_run_id: str | None,
) -> dict[str, Any]:
    return {
        "format": "tile_eaf_resume_v1",
        "model": forecaster.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "config": vars(args),
        "encoder": {
            "embed_dim": adapter.embed_dim,
            "n_blocks": adapter.n_blocks,
            "n_patches": adapter.n_patches,
            "num_prefix_tokens": adapter.num_prefix_tokens,
        },
        # Where the *next* run should pick up: either mid-epoch (same
        # `resume_epoch`, skip the first `resume_skip_batches` train
        # batches) or at a clean epoch boundary (`resume_skip_batches=0`).
        "resume_epoch": resume_epoch,
        "resume_skip_batches": resume_skip_batches,
        "global_step": global_step,
        "best_val": best_val,
        "epochs_without_improvement": epochs_without_improvement,
        "history": history,
        "wandb_run_id": wandb_run_id,
        "rng_state": _rng_state_payload(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Task-agnostic tile EAF training from WSI tiles sampled on the fly"
    )
    add_experiment_arguments(parser)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--teacher-checkpoint", default=None)
    parser.add_argument(
        "--target-cache-index",
        default=None,
        help="Validated index from `eaf.py cache index-tile`; enables compact-cache training",
    )
    parser.add_argument("--source-layer", type=int, default=2)
    parser.add_argument("--target-layer", type=int, default=None)
    parser.add_argument(
        "--target-mode", choices=("head_mean", "head_mean_patchnorm"), default="head_mean",
        help="Final-layer CLS-attention target: head mean (frozen recipe) or per-head patch-renormalised mean",
    )
    parser.add_argument("--target-heads", type=int, nargs="*", default=None,
                        help="Optional head subset for the target (default: all heads)")
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--split-column", default="split")
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--slide-group", nargs="+", default=["diagnostic"])
    parser.add_argument(
        "--exclude-cohort", nargs="*", default=["HISTAI-mixed", "HISTAI-skin-b2"],
        help=(
            "HISTAI subsets to exclude (default: the two largest/slowest-to-download "
            "subsets, HISTAI-mixed and HISTAI-skin-b2 -- pass --exclude-cohort with no "
            "values to include everything)"
        ),
    )
    parser.add_argument("--default-patch-size", type=int, default=512)
    parser.add_argument(
        "--tile-size-at-target-mag", type=int, default=None,
        help=(
            "Optional encoder-specific physical crop size at the TRIDENT target "
            "magnification; smaller crops are jittered inside each coordinate window"
        ),
    )

    parser.add_argument("--batch-size", type=int, default=128)
    # 16, not 4: with this batch size, --slides-per-batch must scale up too or
    # tiles_per_slide_per_batch shrinks enough that rounds_per_group collides with
    # --num-workers, forcing near-constant cold WSI-handle reopening (see "Note
    # profile and compare one configuration change at a time; see docs/pipeline.md).
    parser.add_argument("--slides-per-batch", type=int, default=16)
    parser.add_argument(
        "--train-wsis-per-epoch", type=int, default=0,
        help="Exact WSI count per epoch; 0 resolves from --train-wsi-fraction",
    )
    parser.add_argument("--train-wsi-fraction", type=float, default=0.5)
    # 500: unlike Stage-2 pruning distillation, the forecaster keeps improving
    # over many epochs at this scale (all conch_v15_src00..03 sweep runs used it,
    # still gaining at epoch 7+) rather than plateauing early, so it is not
    # shortened the way Stage 2's --tiles-per-wsi was.
    parser.add_argument("--tiles-per-wsi", type=int, default=500)
    parser.add_argument("--val-wsis", type=int, default=128)
    parser.add_argument("--val-tiles-per-wsi", type=int, default=16)
    parser.add_argument("--cohort-balance-power", type=float, default=0.5)
    # 16/20, not 8/4: see the --slide-cache-size note in
    # distill_tile_encoder.py -- same burst-then-stall fix.
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--slide-cache-size", type=int, default=20)
    parser.add_argument(
        "--openslide-cache-mib", type=int, default=512,
        help="Decoded OpenSlide tile-cache capacity per DataLoader worker (0 uses the library default)",
    )

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument(
        "--kl-weight", type=float, default=1.0,
        help="Weight on the KL-divergence term; 0 trains on rank_loss alone",
    )
    parser.add_argument("--rank-loss-weight", type=float, default=0.1)
    parser.add_argument("--keep-ratio-metric", type=float, default=0.1)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--amp-dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--early-stopping-patience", type=int, default=6)
    parser.add_argument("--early-stopping-min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--deterministic", action="store_true",
        help="Disable cuDNN autotuning for stricter reproducibility",
    )

    parser.add_argument(
        "--output-dir", default=None,
        help="Defaults to checkpoints/tile_eaf/<model-name> (tile-encoder-dependent)",
    )
    parser.add_argument(
        "--resume", default=None,
        help=(
            "Path to a `latest_*.pt` resume checkpoint (model+optimizer+scheduler+"
            "scaler+epoch/step position+W&B run id). Continues the same W&B run "
            "if it logged one; the rest of --wandb-* is ignored when resuming."
        ),
    )
    parser.add_argument(
        "--checkpoint-every-steps", type=int, default=200,
        help=(
            "Save a resumable `latest_*.pt` checkpoint every N optimizer steps "
            "within an epoch, in addition to always saving one at each epoch "
            "boundary; 0 disables the mid-epoch checkpoint (epoch boundary only)"
        ),
    )
    parser.add_argument("--wandb-project", default="EAF-Tile-level")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument(
        "--train-ranking-every", type=int, default=0,
        help="Compute train Spearman/top-k every N batches; 0 disables them (validation is always exact)",
    )
    parser.add_argument(
        "--profile-json", default=None,
        help="Write per-phase epoch timings to JSON; enables accurate CUDA synchronization",
    )
    parser.add_argument(
        "--compile", action="store_true",
        help="Compile the forecaster with torch.compile (experimental; benchmark before production use)",
    )
    args = parser.parse_args()

    if (
        args.target_cache_index
        and args.tile_size_at_target_mag is not None
        and args.tile_size_at_target_mag != args.default_patch_size
    ):
        raise ValueError(
            "Compact-cache training must reread the exact cache-time field of view; "
            "omit --tile-size-at-target-mag or set it equal to --default-patch-size"
        )

    set_seed(args.seed)
    if not args.deterministic:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Online WSI EAF training requires a CUDA device")
    if args.amp_dtype == "bf16" and not torch.cuda.is_bf16_supported():
        args.amp_dtype = "fp16"

    backbone, transform, _ = get_model_from_name(args.model_name, str(device))
    backbone = backbone.to(device).eval()
    adapter = ThunderBackboneAdapter(backbone, transform=transform)
    target_layer = args.target_layer if args.target_layer is not None else adapter.n_blocks - 1
    if args.teacher_checkpoint:
        missing, unexpected = load_checkpoint_flexibly(backbone, args.teacher_checkpoint)
        print(f"Teacher checkpoint: missing={len(missing)} unexpected={len(unexpected)}")
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    if args.target_cache_index and (args.target_mode != "head_mean" or args.target_heads):
        raise ValueError("--target-mode/--target-heads change the target; they need the online teacher "
                         "(omit --target-cache-index, whose cached final_attention uses head_mean)")
    teacher = OnlineAttentionTeacher(backbone, adapter, args.source_layer, target_layer,
                                     target_mode=args.target_mode, target_heads=args.target_heads)

    split_records = load_wsi_manifest(
        args.manifest,
        args.data_root,
        split_column=args.split_column,
        val_fraction=args.val_fraction,
        split_seed=args.split_seed,
        include_slide_groups=args.slide_group,
        exclude_cohorts=args.exclude_cohort,
        default_patch_size=args.default_patch_size,
        crop_size_at_target_mag=args.tile_size_at_target_mag,
    )
    if not 0.0 < args.train_wsi_fraction <= 1.0:
        raise ValueError("--train-wsi-fraction must be in (0, 1]")
    available_train_wsis = len(split_records["train"])
    resolved_train_wsis = args.train_wsis_per_epoch
    if resolved_train_wsis <= 0:
        resolved_train_wsis = min(
            available_train_wsis,
            max(512, math.ceil(available_train_wsis * args.train_wsi_fraction)),
        )
    resolved_train_wsis = min(resolved_train_wsis, available_train_wsis)
    if available_train_wsis < args.slides_per_batch:
        raise ValueError(
            "Training split has fewer WSI than --slides-per-batch: "
            f"{available_train_wsis} < {args.slides_per_batch}"
        )
    resolved_train_wsis -= resolved_train_wsis % args.slides_per_batch
    resolved_train_wsis = max(args.slides_per_batch, resolved_train_wsis)
    loader_builder = build_online_tile_loaders
    loader_args: tuple[Any, ...] = (split_records, transform)
    if args.target_cache_index:
        cache_paths = read_tile_cache_index(args.target_cache_index)
        first_cache = next(iter(cache_paths.values()))
        cache_info = validate_cache(first_cache, expected_kind="tile_eaf")
        cache_spec = cache_info["spec"]
        cache_encoder = str(cache_spec.get("tile_encoder", ""))
        compatible_names = {cache_encoder}
        if cache_encoder == "conch_v15":
            compatible_names.add("titan")
        if args.model_name not in compatible_names:
            raise ValueError(
                f"Cache encoder={cache_encoder!r} is incompatible with "
                f"--model-name={args.model_name!r}"
            )
        cache_early_layer = int(cache_spec.get("early_layer", args.source_layer))
        if cache_early_layer != args.source_layer:
            # `TileCacheSpec.cache_id` deliberately excludes `early_layer` (see
            # `cache_contracts.py`): the cached final_attention/tile_embeddings never
            # depend on it, only `extract_early`'s online recompute does. So one cache
            # per encoder already supports every --source-layer experiment; the
            # recorded value is just the layer `eaf.py cache tile` happened to be
            # invoked with, not a constraint on this run.
            print(
                f"[train] Note: cache documents early_layer={cache_early_layer} "
                f"(informational only); training with --source-layer={args.source_layer}"
            )
        attention_shape = cache_info["datasets"]["final_attention"]
        if len(attention_shape) != 2 or int(attention_shape[1]) != adapter.n_patches:
            raise ValueError(
                f"Cache attention geometry {attention_shape} does not match "
                f"encoder n_patches={adapter.n_patches}"
            )
        loader_builder = build_compact_cache_tile_loaders
        loader_args = (split_records, cache_paths, transform)
    train_loader, val_loader, train_sampler, val_sampler = loader_builder(
        *loader_args,
        batch_size=args.batch_size,
        slides_per_batch=args.slides_per_batch,
        train_slides_per_epoch=resolved_train_wsis,
        train_tiles_per_slide=args.tiles_per_wsi,
        val_slides_per_epoch=args.val_wsis,
        val_tiles_per_slide=args.val_tiles_per_wsi,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        slide_cache_size=args.slide_cache_size,
        openslide_cache_bytes=args.openslide_cache_mib * 2**20,
        cohort_balance_power=args.cohort_balance_power,
        seed=args.seed,
        # Reproduce the offline tile-cache pipeline's exact preprocessing
        # (raw coordinate-window crop -> PIL BICUBIC resize to the encoder's
        # real input size -> model transform, whose own Resize step then
        # becomes a same-size no-op). Without this, the raw crop would go
        # straight into `transform`, whose own Resize does the real
        # downsampling with BILINEAR instead -- a measurable pixel mismatch
        # between what `extract_early` sees online and what the cached
        # `final_attention`/`tile_embeddings` were actually computed from.
        resize_to=adapter.input_size,
    )
    print(
        f"WSI split: train={len(split_records['train'])} val={len(split_records['val'])}; "
        f"epoch={len(train_sampler)} batches/{resolved_train_wsis} WSI/"
        f"~{resolved_train_wsis * args.tiles_per_wsi} tiles"
    )

    forecaster = AttentionForecaster(
        embed_dim=adapter.embed_dim,
        hidden=args.hidden,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
    ).to(device)
    training_forecaster = torch.compile(forecaster) if args.compile else forecaster
    optimizer = torch.optim.AdamW(
        forecaster.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=args.amp_dtype == "fp16"
    )

    experiment_run = prepare_experiment_run(args, family="tile_eaf", stage="forecaster")
    run_name = experiment_run.run_name
    output_dir = experiment_run.checkpoint_dir

    # Resume state (overridden below if --resume is given). A fresh run
    # starts at epoch 0 with nothing to skip.
    start_epoch = 0
    skip_batches_first_epoch = 0
    global_step = 0
    best_val = math.inf
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    wandb_resume_id: str | None = None

    if args.resume:
        resume_path = Path(args.resume).expanduser().resolve()
        resume_payload = torch.load(resume_path, map_location=device)
        try:
            forecaster.load_state_dict(resume_payload["model"])
        except RuntimeError as exc:
            raise RuntimeError(
                f"--resume checkpoint {resume_path} is incompatible with the "
                "current model architecture (--hidden/--n-heads/--n-layers/"
                "--source-layer must match the run being resumed)"
            ) from exc
        if resume_payload.get("format") == "tile_eaf_resume_v1":
            # Full-state resume: also restores optimizer/scheduler/scaler
            # momentum and the exact epoch/step/W&B-run position.
            optimizer.load_state_dict(resume_payload["optimizer"])
            scheduler.load_state_dict(resume_payload["scheduler"])
            scaler.load_state_dict(resume_payload["scaler"])
            start_epoch = int(resume_payload["resume_epoch"])
            skip_batches_first_epoch = int(resume_payload["resume_skip_batches"])
            global_step = int(resume_payload["global_step"])
            best_val = float(resume_payload["best_val"])
            epochs_without_improvement = int(resume_payload["epochs_without_improvement"])
            history = resume_payload["history"]
            wandb_resume_id = resume_payload.get("wandb_run_id")
            _restore_rng_state(resume_payload.get("rng_state", {}))
            print(
                f"Resumed from {resume_path}: epoch={start_epoch} "
                f"skip_batches={skip_batches_first_epoch} global_step={global_step} "
                f"best_val={best_val:.5f}"
            )
        else:
            # Legacy/`best_*.pt`-style checkpoint: model weights only, no
            # optimizer/scheduler/step bookkeeping to restore (predates this
            # resume feature, or hyperparameters changed enough -- e.g.
            # --batch-size -- that step/epoch counts wouldn't mean the same
            # thing anyway). Warm-start the model from these weights and
            # start a fresh optimizer/schedule/W&B run from epoch 0.
            print(
                f"Warm-started model weights from legacy checkpoint {resume_path} "
                "(no optimizer/scheduler/step state to resume; training restarts "
                "at epoch 0 with a fresh optimizer and W&B run)"
            )

    use_wandb = args.wandb_mode != "disabled"
    if use_wandb:
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            mode=args.wandb_mode,
            name=run_name,
            job_type="tile_eaf_online",
            id=wandb_resume_id,
            resume="must" if wandb_resume_id else None,
            config={
                **vars(args),
                "target_layer_resolved": target_layer,
                "train_wsi_count": len(split_records["train"]),
                "val_wsi_count": len(split_records["val"]),
                "embed_dim": adapter.embed_dim,
                "n_patches": adapter.n_patches,
                "resolved_train_wsis_per_epoch": resolved_train_wsis,
                "resolved_train_tiles_per_epoch": resolved_train_wsis * args.tiles_per_wsi,
            },
            # Tags are just tile-encoder + source layer -- everything else (target
            # layer, cache mode, hyperparameters, ...) is still in wandb.config.
            tags=[tile_encoder_dir_name(args.model_name), f"src{args.source_layer:02d}"],
        )
    wandb_run_id = wandb.run.id if use_wandb else None

    checkpoint_path = output_dir / "best.pt"
    resume_checkpoint_path = output_dir / "latest.pt"
    async_checkpoint_writer = _AsyncCheckpointWriter()

    def _save_resume_checkpoint(
        *, resume_epoch: int, resume_skip_batches: int, step: int, async_write: bool = False
    ) -> None:
        payload = _resume_checkpoint_payload(
            # Always serialize the original module so --compile checkpoints keep
            # the exact same state-dict keys as uncompiled and legacy runs.
            forecaster=forecaster,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            args=args,
            adapter=adapter,
            resume_epoch=resume_epoch,
            resume_skip_batches=resume_skip_batches,
            global_step=step,
            best_val=best_val,
            epochs_without_improvement=epochs_without_improvement,
            history=history,
            wandb_run_id=wandb_run_id,
        )
        if async_write:
            async_checkpoint_writer.save(payload, resume_checkpoint_path)
        else:
            _atomic_torch_save(payload, resume_checkpoint_path)

    for epoch in range(start_epoch, args.epochs):
        train_sampler.set_epoch(epoch)
        val_sampler.set_epoch(0)
        skip_batches = skip_batches_first_epoch if epoch == start_epoch else 0

        def _on_step(batch_index: int, step: int, _epoch: int = epoch) -> None:
            if args.checkpoint_every_steps > 0 and step % args.checkpoint_every_steps == 0:
                _save_resume_checkpoint(
                    resume_epoch=_epoch,
                    resume_skip_batches=batch_index + 1,
                    step=step,
                    async_write=True,
                )

        train_metrics, global_step = _run_epoch(
            forecaster=training_forecaster,
            teacher=teacher,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            amp_dtype=args.amp_dtype,
            kl_weight=args.kl_weight,
            rank_loss_weight=args.rank_loss_weight,
            keep_ratio_metric=args.keep_ratio_metric,
            grad_accum=args.grad_accum,
            train=True,
            log_every=args.log_every,
            global_step=global_step,
            use_wandb=use_wandb,
            cached_targets=bool(args.target_cache_index),
            train_ranking_every=args.train_ranking_every,
            profile=bool(args.profile_json),
            skip_batches=skip_batches,
            on_step=_on_step,
        )
        val_metrics, global_step = _run_epoch(
            forecaster=training_forecaster,
            teacher=teacher,
            loader=val_loader,
            optimizer=None,
            scaler=scaler,
            device=device,
            amp_dtype=args.amp_dtype,
            kl_weight=args.kl_weight,
            rank_loss_weight=args.rank_loss_weight,
            keep_ratio_metric=args.keep_ratio_metric,
            grad_accum=1,
            train=False,
            log_every=args.log_every,
            global_step=global_step,
            use_wandb=use_wandb,
            cached_targets=bool(args.target_cache_index),
            train_ranking_every=0,
            profile=bool(args.profile_json),
        )
        scheduler.step()
        row = {
            "epoch": epoch + 1,
            "train": train_metrics,
            "val": val_metrics,
            "lr": scheduler.get_last_lr()[0],
            "sampling": train_sampler.last_summary,
        }
        history.append(row)
        improved = val_metrics["kl"] < best_val - args.early_stopping_min_delta
        if improved:
            best_val = val_metrics["kl"]
            epochs_without_improvement = 0
            _atomic_torch_save(_checkpoint_payload(forecaster, args, adapter), checkpoint_path)
        else:
            epochs_without_improvement += 1
        # Wait for any in-flight mid-epoch async save before the synchronous
        # epoch-boundary write below -- both target `resume_checkpoint_path`,
        # so they must not race on the same tmp file.
        async_checkpoint_writer.flush()
        # Clean epoch-boundary resume point, saved after best_val/
        # epochs_without_improvement are updated so a resume right after a
        # crash here doesn't redo this epoch's early-stopping bookkeeping.
        _save_resume_checkpoint(
            resume_epoch=epoch + 1, resume_skip_batches=0, step=global_step
        )

        if use_wandb:
            log = {
                "epoch": epoch + 1,
                **{
                    f"train/{key}": value
                    for key, value in train_metrics.items()
                    if key != "phase_seconds"
                },
                **{
                    f"val/{key}": value
                    for key, value in val_metrics.items()
                    if key != "phase_seconds"
                },
                "optimizer/lr": scheduler.get_last_lr()[0],
                "sampling/unique_wsi": train_sampler.last_summary.get("unique_slides", 0),
                "sampling/scheduled_tiles": train_sampler.last_summary.get("scheduled_tiles", 0),
                "early_stopping/best_val_kl": best_val,
                "early_stopping/epochs_without_improvement": epochs_without_improvement,
            }
            for cohort, count in train_sampler.last_summary.get(
                "cohort_counts", {}
            ).items():
                log[f"sampling/cohort/{cohort}"] = count
            if args.profile_json:
                for phase, seconds in train_metrics["phase_seconds"].items():
                    log[f"profile/train/{phase}_seconds"] = seconds
                for phase, seconds in val_metrics["phase_seconds"].items():
                    log[f"profile/val/{phase}_seconds"] = seconds
            if torch.cuda.is_available():
                log["system/max_cuda_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
            wandb.log(log, step=global_step)
        print(
            f"Epoch {epoch + 1:02d} | train_kl={train_metrics['kl']:.5f} "
            f"val_kl={val_metrics['kl']:.5f} val_rho={val_metrics['rho']:.4f} "
            f"top{args.keep_ratio_metric:.0%}_recall={val_metrics['topk_recall']:.4f} "
            f"best={best_val:.5f}"
        )
        if args.profile_json:
            train_profile = build_tile_eaf_profile(
                [{"epoch": epoch + 1, "train": train_metrics, "val": val_metrics}]
            )["aggregate"]["train"]
            print(
                "Profile train | "
                f"{train_profile['tiles_per_second']:.1f} tiles/s | "
                f"bottleneck={train_profile['bottleneck']} "
                f"({train_profile['phase_share'][train_profile['bottleneck']]:.0%})"
            )
        if (
            args.early_stopping_patience > 0
            and epochs_without_improvement >= args.early_stopping_patience
        ):
            print(f"Early stopping at epoch {epoch + 1}")
            break

    async_checkpoint_writer.close()

    summary = {
        "run_name": run_name,
        "best_val_kl": best_val,
        "checkpoint": str(checkpoint_path),
        "epochs_completed": len(history),
        "history": history,
        "storage_policy": (
            "best checkpoint + JSON; cached final attention + online early exit"
            if args.target_cache_index
            else "best checkpoint + JSON only; no tile/embedding/attention cache"
        ),
    }
    publish_run_summary(run=experiment_run, args=args, summary=summary)
    if args.profile_json:
        profile_path = Path(args.profile_json).expanduser().resolve()
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        profile_path.write_text(
            json.dumps(
                {"run_name": run_name, **build_tile_eaf_profile(history)},
                indent=2,
            ),
            encoding="utf-8",
        )
    if use_wandb:
        wandb.summary["best_val_kl"] = best_val
        wandb.summary["checkpoint"] = str(checkpoint_path)
        wandb.finish()


if __name__ == "__main__":
    main()

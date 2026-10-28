"""Label-free, training-free tile token-reduction baselines (EVALUATION ONLY).

Every method here acts at the same place as Tile-EAF: on the output of block
``prune_layer`` of the frozen tile encoder.  All prefix tokens (CLS + registers)
are kept and the patch tokens are reduced to the Tile-EAF budget
``K = max(1, round(n_patches * keep_ratio))`` (the same K as
``PrunedLoRAEncoder._pruning_hook``).  Nothing here is trained and nothing sees a
downstream label; the frozen EAF recipe is untouched (see AGENTS.md).

Scorers / reducers, all computed from the source block (``prune_layer``) itself:

* ``random``   -- uniform random K patch tokens (null control).
* ``cls_topk`` -- top-K by the raw CLS->patch attention of the source block,
                  averaged over heads (EViT without fusion; FastV-style).
* ``evit``     -- EViT (Liang et al., ICLR 2022) inference rule off-the-shelf:
                  top-K by head-mean CLS attention + ONE fused token
                  sum_{j dropped} a_j x_j  (K+1 patch tokens; no fine-tuning).
* ``tome``     -- ToMe (Bolya et al., ICLR 2023) bipartite soft matching on the
                  source block keys (mean over heads), applied in repeated rounds
                  at the source block until K patch tokens remain (size-weighted
                  averages), followed by ToMe proportional attention (log size
                  added to the attention logits) in every later block and in the
                  attentional pooler if the encoder has one.
* ``ats``      -- ATS (Fayyaz et al., ECCV 2022) inverse-transform sampling of at
                  most K tokens from the significance score
                  S_j ~ sum_h A_h(cls, j) * ||v_j||, deterministic quantile grid
                  (test-time), duplicates removed -> a variable number <= K of
                  tokens per tile; unused slots are masked out of every later
                  attention (and the pooler), so they cannot influence the output.
* ``eaf``      -- the frozen Tile-EAF forecaster ranking WITHOUT LoRA (distillation
                  ablation).  ``eaf_lora`` is the real distilled student and is run
                  through ``PrunedLoRAEncoder`` itself.

``MultiArmTileEncoder`` evaluates many such arms on the same batch while running
the shared prefix (patch embedding + blocks ``0..prune_layer``) only once: the
captured source-block output is re-injected for every arm.  ``tests/models/
test_tile_token_baselines.py`` checks that this is numerically identical to the
plain hook-based path.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

METHODS = ("full", "eaf", "eaf_lora", "random", "cls_topk", "evit", "tome", "ats")


def keep_count(n_patches: int, keep_ratio: float) -> int:
    """Patch-token budget, identical to ``PrunedLoRAEncoder._pruning_hook``."""
    return max(1, int(round(n_patches * keep_ratio)))


# --------------------------------------------------------------------------------------
# Source-block statistics
# --------------------------------------------------------------------------------------


@dataclass
class SourceStats:
    """What every scorer needs from the source block, captured in one forward."""

    tokens: torch.Tensor  # [B, P+N, D] output of block ``prune_layer``
    cls_attn_heads: torch.Tensor  # [B, H, N] CLS->patch attention of that block (softmax over ALL keys)
    v_norm: torch.Tensor  # [B, N] ||v_j|| (heads concatenated)
    key_metric: torch.Tensor  # [B, N, head_dim] keys averaged over heads (ToMe metric)
    prefix: int

    @property
    def cls_attn(self) -> torch.Tensor:
        return self.cls_attn_heads.mean(dim=1)

    @property
    def ats_score(self) -> torch.Tensor:
        score = self.cls_attn_heads.sum(dim=1) * self.v_norm
        return score / score.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def attention_statistics(attn: nn.Module, x: torch.Tensor, prefix: int) -> dict[str, torch.Tensor]:
    """CLS-row attention, value norms and mean keys of a timm-style ``Attention`` on input ``x``.

    Only the CLS query row is materialised (as in ``OnlineAttentionTeacher``).
    """
    batch, tokens, channels = x.shape
    qkv = attn.qkv(x).reshape(batch, tokens, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q = getattr(attn, "q_norm", nn.Identity())(q)
    k = getattr(attn, "k_norm", nn.Identity())(k)
    logits = (q[:, :, :1].float() @ k.float().transpose(-2, -1)) * attn.scale  # [B,H,1,T]
    cls_attn = logits.softmax(dim=-1)[:, :, 0, prefix:]  # [B,H,N]
    v_cat = v.float().transpose(1, 2).reshape(batch, tokens, channels)
    return {
        "cls_attn_heads": cls_attn,
        "v_norm": v_cat[:, prefix:].norm(dim=-1),
        "key_metric": k.float().mean(dim=1)[:, prefix:],
    }


# --------------------------------------------------------------------------------------
# Reducers: patches [B, N, D] -> (patches' [B, N', D], key_bias [B, N'] | None)
# --------------------------------------------------------------------------------------


def gather_tokens(patches: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    return torch.gather(patches, 1, indices.unsqueeze(-1).expand(-1, -1, patches.shape[-1]))


def topk_reduce(patches: torch.Tensor, scores: torch.Tensor, k: int) -> torch.Tensor:
    return gather_tokens(patches, scores.topk(k, dim=-1).indices)


def random_reduce(patches: torch.Tensor, k: int, generator: torch.Generator) -> torch.Tensor:
    noise = torch.rand(patches.shape[:2], generator=generator, device=generator.device)
    return gather_tokens(patches, noise.to(patches.device).topk(k, dim=-1).indices)


def evit_reduce(patches: torch.Tensor, cls_attn: torch.Tensor, k: int) -> torch.Tensor:
    """EViT inference rule: keep top-k by CLS attention and append the attention-weighted fused token."""
    n = patches.shape[1]
    order = cls_attn.argsort(dim=-1, descending=True)
    kept = gather_tokens(patches, order[:, :k])
    if k >= n:
        return kept
    dropped_idx = order[:, k:]
    dropped = gather_tokens(patches, dropped_idx)
    weights = torch.gather(cls_attn, 1, dropped_idx).to(patches.dtype)
    fused = (dropped * weights.unsqueeze(-1)).sum(dim=1, keepdim=True)
    return torch.cat([kept, fused], dim=1)


def _bipartite_round(x: torch.Tensor, size: torch.Tensor, metric: torch.Tensor, r: int):
    """One ToMe bipartite soft-matching step (no protected token: prefix tokens are never passed here).

    Merges r tokens of set A (even positions) into their most similar token of set B (odd
    positions); x and metric are size-weighted averages, sizes add up (ToMe ``merge_wavg``).
    """
    metric_n = metric / metric.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    a, b = metric_n[:, ::2], metric_n[:, 1::2]
    scores = a @ b.transpose(-1, -2)
    node_max, node_idx = scores.max(dim=-1)
    edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]
    unm_idx = edge_idx[:, r:]
    src_idx = edge_idx[:, :r]
    dst_idx = node_idx[..., None].gather(dim=1, index=src_idx)

    def merge(t: torch.Tensor) -> torch.Tensor:
        src, dst = t[:, ::2], t[:, 1::2]
        n, t1, c = src.shape
        unm = src.gather(dim=1, index=unm_idx.expand(n, t1 - r, c))
        src = src.gather(dim=1, index=src_idx.expand(n, r, c))
        dst = dst.scatter_reduce(1, dst_idx.expand(n, r, c), src, reduce="sum")
        return torch.cat([unm, dst], dim=1)

    x_sum = merge(x * size)
    m_sum = merge(metric * size)
    new_size = merge(size)
    return x_sum / new_size, new_size, m_sum / new_size


def tome_reduce(patches: torch.Tensor, metric: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Repeated ToMe rounds until k patch tokens remain. Returns (tokens, sizes[B, k])."""
    work = torch.float64 if patches.dtype == torch.float64 else torch.float32
    x = patches.to(work)
    metric = metric.to(work)
    size = torch.ones(x.shape[0], x.shape[1], 1, device=x.device, dtype=x.dtype)
    while x.shape[1] > k:
        t = x.shape[1]
        r = min(t - k, t // 2)
        x, size, metric = _bipartite_round(x, size, metric, r)
    return x.to(patches.dtype), size.squeeze(-1)


def ats_reduce(patches: torch.Tensor, ats_score: torch.Tensor, k: int):
    """ATS inverse-transform sampling (deterministic quantiles), <= k unique tokens per sample.

    Returns (tokens [B, k, D], valid [B, k] bool).  Invalid slots hold real (unselected)
    tokens but are masked out of every later attention by the caller.
    """
    batch, n = ats_score.shape
    sorted_scores, sorted_idx = ats_score.float().sort(dim=-1)
    cdf = sorted_scores.cumsum(dim=-1)
    cdf = cdf / cdf[:, -1:].clamp_min(1e-12)
    ys = (torch.arange(k, device=ats_score.device, dtype=cdf.dtype) + 0.5) / k
    pos = torch.searchsorted(cdf.contiguous(), ys.expand(batch, k).contiguous()).clamp_max(n - 1)
    chosen = torch.gather(sorted_idx, 1, pos)  # [B,k] original indices, may repeat
    selected = torch.zeros(batch, n, dtype=torch.bool, device=ats_score.device)
    selected.scatter_(1, chosen, True)
    # Fixed shape: the first n_i slots are the selected tokens (ranked by score), the rest padding.
    rank = selected.float() * 2.0 + ats_score.float() / ats_score.float().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    idx = rank.topk(k, dim=-1).indices
    valid = torch.gather(selected, 1, idx)
    return gather_tokens(patches, idx), valid


# --------------------------------------------------------------------------------------
# Key-bias attention (ToMe proportional attention, ATS masking)
# --------------------------------------------------------------------------------------


def _biased_attention_forward(module: nn.Module, bias_ref: dict[str, torch.Tensor]):
    def forward(x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        batch, tokens, channels = x.shape
        qkv = module.qkv(x).reshape(batch, tokens, 3, module.num_heads, module.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = getattr(module, "q_norm", nn.Identity())(q)
        k = getattr(module, "k_norm", nn.Identity())(k)
        mask = bias_ref["bias"][:, None, None, :].to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).reshape(batch, tokens, channels)
        norm = getattr(module, "norm", None)
        if isinstance(norm, nn.Module):
            out = norm(out)
        out = module.proj(out)
        return module.proj_drop(out)

    return forward


def _biased_pooler_forward(module: nn.Module, bias_ref: dict[str, torch.Tensor]):
    """CONCH v1.5 ``AttentionalPooler`` with an additive key bias (same math as the original)."""
    from einops import rearrange, repeat

    def forward(x: torch.Tensor, attn_mask: Any = None) -> torch.Tensor:
        if x.ndim == 3:
            x = rearrange(x, "b n d -> b 1 n d")
        q = repeat(module.query, "n d -> b m n d", b=x.shape[0], m=x.shape[1])
        x = module.ln_k(x)
        q = module.ln_q(q)
        h = module.heads
        q = module.to_q(q)
        k, v = module.to_kv(x).chunk(2, dim=-1)
        q, k, v = (rearrange(t, "b t n (h d) -> b h t n d", h=h) for t in (q, k, v))
        q = q * module.scale
        sim = torch.einsum("... i d, ... j d -> ... i j", q, k)
        sim = sim + bias_ref["bias"][:, None, None, None, :].to(sim.dtype)
        sim = sim - sim.amax(dim=-1, keepdim=True).detach()
        attn = sim.softmax(dim=-1)
        out = torch.einsum("... i j, ... j d -> ... i d", attn, v)
        out = rearrange(out, "b h t n d -> b t n (h d)", h=h)
        return module.to_out(out).squeeze(dim=1)

    return forward


def find_attentional_pooler(wrapper: nn.Module) -> nn.Module | None:
    for module in wrapper.modules():
        if type(module).__name__ == "AttentionalPooler" and hasattr(module, "to_kv"):
            return module
    return None


@contextmanager
def key_bias(blocks: list[nn.Module], pooler: nn.Module | None, bias: torch.Tensor) -> Iterator[None]:
    """Add ``bias`` [B, T] to the attention logits of every key in ``blocks`` (and the pooler)."""
    ref = {"bias": bias}
    patched: list[tuple[nn.Module, Any]] = []
    try:
        for block in blocks:
            patched.append((block.attn, block.attn.forward))
            block.attn.forward = _biased_attention_forward(block.attn, ref)
        if pooler is not None:
            patched.append((pooler, pooler.forward))
            pooler.forward = _biased_pooler_forward(pooler, ref)
        yield
    finally:
        for module, original in reversed(patched):
            module.forward = original


# --------------------------------------------------------------------------------------
# Multi-arm evaluation engine
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmSpec:
    name: str
    method: str
    keep_ratio: float = 1.0
    seed: int = 0
    lora_key: str | None = None  # eaf_lora only: key into MultiArmTileEncoder.lora_states

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"unknown method {self.method!r}; expected one of {METHODS}")
        if not 0.0 < self.keep_ratio <= 1.0:
            raise ValueError("keep_ratio must be in (0, 1]")
        if self.method == "eaf_lora" and not self.lora_key:
            raise ValueError("eaf_lora arms need lora_key")


@dataclass
class ArmOutput:
    embedding: torch.Tensor
    patch_tokens: torch.Tensor  # [B] realised number of patch tokens after the source block


@dataclass
class _State:
    stats: SourceStats | None = None
    batch_index: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class MultiArmTileEncoder:
    """Run Full + many token-reduction arms on one batch, sharing the source-block prefix.

    ``student`` is a ``PrunedLoRAEncoder`` (its backbone carries the LoRA layers of the
    currently loaded distillation checkpoint).  Every arm except ``eaf_lora`` runs with the
    adapters DISABLED, i.e. on the frozen base encoder.  ``lora_states`` maps a key to a
    ``trainable_state_dict``; ``eaf_lora`` arms load theirs on demand.
    """

    def __init__(self, student: nn.Module, arms: list[ArmSpec], *, lora_states: dict[str, dict] | None = None,
                 base_seed: int = 0, group_arms: bool = False, max_group_rows: int = 512) -> None:
        from src.models.online_tile_eaf import pooled_embedding

        self.student = student
        self.arms = list(arms)
        names = [arm.name for arm in self.arms]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate arm names: {names}")
        self.lora_states = dict(lora_states or {})
        for arm in self.arms:
            if arm.method == "eaf_lora" and arm.lora_key not in self.lora_states:
                raise KeyError(f"arm {arm.name}: lora_key {arm.lora_key!r} not in lora_states")
        self._loaded_lora: str | None = None
        self.base_seed = int(base_seed)
        self.adapter = student.adapter
        self.prefix = int(self.adapter.num_prefix_tokens)
        self.prune_layer = int(student.prune_layer)
        self.blocks = list(self.adapter.get_blocks())
        self.pooler = find_attentional_pooler(student.backbone)
        self._pooled = pooled_embedding
        self._batch_counter = 0
        # group_arms: stack the reduced sequences of all training-free arms with the same keep ratio
        # along the batch axis (padding with fully masked dummy tokens) and run the remaining blocks
        # once per group -- same math, fewer small kernels. Tested for equivalence in
        # tests/models/test_tile_token_baselines.py.
        self.group_arms = bool(group_arms)
        self.max_group_rows = int(max_group_rows)

    # -- helpers ---------------------------------------------------------------------
    @contextmanager
    def _adapters_disabled(self) -> Iterator[None]:
        backbone = self.student.backbone
        backbone.disable_adapter_layers()
        try:
            yield
        finally:
            backbone.enable_adapter_layers()

    def _run_backbone(self, images: torch.Tensor) -> torch.Tensor:
        return self._pooled(self.student.backbone(images))

    def capture_source(self, images: torch.Tensor) -> tuple[torch.Tensor, SourceStats]:
        """Full (unpruned, adapters disabled) embedding + source-block statistics."""
        block = self.blocks[self.prune_layer]
        cache: dict[str, Any] = {}

        def pre_hook(module: nn.Module, inputs: tuple[Any, ...]) -> None:
            cache.update(attention_statistics(module, inputs[0], self.prefix))

        def out_hook(_: nn.Module, __: Any, output: torch.Tensor) -> None:
            cache["tokens"] = output.detach()

        handles = [block.attn.register_forward_pre_hook(pre_hook), block.register_forward_hook(out_hook)]
        try:
            with self._adapters_disabled():
                full = self._run_backbone(images)
        finally:
            for handle in handles:
                handle.remove()
        stats = SourceStats(tokens=cache["tokens"], cls_attn_heads=cache["cls_attn_heads"],
                            v_norm=cache["v_norm"], key_metric=cache["key_metric"], prefix=self.prefix)
        return full, stats

    @contextmanager
    def _inject(self, tokens: torch.Tensor) -> Iterator[None]:
        """Make blocks 0..prune_layer return ``tokens`` (already reduced) without recomputation."""
        originals = [(blk, blk.forward) for blk in self.blocks[: self.prune_layer + 1]]
        first = self.blocks[0]

        def inject(_x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            return tokens

        def passthrough(x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            return x

        try:
            first.forward = inject
            for blk in self.blocks[1 : self.prune_layer + 1]:
                blk.forward = passthrough
            yield
        finally:
            for blk, original in originals:
                blk.forward = original

    def reduce(self, arm: ArmSpec, stats: SourceStats, *, generator: torch.Generator | None = None):
        """Return (tokens [B, P+N', D], key_bias [B, P+N'] | None, realised patch count [B])."""
        tokens = stats.tokens
        prefix_tokens, patches = tokens[:, : self.prefix], tokens[:, self.prefix :]
        n = patches.shape[1]
        k = keep_count(n, arm.keep_ratio)
        bias = None
        batch = tokens.shape[0]
        count = torch.full((batch,), float(k), device=tokens.device)
        if arm.method == "eaf":
            with torch.no_grad():
                scores = self.student.forecaster(patches)
            reduced = topk_reduce(patches, scores, k)
        elif arm.method == "cls_topk":
            reduced = topk_reduce(patches, stats.cls_attn, k)
        elif arm.method == "random":
            if generator is None:
                raise ValueError("random arms need a generator")
            reduced = random_reduce(patches, k, generator)
        elif arm.method == "evit":
            reduced = evit_reduce(patches, stats.cls_attn, k)
            count = torch.full((batch,), float(reduced.shape[1]), device=tokens.device)
        elif arm.method == "tome":
            reduced, size = tome_reduce(patches, stats.key_metric, k)
            prefix_size = torch.ones(batch, self.prefix, device=size.device, dtype=size.dtype)
            bias = torch.cat([prefix_size, size], dim=1).log()
        elif arm.method == "ats":
            reduced, valid = ats_reduce(patches, stats.ats_score, k)
            neg = torch.finfo(torch.float32).min / 4
            patch_bias = torch.where(valid, torch.zeros_like(valid, dtype=torch.float32),
                                     torch.full_like(valid, neg, dtype=torch.float32))
            bias = torch.cat([torch.zeros(batch, self.prefix, device=valid.device), patch_bias], dim=1)
            count = valid.float().sum(dim=1)
        else:
            raise ValueError(f"reduce() does not handle method {arm.method!r}")
        return torch.cat([prefix_tokens, reduced.to(tokens.dtype)], dim=1), bias, count

    def _run_reduced(self, images: torch.Tensor, tokens: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        with self._adapters_disabled(), self._inject(tokens):
            if bias is None:
                return self._run_backbone(images)
            with key_bias(self.blocks[self.prune_layer + 1 :], self.pooler, bias):
                return self._run_backbone(images)

    def _run_lora(self, images: torch.Tensor, arm: ArmSpec) -> torch.Tensor:
        if self._loaded_lora != arm.lora_key:
            self.student.load_trainable_state_dict(self.lora_states[arm.lora_key])
            self._loaded_lora = arm.lora_key
        previous = self.student.keep_ratio
        self.student.keep_ratio = arm.keep_ratio
        try:
            return self.student(images)
        finally:
            self.student.keep_ratio = previous

    @torch.no_grad()
    def forward_all(self, images: torch.Tensor, *, batch_index: int | None = None) -> dict[str, ArmOutput]:
        """Embeddings of every arm for one batch. ``batch_index`` seeds the random arms deterministically."""
        index = self._batch_counter if batch_index is None else int(batch_index)
        self._batch_counter = index + 1
        full, stats = self.capture_source(images)
        n = stats.tokens.shape[1] - self.prefix
        out: dict[str, ArmOutput] = {}
        batch = images.shape[0]
        pending: list[tuple[ArmSpec, torch.Tensor, torch.Tensor | None, torch.Tensor]] = []
        for arm in self.arms:
            if arm.method == "full":
                out[arm.name] = ArmOutput(full, torch.full((batch,), float(n)))
                continue
            if arm.method == "eaf_lora":
                continue
            generator = None
            if arm.method == "random":
                generator = torch.Generator(device=images.device)
                generator.manual_seed(self.base_seed + 1_000_003 * int(arm.seed) + index)
            tokens, bias, count = self.reduce(arm, stats, generator=generator)
            if self.group_arms:
                pending.append((arm, tokens, bias, count))
            else:
                out[arm.name] = ArmOutput(self._run_reduced(images, tokens, bias), count.detach().cpu())
        if pending:
            groups: dict[float, list] = {}
            for item in pending:
                groups.setdefault(item[0].keep_ratio, []).append(item)
            for items in groups.values():
                self._run_group(images, items, out)
        for arm in self.arms:
            if arm.method == "eaf_lora":
                emb = self._run_lora(images, arm)
                out[arm.name] = ArmOutput(emb, torch.full((batch,), float(keep_count(n, arm.keep_ratio))))
        return {arm.name: out[arm.name] for arm in self.arms}

    def _run_group(self, images: torch.Tensor, items: list, out: dict[str, ArmOutput]) -> None:
        batch = images.shape[0]
        per_chunk = max(1, self.max_group_rows // max(batch, 1))
        for start in range(0, len(items), per_chunk):
            chunk = items[start : start + per_chunk]
            if len(chunk) == 1:
                arm, tokens, bias, count = chunk[0]
                out[arm.name] = ArmOutput(self._run_reduced(images, tokens, bias), count.detach().cpu())
                continue
            length = max(item[1].shape[1] for item in chunk)
            needs_bias = any(item[2] is not None or item[1].shape[1] < length for item in chunk)
            neg = torch.finfo(torch.float32).min / 4
            all_tokens, all_bias = [], []
            for arm, tokens, bias, _ in chunk:
                pad = length - tokens.shape[1]
                b = bias if bias is not None else torch.zeros(tokens.shape[:2], device=tokens.device)
                if pad:
                    tokens = torch.cat([tokens, tokens.new_zeros(batch, pad, tokens.shape[2])], dim=1)
                    b = torch.cat([b, torch.full((batch, pad), neg, device=b.device)], dim=1)
                all_tokens.append(tokens)
                all_bias.append(b.float())
            stacked = torch.cat(all_tokens, dim=0)
            stacked_bias = torch.cat(all_bias, dim=0) if needs_bias else None
            reps = images.repeat(len(chunk), *([1] * (images.ndim - 1)))
            emb = self._run_reduced(reps, stacked, stacked_bias)
            for i, (arm, _, _, count) in enumerate(chunk):
                out[arm.name] = ArmOutput(emb[i * batch : (i + 1) * batch], count.detach().cpu())


# --------------------------------------------------------------------------------------
# Analytic compute (multiply-accumulates) per tile
# --------------------------------------------------------------------------------------


def _linear_macs_per_token(module: nn.Module) -> int:
    """Sum of in*out over the base Linear layers of ``module`` (LoRA branches excluded: mergeable)."""
    total = 0
    for name, sub in module.named_modules():
        if "lora_" in name:
            continue
        if isinstance(sub, nn.Linear):
            total += sub.in_features * sub.out_features
    return total


def block_macs(block: nn.Module, tokens: float) -> float:
    attn = block.attn
    width = attn.num_heads * attn.head_dim
    return tokens * _linear_macs_per_token(block) + 2.0 * tokens * tokens * width


def forecaster_macs(forecaster: nn.Module, n: int) -> float:
    """AttentionForecaster on n tokens: per-token Linear layers + self-attention + CLS cross-attention."""
    hidden = forecaster.input_proj.out_features
    per_token = forecaster.input_proj.in_features * hidden
    for layer in forecaster.self_attn:
        per_token += 4 * hidden * hidden + 2 * hidden * layer.linear1.out_features
    per_token += hidden * 2 * 128 + 128  # score head
    attn = len(forecaster.self_attn) * 2.0 * n * n * hidden
    cross = len(forecaster.cross_attn) * (2.0 * n * hidden * hidden + 2.0 * n * hidden)
    return n * per_token + attn + cross


def pooler_macs(pooler: nn.Module | None, tokens: float) -> float:
    if pooler is None:
        return 0.0
    inner = pooler.to_q.out_features
    queries = pooler.query.shape[0]
    return tokens * pooler.to_kv.in_features * pooler.to_kv.out_features + 2.0 * queries * tokens * inner


def patch_embed_macs(adapter: Any, n_patches: int) -> float:
    proj = getattr(adapter.model.patch_embed, "proj", None)
    proj = getattr(proj, "base_layer", proj)  # PEFT wraps patch_embed.proj too ("proj" target)
    if isinstance(proj, nn.Conv2d):
        kh, kw = proj.kernel_size
        return float(n_patches) * proj.in_channels * kh * kw * proj.out_channels
    return 0.0


def arm_macs(adapter: Any, *, prune_layer: int, n_patches: int, patch_tokens_after: float, method: str,
             forecaster: nn.Module | None = None, pooler: nn.Module | None = None) -> dict[str, float]:
    """Analytic MACs per tile (GMAC). Overheads of training-free scorers are O(N*d) and counted."""
    blocks = list(adapter.get_blocks())
    prefix = adapter.num_prefix_tokens
    full_t = prefix + n_patches
    after_t = prefix + patch_tokens_after
    if method == "full":
        after_t = full_t
    macs = patch_embed_macs(adapter, n_patches)
    for index, block in enumerate(blocks):
        macs += block_macs(block, full_t if (index <= prune_layer or method == "full") else after_t)
    macs += pooler_macs(pooler, full_t if method == "full" else after_t)
    scorer = 0.0
    if method in ("eaf", "eaf_lora") and forecaster is not None:
        scorer = forecaster_macs(forecaster, n_patches)
    elif method == "tome":
        d = blocks[0].attn.head_dim
        t = n_patches
        while t > patch_tokens_after:
            scorer += (t / 2) * (t / 2) * d
            t -= min(t - patch_tokens_after, t // 2)
    return {"gmacs": (macs + scorer) / 1e9, "scorer_gmacs": scorer / 1e9}

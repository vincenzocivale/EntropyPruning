"""SUPERVISED token-reduction ORACLES for the tile encoder (EVALUATION-ONLY UPPER BOUNDS).

These methods USE DOWNSTREAM LABELS: each one is trained per THUNDER task on that task's train split.
They are NOT label-free and are NOT part of the EAF recipe; AGENTS.md allows them only as explicitly
labelled supervised oracles. Every method runs in its OWN native configuration, as its paper defines it
(pruning locations, schedule, keep rate / FLOP target), transferred from 12-layer DeiT / 24-layer ViT-L to
the 24-block CONCH v1.5 trunk at 448 px (784 patches). They are compared with EAF on the accuracy-vs-compute
plane (fvcore GMACs per tile, ``measure_gmacs``), not at EAF's keep 0.15 after block 2.

* ``dynamicvit`` -- Rao et al., DynamicViT, NeurIPS 2021 / TPAMI 2023.
  https://github.com/raoyongming/DynamicViT @ 1322e626d1e9eca18cc150569908fb4af29e15f7 (MIT).
  ``PredictorLG`` + ``softmax_with_policy`` + the loss of ``DistillDiffPruningLoss_dynamic`` are ported.
  Native: prediction modules before blocks [3, 6, 9] of 12 (1/4, 1/2, 3/4 depth) -> [6, 12, 18] of 24;
  hierarchical keep ratios rho, rho^2, rho^3 of the ORIGINAL patch count; rho = 0.7 (paper default).
  Training: Gumbel-softmax hard masks + attention masking; loss = CE + 2.0 * ratio MSE (mean over stages)
  + 0.5 * KL(teacher logits) + 0.5 * token MSE vs the teacher's final tokens on kept tokens.
  Inference: real top-k removal.
* ``evit_ft`` -- Liang et al., EViT, ICLR 2022.
  https://github.com/youweiliang/evit @ 5ca95a7cf4a8637193284895c5bc0dd9dc365982 (Apache-2.0).
  Inside blocks [3, 6, 9] of 12 -> [6, 12, 18] of 24: after the attention residual, keep the
  ceil(keep_rate * n) non-prefix tokens with the highest head-mean CLS attention and fuse the rest into
  one token weighted by their (unnormalised) CLS attention; then the MLP. keep_rate 0.7 (paper default),
  with EViT's cosine keep-rate warm-up (``adjust_keep_rate``). Fine-tuned with labels (here: LoRA r8).
* ``diffrate`` -- Chen et al., DiffRate, ICCV 2023.
  https://github.com/OpenGVLab/DiffRate @ 91ae3e376e9c3f9f1e69f580fd902b61de5dfe0e (NO LICENSE FILE:
  re-implemented from the paper and the public code, not copied). Every block except block 0 sorts tokens
  by head-mean CLS attention, then prunes and merges (ToMe-style, proportional attention) to per-layer
  token counts learned by the differentiable discrete proxy (candidate grid with granularity g, STE).
  Loss = CE + 5 * (GMACs - target)^2 with the paper's analytic MAC model; the backbone (and here the
  task head) stay FROZEN -- only the 2 x 24 rate distributions are learned (AdamW lr 0.01 -> 0.001).
  Native FLOP targets for ViT-L (MAE): {31.0, 34.7, 38.5, 42.3, 46.1} of 61.6 GMACs -> ratios
  {0.503, 0.563, 0.625, 0.687, 0.748}; granularity 4 of 196 patches -> 16 of 784.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

METHODS = ("dynamicvit", "evit_ft", "diffrate", "cropr", "dyt")
REFERENCE_DEPTH = 12
REFERENCE_LOCATIONS = (3, 6, 9)  # DynamicViT pruning_loc and EViT drop_loc on 12-block DeiT
DIFFRATE_VITL_FULL_GMACS = 61.6
DIFFRATE_VITL_TARGETS = (31.0, 34.7, 38.5, 42.3, 46.1)


def scale_locations(depth: int, ref: Sequence[int] = REFERENCE_LOCATIONS, ref_depth: int = REFERENCE_DEPTH) -> tuple[int, ...]:
    """Map the 12-block native locations to ``depth`` blocks at the same relative depth (3,6,9 -> 6,12,18)."""
    return tuple(int(round(loc * depth / ref_depth)) for loc in ref)


@dataclass(frozen=True)
class OracleSpec:
    method: str
    keep_rate: float = 0.7  # dynamicvit: rho; evit_ft: keep rate per location
    locations: tuple[int, ...] | None = None  # None -> scale_locations(depth)
    target_flops_ratio: float = 0.687  # diffrate: target / full analytic GMACs
    granularity: int = 16  # diffrate candidate gap in tokens
    use_lora: bool = True  # diffrate / dyt: always False (frozen backbone, native)
    pruning_rate: int = 32  # cropr: tokens pruned per block (paper: R=8 of 196 for ViT-L -> 32 of 784, same 90% TPR)
    llf: bool = True  # cropr: last-layer fusion
    adapter_dim: int = 64  # dyt: adapter bottleneck (paper default ffn_num=64)

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"unknown oracle {self.method!r}; expected one of {METHODS}")
        if not 0.0 < self.keep_rate <= 1.0:
            raise ValueError("keep_rate must be in (0, 1]")
        if not 0.0 < self.target_flops_ratio <= 1.0:
            raise ValueError("target_flops_ratio must be in (0, 1]")


# --------------------------------------------------------------------------------------
# Attention primitives
# --------------------------------------------------------------------------------------


def softmax_with_policy(logits: torch.Tensor, policy: torch.Tensor, eps: float = 1e-6, self_loop: bool = True) -> torch.Tensor:
    """DynamicViT / DiffRate masked softmax: dropped keys are masked, every query still sees itself."""
    b, _, nq, nk = logits.shape
    p = policy.reshape(b, 1, 1, nk).to(torch.float32)
    if self_loop:
        eye = torch.eye(nk, dtype=p.dtype, device=p.device).view(1, 1, nk, nk)[:, :, :nq]
        p = p + (1.0 - p) * eye
    max_att = logits.amax(dim=-1, keepdim=True).detach()
    attn = (logits - max_att).to(torch.float32).exp() * p
    attn = (attn + eps / nk) / (attn.sum(dim=-1, keepdim=True) + eps)
    return attn.type_as(logits)


def attention(module: nn.Module, x: torch.Tensor, *, policy: torch.Tensor | None = None,
              size: torch.Tensor | None = None, need_cls: bool = False, prefix: int = 1):
    """timm ``Attention`` forward with an optional soft key policy [B, T] and token sizes [B, T].

    Returns (output, head-mean CLS->non-prefix attention [B, T-prefix] | None).
    """
    b, t, c = x.shape
    qkv = module.qkv(x).reshape(b, t, 3, module.num_heads, module.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q = getattr(module, "q_norm", nn.Identity())(q)
    k = getattr(module, "k_norm", nn.Identity())(k)
    bias = size.clamp_min(1e-6).log()[:, None, None, :] if size is not None else None
    cls = None
    if policy is None:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None if bias is None else bias.to(q.dtype))
        if need_cls:
            logits = (q[:, :, :1].float() @ k.float().transpose(-2, -1)) * module.scale
            if bias is not None:
                logits = logits + bias.float()
            cls = logits.softmax(dim=-1)[:, :, 0, prefix:].mean(dim=1)
    else:
        logits = (q @ k.transpose(-2, -1)) * module.scale
        if bias is not None:
            logits = logits + bias.to(logits.dtype)
        attn = softmax_with_policy(logits, policy)
        out = attn.to(v.dtype) @ v
        if need_cls:
            cls = attn[:, :, 0, prefix:].float().mean(dim=1)
    out = out.transpose(1, 2).reshape(b, t, c)
    norm = getattr(module, "norm", None)
    if isinstance(norm, nn.Module):
        out = norm(out)
    return module.proj_drop(module.proj(out)), cls


def _ident(block: nn.Module, name: str) -> nn.Module:
    module = getattr(block, name, None)
    return nn.Identity() if module is None else module


def attn_residual(block: nn.Module, x: torch.Tensor, **kwargs: Any):
    out, cls = attention(block.attn, block.norm1(x), **kwargs)
    return x + _ident(block, "drop_path1")(_ident(block, "ls1")(out)), cls


def mlp_residual(block: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return x + _ident(block, "drop_path2")(_ident(block, "ls2")(block.mlp(block.norm2(x))))


def gather_tokens(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))


# --------------------------------------------------------------------------------------
# DynamicViT prediction module (ported verbatim, MIT)
# --------------------------------------------------------------------------------------


class PredictorLG(nn.Module):
    def __init__(self, embed_dim: int = 384) -> None:
        super().__init__()
        self.in_conv = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim), nn.GELU())
        self.out_conv = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2), nn.GELU(),
            nn.Linear(embed_dim // 2, embed_dim // 4), nn.GELU(),
            nn.Linear(embed_dim // 4, 2), nn.LogSoftmax(dim=-1))

    def forward(self, x: torch.Tensor, policy: torch.Tensor) -> torch.Tensor:
        x = self.in_conv(x)
        b, n, c = x.size()
        local_x = x[:, :, : c // 2]
        global_x = (x[:, :, c // 2:] * policy).sum(dim=1, keepdim=True) / torch.sum(policy, dim=1, keepdim=True)
        x = torch.cat([local_x, global_x.expand(b, n, c // 2)], dim=-1)
        return self.out_conv(x)


def dynamicvit_loss(logits, labels, teacher_logits, tokens, teacher_tokens, mask, decisions, keep_ratios, *,
                    clf_weight=1.0, ratio_weight=2.0, distill_weight=0.5, class_weight=None):
    """``DistillDiffPruningLoss_dynamic`` (dynamic=False, mse_token=True), as used for DeiT in DynamicViT main.py."""
    ratio_loss = logits.new_zeros(())
    for score, ratio in zip(decisions, keep_ratios):
        ratio_loss = ratio_loss + ((score.mean(1) - ratio) ** 2).mean()
    cls_loss = F.cross_entropy(logits.float(), labels, weight=class_weight)
    kl = F.kl_div(F.log_softmax(logits.float(), dim=-1), F.log_softmax(teacher_logits.float(), dim=-1),
                  reduction="batchmean", log_target=True)
    b, n, c = tokens.shape
    keep = mask.reshape(b * n) > 0.5
    if keep.sum() < 1:
        token_loss = logits.new_zeros(())
    else:
        token_loss = (tokens.reshape(b * n, c)[keep].float() - teacher_tokens.reshape(b * n, c)[keep].float()).pow(2).mean()
    total = clf_weight * cls_loss + ratio_weight * ratio_loss / max(len(keep_ratios), 1) + distill_weight * kl \
        + distill_weight * token_loss
    return total, {"cls": cls_loss.detach(), "ratio": ratio_loss.detach(), "kl": kl.detach(), "token": token_loss.detach()}


def evit_keep_rate(step: int, total_steps: int, base_keep_rate: float, *, start_frac: float = 10 / 300,
                   shrink_frac: float = 100 / 300) -> float:
    """EViT ``adjust_keep_rate`` (cosine 1 -> base) with its 300-epoch schedule (start 10, shrink 100) rescaled."""
    start = int(round(start_frac * total_steps))
    end = start + max(1, int(round(shrink_frac * total_steps)))
    if step < start:
        return 1.0
    if step >= end:
        return float(base_keep_rate)
    frac = (step - start) / (end - start)
    return float(base_keep_rate + (1.0 - base_keep_rate) * (math.cos(frac * math.pi) + 1) * 0.5)


# --------------------------------------------------------------------------------------
# DiffRate differentiable discrete proxy (re-implemented)
# --------------------------------------------------------------------------------------


class _STECeil(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):  # noqa: D401
        return torch.ceil(x)

    @staticmethod
    def backward(ctx, g):
        return g


class DiffRateProxy(nn.Module):
    """Learnable distribution over kept-token candidates (prefix tokens are always kept)."""

    def __init__(self, patch_number: int, granularity: int, prefix: int = 1) -> None:
        super().__init__()
        self.patch_number = int(patch_number)
        self.prefix = int(prefix)
        self.register_buffer("candidates", torch.arange(patch_number, 0, -granularity).float(), persistent=False)
        self.logits = nn.Parameter(torch.zeros(len(self.candidates)))

    def expected_kept(self) -> torch.Tensor:
        """ceil(E[kept]) + prefix, with straight-through gradient (has grad)."""
        p = self.logits.softmax(dim=-1)
        return _STECeil.apply((self.candidates * p).sum()) + self.prefix

    def kept(self) -> int:
        with torch.no_grad():
            return int(self.expected_kept())

    def token_mask(self, upto: int | None = None) -> torch.Tensor:
        """[prefix + patch_number] mask: 0/1 forward value (1 for the first kept tokens), STE probabilities backward."""
        p = self.logits.softmax(dim=-1)
        total = self.patch_number + self.prefix
        positions = torch.arange(total, device=p.device).float()
        # probability that position j is kept = sum of p_k over candidates with prefix + c_k > j
        prob = ((self.candidates[None, :] + self.prefix) > positions[:, None]).float() @ p
        hard = torch.ones_like(prob)
        kept = self.kept()
        if upto is not None:
            hard[kept:int(upto)] = 0
        else:
            hard[kept:] = 0
        return hard - prob.detach() + prob


def diffrate_merge(metric: torch.Tensor, kept: int, prefix: int = 1):
    """DiffRate ``get_merge_func``: tokens beyond ``kept`` merge into their most similar kept non-prefix token."""
    with torch.no_grad():
        m = metric / metric.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        sim = m[:, kept:] @ m[:, :kept].transpose(-1, -2)
        sim[..., :, :prefix] = -math.inf
        node_max, node_idx = sim.max(dim=-1)
        dst_idx = node_idx[..., None]
    n_src = metric.shape[1] - kept

    def merge(x: torch.Tensor, mode: str = "mean", training: bool = False) -> torch.Tensor:
        src, dst = x[:, kept:], x[:, :kept]
        n, _, c = src.shape
        dst = dst.scatter_reduce(-2, dst_idx.expand(n, n_src, c), src, reduce=mode)
        return torch.cat([dst, src], dim=1) if training else dst

    return merge, node_max


def diffrate_block_macs(n_tokens: torch.Tensor | float, c: int) -> tuple[Any, Any]:
    """DiffRate analytic MACs of one block split into (MHSA on n tokens, FFN coefficient)."""
    return 4 * n_tokens * c * c + 2 * n_tokens * n_tokens * c, 8 * c * c


# --------------------------------------------------------------------------------------
# CroPR (Bergner et al., CVPR 2025; github.com/benbergner/cropr @ fa259e90, MIT) -- ported
# --------------------------------------------------------------------------------------


class CroprModule(nn.Module):
    """Official ViT-L classification config: 1 learnable query, 1 head, no q/k/v projections, no pre-norm;
    aggregator = attention-weighted sum + residual MLP; auxiliary head = LayerNorm + Linear (CE on labels).
    At inference only ``score`` (query . keys) survives; aggregator and auxiliary head are discarded."""

    def __init__(self, dim: int, n_classes: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        from timm.layers import Mlp

        self.queries = nn.Parameter(torch.empty(1, 1, dim))
        nn.init.trunc_normal_(self.queries, std=dim ** -0.5)
        self.scale = dim ** -0.5
        self.mlp_norm = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.head_norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def score(self, x: torch.Tensor) -> torch.Tensor:
        return (self.queries.expand(x.shape[0], -1, -1) @ x.transpose(-2, -1)).sum(1)  # [B, N]

    def forward(self, x: torch.Tensor):
        attn = self.queries.expand(x.shape[0], -1, -1) @ x.transpose(-2, -1)  # [B, 1, N]
        agg = ((attn * self.scale).softmax(dim=-1) @ x)[:, 0]
        agg = agg + self.mlp(self.mlp_norm(agg))
        return self.head(self.head_norm(agg)), attn.sum(1)


def cropr_loss(logits, aux_logits, labels, class_weight=None):
    """CroPR classification loss: main CE + one CE per auxiliary head (equal weights, official engine.py)."""
    losses = [F.cross_entropy(logits.float(), labels, weight=class_weight)]
    losses += [F.cross_entropy(a.float(), labels, weight=class_weight) for a in aux_logits]
    total = sum(losses)
    return total, {"main": losses[0].detach(), "aux_mean": (sum(losses[1:]) / max(len(losses) - 1, 1)).detach()}


# --------------------------------------------------------------------------------------
# DyT (Zhao et al., NeurIPS 2024; github.com/NUS-HPC-AI-Lab/Dynamic-Tuning @ d1744f0b, NO LICENSE -> re-implemented)
# --------------------------------------------------------------------------------------


def gumbel_sigmoid(logits: torch.Tensor, tau: float = 5.0, hard: bool = True, threshold: float = 0.5) -> torch.Tensor:
    g1 = -torch.empty_like(logits).exponential_().log()
    g2 = -torch.empty_like(logits).exponential_().log()
    soft = ((logits + g1 - g2) / tau).sigmoid()
    if not hard:
        return soft
    return (soft > threshold).to(soft.dtype) - soft.detach() + soft


class DyTAdapter(nn.Module):
    """Parallel bottleneck adapter of DyT's MLP-dispatch block (no LayerNorm, scale 0.1, LoRA-style init)."""

    def __init__(self, dim: int, bottleneck: int = 64, scale: float = 0.1, dropout: float = 0.1) -> None:
        super().__init__()
        self.down_proj = nn.Linear(dim, bottleneck)
        self.up_proj = nn.Linear(bottleneck, dim)
        self.scale, self.dropout = scale, dropout
        nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
        for t in (self.up_proj.weight, self.down_proj.bias, self.up_proj.bias):
            nn.init.zeros_(t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.dropout(F.relu(self.down_proj(x)), p=self.dropout, training=self.training)
        return self.up_proj(h) * self.scale


def dyt_loss(logits, complete_logits, labels, selects, *, target: float = 0.5, token_ratio: float = 2.0,
             token_minimal: float = 0.1, token_minimal_weight: float = 1.0, class_weight=None):
    """DyT objective (engine_finetune.py + AdaLoss): CE(dispatched) + 2*[(mean select - r)^2
    + sum_l relu(0.1 - mean select_l)] + CE(complete model) + KL(dispatched || complete.detach())."""
    sel = torch.stack(selects, dim=1).float()  # [B, L, N]
    flops = (sel.mean() - target) ** 2
    minimal = (token_minimal - sel.mean(dim=(0, 2))).clamp(min=0).sum()
    base = F.cross_entropy(logits.float(), labels, weight=class_weight)
    teacher = F.cross_entropy(complete_logits.float(), labels, weight=class_weight)
    kl = F.kl_div(F.log_softmax(logits.float(), -1), F.log_softmax(complete_logits.detach().float(), -1),
                  reduction="batchmean", log_target=True)
    total = base + token_ratio * (flops + token_minimal_weight * minimal) + teacher + kl
    return total, {"cls": base.detach(), "select": sel.mean().detach(), "teacher": teacher.detach(), "kl": kl.detach()}


# --------------------------------------------------------------------------------------
# Encoder
# --------------------------------------------------------------------------------------


def _policy_pooler_forward(module: nn.Module, state: dict[str, Any]):
    """CONCH v1.5 ``AttentionalPooler`` with the key policy (masks) and token sizes of the trunk output."""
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
        sim = torch.einsum("... i d, ... j d -> ... i j", q * module.scale, k)
        size, policy = state.get("size"), state.get("policy")
        if size is not None:
            sim = sim + size.clamp_min(1e-6).log()[:, None, None, None, :].to(sim.dtype)
        if policy is None:
            attn = (sim - sim.amax(dim=-1, keepdim=True).detach()).softmax(dim=-1)
        else:
            b, hh, t, i, j = sim.shape
            attn = softmax_with_policy(sim.reshape(b, hh * t, i, j), policy, self_loop=False).reshape(sim.shape)
        out = torch.einsum("... i j, ... j d -> ... i d", attn, v)
        out = rearrange(out, "b h t n d -> b t n (h d)", h=h)
        return module.to_out(out).squeeze(dim=1)

    return forward


class _BlocksRunner(nn.Module):
    def __init__(self, owner: "SupervisedOracleEncoder") -> None:
        super().__init__()
        object.__setattr__(self, "_owner", owner)  # not a submodule (avoid a cycle)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._owner._run_blocks(x)


class SupervisedOracleEncoder(nn.Module):
    """A frozen (optionally LoRA'd) tile FM + one supervised token-reduction method + a task head."""

    def __init__(self, wrapper: nn.Module, adapter: Any, spec: OracleSpec, *, n_classes: int, embed_out_dim: int,
                 lora_r: int = 8, lora_alpha: int = 32, lora_dropout: float = 0.05,
                 gradient_checkpointing: bool = False) -> None:
        super().__init__()
        self.spec = spec
        self.adapter = adapter
        self.prefix = int(adapter.num_prefix_tokens)
        self.depth = int(adapter.n_blocks)
        self.n_patches = int(adapter.n_patches)
        self.embed_dim = int(adapter.embed_dim)
        self.locations = tuple(spec.locations) if spec.locations else scale_locations(self.depth)
        if any(not 0 < loc < self.depth for loc in self.locations):
            raise ValueError(f"locations {self.locations} outside (0, {self.depth})")
        for p in wrapper.parameters():
            p.requires_grad_(False)
        self.use_lora = spec.use_lora and spec.method not in ("diffrate", "dyt")
        if self.use_lora:
            from peft import LoraConfig, LoraModel

            cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, target_modules=["qkv", "proj", "fc1", "fc2"],
                             lora_dropout=lora_dropout, bias="none")
            self.backbone = LoraModel(wrapper, cfg, adapter_name="default")
        else:
            self.backbone = wrapper
        self.head = nn.Linear(embed_out_dim, n_classes)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        if spec.method == "dynamicvit":
            self.predictors = nn.ModuleList([PredictorLG(self.embed_dim) for _ in self.locations])
            self.keep_ratios = tuple(spec.keep_rate ** (i + 1) for i in range(len(self.locations)))
        elif spec.method == "evit_ft":
            self.keep_rate_now = float(spec.keep_rate)
        elif spec.method == "diffrate":
            self.prune_proxies = nn.ModuleList()
            self.merge_proxies = nn.ModuleList()
            for i in range(self.depth):
                g = self.n_patches + 1 if i == 0 else spec.granularity  # block 0 is never compressed (DiffRate)
                self.prune_proxies.append(DiffRateProxy(self.n_patches, g, self.prefix))
                self.merge_proxies.append(DiffRateProxy(self.n_patches, g, self.prefix))
            self.head.requires_grad_(False)
            self.target_gmacs = spec.target_flops_ratio * self.analytic_full_gmacs()
        elif spec.method == "cropr":
            n_mod = self.depth - 2 if spec.llf else self.depth - 1
            self.cropr_schedule = [spec.pruning_rate] * n_mod
            self.cropr_schedule[0] += 1  # the official code adds one to the first module (CLS kept at score +inf)
            if self.n_patches + self.prefix - sum(self.cropr_schedule) < self.prefix + 1:
                raise ValueError("CroPR schedule prunes every patch token")
            self.cropr = nn.ModuleList([CroprModule(self.embed_dim, n_classes) for _ in range(n_mod)])
        elif spec.method == "dyt":
            self.dispatchers = nn.ModuleList([nn.Linear(self.embed_dim, 1) for _ in range(self.depth)])
            self.adapters = nn.ModuleList([DyTAdapter(self.embed_dim, spec.adapter_dim) for _ in range(self.depth)])
            self.complete_model = False
        object.__setattr__(self, "_blocks", list(adapter.get_blocks()))  # LoRA layers are injected in place
        self._state: dict[str, Any] = {}
        self._runner = _BlocksRunner(self)
        from src.models.tile.token_baselines import find_attentional_pooler

        self.pooler = find_attentional_pooler(wrapper)

    # -- plumbing ----------------------------------------------------------------------
    @property
    def trunk(self) -> nn.Module:
        return self.adapter.model

    @property
    def blocks(self) -> list[nn.Module]:
        return self._blocks

    def train(self, mode: bool = True) -> "SupervisedOracleEncoder":
        super().train(mode)
        if self.spec.method == "diffrate":
            self.backbone.eval()  # frozen pretrained model; only the rate proxies learn
        return self

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {n: p.detach().cpu().clone() for n, p in self.named_parameters() if p.requires_grad}

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor], strict: bool = True) -> None:
        params = dict(self.named_parameters())
        unknown = sorted(set(state) - set(params))
        missing = sorted(n for n, p in params.items() if p.requires_grad and n not in state)
        if strict and (unknown or missing):
            raise KeyError(f"unknown={unknown[:5]} missing={missing[:5]}")
        with torch.no_grad():
            for name, value in state.items():
                params[name].copy_(value.to(params[name].device, params[name].dtype))

    @contextmanager
    def _patched(self) -> Iterator[None]:
        trunk = self.trunk
        original_blocks = trunk.blocks
        trunk._modules["blocks"] = self._runner
        pooler_forward = None
        if self.pooler is not None:
            pooler_forward = self.pooler.forward
            self.pooler.forward = _policy_pooler_forward(self.pooler, self._state)
        captured: dict[str, torch.Tensor] = {}
        handle = trunk.norm.register_forward_hook(lambda _m, _i, out: captured.__setitem__("tokens", out)) \
            if isinstance(getattr(trunk, "norm", None), nn.Module) else None
        self._state["captured"] = captured
        try:
            yield
        finally:
            trunk._modules["blocks"] = original_blocks
            if pooler_forward is not None:
                self.pooler.forward = pooler_forward
            if handle is not None:
                handle.remove()

    @contextmanager
    def adapters_disabled(self) -> Iterator[None]:
        if not self.use_lora:
            yield
            return
        self.backbone.disable_adapter_layers()
        try:
            yield
        finally:
            self.backbone.enable_adapter_layers()

    def _ckpt(self, fn, *args):
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint

            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    # -- forward -------------------------------------------------------------------------
    def forward(self, images: torch.Tensor) -> dict[str, Any]:
        from src.models.online_tile_eaf import pooled_embedding

        self._state.clear()
        self._state.update(policy=None, size=None, aux={})
        with self._patched():
            emb = pooled_embedding(self.backbone(images))
        out = {"embedding": emb, "logits": self.head(emb), **self._state["aux"]}
        if "tokens" in self._state["captured"]:
            out["tokens"] = self._state["captured"]["tokens"][:, self.prefix:]
        return out

    @torch.no_grad()
    def teacher(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Full, unpruned, LoRA-free frozen FM: embedding, final patch tokens (after trunk norm), logits."""
        from src.models.online_tile_eaf import pooled_embedding

        captured: dict[str, torch.Tensor] = {}
        handle = self.trunk.norm.register_forward_hook(lambda _m, _i, out: captured.__setitem__("t", out))
        was = self.backbone.training
        self.backbone.eval()
        try:
            with self.adapters_disabled():
                emb = pooled_embedding(self.backbone(images))
        finally:
            handle.remove()
            self.backbone.train(was)
        return {"embedding": emb, "tokens": captured["t"][:, self.prefix:], "logits": self.head(emb)}

    def _run_blocks(self, x: torch.Tensor) -> torch.Tensor:
        method = self.spec.method
        if method == "dynamicvit":
            return self._run_dynamicvit(x)
        if method == "evit_ft":
            return self._run_evit(x)
        if method == "cropr":
            return self._run_cropr(x)
        if method == "dyt":
            return self._run_dyt(x)
        return self._run_diffrate(x)

    # CroPR -------------------------------------------------------------------------------
    def _run_cropr(self, x: torch.Tensor) -> torch.Tensor:
        p = self.prefix
        preds, pruned = [], []
        n_mod = len(self.cropr)
        for i, blk in enumerate(self.blocks):
            if self.spec.llf and i == self.depth - 1:
                x = torch.cat([x] + pruned, dim=1)  # last-layer fusion: every pruned token re-enters the last block
            x = self._ckpt(self._plain_block, blk, x)
            if i < n_mod:
                mod = self.cropr[i]
                if self.training:
                    pred, scores = mod(x.detach())  # stop-gradient into the encoder (paper, Sec. 3)
                    preds.append(pred)
                else:
                    scores = mod.score(x)
                scores = scores.clone()
                scores[:, :p] = math.inf  # prefix (CLS) is always retained
                keep = x.shape[1] - self.cropr_schedule[i]
                idx = torch.argsort(scores, dim=1, descending=True)
                x_sorted = gather_tokens(x, idx)
                x, x_p = x_sorted[:, :keep], x_sorted[:, keep:]
                if self.spec.llf:
                    pruned.append(x_p)
        self._state["aux"]["aux_logits"] = preds
        return x

    # DyT ---------------------------------------------------------------------------------
    def _run_dyt(self, x: torch.Tensor) -> torch.Tensor:
        p = self.prefix
        selects = []
        for i, blk in enumerate(self.blocks):
            if self.training:
                x, sel = self._ckpt(self._dyt_block_train, blk, x, i)
                selects.append(sel)
            else:
                x = self._dyt_block_eval(blk, x, i)
        self._state["aux"]["token_select"] = selects
        return x

    def _dyt_block_train(self, blk, x, i):
        p = self.prefix
        x, _ = attn_residual(blk, x, prefix=p)
        logits = self.dispatchers[i](x[:, p:])
        sel = gumbel_sigmoid(logits.float(), tau=5.0, hard=True).to(x.dtype)  # [B, N, 1]
        adapt = self.adapters[i](x)
        mlp_x = _ident(blk, "drop_path2")(_ident(blk, "ls2")(blk.mlp(blk.norm2(x))))
        if not self.complete_model:
            mlp_x = torch.cat([torch.ones_like(sel[:, :p]).expand(-1, p, 1), sel], dim=1) * mlp_x
        return x + mlp_x + adapt, sel[..., 0]

    def _dyt_block_eval(self, blk, x, i):
        p = self.prefix
        x, _ = attn_residual(blk, x, prefix=p)
        adapt = self.adapters[i](x)
        if self.complete_model:
            return x + _ident(blk, "ls2")(blk.mlp(blk.norm2(x))) + adapt
        keep = self.dispatchers[i](x[:, p:])[..., 0] > 0  # sigmoid > 0.5
        keep = torch.cat([torch.ones_like(keep[:, :p]), keep], dim=1)
        out = x + adapt
        sel = x[keep].unsqueeze(0)  # [1, K, D]: only the dispatched tokens run the MLP (real compute saving)
        if sel.shape[1]:
            out = out.clone()
            out[keep] = out[keep] + _ident(blk, "ls2")(blk.mlp(blk.norm2(sel)))[0].to(out.dtype)
        return out

    # DynamicViT ---------------------------------------------------------------------------
    def _run_dynamicvit(self, x: torch.Tensor) -> torch.Tensor:
        p = self.prefix
        b, t, _ = x.shape
        n0 = t - p
        prev = torch.ones(b, n0, 1, dtype=x.dtype, device=x.device)
        policy = None
        decisions = []
        stage = 0
        for i, blk in enumerate(self.blocks):
            if i in self.locations:
                score = self.predictors[stage](x[:, p:], prev).reshape(b, -1, 2)
                if self.training:
                    hard = F.gumbel_softmax(score.float(), hard=True)[:, :, 0:1].to(x.dtype) * prev
                    decisions.append(hard.reshape(b, n0))
                    policy = torch.cat([torch.ones(b, p, dtype=hard.dtype, device=x.device), hard[..., 0]], dim=1)
                    prev = hard
                else:
                    keep = int(n0 * self.keep_ratios[stage])
                    idx = torch.argsort(score[:, :, 0], dim=1, descending=True)[:, :keep]
                    x = torch.cat([x[:, :p], gather_tokens(x[:, p:], idx)], dim=1)
                    prev = gather_tokens(prev, idx)
                stage += 1
            x = self._ckpt(self._dyn_block, blk, x, policy) if policy is not None else self._ckpt(self._plain_block, blk, x)
        self._state["policy"] = policy
        self._state["aux"].update(decisions=decisions, mask=prev[..., 0].detach())
        return x

    @staticmethod
    def _plain_block(blk: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return blk(x)

    def _dyn_block(self, blk: nn.Module, x: torch.Tensor, policy: torch.Tensor) -> torch.Tensor:
        x, _ = attn_residual(blk, x, policy=policy, prefix=self.prefix)
        return mlp_residual(blk, x)

    # EViT ------------------------------------------------------------------------------
    def _run_evit(self, x: torch.Tensor) -> torch.Tensor:
        rate = self.keep_rate_now if self.training else float(self.spec.keep_rate)
        for i, blk in enumerate(self.blocks):
            if i in self.locations and rate < 1.0:
                x = self._ckpt(self._evit_block, blk, x, torch.tensor(rate))
            else:
                x = self._ckpt(self._plain_block, blk, x)
        return x

    def _evit_block(self, blk: nn.Module, x: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
        p = self.prefix
        x, cls = attn_residual(blk, x, need_cls=True, prefix=p)
        n = x.shape[1] - p
        left = math.ceil(float(rate) * n)
        if left < n:
            others = x[:, p:]
            _, idx = torch.topk(cls, left, dim=1, largest=True, sorted=True)
            kept = gather_tokens(others, idx)
            dropped = torch.ones_like(cls).scatter(1, idx, 0.0)
            weights = (cls * dropped).to(x.dtype)  # unnormalised CLS attention of the inattentive tokens
            fused = (others * weights.unsqueeze(-1)).sum(dim=1, keepdim=True)
            x = torch.cat([x[:, :p], kept, fused], dim=1)
        return mlp_residual(blk, x)

    # DiffRate --------------------------------------------------------------------------
    def analytic_full_gmacs(self) -> float:
        return float(self._analytic_gmacs([self.n_patches + self.prefix] * (2 * self.depth)))

    def _analytic_gmacs(self, kept: Sequence[Any]):
        """DiffRate ``calculate_flop_*`` (patch embed + per-block MHSA/FFN on the kept tokens; head omitted)."""
        c = self.embed_dim
        n = torch.tensor(float(self.n_patches + self.prefix))
        patch = self.trunk.patch_embed.proj
        kh, kw = getattr(getattr(patch, "base_layer", patch), "kernel_size", (16, 16))
        flops = n * c * (kh * kw * 3)
        for i in range(self.depth):
            mhsa, ffn = diffrate_block_macs(n, c)
            flops = flops + mhsa
            pk, mk = kept[2 * i], kept[2 * i + 1]
            pk = pk if torch.is_tensor(pk) else torch.tensor(float(pk))
            mk = mk if torch.is_tensor(mk) else torch.tensor(float(mk))
            n = _ste_min(n.to(pk.device), pk.float(), mk.float())
            flops = flops + ffn * n
        return flops / 1e9

    def diffrate_kept(self) -> tuple[list[int], list[int]]:
        return [m.kept() for m in self.prune_proxies], [m.kept() for m in self.merge_proxies]

    def _run_diffrate(self, x: torch.Tensor) -> torch.Tensor:
        p = self.prefix
        b, t, _ = x.shape
        size = torch.ones(b, t, 1, device=x.device, dtype=torch.float32)
        mask = torch.ones(b, t, device=x.device, dtype=torch.float32) if self.training else None
        kept_record: list[Any] = []
        for i, blk in enumerate(self.blocks):
            x, cls = attn_residual(blk, x, policy=mask, size=size[..., 0], need_cls=True, prefix=p) \
                if not self.training else self._ckpt(self._diffrate_attn, blk, x, mask, size)
            order = torch.argsort(cls, dim=1, descending=True) + p
            idx = torch.cat([torch.arange(p, device=x.device).expand(b, p), order], dim=1)
            x = gather_tokens(x, idx)
            size = gather_tokens(size, idx)
            prune, merge_p = self.prune_proxies[i], self.merge_proxies[i]
            if self.training:
                mask = torch.gather(mask, 1, idx)
                last = int(mask[0].detach().sum().round())
                prune_kept = prune.expected_kept()
                kept_record.append(prune_kept)
                if int(prune_kept) < last:
                    mask = mask * prune.token_mask(last).expand(b, -1)
                mid = min(last, int(prune_kept))
                merge_kept = merge_p.expected_kept()
                kept_record.append(merge_kept)
                mk = int(merge_kept)
                if mk < mid:
                    merge_mask = merge_p.token_mask(mid)
                    x_c, size_c = x[:, mid:], size[:, mid:]
                    merge, node_max = diffrate_merge(x[:, :mid].detach(), mk, p)
                    xm = merge(x[:, :mid], "mean", training=True)
                    s = torch.cat([size[:, :mk], size[:, mk:mid] * node_max[..., None]], dim=1).clamp(1)
                    s = merge(s, "sum", training=True)
                    x = torch.cat([xm, x_c], dim=1)
                    size = torch.cat([s, size_c], dim=1)
                    mask = mask * merge_mask
                x = self._ckpt(mlp_residual, blk, x)
            else:
                pk, mk = prune.kept(), merge_p.kept()
                x, size = x[:, :pk], size[:, :pk]
                if mk < x.shape[1]:
                    merge, node_max = diffrate_merge(x.detach(), mk, p)
                    x = merge(x, "mean")
                    size = torch.cat([size[:, :mk], size[:, mk:] * node_max[..., None]], dim=1)
                    size = merge(size, "sum")
                x = mlp_residual(blk, x)
        self._state["policy"] = mask
        self._state["size"] = size[..., 0]
        if self.training:
            self._state["aux"]["gmacs"] = self._analytic_gmacs(kept_record)
        return x

    def _diffrate_attn(self, blk, x, mask, size):
        return attn_residual(blk, x, policy=mask, size=size[..., 0], need_cls=True, prefix=self.prefix)


class _STEMin(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, c):
        return torch.minimum(torch.minimum(a, b), c)

    @staticmethod
    def backward(ctx, g):
        return None, g, g


def _ste_min(a, b, c):
    return _STEMin.apply(a, b.to(a.device), c.to(a.device))


def diffrate_loss(logits, labels, gmacs, target_gmacs, *, lamb: float = 5.0, class_weight=None,
                  unit_scale: float = 1.0):
    """CE + lamb * (GMACs - target)^2. ``unit_scale`` rescales GMACs to the paper's units (ViT-L/224 = 61.6) so
    that lamb = 5 keeps the paper's relative weight on a larger encoder (CONCH v1.5 at 448 px)."""
    cls = F.cross_entropy(logits.float(), labels, weight=class_weight)
    flops = ((gmacs - target_gmacs) * unit_scale) ** 2
    return cls + lamb * flops, {"cls": cls.detach(), "flops": flops.detach(), "gmacs": gmacs.detach()}


# --------------------------------------------------------------------------------------
# Compute accounting
# --------------------------------------------------------------------------------------


def _sdpa_handle(inputs, outputs):
    import numpy as np
    from fvcore.nn.jit_handles import get_shape

    q, k = get_shape(inputs[0]), get_shape(inputs[1])
    return int(np.prod(q[:-2])) * q[-2] * k[-2] * q[-1] * 2


@contextmanager
def _frozen_pos_embed(trunk: nn.Module | None, run) -> Iterator[None]:
    """CONCH v1.5 interpolates its 224-px position embedding on every call (bicubic with a scale factor, not
    traceable by fvcore). Capture the interpolated table once in eager mode and serve it as a constant."""
    fn = getattr(trunk, "interpolate_pos_encoding", None) if trunk is not None else None
    if fn is None:
        yield
        return
    cache: dict[str, torch.Tensor] = {}

    def capture(x, *a, **k):
        cache["pe"] = fn(x, *a, **k)
        return cache["pe"]

    trunk.interpolate_pos_encoding = capture
    try:
        run()
        trunk.interpolate_pos_encoding = lambda x, *a, **k: cache["pe"]
        yield
    finally:
        del trunk.interpolate_pos_encoding  # drop the instance attribute -> class method again


def measure_gmacs(module: nn.Module, input_size: int, device: torch.device | str = "cpu", *,
                  trunk: nn.Module | None = None) -> dict[str, Any]:
    """fvcore MACs of one tile through ``module`` in eval mode (fvcore 'flops' = multiply-accumulates).

    SDPA is counted as 2 * B*H * Tq * Tk * d (QK^T and AV), as in extract_tile_thunder_arms.plain_macs.
    """
    from fvcore.nn import FlopCountAnalysis

    class _Emb(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            out = self.inner(x)
            return out["embedding"] if isinstance(out, dict) else out

    was = module.training
    module.eval()
    wrapped = _Emb(module)
    x = torch.randn(1, 3, input_size, input_size, device=device)
    try:
        with torch.no_grad(), _frozen_pos_embed(trunk, lambda: wrapped(x)):
            counter = FlopCountAnalysis(wrapped, x)
            counter.set_op_handle("aten::scaled_dot_product_attention", _sdpa_handle)
            counter.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
            total = float(counter.total())
    finally:
        module.train(was)
    return {"gmacs": total / 1e9, "gmacs_source": "fvcore+sdpa_handle", "input_size": int(input_size)}


@torch.no_grad()
def observed_tokens(encoder: "SupervisedOracleEncoder", images: torch.Tensor) -> list[tuple[int, int]]:
    """(tokens entering attention, tokens entering the MLP) of every block, prefix included, eval mode."""
    seen: list[list[int]] = [[0, 0] for _ in encoder.blocks]
    handles = []
    for i, blk in enumerate(encoder.blocks):
        handles.append(blk.norm1.register_forward_pre_hook(lambda _m, a, i=i: seen[i].__setitem__(0, a[0].shape[1])))
        handles.append(blk.norm2.register_forward_pre_hook(lambda _m, a, i=i: seen[i].__setitem__(1, a[0].shape[1])))
    was = encoder.training
    encoder.eval()
    try:
        encoder(images)
    finally:
        encoder.train(was)
        for h in handles:
            h.remove()
    return [tuple(x) for x in seen]


def _lin(m: nn.Module) -> int:
    m = getattr(m, "base_layer", m)
    return m.in_features * m.out_features


def analytic_gmacs(encoder: "SupervisedOracleEncoder", tokens: list[tuple[int, int]]) -> dict[str, float]:
    """Analytic MACs per tile on the observed token schedule, same conventions as token_baselines.arm_macs
    (base Linear layers + 2*T^2*width attention + patch embedding + attentional pooler + scorer overheads)."""
    from src.models.tile.token_baselines import patch_embed_macs, pooler_macs

    macs = patch_embed_macs(encoder.adapter, encoder.n_patches)
    for blk, (t_in, t_out) in zip(encoder.blocks, tokens):
        width = blk.attn.num_heads * blk.attn.head_dim
        macs += t_in * (_lin(blk.attn.qkv) + _lin(blk.attn.proj)) + 2.0 * t_in * t_in * width
        macs += t_out * (_lin(blk.mlp.fc1) + _lin(blk.mlp.fc2))
    macs += pooler_macs(encoder.pooler, tokens[-1][1])
    scorer = 0.0
    if encoder.spec.method == "dynamicvit":
        for pred, loc in zip(encoder.predictors, encoder.locations):
            n = tokens[loc][0] - encoder.prefix
            scorer += n * sum(_lin(m) for m in pred.modules() if isinstance(m, nn.Linear))
    elif encoder.spec.method == "cropr":
        for i in range(len(encoder.cropr)):
            scorer += tokens[i][1] * encoder.embed_dim  # query . keys on the block output
    elif encoder.spec.method == "dyt":
        for (t_in, _), ad, dp in zip(tokens, encoder.adapters, encoder.dispatchers):
            scorer += t_in * (_lin(ad.down_proj) + _lin(ad.up_proj) + _lin(dp))
    elif encoder.spec.method == "diffrate":
        for blk, (t_in, t_out), pm in zip(encoder.blocks, tokens, encoder.prune_proxies):
            kept = min(pm.kept(), t_in)
            if t_out < kept:  # cosine-similarity matching of (kept - t_out) sources against t_out targets
                scorer += (kept - t_out) * t_out * encoder.embed_dim
    return {"gmacs_analytic": (macs + scorer) / 1e9, "scorer_gmacs": scorer / 1e9}


def realised_tokens(encoder: SupervisedOracleEncoder) -> list[int]:
    """Patch tokens entering every block in eval mode (deterministic per configuration)."""
    n = encoder.n_patches
    out = []
    spec = encoder.spec
    if spec.method == "dynamicvit":
        stage = 0
        for i in range(encoder.depth):
            if i in encoder.locations:
                n = int(encoder.n_patches * encoder.keep_ratios[stage])
                stage += 1
            out.append(n)
    elif spec.method == "evit_ft":
        for i in range(encoder.depth):
            out.append(n)  # attention of block i runs on n tokens; the MLP on the reduced set
            if i in encoder.locations:
                left = math.ceil(spec.keep_rate * n)
                n = left + 1 if left < n else n
    elif spec.method == "cropr":
        t = n + encoder.prefix
        for i in range(encoder.depth):
            if spec.llf and i == encoder.depth - 1:
                t = n + encoder.prefix
            out.append(t - encoder.prefix)
            if i < len(encoder.cropr):
                t -= encoder.cropr_schedule[i]
    elif spec.method == "dyt":
        out = [n] * encoder.depth  # attention always on every token; MLP tokens are data-dependent
    else:
        prune, merge = encoder.diffrate_kept()
        t = n + encoder.prefix
        for i in range(encoder.depth):
            out.append(t - encoder.prefix)
            t = min(t, prune[i], merge[i])
    return out

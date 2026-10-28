"""ToMe + Head-wise Attention Correction (HAC), statistical variant S-HAC (EVALUATION-ONLY competitor).

Ichikawa, Motomura, Chu, Fujiki. *Efficient Vision Transformers via Token Merging with Head-wise Attention
Correction*. WACV 2026. Official code: https://github.com/ychikawa/HAC-ToMe
@ fe41cba9e13bdef544cb466815c5145bb0104030 (``models/algo/tome_SHAC.py``, ``engine.calibrate``,
``main.r2schedule``). The repository has NO licence file, so nothing is copied: the behaviour below is
re-implemented from the paper (Sec. 4.1, Eq. 21; Sec. 5.1) and checked line by line against that commit.

Label-free and training-free: S-HAC has no learnable parameter. It needs a one-off *calibration* pass on
unlabelled images (the paper: 10 % of the ImageNet train set; labels unused) that measures, per block and
per head, the expected attention distortion E[D^(h)] of a merged token with itself. CONCH weights stay
frozen. (L-HAC, the learned variant, is NOT implemented here: it trains per-head MLPs with CE on labels.)

Per block l (exactly the official ``CustomBlock`` order, every block, constant ``r`` per block):

1. attention with ToMe proportional attention (``+ log s`` on the keys) and, for l >= 1 and S-HAC only,
   ``+ E[D_l^(h)]`` on the *diagonal* entries of the tokens that received a merge in block l-1 (Eq. 21);
2. attention residual;
3. ToMe bipartite soft matching on the head-mean keys of this block, ``r_l = T_l - kept_l`` tokens of set A
   (even positions) merged into set B (odd positions) by size-weighted average (``merge_wavg``); the
   prefix (CLS) token is protected; kept_l follows ``r2schedule`` (``min(r, (T-1)//2)`` per block);
4. MLP residual.

Calibration (``mode="calib"``, the official ``model.train()`` pass of ``engine.calibrate``): for every
matched pair, src0/dst0 = the two tokens before merging and dst1 = their merged token (all after the
attention residual of block l) are also sent through the MLP residual of block l and, in block l+1, the
distortion is ``q(src0).k(dst0)/sqrt(d) - q(dst1).k(dst1)/sqrt(d)`` per head (norm1 + qkv of block l+1),
averaged over pairs and batch; the per-block statistic is the running mean of those batch means, and the
batch's own measurement is applied as the correction during the calibration forward (as in the official
code). NOTE: the official ``measure_skew`` concatenates ``attn_dist0`` with itself, so only the
``q(src).k(dst)`` direction is used; ``symmetric=False`` (default) reproduces that, ``True`` uses both.

``mode="tome"`` is the paired control: identical merging + proportional attention, no correction
(the paper's "Prop Attn" row). The CONCH v1.5 attentional pooler receives the log-size key bias (ToMe
convention, as in ``token_baselines`` / ``supervised_oracles``); it has no self-attention diagonal, so no
HAC term there.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

MODES = ("tome", "shac", "calib")


def r_schedule(r: int, num_tokens: int, depth: int, num_protected: int = 1) -> list[int]:
    """Tokens left after each block (official ``main.r2schedule``)."""
    out, cur = [], int(num_tokens)
    for _ in range(depth):
        cur -= min(int(r), (cur - num_protected) // 2)
        out.append(cur)
    return out


def scaled_r(r_ref: int, n_patches: int, n_ref: int = 196) -> int:
    """Rescale a per-block r defined for ``n_ref`` patches (224 px, ViT/16) to ``n_patches``."""
    return int(round(r_ref * n_patches / n_ref))


def bipartite_soft_matching(metric: torch.Tensor, r: int, protected: int = 1):
    """ToMe bipartite matching (official ``bipartite_soft_matching``), first ``protected`` tokens never merged.

    Returns (unm_idx, src_idx, dst_idx), each [B, *, 1], indexing set A (even) / set B (odd).
    """
    with torch.no_grad():
        metric = metric / metric.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        a, b = metric[..., ::2, :], metric[..., 1::2, :]
        scores = a @ b.transpose(-1, -2)
        if protected:
            scores[..., : (protected + 1) // 2, :] = -math.inf  # prefix tokens at even positions (set A)
            scores[..., :, : protected // 2] = -math.inf  # prefix tokens at odd positions (set B)
        node_max, node_idx = scores.max(dim=-1)
        edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]
        unm_idx = edge_idx[..., r:, :]
        src_idx = edge_idx[..., :r, :]
        dst_idx = node_idx[..., None].gather(dim=-2, index=src_idx)
        if protected:
            unm_idx = unm_idx.sort(dim=1)[0]  # keep the CLS token first
    return unm_idx, src_idx, dst_idx


def _merge(x: torch.Tensor, idx, mode: str = "sum") -> torch.Tensor:
    unm_idx, src_idx, dst_idx = idx
    src, dst = x[..., ::2, :], x[..., 1::2, :]
    n, t1, c = src.shape
    r = src_idx.shape[1]
    unm = src.gather(dim=-2, index=unm_idx.expand(n, t1 - r, c))
    src = src.gather(dim=-2, index=src_idx.expand(n, r, c))
    dst = dst.scatter_reduce(-2, dst_idx.expand(n, r, c), src, reduce=mode)
    return torch.cat([unm, dst], dim=1)


def merge_wavg(x: torch.Tensor, size: torch.Tensor, idx, *, want_pairs: bool = False):
    """Size-weighted merge. Returns (x', size', merge_flag[B,T',1], pairs (src0, dst0, dst1) | None)."""
    unm_idx, src_idx, dst_idx = idx
    flag = _merge(torch.ones_like(size), idx, "sum")
    merge_flag = (flag != 1).to(x.dtype)
    x_sum = _merge(x * size, idx, "sum")
    new_size = _merge(size, idx, "sum")
    out = x_sum / new_size
    pairs = None
    if want_pairs:
        n, _, c = x.shape
        r = src_idx.shape[1]
        src0 = x[..., ::2, :].gather(dim=-2, index=src_idx.expand(n, r, c))
        dst0 = x[..., 1::2, :].gather(dim=-2, index=dst_idx.expand(n, r, c))
        t_unm = unm_idx.shape[1]
        merged_dst = out[:, t_unm:]
        dst1 = merged_dst.gather(dim=-2, index=dst_idx.expand(n, r, c))
        pairs = (src0, dst0, dst1)
    return out, new_size, merge_flag, pairs


def _ident(block: nn.Module, name: str) -> nn.Module:
    module = getattr(block, name, None)
    return nn.Identity() if module is None else module


def _qkv(attn: nn.Module, x: torch.Tensor):
    b, t, c = x.shape
    qkv = attn.qkv(x).reshape(b, t, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q = getattr(attn, "q_norm", nn.Identity())(q)
    k = getattr(attn, "k_norm", nn.Identity())(k)
    return q, k, v


def hac_attention(attn: nn.Module, x: torch.Tensor, size: torch.Tensor | None,
                  merge_flag: torch.Tensor | None, distortion: torch.Tensor | None):
    """timm Attention + proportional attention + S-HAC diagonal correction. Returns (out, head-mean keys)."""
    b, t, c = x.shape
    q, k, v = _qkv(attn, x)
    mask = None
    if size is not None:
        mask = size.clamp_min(1e-6).log()[:, None, None, :, 0].to(q.dtype)  # [B,1,1,T]
    if merge_flag is not None and distortion is not None:
        diag = merge_flag[:, None, :, 0].to(torch.float32) * distortion.to(torch.float32).reshape(1, -1, 1)
        eye = torch.diag_embed(diag).to(q.dtype)  # [B,H,T,T], only diagonal of merged tokens is non-zero
        mask = eye if mask is None else eye + mask
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    out = out.transpose(1, 2).reshape(b, t, c)
    norm = getattr(attn, "norm", None)
    if isinstance(norm, nn.Module):
        out = norm(out)
    return attn.proj_drop(attn.proj(out)), k.mean(dim=1)


def pair_distortion(block: nn.Module, src0: torch.Tensor, dst0: torch.Tensor, dst1: torch.Tensor,
                    symmetric: bool = False) -> torch.Tensor:
    """Mean attention distortion per head [H] (official ``MHSA.measure_skew``) with this block's norm1+qkv."""
    attn = block.attn
    q_s, k_s, _ = _qkv(attn, block.norm1(src0))
    q_d, k_d, _ = _qkv(attn, block.norm1(dst0))
    q_m, k_m, _ = _qkv(attn, block.norm1(dst1))
    scale = attn.head_dim ** -0.5
    qk1 = (q_m.float() * k_m.float()).sum(-1) * scale  # [B,H,r]
    d0 = (q_s.float() * k_d.float()).sum(-1) * scale - qk1
    if symmetric:
        d1 = (q_d.float() * k_s.float()).sum(-1) * scale - qk1
        return torch.cat([d0, d1], dim=-1).mean(dim=(0, 2))
    return d0.mean(dim=(0, 2))


class _BlocksRunner(nn.Module):
    def __init__(self, owner: "HACToMeEncoder") -> None:
        super().__init__()
        object.__setattr__(self, "_owner", owner)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._owner._run_blocks(x)


class HACToMeEncoder(nn.Module):
    """Frozen tile FM with per-block ToMe (constant r) and optional S-HAC correction.

    ``backbone`` is the module whose call returns what ``pooled_embedding`` expects (CONCH wrapper, or a
    PEFT model with adapters disabled by the caller); ``adapter`` a ``ThunderBackboneAdapter`` of it.
    """

    def __init__(self, backbone: nn.Module, adapter: Any, *, r: int, mode: str = "shac",
                 symmetric: bool = False) -> None:
        super().__init__()
        if mode not in ("tome", "shac"):
            raise ValueError(f"mode must be 'tome' or 'shac', got {mode!r}")
        self.backbone = backbone
        self.adapter = adapter
        self.mode = mode
        self.r = int(r)
        self.symmetric = bool(symmetric)
        self.prefix = int(adapter.num_prefix_tokens)
        if self.prefix != 1:  # official layout: CLS at position 0 (set A row 0), kept first by the unm sort
            raise NotImplementedError("HAC-ToMe port supports exactly one prefix (CLS) token")
        self.n_patches = int(adapter.n_patches)
        object.__setattr__(self, "_blocks", list(adapter.get_blocks()))
        self.depth = len(self._blocks)
        self.heads = int(self._blocks[0].attn.num_heads)
        self.schedule = r_schedule(self.r, self.n_patches + self.prefix, self.depth, self.prefix)
        self.register_buffer("distortion_sum", torch.zeros(self.depth, self.heads, dtype=torch.float64))
        self.register_buffer("distortion_count", torch.zeros(self.depth, dtype=torch.float64))
        from src.models.tile.token_baselines import find_attentional_pooler

        self.pooler = find_attentional_pooler(backbone)
        self._runner = _BlocksRunner(self)
        self._state: dict[str, Any] = {}
        self._calibrating = False
        for p in backbone.parameters():
            p.requires_grad_(False)

    @property
    def blocks(self) -> list[nn.Module]:
        return self._blocks

    @property
    def trunk(self) -> nn.Module:
        return self.adapter.model

    @property
    def calibrated(self) -> bool:
        return bool((self.distortion_count[1:] > 0).all()) if self.depth > 1 else True

    def distortion(self) -> torch.Tensor:
        """E[D_l^(h)] [depth, H]; zeros where never measured (official: zeros if running_stats empty)."""
        return (self.distortion_sum / self.distortion_count.clamp_min(1)[:, None]).float()

    def calibration_state(self) -> dict[str, Any]:
        return {"r": self.r, "schedule": list(self.schedule), "symmetric": self.symmetric,
                "distortion_sum": self.distortion_sum.cpu(), "distortion_count": self.distortion_count.cpu()}

    def load_calibration(self, state: dict[str, Any]) -> None:
        if int(state["r"]) != self.r or list(state["schedule"]) != list(self.schedule):
            raise ValueError(f"calibration for r={state['r']} {state['schedule'][:4]}... != encoder r={self.r}")
        if bool(state.get("symmetric", False)) != self.symmetric:
            raise ValueError("calibration symmetric flag differs")
        self.distortion_sum.copy_(state["distortion_sum"])
        self.distortion_count.copy_(state["distortion_count"])

    # -- plumbing -------------------------------------------------------------------------
    @contextmanager
    def _patched(self) -> Iterator[None]:
        from src.models.tile.supervised_oracles import _policy_pooler_forward

        trunk = self.trunk
        original = trunk.blocks
        trunk._modules["blocks"] = self._runner
        pooler_forward = None
        if self.pooler is not None:
            pooler_forward = self.pooler.forward
            self.pooler.forward = _policy_pooler_forward(self.pooler, self._state)
        try:
            yield
        finally:
            trunk._modules["blocks"] = original
            if pooler_forward is not None:
                self.pooler.forward = pooler_forward

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        from src.models.online_tile_eaf import pooled_embedding

        self._state.clear()
        self._state.update(size=None, policy=None, tokens=[])
        with self._patched():
            return pooled_embedding(self.backbone(images))

    @torch.no_grad()
    def calibrate(self, images: torch.Tensor) -> None:
        """One calibration batch (unlabelled images): accumulates E[D] per block and head."""
        if self.mode != "shac":
            raise RuntimeError("only S-HAC encoders are calibrated")
        self._calibrating = True
        try:
            self.forward(images)
        finally:
            self._calibrating = False

    # -- the trunk -------------------------------------------------------------------------
    def _run_blocks(self, x: torch.Tensor) -> torch.Tensor:
        calib = self._calibrating
        size = torch.ones(x.shape[0], x.shape[1], 1, device=x.device, dtype=x.dtype)
        merge_flag, pairs = None, None
        table = self.distortion().to(x.device)
        record = self._state["tokens"]
        for i, blk in enumerate(self.blocks):
            distortion = None
            if self.mode == "shac" and i >= 1 and merge_flag is not None:
                if calib:
                    distortion = pair_distortion(blk, *pairs, symmetric=self.symmetric) if pairs else None
                    if distortion is not None:
                        self.distortion_sum[i] += distortion.double()
                        self.distortion_count[i] += 1
                else:
                    distortion = table[i]
            t_in = x.shape[1]
            out, metric = hac_attention(blk.attn, blk.norm1(x), size, merge_flag, distortion)
            x = x + _ident(blk, "drop_path1")(_ident(blk, "ls1")(out))
            r = x.shape[1] - self.schedule[i]
            merge_flag, pairs = None, None
            if r > 0:
                idx = bipartite_soft_matching(metric, r, self.prefix)
                x, size, merge_flag, pairs = merge_wavg(x, size, idx, want_pairs=calib)
            mlp = lambda t: t + _ident(blk, "drop_path2")(_ident(blk, "ls2")(blk.mlp(blk.norm2(t))))  # noqa: E731
            x = mlp(x)
            if pairs is not None and i <= self.depth - 2:
                pairs = tuple(mlp(p) for p in pairs)
            record.append((t_in, x.shape[1]))
        self._state["size"] = size[..., 0]
        return x


# --------------------------------------------------------------------------------------
# Compute
# --------------------------------------------------------------------------------------


def token_schedule(enc: HACToMeEncoder) -> list[tuple[int, int]]:
    """(tokens entering attention, tokens entering the MLP) of every block, prefix included."""
    out, t = [], enc.n_patches + enc.prefix
    for kept in enc.schedule:
        out.append((t, kept))
        t = kept
    return out


def analytic_gmacs(enc: HACToMeEncoder) -> dict[str, float]:
    """Same conventions as ``supervised_oracles.analytic_gmacs`` / ``token_baselines.arm_macs``;
    scorer = ToMe matching (T/2)^2 * head_dim per block (as ``arm_macs`` for tome)."""
    from src.models.tile.supervised_oracles import _lin
    from src.models.tile.token_baselines import patch_embed_macs, pooler_macs

    sched = token_schedule(enc)
    macs = patch_embed_macs(enc.adapter, enc.n_patches)
    scorer = 0.0
    for blk, (t_in, t_out) in zip(enc.blocks, sched):
        width = blk.attn.num_heads * blk.attn.head_dim
        macs += t_in * (_lin(blk.attn.qkv) + _lin(blk.attn.proj)) + 2.0 * t_in * t_in * width
        macs += t_out * (_lin(blk.mlp.fc1) + _lin(blk.mlp.fc2))
        if t_out < t_in:
            scorer += (t_in / 2) * (t_in / 2) * blk.attn.head_dim
    macs += pooler_macs(enc.pooler, sched[-1][1])
    return {"gmacs_analytic": (macs + scorer) / 1e9, "scorer_gmacs": scorer / 1e9,
            "mean_patch_tokens_attn": sum(t for t, _ in sched) / len(sched) - enc.prefix}

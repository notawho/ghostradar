"""Factorized Spatio-Temporal Flow Matching DiT (~14.0M params) with AdaLN-Zero."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch import nn

from ghostradar.config import (
    AGENT_FEAT_DIM,
    DUST2_SITE_A_WORLD,
    DUST2_SITE_B_WORLD,
    FEAT_ALIVE,
    FEAT_NX,
    FEAT_NY,
    FEAT_VX,
    FEAT_VY,
    GLOBAL_DIM,
    NUM_AGENTS,
    NUM_UTILITY_SLOTS,
    PRED_DIM,
    T_HIST,
    T_PRED,
    UTILITY_SLOT_DIM,
    world_to_norm,
)

HIST_INPUT_DIM = AGENT_FEAT_DIM + 1  # 14 agent features + is_observed channel
_PRED_INDICES = (FEAT_NX, FEAT_NY, FEAT_VX, FEAT_VY)
_SITE_A_NORM = tuple(float(v) for v in world_to_norm(*DUST2_SITE_A_WORLD))
_SITE_B_NORM = tuple(float(v) for v in world_to_norm(*DUST2_SITE_B_WORLD))


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_wall_penalty_field(
    walkable_mask: np.ndarray | torch.Tensor,
    dist_norm_px: float = 16.0,
) -> torch.Tensor:
    """Build smooth float32 [H, W] distance-into-wall penalty field from binary walkable_mask."""
    if isinstance(walkable_mask, torch.Tensor):
        mask_np = walkable_mask.detach().cpu().numpy()
    else:
        mask_np = np.asarray(walkable_mask)
    is_wall = mask_np <= 0
    if not np.any(is_wall):
        return torch.zeros(mask_np.shape[:2], dtype=torch.float32)
    dist_px = ndimage.distance_transform_edt(is_wall)
    penalty = (dist_px / max(dist_norm_px, 1.0)).astype(np.float32)
    return torch.from_numpy(penalty)


def bilinear_sample_2d(
    field_2d: torch.Tensor,
    nx: torch.Tensor,
    ny: torch.Tensor,
) -> torch.Tensor:
    """Differentiable pure-PyTorch bilinear lookup on field_2d[iy, ix] for nx, ny in [-1, 1].

    Uses standard tensor gathers rather than grid_sample so gradients work identically across
    CPU, Apple M1 MPS (float32), and NVIDIA CUDA without MPS kernel fallback issues.
    """
    h, w = field_2d.shape
    field_f = field_2d.to(device=nx.device, dtype=torch.float32)
    nx_f = nx.float()
    ny_f = ny.float()

    gx = ((nx_f + 1.0) * 0.5 * w - 0.5).clamp(0.0, float(w - 1) - 1e-5)
    gy = ((ny_f + 1.0) * 0.5 * h - 0.5).clamp(0.0, float(h - 1) - 1e-5)

    x0 = torch.floor(gx).long()
    y0 = torch.floor(gy).long()
    x1 = (x0 + 1).clamp(max=w - 1)
    y1 = (y0 + 1).clamp(max=h - 1)

    wx = gx - x0.float()
    wy = gy - y0.float()

    v00 = field_f[y0, x0]
    v01 = field_f[y0, x1]
    v10 = field_f[y1, x0]
    v11 = field_f[y1, x1]

    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    return top * (1.0 - wy) + bot * wy


class Fourier2DEmbedding(nn.Module):
    """Multi-frequency sinusoidal 2D coordinate embedding for Dust II map geometry."""

    def __init__(self, num_bands: int = 6) -> None:
        super().__init__()
        self.num_bands = num_bands
        freqs = (2.0 ** torch.arange(num_bands, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)
        self.out_dim = 2 + 4 * num_bands

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        freqs = self.freqs.to(dtype=xy.dtype, device=xy.device)
        angles = xy.unsqueeze(-1) * freqs  # [..., 2, B]
        sin_feat = torch.sin(angles).flatten(-2)
        cos_feat = torch.cos(angles).flatten(-2)
        return torch.cat([xy, sin_feat, cos_feat], dim=-1)


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal flow-matching time tau in [0, 1] embedding with MLP projection."""

    def __init__(self, embed_dim: int, cond_dim: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        half = self.embed_dim // 2
        tau_f = tau.float().view(-1, 1)
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=tau.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = tau_f * 1000.0 * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.embed_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        param_dtype = self.mlp[0].weight.dtype
        return self.mlp(emb.to(dtype=param_dtype))


class FusedSelfAttention(nn.Module):
    """Multi-head self-attention backed by F.scaled_dot_product_attention."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.proj = nn.Linear(d_model, d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.proj(out)


class FusedCrossAttention(nn.Module):
    """Multi-head cross-attention supporting pre-projected context (K, V) caching."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=True)
        self.proj = nn.Linear(d_model, d_model, bias=True)

    def project_kv(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project [..., L_kv, D] into ([..., H, L_kv, Dh], [..., H, L_kv, Dh])."""
        *lead, kv_len, _ = context.shape
        kv = self.kv_proj(context).view(*lead, kv_len, 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=-3)
        return k.transpose(-3, -2), v.transpose(-3, -2)

    def forward_cached(
        self,
        x: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """Cross-attend x [M, L_q, D] against pre-projected k, v [M, H, L_kv, Dh]."""
        bsz, q_len, d_model = x.shape
        q = self.q_proj(x).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, d_model)
        return self.proj(out)


class FeedForward(nn.Module):
    """Transformer MLP block using exact vectorized GELU."""

    def __init__(self, d_model: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        hidden = d_model * mlp_ratio
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HistoryEncoderBlock(nn.Module):
    """Factorized Temporal + Social Transformer encoder block for 4-second history."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.t_norm1 = nn.LayerNorm(d_model)
        self.t_attn = FusedSelfAttention(d_model, n_heads)
        self.t_norm2 = nn.LayerNorm(d_model)
        self.t_mlp = FeedForward(d_model, mlp_ratio)

        self.s_norm1 = nn.LayerNorm(d_model)
        self.s_attn = FusedSelfAttention(d_model, n_heads)
        self.s_norm2 = nn.LayerNorm(d_model)
        self.s_mlp = FeedForward(d_model, mlp_ratio)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        bsz, t_len, n_agents, d_model = h.shape

        ht = h.permute(0, 2, 1, 3).reshape(bsz * n_agents, t_len, d_model)
        ht = ht + self.t_attn(self.t_norm1(ht))
        ht = ht + self.t_mlp(self.t_norm2(ht))
        h = ht.view(bsz, n_agents, t_len, d_model).permute(0, 2, 1, 3)

        hs = h.reshape(bsz * t_len, n_agents, d_model)
        hs = hs + self.s_attn(self.s_norm1(hs))
        hs = hs + self.s_mlp(self.s_norm2(hs))
        return hs.view(bsz, t_len, n_agents, d_model)


class FactorizedDiTBlock(nn.Module):
    """Alternating Temporal + Social Attention DiT block with AdaLN-Zero modulation."""

    def __init__(self, d_model: int, n_heads: int, cond_dim: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        # Temporal sub-block (across T_pred=33 per agent)
        self.t_norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.t_self_attn = FusedSelfAttention(d_model, n_heads)
        self.t_norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.t_cross_attn = FusedCrossAttention(d_model, n_heads)
        self.t_norm3 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.t_mlp = FeedForward(d_model, mlp_ratio)
        self.t_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 9 * d_model, bias=True),
        )

        # Social sub-block (across N=10 agents per timestep)
        self.s_norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.s_self_attn = FusedSelfAttention(d_model, n_heads)
        self.s_norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.s_cross_attn = FusedCrossAttention(d_model, n_heads)
        self.s_norm3 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.s_mlp = FeedForward(d_model, mlp_ratio)
        self.s_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 9 * d_model, bias=True),
        )

        # AdaLN-Zero initialization
        nn.init.zeros_(self.t_adaLN[1].weight)
        nn.init.zeros_(self.t_adaLN[1].bias)
        nn.init.zeros_(self.s_adaLN[1].weight)
        nn.init.zeros_(self.s_adaLN[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond_b: torch.Tensor,
        hist_kv: tuple[torch.Tensor, torch.Tensor],
        tac_kv: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Run Temporal + Social DiT block, broadcasting scene-level conditioning across K samples.

        Args:
            x: [B * K, T, N, D]
            cond_b: [B, T, N, cond_dim]
            hist_kv: ([B, N, H, T_hist, Dh], [B, N, H, T_hist, Dh])
            tac_kv: ([B, H, M_tac, Dh], [B, H, M_tac, Dh])
        """
        bk, t_len, n_agents, d_model = x.shape
        b_scene = cond_b.shape[0]
        k_samples = bk // b_scene

        # 1. Temporal Sub-Block ([B * K * N, T, D])
        # Compute AdaLN once per scene [B, N, T, 9*D], then broadcast across K samples
        t_mod_b = self.t_adaLN(cond_b).permute(0, 2, 1, 3)  # [B, N, T, 9*D]
        if k_samples > 1:
            t_mod = (
                t_mod_b.unsqueeze(1)
                .expand(b_scene, k_samples, n_agents, t_len, 9 * d_model)
                .reshape(bk * n_agents, t_len, 9 * d_model)
            )
        else:
            t_mod = t_mod_b.reshape(bk * n_agents, t_len, 9 * d_model)
        sh_sa, sc_sa, gt_sa, sh_ca, sc_ca, gt_ca, sh_ff, sc_ff, gt_ff = t_mod.chunk(9, dim=-1)

        hk_b, hv_b = hist_kv
        n_heads, t_hist, head_dim = hk_b.shape[2], hk_b.shape[3], hk_b.shape[4]
        if k_samples > 1:
            hk = hk_b.unsqueeze(1).expand(b_scene, k_samples, n_agents, n_heads, t_hist, head_dim)
            hv = hv_b.unsqueeze(1).expand(b_scene, k_samples, n_agents, n_heads, t_hist, head_dim)
        else:
            hk, hv = hk_b, hv_b
        hk_flat = hk.reshape(bk * n_agents, n_heads, t_hist, head_dim)
        hv_flat = hv.reshape(bk * n_agents, n_heads, t_hist, head_dim)

        xt = x.permute(0, 2, 1, 3).reshape(bk * n_agents, t_len, d_model)
        xt = xt + gt_sa * self.t_self_attn(_modulate(self.t_norm1(xt), sh_sa, sc_sa))
        xt = xt + gt_ca * self.t_cross_attn.forward_cached(
            _modulate(self.t_norm2(xt), sh_ca, sc_ca), hk_flat, hv_flat
        )
        xt = xt + gt_ff * self.t_mlp(_modulate(self.t_norm3(xt), sh_ff, sc_ff))
        x = xt.view(bk, n_agents, t_len, d_model).permute(0, 2, 1, 3)

        # 2. Social Sub-Block ([B * K * T, N, D])
        s_mod_b = self.s_adaLN(cond_b)  # [B, T, N, 9*D]
        if k_samples > 1:
            s_mod = (
                s_mod_b.unsqueeze(1)
                .expand(b_scene, k_samples, t_len, n_agents, 9 * d_model)
                .reshape(bk * t_len, n_agents, 9 * d_model)
            )
        else:
            s_mod = s_mod_b.reshape(bk * t_len, n_agents, 9 * d_model)
        sh_sa, sc_sa, gt_sa, sh_ca, sc_ca, gt_ca, sh_ff, sc_ff, gt_ff = s_mod.chunk(9, dim=-1)

        tk_b, tv_b = tac_kv
        m_tac = tk_b.shape[2]
        tk_exp = (
            tk_b.view(b_scene, 1, 1, n_heads, m_tac, head_dim)
            .expand(b_scene, k_samples, t_len, n_heads, m_tac, head_dim)
            .reshape(bk * t_len, n_heads, m_tac, head_dim)
        )
        tv_exp = (
            tv_b.view(b_scene, 1, 1, n_heads, m_tac, head_dim)
            .expand(b_scene, k_samples, t_len, n_heads, m_tac, head_dim)
            .reshape(bk * t_len, n_heads, m_tac, head_dim)
        )

        xs = x.reshape(bk * t_len, n_agents, d_model)
        xs = xs + gt_sa * self.s_self_attn(_modulate(self.s_norm1(xs), sh_sa, sc_sa))
        xs = xs + gt_ca * self.s_cross_attn.forward_cached(
            _modulate(self.s_norm2(xs), sh_ca, sc_ca), tk_exp, tv_exp
        )
        xs = xs + gt_ff * self.s_mlp(_modulate(self.s_norm3(xs), sh_ff, sc_ff))
        return xs.view(bk, t_len, n_agents, d_model)


class DiTFinalLayer(nn.Module):
    """AdaLN-Zero final output projection to velocity field [B*K, 33, 10, 4]."""

    def __init__(self, d_model: int, cond_dim: int, out_dim: int = PRED_DIM) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 2 * d_model, bias=True),
        )
        self.proj = nn.Linear(d_model, out_dim, bias=True)

        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond_b: torch.Tensor) -> torch.Tensor:
        bk, t_len, n_agents, d_model = x.shape
        b_scene = cond_b.shape[0]
        k_samples = bk // b_scene
        mod_b = self.adaLN(cond_b)
        if k_samples > 1:
            mod = mod_b.unsqueeze(1).expand(b_scene, k_samples, t_len, n_agents, 2 * d_model).reshape(
                bk, t_len, n_agents, 2 * d_model
            )
        else:
            mod = mod_b
        shift, scale = mod.chunk(2, dim=-1)
        return self.proj(_modulate(self.norm(x), shift, scale))


@dataclass
class EncodedContext:
    """Cached history, tactical conditioning, and pre-projected cross-attention K/V tensors."""

    agent_hist_tokens: torch.Tensor  # [B, N, T_hist, D]
    tactical_tokens: torch.Tensor  # [B, 14, D]
    agent_cond: torch.Tensor  # [B, 1, N, cond_dim]
    cond_last: torch.Tensor  # [B, 16]
    obs_t0: torch.Tensor  # [B, N]
    alive_t0: torch.Tensor  # [B, N]
    pos_t0: torch.Tensor  # [B, N, 2]
    vel_t0: torch.Tensor  # [B, N, 2]
    hist_kv_cache: list[tuple[torch.Tensor, torch.Tensor]]
    tac_kv_cache: list[tuple[torch.Tensor, torch.Tensor]]


def _compute_spatial_tactical_features(
    xy: torch.Tensor,
    cond_last_b: torch.Tensor,
) -> torch.Tensor:
    """Compute geometric offsets & RBF proximity from xy [B*K, T, N, 2] to smokes, bomb, sites."""
    bk, t_len, n_agents, _ = xy.shape
    b_scene = cond_last_b.shape[0]
    k_samples = bk // b_scene
    xy_5d = xy.view(b_scene, k_samples, t_len, n_agents, 2)
    nx = xy_5d[..., 0]
    ny = xy_5d[..., 1]
    feats: list[torch.Tensor] = []

    smoke_sigma_sq = 2.0 * (0.085**2)
    for slot_i in range(NUM_UTILITY_SLOTS):
        base = 4 + slot_i * UTILITY_SLOT_DIM
        active = cond_last_b[:, base].view(b_scene, 1, 1, 1)
        is_smoke = cond_last_b[:, base + 1].view(b_scene, 1, 1, 1)
        ux = cond_last_b[:, base + 2].view(b_scene, 1, 1, 1)
        uy = cond_last_b[:, base + 3].view(b_scene, 1, 1, 1)

        dx = (nx - ux) * active
        dy = (ny - uy) * active
        dist_sq = (nx - ux).pow(2) + (ny - uy).pow(2)
        prox = active * torch.exp(-dist_sq / smoke_sigma_sq)
        smoke_prox = prox * is_smoke
        molo_prox = prox * (1.0 - is_smoke)
        feats.extend([dx, dy, smoke_prox, molo_prox])

    planted = cond_last_b[:, 1].view(b_scene, 1, 1, 1)
    bx = cond_last_b[:, 2].view(b_scene, 1, 1, 1)
    by = cond_last_b[:, 3].view(b_scene, 1, 1, 1)
    bdx = (nx - bx) * planted
    bdy = (ny - by) * planted
    b_prox = planted * torch.exp(-((nx - bx).pow(2) + (ny - by).pow(2)) / (2.0 * 0.16**2))
    feats.extend([bdx, bdy, b_prox])

    sa_x, sa_y = _SITE_A_NORM
    sb_x, sb_y = _SITE_B_NORM
    site_sigma_sq = 2.0 * (0.25**2)
    sa_prox = torch.exp(-((nx - sa_x).pow(2) + (ny - sa_y).pow(2)) / site_sigma_sq)
    sb_prox = torch.exp(-((nx - sb_x).pow(2) + (ny - sb_y).pow(2)) / site_sigma_sq)
    feats.extend([nx - sa_x, ny - sa_y, sa_prox, sb_prox])

    return torch.stack(feats, dim=-1).view(bk, t_len, n_agents, 19)


class FlowMatchingDiT(nn.Module):
    """~14.0M-parameter Factorized Temporal + Social Attention DiT for CS2 Fog-of-War."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        n_blocks: int = 6,
        cond_dim: int = 224,
        n_hist_layers: int = 2,
        mlp_ratio: int = 4,
        t_hist: int = T_HIST,
        t_pred: int = T_PRED,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_blocks = n_blocks
        self.cond_dim = cond_dim
        self.t_hist = t_hist
        self.t_pred = t_pred

        self.fourier2d = Fourier2DEmbedding(num_bands=6)  # 26 dims

        hist_in_dim = HIST_INPUT_DIM + self.fourier2d.out_dim + GLOBAL_DIM
        self.hist_in_proj = nn.Linear(hist_in_dim, d_model)
        self.agent_emb = nn.Embedding(NUM_AGENTS, d_model)
        self.team_emb = nn.Embedding(2, d_model)
        self.side_emb = nn.Embedding(3, d_model)
        self.hist_time_emb = nn.Parameter(torch.zeros(1, t_hist, 1, d_model))
        nn.init.normal_(self.hist_time_emb, std=0.02)

        self.hist_blocks = nn.ModuleList(
            [HistoryEncoderBlock(d_model, n_heads, mlp_ratio=mlp_ratio) for _ in range(n_hist_layers)]
        )
        self.hist_norm = nn.LayerNorm(d_model)

        self.agent_cond_proj = nn.Sequential(
            nn.Linear(2 * d_model + 2, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.bomb_token_proj = nn.Sequential(
            nn.Linear(4 + self.fourier2d.out_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.util_token_proj = nn.Sequential(
            nn.Linear(4 + self.fourier2d.out_dim + 3, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        traj_in_dim = PRED_DIM + self.fourier2d.out_dim + 19 + 6
        self.traj_in_proj = nn.Linear(traj_in_dim, d_model)
        self.pred_time_emb = nn.Parameter(torch.zeros(1, t_pred, 1, d_model))
        self.pred_time_cond = nn.Parameter(torch.zeros(1, t_pred, 1, cond_dim))
        nn.init.normal_(self.pred_time_emb, std=0.02)
        nn.init.normal_(self.pred_time_cond, std=0.02)

        self.tau_embed = SinusoidalTimeEmbedding(embed_dim=d_model, cond_dim=cond_dim)

        self.blocks = nn.ModuleList(
            [
                FactorizedDiTBlock(d_model, n_heads, cond_dim=cond_dim, mlp_ratio=mlp_ratio)
                for _ in range(n_blocks)
            ]
        )
        self.final_layer = DiTFinalLayer(d_model, cond_dim=cond_dim, out_dim=PRED_DIM)

    def encode_context(
        self,
        hist: torch.Tensor,
        obs_mask: torch.Tensor,
        cond: torch.Tensor,
        observer_side: torch.Tensor,
    ) -> EncodedContext:
        """Encode 4-second Fog-of-War history and pre-project cross-attention K/V caches once."""
        bsz, t_hist, n_agents, _ = hist.shape
        device = hist.device
        dtype = hist.dtype

        obs_f = obs_mask.to(dtype=dtype)
        hist_xy = hist[..., :2]
        hist_fourier = self.fourier2d(hist_xy) * obs_f.unsqueeze(-1)
        cond_exp = cond.unsqueeze(2).expand(bsz, t_hist, n_agents, GLOBAL_DIM)
        h_in = torch.cat([hist, hist_fourier, cond_exp], dim=-1)

        agent_ids = torch.arange(n_agents, device=device)
        team_ids = (agent_ids >= 5).long()

        h = self.hist_in_proj(h_in)
        h = h + self.hist_time_emb[:, :t_hist].to(dtype=h.dtype)
        h = h + self.agent_emb(agent_ids).view(1, 1, n_agents, self.d_model)
        h = h + self.team_emb(team_ids).view(1, 1, n_agents, self.d_model)
        h = h + self.side_emb(observer_side.long()).view(bsz, 1, 1, self.d_model)

        for blk in self.hist_blocks:
            h = blk(h)
        h = self.hist_norm(h)  # [B, T_hist, N, D]

        agent_hist_tokens = h.permute(0, 2, 1, 3).contiguous()  # [B, N, T_hist, D]
        h_last = h[:, -1]
        h_mean = h.mean(dim=1)

        obs_rate = obs_f.mean(dim=1).unsqueeze(-1)
        obs_t0 = obs_f[:, -1]
        alive_t0 = hist[:, -1, :, FEAT_ALIVE]

        agent_cond = self.agent_cond_proj(
            torch.cat([h_last, h_mean, obs_rate, obs_t0.unsqueeze(-1)], dim=-1)
        ).unsqueeze(1)  # [B, 1, N, cond_dim]

        cond_last = cond[:, -1]
        bomb_xy = cond_last[:, 2:4]
        bomb_fourier = self.fourier2d(bomb_xy) * cond_last[:, 1:2]
        bomb_tok = self.bomb_token_proj(torch.cat([cond_last[:, :4], bomb_fourier], dim=-1)).unsqueeze(1)

        util_toks: list[torch.Tensor] = []
        for slot_i in range(NUM_UTILITY_SLOTS):
            base = 4 + slot_i * UTILITY_SLOT_DIM
            u_slot = cond_last[:, base : base + 4]
            u_active = u_slot[:, 0:1]
            u_xy = u_slot[:, 2:4]
            u_fourier = self.fourier2d(u_xy) * u_active
            slot_onehot = F.one_hot(
                torch.full((bsz,), slot_i, device=device, dtype=torch.long),
                num_classes=NUM_UTILITY_SLOTS,
            ).to(dtype=dtype)
            util_toks.append(
                self.util_token_proj(torch.cat([u_slot, u_fourier, slot_onehot], dim=-1))
            )
        util_stack = torch.stack(util_toks, dim=1)
        tactical_tokens = torch.cat([h_last, bomb_tok, util_stack], dim=1)  # [B, 14, D]

        hist_kv_cache = [blk.t_cross_attn.project_kv(agent_hist_tokens) for blk in self.blocks]
        tac_kv_cache = [blk.s_cross_attn.project_kv(tactical_tokens) for blk in self.blocks]

        pos_t0 = hist[:, -1, :, :2] * obs_t0.unsqueeze(-1)
        vel_t0 = hist[:, -1, :, [FEAT_VX, FEAT_VY]] * obs_t0.unsqueeze(-1)

        return EncodedContext(
            agent_hist_tokens=agent_hist_tokens,
            tactical_tokens=tactical_tokens,
            agent_cond=agent_cond,
            cond_last=cond_last,
            obs_t0=obs_t0,
            alive_t0=alive_t0,
            pos_t0=pos_t0,
            vel_t0=vel_t0,
            hist_kv_cache=hist_kv_cache,
            tac_kv_cache=tac_kv_cache,
        )

    def denoise(
        self,
        y_tau: torch.Tensor,
        tau: torch.Tensor,
        ctx: EncodedContext,
    ) -> torch.Tensor:
        """Predict Rectified Flow velocity field v_theta [B*K, 33, 10, 4] from scene context [B]."""
        bk, t_pred, n_agents, _ = y_tau.shape
        b_scene = ctx.cond_last.shape[0]
        if bk % b_scene != 0:
            raise ValueError(f"y_tau batch {bk} must be a multiple of context batch {b_scene}")
        k_samples = bk // b_scene
        device = y_tau.device
        dtype = y_tau.dtype

        xy = y_tau[..., :2]
        fourier_xy = self.fourier2d(xy)
        spatial_tac = _compute_spatial_tactical_features(xy, ctx.cond_last.to(dtype=dtype))

        obs_b = ctx.obs_t0.to(dtype=dtype).view(b_scene, 1, 1, n_agents, 1)
        alive_b = ctx.alive_t0.to(dtype=dtype).view(b_scene, 1, 1, n_agents, 1)
        pos_b = ctx.pos_t0.to(dtype=dtype).view(b_scene, 1, 1, n_agents, 2)
        vel_b = ctx.vel_t0.to(dtype=dtype).view(b_scene, 1, 1, n_agents, 2)

        y_5d = y_tau.view(b_scene, k_samples, t_pred, n_agents, PRED_DIM)
        delta_pos = ((y_5d[..., :2] - pos_b) * obs_b).view(bk, t_pred, n_agents, 2)
        delta_vel = ((y_5d[..., 2:4] - vel_b) * obs_b).view(bk, t_pred, n_agents, 2)
        obs_exp = obs_b.expand(b_scene, k_samples, t_pred, n_agents, 1).reshape(bk, t_pred, n_agents, 1)
        alive_exp = alive_b.expand(b_scene, k_samples, t_pred, n_agents, 1).reshape(bk, t_pred, n_agents, 1)

        x_in = torch.cat(
            [y_tau, fourier_xy, spatial_tac, delta_pos, delta_vel, obs_exp, alive_exp],
            dim=-1,
        )
        x = self.traj_in_proj(x_in)

        agent_ids = torch.arange(n_agents, device=device)
        team_ids = (agent_ids >= 5).long()
        x = x + self.pred_time_emb[:, :t_pred].to(dtype=x.dtype)
        x = x + self.agent_emb(agent_ids).view(1, 1, n_agents, self.d_model)
        x = x + self.team_emb(team_ids).view(1, 1, n_agents, self.d_model)

        if tau.ndim == 0:
            tau_b = tau.expand(b_scene)
        elif tau.numel() == b_scene:
            tau_b = tau.view(b_scene)
        elif tau.numel() == bk:
            tau_b = tau.view(b_scene, k_samples)[:, 0]
        else:
            raise ValueError(f"Expected tau of size 1, {b_scene}, or {bk}; got {tau.shape}")

        tau_c = self.tau_embed(tau_b).view(b_scene, 1, 1, self.cond_dim)
        c_b = (
            tau_c
            + ctx.agent_cond.to(dtype=tau_c.dtype)
            + self.pred_time_cond[:, :t_pred].to(dtype=tau_c.dtype)
        )

        for idx, blk in enumerate(self.blocks):
            x = blk(x, c_b, ctx.hist_kv_cache[idx], ctx.tac_kv_cache[idx])
        return self.final_layer(x, c_b)

    def forward(
        self,
        y_tau: torch.Tensor,
        tau: torch.Tensor,
        hist: torch.Tensor,
        obs_mask: torch.Tensor,
        cond: torch.Tensor,
        observer_side: torch.Tensor,
    ) -> torch.Tensor:
        """Full forward pass encoding context and predicting velocity v_theta [B, 33, 10, 4]."""
        ctx = self.encode_context(hist, obs_mask, cond, observer_side)
        return self.denoise(y_tau, tau, ctx)


def compute_flow_matching_loss(
    model: FlowMatchingDiT,
    batch: dict[str, torch.Tensor],
    wall_penalty_field: torch.Tensor | None = None,
    boundary_weight: float = 0.15,
    ghost_t0_weight: float = 4.0,
    noise: torch.Tensor | None = None,
    tau: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Rectified Flow velocity MSE masked to living agents + walkable boundary loss."""
    hist = batch["hist"]
    y_1 = batch["fut"]
    fut_alive = batch["fut_alive"]
    obs_mask = batch["obs_mask"]
    cond = batch["cond"]
    observer_side = batch["observer_side"]

    bsz = y_1.shape[0]
    device = y_1.device

    obs_t0 = obs_mask[:, -1].bool()
    alive_t0 = hist[:, -1, :, FEAT_ALIVE] > 0.5
    dead_t0 = ~alive_t0

    clamped_mask = torch.zeros_like(fut_alive, dtype=torch.bool)
    clamped_mask[:, 0, :] = obs_t0
    clamped_mask = clamped_mask | dead_t0.unsqueeze(1)

    known_t0 = hist[:, -1, :, _PRED_INDICES].clone()
    known_t0[..., 2:] = torch.where(alive_t0.unsqueeze(-1), known_t0[..., 2:], 0.0)
    known_exp = known_t0.unsqueeze(1).expand_as(y_1)

    z = torch.randn_like(y_1) if noise is None else noise
    y_0 = torch.where(clamped_mask.unsqueeze(-1), known_exp, z)

    if tau is None:
        tau_vec = torch.rand(bsz, device=device, dtype=torch.float32)
    else:
        tau_vec = tau.to(device=device, dtype=torch.float32).view(bsz)

    tau_4d = tau_vec.view(bsz, 1, 1, 1)
    y_tau = (1.0 - tau_4d) * y_0.float() + tau_4d * y_1.float()
    y_tau = y_tau.to(dtype=hist.dtype)

    v_pred = model(y_tau, tau_vec, hist, obs_mask, cond, observer_side)

    v_pred_f = v_pred.float()
    v_target_f = y_1.float() - y_0.float()

    active_mask = ((fut_alive > 0.5) & (~clamped_mask)).float()
    token_weights = active_mask.clone()
    token_weights[:, 0, :] = token_weights[:, 0, :] * ghost_t0_weight

    sq_err = (v_pred_f - v_target_f).pow(2).mean(dim=-1)
    weight_denom = token_weights.sum().clamp_min(1.0)
    flow_loss = (sq_err * token_weights).sum() / weight_denom

    y1_hat = y_tau.float() + (1.0 - tau_4d) * v_pred_f
    nx_hat = y1_hat[..., 0]
    ny_hat = y1_hat[..., 1]

    oob_pen = F.relu(nx_hat.abs() - 1.0).pow(2) + F.relu(ny_hat.abs() - 1.0).pow(2)
    if wall_penalty_field is not None:
        wall_pen = bilinear_sample_2d(wall_penalty_field, nx_hat, ny_hat)
    else:
        wall_pen = torch.zeros_like(oob_pen)

    tau_gate = (0.25 + 0.75 * tau_vec).view(bsz, 1, 1)
    active_denom = active_mask.sum().clamp_min(1.0)
    boundary_loss = ((wall_pen + oob_pen) * tau_gate * active_mask).sum() / active_denom

    total_loss = flow_loss + boundary_weight * boundary_loss
    metrics = {
        "loss": float(total_loss.detach().item()),
        "flow_loss": float(flow_loss.detach().item()),
        "boundary_loss": float(boundary_loss.detach().item()),
    }
    return total_loss, metrics

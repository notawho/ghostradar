"""12-step Midpoint (RK2) Flow Matching ODE sampler with t=0 inpainting & smoke conditioning."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from ghostradar.config import (
    FEAT_ALIVE,
    FEAT_NX,
    FEAT_NY,
    FEAT_VX,
    FEAT_VY,
    NUM_AGENTS,
    NUM_UTILITY_SLOTS,
    PRED_DIM,
    T_PRED,
    UTILITY_SLOT_DIM,
)
from ghostradar.models.flow_dit import FlowMatchingDiT

_PRED_INDICES = (FEAT_NX, FEAT_NY, FEAT_VX, FEAT_VY)


def inject_counterfactual_smokes(
    cond: torch.Tensor,
    added_smokes: Sequence[tuple[float, float]] | None,
) -> torch.Tensor:
    """Return a cloned cond [B, T_hist, 16] with virtual smokes injected at t=0 (last frame)."""
    cond_out = cond.clone()
    if not added_smokes:
        return cond_out

    bsz = cond_out.shape[0]
    capped_smokes = list(added_smokes)[:NUM_UTILITY_SLOTS]

    for b in range(bsz):
        # Find inactive utility slots at t=0 first; otherwise overwrite oldest slots (2 -> 1 -> 0)
        free_slots: list[int] = []
        used_slots: list[int] = []
        for slot_i in range(NUM_UTILITY_SLOTS):
            base = 4 + slot_i * UTILITY_SLOT_DIM
            if float(cond_out[b, -1, base].item()) < 0.5:
                free_slots.append(slot_i)
            else:
                used_slots.append(slot_i)
        slot_order = free_slots + list(reversed(used_slots))

        for (sm_nx, sm_ny), slot_i in zip(capped_smokes, slot_order, strict=False):
            base = 4 + slot_i * UTILITY_SLOT_DIM
            nx_clamped = max(-1.0, min(1.0, float(sm_nx)))
            ny_clamped = max(-1.0, min(1.0, float(sm_ny)))
            cond_out[b, -1, base] = 1.0
            cond_out[b, -1, base + 1] = 1.0  # is_smoke = 1.0
            cond_out[b, -1, base + 2] = nx_clamped
            cond_out[b, -1, base + 3] = ny_clamped

    return cond_out


def apply_counterfactual_overrides(
    hist: torch.Tensor,
    obs_mask: torch.Tensor,
    cond: torch.Tensor,
    moved_agents: Mapping[int, tuple[float, float]] | None = None,
    added_smokes: Sequence[tuple[float, float]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply non-destructive counterfactual moved_agents and added_smokes at t=0."""
    hist_cf = hist.clone()
    obs_cf = obs_mask.clone()
    cond_cf = inject_counterfactual_smokes(cond, added_smokes)

    if moved_agents:
        for raw_idx, (new_nx, new_ny) in moved_agents.items():
            agent_idx = int(raw_idx)
            if not (0 <= agent_idx < NUM_AGENTS):
                raise ValueError(f"moved_agents index {agent_idx} out of range [0, {NUM_AGENTS - 1}]")
            nx_c = max(-1.0, min(1.0, float(new_nx)))
            ny_c = max(-1.0, min(1.0, float(new_ny)))
            alive_mask = hist_cf[:, -1, agent_idx, FEAT_ALIVE] > 0.5
            if torch.any(alive_mask):
                hist_cf[alive_mask, -1, agent_idx, FEAT_NX] = nx_c
                hist_cf[alive_mask, -1, agent_idx, FEAT_NY] = ny_c
                hist_cf[alive_mask, -1, agent_idx, -1] = 1.0  # is_observed channel = 1.0
                obs_cf[alive_mask, -1, agent_idx] = True

    return hist_cf, obs_cf, cond_cf


def _clamp_inpainting_constraints(
    y: torch.Tensor,
    known_t0: torch.Tensor,
    obs_t0: torch.Tensor,
    dead_t0: torch.Tensor,
) -> torch.Tensor:
    """Clamp observed agents at t=0 and freeze dead agents across all 33 frames.

    Args:
        y: [B, K, 33, 10, 4]
        known_t0: [B, 1, 10, 4]
        obs_t0: [B, 1, 10, 1] bool
        dead_t0: [B, 1, 1, 10, 1] bool
    """
    # 1. Clamp observed (and user-moved) agents at t=0
    y_t0 = torch.where(obs_t0, known_t0, y[:, :, 0, :, :])
    y = y.clone()
    y[:, :, 0, :, :] = y_t0

    # 2. Freeze dead agents at their death coordinates with zero velocity across t=0..32
    dead_target = known_t0.unsqueeze(2).expand_as(y)
    y = torch.where(dead_t0, dead_target, y)
    return y


@torch.no_grad()
def sample_trajectories(
    model: FlowMatchingDiT,
    hist: torch.Tensor,
    obs_mask: torch.Tensor,
    cond: torch.Tensor,
    observer_side: torch.Tensor,
    num_samples: int = 50,
    num_steps: int = 12,
    moved_agents: Mapping[int, tuple[float, float]] | None = None,
    added_smokes: Sequence[tuple[float, float]] | None = None,
    seed: int | None = None,
) -> torch.Tensor:
    """Integrate 12-step Midpoint (RK2) ODE to sample [B, K, 33, 10, 4] trajectories.

    Clamps observed agents (and user-dragged counterfactual coordinates) at t=0 after every
    sub-step and freezes dead agents across the 8-second horizon.
    """
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")

    squeeze_batch = False
    if hist.ndim == 3:
        squeeze_batch = True
        hist = hist.unsqueeze(0)
        obs_mask = obs_mask.unsqueeze(0)
        cond = cond.unsqueeze(0)
        observer_side = observer_side.view(1)

    bsz = hist.shape[0]
    device = hist.device
    dtype = hist.dtype
    total_bk = bsz * num_samples

    hist_cf, obs_cf, cond_cf = apply_counterfactual_overrides(
        hist=hist,
        obs_mask=obs_mask,
        cond=cond,
        moved_agents=moved_agents,
        added_smokes=added_smokes,
    )

    # Encode 4-second history context & cross-attention K/V caches once on scene batch B
    ctx_b = model.encode_context(hist_cf, obs_cf, cond_cf, observer_side)

    alive_t0 = hist_cf[:, -1, :, FEAT_ALIVE] > 0.5  # [B, 10]
    dead_t0 = (~alive_t0).view(bsz, 1, 1, NUM_AGENTS, 1)  # [B, 1, 1, 10, 1]
    obs_t0 = obs_cf[:, -1].bool().view(bsz, 1, NUM_AGENTS, 1)  # [B, 1, 10, 1]

    known_t0 = hist_cf[:, -1, :, _PRED_INDICES].clone()  # [B, 10, 4]
    known_t0[..., 2:] = torch.where(alive_t0.unsqueeze(-1), known_t0[..., 2:], 0.0)
    known_t0 = known_t0.unsqueeze(1)  # [B, 1, 10, 4]

    shape = (bsz, num_samples, T_PRED, NUM_AGENTS, PRED_DIM)
    if seed is not None:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        y = torch.randn(shape, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    else:
        y = torch.randn(shape, device=device, dtype=dtype)

    y = _clamp_inpainting_constraints(y, known_t0, obs_t0, dead_t0)

    dt = 1.0 / float(num_steps)
    flat_shape = (total_bk, T_PRED, NUM_AGENTS, PRED_DIM)

    for step in range(num_steps):
        t_cur = step * dt
        t_mid = t_cur + 0.5 * dt

        tau_cur = torch.full((bsz,), t_cur, device=device, dtype=torch.float32)
        v1 = model.denoise(y.view(flat_shape), tau_cur, ctx_b).view(shape)

        y_mid = y + (0.5 * dt) * v1
        y_mid = _clamp_inpainting_constraints(y_mid, known_t0, obs_t0, dead_t0)

        tau_mid = torch.full((bsz,), t_mid, device=device, dtype=torch.float32)
        v2 = model.denoise(y_mid.view(flat_shape), tau_mid, ctx_b).view(shape)

        y = y + dt * v2
        y = _clamp_inpainting_constraints(y, known_t0, obs_t0, dead_t0)

    # Keep radar positions within [-1, 1] and enforce exact bit-level t=0 & dead constraints
    y_pos_clamped = y[..., :2].clamp(-1.0, 1.0)
    y = torch.cat([y_pos_clamped, y[..., 2:]], dim=-1)
    y = _clamp_inpainting_constraints(y, known_t0, obs_t0, dead_t0)

    if squeeze_batch:
        return y.squeeze(0)
    return y

"""Pure-NumPy 12-step Midpoint (RK2) Flow Matching ODE sampler for ONNXRuntime."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence

import numpy as np
import onnxruntime as ort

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

_PRED_INDICES = (FEAT_NX, FEAT_NY, FEAT_VX, FEAT_VY)


def inject_counterfactual_smokes_np(
    cond: np.ndarray,
    added_smokes: Sequence[tuple[float, float]] | None,
) -> np.ndarray:
    """Return a cloned cond [B, T_hist, 16] with virtual smokes injected at t=0 (last frame)."""
    cond_out = np.array(cond, dtype=np.float32, copy=True)
    if not added_smokes:
        return cond_out

    bsz = cond_out.shape[0]
    capped_smokes = list(added_smokes)[:NUM_UTILITY_SLOTS]

    for b in range(bsz):
        free_slots: list[int] = []
        used_slots: list[int] = []
        for slot_i in range(NUM_UTILITY_SLOTS):
            base = 4 + slot_i * UTILITY_SLOT_DIM
            if float(cond_out[b, -1, base]) < 0.5:
                free_slots.append(slot_i)
            else:
                used_slots.append(slot_i)
        slot_order = free_slots + list(reversed(used_slots))

        for (sm_nx, sm_ny), slot_i in zip(capped_smokes, slot_order, strict=False):
            base = 4 + slot_i * UTILITY_SLOT_DIM
            nx_clamped = max(-1.0, min(1.0, float(sm_nx)))
            ny_clamped = max(-1.0, min(1.0, float(sm_ny)))
            cond_out[b, -1, base] = 1.0
            cond_out[b, -1, base + 1] = 1.0
            cond_out[b, -1, base + 2] = nx_clamped
            cond_out[b, -1, base + 3] = ny_clamped

    return cond_out


def apply_counterfactual_overrides_np(
    hist: np.ndarray,
    obs_mask: np.ndarray,
    cond: np.ndarray,
    moved_agents: Mapping[int, tuple[float, float]] | None = None,
    added_smokes: Sequence[tuple[float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply non-destructive counterfactual moved_agents and added_smokes at t=0."""
    hist_cf = np.array(hist, dtype=np.float32, copy=True)
    obs_cf = np.array(obs_mask, dtype=bool, copy=True)
    cond_cf = inject_counterfactual_smokes_np(cond, added_smokes)

    if moved_agents:
        for raw_idx, (new_nx, new_ny) in moved_agents.items():
            agent_idx = int(raw_idx)
            if not (0 <= agent_idx < NUM_AGENTS):
                raise ValueError(f"moved_agents index {agent_idx} out of range [0, {NUM_AGENTS - 1}]")
            nx_c = max(-1.0, min(1.0, float(new_nx)))
            ny_c = max(-1.0, min(1.0, float(new_ny)))
            alive_mask = hist_cf[:, -1, agent_idx, FEAT_ALIVE] > 0.5
            if np.any(alive_mask):
                hist_cf[alive_mask, -1, agent_idx, FEAT_NX] = nx_c
                hist_cf[alive_mask, -1, agent_idx, FEAT_NY] = ny_c
                hist_cf[alive_mask, -1, agent_idx, -1] = 1.0
                obs_cf[alive_mask, -1, agent_idx] = True

    return hist_cf, obs_cf, cond_cf


def _clamp_inpainting_constraints_np(
    y: np.ndarray,
    known_t0: np.ndarray,
    obs_t0: np.ndarray,
    dead_t0: np.ndarray,
) -> np.ndarray:
    """Clamp observed agents at t=0 and freeze dead agents across all 33 frames."""
    y_out = np.array(y, dtype=np.float32, copy=True)
    y_out[:, :, 0, :, :] = np.where(obs_t0, known_t0, y_out[:, :, 0, :, :])
    dead_target = np.broadcast_to(known_t0[:, :, None, :, :], y_out.shape)
    return np.where(dead_t0, dead_target, y_out)


def _run_onnx_batched(
    session: ort.InferenceSession,
    y_flat: np.ndarray,
    tau_val: float,
    hist_b: np.ndarray,
    obs_b: np.ndarray,
    cond_b: np.ndarray,
    side_b: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    """Evaluate ONNX model in K-chunks to keep peak RAM low on 512 MB instances."""
    total_k = y_flat.shape[0]
    tau_arr = np.array([tau_val], dtype=np.float32)

    if total_k <= chunk_size:
        return session.run(
            ["v_pred"],
            {
                "y_tau": y_flat,
                "tau": tau_arr,
                "hist": hist_b,
                "obs_mask": obs_b,
                "cond": cond_b,
                "observer_side": side_b,
            },
        )[0]

    chunks: list[np.ndarray] = []
    for start in range(0, total_k, chunk_size):
        end = min(start + chunk_size, total_k)
        out_chunk = session.run(
            ["v_pred"],
            {
                "y_tau": y_flat[start:end],
                "tau": tau_arr,
                "hist": hist_b,
                "obs_mask": obs_b,
                "cond": cond_b,
                "observer_side": side_b,
            },
        )[0]
        chunks.append(out_chunk)
    return np.concatenate(chunks, axis=0)


def sample_trajectories_onnx(
    session: ort.InferenceSession,
    hist: np.ndarray,
    obs_mask: np.ndarray,
    cond: np.ndarray,
    observer_side: int | np.ndarray,
    num_samples: int = 50,
    num_steps: int = 12,
    moved_agents: Mapping[int, tuple[float, float]] | None = None,
    added_smokes: Sequence[tuple[float, float]] | None = None,
    seed: int | None = None,
    chunk_size: int | None = None,
) -> np.ndarray:
    """Integrate 12-step Midpoint (RK2) ODE via ONNXRuntime to sample [B, K, 33, 10, 4]."""
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")

    hist_arr = np.asarray(hist, dtype=np.float32)
    obs_arr = np.asarray(obs_mask, dtype=bool)
    cond_arr = np.asarray(cond, dtype=np.float32)
    side_arr = np.asarray(observer_side, dtype=np.int64).reshape(-1)

    squeeze_batch = False
    if hist_arr.ndim == 3:
        squeeze_batch = True
        hist_arr = hist_arr[None, ...]
        obs_arr = obs_arr[None, ...]
        cond_arr = cond_arr[None, ...]
        side_arr = side_arr[:1]

    bsz = hist_arr.shape[0]
    if bsz != 1:
        raise ValueError(f"ONNX sampler expects batch size B=1, got {bsz}")

    effective_chunk = (
        chunk_size
        if chunk_size is not None
        else max(1, int(os.environ.get("GHOSTRADAR_ONNX_CHUNK_SIZE", "10")))
    )

    hist_cf, obs_cf, cond_cf = apply_counterfactual_overrides_np(
        hist=hist_arr,
        obs_mask=obs_arr,
        cond=cond_arr,
        moved_agents=moved_agents,
        added_smokes=added_smokes,
    )
    obs_cf_f = obs_cf.astype(np.float32)

    alive_t0 = hist_cf[:, -1, :, FEAT_ALIVE] > 0.5  # [1, 10]
    dead_t0 = (~alive_t0).reshape(1, 1, 1, NUM_AGENTS, 1)
    obs_t0 = obs_cf[:, -1].reshape(1, 1, NUM_AGENTS, 1)

    known_t0 = np.array(
        np.take(hist_cf[:, -1, :, :], _PRED_INDICES, axis=-1),
        dtype=np.float32,
        copy=True,
    )
    known_t0[..., 2:] = np.where(alive_t0[..., None], known_t0[..., 2:], 0.0)
    known_t0 = known_t0[:, None, :, :]  # [1, 1, 10, 4]

    shape = (1, num_samples, T_PRED, NUM_AGENTS, PRED_DIM)
    rng = np.random.default_rng(seed)
    y = rng.standard_normal(shape, dtype=np.float32)
    y = _clamp_inpainting_constraints_np(y, known_t0, obs_t0, dead_t0)

    dt = 1.0 / float(num_steps)
    flat_shape = (num_samples, T_PRED, NUM_AGENTS, PRED_DIM)

    for step in range(num_steps):
        t_cur = step * dt
        t_mid = t_cur + 0.5 * dt

        v1 = _run_onnx_batched(
            session,
            y.reshape(flat_shape),
            t_cur,
            hist_cf,
            obs_cf_f,
            cond_cf,
            side_arr,
            effective_chunk,
        ).reshape(shape)

        y_mid = y + (0.5 * dt) * v1
        y_mid = _clamp_inpainting_constraints_np(y_mid, known_t0, obs_t0, dead_t0)

        v2 = _run_onnx_batched(
            session,
            y_mid.reshape(flat_shape),
            t_mid,
            hist_cf,
            obs_cf_f,
            cond_cf,
            side_arr,
            effective_chunk,
        ).reshape(shape)

        y = y + dt * v2
        y = _clamp_inpainting_constraints_np(y, known_t0, obs_t0, dead_t0)

    y[..., :2] = np.clip(y[..., :2], -1.0, 1.0)
    y = _clamp_inpainting_constraints_np(y, known_t0, obs_t0, dead_t0)

    if squeeze_batch:
        return y[0]
    return y

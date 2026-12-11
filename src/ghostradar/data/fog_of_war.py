"""Causal CT/T Fog-of-War partial-observability masking for GhostRadar."""

from __future__ import annotations

import numpy as np

from ghostradar.config import (
    CT_SLICE,
    FEAT_ALIVE,
    FEAT_COS_YAW,
    FEAT_HAS_ARMOR,
    FEAT_HAS_BOMB,
    FEAT_HP_NORM,
    FEAT_IS_FIRING,
    FEAT_NX,
    FEAT_NY,
    FEAT_NZ,
    FEAT_SIN_YAW,
    FEAT_TEAM_ID,
    FEAT_VX,
    FEAT_VY,
    FEAT_WEAPON_TIER,
    FOOTSTEP_HEAR_DIST,
    FOV_HALF_ANGLE_DEG,
    GUNFIRE_HEAR_DIST,
    LOS_MAX_DIST,
    NUM_AGENTS,
    NUM_UTILITY_SLOTS,
    SMOKE_OCCLUSION_RADIUS,
    SPRINT_SPEED_THRESH,
    T_SLICE,
    UTILITY_SLOT_DIM,
    VEL_NORM_SCALE,
    norm_to_mask_idx,
    norm_to_world,
)

_ZEROED_UNOBSERVED_FEATURES = (
    FEAT_NX,
    FEAT_NY,
    FEAT_NZ,
    FEAT_VX,
    FEAT_VY,
    FEAT_SIN_YAW,
    FEAT_COS_YAW,
    FEAT_HP_NORM,
    FEAT_HAS_ARMOR,
    FEAT_WEAPON_TIER,
    FEAT_IS_FIRING,
    FEAT_HAS_BOMB,
)
# Keep FEAT_ALIVE (7) and FEAT_TEAM_ID (13) visible; channel 14 is is_observed.
assert len(_ZEROED_UNOBSERVED_FEATURES) == 12
assert FEAT_ALIVE not in _ZEROED_UNOBSERVED_FEATURES
assert FEAT_TEAM_ID not in _ZEROED_UNOBSERVED_FEATURES


def extract_active_smokes(g_frame: np.ndarray) -> np.ndarray:
    """Return shape (M, 2) normalized (nx, ny) coordinates of active smokes in G[t]."""
    smokes: list[tuple[float, float]] = []
    for slot_i in range(NUM_UTILITY_SLOTS):
        base = 4 + slot_i * UTILITY_SLOT_DIM
        if base + 3 >= g_frame.shape[0]:
            break
        active = float(g_frame[base])
        is_smoke = float(g_frame[base + 1])
        if active > 0.5 and is_smoke > 0.5:
            smokes.append((float(g_frame[base + 2]), float(g_frame[base + 3])))
    if not smokes:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray(smokes, dtype=np.float32)


def _segment_blocked_by_smoke(
    wx1: float,
    wy1: float,
    wx2: float,
    wy2: float,
    smokes_world_xy: np.ndarray,
) -> bool:
    if smokes_world_xy.shape[0] == 0:
        return False
    p1 = np.array([wx1, wy1], dtype=np.float64)
    p2 = np.array([wx2, wy2], dtype=np.float64)
    seg = p2 - p1
    seg_len_sq = float(np.dot(seg, seg))
    for s_xy in smokes_world_xy:
        if seg_len_sq <= 1e-6:
            dist = float(np.linalg.norm(s_xy - p1))
        else:
            proj = float(np.dot(s_xy - p1, seg)) / seg_len_sq
            proj = max(0.0, min(1.0, proj))
            closest = p1 + proj * seg
            dist = float(np.linalg.norm(s_xy - closest))
        if dist < SMOKE_OCCLUSION_RADIUS:
            return True
    return False


def has_walkable_los(
    nx1: float,
    ny1: float,
    nx2: float,
    ny2: float,
    walkable_mask: np.ndarray | None,
    active_smokes: np.ndarray | None = None,
) -> bool:
    """Check whether line-of-sight between two normalized points is clear of walls and smokes."""
    if active_smokes is not None and active_smokes.shape[0] > 0:
        wx1, wy1 = norm_to_world(nx1, ny1)
        wx2, wy2 = norm_to_world(nx2, ny2)
        swx, swy = norm_to_world(active_smokes[:, 0], active_smokes[:, 1])
        smokes_world = np.stack([swx, swy], axis=-1).astype(np.float64)
        if _segment_blocked_by_smoke(float(wx1), float(wy1), float(wx2), float(wy2), smokes_world):
            return False

    if walkable_mask is None:
        return True

    mask_h, mask_w = walkable_mask.shape[:2]
    ix1, iy1 = norm_to_mask_idx(nx1, ny1, mask_size=mask_w)
    ix2, iy2 = norm_to_mask_idx(nx2, ny2, mask_size=mask_w)
    cell_dist = float(np.hypot(float(ix2 - ix1), float(iy2 - iy1)))
    num_steps = max(2, int(np.ceil(cell_dist * 2.0)) + 1)
    if num_steps <= 2:
        return True

    ts = np.linspace(0.0, 1.0, num_steps, dtype=np.float32)[1:-1]
    xs = nx1 + ts * (nx2 - nx1)
    ys = ny1 + ts * (ny2 - ny1)
    ixs, iys = norm_to_mask_idx(xs, ys, mask_size=mask_w)
    iys = np.clip(iys, 0, mask_h - 1)
    return bool(np.all(walkable_mask[iys, ixs] > 0))


def compute_obs_mask(
    x_tensor: np.ndarray,
    observer_side: str,
    walkable_mask: np.ndarray | None = None,
    g_tensor: np.ndarray | None = None,
) -> np.ndarray:
    """Compute causal [T, 10] boolean observation mask for CT, T, or GOD observer."""
    if x_tensor.ndim != 3 or x_tensor.shape[1] != NUM_AGENTS:
        raise ValueError(f"Expected X shape [T, 10, F], got {x_tensor.shape}")

    side = observer_side.upper().strip()
    num_frames = x_tensor.shape[0]
    if side == "GOD":
        return np.ones((num_frames, NUM_AGENTS), dtype=bool)
    if side == "CT":
        friendly_idx = list(range(CT_SLICE.start, CT_SLICE.stop))
        enemy_idx = list(range(T_SLICE.start, T_SLICE.stop))
    elif side == "T":
        friendly_idx = list(range(T_SLICE.start, T_SLICE.stop))
        enemy_idx = list(range(CT_SLICE.start, CT_SLICE.stop))
    else:
        raise ValueError(f"Invalid observer_side {observer_side!r}; expected 'CT', 'T', or 'GOD'.")

    obs_mask = np.zeros((num_frames, NUM_AGENTS), dtype=bool)
    obs_mask[:, friendly_idx] = True

    # World coordinates for all frames and agents
    nx_all = x_tensor[:, :, FEAT_NX]
    ny_all = x_tensor[:, :, FEAT_NY]
    wx_all, wy_all = norm_to_world(nx_all, ny_all)
    alive_all = x_tensor[:, :, FEAT_ALIVE] > 0.5
    firing_all = x_tensor[:, :, FEAT_IS_FIRING] > 0.5
    speed_world_all = (
        np.hypot(x_tensor[:, :, FEAT_VX], x_tensor[:, :, FEAT_VY]) * VEL_NORM_SCALE
    )
    cos_yaw_all = x_tensor[:, :, FEAT_COS_YAW]
    sin_yaw_all = x_tensor[:, :, FEAT_SIN_YAW]

    cos_fov_thresh = float(np.cos(np.deg2rad(FOV_HALF_ANGLE_DEG)))

    for t in range(num_frames):
        active_smokes = (
            extract_active_smokes(g_tensor[t]) if g_tensor is not None else np.zeros((0, 2))
        )
        living_friendlies = [f for f in friendly_idx if alive_all[t, f]]

        for e in enemy_idx:
            # Dead enemies are revealed via kill feed
            if not alive_all[t, e]:
                obs_mask[t, e] = True
                continue

            if not living_friendlies:
                continue

            ewx = float(wx_all[t, e])
            ewy = float(wy_all[t, e])
            enx = float(nx_all[t, e])
            eny = float(ny_all[t, e])
            e_firing = bool(firing_all[t, e])
            e_speed = float(speed_world_all[t, e])

            spotted = False
            for f in living_friendlies:
                fwx = float(wx_all[t, f])
                fwy = float(wy_all[t, f])
                dx = ewx - fwx
                dy = ewy - fwy
                dist = float(np.hypot(dx, dy))

                # 1. Gunfire audio
                if e_firing and dist < GUNFIRE_HEAR_DIST:
                    spotted = True
                    break

                # 2. Sprint footstep audio
                if e_speed > SPRINT_SPEED_THRESH and dist < FOOTSTEP_HEAR_DIST:
                    spotted = True
                    break

                # 3. Visual FOV + walkable/smoke LOS
                if dist < LOS_MAX_DIST:
                    if dist <= 1e-3:
                        in_fov = True
                    else:
                        ux = dx / dist
                        uy = dy / dist
                        dot = ux * float(cos_yaw_all[t, f]) + uy * float(sin_yaw_all[t, f])
                        in_fov = dot >= cos_fov_thresh

                    if in_fov and has_walkable_los(
                        float(nx_all[t, f]),
                        float(ny_all[t, f]),
                        enx,
                        eny,
                        walkable_mask=walkable_mask,
                        active_smokes=active_smokes,
                    ):
                        spotted = True
                        break

            obs_mask[t, e] = spotted

    return obs_mask


def apply_fog_of_war(x_tensor: np.ndarray, obs_mask: np.ndarray) -> np.ndarray:
    """Zero out unobserved enemy kinematics and append is_observed channel -> [T, 10, 15]."""
    if x_tensor.shape[:2] != obs_mask.shape:
        raise ValueError(
            f"Shape mismatch between X {x_tensor.shape[:2]} and obs_mask {obs_mask.shape}"
        )
    masked = np.array(x_tensor, dtype=np.float32, copy=True)
    unobs = ~obs_mask
    if np.any(unobs):
        for feat_idx in _ZEROED_UNOBSERVED_FEATURES:
            masked[unobs, feat_idx] = 0.0
    is_obs_chan = obs_mask.astype(np.float32)[..., None]
    return np.concatenate([masked, is_obs_chan], axis=-1)

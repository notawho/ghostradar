"""Unit tests for causal CT/T Fog-of-War masking and occlusion logic."""

from __future__ import annotations

import numpy as np

from ghostradar.config import (
    AGENT_FEAT_DIM,
    FEAT_ALIVE,
    FEAT_COS_YAW,
    FEAT_HAS_ARMOR,
    FEAT_HAS_BOMB,
    FEAT_HP_NORM,
    FEAT_IS_FIRING,
    FEAT_NX,
    FEAT_NY,
    FEAT_SIN_YAW,
    FEAT_TEAM_ID,
    FEAT_VX,
    FEAT_VY,
    FEAT_WEAPON_TIER,
    GLOBAL_DIM,
    NUM_AGENTS,
    VEL_NORM_SCALE,
    WALKABLE_MASK_SIZE,
    norm_to_mask_idx,
    world_to_norm,
)
from ghostradar.data.fog_of_war import apply_fog_of_war, compute_obs_mask


def _make_blank_state(num_frames: int = 4) -> tuple[np.ndarray, np.ndarray]:
    x_arr = np.zeros((num_frames, NUM_AGENTS, AGENT_FEAT_DIM), dtype=np.float32)
    g_arr = np.zeros((num_frames, GLOBAL_DIM), dtype=np.float32)
    x_arr[:, :, FEAT_ALIVE] = 1.0
    x_arr[:, :5, FEAT_TEAM_ID] = 0.0
    x_arr[:, 5:, FEAT_TEAM_ID] = 1.0
    x_arr[:, :, FEAT_COS_YAW] = 1.0
    x_arr[:, :, FEAT_HP_NORM] = 1.0
    x_arr[:, :, FEAT_HAS_ARMOR] = 1.0
    x_arr[:, :, FEAT_WEAPON_TIER] = 0.8

    # Park all agents far away by default so only tested pairs interact
    far_nx, far_ny = world_to_norm(-2000.0, -500.0)
    x_arr[:, :5, FEAT_NX] = far_nx
    x_arr[:, :5, FEAT_NY] = far_ny
    far_t_nx, far_t_ny = world_to_norm(2000.0, 2800.0)
    x_arr[:, 5:, FEAT_NX] = far_t_nx
    x_arr[:, 5:, FEAT_NY] = far_t_ny
    return x_arr, g_arr


def _place_agent(
    x_arr: np.ndarray,
    t: int,
    agent_idx: int,
    world_x: float,
    world_y: float,
    yaw_deg: float = 0.0,
) -> None:
    nx, ny = world_to_norm(world_x, world_y)
    rad = np.deg2rad(yaw_deg)
    x_arr[t, agent_idx, FEAT_NX] = nx
    x_arr[t, agent_idx, FEAT_NY] = ny
    x_arr[t, agent_idx, FEAT_COS_YAW] = float(np.cos(rad))
    x_arr[t, agent_idx, FEAT_SIN_YAW] = float(np.sin(rad))


def test_friendly_dead_and_god_visibility() -> None:
    x_arr, g_arr = _make_blank_state(num_frames=3)
    x_arr[:, 5, FEAT_ALIVE] = 0.0  # Dead T player

    ct_obs = compute_obs_mask(x_arr, observer_side="CT", walkable_mask=None, g_tensor=g_arr)
    assert np.all(ct_obs[:, :5])  # All CT friendlies visible
    assert np.all(ct_obs[:, 5])  # Dead enemy visible via kill feed
    assert not np.any(ct_obs[:, 6:])  # Distant living enemies hidden

    god_obs = compute_obs_mask(x_arr, observer_side="GOD", walkable_mask=None, g_tensor=g_arr)
    assert np.all(god_obs)


def test_fov_distance_and_walkable_los() -> None:
    x_arr, g_arr = _make_blank_state(num_frames=1)
    walkable = np.ones((WALKABLE_MASK_SIZE, WALKABLE_MASK_SIZE), dtype=np.uint8)

    # CT 0 at (0, 1000) facing +X (yaw=0)
    _place_agent(x_arr, 0, 0, 0.0, 1000.0, yaw_deg=0.0)
    # T 5 inside FOV (20 deg, dist ~1000 < 1800)
    _place_agent(x_arr, 0, 5, 900.0, 1320.0)
    # T 6 outside FOV (90 deg, dist 900)
    _place_agent(x_arr, 0, 6, 0.0, 1900.0)
    # T 7 inside FOV (0 deg) but too far (dist 1900 > 1800)
    _place_agent(x_arr, 0, 7, 1900.0, 1000.0)

    obs = compute_obs_mask(x_arr, observer_side="CT", walkable_mask=walkable, g_tensor=g_arr)
    assert obs[0, 5]
    assert not obs[0, 6]
    assert not obs[0, 7]

    # Put an unwalkable wall column between CT 0 (x=0) and T 5 (x=900) around x=450
    wall_nx, wall_ny = world_to_norm(450.0, 1160.0)
    wx_idx, _ = norm_to_mask_idx(wall_nx, wall_ny, mask_size=WALKABLE_MASK_SIZE)
    walkable[:, wx_idx - 1 : wx_idx + 2] = 0

    obs_walled = compute_obs_mask(x_arr, observer_side="CT", walkable_mask=walkable, g_tensor=g_arr)
    assert not obs_walled[0, 5]


def test_smoke_occlusion_blocks_visual_los() -> None:
    x_arr, g_arr = _make_blank_state(num_frames=1)
    walkable = np.ones((WALKABLE_MASK_SIZE, WALKABLE_MASK_SIZE), dtype=np.uint8)

    _place_agent(x_arr, 0, 0, 0.0, 1000.0, yaw_deg=0.0)
    _place_agent(x_arr, 0, 5, 1000.0, 1000.0)

    # Clear LOS without smoke
    obs_clear = compute_obs_mask(x_arr, observer_side="CT", walkable_mask=walkable, g_tensor=g_arr)
    assert obs_clear[0, 5]

    # Drop active smoke directly on the midpoint (500, 1000)
    sm_nx, sm_ny = world_to_norm(500.0, 1000.0)
    g_arr[0, 4:8] = [1.0, 1.0, sm_nx, sm_ny]
    obs_smoked = compute_obs_mask(x_arr, observer_side="CT", walkable_mask=walkable, g_tensor=g_arr)
    assert not obs_smoked[0, 5]


def test_gunfire_and_sprint_footstep_audio() -> None:
    x_arr, g_arr = _make_blank_state(num_frames=1)
    # Empty walkable mask (walls everywhere) to verify audio works through walls
    walkable = np.zeros((WALKABLE_MASK_SIZE, WALKABLE_MASK_SIZE), dtype=np.uint8)

    _place_agent(x_arr, 0, 0, 0.0, 1000.0, yaw_deg=180.0)  # Facing away

    # T 5 behind CT 0 at dist=1200 (< 1600) and firing -> heard
    _place_agent(x_arr, 0, 5, 1200.0, 1000.0)
    x_arr[0, 5, FEAT_IS_FIRING] = 1.0

    # T 6 behind CT 0 at dist=1700 (> 1600) and firing -> NOT heard
    _place_agent(x_arr, 0, 6, 1700.0, 1000.0)
    x_arr[0, 6, FEAT_IS_FIRING] = 1.0

    # T 7 behind CT 0 at dist=600 (< 750) and sprinting (220 u/s > 170) -> heard
    _place_agent(x_arr, 0, 7, 600.0, 1000.0)
    x_arr[0, 7, FEAT_VX] = 220.0 / VEL_NORM_SCALE

    # T 8 behind CT 0 at dist=600 (< 750) but shift-walking (120 u/s < 170) -> NOT heard
    _place_agent(x_arr, 0, 8, 0.0, 1600.0)
    x_arr[0, 8, FEAT_VY] = 120.0 / VEL_NORM_SCALE

    # T 9 behind CT 0 at dist=900 (> 750) and sprinting (240 u/s) -> NOT heard
    _place_agent(x_arr, 0, 9, 0.0, 1900.0)
    x_arr[0, 9, FEAT_VX] = 240.0 / VEL_NORM_SCALE

    obs = compute_obs_mask(x_arr, observer_side="CT", walkable_mask=walkable, g_tensor=g_arr)
    assert obs[0, 5]
    assert not obs[0, 6]
    assert obs[0, 7]
    assert not obs[0, 8]
    assert not obs[0, 9]


def test_apply_fog_of_war_zeroing_and_causality() -> None:
    x_arr, g_arr = _make_blank_state(num_frames=6)
    _place_agent(x_arr, 1, 0, 0.0, 1000.0, yaw_deg=0.0)
    _place_agent(x_arr, 1, 5, 500.0, 1000.0)
    x_arr[:, 6, FEAT_HAS_BOMB] = 1.0
    x_arr[:, 6, FEAT_VX] = 0.8

    obs = compute_obs_mask(x_arr, observer_side="CT", walkable_mask=None, g_tensor=g_arr)
    masked = apply_fog_of_war(x_arr, obs)
    assert masked.shape == (6, 10, 15)

    # Hidden enemy agent 6 must have kinematics/bomb zeroed, alive & team_id preserved, is_obs=0
    assert np.all(masked[:, 6, FEAT_NX] == 0.0)
    assert np.all(masked[:, 6, FEAT_NY] == 0.0)
    assert np.all(masked[:, 6, FEAT_VX] == 0.0)
    assert np.all(masked[:, 6, FEAT_HAS_BOMB] == 0.0)
    assert np.all(masked[:, 6, FEAT_ALIVE] == 1.0)
    assert np.all(masked[:, 6, FEAT_TEAM_ID] == 1.0)
    assert np.all(masked[:, 6, 14] == 0.0)

    # Observed agent 5 at t=1 keeps coordinates and has is_obs=1
    assert masked[1, 5, 14] == 1.0
    assert masked[1, 5, FEAT_NX] == x_arr[1, 5, FEAT_NX]

    # Causality check: mutate future frames t >= 3 and confirm t < 3 output is identical
    x_future_mut = x_arr.copy()
    g_future_mut = g_arr.copy()
    x_future_mut[3:, :, FEAT_NX] = 0.5
    x_future_mut[3:, :, FEAT_IS_FIRING] = 1.0
    g_future_mut[3:, 4:8] = [1.0, 1.0, 0.0, 0.0]

    obs_mut = compute_obs_mask(x_future_mut, observer_side="CT", walkable_mask=None, g_tensor=g_future_mut)
    masked_mut = apply_fog_of_war(x_future_mut, obs_mut)
    assert np.array_equal(obs[:3], obs_mut[:3])
    assert np.array_equal(masked[:3], masked_mut[:3])

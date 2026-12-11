"""10-POV .states.npy synchronization and 4 Hz tensor assembly."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from ghostradar.config import (
    AGENT_FEAT_DIM,
    DEFAULT_MAP,
    DUST2_SITE_A_WORLD,
    DUST2_SITE_B_WORLD,
    DUST2_SITE_RADIUS,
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
    GLOBAL_DIM,
    NON_FIREARM_WEAPON_IDS,
    NUM_AGENTS,
    NUM_UTILITY_SLOTS,
    REQUIRED_STATE_FIELDS,
    ROUND_TIME_NORM,
    TARGET_HZ,
    TEAM_CT,
    TEAM_T,
    UTILITY_SLOT_DIM,
    VEL_NORM_SCALE,
    WALKABLE_MASK_SIZE,
    WEAPON_ID_C4,
    WEAPON_ID_INCENDIARY,
    WEAPON_ID_MOLOTOV,
    WEAPON_ID_SMOKE,
    norm_to_mask_idx,
    weapon_id_to_tier,
    world_to_norm,
)


class IncompleteRoundError(ValueError):
    """Raised when a round cannot be assembled into a valid 10-agent 4 Hz sequence."""


@dataclass(frozen=True)
class _UtilityEvent:
    start_tick: int
    end_tick: int
    is_smoke: float
    nx: float
    ny: float


def _validate_clip_schema(arr: np.ndarray) -> None:
    if arr.ndim != 1 or arr.shape[0] == 0:
        raise IncompleteRoundError(f"Expected non-empty 1D structured array, got shape={arr.shape}")
    names = set(arr.dtype.names or ())
    missing = set(REQUIRED_STATE_FIELDS) - names
    if missing:
        raise IncompleteRoundError(f"Missing required state fields: {sorted(missing)}")


def _infer_team_side(arr: np.ndarray, meta: dict[str, Any]) -> str:
    side = str(meta.get("team_side", "")).upper().strip()
    if side in ("CT", "T"):
        return side
    team_num = int(arr["team_num"][0])
    if team_num == TEAM_CT:
        return "CT"
    if team_num == TEAM_T:
        return "T"
    raise IncompleteRoundError(f"Unrecognized team side={side!r}, team_num={team_num}")


def _extract_utility_events(
    arr: np.ndarray,
    ticks_per_sec: int,
) -> list[_UtilityEvent]:
    events: list[_UtilityEvent] = []
    inv = arr["inventory_ids"]
    alive = arr["player_alive"] > 0
    wep = arr["active_weapon_id"]
    ticks = arr["tick"].astype(np.int64)
    lookback = max(1, round(0.75 * ticks_per_sec / 2))  # ~24 frames @ 32 Hz

    specs = (
        (
            np.any(inv == WEAPON_ID_SMOKE, axis=1),
            (WEAPON_ID_SMOKE,),
            1.0,
            450.0,
            1.5,
            19.5,
        ),
        (
            np.any((inv == WEAPON_ID_MOLOTOV) | (inv == WEAPON_ID_INCENDIARY), axis=1),
            (WEAPON_ID_MOLOTOV, WEAPON_ID_INCENDIARY),
            0.0,
            400.0,
            1.0,
            8.0,
        ),
    )

    for has_util, wep_ids, is_smoke, proj_dist, delay_s, end_s in specs:
        drops = np.where(has_util[:-1] & (~has_util[1:]) & alive[1:])[0] + 1
        for idx in drops:
            lo = max(0, int(idx) - lookback)
            if not np.any(np.isin(wep[lo : idx + 1], wep_ids)):
                continue
            yaw_rad = float(np.deg2rad(arr["yaw"][idx]))
            land_wx = float(arr["pos_x"][idx]) + proj_dist * np.cos(yaw_rad)
            land_wy = float(arr["pos_y"][idx]) + proj_dist * np.sin(yaw_rad)
            nx_val, ny_val = world_to_norm(land_wx, land_wy)
            nx_clamped = float(np.clip(nx_val, -0.98, 0.98))
            ny_clamped = float(np.clip(ny_val, -0.98, 0.98))
            t0 = int(ticks[idx])
            events.append(
                _UtilityEvent(
                    start_tick=t0 + round(delay_s * ticks_per_sec),
                    end_tick=t0 + round(end_s * ticks_per_sec),
                    is_smoke=is_smoke,
                    nx=nx_clamped,
                    ny=ny_clamped,
                )
            )
    return events


def _detect_bomb_plant(
    t_arrays: list[np.ndarray],
    ticks_per_sec: int,
    end_tick: int,
) -> tuple[int, float, float] | None:
    """Detect earliest credible bomb plant across T agents without leaking pre-plant pos."""
    candidates: list[tuple[int, float, float]] = []
    confirm_ticks = round(1.5 * ticks_per_sec)
    c4_lookback_frames = max(1, round(3.0 * ticks_per_sec / 2))
    site_a = np.array(DUST2_SITE_A_WORLD, dtype=np.float64)
    site_b = np.array(DUST2_SITE_B_WORLD, dtype=np.float64)

    for arr in t_arrays:
        hb = arr["has_bomb"] > 0
        alive = arr["player_alive"] > 0
        drops = np.where(hb[:-1] & (~hb[1:]) & alive[1:])[0] + 1
        ticks = arr["tick"].astype(np.int64)
        wep = arr["active_weapon_id"]

        for idx in drops:
            plant_tick = int(ticks[idx])
            wx = float(arr["pos_x"][idx])
            wy = float(arr["pos_y"][idx])
            lo = max(0, int(idx) - c4_lookback_frames)
            held_c4 = bool(np.any(wep[lo : idx + 1] == WEAPON_ID_C4))
            pos_vec = np.array([wx, wy], dtype=np.float64)
            near_site = (
                float(np.linalg.norm(pos_vec - site_a)) <= DUST2_SITE_RADIUS
                or float(np.linalg.norm(pos_vec - site_b)) <= DUST2_SITE_RADIUS
            )
            if not (held_c4 or near_site):
                continue

            # Ensure no T agent picks the bomb back up within confirm_ticks
            check_until = min(end_tick, plant_tick + confirm_ticks)
            picked_back_up = False
            for other in t_arrays:
                o_ticks = other["tick"].astype(np.int64)
                mask = (o_ticks >= plant_tick) & (o_ticks <= check_until)
                if np.any(other["has_bomb"][mask] > 0):
                    picked_back_up = True
                    break
            if not picked_back_up:
                nx_val, ny_val = world_to_norm(wx, wy)
                candidates.append((plant_tick, float(nx_val), float(ny_val)))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0]


def assemble_round(clips: list[tuple[np.ndarray, dict[str, Any]]]) -> dict[str, Any]:
    """Synchronize 10 POV .states.npy clips into 4 Hz tensors X [T, 10, 14] and G [T, 16]."""
    if len(clips) != NUM_AGENTS:
        raise IncompleteRoundError(f"Expected {NUM_AGENTS} POV clips, got {len(clips)}")

    ct_items: list[tuple[int, int, np.ndarray, dict[str, Any]]] = []
    t_items: list[tuple[int, int, np.ndarray, dict[str, Any]]] = []

    for arr, meta in clips:
        _validate_clip_schema(arr)
        side = _infer_team_side(arr, meta)
        pov_idx = int(meta.get("pov_idx", 0))
        player_id = int(meta.get("player_id", pov_idx))
        entry = (pov_idx, player_id, arr, meta)
        if side == "CT":
            ct_items.append(entry)
        else:
            t_items.append(entry)

    if len(ct_items) != 5 or len(t_items) != 5:
        raise IncompleteRoundError(
            f"Expected 5 CT + 5 T clips, got {len(ct_items)} CT + {len(t_items)} T"
        )

    ct_items.sort(key=lambda item: (item[0], item[1]))
    t_items.sort(key=lambda item: (item[0], item[1]))
    ordered = ct_items + t_items
    ordered_arrays = [item[2] for item in ordered]
    ref_meta = ordered[0][3]

    fps = int(ref_meta.get("fps", 32))
    frame_tick_stride = int(ref_meta.get("frame_tick_stride", 2))
    ticks_per_sec = max(1, fps * frame_tick_stride)
    tick_step = max(1, round(ticks_per_sec / TARGET_HZ))

    start_tick = max(int(arr["tick"][0]) for arr in ordered_arrays)
    end_tick = max(int(arr["tick"][-1]) for arr in ordered_arrays)
    if end_tick <= start_tick:
        raise IncompleteRoundError(
            f"Empty tick overlap: start_tick={start_tick}, end_tick={end_tick}"
        )

    sample_ticks = np.arange(start_tick, end_tick + 1, tick_step, dtype=np.int64)
    num_frames = int(sample_ticks.shape[0])
    if num_frames < 4:
        raise IncompleteRoundError(f"Round too short after 4 Hz subsampling: T={num_frames}")

    x_tensor = np.zeros((num_frames, NUM_AGENTS, AGENT_FEAT_DIM), dtype=np.float32)
    utility_events: list[_UtilityEvent] = []

    for slot_idx, (_, _, arr, _) in enumerate(ordered):
        ticks = arr["tick"].astype(np.int64)
        n_native = len(ticks)
        last_tick = int(ticks[-1])

        alive_native = arr["player_alive"] > 0
        # Forward-fill last alive frame index so dead/ended clips freeze cleanly
        last_alive_idx = np.zeros(n_native, dtype=np.int64)
        cur_alive_idx = 0
        for i in range(n_native):
            if alive_native[i]:
                cur_alive_idx = i
            last_alive_idx[i] = cur_alive_idx

        # Native gunfire detection
        wep = arr["active_weapon_id"]
        ammo = arr["ammo_clip"].astype(np.int32)
        is_firearm = ~np.isin(wep, tuple(NON_FIREARM_WEAPON_IDS))
        fired_native = np.zeros(n_native, dtype=bool)
        if n_native > 1:
            fired_native[1:] = (
                alive_native[1:]
                & (wep[1:] == wep[:-1])
                & (ammo[1:] < ammo[:-1])
                & is_firearm[1:]
            )

        # Precompute normalized kinematics at native resolution
        nx_all, ny_all, nz_all = world_to_norm(arr["pos_x"], arr["pos_y"], arr["pos_z"])
        vx_all = (arr["vel_x"].astype(np.float32)) / VEL_NORM_SCALE
        vy_all = (arr["vel_y"].astype(np.float32)) / VEL_NORM_SCALE
        yaw_rad = np.deg2rad(arr["yaw"].astype(np.float32))
        sin_yaw_all = np.sin(yaw_rad)
        cos_yaw_all = np.cos(yaw_rad)
        hp_all = np.clip(arr["health"].astype(np.float32) / 100.0, 0.0, 1.0)
        armor_all = (arr["armor_value"] > 0).astype(np.float32)
        tier_all = weapon_id_to_tier(wep).astype(np.float32)
        bomb_all = (arr["has_bomb"] > 0).astype(np.float32)
        team_val = 0.0 if slot_idx < 5 else 1.0

        # Map 4 Hz sample_ticks to native frame indices
        raw_idx = np.searchsorted(ticks, sample_ticks, side="right") - 1
        raw_idx = np.clip(raw_idx, 0, n_native - 1)
        clip_active = sample_ticks <= last_tick
        is_alive_4hz = clip_active & alive_native[raw_idx]

        # Pose indices hold last alive frame when dead or after clip end
        pose_idx = np.where(
            clip_active,
            np.where(is_alive_4hz, raw_idx, last_alive_idx[raw_idx]),
            cur_alive_idx,
        )

        x_tensor[:, slot_idx, FEAT_NX] = nx_all[pose_idx]
        x_tensor[:, slot_idx, FEAT_NY] = ny_all[pose_idx]
        x_tensor[:, slot_idx, FEAT_NZ] = nz_all[pose_idx]
        x_tensor[:, slot_idx, FEAT_SIN_YAW] = sin_yaw_all[pose_idx]
        x_tensor[:, slot_idx, FEAT_COS_YAW] = cos_yaw_all[pose_idx]
        x_tensor[:, slot_idx, FEAT_TEAM_ID] = team_val

        # Dynamic alive-only features
        alive_f = is_alive_4hz.astype(np.float32)
        x_tensor[:, slot_idx, FEAT_ALIVE] = alive_f
        x_tensor[:, slot_idx, FEAT_VX] = np.where(is_alive_4hz, vx_all[raw_idx], 0.0)
        x_tensor[:, slot_idx, FEAT_VY] = np.where(is_alive_4hz, vy_all[raw_idx], 0.0)
        x_tensor[:, slot_idx, FEAT_HP_NORM] = np.where(is_alive_4hz, hp_all[raw_idx], 0.0)
        x_tensor[:, slot_idx, FEAT_HAS_ARMOR] = np.where(is_alive_4hz, armor_all[raw_idx], 0.0)
        x_tensor[:, slot_idx, FEAT_WEAPON_TIER] = np.where(is_alive_4hz, tier_all[raw_idx], 0.0)
        x_tensor[:, slot_idx, FEAT_HAS_BOMB] = np.where(is_alive_4hz, bomb_all[raw_idx], 0.0)

        # Aggregate gunfire within (tick_k - tick_step, tick_k]
        firing_4hz = np.zeros(num_frames, dtype=np.float32)
        if np.any(fired_native):
            fired_ticks = ticks[fired_native]
            for k in range(num_frames):
                if not is_alive_4hz[k]:
                    continue
                tk = int(sample_ticks[k])
                if np.any((fired_ticks > tk - tick_step) & (fired_ticks <= tk)):
                    firing_4hz[k] = 1.0
        x_tensor[:, slot_idx, FEAT_IS_FIRING] = firing_4hz

        utility_events.extend(_extract_utility_events(arr, ticks_per_sec))

    # Global & utility context G [T, 16]
    g_tensor = np.zeros((num_frames, GLOBAL_DIM), dtype=np.float32)
    t_elapsed = (sample_ticks - start_tick).astype(np.float32) / float(ticks_per_sec)
    g_tensor[:, 0] = t_elapsed / ROUND_TIME_NORM

    plant_info = _detect_bomb_plant([item[2] for item in t_items], ticks_per_sec, end_tick)
    if plant_info is not None:
        plant_tick, plant_nx, plant_ny = plant_info
        planted_mask = sample_ticks >= plant_tick
        g_tensor[planted_mask, 1] = 1.0
        g_tensor[planted_mask, 2] = plant_nx
        g_tensor[planted_mask, 3] = plant_ny

    utility_events.sort(key=lambda ev: ev.start_tick, reverse=True)
    for k in range(num_frames):
        tk = int(sample_ticks[k])
        active_evs = [ev for ev in utility_events if ev.start_tick <= tk <= ev.end_tick]
        for slot_i, ev in enumerate(active_evs[:NUM_UTILITY_SLOTS]):
            base = 4 + slot_i * UTILITY_SLOT_DIM
            g_tensor[k, base] = 1.0
            g_tensor[k, base + 1] = ev.is_smoke
            g_tensor[k, base + 2] = ev.nx
            g_tensor[k, base + 3] = ev.ny

    if not np.isfinite(x_tensor).all() or not np.isfinite(g_tensor).all():
        raise IncompleteRoundError("Non-finite values produced during round assembly")

    return {
        "X": x_tensor,
        "G": g_tensor,
        "ticks": sample_ticks.astype(np.int32),
        "match_id": str(ref_meta.get("match_id", "")),
        "round_idx": np.int32(ref_meta.get("round_idx", 0)),
        "map_name": str(ref_meta.get("map", DEFAULT_MAP)),
    }


def save_round_npz(round_data: dict[str, Any], out_path: Path) -> int:
    """Atomically save assembled round tensors to compressed .npz and return bytes written."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".npz", dir=str(out_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        np.savez_compressed(tmp_path, **round_data)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return out_path.stat().st_size


def build_walkable_mask(
    train_npz_paths: Sequence[Path],
    mask_size: int = WALKABLE_MASK_SIZE,
) -> np.ndarray:
    """Build a 2D empirical walkable mask [mask_size, mask_size] from train-split positions."""
    if not train_npz_paths:
        raise ValueError("Cannot build walkable_mask from empty train_npz_paths")

    occupied = np.zeros((mask_size, mask_size), dtype=bool)
    for path in train_npz_paths:
        with np.load(path, allow_pickle=False) as data:
            x_arr = data["X"]
        alive_mask = x_arr[:, :, FEAT_ALIVE] > 0.5
        if not np.any(alive_mask):
            continue
        nx = x_arr[:, :, FEAT_NX][alive_mask]
        ny = x_arr[:, :, FEAT_NY][alive_mask]
        ix, iy = norm_to_mask_idx(nx, ny, mask_size=mask_size)
        occupied[iy, ix] = True

    if not np.any(occupied):
        raise ValueError("No alive player positions found across training .npz files")

    struct = np.ones((3, 3), dtype=bool)
    dilated = ndimage.binary_dilation(occupied, structure=struct, iterations=1)
    closed = ndimage.binary_closing(dilated, structure=struct, iterations=1)
    return closed.astype(np.uint8)

"""Configuration constants, verified schema fields, and Dust II radar projection helpers."""

from __future__ import annotations

import numpy as np

# Hugging Face dataset constants
HF_DATASET_REPO = "ArnieRamesh/CounterStrike-Dataset"
HF_BASE_URL = f"https://huggingface.co/datasets/{HF_DATASET_REPO}/resolve/main"
SHARDS_PARQUET_PATH = "indexes/shards.parquet"
ALLOWED_MEMBERS = frozenset({"states.npy", "metadata.json"})
DEFAULT_MAP = "de_dust2"

# Verified .states.npy structured dtype field names (from docs/schema_verified.json)
REQUIRED_STATE_FIELDS: tuple[str, ...] = (
    "tick",
    "pitch",
    "yaw",
    "pos_x",
    "pos_y",
    "pos_z",
    "vel_x",
    "vel_y",
    "vel_z",
    "grounded",
    "duck_amount",
    "active_weapon_id",
    "inventory_ids",
    "is_scoped",
    "zoom_level",
    "is_reloading",
    "ammo_clip",
    "ammo_reserve",
    "player_alive",
    "health",
    "armor_value",
    "has_helmet",
    "has_defuser",
    "has_bomb",
    "balance",
    "flash_duration",
    "took_fire_damage",
    "team_num",
    "t_score",
    "ct_score",
    "kills",
)

# Team & agent layout constants
TEAM_T = 2
TEAM_CT = 3
CT_SLICE = slice(0, 5)
T_SLICE = slice(5, 10)
NUM_AGENTS = 10

# Dust II radar calibration (1024 x 1024) from SPEC.md & docs/schema_verified.json
DUST2_POS_X = -2476.0
DUST2_POS_Y = 3239.0
DUST2_SCALE = 4.4
RADAR_SIZE = 1024.0
WALKABLE_MASK_SIZE = 256
WORLD_Z_SCALE = 512.0
VEL_NORM_SCALE = 250.0

# Dust II bomb site centers (world coordinates)
DUST2_SITE_A_WORLD: tuple[float, float] = (1120.0, 2500.0)
DUST2_SITE_B_WORLD: tuple[float, float] = (-1580.0, 2600.0)
DUST2_SITE_RADIUS = 600.0

# Timeline & tensor contract shapes (SPEC.md)
TARGET_HZ = 4
DT = 0.25
ROUND_TIME_NORM = 115.0
AGENT_FEAT_DIM = 14
GLOBAL_DIM = 16
NUM_UTILITY_SLOTS = 3
UTILITY_SLOT_DIM = 4
T_HIST = 16
T_FUT = 32
T_PRED = 33
PRED_DIM = 4

# Agent state X [T, 10, 14] feature indices
FEAT_NX = 0
FEAT_NY = 1
FEAT_NZ = 2
FEAT_VX = 3
FEAT_VY = 4
FEAT_SIN_YAW = 5
FEAT_COS_YAW = 6
FEAT_ALIVE = 7
FEAT_HP_NORM = 8
FEAT_HAS_ARMOR = 9
FEAT_WEAPON_TIER = 10
FEAT_IS_FIRING = 11
FEAT_HAS_BOMB = 12
FEAT_TEAM_ID = 13

AGENT_FEATURE_NAMES: tuple[str, ...] = (
    "nx",
    "ny",
    "nz",
    "vx",
    "vy",
    "sin_yaw",
    "cos_yaw",
    "alive",
    "hp_norm",
    "has_armor",
    "weapon_tier",
    "is_firing",
    "has_bomb",
    "team_id",
)

# Fog-of-War constants (SPEC.md)
FOV_HALF_ANGLE_DEG = 65.0
LOS_MAX_DIST = 1800.0
GUNFIRE_HEAR_DIST = 1600.0
FOOTSTEP_HEAR_DIST = 750.0
SPRINT_SPEED_THRESH = 170.0
SMOKE_OCCLUSION_RADIUS = 144.0

# CS2 item definition IDs
WEAPON_ID_C4 = 49
WEAPON_ID_SMOKE = 45
WEAPON_ID_MOLOTOV = 46
WEAPON_ID_INCENDIARY = 48
GRENADE_WEAPON_IDS = frozenset({43, 44, 45, 46, 47, 48})
NON_FIREARM_WEAPON_IDS = frozenset({0, 41, 42, 43, 44, 45, 46, 47, 48, 49, 59})

# Weapon tier mapping: none/knife=0.0, utility/c4/taser=0.2, pistols=0.4,
# smg/shotgun/heavy=0.6, rifles=0.8, snipers=1.0
_SNIPER_IDS = frozenset({9, 11, 38, 40})
_RIFLE_IDS = frozenset({7, 8, 10, 13, 16, 39, 60})
_SMG_HEAVY_IDS = frozenset({14, 17, 19, 23, 24, 25, 26, 27, 28, 29, 33, 34, 35})
_PISTOL_IDS = frozenset({1, 2, 3, 4, 30, 32, 36, 61, 63, 64})
_UTILITY_IDS = frozenset({31, 43, 44, 45, 46, 47, 48, 49})
_KNIFE_MIN_ID = 500


def get_device() -> str:
    """Return best available torch device string: cuda -> mps -> cpu."""
    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def world_to_pixel(
    world_x: np.ndarray | float,
    world_y: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Project CS2 world coordinates to 1024x1024 Dust II radar pixels."""
    wx = np.asarray(world_x, dtype=np.float32)
    wy = np.asarray(world_y, dtype=np.float32)
    px = (wx - DUST2_POS_X) / DUST2_SCALE
    py = (DUST2_POS_Y - wy) / DUST2_SCALE
    return px, py


def world_to_norm(
    world_x: np.ndarray | float,
    world_y: np.ndarray | float,
    world_z: np.ndarray | float | None = None,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project CS2 world coordinates to normalized [-1, 1] radar coordinates."""
    px, py = world_to_pixel(world_x, world_y)
    half = RADAR_SIZE * 0.5
    nx = (px / half) - 1.0
    ny = (py / half) - 1.0
    if world_z is None:
        return nx.astype(np.float32), ny.astype(np.float32)
    wz = np.asarray(world_z, dtype=np.float32)
    nz = np.clip(wz / WORLD_Z_SCALE, -1.0, 1.0)
    return nx.astype(np.float32), ny.astype(np.float32), nz.astype(np.float32)


def norm_to_world(
    nx: np.ndarray | float,
    ny: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert normalized [-1, 1] radar coordinates back to CS2 world coordinates."""
    nx_arr = np.asarray(nx, dtype=np.float32)
    ny_arr = np.asarray(ny, dtype=np.float32)
    half = RADAR_SIZE * 0.5
    px = (nx_arr + 1.0) * half
    py = (ny_arr + 1.0) * half
    wx = px * DUST2_SCALE + DUST2_POS_X
    wy = DUST2_POS_Y - py * DUST2_SCALE
    return wx.astype(np.float32), wy.astype(np.float32)


def norm_to_mask_idx(
    nx: np.ndarray | float,
    ny: np.ndarray | float,
    mask_size: int = WALKABLE_MASK_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert normalized [-1, 1] coordinates to (ix, iy) indices for mask[iy, ix]."""
    nx_arr = np.asarray(nx, dtype=np.float32)
    ny_arr = np.asarray(ny, dtype=np.float32)
    ix = np.clip(np.floor((nx_arr + 1.0) * 0.5 * mask_size).astype(np.int64), 0, mask_size - 1)
    iy = np.clip(np.floor((ny_arr + 1.0) * 0.5 * mask_size).astype(np.int64), 0, mask_size - 1)
    return ix, iy


def _single_weapon_tier(wid: int) -> float:
    if wid <= 0 or wid >= _KNIFE_MIN_ID or wid in (41, 42, 59):
        return 0.0
    if wid in _UTILITY_IDS:
        return 0.2
    if wid in _PISTOL_IDS:
        return 0.4
    if wid in _SMG_HEAVY_IDS:
        return 0.6
    if wid in _RIFLE_IDS:
        return 0.8
    if wid in _SNIPER_IDS:
        return 1.0
    # Fallback for uncommon rifle/SMG IDs
    return 0.6


def weapon_id_to_tier(weapon_id: np.ndarray | int) -> np.ndarray | float:
    """Map CS2 active_weapon_id(s) to normalized tier in [0.0, 1.0]."""
    if np.ndim(weapon_id) == 0:
        return _single_weapon_tier(int(weapon_id))
    arr = np.asarray(weapon_id, dtype=np.int64)
    out = np.full(arr.shape, 0.6, dtype=np.float32)
    out[(arr <= 0) | (arr >= _KNIFE_MIN_ID) | np.isin(arr, (41, 42, 59))] = 0.0
    out[np.isin(arr, tuple(_UTILITY_IDS))] = 0.2
    out[np.isin(arr, tuple(_PISTOL_IDS))] = 0.4
    out[np.isin(arr, tuple(_SMG_HEAVY_IDS))] = 0.6
    out[np.isin(arr, tuple(_RIFLE_IDS))] = 0.8
    out[np.isin(arr, tuple(_SNIPER_IDS))] = 1.0
    return out

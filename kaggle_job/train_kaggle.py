"""Self-contained Kaggle GPU T4 training & held-out ablation script for GhostRadar CS2.

Outputs written strictly to /kaggle/working/ (or --output-dir):
  - flow_dit_dust2.pt
  - lstm_dust2.pt
  - benchmark_results.json
  - ablation_chart.png
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import tarfile
import time
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_ghostradar")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch import nn
from torch.utils.data import DataLoader, Dataset

# =============================================================================
# 1. Verified CS2 Dust II Projection & Tensor Contract Constants (SPEC.md)
# =============================================================================

NUM_AGENTS = 10
CT_SLICE = slice(0, 5)
T_SLICE = slice(5, 10)

DUST2_POS_X = -2476.0
DUST2_POS_Y = 3239.0
DUST2_SCALE = 4.4
RADAR_SIZE = 1024.0
WALKABLE_MASK_SIZE = 256
VEL_NORM_SCALE = 250.0

DUST2_SITE_A_WORLD: tuple[float, float] = (1120.0, 2500.0)
DUST2_SITE_B_WORLD: tuple[float, float] = (-1580.0, 2600.0)

AGENT_FEAT_DIM = 14
HIST_INPUT_DIM = 15  # 14 agent features + is_observed channel
GLOBAL_DIM = 16
NUM_UTILITY_SLOTS = 3
UTILITY_SLOT_DIM = 4
T_HIST = 16
T_FUT = 32
T_PRED = 33
PRED_DIM = 4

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

FOV_HALF_ANGLE_DEG = 65.0
LOS_MAX_DIST = 1800.0
GUNFIRE_HEAR_DIST = 1600.0
FOOTSTEP_HEAR_DIST = 750.0
SPRINT_SPEED_THRESH = 170.0
SMOKE_OCCLUSION_RADIUS = 144.0

_PRED_INDICES = (FEAT_NX, FEAT_NY, FEAT_VX, FEAT_VY)
_SIDE_TO_INT = {"CT": 0, "T": 1, "GOD": 2}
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


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def world_to_norm(world_x: float, world_y: float) -> tuple[float, float]:
    px = (float(world_x) - DUST2_POS_X) / DUST2_SCALE
    py = (DUST2_POS_Y - float(world_y)) / DUST2_SCALE
    half = RADAR_SIZE * 0.5
    return (px / half) - 1.0, (py / half) - 1.0


def norm_to_world_np(
    nx: np.ndarray | float,
    ny: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    nx_arr = np.asarray(nx, dtype=np.float32)
    ny_arr = np.asarray(ny, dtype=np.float32)
    half = RADAR_SIZE * 0.5
    px = (nx_arr + 1.0) * half
    py = (ny_arr + 1.0) * half
    wx = px * DUST2_SCALE + DUST2_POS_X
    wy = DUST2_POS_Y - py * DUST2_SCALE
    return wx.astype(np.float32), wy.astype(np.float32)


def norm_to_world_torch(
    nx: torch.Tensor,
    ny: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = RADAR_SIZE * 0.5
    px = (nx + 1.0) * half
    py = (ny + 1.0) * half
    wx = px * DUST2_SCALE + DUST2_POS_X
    wy = DUST2_POS_Y - py * DUST2_SCALE
    return wx, wy


def norm_to_mask_idx(
    nx: np.ndarray | float,
    ny: np.ndarray | float,
    mask_size: int = WALKABLE_MASK_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    nx_arr = np.asarray(nx, dtype=np.float32)
    ny_arr = np.asarray(ny, dtype=np.float32)
    ix = np.clip(np.floor((nx_arr + 1.0) * 0.5 * mask_size).astype(np.int64), 0, mask_size - 1)
    iy = np.clip(np.floor((ny_arr + 1.0) * 0.5 * mask_size).astype(np.int64), 0, mask_size - 1)
    return ix, iy


_SITE_A_NORM = world_to_norm(*DUST2_SITE_A_WORLD)
_SITE_B_NORM = world_to_norm(*DUST2_SITE_B_WORLD)


# =============================================================================
# 2. Automatic Kaggle Dataset Discovery & Vectorized Fog-of-War Dataset
# =============================================================================


@dataclass
class DatasetPaths:
    root_desc: str
    train_files: list[Path]
    val_files: list[Path]
    test_files: list[Path]
    walkable_mask_path: Path


def _safe_extract_archive(archive_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    name_lower = archive_path.name.lower()
    if name_lower.endswith((".tar", ".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:*") as tf:
            try:
                tf.extractall(path=dest_dir, filter="data")
            except TypeError:
                tf.extractall(path=dest_dir)
    elif name_lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(path=dest_dir)


def locate_and_prepare_dataset(
    explicit_data_dir: Path | None = None,
    max_rounds_per_split: int | None = None,
) -> DatasetPaths:
    """Locate train/val/test .npz files and walkable_mask.npy under /kaggle/input or local path."""
    search_roots: list[Path] = []
    if explicit_data_dir is not None:
        if not explicit_data_dir.exists():
            raise FileNotFoundError(f"Explicit --data-dir does not exist: {explicit_data_dir}")
        search_roots.append(explicit_data_dir)
    else:
        kaggle_in = Path("/kaggle/input")
        if kaggle_in.is_dir() and any(kaggle_in.iterdir()):
            search_roots.append(kaggle_in)
        local_default = Path("data/processed/de_dust2")
        if local_default.is_dir():
            search_roots.append(local_default)

    if not search_roots:
        raise FileNotFoundError(
            "Could not find mounted dataset under /kaggle/input/ or local data/processed/de_dust2."
        )

    # Check if Kaggle left tar/zip archives unextracted
    extract_root = Path("/tmp/ghostradar_extracted_dataset")
    archives_found: list[Path] = []
    for sroot in search_roots:
        for ext in ("*.tar", "*.tar.gz", "*.tgz", "*.zip"):
            archives_found.extend(sorted(sroot.rglob(ext)))

    def _scan_roots(roots: Sequence[Path]) -> tuple[Path | None, dict[str, list[Path]]]:
        wm_candidate: Path | None = None
        split_npz: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
        seen_paths: set[Path] = set()
        for r in roots:
            if not r.exists():
                continue
            for wm in sorted(r.rglob("walkable_mask.npy")):
                wm_candidate = wm
                break
            for npz_p in sorted(r.rglob("*.npz")):
                resolved = npz_p.resolve()
                if resolved in seen_paths:
                    continue
                parts_lower = [part.lower() for part in npz_p.relative_to(r).parts[:-1]]
                for split_name in ("train", "val", "test"):
                    if split_name in parts_lower:
                        split_npz[split_name].append(npz_p)
                        seen_paths.add(resolved)
                        break
        return wm_candidate, split_npz

    wm_path, split_map = _scan_roots(search_roots)

    if (
        wm_path is None
        or not split_map["train"]
        or not split_map["val"]
        or not split_map["test"]
    ) and archives_found:
        print(f"[dataset] Extracting {len(archives_found)} archive(s) to {extract_root} ...")
        for arch in archives_found:
            target_sub = extract_root / arch.stem.replace(".tar", "")
            _safe_extract_archive(arch, target_sub)
        wm_path, split_map = _scan_roots([*search_roots, extract_root])

    if wm_path is None:
        raise FileNotFoundError(
            f"walkable_mask.npy not found under {[str(r) for r in search_roots]}"
        )
    for split_name in ("train", "val", "test"):
        if not split_map[split_name]:
            raise FileNotFoundError(
                f"No .npz files found for split={split_name!r} under {[str(r) for r in search_roots]}"
            )

    train_files = sorted(split_map["train"])
    val_files = sorted(split_map["val"])
    test_files = sorted(split_map["test"])
    if max_rounds_per_split is not None:
        train_files = train_files[:max_rounds_per_split]
        val_files = val_files[:max_rounds_per_split]
        test_files = test_files[:max_rounds_per_split]

    return DatasetPaths(
        root_desc=str(wm_path.parent),
        train_files=train_files,
        val_files=val_files,
        test_files=test_files,
        walkable_mask_path=wm_path,
    )


def extract_active_smokes(g_frame: np.ndarray) -> np.ndarray:
    smokes: list[tuple[float, float]] = []
    for slot_i in range(NUM_UTILITY_SLOTS):
        base = 4 + slot_i * UTILITY_SLOT_DIM
        if base + 3 >= g_frame.shape[0]:
            break
        if float(g_frame[base]) > 0.5 and float(g_frame[base + 1]) > 0.5:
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
            proj = max(0.0, min(1.0, float(np.dot(s_xy - p1, seg)) / seg_len_sq))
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
    if active_smokes is not None and active_smokes.shape[0] > 0:
        wx1, wy1 = norm_to_world_np(nx1, ny1)
        wx2, wy2 = norm_to_world_np(nx2, ny2)
        swx, swy = norm_to_world_np(active_smokes[:, 0], active_smokes[:, 1])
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


def compute_obs_mask_fast(
    x_tensor: np.ndarray,
    observer_side: str,
    walkable_mask: np.ndarray | None = None,
    g_tensor: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized causal [T, 10] Fog-of-War observation mask (bit-identical to fog_of_war.py)."""
    side = observer_side.upper().strip()
    num_frames = x_tensor.shape[0]
    if side == "GOD":
        return np.ones((num_frames, NUM_AGENTS), dtype=bool)
    if side == "CT":
        f_idx = np.arange(0, 5, dtype=np.int64)
        e_idx = np.arange(5, 10, dtype=np.int64)
    elif side == "T":
        f_idx = np.arange(5, 10, dtype=np.int64)
        e_idx = np.arange(0, 5, dtype=np.int64)
    else:
        raise ValueError(f"Unsupported observer_side: {observer_side!r}")

    obs_mask = np.zeros((num_frames, NUM_AGENTS), dtype=bool)
    obs_mask[:, f_idx] = True

    nx_all = x_tensor[:, :, FEAT_NX]
    ny_all = x_tensor[:, :, FEAT_NY]
    wx_all, wy_all = norm_to_world_np(nx_all, ny_all)
    alive_all = x_tensor[:, :, FEAT_ALIVE] > 0.5
    firing_all = x_tensor[:, :, FEAT_IS_FIRING] > 0.5
    speed_all = np.hypot(x_tensor[:, :, FEAT_VX], x_tensor[:, :, FEAT_VY]) * VEL_NORM_SCALE
    cos_yaw = x_tensor[:, :, FEAT_COS_YAW]
    sin_yaw = x_tensor[:, :, FEAT_SIN_YAW]

    # Dead enemies revealed via kill feed
    e_alive = alive_all[:, e_idx]  # [T, 5]
    obs_mask[:, e_idx] = ~e_alive

    f_alive = alive_all[:, f_idx]  # [T, 5]
    # Pairwise distances [T, 5_f, 5_e]
    dx = wx_all[:, e_idx][:, None, :] - wx_all[:, f_idx][:, :, None]
    dy = wy_all[:, e_idx][:, None, :] - wy_all[:, f_idx][:, :, None]
    dist = np.hypot(dx, dy)

    pair_active = f_alive[:, :, None] & e_alive[:, None, :]
    heard_gun = pair_active & firing_all[:, e_idx][:, None, :] & (dist < GUNFIRE_HEAR_DIST)
    heard_step = pair_active & (speed_all[:, e_idx][:, None, :] > SPRINT_SPEED_THRESH) & (
        dist < FOOTSTEP_HEAR_DIST
    )
    audio_spotted = np.any(heard_gun | heard_step, axis=1)  # [T, 5_e]
    obs_mask[:, e_idx] |= audio_spotted

    # Candidate visual checks: only where enemy is still unspotted, alive, dist < 1800, and in FOV
    cos_fov_thresh = float(np.cos(np.deg2rad(FOV_HALF_ANGLE_DEG)))
    safe_dist = np.maximum(dist, 1e-6)
    dot = (dx / safe_dist) * cos_yaw[:, f_idx][:, :, None] + (dy / safe_dist) * sin_yaw[
        :, f_idx
    ][:, :, None]
    in_fov = (dist <= 1e-3) | (dot >= cos_fov_thresh)
    vis_candidates = pair_active & (~obs_mask[:, e_idx][:, None, :]) & (dist < LOS_MAX_DIST) & in_fov

    cand_t, cand_e_local = np.nonzero(np.any(vis_candidates, axis=1))
    smokes_cache: dict[int, np.ndarray] = {}
    for t_i, el_i in zip(cand_t.tolist(), cand_e_local.tolist(), strict=False):
        e_global = int(e_idx[el_i])
        if obs_mask[t_i, e_global]:
            continue
        if t_i not in smokes_cache:
            smokes_cache[t_i] = (
                extract_active_smokes(g_tensor[t_i])
                if g_tensor is not None
                else np.zeros((0, 2), dtype=np.float32)
            )
        active_smokes = smokes_cache[t_i]
        enx = float(nx_all[t_i, e_global])
        eny = float(ny_all[t_i, e_global])
        fl_indices = np.nonzero(vis_candidates[t_i, :, el_i])[0]
        for fl_i in fl_indices.tolist():
            f_global = int(f_idx[fl_i])
            if has_walkable_los(
                float(nx_all[t_i, f_global]),
                float(ny_all[t_i, f_global]),
                enx,
                eny,
                walkable_mask=walkable_mask,
                active_smokes=active_smokes,
            ):
                obs_mask[t_i, e_global] = True
                break

    return obs_mask


def apply_fog_of_war(x_tensor: np.ndarray, obs_mask: np.ndarray) -> np.ndarray:
    masked = np.array(x_tensor, dtype=np.float32, copy=True)
    unobs = ~obs_mask
    if np.any(unobs):
        for feat_idx in _ZEROED_UNOBSERVED_FEATURES:
            masked[unobs, feat_idx] = 0.0
    is_obs_chan = obs_mask.astype(np.float32)[..., None]
    return np.concatenate([masked, is_obs_chan], axis=-1)


@dataclass
class _LoadedRound:
    round_id: str
    x_arr: np.ndarray
    g_arr: np.ndarray
    obs_masks: dict[str, np.ndarray]


class KaggleGhostDataset(Dataset[dict[str, torch.Tensor]]):
    """Sliding-window 4 Hz Fog-of-War dataset built from explicit .npz file list."""

    def __init__(
        self,
        npz_paths: Sequence[Path],
        walkable_mask: np.ndarray,
        stride: int = 4,
        sides: tuple[str, ...] = ("CT", "T"),
        t_hist: int = T_HIST,
        t_fut: int = T_FUT,
    ) -> None:
        super().__init__()
        self.t_hist = t_hist
        self.t_fut = t_fut
        self.sides = sides
        self.rounds: list[_LoadedRound] = []
        self.samples: list[tuple[int, int, str]] = []

        for path in npz_paths:
            with np.load(path, allow_pickle=False) as data:
                x_arr = np.asarray(data["X"], dtype=np.float32)
                g_arr = np.asarray(data["G"], dtype=np.float32)

            num_frames = x_arr.shape[0]
            if num_frames < self.t_hist + self.t_fut:
                continue

            obs_masks = {
                side: compute_obs_mask_fast(
                    x_arr, observer_side=side, walkable_mask=walkable_mask, g_tensor=g_arr
                )
                for side in self.sides
            }
            round_idx = len(self.rounds)
            self.rounds.append(
                _LoadedRound(round_id=path.stem, x_arr=x_arr, g_arr=g_arr, obs_masks=obs_masks)
            )
            alive_any = np.any(x_arr[:, :, FEAT_ALIVE] > 0.5, axis=1)
            for t0 in range(self.t_hist - 1, num_frames - self.t_fut, stride):
                if not alive_any[t0]:
                    continue
                for side in self.sides:
                    self.samples.append((round_idx, t0, side))

        if not self.samples:
            raise ValueError("No valid sliding-window samples generated from provided .npz files")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        round_idx, t0, side = self.samples[idx]
        rnd = self.rounds[round_idx]
        h_start = t0 - self.t_hist + 1
        h_end = t0 + 1
        f_start = t0
        f_end = t0 + self.t_fut + 1

        x_hist = rnd.x_arr[h_start:h_end]
        obs_hist = rnd.obs_masks[side][h_start:h_end]
        hist_masked = apply_fog_of_war(x_hist, obs_hist)

        x_fut = rnd.x_arr[f_start:f_end]
        fut_targets = x_fut[:, :, list(_PRED_INDICES)]
        fut_alive = x_fut[:, :, FEAT_ALIVE]
        cond = rnd.g_arr[h_start:h_end]

        return {
            "hist": torch.from_numpy(hist_masked.copy()),
            "fut": torch.from_numpy(fut_targets.copy()),
            "fut_alive": torch.from_numpy(fut_alive.copy()),
            "obs_mask": torch.from_numpy(obs_hist.copy()),
            "cond": torch.from_numpy(cond.copy()),
            "observer_side": torch.tensor(_SIDE_TO_INT[side], dtype=torch.long),
        }


# =============================================================================
# 3. Models: FlowMatchingDiT (~14.0M), 12-Step RK2 Sampler, and LSTM Baseline
#    (100% key-compatible with src/ghostradar/models/*)
# =============================================================================


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_wall_penalty_field(
    walkable_mask: np.ndarray | torch.Tensor,
    dist_norm_px: float = 16.0,
) -> torch.Tensor:
    mask_np = (
        walkable_mask.detach().cpu().numpy()
        if isinstance(walkable_mask, torch.Tensor)
        else np.asarray(walkable_mask)
    )
    is_wall = mask_np <= 0
    if not np.any(is_wall):
        return torch.zeros(mask_np.shape[:2], dtype=torch.float32)
    dist_px = ndimage.distance_transform_edt(is_wall)
    return torch.from_numpy((dist_px / max(dist_norm_px, 1.0)).astype(np.float32))


def bilinear_sample_2d(
    field_2d: torch.Tensor,
    nx: torch.Tensor,
    ny: torch.Tensor,
) -> torch.Tensor:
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
    def __init__(self, num_bands: int = 6) -> None:
        super().__init__()
        self.num_bands = num_bands
        freqs = (2.0 ** torch.arange(num_bands, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)
        self.out_dim = 2 + 4 * num_bands

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        freqs = self.freqs.to(dtype=xy.dtype, device=xy.device)
        angles = xy.unsqueeze(-1) * freqs
        return torch.cat([xy, torch.sin(angles).flatten(-2), torch.cos(angles).flatten(-2)], dim=-1)


class SinusoidalTimeEmbedding(nn.Module):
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
        return self.mlp(emb.to(dtype=self.mlp[0].weight.dtype))


class FusedSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.proj = nn.Linear(d_model, d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        return self.proj(out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model))


class FusedCrossAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=True)
        self.proj = nn.Linear(d_model, d_model, bias=True)

    def project_kv(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        *lead, kv_len, _ = context.shape
        kv = self.kv_proj(context).view(*lead, kv_len, 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=-3)
        return k.transpose(-3, -2), v.transpose(-3, -2)

    def forward_cached(self, x: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        bsz, q_len, d_model = x.shape
        q = self.q_proj(x).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).contiguous().view(bsz, q_len, d_model))


class FeedForward(nn.Module):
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
    def __init__(self, d_model: int, n_heads: int, cond_dim: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.t_norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.t_self_attn = FusedSelfAttention(d_model, n_heads)
        self.t_norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.t_cross_attn = FusedCrossAttention(d_model, n_heads)
        self.t_norm3 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.t_mlp = FeedForward(d_model, mlp_ratio)
        self.t_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 9 * d_model, bias=True))

        self.s_norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.s_self_attn = FusedSelfAttention(d_model, n_heads)
        self.s_norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.s_cross_attn = FusedCrossAttention(d_model, n_heads)
        self.s_norm3 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.s_mlp = FeedForward(d_model, mlp_ratio)
        self.s_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 9 * d_model, bias=True))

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
        bk, t_len, n_agents, d_model = x.shape
        b_scene = cond_b.shape[0]
        k_samples = bk // b_scene

        t_mod_b = self.t_adaLN(cond_b).permute(0, 2, 1, 3)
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

        s_mod_b = self.s_adaLN(cond_b)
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
    def __init__(self, d_model: int, cond_dim: int, out_dim: int = PRED_DIM) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 2 * d_model, bias=True))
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
            mod = mod_b.unsqueeze(1).expand(
                b_scene, k_samples, t_len, n_agents, 2 * d_model
            ).reshape(bk, t_len, n_agents, 2 * d_model)
        else:
            mod = mod_b
        shift, scale = mod.chunk(2, dim=-1)
        return self.proj(_modulate(self.norm(x), shift, scale))


@dataclass
class EncodedContext:
    agent_hist_tokens: torch.Tensor
    tactical_tokens: torch.Tensor
    agent_cond: torch.Tensor
    cond_last: torch.Tensor
    obs_t0: torch.Tensor
    alive_t0: torch.Tensor
    pos_t0: torch.Tensor
    vel_t0: torch.Tensor
    hist_kv_cache: list[tuple[torch.Tensor, torch.Tensor]]
    tac_kv_cache: list[tuple[torch.Tensor, torch.Tensor]]


def _compute_spatial_tactical_features(xy: torch.Tensor, cond_last_b: torch.Tensor) -> torch.Tensor:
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
        feats.extend([dx, dy, prox * is_smoke, prox * (1.0 - is_smoke)])

    planted = cond_last_b[:, 1].view(b_scene, 1, 1, 1)
    bx = cond_last_b[:, 2].view(b_scene, 1, 1, 1)
    by = cond_last_b[:, 3].view(b_scene, 1, 1, 1)
    b_prox = planted * torch.exp(-((nx - bx).pow(2) + (ny - by).pow(2)) / (2.0 * 0.16**2))
    feats.extend([(nx - bx) * planted, (ny - by) * planted, b_prox])

    sa_x, sa_y = _SITE_A_NORM
    sb_x, sb_y = _SITE_B_NORM
    site_sigma_sq = 2.0 * (0.25**2)
    sa_prox = torch.exp(-((nx - sa_x).pow(2) + (ny - sa_y).pow(2)) / site_sigma_sq)
    sb_prox = torch.exp(-((nx - sb_x).pow(2) + (ny - sb_y).pow(2)) / site_sigma_sq)
    feats.extend([nx - sa_x, ny - sa_y, sa_prox, sb_prox])

    return torch.stack(feats, dim=-1).view(bk, t_len, n_agents, 19)


class FlowMatchingDiT(nn.Module):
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

        self.fourier2d = Fourier2DEmbedding(num_bands=6)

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
        bsz, t_hist, n_agents, _ = hist.shape
        device = hist.device
        dtype = hist.dtype

        obs_f = obs_mask.to(dtype=dtype)
        hist_fourier = self.fourier2d(hist[..., :2]) * obs_f.unsqueeze(-1)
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
        h = self.hist_norm(h)

        agent_hist_tokens = h.permute(0, 2, 1, 3).contiguous()
        h_last = h[:, -1]
        h_mean = h.mean(dim=1)
        obs_rate = obs_f.mean(dim=1).unsqueeze(-1)
        obs_t0 = obs_f[:, -1]
        alive_t0 = hist[:, -1, :, FEAT_ALIVE]

        agent_cond = self.agent_cond_proj(
            torch.cat([h_last, h_mean, obs_rate, obs_t0.unsqueeze(-1)], dim=-1)
        ).unsqueeze(1)

        cond_last = cond[:, -1]
        bomb_fourier = self.fourier2d(cond_last[:, 2:4]) * cond_last[:, 1:2]
        bomb_tok = self.bomb_token_proj(
            torch.cat([cond_last[:, :4], bomb_fourier], dim=-1)
        ).unsqueeze(1)

        util_toks: list[torch.Tensor] = []
        for slot_i in range(NUM_UTILITY_SLOTS):
            base = 4 + slot_i * UTILITY_SLOT_DIM
            u_slot = cond_last[:, base : base + 4]
            u_fourier = self.fourier2d(u_slot[:, 2:4]) * u_slot[:, 0:1]
            slot_onehot = F.one_hot(
                torch.full((bsz,), slot_i, device=device, dtype=torch.long),
                num_classes=NUM_UTILITY_SLOTS,
            ).to(dtype=dtype)
            util_toks.append(self.util_token_proj(torch.cat([u_slot, u_fourier, slot_onehot], dim=-1)))
        tactical_tokens = torch.cat([h_last, bomb_tok, torch.stack(util_toks, dim=1)], dim=1)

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

    def denoise(self, y_tau: torch.Tensor, tau: torch.Tensor, ctx: EncodedContext) -> torch.Tensor:
        bk, t_pred, n_agents, _ = y_tau.shape
        b_scene = ctx.cond_last.shape[0]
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
        alive_exp = alive_b.expand(b_scene, k_samples, t_pred, n_agents, 1).reshape(
            bk, t_pred, n_agents, 1
        )

        x = self.traj_in_proj(
            torch.cat([y_tau, fourier_xy, spatial_tac, delta_pos, delta_vel, obs_exp, alive_exp], dim=-1)
        )
        agent_ids = torch.arange(n_agents, device=device)
        team_ids = (agent_ids >= 5).long()
        x = x + self.pred_time_emb[:, :t_pred].to(dtype=x.dtype)
        x = x + self.agent_emb(agent_ids).view(1, 1, n_agents, self.d_model)
        x = x + self.team_emb(team_ids).view(1, 1, n_agents, self.d_model)

        if tau.ndim == 0:
            tau_b = tau.expand(b_scene)
        elif tau.numel() == b_scene:
            tau_b = tau.view(b_scene)
        else:
            tau_b = tau.view(b_scene, k_samples)[:, 0]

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
        ctx = self.encode_context(hist, obs_mask, cond, observer_side)
        return self.denoise(y_tau, tau, ctx)


def compute_flow_matching_loss(
    model: FlowMatchingDiT,
    batch: dict[str, torch.Tensor],
    wall_penalty_field: torch.Tensor | None = None,
    boundary_weight: float = 0.15,
    ghost_t0_weight: float = 4.0,
) -> tuple[torch.Tensor, dict[str, float]]:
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

    z = torch.randn_like(y_1)
    y_0 = torch.where(clamped_mask.unsqueeze(-1), known_exp, z)

    tau_vec = torch.rand(bsz, device=device, dtype=torch.float32)
    tau_4d = tau_vec.view(bsz, 1, 1, 1)
    y_tau = ((1.0 - tau_4d) * y_0.float() + tau_4d * y_1.float()).to(dtype=hist.dtype)

    v_pred = model(y_tau, tau_vec, hist, obs_mask, cond, observer_side)
    v_pred_f = v_pred.float()
    v_target_f = y_1.float() - y_0.float()

    active_mask = ((fut_alive > 0.5) & (~clamped_mask)).float()
    token_weights = active_mask.clone()
    token_weights[:, 0, :] = token_weights[:, 0, :] * ghost_t0_weight

    sq_err = (v_pred_f - v_target_f).pow(2).mean(dim=-1)
    flow_loss = (sq_err * token_weights).sum() / token_weights.sum().clamp_min(1.0)

    y1_hat = y_tau.float() + (1.0 - tau_4d) * v_pred_f
    nx_hat = y1_hat[..., 0]
    ny_hat = y1_hat[..., 1]

    oob_pen = F.relu(nx_hat.abs() - 1.0).pow(2) + F.relu(ny_hat.abs() - 1.0).pow(2)
    wall_pen = (
        bilinear_sample_2d(wall_penalty_field, nx_hat, ny_hat)
        if wall_penalty_field is not None
        else torch.zeros_like(oob_pen)
    )
    tau_gate = (0.25 + 0.75 * tau_vec).view(bsz, 1, 1)
    boundary_loss = ((wall_pen + oob_pen) * tau_gate * active_mask).sum() / active_mask.sum().clamp_min(
        1.0
    )

    total_loss = flow_loss + boundary_weight * boundary_loss
    return total_loss, {
        "loss": float(total_loss.detach().item()),
        "flow_loss": float(flow_loss.detach().item()),
        "boundary_loss": float(boundary_loss.detach().item()),
    }


def _clamp_inpainting_constraints(
    y: torch.Tensor,
    known_t0: torch.Tensor,
    obs_t0: torch.Tensor,
    dead_t0: torch.Tensor,
) -> torch.Tensor:
    y_t0 = torch.where(obs_t0, known_t0, y[:, :, 0, :, :])
    y = y.clone()
    y[:, :, 0, :, :] = y_t0
    return torch.where(dead_t0, known_t0.unsqueeze(2).expand_as(y), y)


@torch.no_grad()
def sample_trajectories(
    model: FlowMatchingDiT,
    hist: torch.Tensor,
    obs_mask: torch.Tensor,
    cond: torch.Tensor,
    observer_side: torch.Tensor,
    num_samples: int = 20,
    num_steps: int = 12,
) -> torch.Tensor:
    bsz = hist.shape[0]
    device = hist.device
    dtype = hist.dtype
    total_bk = bsz * num_samples

    ctx_b = model.encode_context(hist, obs_mask, cond, observer_side)

    alive_t0 = hist[:, -1, :, FEAT_ALIVE] > 0.5
    dead_t0 = (~alive_t0).view(bsz, 1, 1, NUM_AGENTS, 1)
    obs_t0 = obs_mask[:, -1].bool().view(bsz, 1, NUM_AGENTS, 1)

    known_t0 = hist[:, -1, :, _PRED_INDICES].clone()
    known_t0[..., 2:] = torch.where(alive_t0.unsqueeze(-1), known_t0[..., 2:], 0.0)
    known_t0 = known_t0.unsqueeze(1)

    shape = (bsz, num_samples, T_PRED, NUM_AGENTS, PRED_DIM)
    flat_shape = (total_bk, T_PRED, NUM_AGENTS, PRED_DIM)
    y = torch.randn(shape, device=device, dtype=dtype)
    y = _clamp_inpainting_constraints(y, known_t0, obs_t0, dead_t0)

    dt = 1.0 / float(num_steps)
    for step in range(num_steps):
        t_cur = step * dt
        t_mid = t_cur + 0.5 * dt

        tau_cur = torch.full((bsz,), t_cur, device=device, dtype=torch.float32)
        v1 = model.denoise(y.view(flat_shape), tau_cur, ctx_b).view(shape)

        y_mid = _clamp_inpainting_constraints(y + (0.5 * dt) * v1, known_t0, obs_t0, dead_t0)

        tau_mid = torch.full((bsz,), t_mid, device=device, dtype=torch.float32)
        v2 = model.denoise(y_mid.view(flat_shape), tau_mid, ctx_b).view(shape)

        y = _clamp_inpainting_constraints(y + dt * v2, known_t0, obs_t0, dead_t0)

    y = torch.cat([y[..., :2].clamp(-1.0, 1.0), y[..., 2:]], dim=-1)
    return _clamp_inpainting_constraints(y, known_t0, obs_t0, dead_t0)


class MultiAgentLSTMBaseline(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 2,
        t_pred: int = T_PRED,
        pred_dim: int = PRED_DIM,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.t_pred = t_pred
        self.pred_dim = pred_dim

        self.agent_emb = nn.Embedding(NUM_AGENTS, 16)
        self.team_emb = nn.Embedding(2, 8)
        self.side_emb = nn.Embedding(3, 8)

        in_dim = HIST_INPUT_DIM + GLOBAL_DIM + 16 + 8 + 8 + 1
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, t_pred * pred_dim),
        )

    def forward(
        self,
        hist: torch.Tensor,
        obs_mask: torch.Tensor,
        cond: torch.Tensor,
        observer_side: torch.Tensor,
    ) -> torch.Tensor:
        bsz, t_hist, n_agents, _ = hist.shape
        device = hist.device
        dtype = hist.dtype

        cond_exp = cond.unsqueeze(2).expand(bsz, t_hist, n_agents, GLOBAL_DIM)
        obs_f = obs_mask.to(dtype=dtype).unsqueeze(-1)
        agent_ids = torch.arange(n_agents, device=device)
        team_ids = (agent_ids >= 5).long()

        a_emb = self.agent_emb(agent_ids).view(1, 1, n_agents, 16).expand(bsz, t_hist, n_agents, 16)
        tm_emb = self.team_emb(team_ids).view(1, 1, n_agents, 8).expand(bsz, t_hist, n_agents, 8)
        s_emb = (
            self.side_emb(observer_side.long())
            .view(bsz, 1, 1, 8)
            .expand(bsz, t_hist, n_agents, 8)
        )

        x_proj = self.in_proj(torch.cat([hist, cond_exp, a_emb, tm_emb, s_emb, obs_f], dim=-1))
        seq = x_proj.permute(0, 2, 1, 3).reshape(bsz * n_agents, t_hist, self.hidden_dim)
        lstm_out, _ = self.lstm(seq)
        h_agent = lstm_out[:, -1, :].view(bsz, n_agents, self.hidden_dim)

        ct_ctx = h_agent[:, :5, :].mean(dim=1, keepdim=True).expand(bsz, n_agents, self.hidden_dim)
        t_ctx = h_agent[:, 5:, :].mean(dim=1, keepdim=True).expand(bsz, n_agents, self.hidden_dim)
        out = self.head(torch.cat([h_agent, ct_ctx, t_ctx], dim=-1)).view(
            bsz, n_agents, self.t_pred, self.pred_dim
        )
        return out.permute(0, 2, 1, 3).contiguous()

    @torch.no_grad()
    def predict(
        self,
        hist: torch.Tensor,
        obs_mask: torch.Tensor,
        cond: torch.Tensor,
        observer_side: torch.Tensor,
        clamp_observed: bool = True,
    ) -> torch.Tensor:
        y = self.forward(hist, obs_mask, cond, observer_side)
        y = torch.cat([y[..., :2].clamp(-1.0, 1.0), y[..., 2:]], dim=-1)
        if not clamp_observed:
            return y

        alive_t0 = hist[:, -1, :, FEAT_ALIVE] > 0.5
        dead_t0 = (~alive_t0).unsqueeze(1).unsqueeze(-1)
        obs_t0 = obs_mask[:, -1].bool().unsqueeze(-1)
        known_t0 = hist[:, -1, :, _PRED_INDICES].clone()
        known_t0[..., 2:] = torch.where(alive_t0.unsqueeze(-1), known_t0[..., 2:], 0.0)

        y = y.clone()
        y[:, 0, :, :] = torch.where(obs_t0, known_t0, y[:, 0, :, :])
        return torch.where(dead_t0, known_t0.unsqueeze(1).expand_as(y), y)


def compute_lstm_loss(
    model: MultiAgentLSTMBaseline,
    batch: dict[str, torch.Tensor],
    ghost_t0_weight: float = 4.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    hist = batch["hist"]
    y_true = batch["fut"]
    fut_alive = batch["fut_alive"]
    obs_mask = batch["obs_mask"]
    cond = batch["cond"]
    observer_side = batch["observer_side"]

    obs_t0 = obs_mask[:, -1].bool()
    alive_t0 = hist[:, -1, :, FEAT_ALIVE] > 0.5
    dead_t0 = ~alive_t0

    clamped_mask = torch.zeros_like(fut_alive, dtype=torch.bool)
    clamped_mask[:, 0, :] = obs_t0
    clamped_mask = clamped_mask | dead_t0.unsqueeze(1)

    y_pred = model(hist, obs_mask, cond, observer_side)
    sq_err = (y_pred.float() - y_true.float()).pow(2).mean(dim=-1)

    active_mask = ((fut_alive > 0.5) & (~clamped_mask)).float()
    weights = active_mask.clone()
    weights[:, 0, :] = weights[:, 0, :] * ghost_t0_weight

    loss = (sq_err * weights).sum() / weights.sum().clamp_min(1.0)
    return loss, {"loss": float(loss.detach().item())}


# =============================================================================
# 4. Training & Held-Out Ablation Pipeline with Hard 90-Minute Safety Clock
# =============================================================================


class ModelEMA:
    """Lightweight exponential moving average of FlowMatchingDiT weights."""

    def __init__(self, model: nn.Module, decay: float = 0.998) -> None:
        self.decay = decay
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for ema_p, src_p in zip(self.ema_model.parameters(), model.parameters(), strict=True):
            ema_p.lerp_(src_p.detach(), 1.0 - self.decay)
        for ema_b, src_b in zip(self.ema_model.buffers(), model.buffers(), strict=True):
            ema_b.copy_(src_b.detach())


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in batch.items():
        if v.is_floating_point():
            out[k] = v.to(device=device, dtype=torch.float32, non_blocking=(device.type == "cuda"))
        else:
            out[k] = v.to(device=device, non_blocking=(device.type == "cuda"))
    return out


@torch.no_grad()
def evaluate_val_loss_flow(
    model: FlowMatchingDiT,
    val_loader: DataLoader[dict[str, torch.Tensor]],
    wall_field: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    max_batches: int | None = None,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    for b_idx, raw_batch in enumerate(val_loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        batch = _move_batch(raw_batch, device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            loss, _ = compute_flow_matching_loss(model, batch, wall_penalty_field=wall_field)
        total += float(loss.item())
        count += 1
    return total / max(count, 1)


@torch.no_grad()
def evaluate_val_loss_lstm(
    model: MultiAgentLSTMBaseline,
    val_loader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
    use_amp: bool,
    max_batches: int | None = None,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    for b_idx, raw_batch in enumerate(val_loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        batch = _move_batch(raw_batch, device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            loss, _ = compute_lstm_loss(model, batch)
        total += float(loss.item())
        count += 1
    return total / max(count, 1)


def train_flow_dit(
    model: FlowMatchingDiT,
    train_loader: DataLoader[dict[str, torch.Tensor]],
    val_loader: DataLoader[dict[str, torch.Tensor]],
    wall_field: torch.Tensor,
    device: torch.device,
    epochs: int,
    lr: float,
    ckpt_path: Path,
    deadline_monotonic: float,
    max_batches_per_epoch: int | None = None,
) -> list[dict[str, float]]:
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.95))
    total_steps = max(1, epochs * (max_batches_per_epoch or len(train_loader)))
    warmup_steps = min(max(1, 3 * len(train_loader)), total_steps // 5 + 1)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    ema = ModelEMA(model, decay=0.997 if max_batches_per_epoch is None else 0.5)

    best_val = float("inf")
    history: list[dict[str, float]] = []
    saved_once = False

    def _save_ckpt(ep: int, val_l: float, eval_net: FlowMatchingDiT) -> None:
        nonlocal saved_once
        payload = {
            "model_name": "flow_dit",
            "model_config": {
                "d_model": model.d_model,
                "n_heads": model.n_heads,
                "n_blocks": model.n_blocks,
                "cond_dim": model.cond_dim,
                "t_hist": model.t_hist,
                "t_pred": model.t_pred,
            },
            "state_dict": {k: v.detach().cpu() for k, v in eval_net.state_dict().items()},
            "best_epoch": ep,
            "best_val_loss": val_l,
            "history": history,
        }
        torch.save(payload, ckpt_path)
        saved_once = True

    for epoch in range(1, epochs + 1):
        if time.monotonic() >= deadline_monotonic and saved_once:
            print(f"[flow_dit] Reached stage safety clock before epoch {epoch}; stopping cleanly.")
            break

        model.train()
        ep_t0 = time.monotonic()
        sum_loss = 0.0
        sum_flow = 0.0
        sum_bnd = 0.0
        steps = 0
        timed_out_mid_epoch = False

        for b_idx, raw_batch in enumerate(train_loader):
            if max_batches_per_epoch is not None and b_idx >= max_batches_per_epoch:
                break
            if b_idx > 0 and b_idx % 100 == 0 and time.monotonic() >= deadline_monotonic and saved_once:
                timed_out_mid_epoch = True
                break

            batch = _move_batch(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss, m_dict = compute_flow_matching_loss(
                    model, batch, wall_penalty_field=wall_field
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)

            sum_loss += m_dict["loss"]
            sum_flow += m_dict["flow_loss"]
            sum_bnd += m_dict["boundary_loss"]
            steps += 1

        if steps == 0:
            break

        eval_model = ema.ema_model if epoch >= 3 else model
        val_loss = evaluate_val_loss_flow(
            eval_model,
            val_loader,
            wall_field=wall_field,
            device=device,
            use_amp=use_amp,
            max_batches=max_batches_per_epoch,
        )
        ep_sec = time.monotonic() - ep_t0
        rec = {
            "epoch": float(epoch),
            "train_loss": sum_loss / steps,
            "train_flow_loss": sum_flow / steps,
            "train_boundary_loss": sum_bnd / steps,
            "val_loss": val_loss,
            "epoch_sec": ep_sec,
        }
        history.append(rec)

        if val_loss <= best_val or not saved_once:
            best_val = min(best_val, val_loss)
            _save_ckpt(epoch, val_loss, eval_model)

        print(
            f"[flow_dit] ep {epoch:02d}/{epochs} | train={rec['train_loss']:.4f} "
            f"(flow={rec['train_flow_loss']:.4f}, bnd={rec['train_boundary_loss']:.4f}) | "
            f"val={val_loss:.4f} (best={best_val:.4f}) | {ep_sec:.1f}s"
        )
        if timed_out_mid_epoch:
            print(f"[flow_dit] Safety clock triggered mid-epoch {epoch}; checkpoint saved.")
            break

    if not saved_once:
        _save_ckpt(0, float("inf"), model)
    return history


def train_lstm_baseline(
    model: MultiAgentLSTMBaseline,
    train_loader: DataLoader[dict[str, torch.Tensor]],
    val_loader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
    epochs: int,
    lr: float,
    ckpt_path: Path,
    deadline_monotonic: float,
    max_batches_per_epoch: int | None = None,
) -> list[dict[str, float]]:
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.05
    )

    best_val = float("inf")
    history: list[dict[str, float]] = []
    saved_once = False

    def _save_ckpt(ep: int, val_l: float) -> None:
        nonlocal saved_once
        payload = {
            "model_name": "lstm_baseline",
            "model_config": {
                "hidden_dim": model.hidden_dim,
                "num_layers": model.num_layers,
                "t_pred": model.t_pred,
                "pred_dim": model.pred_dim,
            },
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "best_epoch": ep,
            "best_val_loss": val_l,
            "history": history,
        }
        torch.save(payload, ckpt_path)
        saved_once = True

    for epoch in range(1, epochs + 1):
        if time.monotonic() >= deadline_monotonic and saved_once:
            print(f"[lstm] Reached stage safety clock before epoch {epoch}; stopping cleanly.")
            break

        model.train()
        ep_t0 = time.monotonic()
        sum_loss = 0.0
        steps = 0
        timed_out_mid_epoch = False

        for b_idx, raw_batch in enumerate(train_loader):
            if max_batches_per_epoch is not None and b_idx >= max_batches_per_epoch:
                break
            if b_idx > 0 and b_idx % 200 == 0 and time.monotonic() >= deadline_monotonic and saved_once:
                timed_out_mid_epoch = True
                break

            batch = _move_batch(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss, m_dict = compute_lstm_loss(model, batch)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            sum_loss += m_dict["loss"]
            steps += 1

        if steps == 0:
            break

        scheduler.step()
        val_loss = evaluate_val_loss_lstm(
            model,
            val_loader,
            device=device,
            use_amp=use_amp,
            max_batches=max_batches_per_epoch,
        )
        ep_sec = time.monotonic() - ep_t0
        rec = {
            "epoch": float(epoch),
            "train_loss": sum_loss / steps,
            "val_loss": val_loss,
            "epoch_sec": ep_sec,
        }
        history.append(rec)

        if val_loss <= best_val or not saved_once:
            best_val = min(best_val, val_loss)
            _save_ckpt(epoch, val_loss)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"[lstm] ep {epoch:02d}/{epochs} | train={rec['train_loss']:.4f} | "
                f"val={val_loss:.4f} (best={best_val:.4f}) | {ep_sec:.1f}s"
            )
        if timed_out_mid_epoch:
            print(f"[lstm] Safety clock triggered mid-epoch {epoch}; checkpoint saved.")
            break

    if not saved_once:
        _save_ckpt(0, float("inf"))
    return history


@dataclass
class _MetricAccumulator:
    ghost_dist1_sum: float = 0.0
    ghost_dist20_sum: float = 0.0
    ghost_count: int = 0
    min_ade20_sum: float = 0.0
    ade_scene_count: int = 0
    min_fde20_sum: float = 0.0
    fde_agent_count: int = 0
    wall_violations: int = 0
    wall_total_points: int = 0

    def update(
        self,
        pred_k: torch.Tensor,
        fut_true: torch.Tensor,
        fut_alive: torch.Tensor,
        obs_mask: torch.Tensor,
        walkable_t: torch.Tensor,
    ) -> None:
        """Accumulate test metrics for pred_k [B, K, 33, 10, 4] vs fut_true [B, 33, 10, 4]."""
        pred_f = pred_k.float()
        true_f = fut_true.float().unsqueeze(1)  # [B, 1, 33, 10, 4]

        pred_wx, pred_wy = norm_to_world_torch(pred_f[..., 0], pred_f[..., 1])
        true_wx, true_wy = norm_to_world_torch(true_f[..., 0], true_f[..., 1])
        dist_world = torch.hypot(pred_wx - true_wx, pred_wy - true_wy)  # [B, K, 33, 10]

        # 1. Ghost minDist@1 / minDist@20 at t=0 over unobserved living enemies
        obs_t0 = obs_mask[:, -1].bool()
        alive_t0 = fut_alive[:, 0] > 0.5
        ghost_mask = (~obs_t0) & alive_t0  # [B, 10]
        if torch.any(ghost_mask):
            d_t0 = dist_world[:, :, 0, :]  # [B, K, 10]
            d1 = d_t0[:, 0, :][ghost_mask]
            d20 = d_t0.min(dim=1).values[ghost_mask]
            self.ghost_dist1_sum += float(d1.sum().item())
            self.ghost_dist20_sum += float(d20.sum().item())
            self.ghost_count += int(ghost_mask.sum().item())

        # 2. Future minADE_20 across t=1..32 over living agents
        fut_living = (fut_alive[:, 1:, :] > 0.5).float()  # [B, 32, 10]
        living_per_scene = fut_living.sum(dim=(1, 2))  # [B]
        valid_scenes = living_per_scene > 0.5
        if torch.any(valid_scenes):
            d_fut = dist_world[:, :, 1:, :] * fut_living.unsqueeze(1)  # [B, K, 32, 10]
            ade_bk = d_fut[valid_scenes].sum(dim=(2, 3)) / living_per_scene[valid_scenes].unsqueeze(1)
            min_ade = ade_bk.min(dim=1).values
            self.min_ade20_sum += float(min_ade.sum().item())
            self.ade_scene_count += int(valid_scenes.sum().item())

        # 3. Future minFDE_20 at t=32 (+8.0s) over agents alive at t=32
        alive_final = fut_alive[:, -1, :] > 0.5  # [B, 10]
        if torch.any(alive_final):
            d_final = dist_world[:, :, -1, :]  # [B, K, 10]
            min_fde = d_final.min(dim=1).values[alive_final]
            self.min_fde20_sum += float(min_fde.sum().item())
            self.fde_agent_count += int(alive_final.sum().item())

        # 4. Wall-Violation % across active predicted positions (unobserved t=0 + living t=1..32)
        active_eval = torch.zeros_like(fut_alive, dtype=torch.bool)
        active_eval[:, 0, :] = ghost_mask
        active_eval[:, 1:, :] = fut_alive[:, 1:, :] > 0.5
        active_k = active_eval.unsqueeze(1).expand(pred_f.shape[0], pred_f.shape[1], T_PRED, NUM_AGENTS)
        if torch.any(active_k):
            nx_pts = pred_f[..., 0][active_k]
            ny_pts = pred_f[..., 1][active_k]
            h, w = walkable_t.shape
            oob = (nx_pts < -1.0) | (nx_pts > 1.0) | (ny_pts < -1.0) | (ny_pts > 1.0)
            ix = torch.floor((nx_pts + 1.0) * 0.5 * w).long().clamp(0, w - 1)
            iy = torch.floor((ny_pts + 1.0) * 0.5 * h).long().clamp(0, h - 1)
            in_wall = oob | (walkable_t[iy, ix] <= 0)
            self.wall_violations += int(in_wall.sum().item())
            self.wall_total_points += int(nx_pts.numel())

    def finalize(self, latency_k50_ms: float) -> dict[str, float]:
        g_denom = max(self.ghost_count, 1)
        ade_denom = max(self.ade_scene_count, 1)
        fde_denom = max(self.fde_agent_count, 1)
        wall_denom = max(self.wall_total_points, 1)
        return {
            "ghost_min_dist_1_units": round(self.ghost_dist1_sum / g_denom, 2),
            "ghost_min_dist_20_units": round(self.ghost_dist20_sum / g_denom, 2),
            "min_ade_20_units": round(self.min_ade20_sum / ade_denom, 2),
            "min_fde_20_units": round(self.min_fde20_sum / fde_denom, 2),
            "wall_violation_pct": round(100.0 * self.wall_violations / wall_denom, 3),
            "latency_k50_ms": round(latency_k50_ms, 2),
            "evaluated_ghost_agents": float(self.ghost_count),
            "evaluated_scenes": float(self.ade_scene_count),
        }


@torch.no_grad()
def benchmark_k50_latency_ms(
    flow_model: FlowMatchingDiT,
    lstm_model: MultiAgentLSTMBaseline,
    sample_batch: dict[str, torch.Tensor],
    device: torch.device,
    use_amp: bool,
    runs: int = 10,
) -> tuple[float, float]:
    single = {k: v[:1] for k, v in sample_batch.items()}
    single = _move_batch(single, device)

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

    warmup = 2 if runs > 1 else 1
    for _ in range(warmup):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            _ = sample_trajectories(
                flow_model,
                single["hist"],
                single["obs_mask"],
                single["cond"],
                single["observer_side"],
                num_samples=50,
                num_steps=12,
            )
            _ = lstm_model.predict(
                single["hist"], single["obs_mask"], single["cond"], single["observer_side"]
            )
    _sync()

    t0 = time.perf_counter()
    for _ in range(runs):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            _ = sample_trajectories(
                flow_model,
                single["hist"],
                single["obs_mask"],
                single["cond"],
                single["observer_side"],
                num_samples=50,
                num_steps=12,
            )
    _sync()
    flow_ms = (time.perf_counter() - t0) * 1000.0 / runs

    t1 = time.perf_counter()
    for _ in range(runs):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            _ = lstm_model.predict(
                single["hist"], single["obs_mask"], single["cond"], single["observer_side"]
            )
    _sync()
    lstm_ms = (time.perf_counter() - t1) * 1000.0 / runs
    return flow_ms, lstm_ms


@torch.no_grad()
def evaluate_held_out_test_split(
    flow_model: FlowMatchingDiT,
    lstm_model: MultiAgentLSTMBaseline,
    test_loader: DataLoader[dict[str, torch.Tensor]],
    walkable_mask: np.ndarray,
    device: torch.device,
    hard_deadline_monotonic: float,
    num_eval_samples: int = 20,
    num_ode_steps: int = 12,
    latency_runs: int = 10,
    max_batches: int | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    use_amp = device.type == "cuda"
    flow_model.eval()
    lstm_model.eval()
    walkable_t = torch.from_numpy(walkable_mask.astype(np.uint8)).to(device=device)

    flow_acc = _MetricAccumulator()
    lstm_acc = _MetricAccumulator()
    first_batch: dict[str, torch.Tensor] | None = None

    for b_idx, raw_batch in enumerate(test_loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        if b_idx > 0 and time.monotonic() >= hard_deadline_monotonic:
            print(f"[eval] Hard 90-min safety clock reached at test batch {b_idx}; finalizing.")
            break

        if first_batch is None:
            first_batch = raw_batch
        batch = _move_batch(raw_batch, device)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            flow_pred = sample_trajectories(
                flow_model,
                batch["hist"],
                batch["obs_mask"],
                batch["cond"],
                batch["observer_side"],
                num_samples=num_eval_samples,
                num_steps=num_ode_steps,
            )
            lstm_single = lstm_model.predict(
                batch["hist"],
                batch["obs_mask"],
                batch["cond"],
                batch["observer_side"],
                clamp_observed=True,
            )

        lstm_pred_k = lstm_single.unsqueeze(1).expand_as(flow_pred)
        flow_acc.update(flow_pred, batch["fut"], batch["fut_alive"], batch["obs_mask"], walkable_t)
        lstm_acc.update(
            lstm_pred_k, batch["fut"], batch["fut_alive"], batch["obs_mask"], walkable_t
        )

    assert first_batch is not None
    flow_lat_ms, lstm_lat_ms = benchmark_k50_latency_ms(
        flow_model, lstm_model, first_batch, device=device, use_amp=use_amp, runs=latency_runs
    )
    return flow_acc.finalize(flow_lat_ms), lstm_acc.finalize(lstm_lat_ms)


def save_ablation_chart(
    out_path: Path,
    flow_metrics: dict[str, float],
    lstm_metrics: dict[str, float],
    flow_hist: list[dict[str, float]],
    lstm_hist: list[dict[str, float]],
) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    fig.patch.set_facecolor("#0b0f17")
    for ax in axes.flat:
        ax.set_facecolor("#131a27")
        ax.grid(True, alpha=0.2, linestyle="--")

    c_flow = "#38bdf8"
    c_lstm = "#f97316"

    # Panel 1: Validation loss curves
    ax0 = axes[0, 0]
    if flow_hist:
        ax0.plot(
            [r["epoch"] for r in flow_hist],
            [r["val_loss"] for r in flow_hist],
            color=c_flow,
            linewidth=2.2,
            label="FlowMatchingDiT (Val)",
        )
    if lstm_hist:
        ax0.plot(
            [r["epoch"] for r in lstm_hist],
            [r["val_loss"] for r in lstm_hist],
            color=c_lstm,
            linewidth=2.2,
            linestyle="-.",
            label="MultiAgentLSTM (Val)",
        )
    ax0.set_title("Validation Loss Progression (de_dust2)", fontsize=11, fontweight="bold")
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Masked Validation Loss")
    ax0.legend(frameon=False)

    # Panel 2: Fog-of-War Ghost Localization (t=0)
    ax1 = axes[0, 1]
    labels_g = ["Ghost minDist@1", "Ghost minDist@20"]
    x_g = np.arange(len(labels_g))
    w = 0.34
    flow_g = [flow_metrics["ghost_min_dist_1_units"], flow_metrics["ghost_min_dist_20_units"]]
    lstm_g = [lstm_metrics["ghost_min_dist_1_units"], lstm_metrics["ghost_min_dist_20_units"]]
    b1 = ax1.bar(x_g - w / 2, flow_g, w, color=c_flow, label="Flow Matching DiT")
    b2 = ax1.bar(x_g + w / 2, lstm_g, w, color=c_lstm, label="LSTM Baseline")
    ax1.set_xticks(x_g, labels_g)
    ax1.set_ylabel("CS2 World Units (Lower is Better)")
    ax1.set_title("Fog-of-War Hidden Enemy Localization (t=0)", fontsize=11, fontweight="bold")
    ax1.bar_label(b1, fmt="%.0f", padding=3, fontsize=9)
    ax1.bar_label(b2, fmt="%.0f", padding=3, fontsize=9)
    ax1.legend(frameon=False)

    # Panel 3: 8-Second Future Rollout Error (t=1..32 @ 4 Hz)
    ax2 = axes[1, 0]
    labels_f = ["minADE_20 (8s)", "minFDE_20 (+8s)"]
    x_f = np.arange(len(labels_f))
    flow_f = [flow_metrics["min_ade_20_units"], flow_metrics["min_fde_20_units"]]
    lstm_f = [lstm_metrics["min_ade_20_units"], lstm_metrics["min_fde_20_units"]]
    b3 = ax2.bar(x_f - w / 2, flow_f, w, color=c_flow, label="Flow Matching DiT")
    b4 = ax2.bar(x_f + w / 2, lstm_f, w, color=c_lstm, label="LSTM Baseline")
    ax2.set_xticks(x_f, labels_f)
    ax2.set_ylabel("CS2 World Units (Lower is Better)")
    ax2.set_title("8-Second Multi-Agent Trajectory Forecasting", fontsize=11, fontweight="bold")
    ax2.bar_label(b3, fmt="%.0f", padding=3, fontsize=9)
    ax2.bar_label(b4, fmt="%.0f", padding=3, fontsize=9)
    ax2.legend(frameon=False)

    # Panel 4: Map Wall-Violation % & K=50 Latency
    ax3 = axes[1, 1]
    labels_w = ["Wall-Violation (%)", "K=50 Latency (ms)"]
    x_w = np.arange(len(labels_w))
    flow_w = [flow_metrics["wall_violation_pct"], flow_metrics["latency_k50_ms"]]
    lstm_w = [lstm_metrics["wall_violation_pct"], lstm_metrics["latency_k50_ms"]]
    b5 = ax3.bar(x_w - w / 2, flow_w, w, color=c_flow, label="Flow Matching DiT")
    b6 = ax3.bar(x_w + w / 2, lstm_w, w, color=c_lstm, label="LSTM Baseline")
    ax3.set_xticks(x_w, labels_w)
    ax3.set_title("Dust II Geometry Compliance & Rollout Latency", fontsize=11, fontweight="bold")
    ax3.bar_label(b5, fmt="%.2f", padding=3, fontsize=9)
    ax3.bar_label(b6, fmt="%.2f", padding=3, fontsize=9)
    ax3.legend(frameon=False)

    fig.suptitle(
        "GhostRadar CS2 (de_dust2) — Factorized Flow Matching DiT vs. Deterministic LSTM Ablation",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Self-contained Kaggle GPU training & ablation benchmark for GhostRadar CS2."
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Optional dataset root override.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to /kaggle/working on Kaggle).",
    )
    parser.add_argument("--flow-epochs", type=int, default=68, help="FlowMatchingDiT epochs (60-80).")
    parser.add_argument("--lstm-epochs", type=int, default=40, help="MultiAgentLSTM epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Training mini-batch size.")
    parser.add_argument("--eval-batch-size", type=int, default=32, help="Test evaluation batch size.")
    parser.add_argument("--lr-flow", type=float, default=3e-4, help="Peak AdamW LR for FlowMatchingDiT.")
    parser.add_argument("--lr-lstm", type=float, default=1e-3, help="Peak AdamW LR for LSTM baseline.")
    parser.add_argument(
        "--safety-minutes",
        type=float,
        default=90.0,
        help="Hard wall-clock safety timeout in minutes (default: 90.0).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a fast 1-epoch local verification on 2 rounds per split.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_script_start = time.monotonic()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    device_str = get_device()
    device = torch.device(device_str)
    use_cuda = device.type == "cuda"

    if args.output_dir is not None:
        out_dir = args.output_dir
    elif Path("/kaggle/working").is_dir() and not args.dry_run:
        out_dir = Path("/kaggle/working")
    elif args.dry_run:
        out_dir = Path("checkpoints_kaggle/dry_run")
    else:
        out_dir = Path("checkpoints_kaggle")
    out_dir.mkdir(parents=True, exist_ok=True)

    flow_epochs = 1 if args.dry_run else args.flow_epochs
    lstm_epochs = 1 if args.dry_run else args.lstm_epochs
    batch_size = 4 if args.dry_run else args.batch_size
    eval_batch_size = 2 if args.dry_run else args.eval_batch_size
    max_rounds = 2 if args.dry_run else None
    max_batches = 2 if args.dry_run else None
    eval_k = 4 if args.dry_run else 20
    latency_runs = 1 if args.dry_run else 10
    test_stride = 8 if not args.dry_run else 16

    print(
        f"[init] GhostRadar Training | device={device_str} | dry_run={args.dry_run} | "
        f"flow_epochs={flow_epochs} | lstm_epochs={lstm_epochs} | batch_size={batch_size} | "
        f"safety_clock={args.safety_minutes:.1f} min | out_dir={out_dir}"
    )
    if use_cuda:
        print(
            f"[cuda] GPU={torch.cuda.get_device_name(0)} | count={torch.cuda.device_count()} | "
            f"FP16 AMP + GradScaler=ENABLED"
        )

    paths = locate_and_prepare_dataset(args.data_dir, max_rounds_per_split=max_rounds)
    walkable_mask = np.load(paths.walkable_mask_path, allow_pickle=False)
    wall_field = build_wall_penalty_field(walkable_mask).to(device=device, dtype=torch.float32)

    t_load0 = time.monotonic()
    train_ds = KaggleGhostDataset(paths.train_files, walkable_mask, stride=16 if args.dry_run else 4)
    val_ds = KaggleGhostDataset(paths.val_files, walkable_mask, stride=16 if args.dry_run else 8)
    test_ds = KaggleGhostDataset(paths.test_files, walkable_mask, stride=test_stride)
    print(
        f"[dataset] root={paths.root_desc} | loaded in {time.monotonic() - t_load0:.1f}s | "
        f"rounds=(train={len(train_ds.rounds)}, val={len(val_ds.rounds)}, test={len(test_ds.rounds)}) | "
        f"windows=(train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)})"
    )

    num_workers = 2 if use_cuda else 0
    pin_memory = use_cuda
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    # Budget the 90-minute safety clock across FlowMatchingDiT, LSTM baseline, and Test Evaluation
    total_budget_sec = args.safety_minutes * 60.0
    eval_reserve_sec = min(660.0, 0.14 * total_budget_sec)
    lstm_reserve_sec = min(480.0, 0.10 * total_budget_sec)
    flow_deadline = t_script_start + total_budget_sec - lstm_reserve_sec - eval_reserve_sec
    lstm_deadline = t_script_start + total_budget_sec - eval_reserve_sec
    hard_deadline = t_script_start + total_budget_sec - 60.0

    flow_ckpt_path = out_dir / "flow_dit_dust2.pt"
    lstm_ckpt_path = out_dir / "lstm_dust2.pt"
    bench_json_path = out_dir / "benchmark_results.json"
    chart_png_path = out_dir / "ablation_chart.png"

    flow_model = FlowMatchingDiT().to(device=device, dtype=torch.float32)
    lstm_model = MultiAgentLSTMBaseline().to(device=device, dtype=torch.float32)
    flow_params = count_parameters(flow_model)
    lstm_params = count_parameters(lstm_model)
    print(f"[models] FlowMatchingDiT params={flow_params:,} | MultiAgentLSTM params={lstm_params:,}")

    # Stage A: Train FlowMatchingDiT
    flow_hist = train_flow_dit(
        model=flow_model,
        train_loader=train_loader,
        val_loader=val_loader,
        wall_field=wall_field,
        device=device,
        epochs=flow_epochs,
        lr=args.lr_flow,
        ckpt_path=flow_ckpt_path,
        deadline_monotonic=flow_deadline,
        max_batches_per_epoch=max_batches,
    )

    # Stage B: Train MultiAgentLSTMBaseline
    lstm_hist = train_lstm_baseline(
        model=lstm_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=lstm_epochs,
        lr=args.lr_lstm,
        ckpt_path=lstm_ckpt_path,
        deadline_monotonic=lstm_deadline,
        max_batches_per_epoch=max_batches,
    )

    # Reload best saved checkpoints for held-out test evaluation
    flow_saved = torch.load(flow_ckpt_path, map_location=device, weights_only=False)
    flow_model.load_state_dict(flow_saved["state_dict"], strict=True)
    lstm_saved = torch.load(lstm_ckpt_path, map_location=device, weights_only=False)
    lstm_model.load_state_dict(lstm_saved["state_dict"], strict=True)

    # Stage C: Held-Out Test Split Evaluation
    print(f"[eval] Running held-out test ablation (K={eval_k}, ODE steps=12) ...")
    flow_metrics, lstm_metrics = evaluate_held_out_test_split(
        flow_model=flow_model,
        lstm_model=lstm_model,
        test_loader=test_loader,
        walkable_mask=walkable_mask,
        device=device,
        hard_deadline_monotonic=hard_deadline,
        num_eval_samples=eval_k,
        num_ode_steps=12,
        latency_runs=latency_runs,
        max_batches=max_batches,
    )

    total_elapsed_sec = time.monotonic() - t_script_start
    benchmark_payload: dict[str, Any] = {
        "map": "de_dust2",
        "dataset": "ArnieRamesh/CounterStrike-Dataset (notawho/ghostradar-dust2-states)",
        "device": torch.cuda.get_device_name(0) if use_cuda else device_str,
        "dry_run": bool(args.dry_run),
        "elapsed_minutes": round(total_elapsed_sec / 60.0, 2),
        "splits": {
            "train_rounds": len(train_ds.rounds),
            "val_rounds": len(val_ds.rounds),
            "test_rounds": len(test_ds.rounds),
            "train_windows": len(train_ds),
            "val_windows": len(val_ds),
            "test_windows": len(test_ds),
        },
        "flow_dit": {
            "parameters": flow_params,
            "epochs_completed": len(flow_hist),
            "best_epoch": int(flow_saved["best_epoch"]),
            "best_val_loss": round(float(flow_saved["best_val_loss"]), 5),
            "ode_solver": "12-step Midpoint (RK2) with t=0 observed inpainting",
            "metrics": flow_metrics,
        },
        "lstm_baseline": {
            "parameters": lstm_params,
            "epochs_completed": len(lstm_hist),
            "best_epoch": int(lstm_saved["best_epoch"]),
            "best_val_loss": round(float(lstm_saved["best_val_loss"]), 5),
            "metrics": lstm_metrics,
        },
    }

    bench_json_path.write_text(json.dumps(benchmark_payload, indent=2) + "\n", encoding="utf-8")
    save_ablation_chart(
        out_path=chart_png_path,
        flow_metrics=flow_metrics,
        lstm_metrics=lstm_metrics,
        flow_hist=flow_hist,
        lstm_hist=lstm_hist,
    )

    for artifact in (flow_ckpt_path, lstm_ckpt_path, bench_json_path, chart_png_path):
        if not artifact.is_file() or artifact.stat().st_size == 0:
            raise RuntimeError(f"Expected non-empty output artifact missing: {artifact}")

    print("\n=== Ablation Summary (Held-Out Test Split) ===")
    print(f"FlowMatchingDiT : {json.dumps(flow_metrics)}")
    print(f"MultiAgentLSTM  : {json.dumps(lstm_metrics)}")
    print(
        f"[done] Finished in {total_elapsed_sec / 60.0:.2f} min. "
        f"Saved artifacts to {out_dir}: "
        f"{flow_ckpt_path.name}, {lstm_ckpt_path.name}, "
        f"{bench_json_path.name}, {chart_png_path.name}"
    )


if __name__ == "__main__":
    main()

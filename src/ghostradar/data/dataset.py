"""PyTorch Dataset and DataLoader for Fog-of-War multi-agent flow matching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ghostradar.config import (
    FEAT_ALIVE,
    FEAT_NX,
    FEAT_NY,
    FEAT_VX,
    FEAT_VY,
    T_FUT,
    T_HIST,
    get_device,
)
from ghostradar.data.fog_of_war import apply_fog_of_war, compute_obs_mask

_PRED_FEATURE_INDICES = [FEAT_NX, FEAT_NY, FEAT_VX, FEAT_VY]
_SIDE_TO_INT = {"CT": 0, "T": 1, "GOD": 2}


@dataclass
class _LoadedRound:
    round_id: str
    x_arr: np.ndarray
    g_arr: np.ndarray
    obs_masks: dict[str, np.ndarray]


class GhostRadarDataset(Dataset[dict[str, torch.Tensor]]):
    """Sliding-window dataset over assembled 4 Hz CS2 round .npz files."""

    def __init__(
        self,
        split_dir: Path | str,
        walkable_mask_path: Path | str | None = None,
        stride: int = 4,
        sides: tuple[str, ...] = ("CT", "T"),
        t_hist: int = T_HIST,
        t_fut: int = T_FUT,
    ) -> None:
        super().__init__()
        self.split_dir = Path(split_dir)
        if not self.split_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {self.split_dir}")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")

        self.t_hist = int(t_hist)
        self.t_fut = int(t_fut)
        self.sides = tuple(s.upper().strip() for s in sides)
        for s in self.sides:
            if s not in _SIDE_TO_INT:
                raise ValueError(f"Unsupported observer side: {s!r}")

        self.walkable_mask: np.ndarray | None = None
        if walkable_mask_path is not None:
            wm_path = Path(walkable_mask_path)
            if not wm_path.is_file():
                raise FileNotFoundError(f"Walkable mask not found: {wm_path}")
            self.walkable_mask = np.load(wm_path, allow_pickle=False)

        npz_paths = sorted(self.split_dir.glob("*.npz"))
        if not npz_paths:
            raise ValueError(f"No .npz round files found in {self.split_dir}")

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
                side: compute_obs_mask(
                    x_arr, observer_side=side, walkable_mask=self.walkable_mask, g_tensor=g_arr
                )
                for side in self.sides
            }
            round_idx = len(self.rounds)
            self.rounds.append(
                _LoadedRound(
                    round_id=path.stem,
                    x_arr=x_arr,
                    g_arr=g_arr,
                    obs_masks=obs_masks,
                )
            )

            alive_any = np.any(x_arr[:, :, FEAT_ALIVE] > 0.5, axis=1)
            for t0 in range(self.t_hist - 1, num_frames - self.t_fut, stride):
                if not alive_any[t0]:
                    continue
                for side in self.sides:
                    self.samples.append((round_idx, t0, side))

        if not self.samples:
            raise ValueError(f"No valid sliding-window samples generated from {self.split_dir}")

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
        fut_targets = x_fut[:, :, _PRED_FEATURE_INDICES]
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


def make_dataloader(
    dataset: GhostRadarDataset,
    batch_size: int,
    shuffle: bool = True,
    device: str | None = None,
) -> DataLoader[dict[str, torch.Tensor]]:
    """Create a DataLoader respecting M1 8 GB constraints (num_workers=0, pin_memory=False)."""
    resolved_device = device if device is not None else get_device()
    use_cuda = resolved_device == "cuda"
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=2 if use_cuda else 0,
        pin_memory=use_cuda,
        drop_last=False,
    )

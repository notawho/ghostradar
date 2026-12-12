"""FastAPI server for GhostRadar CS2 Fog-of-War inference, counterfactuals, and static UI."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import platform
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from ghostradar.api.schemas import (
    AgentFrameState,
    FrameState,
    HealthResponse,
    MapCalibration,
    MapGeometryResponse,
    MapZone,
    PredictRequest,
    PredictResponse,
    RoundDetailResponse,
    RoundsListResponse,
    RoundSummary,
    SitePressure,
    SiteZoneMetrics,
    UtilityItem,
)
from ghostradar.config import (
    DEFAULT_MAP,
    DUST2_POS_X,
    DUST2_POS_Y,
    DUST2_SCALE,
    DUST2_SITE_A_WORLD,
    DUST2_SITE_B_WORLD,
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
    FEAT_VX,
    FEAT_VY,
    FEAT_WEAPON_TIER,
    NUM_AGENTS,
    NUM_UTILITY_SLOTS,
    RADAR_SIZE,
    ROUND_TIME_NORM,
    T_FUT,
    T_HIST,
    TARGET_HZ,
    UTILITY_SLOT_DIM,
    WALKABLE_MASK_SIZE,
    get_device,
    norm_to_world,
    world_to_norm,
)
from ghostradar.data.fog_of_war import apply_fog_of_war, compute_obs_mask
from ghostradar.models.onnx_sampler import sample_trajectories_onnx

def _has_repo_assets(root: Path) -> bool:
    """Return True if root contains any expected GhostRadar asset directory."""
    return (
        (root / "demo_assets").is_dir()
        or (root / "data").is_dir()
        or (root / "web" / "dist").is_dir()
    )


def resolve_repo_root() -> Path:
    """Resolve the repository/app root via GHOSTRADAR_ROOT, cwd, or package layout."""
    candidates: list[Path] = []
    env_root = os.environ.get("GHOSTRADAR_ROOT")
    if env_root:
        candidates.append(Path(env_root).expanduser().resolve())
    candidates.append(Path.cwd().resolve())
    file_path = Path(__file__).resolve()
    if len(file_path.parents) > 3:
        candidates.append(file_path.parents[3])

    for candidate in candidates:
        if _has_repo_assets(candidate):
            return candidate
    return candidates[0]


_REPO_ROOT = resolve_repo_root()
_DEFAULT_CHECKPOINT_PATH = _REPO_ROOT / "checkpoints" / "flow_dit_dust2.pt"
_DEFAULT_ONNX_PATH = _REPO_ROOT / "checkpoints" / "flow_dit_dust2.onnx"
_DEFAULT_DATA_DIR = _REPO_ROOT / "data" / "processed" / "de_dust2"
_DEMO_ASSETS_DIR = _REPO_ROOT / "demo_assets"
_DEMO_ONNX_PATH = _DEMO_ASSETS_DIR / "flow_dit_dust2.onnx"
_DEMO_CHECKPOINT_PATH = _DEMO_ASSETS_DIR / "flow_dit_dust2.pt"
_DEMO_ROUNDS_DIR = _DEMO_ASSETS_DIR / "rounds"
_DEFAULT_BENCHMARK_PATH = _REPO_ROOT / "docs" / "benchmark_results.json"
_DEFAULT_CHART_PATH = _REPO_ROOT / "docs" / "ablation_chart.png"
_DEFAULT_WEB_DIST_DIR = _REPO_ROOT / "web" / "dist"

_SIDE_TO_INT = {"CT": 0, "T": 1, "GOD": 2}


def _build_dust2_zones() -> list[MapZone]:
    """Build Dust II bomb sites and tactical callout coordinates in normalized [-1, 1] space."""
    sa_nx, sa_ny = world_to_norm(*DUST2_SITE_A_WORLD)
    sb_nx, sb_ny = world_to_norm(*DUST2_SITE_B_WORLD)
    mid_nx, mid_ny = world_to_norm(-450.0, 1350.0)
    long_nx, long_ny = world_to_norm(1150.0, 700.0)
    cat_nx, cat_ny = world_to_norm(320.0, 1450.0)
    doors_nx, doors_ny = world_to_norm(-480.0, 1750.0)
    tun_nx, tun_ny = world_to_norm(-1800.0, 1150.0)
    ct_nx, ct_ny = world_to_norm(260.0, 2200.0)
    t_nx, t_ny = world_to_norm(-550.0, -800.0)

    return [
        MapZone(
            id="a_site",
            label="A-SITE",
            center_nx=round(float(sa_nx), 4),
            center_ny=round(float(sa_ny), 4),
            radius_norm=0.28,
            is_site=True,
            accent="#f59e0b",
        ),
        MapZone(
            id="mid",
            label="MID",
            center_nx=round(float(mid_nx), 4),
            center_ny=round(float(mid_ny), 4),
            radius_norm=0.26,
            is_site=True,
            accent="#38bdf8",
        ),
        MapZone(
            id="b_site",
            label="B-SITE",
            center_nx=round(float(sb_nx), 4),
            center_ny=round(float(sb_ny), 4),
            radius_norm=0.28,
            is_site=True,
            accent="#f59e0b",
        ),
        MapZone(
            id="long_a",
            label="LONG A",
            center_nx=round(float(long_nx), 4),
            center_ny=round(float(long_ny), 4),
            radius_norm=0.18,
            is_site=False,
            accent="#94a3b8",
        ),
        MapZone(
            id="catwalk",
            label="CATWALK",
            center_nx=round(float(cat_nx), 4),
            center_ny=round(float(cat_ny), 4),
            radius_norm=0.16,
            is_site=False,
            accent="#94a3b8",
        ),
        MapZone(
            id="mid_doors",
            label="MID DOORS",
            center_nx=round(float(doors_nx), 4),
            center_ny=round(float(doors_ny), 4),
            radius_norm=0.14,
            is_site=False,
            accent="#94a3b8",
        ),
        MapZone(
            id="b_tunnels",
            label="B TUNNELS",
            center_nx=round(float(tun_nx), 4),
            center_ny=round(float(tun_ny), 4),
            radius_norm=0.18,
            is_site=False,
            accent="#94a3b8",
        ),
        MapZone(
            id="ct_spawn",
            label="CT SPAWN",
            center_nx=round(float(ct_nx), 4),
            center_ny=round(float(ct_ny), 4),
            radius_norm=0.16,
            is_site=False,
            accent="#38bdf8",
        ),
        MapZone(
            id="t_spawn",
            label="T SPAWN",
            center_nx=round(float(t_nx), 4),
            center_ny=round(float(t_ny), 4),
            radius_norm=0.16,
            is_site=False,
            accent="#f59e0b",
        ),
    ]


_DUST2_ZONES = _build_dust2_zones()
_PRESSURE_SIGMA_MAP = {
    "a_site": 0.28,
    "mid": 0.26,
    "b_site": 0.28,
}
_PRESSURE_ZONES = {
    z.id: (z.center_nx, z.center_ny, _PRESSURE_SIGMA_MAP[z.id])
    for z in _DUST2_ZONES
    if z.is_site
}


def _binary_dilation(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Pure-NumPy 4-connected binary dilation matching scipy.ndimage.binary_dilation."""
    out = np.asarray(mask, dtype=bool).copy()
    for _ in range(iterations):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            padded[1:-1, 1:-1]
            | padded[:-2, 1:-1]
            | padded[2:, 1:-1]
            | padded[1:-1, :-2]
            | padded[1:-1, 2:]
        )
    return out


def _binary_erosion(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Pure-NumPy 4-connected binary erosion matching scipy.ndimage.binary_erosion."""
    out = np.asarray(mask, dtype=bool).copy()
    for _ in range(iterations):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            padded[1:-1, 1:-1]
            & padded[:-2, 1:-1]
            & padded[2:, 1:-1]
            & padded[1:-1, :-2]
            & padded[1:-1, 2:]
        )
    return out


def compute_walkable_layers_b64(walkable_mask: np.ndarray) -> str:
    """Encode a 256x256 uint8 layered map contour image from walkable_mask.npy as base64."""
    walkable = walkable_mask > 0
    outer_bevel = _binary_dilation(walkable, iterations=3) & (~walkable)
    inner_eroded1 = _binary_erosion(walkable, iterations=1)
    inner_eroded4 = _binary_erosion(walkable, iterations=4)
    contour_edge = walkable & (~inner_eroded1)
    walkable_floor = inner_eroded1 & (~inner_eroded4)
    walkable_core = inner_eroded4

    layers = np.zeros(walkable.shape, dtype=np.uint8)
    layers[outer_bevel] = 1
    layers[contour_edge] = 2
    layers[walkable_floor] = 3
    layers[walkable_core] = 4
    return base64.b64encode(layers.tobytes()).decode("ascii")


def compute_site_pressure(trajectories: np.ndarray, alive_t0: np.ndarray) -> SitePressure:
    """Compute A-Site, Mid, and B-Site control & presence percentages from [K, 33, 10, 2]."""
    if trajectories.ndim != 4 or trajectories.shape[1] < 5 or trajectories.shape[2] != NUM_AGENTS:
        raise ValueError(f"Expected trajectories [K, 33, 10, 2], got {trajectories.shape}")

    fut_xy = trajectories[:, 4:, :, :]  # [K, 29, 10, 2] -> 1s..8s horizon
    alive_mask = np.asarray(alive_t0, dtype=np.float32).reshape(1, NUM_AGENTS)

    zone_metrics: dict[str, SiteZoneMetrics] = {}
    for zone_id, (cx, cy, sigma) in _PRESSURE_ZONES.items():
        dx = fut_xy[..., 0] - cx
        dy = fut_xy[..., 1] - cy
        dist_sq = dx * dx + dy * dy
        prox_t = np.exp(-dist_sq / (2.0 * sigma * sigma))  # [K, 29, 10]
        prox = np.max(prox_t, axis=1) * alive_mask  # [K, 10]

        ct_force = np.sum(prox[:, :5], axis=1)  # [K]
        t_force = np.sum(prox[:, 5:], axis=1)  # [K]

        t_pressure = float(np.clip(100.0 * np.mean((t_force + 0.20) / (t_force + ct_force + 0.40)), 0.0, 100.0))
        ct_control = float(np.clip(100.0 - t_pressure, 0.0, 100.0))
        t_presence = float(np.clip(100.0 * np.mean(1.0 - np.exp(-0.75 * t_force)), 0.0, 100.0))
        ct_presence = float(np.clip(100.0 * np.mean(1.0 - np.exp(-0.75 * ct_force)), 0.0, 100.0))

        zone_metrics[zone_id] = SiteZoneMetrics(
            t_pressure=round(t_pressure, 2),
            ct_control=round(ct_control, 2),
            t_presence=round(t_presence, 2),
            ct_presence=round(ct_presence, 2),
        )

    return SitePressure(
        a_site=zone_metrics["a_site"],
        mid=zone_metrics["mid"],
        b_site=zone_metrics["b_site"],
    )


def _compute_default_frame_idx(num_frames: int, g_arr: np.ndarray) -> tuple[bool, int | None, int]:
    plant_indices = np.flatnonzero(g_arr[:, 1] > 0.5)
    bomb_planted = bool(plant_indices.size > 0)
    plant_frame = int(plant_indices[0]) if bomb_planted else None

    target_frame = 25 * TARGET_HZ  # ~25s into the round
    if num_frames > target_frame:
        default_idx = target_frame
    else:
        default_idx = min(max(24, num_frames // 2), max(0, num_frames - 1))
    return bomb_planted, plant_frame, int(default_idx)


def _has_active_smokes(g_arr: np.ndarray) -> bool:
    for slot_i in range(NUM_UTILITY_SLOTS):
        base = 4 + slot_i * UTILITY_SLOT_DIM
        if np.any((g_arr[:, base] > 0.5) & (g_arr[:, base + 1] > 0.5)):
            return True
    return False


def _slice_history_window(arr: np.ndarray, frame_idx: int, t_hist: int = T_HIST) -> np.ndarray:
    """Slice 16-frame history ending at frame_idx, left-padding with frame 0 if frame_idx < 15."""
    start = frame_idx - t_hist + 1
    if start >= 0:
        return arr[start : frame_idx + 1]
    pad_count = -start
    pad_frames = np.repeat(arr[0:1], repeats=pad_count, axis=0)
    return np.concatenate([pad_frames, arr[0 : frame_idx + 1]], axis=0)


class _CachedRound:
    """Lazily loaded round tensors and precomputed CT/T observation masks."""

    def __init__(
        self,
        summary: RoundSummary,
        x_arr: np.ndarray,
        g_arr: np.ndarray,
        obs_mask_ct: np.ndarray,
        obs_mask_t: np.ndarray,
    ) -> None:
        self.summary = summary
        self.x_arr = x_arr
        self.g_arr = g_arr
        self.obs_mask_ct = obs_mask_ct
        self.obs_mask_t = obs_mask_t


def _patch_mps_linear_if_needed(model: Any, device_str: str) -> None:
    """Work around macOS < 15 PyTorch MPS linear selector crash using contiguous matmul."""
    if device_str != "mps" or platform.system() != "Darwin":
        return
    mac_ver_str = platform.mac_ver()[0]
    try:
        major = int(mac_ver_str.split(".")[0])
    except (ValueError, IndexError):
        return
    if major >= 15:
        return

    import torch
    from torch import nn

    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            w_t = mod.weight.detach().t().contiguous()
            bias = mod.bias.detach() if mod.bias is not None else None

            def _fwd(
                x: torch.Tensor,
                wt: torch.Tensor = w_t,
                b: torch.Tensor | None = bias,
            ) -> torch.Tensor:
                out = torch.matmul(x.contiguous(), wt)
                return out + b if b is not None else out

            mod.forward = _fwd  # type: ignore[method-assign]


class GhostRadarRuntime:
    """Stateful model, map geometry, and test-split round manager."""

    def __init__(
        self,
        checkpoint_path: Path,
        data_dir: Path,
        benchmark_path: Path,
        chart_path: Path,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.data_dir = data_dir
        self.benchmark_path = benchmark_path
        self.chart_path = chart_path

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {self.checkpoint_path}")

        if (self.data_dir / "test").is_dir():
            self.test_dir = self.data_dir / "test"
        elif self.data_dir.is_dir() and any(self.data_dir.glob("*.npz")):
            self.test_dir = self.data_dir
        else:
            raise FileNotFoundError(
                f"Test split directory or .npz rounds not found: {self.data_dir}"
            )

        walkable_path = self.data_dir / "walkable_mask.npy"
        if not walkable_path.is_file():
            raise FileNotFoundError(f"Walkable mask not found: {walkable_path}")

        self.walkable_mask = np.load(walkable_path, allow_pickle=False)
        if self.walkable_mask.shape != (WALKABLE_MASK_SIZE, WALKABLE_MASK_SIZE):
            raise ValueError(
                f"Expected walkable_mask shape {(WALKABLE_MASK_SIZE, WALKABLE_MASK_SIZE)}, "
                f"got {self.walkable_mask.shape}"
            )

        self.map_geometry = MapGeometryResponse(
            map_name=DEFAULT_MAP,
            mask_size=WALKABLE_MASK_SIZE,
            walkable_layers_b64=compute_walkable_layers_b64(self.walkable_mask),
            zones=_DUST2_ZONES,
            calibration=MapCalibration(
                pos_x=DUST2_POS_X,
                pos_y=DUST2_POS_Y,
                scale=DUST2_SCALE,
                radar_size=RADAR_SIZE,
            ),
        )

        if self.checkpoint_path.suffix == ".onnx":
            import onnxruntime as ort

            self.backend = "onnx"
            self.device_str = "onnx-cpu"
            self.device = None
            self.dtype = None
            self.model = None
            self._torch = None
            self._sample_trajectories_torch = None

            sess_opts = ort.SessionOptions()
            sess_opts.inter_op_num_threads = 1
            sess_opts.intra_op_num_threads = max(0, int(os.environ.get("GHOSTRADAR_ONNX_THREADS", "0")))
            sess_opts.enable_mem_pattern = True
            sess_opts.enable_cpu_mem_arena = True
            self.ort_session = ort.InferenceSession(
                str(self.checkpoint_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            meta = self.ort_session.get_modelmeta().custom_metadata_map
            self.model_parameters = int(meta.get("model_parameters", "13999332"))
        else:
            import torch

            from ghostradar.models.flow_dit import FlowMatchingDiT, count_parameters
            from ghostradar.models.sampler import sample_trajectories

            self.backend = "torch"
            self.ort_session = None
            self._torch = torch
            self._sample_trajectories_torch = sample_trajectories
            self.device_str = os.environ.get("GHOSTRADAR_DEVICE") or get_device()
            self.device = torch.device(self.device_str)
            self.dtype = torch.float32

            ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
            model_cfg = ckpt.get("model_config") or {}
            self.model = FlowMatchingDiT(**model_cfg)
            self.model.load_state_dict(ckpt["state_dict"], strict=True)
            self.model.to(device=self.device, dtype=self.dtype)
            self.model.eval()
            _patch_mps_linear_if_needed(self.model, self.device_str)
            self.model_parameters = count_parameters(self.model)

        self.inference_lock = threading.Lock()
        self._round_cache_lock = threading.Lock()
        self._predict_cache_lock = threading.Lock()
        self._predict_cache: OrderedDict[tuple[Any, ...], PredictResponse] = OrderedDict()
        self._predict_cache_maxsize = 32
        self._baseline_cache: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
        self._baseline_cache_maxsize = 32
        self._round_paths: dict[str, Path] = {}
        self._round_summaries: list[RoundSummary] = []
        self._summary_by_id: dict[str, RoundSummary] = {}
        self._round_cache: dict[str, _CachedRound] = {}

        self._index_test_rounds()

    def _index_test_rounds(self) -> None:
        npz_files = sorted(self.test_dir.glob("*.npz"))
        if not npz_files:
            raise ValueError(f"No .npz round files found in {self.test_dir}")

        for npz_path in npz_files:
            round_id = npz_path.stem
            with np.load(npz_path, allow_pickle=False) as data:
                x_arr = data["X"]
                g_arr = data["G"]
                num_frames = int(x_arr.shape[0])
                match_id = str(data["match_id"].item()) if "match_id" in data else round_id.split("_")[0]
                round_idx = int(data["round_idx"].item()) if "round_idx" in data else 0
                map_name = str(data["map_name"].item()) if "map_name" in data else DEFAULT_MAP
                bomb_planted, plant_frame, default_frame_idx = _compute_default_frame_idx(
                    num_frames, g_arr
                )
                has_smokes = _has_active_smokes(g_arr)
                final_ct_alive = int(np.sum(x_arr[-1, :5, FEAT_ALIVE] > 0.5))
                final_t_alive = int(np.sum(x_arr[-1, 5:, FEAT_ALIVE] > 0.5))

            summary = RoundSummary(
                round_id=round_id,
                match_id=match_id,
                round_idx=round_idx,
                map_name=map_name,
                num_frames=num_frames,
                duration_sec=round(num_frames / float(TARGET_HZ), 2),
                bomb_planted=bomb_planted,
                plant_frame=plant_frame,
                has_smokes=has_smokes,
                final_ct_alive=final_ct_alive,
                final_t_alive=final_t_alive,
                default_frame_idx=default_frame_idx,
            )
            self._round_paths[round_id] = npz_path
            self._round_summaries.append(summary)
            self._summary_by_id[round_id] = summary

    def get_round(self, round_id: str) -> _CachedRound:
        with self._round_cache_lock:
            cached = self._round_cache.get(round_id)
            if cached is not None:
                return cached

        npz_path = self._round_paths.get(round_id)
        if npz_path is None:
            raise HTTPException(status_code=404, detail=f"Round not found: {round_id}")

        with np.load(npz_path, allow_pickle=False) as data:
            x_arr = np.asarray(data["X"], dtype=np.float32)
            g_arr = np.asarray(data["G"], dtype=np.float32)

        obs_ct = compute_obs_mask(x_arr, observer_side="CT", walkable_mask=self.walkable_mask, g_tensor=g_arr)
        obs_t = compute_obs_mask(x_arr, observer_side="T", walkable_mask=self.walkable_mask, g_tensor=g_arr)

        loaded = _CachedRound(
            summary=self._summary_by_id[round_id],
            x_arr=x_arr,
            g_arr=g_arr,
            obs_mask_ct=obs_ct,
            obs_mask_t=obs_t,
        )
        with self._round_cache_lock:
            self._round_cache[round_id] = loaded
        return loaded

    def build_round_detail(self, round_id: str) -> RoundDetailResponse:
        rnd = self.get_round(round_id)
        frames: list[FrameState] = []
        num_frames = rnd.summary.num_frames

        for t in range(num_frames):
            g_t = rnd.g_arr[t]
            bomb_planted = bool(g_t[1] > 0.5)
            bomb_pos = (
                [round(float(g_t[2]), 4), round(float(g_t[3]), 4)] if bomb_planted else None
            )

            utilities: list[UtilityItem] = []
            for slot_i in range(NUM_UTILITY_SLOTS):
                base = 4 + slot_i * UTILITY_SLOT_DIM
                if g_t[base] > 0.5:
                    utilities.append(
                        UtilityItem(
                            slot=slot_i,
                            is_smoke=bool(g_t[base + 1] > 0.5),
                            nx=round(float(g_t[base + 2]), 4),
                            ny=round(float(g_t[base + 3]), 4),
                        )
                    )

            agents: list[AgentFrameState] = []
            for a in range(NUM_AGENTS):
                feat = rnd.x_arr[t, a]
                yaw_rad = float(np.arctan2(float(feat[FEAT_SIN_YAW]), float(feat[FEAT_COS_YAW])))
                agents.append(
                    AgentFrameState(
                        agent_id=a,
                        team="CT" if a < 5 else "T",
                        nx=round(float(feat[FEAT_NX]), 4),
                        ny=round(float(feat[FEAT_NY]), 4),
                        nz=round(float(feat[FEAT_NZ]), 4),
                        vx=round(float(feat[FEAT_VX]), 4),
                        vy=round(float(feat[FEAT_VY]), 4),
                        yaw_rad=round(yaw_rad, 4),
                        alive=bool(feat[FEAT_ALIVE] > 0.5),
                        hp=round(float(feat[FEAT_HP_NORM]) * 100.0),
                        has_armor=bool(feat[FEAT_HAS_ARMOR] > 0.5),
                        weapon_tier=round(float(feat[FEAT_WEAPON_TIER]), 2),
                        is_firing=bool(feat[FEAT_IS_FIRING] > 0.5),
                        has_bomb=bool(feat[FEAT_HAS_BOMB] > 0.5),
                    )
                )

            t_elapsed = float(g_t[0]) * ROUND_TIME_NORM if g_t[0] > 0.0 else t / float(TARGET_HZ)
            frames.append(
                FrameState(
                    frame_idx=t,
                    t_elapsed_sec=round(t_elapsed, 2),
                    bomb_planted=bomb_planted,
                    bomb_pos=bomb_pos,
                    utilities=utilities,
                    agents=agents,
                    obs_mask_ct=rnd.obs_mask_ct[t].tolist(),
                    obs_mask_t=rnd.obs_mask_t[t].tolist(),
                )
            )

        return RoundDetailResponse(
            round_id=rnd.summary.round_id,
            match_id=rnd.summary.match_id,
            round_idx=rnd.summary.round_idx,
            map_name=rnd.summary.map_name,
            fps=TARGET_HZ,
            num_frames=num_frames,
            default_frame_idx=rnd.summary.default_frame_idx,
            frames=frames,
        )

    def _synchronize_device(self) -> None:
        if self.backend != "torch" or self._torch is None:
            return
        if self.device_str == "mps":
            self._torch.mps.synchronize()
        elif self.device_str == "cuda":
            self._torch.cuda.synchronize()

    def predict(self, req: PredictRequest) -> PredictResponse:
        t_req_start = time.perf_counter()
        rnd = self.get_round(req.round_id)
        num_frames = rnd.summary.num_frames
        if not (0 <= req.frame_idx < num_frames):
            raise HTTPException(
                status_code=400,
                detail=f"frame_idx {req.frame_idx} out of bounds [0, {num_frames - 1}]",
            )

        moved_agents = req.counterfactual_overrides.moved_agents if req.counterfactual_overrides else {}
        added_smokes = req.counterfactual_overrides.added_smokes if req.counterfactual_overrides else []
        is_counterfactual = bool(moved_agents or added_smokes)

        moved_key = tuple(
            sorted(
                (int(k), round(float(v[0]), 4), round(float(v[1]), 4))
                for k, v in moved_agents.items()
            )
        )
        smokes_key = tuple((round(float(x), 4), round(float(y), 4)) for x, y in added_smokes)
        base_key = (
            req.round_id,
            req.frame_idx,
            req.observer_side,
            req.num_samples,
            req.num_steps,
            req.seed,
        )
        cache_key = (*base_key, moved_key, smokes_key)

        with self._predict_cache_lock:
            cached_resp = self._predict_cache.get(cache_key)
            if cached_resp is not None:
                self._predict_cache.move_to_end(cache_key)
                elapsed_ms = (time.perf_counter() - t_req_start) * 1000.0
                return cached_resp.model_copy(
                    update={"latency_ms": max(0.01, round(elapsed_ms, 2))}
                )

        x_hist = _slice_history_window(rnd.x_arr, req.frame_idx, t_hist=T_HIST)
        cond_hist = _slice_history_window(rnd.g_arr, req.frame_idx, t_hist=T_HIST)

        if req.observer_side == "CT":
            obs_hist = _slice_history_window(rnd.obs_mask_ct, req.frame_idx, t_hist=T_HIST)
        elif req.observer_side == "T":
            obs_hist = _slice_history_window(rnd.obs_mask_t, req.frame_idx, t_hist=T_HIST)
        else:
            obs_hist = np.ones((T_HIST, NUM_AGENTS), dtype=bool)

        hist_masked = apply_fog_of_war(x_hist, obs_hist)

        alive_t0_arr = x_hist[-1, :, FEAT_ALIVE] > 0.5
        obs_t0_arr = obs_hist[-1].copy()
        if moved_agents:
            for agent_idx in moved_agents:
                if alive_t0_arr[int(agent_idx)]:
                    obs_t0_arr[int(agent_idx)] = True

        with self._predict_cache_lock:
            cached_base_xy = self._baseline_cache.get(base_key)
            if cached_base_xy is not None:
                self._baseline_cache.move_to_end(base_key)

        with self.inference_lock:
            self._synchronize_device()
            t0_perf = time.perf_counter()

            if self.backend == "onnx":
                assert self.ort_session is not None
                hist_b = hist_masked[None, ...]
                obs_b = obs_hist[None, ...]
                cond_b = cond_hist[None, ...]
                side_b = np.array([_SIDE_TO_INT[req.observer_side]], dtype=np.int64)

                if cached_base_xy is not None:
                    base_xy = cached_base_xy
                else:
                    base_samples_np = sample_trajectories_onnx(
                        session=self.ort_session,
                        hist=hist_b,
                        obs_mask=obs_b,
                        cond=cond_b,
                        observer_side=side_b,
                        num_samples=req.num_samples,
                        num_steps=req.num_steps,
                        seed=req.seed,
                    )
                    base_xy = base_samples_np[0, :, :, :, :2]

                if is_counterfactual:
                    cf_samples_np = sample_trajectories_onnx(
                        session=self.ort_session,
                        hist=hist_b,
                        obs_mask=obs_b,
                        cond=cond_b,
                        observer_side=side_b,
                        num_samples=req.num_samples,
                        num_steps=req.num_steps,
                        moved_agents=moved_agents,
                        added_smokes=added_smokes,
                        seed=req.seed,
                    )
                    pred_xy = cf_samples_np[0, :, :, :, :2]
                else:
                    pred_xy = base_xy
            else:
                assert self._torch is not None and self._sample_trajectories_torch is not None
                torch_mod = self._torch
                hist_t = (
                    torch_mod.from_numpy(hist_masked)
                    .unsqueeze(0)
                    .to(device=self.device, dtype=self.dtype)
                )
                obs_t = torch_mod.from_numpy(obs_hist.copy()).unsqueeze(0).to(device=self.device)
                cond_t = (
                    torch_mod.from_numpy(cond_hist.copy())
                    .unsqueeze(0)
                    .to(device=self.device, dtype=self.dtype)
                )
                side_t = torch_mod.tensor(
                    [_SIDE_TO_INT[req.observer_side]], device=self.device, dtype=torch_mod.long
                )

                if cached_base_xy is not None:
                    base_xy = cached_base_xy
                else:
                    base_samples = self._sample_trajectories_torch(
                        model=self.model,
                        hist=hist_t,
                        obs_mask=obs_t,
                        cond=cond_t,
                        observer_side=side_t,
                        num_samples=req.num_samples,
                        num_steps=req.num_steps,
                        seed=req.seed,
                    )
                    base_xy = base_samples[0, :, :, :, :2].detach().cpu().numpy()

                if is_counterfactual:
                    cf_samples = self._sample_trajectories_torch(
                        model=self.model,
                        hist=hist_t,
                        obs_mask=obs_t,
                        cond=cond_t,
                        observer_side=side_t,
                        num_samples=req.num_samples,
                        num_steps=req.num_steps,
                        moved_agents=moved_agents,
                        added_smokes=added_smokes,
                        seed=req.seed,
                    )
                    pred_xy = cf_samples[0, :, :, :, :2].detach().cpu().numpy()
                else:
                    pred_xy = base_xy

            self._synchronize_device()
            latency_ms = (time.perf_counter() - t0_perf) * 1000.0

        baseline_site_pressure = compute_site_pressure(base_xy, alive_t0_arr)
        site_pressure = (
            compute_site_pressure(pred_xy, alive_t0_arr)
            if is_counterfactual
            else baseline_site_pressure
        )

        ghost_belief_t0 = pred_xy[:, 0, :, :]  # [K, 10, 2]
        mean_trajectories = np.mean(pred_xy, axis=0)  # [33, 10, 2]

        gt_t0 = rnd.x_arr[req.frame_idx, :, :2]  # [10, 2]
        fut_end = min(num_frames, req.frame_idx + T_FUT + 1)
        gt_future = rnd.x_arr[req.frame_idx : fut_end, :, :2]  # [T_avail, 10, 2]

        # Compute centroid & min-of-K world-unit errors for hidden living enemies
        ghost_errors_units: dict[int, float] = {}
        ghost_min_errors_units: dict[int, float] = {}
        gt_wx, gt_wy = norm_to_world(gt_t0[:, 0], gt_t0[:, 1])
        pred_wx, pred_wy = norm_to_world(ghost_belief_t0[:, :, 0], ghost_belief_t0[:, :, 1])
        mean_wx, mean_wy = norm_to_world(mean_trajectories[0, :, 0], mean_trajectories[0, :, 1])

        for a in range(NUM_AGENTS):
            if alive_t0_arr[a] and not obs_t0_arr[a]:
                centroid_dist = float(np.hypot(mean_wx[a] - gt_wx[a], mean_wy[a] - gt_wy[a]))
                k_dists = np.hypot(pred_wx[:, a] - gt_wx[a], pred_wy[:, a] - gt_wy[a])
                ghost_errors_units[a] = round(centroid_dist, 1)
                ghost_min_errors_units[a] = round(float(np.min(k_dists)), 1)

        response = PredictResponse(
            round_id=req.round_id,
            frame_idx=req.frame_idx,
            observer_side=req.observer_side,
            num_samples=req.num_samples,
            latency_ms=round(latency_ms, 2),
            device=self.device_str,
            is_counterfactual=is_counterfactual,
            obs_mask_t0=obs_t0_arr.tolist(),
            alive_t0=alive_t0_arr.tolist(),
            ghost_belief_t0=np.round(ghost_belief_t0, 4).tolist(),
            trajectories=np.round(pred_xy, 4).tolist(),
            mean_trajectories=np.round(mean_trajectories, 4).tolist(),
            ground_truth_t0=np.round(gt_t0, 4).tolist(),
            ground_truth_future=np.round(gt_future, 4).tolist(),
            ghost_errors_units=ghost_errors_units,
            ghost_min_errors_units=ghost_min_errors_units,
            site_pressure=site_pressure,
            baseline_site_pressure=baseline_site_pressure,
        )

        with self._predict_cache_lock:
            if cached_base_xy is None:
                self._baseline_cache[base_key] = base_xy
                if len(self._baseline_cache) > self._baseline_cache_maxsize:
                    self._baseline_cache.popitem(last=False)
            self._predict_cache[cache_key] = response
            if len(self._predict_cache) > self._predict_cache_maxsize:
                self._predict_cache.popitem(last=False)

        return response


def _is_valid_data_dir(path: Path) -> bool:
    if not (path / "walkable_mask.npy").is_file():
        return False
    test_subdir = path / "test"
    if test_subdir.is_dir() and any(test_subdir.glob("*.npz")):
        return True
    return path.is_dir() and any(path.glob("*.npz"))


def _resolve_path_with_fallback(
    explicit: Path | str | None,
    env_var: str,
    default: Path,
    fallback: Path | None = None,
    validator: Any | None = None,
) -> Path:
    if explicit is not None:
        return Path(explicit)
    env_val = os.environ.get(env_var)
    if env_val:
        return Path(env_val)
    if validator is None or validator(default):
        return default
    if fallback is not None and validator(fallback):
        return fallback
    return default


def get_server_port() -> int:
    """Return the HTTP port from PORT env var, defaulting to 7860."""
    return int(os.environ.get("PORT", "7860"))


def _has_torch_accelerator() -> bool:
    """Return True if PyTorch is installed with a CUDA or MPS accelerator (unless forced to cpu)."""
    env_dev = os.environ.get("GHOSTRADAR_DEVICE", "").strip().lower()
    if env_dev == "cpu":
        return False
    if env_dev in {"cuda", "mps"}:
        return True
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available() or torch.backends.mps.is_available())


def _resolve_checkpoint_path(explicit: Path | str | None, root: Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    env_val = os.environ.get("GHOSTRADAR_CHECKPOINT")
    if env_val:
        return Path(env_val)

    base = _REPO_ROOT if root is None else root
    pt_candidates = (
        (_DEFAULT_CHECKPOINT_PATH, _DEMO_CHECKPOINT_PATH)
        if base == _REPO_ROOT
        else (base / "checkpoints" / "flow_dit_dust2.pt", base / "demo_assets" / "flow_dit_dust2.pt")
    )
    onnx_candidates = (
        (_DEMO_ONNX_PATH, _DEFAULT_ONNX_PATH)
        if base == _REPO_ROOT
        else (base / "demo_assets" / "flow_dit_dust2.onnx", base / "checkpoints" / "flow_dit_dust2.onnx")
    )

    if _has_torch_accelerator():
        candidates = (*pt_candidates, *onnx_candidates)
        fallback = pt_candidates[0]
    else:
        candidates = (*onnx_candidates, *pt_candidates)
        fallback = pt_candidates[0]

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return fallback


def create_app(
    checkpoint_path: Path | str | None = None,
    data_dir: Path | str | None = None,
    benchmark_path: Path | str | None = None,
    chart_path: Path | str | None = None,
    web_dist_dir: Path | str | None = None,
) -> FastAPI:
    """Create and configure the GhostRadar FastAPI application."""
    root = resolve_repo_root()
    if root == _REPO_ROOT:
        default_data_dir = _DEFAULT_DATA_DIR
        demo_rounds_dir = _DEMO_ROUNDS_DIR
        default_benchmark_path = _DEFAULT_BENCHMARK_PATH
        default_chart_path = _DEFAULT_CHART_PATH
        default_web_dist_dir = _DEFAULT_WEB_DIST_DIR
    else:
        default_data_dir = root / "data" / "processed" / "de_dust2"
        demo_rounds_dir = root / "demo_assets" / "rounds"
        default_benchmark_path = root / "docs" / "benchmark_results.json"
        default_chart_path = root / "docs" / "ablation_chart.png"
        default_web_dist_dir = root / "web" / "dist"

    ckpt_p = _resolve_checkpoint_path(checkpoint_path, root=root)
    data_p = _resolve_path_with_fallback(
        data_dir,
        "GHOSTRADAR_DATA_DIR",
        default_data_dir,
        fallback=demo_rounds_dir,
        validator=_is_valid_data_dir,
    )
    bench_p = _resolve_path_with_fallback(
        benchmark_path, "GHOSTRADAR_BENCHMARK_PATH", default_benchmark_path
    )
    chart_p = _resolve_path_with_fallback(
        chart_path, "GHOSTRADAR_CHART_PATH", default_chart_path
    )
    dist_p = _resolve_path_with_fallback(
        web_dist_dir, "GHOSTRADAR_WEB_DIST", default_web_dist_dir
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.runtime = GhostRadarRuntime(
            checkpoint_path=ckpt_p,
            data_dir=data_p,
            benchmark_path=bench_p,
            chart_path=chart_p,
        )
        yield

    application = FastAPI(
        title="GhostRadar CS2 API",
        description="2D Multi-Agent Flow Matching Fog-of-War Ghost Radar & Counterfactual Simulator",
        version="0.1.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get_runtime(request: Request) -> GhostRadarRuntime:
        return request.app.state.runtime

    @application.get("/api/health", response_model=HealthResponse)
    def get_health(request: Request) -> HealthResponse:
        rt = _get_runtime(request)
        return HealthResponse(
            status="ok",
            device=rt.device_str,
            dtype="float32",
            model_loaded=True,
            model_parameters=rt.model_parameters,
            checkpoint=str(rt.checkpoint_path.name),
            num_rounds=len(rt._round_summaries),
            map_name=DEFAULT_MAP,
        )

    @application.get("/api/map", response_model=MapGeometryResponse)
    def get_map_geometry(request: Request) -> MapGeometryResponse:
        return _get_runtime(request).map_geometry

    @application.get("/api/benchmarks")
    def get_benchmarks(request: Request) -> dict[str, Any]:
        rt = _get_runtime(request)
        if not rt.benchmark_path.is_file():
            raise HTTPException(status_code=404, detail="Benchmark results JSON not found")
        with rt.benchmark_path.open("r", encoding="utf-8") as f:
            payload: dict[str, Any] = json.load(f)
        if rt.chart_path.is_file():
            payload["ablation_chart_url"] = "/api/benchmarks/chart"
        return payload

    @application.get("/api/benchmarks/chart")
    def get_benchmark_chart(request: Request) -> FileResponse:
        rt = _get_runtime(request)
        if not rt.chart_path.is_file():
            raise HTTPException(status_code=404, detail="Ablation chart image not found")
        return FileResponse(rt.chart_path, media_type="image/png")

    @application.get("/api/rounds", response_model=RoundsListResponse)
    def list_rounds(request: Request) -> RoundsListResponse:
        return RoundsListResponse(rounds=_get_runtime(request)._round_summaries)

    @application.get("/api/rounds/{round_id}", response_model=RoundDetailResponse)
    def get_round_detail(round_id: str, request: Request) -> RoundDetailResponse:
        return _get_runtime(request).build_round_detail(round_id)

    predict_lock = asyncio.Lock()

    @application.post("/api/predict", response_model=PredictResponse)
    async def predict(req: PredictRequest, request: Request) -> PredictResponse:
        rt = _get_runtime(request)
        async with predict_lock:
            return await run_in_threadpool(rt.predict, req)

    if dist_p.is_dir() and (dist_p / "index.html").is_file():
        application.mount("/", StaticFiles(directory=str(dist_p), html=True), name="static_ui")

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "ghostradar.api.server:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=get_server_port(),
    )

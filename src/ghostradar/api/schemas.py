"""Pydantic API contracts for the GhostRadar CS2 FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from ghostradar.config import NUM_AGENTS, NUM_UTILITY_SLOTS


class HealthResponse(BaseModel):
    status: Literal["ok"]
    device: str
    dtype: str
    model_loaded: bool
    model_parameters: int
    checkpoint: str
    num_rounds: int
    map_name: str


class MapZone(BaseModel):
    id: str
    label: str
    center_nx: float
    center_ny: float
    radius_norm: float
    is_site: bool
    accent: str


class MapCalibration(BaseModel):
    pos_x: float
    pos_y: float
    scale: float
    radar_size: float


class MapGeometryResponse(BaseModel):
    map_name: str
    mask_size: int
    walkable_layers_b64: str
    zones: list[MapZone]
    calibration: MapCalibration


class RoundSummary(BaseModel):
    round_id: str
    match_id: str
    round_idx: int
    map_name: str
    num_frames: int
    duration_sec: float
    bomb_planted: bool
    plant_frame: int | None
    has_smokes: bool
    final_ct_alive: int
    final_t_alive: int
    default_frame_idx: int


class RoundsListResponse(BaseModel):
    rounds: list[RoundSummary]


class UtilityItem(BaseModel):
    slot: int
    is_smoke: bool
    nx: float
    ny: float


class AgentFrameState(BaseModel):
    agent_id: int
    team: Literal["CT", "T"]
    nx: float
    ny: float
    nz: float
    vx: float
    vy: float
    yaw_rad: float
    alive: bool
    hp: int
    has_armor: bool
    weapon_tier: float
    is_firing: bool
    has_bomb: bool


class FrameState(BaseModel):
    frame_idx: int
    t_elapsed_sec: float
    bomb_planted: bool
    bomb_pos: list[float] | None
    utilities: list[UtilityItem]
    agents: list[AgentFrameState]
    obs_mask_ct: list[bool]
    obs_mask_t: list[bool]


class RoundDetailResponse(BaseModel):
    round_id: str
    match_id: str
    round_idx: int
    map_name: str
    fps: int
    num_frames: int
    default_frame_idx: int
    frames: list[FrameState]


class CounterfactualOverrides(BaseModel):
    moved_agents: dict[int, tuple[float, float]] = Field(default_factory=dict)
    added_smokes: list[tuple[float, float]] = Field(default_factory=list)

    @field_validator("moved_agents")
    @classmethod
    def _validate_moved_agents(
        cls, value: dict[int, tuple[float, float]]
    ) -> dict[int, tuple[float, float]]:
        for agent_idx, (nx, ny) in value.items():
            if not (0 <= int(agent_idx) < NUM_AGENTS):
                raise ValueError(f"moved_agents key {agent_idx} out of range [0, {NUM_AGENTS - 1}]")
            if not (-1.0 <= float(nx) <= 1.0 and -1.0 <= float(ny) <= 1.0):
                raise ValueError(
                    f"moved_agents coordinates ({nx}, {ny}) must lie within [-1.0, 1.0]"
                )
        return value

    @field_validator("added_smokes")
    @classmethod
    def _validate_added_smokes(
        cls, value: list[tuple[float, float]]
    ) -> list[tuple[float, float]]:
        if len(value) > NUM_UTILITY_SLOTS:
            raise ValueError(f"added_smokes supports at most {NUM_UTILITY_SLOTS} virtual smokes")
        for nx, ny in value:
            if not (-1.0 <= float(nx) <= 1.0 and -1.0 <= float(ny) <= 1.0):
                raise ValueError(
                    f"added_smokes coordinates ({nx}, {ny}) must lie within [-1.0, 1.0]"
                )
        return value


class PredictRequest(BaseModel):
    round_id: str
    frame_idx: int = Field(ge=0)
    observer_side: Literal["CT", "T", "GOD"] = "CT"
    num_samples: int = Field(default=50, ge=1, le=100)
    num_steps: int = Field(default=12, ge=1, le=32)
    seed: int | None = 42
    counterfactual_overrides: CounterfactualOverrides | None = None


class SiteZoneMetrics(BaseModel):
    t_pressure: float = Field(ge=0.0, le=100.0)
    ct_control: float = Field(ge=0.0, le=100.0)
    t_presence: float = Field(ge=0.0, le=100.0)
    ct_presence: float = Field(ge=0.0, le=100.0)


class SitePressure(BaseModel):
    a_site: SiteZoneMetrics
    mid: SiteZoneMetrics
    b_site: SiteZoneMetrics


class PredictResponse(BaseModel):
    round_id: str
    frame_idx: int
    observer_side: Literal["CT", "T", "GOD"]
    num_samples: int
    latency_ms: float
    device: str
    is_counterfactual: bool
    obs_mask_t0: list[bool]
    alive_t0: list[bool]
    ghost_belief_t0: list[list[list[float]]]
    trajectories: list[list[list[list[float]]]]
    mean_trajectories: list[list[list[float]]]
    ground_truth_t0: list[list[float]]
    ground_truth_future: list[list[list[float]]]
    ghost_errors_units: dict[int, float]
    ghost_min_errors_units: dict[int, float]
    site_pressure: SitePressure
    baseline_site_pressure: SitePressure

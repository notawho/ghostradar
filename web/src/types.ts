export type ObserverSide = "CT" | "T" | "GOD";

export interface HealthResponse {
  status: "ok";
  device: string;
  dtype: string;
  model_loaded: boolean;
  model_parameters: number;
  checkpoint: string;
  num_rounds: number;
  map_name: string;
}

export interface MapZone {
  id: string;
  label: string;
  center_nx: number;
  center_ny: number;
  radius_norm: number;
  is_site: boolean;
  accent: string;
}

export interface MapCalibration {
  pos_x: number;
  pos_y: number;
  scale: number;
  radar_size: number;
}

export interface MapGeometryResponse {
  map_name: string;
  mask_size: number;
  walkable_layers_b64: string;
  zones: MapZone[];
  calibration: MapCalibration;
}

export interface RoundSummary {
  round_id: string;
  match_id: string;
  round_idx: number;
  map_name: string;
  num_frames: number;
  duration_sec: floatNumber;
  bomb_planted: boolean;
  plant_frame: number | null;
  has_smokes: boolean;
  final_ct_alive: number;
  final_t_alive: number;
  default_frame_idx: number;
}

type floatNumber = number;

export interface UtilityItem {
  slot: number;
  is_smoke: boolean;
  nx: number;
  ny: number;
}

export interface AgentFrameState {
  agent_id: number;
  team: "CT" | "T";
  nx: number;
  ny: number;
  nz: number;
  vx: number;
  vy: number;
  yaw_rad: number;
  alive: boolean;
  hp: number;
  has_armor: boolean;
  weapon_tier: number;
  is_firing: boolean;
  has_bomb: boolean;
}

export interface FrameState {
  frame_idx: number;
  t_elapsed_sec: number;
  bomb_planted: boolean;
  bomb_pos: [number, number] | null;
  utilities: UtilityItem[];
  agents: AgentFrameState[];
  obs_mask_ct: boolean[];
  obs_mask_t: boolean[];
}

export interface RoundDetailResponse {
  round_id: string;
  match_id: string;
  round_idx: number;
  map_name: string;
  fps: number;
  num_frames: number;
  default_frame_idx: number;
  frames: FrameState[];
}

export interface CounterfactualOverrides {
  moved_agents: Record<number, [number, number]>;
  added_smokes: [number, number][];
}

export interface PredictRequest {
  round_id: string;
  frame_idx: number;
  observer_side: ObserverSide;
  num_samples: number;
  num_steps?: number;
  seed?: number | null;
  counterfactual_overrides?: CounterfactualOverrides | null;
}

export interface SiteZoneMetrics {
  t_pressure: number;
  ct_control: number;
  t_presence: number;
  ct_presence: number;
}

export interface SitePressure {
  a_site: SiteZoneMetrics;
  mid: SiteZoneMetrics;
  b_site: SiteZoneMetrics;
}

export interface PredictResponse {
  round_id: string;
  frame_idx: number;
  observer_side: ObserverSide;
  num_samples: number;
  latency_ms: number;
  device: string;
  is_counterfactual: boolean;
  obs_mask_t0: boolean[];
  alive_t0: boolean[];
  ghost_belief_t0: number[][][];
  trajectories: number[][][][];
  mean_trajectories: number[][][];
  ground_truth_t0: number[][];
  ground_truth_future: number[][][];
  ghost_errors_units: Record<string, number>;
  ghost_min_errors_units: Record<string, number>;
  site_pressure: SitePressure;
  baseline_site_pressure: SitePressure;
}

export interface BenchmarkMetrics {
  ghost_min_dist_1_units: number;
  ghost_min_dist_20_units: number;
  min_ade_20_units: number;
  min_fde_20_units: number;
  wall_violation_pct: number;
  latency_k50_ms: number;
  evaluated_ghost_agents: number;
  evaluated_scenes: number;
}

export interface BenchmarkResults {
  map: string;
  dataset: string;
  device: string;
  dry_run: boolean;
  elapsed_minutes: number;
  splits: {
    train_rounds: number;
    val_rounds: number;
    test_rounds: number;
    train_windows: number;
    val_windows: number;
    test_windows: number;
  };
  flow_dit: {
    parameters: number;
    epochs_completed: number;
    best_epoch: number;
    best_val_loss: number;
    ode_solver: string;
    metrics: BenchmarkMetrics;
  };
  lstm_baseline: {
    parameters: number;
    epochs_completed: number;
    best_epoch: number;
    best_val_loss: number;
    metrics: BenchmarkMetrics;
  };
  ablation_chart_url?: string;
}

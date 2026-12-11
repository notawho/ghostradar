# SPEC.md — CS2 Fog-of-War Ghost Radar & Counterfactual Simulator (Kaggle T4x2 Edition)

## 1. Product Summary
A 100% offline, from-scratch generative tactical simulator for Counter-Strike 2 (`de_dust2`):
1. **Fog-of-War Ghost Radar:** Given one team's legal partial observations (friendly states, spotted enemies, kill feed, active smokes, heard gunfire/footsteps), sample `K=50` plausible 10-player trajectories to render glowing probability heatmaps of hidden enemies—with a **"Reveal Real Pros"** toggle.
2. **Counterfactual "What-If" Clutch Simulator:** Pause any held-out test pro round on a 2D minimap, drag a living player to a new position or drop an extra virtual smoke, and roll out `K=50` 8-second multi-agent futures (`T_fut=32` @ 4 Hz) to measure how tactical site control shifts.

## 2. Repository Structure
```text
ghostradar/
├── AGENTS.md
├── SPEC.md
├── pyproject.toml
├── .gitignore
├── docs/
│   ├── schema_verified.json
│   ├── benchmark_results.json
│   └── ablation_chart.png
├── scripts/
│   ├── inspect_schema.py            # Phase 0: verify HF byte-range schema
│   └── fetch_dust2_states.py        # Byte-offset downloader -> data/processed/de_dust2/
├── src/ghostradar/
│   ├── __init__.py
│   ├── config.py                    # Dust2 radar projection & constants
│   ├── data/
│   │   ├── hf_range_reader.py       # HTTP Range reader via members.parquet
│   │   ├── round_assembler.py       # Aligns 10 POV .states.npy -> [T, 10, 14] @ 4 Hz
│   │   ├── fog_of_war.py            # Causal CT/T partial-observability masking
│   │   └── dataset.py               # PyTorch Dataset (hist, fut, obs_mask, cond)
│   ├── models/
│   │   ├── flow_dit.py              # ~12M-15M Factorized Flow Matching DiT
│   │   ├── lstm_baseline.py         # Deterministic multi-agent LSTM baseline
│   │   └── sampler.py               # 12-step Midpoint ODE solver w/ t=0 inpainting
│   └── api/
│       ├── schemas.py               # Pydantic API contracts
│       └── server.py                # FastAPI server (+ serves web/dist in production)
├── kaggle_job/
│   ├── kernel-metadata.json         # Kaggle CLI script config (GPU T4 x2)
│   └── train_kaggle.py              # Self-contained training + ablation script for Kaggle
├── web/                             # Vite + React + TypeScript + Tailwind + Canvas
└── tests/
    ├── test_range_reader.py
    ├── test_fog_of_war.py
    ├── test_flow_model.py
    └── test_api.py
```

## 3. Data Pipeline (`ArnieRamesh/CounterStrike-Dataset`, CC BY-NC 4.0)
- **Byte-Offset Zero-Video Fetch:** Read `releases/{tiny,1k}/{train,val,test}.parquet` and `indexes/members/map=de_dust2/match=<match_id>/members.parquet`. Filter strictly to `.states.npy` and `.metadata.json`. Fetch slices via `httpx` with header `Range: bytes={byte_offset}-{byte_offset + byte_length - 1}`.
- **10-POV Alignment:** Synchronize all 10 `pov_idx` clips per `(match_id, round_idx)` onto their common tick overlap and subsample to **4 Hz** (`dt = 0.25 s`). Save each round as `data/processed/de_dust2/{split}/{match_id}_r{round_idx:03d}.npz`. Also save a 256x256 empirical `walkable_mask.npy` built from train-split player positions.
- **Dust II Calibration (`1024 x 1024`):** `POS_X = -2476.0`, `POS_Y = 3239.0`, `SCALE = 4.4`.
  - `px = (world_x - POS_X) / SCALE`, `py = (POS_Y - world_y) / SCALE`
  - `nx = (px / 512.0) - 1.0`, `ny = (py / 512.0) - 1.0`, `nz = clip(world_z / 512.0, -1.0, 1.0)`

## 4. Tensor & Fog-of-War Contracts
- **Agent State `X` `[T, 10, 14]` (float32):** Agents `0..4` = CT, `5..9` = T. Features: `nx, ny, nz, vx, vy, sin(yaw), cos(yaw), alive, hp_norm, has_armor, weapon_tier, is_firing, has_bomb, team_id`.
- **Global / Utility Context `G` `[T, 16]` (float32):** `t_elapsed/115.0`, `bomb_planted`, `bomb_nx`, `bomb_ny`, plus 4 utility slots (`[active, is_smoke, nx, ny]`).
- **Fog-of-War Mask `obs_mask` `[T, 10]` (bool):** Friendly team always visible; dead enemies visible via kill feed; living enemy visible if within `65 deg` FOV & `< 1800` units with walkable LOS, OR fired within `1600` units, OR sprinted (`speed > 170`) within `750` units. Zero out unobserved enemy kinematics and pass an explicit `is_observed` conditioning channel.

## 5. Model & Ablation Spec
- **Window:** `T_hist = 16` (4s) -> predict `Y` of shape `[33, 10, 4]` (`nx, ny, vx, vy` for `t=0` belief + `t=1..32` future).
- **Flow Matching DiT (`flow_dit.py`):** ~12M-15M params (`d_model=192`, `n_heads=6`, `6` alternating Temporal + Social Attention blocks with AdaLN-Zero). Rectified Flow loss masked to living agents + soft walkable-mask boundary penalty.
- **Sampler (`sampler.py`):** 12-step Midpoint (RK2) ODE solver over `K=50` parallel trajectories. Clamp observed agents at `t=0` (or user-dragged counterfactual coordinates) after every step; freeze dead agents.
- **Baseline (`lstm_baseline.py`):** Deterministic 2-layer LSTM (`hidden=256`) trained on identical splits.
- **Ablation (`benchmark_results.json` & `ablation_chart.png`):** Compare Flow Matching vs. LSTM on held-out `test` split: `Ghost minDist@1 / minDist@20`, `minADE_20`, `minFDE_20`, `Wall-Violation %`, and local latency.

## 6. Kaggle Cloud Training Contract (`kaggle_job/`)
- **Private Dataset Upload:** Package `data/processed/de_dust2/` (~120 MB) as a private Kaggle Dataset named `notawho/ghostradar-dust2-states` using `kaggle datasets create -p data/processed/de_dust2 -r tar`.
- **`kaggle_job/kernel-metadata.json`:**
  ```json
  {
    "id": "notawho/ghostradar-train-dust2",
    "title": "ghostradar-train-dust2",
    "code_file": "train_kaggle.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": true,
    "enable_gpu": true,
    "enable_internet": true,
    "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": ["notawho/ghostradar-dust2-states"],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": []
  }
  ```
- **`kaggle_job/train_kaggle.py`:** Self-contained script (bundles or imports `ghostradar` model modules) that reads `/kaggle/input/ghostradar-dust2-states/`, trains `flow_dit` (60-80 epochs, FP16 AMP, batch 64 on T4) + `lstm_baseline` (40 epochs), runs full test-split evaluation, and saves `flow_dit_dust2.pt`, `lstm_dust2.pt`, `benchmark_results.json`, and `ablation_chart.png` into `/kaggle/working/`.

## 7. Web API & Interactive UI Contract
- **FastAPI (`server.py`):**
  - `GET /api/health`
  - `GET /api/rounds`
  - `GET /api/rounds/{round_id}`
  - `POST /api/predict` (accepts `round_id`, `frame_idx`, `observer_side`, `num_samples`, `counterfactual_overrides: {moved_agents, added_smokes}`; returns `latency_ms`, `ghost_belief_t0`, `trajectories`, `site_pressure`, `baseline_site_pressure`).
  - Serves compiled `web/dist` automatically when present (for single-container Hugging Face Docker Space on port `7860`).
- **React Canvas UI (`web/`):** Dark tactical Dust II radar (procedural layout fallback built from `walkable_mask.npy` so it always looks sharp), CT/T/God View switcher, Gaussian Ghost Cloud heatmap, `Reveal Real Pros` toggle, drag-to-move player + `Drop Smoke` counterfactual tool, `Simulate 50 Futures` button, and Site-Pressure Delta bars.

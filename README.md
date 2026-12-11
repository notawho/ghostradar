# GhostRadar CS2 — Fog-of-War Ghost Radar & Counterfactual Clutch Simulator

[Live Demo — coming soon](#)

[![GitHub](https://img.shields.io/badge/GitHub-notawho%2Fghostradar-181717?logo=github)](https://github.com/notawho/ghostradar)
[![Dataset](https://img.shields.io/badge/Dataset-CounterStrike--Dataset%20(CC%20BY--NC%204.0)-f59e0b)](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset)

**GhostRadar CS2** is an end-to-end, from-scratch 2D multi-agent generative tactical simulator for **Counter-Strike 2 (`de_dust2`)**, trained on professional match state trajectories via **Rectified Flow Matching**.

1. **Fog-of-War Ghost Radar:** Given one team's legal partial observations (friendly states, spotted enemies, kill feed, active smokes, heard gunfire and footsteps), the model samples `K=50` plausible 10-player trajectories to render probability heatmaps of hidden enemies—with a **"Reveal Real Pros"** toggle to compare predicted ghost clouds against ground-truth pro positions.
2. **Counterfactual "What-If" Clutch Simulator:** Pause any held-out test round on the 2D tactical radar, drag a living player to a new position or drop an extra virtual smoke, and roll out `K=50` 8-second multi-agent futures (`T_fut=32` @ 4 Hz) to measure how **A-Site**, **Mid**, and **B-Site** control shifts.

Source code: [https://github.com/notawho/ghostradar](https://github.com/notawho/ghostradar)

---

## Architecture Overview

- **Zero-Video Byte-Offset Data Pipeline:** Fetches only `.states.npy` and `.metadata.json` members from `ArnieRamesh/CounterStrike-Dataset` via HTTP `Range:` requests guided by Parquet manifests, avoiding multi-terabyte video/audio downloads.
- **10-POV 4 Hz Alignment & Walkable Mask:** Synchronizes all 10 player POVs per `(match_id, round_idx)` onto their common tick overlap at `4 Hz` (`dt = 0.25 s`) as `[T, 10, 14]` agent state tensors and `[T, 16]` global/utility context tensors, plus a `256x256` empirical `walkable_mask.npy`.
- **Causal Fog-of-War Masking:** Enforces team-legal observability (`65 deg` FOV & `< 1800` units with walkable LOS, gunfire within `1600` units, or sprinting within `750` units) and zeroes out unobserved enemy kinematics.
- **Factorized Flow Matching DiT (`FlowMatchingDiT`, 13,999,332 params):** `d_model=192`, `n_heads=6`, `6` alternating Temporal + Social Attention blocks with AdaLN-Zero conditioning, trained with Rectified Flow loss masked to living agents and a soft walkable-boundary penalty.
- **12-Step Midpoint (RK2) ODE Sampler:** Integrates `K=50` parallel futures over `[33, 10, 4]` (`t=0` belief + `t=1..32` future), clamping observed or user-dragged agents at `t=0` after each step and freezing dead agents.
- **Lightweight ONNXRuntime Deployment (Render Free, 512 MB RAM):** Exports the 14.0M-parameter DiT to a 27.55 MB self-contained FP16-weighted ONNX graph (`demo_assets/flow_dit_dust2.onnx`) and runs chunked CPU inference via `onnxruntime` without requiring PyTorch in production, bundled with a compiled React + TypeScript + Tailwind + HTML5 Canvas UI.

---

## Ablation & Benchmark Results (`de_dust2` Test Split)

Evaluated on **800 held-out test scenes** (**2,821** hidden enemy agents) on an **NVIDIA Tesla T4** (`627` train / `90` val / `87` test rounds; `101,426` / `6,754` / `6,170` windows):

| Model | Parameters | Ghost minDist@1 ↓ (units) | Ghost minDist@20 ↓ (units) | minADE@20 ↓ (units) | minFDE@20 ↓ (units) | Wall-Violation ↓ (%) | Latency (K=50, T4) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FlowMatchingDiT (12-step RK2)** | 13,999,332 | 1222.78 | **281.23** | **432.93** | **225.34** | **15.14%** | 1825.21 ms |
| **LSTMBaseline (Deterministic)** | 1,532,492 | **959.28** | 959.28 | 571.84 | 708.49 | 29.61% | 2.78 ms |

![GhostRadar CS2 Ablation Chart](docs/ablation_chart.png)

---

## Running Locally & in Docker

### Local Development
```bash
# Backend (uses demo_assets/flow_dit_dust2.onnx when present, or falls back to checkpoints/)
uv run uvicorn ghostradar.api.server:app --host 0.0.0.0 --port 7860

# Frontend dev server
cd web && npm install && npm run dev
```

### Docker (Render Free Compatible)
```bash
docker build -t ghostradar-cs2 .
docker run --rm -p 7860:7860 -e PORT=7860 ghostradar-cs2
```

---

## Dataset Attribution

Trained on `de_dust2` match state trajectories from **[ArnieRamesh/CounterStrike-Dataset](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset)**, licensed under **CC BY-NC 4.0** (Creative Commons Attribution-NonCommercial 4.0 International).

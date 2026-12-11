# AGENTS.md — GhostRadar CS2 (M1 8 GB + Kaggle T4x2 Workflow)

## Project Identity
- **Goal:** Build an end-to-end 2D Multi-Agent Flow Matching "Fog-of-War Ghost Radar" & Counterfactual Clutch Simulator for Counter-Strike 2 (`de_dust2`) trained from scratch on `ArnieRamesh/CounterStrike-Dataset`.
- **Source of Truth:** Always read `SPEC.md` before creating or modifying files. Never invent tensor shapes, API routes, or dataset column names that contradict `SPEC.md`.

## Hardware & Memory Constraints (CRITICAL — MacBook M1 8 GB Local + Kaggle T4x2 Cloud)
- **Local Machine (MacBook M1 8 GB Unified Memory, macOS zsh):**
  - NEVER run parallel multi-agent swarms; execute one task at a time.
  - Local PyTorch DataLoader MUST use `num_workers=0` and `pin_memory=False`.
  - Local inference / smoke tests auto-detect: `device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"`.
  - On `mps` (M1), use `float32` (never `bfloat16`, which M1 emulates in software) and set `PYTORCH_ENABLE_MPS_FALLBACK=1`.
  - NEVER run full multi-epoch training on the M1 Mac—full training runs on Kaggle's free `GPU T4 x2` via `kaggle kernels push`.
- **Cloud Training Machine (Kaggle `GPU T4 x2` — 2x 16 GB T4, 29 GB RAM, 4 CPUs):**
  - Use `torch.amp.autocast("cuda", dtype=torch.float16)` + `torch.amp.GradScaler("cuda")` (T4 supports fast FP16, not BF16).
  - Write ALL checkpoints, metrics JSON, and charts strictly to `/kaggle/working/` (only persistent output directory).
  - Always set a script-level safety timeout (exit cleanly & save best checkpoint well before Kaggle's limit).
- **Storage Discipline:** NEVER download full WebDataset `.tar` shards (`.rgb.mp4` / `.audio.flac` / `.masks.mkv`). ONLY fetch Parquet manifests and `.states.npy` + `.metadata.json` members via HTTP `Range:` byte-offset reads.

## Engineering Guardrails
1. **Verify Schema First:** Before writing data loaders, run `scripts/inspect_schema.py` against 1 real byte-range `.states.npy` + `.metadata.json` file and write the discovered `dtype` field names to `docs/schema_verified.json`.
2. **No Silent Fallbacks:** If an HTTP Range fetch or Kaggle CLI command fails, raise a clear error instead of generating fake random training data.
3. **Verification Gate:** Every stage must pass `uv run pytest -q` (and `npm run build` for `web/`) before moving on.
4. **Git Hygiene:** Never commit `data/`, `checkpoints/`, `checkpoints_kaggle/`, `.npz`, `.npy`, or `.pt` files to Git (keep `.gitignore` strict; bundle selected small demo artifacts only for the Hugging Face Space stage).

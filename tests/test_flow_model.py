"""Unit tests for FlowMatchingDiT, 12-step Midpoint ODE sampler, and LSTM baseline on M1/CPU."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from torch.utils.data import DataLoader

from ghostradar.config import (
    AGENT_FEAT_DIM,
    FEAT_ALIVE,
    FEAT_COS_YAW,
    FEAT_HP_NORM,
    FEAT_NX,
    FEAT_NY,
    FEAT_TEAM_ID,
    FEAT_VX,
    FEAT_VY,
    FEAT_WEAPON_TIER,
    GLOBAL_DIM,
    NUM_AGENTS,
    PRED_DIM,
    T_PRED,
    WALKABLE_MASK_SIZE,
    world_to_norm,
)
from ghostradar.data.dataset import GhostRadarDataset
from ghostradar.models.flow_dit import (
    FlowMatchingDiT,
    bilinear_sample_2d,
    build_wall_penalty_field,
    compute_flow_matching_loss,
    count_parameters,
)
from ghostradar.models.lstm_baseline import MultiAgentLSTMBaseline, compute_lstm_loss
from ghostradar.models.sampler import inject_counterfactual_smokes, sample_trajectories


def _auto_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _write_synthetic_dataset(root: Path, num_frames: int = 56) -> tuple[Path, Path]:
    split_dir = root / "train"
    split_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(123)
    x_arr = np.zeros((num_frames, NUM_AGENTS, AGENT_FEAT_DIM), dtype=np.float32)
    g_arr = np.zeros((num_frames, GLOBAL_DIM), dtype=np.float32)

    t_axis = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)
    g_arr[:, 0] = t_axis * 0.4

    # CT agents (0..4) near A/CT spawn; T agents (5..9) far away near B Tunnels so CTs don't see all Ts
    ct_nx, ct_ny = world_to_norm(800.0, 2200.0)
    t_nx, t_ny = world_to_norm(-1600.0, 1200.0)

    for a in range(NUM_AGENTS):
        is_ct = a < 5
        base_x = float(ct_nx) if is_ct else float(t_nx)
        base_y = float(ct_ny) if is_ct else float(t_ny)
        offset_x = 0.03 * (a % 5)
        offset_y = 0.02 * ((a * 2) % 5)
        x_arr[:, a, FEAT_NX] = np.clip(base_x + offset_x + 0.08 * np.sin(t_axis * 3.0 + a), -0.9, 0.9)
        x_arr[:, a, FEAT_NY] = np.clip(base_y + offset_y + 0.08 * np.cos(t_axis * 2.5 + a), -0.9, 0.9)
        x_arr[:, a, FEAT_VX] = 0.15 * np.cos(t_axis * 3.0 + a)
        x_arr[:, a, FEAT_VY] = -0.15 * np.sin(t_axis * 2.5 + a)
        x_arr[:, a, FEAT_COS_YAW] = 1.0 if is_ct else -1.0
        x_arr[:, a, FEAT_ALIVE] = 1.0
        x_arr[:, a, FEAT_HP_NORM] = 1.0
        x_arr[:, a, FEAT_WEAPON_TIER] = 0.8
        x_arr[:, a, FEAT_TEAM_ID] = 0.0 if is_ct else 1.0

    # Make enemy agent 5 dead across the entire clip so dead-agent freezing & kill-feed visibility apply
    dead_pos_x = float(x_arr[0, 5, FEAT_NX])
    dead_pos_y = float(x_arr[0, 5, FEAT_NY])
    x_arr[:, 5, FEAT_ALIVE] = 0.0
    x_arr[:, 5, FEAT_NX] = dead_pos_x
    x_arr[:, 5, FEAT_NY] = dead_pos_y
    x_arr[:, 5, FEAT_VX] = 0.0
    x_arr[:, 5, FEAT_VY] = 0.0

    # Add slight deterministic jitter to living trajectories
    living_jitter = rng.normal(0.0, 0.005, size=(num_frames, NUM_AGENTS)).astype(np.float32)
    living_jitter[:, 5] = 0.0
    x_arr[:, :, FEAT_NX] = np.clip(x_arr[:, :, FEAT_NX] + living_jitter, -0.95, 0.95)

    np.savez_compressed(
        split_dir / "synth_match_r001.npz",
        X=x_arr,
        G=g_arr,
        ticks=np.arange(num_frames, dtype=np.int32) * 16,
        match_id="synth_match",
        round_idx=np.int32(1),
        map_name="de_dust2",
    )

    # Walkable mask with corridors open and borders walled off
    walkable = np.ones((WALKABLE_MASK_SIZE, WALKABLE_MASK_SIZE), dtype=np.uint8)
    walkable[:16, :] = 0
    walkable[-16:, :] = 0
    walkable[:, :16] = 0
    walkable[:, -16:] = 0
    # Add an interior central pillar wall to block cross-map LOS and test wall gradients
    walkable[110:146, 110:146] = 0
    wm_path = root / "walkable_mask.npy"
    np.save(wm_path, walkable)
    return split_dir, wm_path


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in batch.items():
        if v.is_floating_point():
            out[k] = v.to(device=device, dtype=torch.float32)
        else:
            out[k] = v.to(device=device)
    return out


def test_flow_dit_param_count_forward_and_three_step_loss_decrease(tmp_path: Path) -> None:
    device = _auto_device()
    torch.manual_seed(7)

    model = FlowMatchingDiT().to(device=device, dtype=torch.float32)
    n_params = count_parameters(model)
    assert 12_000_000 <= n_params <= 15_000_000, f"Expected 12M-15M params, got {n_params:,}"

    split_dir, wm_path = _write_synthetic_dataset(tmp_path)
    ds = GhostRadarDataset(split_dir, walkable_mask_path=wm_path, stride=8, sides=("CT", "T"))
    loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0, pin_memory=False)
    assert loader.num_workers == 0
    assert loader.pin_memory is False

    raw_batch = next(iter(loader))
    batch = _move_batch(raw_batch, device)

    # Verify initial AdaLN-Zero output shape and exact zero initialization
    bsz = batch["fut"].shape[0]
    y_dummy = torch.randn((bsz, T_PRED, NUM_AGENTS, PRED_DIM), device=device, dtype=torch.float32)
    tau_dummy = torch.full((bsz,), 0.5, device=device, dtype=torch.float32)
    v_init = model(
        y_dummy,
        tau_dummy,
        batch["hist"],
        batch["obs_mask"],
        batch["cond"],
        batch["observer_side"],
    )
    assert v_init.shape == (bsz, T_PRED, NUM_AGENTS, PRED_DIM)
    assert v_init.dtype == torch.float32
    assert torch.all(v_init == 0.0)

    # Confirm 3-step gradient descent strictly decreases Rectified Flow + boundary loss
    wall_field = build_wall_penalty_field(np.load(wm_path)).to(device=device, dtype=torch.float32)
    fixed_noise = torch.randn_like(batch["fut"])
    fixed_tau = torch.tensor([0.25, 0.75], device=device, dtype=torch.float32)[:bsz]

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    losses: list[float] = []
    for _ in range(4):
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = compute_flow_matching_loss(
            model=model,
            batch=batch,
            wall_penalty_field=wall_field,
            noise=fixed_noise,
            tau=fixed_tau,
        )
        assert torch.isfinite(loss)
        assert metrics["boundary_loss"] >= 0.0
        losses.append(float(loss.item()))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    assert losses[-1] < losses[0], f"Expected 3-step loss decrease, got {losses}"
    assert losses[-1] < losses[1], f"Expected continued loss decrease, got {losses}"


def test_sampler_k50_inpainting_dead_freezing_and_counterfactuals(tmp_path: Path) -> None:
    device = _auto_device()
    torch.manual_seed(11)

    split_dir, wm_path = _write_synthetic_dataset(tmp_path)
    ds = GhostRadarDataset(split_dir, walkable_mask_path=wm_path, stride=8, sides=("CT",))
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=False)
    batch = _move_batch(next(iter(loader)), device)

    model = FlowMatchingDiT().to(device=device, dtype=torch.float32)
    # Nudge final layer weights slightly so velocity field is non-zero during ODE integration
    with torch.no_grad():
        model.final_layer.proj.weight.normal_(mean=0.0, std=0.02)
        model.final_layer.adaLN[1].weight.normal_(mean=0.0, std=0.02)
    model.eval()

    samples = sample_trajectories(
        model=model,
        hist=batch["hist"],
        obs_mask=batch["obs_mask"],
        cond=batch["cond"],
        observer_side=batch["observer_side"],
        num_samples=50,
        num_steps=12,
        seed=42,
    )
    assert samples.shape == (1, 50, T_PRED, NUM_AGENTS, PRED_DIM)
    assert samples.dtype == torch.float32
    assert torch.isfinite(samples).all()
    assert torch.all(samples[..., :2] >= -1.0) and torch.all(samples[..., :2] <= 1.0)

    obs_t0 = batch["obs_mask"][0, -1]  # [10] bool
    alive_t0 = batch["hist"][0, -1, :, FEAT_ALIVE] > 0.5
    known_t0 = batch["hist"][0, -1, :, [FEAT_NX, FEAT_NY, FEAT_VX, FEAT_VY]]

    # 1. Exact t=0 observed-agent clamping across all K=50 trajectories
    assert torch.any(obs_t0 & alive_t0)
    for agent_idx in range(NUM_AGENTS):
        if bool(obs_t0[agent_idx].item()):
            expected = known_t0[agent_idx].unsqueeze(0).expand(50, PRED_DIM)
            actual = samples[0, :, 0, agent_idx, :]
            max_diff = float((actual - expected).abs().max().item())
            assert max_diff == 0.0, f"Observed agent {agent_idx} not clamped at t=0: diff={max_diff}"

    # 2. Dead agent (agent 5) must stay frozen across all 33 timesteps and all K=50 trajectories
    assert not bool(alive_t0[5].item())
    dead_expected = known_t0[5].view(1, 1, PRED_DIM).expand(50, T_PRED, PRED_DIM)
    assert float((samples[0, :, :, 5, :] - dead_expected).abs().max().item()) == 0.0

    # 3. Unobserved living enemy ghosts at t=0 must remain stochastic across K=50 samples
    unobs_living = (~obs_t0) & alive_t0
    assert torch.any(unobs_living), "Expected at least one hidden enemy in CT Fog-of-War"
    ghost_idx = int(torch.nonzero(unobs_living, as_tuple=False)[0].item())
    ghost_std = float(samples[0, :, 0, ghost_idx, :2].std(dim=0).mean().item())
    assert ghost_std > 1e-2, f"Expected diverse K=50 ghost samples, got std={ghost_std}"

    # 4. Counterfactual moved_agents & added_smokes conditioning
    cond_orig = batch["cond"].clone()
    cond_smoked = inject_counterfactual_smokes(batch["cond"], added_smokes=[(0.12, -0.34)])
    assert torch.equal(batch["cond"], cond_orig), "inject_counterfactual_smokes must not mutate input"
    assert float(cond_smoked[0, -1, 4].item()) == 1.0
    assert float(cond_smoked[0, -1, 5].item()) == 1.0
    assert np.isclose(float(cond_smoked[0, -1, 6].item()), 0.12, atol=1e-6)
    assert np.isclose(float(cond_smoked[0, -1, 7].item()), -0.34, atol=1e-6)

    cf_samples = sample_trajectories(
        model=model,
        hist=batch["hist"],
        obs_mask=batch["obs_mask"],
        cond=batch["cond"],
        observer_side=batch["observer_side"],
        num_samples=50,
        num_steps=12,
        moved_agents={0: (0.25, -0.35)},
        added_smokes=[(0.12, -0.34)],
        seed=42,
    )
    moved_xy = cf_samples[0, :, 0, 0, :2]
    target_xy = torch.tensor([0.25, -0.35], device=device, dtype=torch.float32).expand_as(moved_xy)
    assert float((moved_xy - target_xy).abs().max().item()) == 0.0
    # Smoke injection + moved player must shift downstream multi-agent trajectory predictions
    assert not torch.allclose(samples[:, :, 1:, :, :2], cf_samples[:, :, 1:, :, :2])


def test_wall_penalty_bilinear_gradients_and_lstm_baseline(tmp_path: Path) -> None:
    device = _auto_device()
    torch.manual_seed(19)

    split_dir, wm_path = _write_synthetic_dataset(tmp_path)
    wall_field = build_wall_penalty_field(np.load(wm_path)).to(device=device, dtype=torch.float32)

    # Point inside central pillar wall (0.0, 0.0 -> pixel 128, 128 where walkable == 0)
    nx = torch.tensor([0.02], device=device, dtype=torch.float32, requires_grad=True)
    ny = torch.tensor([-0.03], device=device, dtype=torch.float32, requires_grad=True)
    pen = bilinear_sample_2d(wall_field, nx, ny)
    assert float(pen.item()) > 0.0
    pen.sum().backward()
    assert nx.grad is not None and ny.grad is not None
    assert float(nx.grad.abs().item()) + float(ny.grad.abs().item()) > 0.0

    # LSTM baseline forward, clamping, and 3-step loss decrease
    ds = GhostRadarDataset(split_dir, walkable_mask_path=wm_path, stride=8, sides=("CT", "T"))
    loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0, pin_memory=False)
    batch = _move_batch(next(iter(loader)), device)

    lstm = MultiAgentLSTMBaseline(hidden_dim=256, num_layers=2).to(device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(lstm.parameters(), lr=1e-3)
    lstm_losses: list[float] = []
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        loss, _ = compute_lstm_loss(lstm, batch)
        lstm_losses.append(float(loss.item()))
        loss.backward()
        opt.step()

    assert lstm_losses[-1] < lstm_losses[0], f"Expected LSTM loss decrease, got {lstm_losses}"

    pred = lstm.predict(
        batch["hist"],
        batch["obs_mask"],
        batch["cond"],
        batch["observer_side"],
        clamp_observed=True,
    )
    assert pred.shape == (batch["fut"].shape[0], T_PRED, NUM_AGENTS, PRED_DIM)
    assert float((pred[:, :, 5, 2:]).abs().max().item()) == 0.0  # Dead agent frozen velocity


def test_kaggle_script_checkpoint_and_obs_mask_parity(tmp_path: Path) -> None:
    import importlib.util
    import sys

    script_path = Path(__file__).resolve().parents[1] / "kaggle_job" / "train_kaggle.py"
    spec = importlib.util.spec_from_file_location("train_kaggle_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_kaggle_mod"] = mod
    spec.loader.exec_module(mod)

    # 1. Verify strict state_dict parity between Kaggle script models and package models
    k_flow = mod.FlowMatchingDiT().eval()
    p_flow = FlowMatchingDiT().eval()
    p_flow.load_state_dict(k_flow.state_dict(), strict=True)

    k_lstm = mod.MultiAgentLSTMBaseline().eval()
    p_lstm = MultiAgentLSTMBaseline().eval()
    p_lstm.load_state_dict(k_lstm.state_dict(), strict=True)

    torch.manual_seed(99)
    y = torch.randn(2, T_PRED, NUM_AGENTS, PRED_DIM)
    tau = torch.tensor([0.2, 0.8])
    hist = torch.randn(2, 16, NUM_AGENTS, 15)
    obs = torch.ones(2, 16, NUM_AGENTS, dtype=torch.bool)
    obs[:, :, 6:] = False
    cond = torch.zeros(2, 16, GLOBAL_DIM)
    side = torch.tensor([0, 1], dtype=torch.long)

    with torch.no_grad():
        assert torch.allclose(
            k_flow(y, tau, hist, obs, cond, side),
            p_flow(y, tau, hist, obs, cond, side),
            atol=1e-6,
        )
        assert torch.allclose(
            k_lstm(hist, obs, cond, side),
            p_lstm(hist, obs, cond, side),
            atol=1e-6,
        )

    # 2. Verify vectorized compute_obs_mask_fast matches canonical fog_of_war.compute_obs_mask
    from ghostradar.data.fog_of_war import compute_obs_mask

    split_dir, wm_path = _write_synthetic_dataset(tmp_path)
    wm = np.load(wm_path)
    with np.load(split_dir / "synth_match_r001.npz") as npz:
        x_arr = npz["X"]
        g_arr = npz["G"]
    for s_name in ("CT", "T", "GOD"):
        ref_mask = compute_obs_mask(x_arr, observer_side=s_name, walkable_mask=wm, g_tensor=g_arr)
        fast_mask = mod.compute_obs_mask_fast(
            x_arr, observer_side=s_name, walkable_mask=wm, g_tensor=g_arr
        )
        assert np.array_equal(ref_mask, fast_mask)


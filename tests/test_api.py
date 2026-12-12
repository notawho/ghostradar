"""Integration tests for the GhostRadar FastAPI server and Pydantic contracts."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ghostradar.api.schemas import PredictRequest
from ghostradar.api.server import create_app
from ghostradar.config import NUM_AGENTS, T_PRED, WALKABLE_MASK_SIZE


@pytest.fixture(scope="module")
def api_client() -> TestClient:
    app = create_app()
    with TestClient(app) as client:
        yield client


def test_health_map_and_benchmarks(api_client: TestClient) -> None:
    resp = api_client.get("/api/health")
    assert resp.status_code == 200
    health = resp.json()
    assert health["status"] == "ok"
    assert health["dtype"] == "float32"
    assert health["model_loaded"] is True
    assert 12_000_000 <= health["model_parameters"] <= 15_000_000
    assert health["num_rounds"] == 87
    assert health["map_name"] == "de_dust2"

    map_resp = api_client.get("/api/map")
    assert map_resp.status_code == 200
    map_data = map_resp.json()
    assert map_data["mask_size"] == WALKABLE_MASK_SIZE
    raw_bytes = base64.b64decode(map_data["walkable_layers_b64"])
    assert len(raw_bytes) == WALKABLE_MASK_SIZE * WALKABLE_MASK_SIZE
    zone_ids = {z["id"] for z in map_data["zones"]}
    assert {"a_site", "mid", "b_site"}.issubset(zone_ids)

    bench_resp = api_client.get("/api/benchmarks")
    assert bench_resp.status_code == 200
    bench = bench_resp.json()
    expected_path = Path(__file__).resolve().parents[1] / "docs" / "benchmark_results.json"
    expected_bench = json.loads(expected_path.read_text(encoding="utf-8"))
    assert bench["flow_dit"]["metrics"] == expected_bench["flow_dit"]["metrics"]
    assert bench["lstm_baseline"]["metrics"] == expected_bench["lstm_baseline"]["metrics"]
    assert bench["ablation_chart_url"] == "/api/benchmarks/chart"

    chart_resp = api_client.get("/api/benchmarks/chart")
    assert chart_resp.status_code == 200
    assert chart_resp.headers["content-type"] == "image/png"


def test_rounds_listing_and_detail(api_client: TestClient) -> None:
    rounds_resp = api_client.get("/api/rounds")
    assert rounds_resp.status_code == 200
    rounds = rounds_resp.json()["rounds"]
    assert len(rounds) == 87

    first_round = rounds[0]
    rid = first_round["round_id"]

    detail_resp = api_client.get(f"/api/rounds/{rid}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["round_id"] == rid
    assert detail["num_frames"] == first_round["num_frames"]
    assert len(detail["frames"]) == detail["num_frames"]
    frame0 = detail["frames"][0]
    assert len(frame0["agents"]) == NUM_AGENTS
    assert len(frame0["obs_mask_ct"]) == NUM_AGENTS
    assert len(frame0["obs_mask_t"]) == NUM_AGENTS

    missing_resp = api_client.get("/api/rounds/nonexistent_round_999")
    assert missing_resp.status_code == 404


def test_predict_modes_clamping_and_early_frame_padding(api_client: TestClient) -> None:
    # Verify default production request contract
    default_req = PredictRequest(round_id="16d22dd71d_r000", frame_idx=60)
    assert default_req.num_samples == 50
    assert default_req.num_steps == 12

    rounds = api_client.get("/api/rounds").json()["rounds"]
    target_round = rounds[0]
    rid = target_round["round_id"]
    frame_idx = target_round["default_frame_idx"]

    for side in ("CT", "T", "GOD"):
        resp = api_client.post(
            "/api/predict",
            json={
                "round_id": rid,
                "frame_idx": frame_idx,
                "observer_side": side,
                "num_samples": 4,
                "num_steps": 4,
                "seed": 42,
            },
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["round_id"] == rid
        assert data["observer_side"] == side
        assert data["num_samples"] == 4
        assert data["is_counterfactual"] is False
        assert data["latency_ms"] > 0.0

        belief_t0 = np.array(data["ghost_belief_t0"], dtype=np.float32)
        traj = np.array(data["trajectories"], dtype=np.float32)
        mean_traj = np.array(data["mean_trajectories"], dtype=np.float32)
        gt_t0 = np.array(data["ground_truth_t0"], dtype=np.float32)

        assert belief_t0.shape == (4, NUM_AGENTS, 2)
        assert traj.shape == (4, T_PRED, NUM_AGENTS, 2)
        assert mean_traj.shape == (T_PRED, NUM_AGENTS, 2)
        assert gt_t0.shape == (NUM_AGENTS, 2)
        assert np.all(np.isfinite(traj))
        assert data["site_pressure"] == data["baseline_site_pressure"]

        for zone in ("a_site", "mid", "b_site"):
            zm = data["site_pressure"][zone]
            assert 0.0 <= zm["t_pressure"] <= 100.0
            assert 0.0 <= zm["ct_control"] <= 100.0
            assert abs((zm["t_pressure"] + zm["ct_control"]) - 100.0) <= 0.1

        # Observed living agents at t=0 must remain clamped to ground truth
        obs_t0 = data["obs_mask_t0"]
        alive_t0 = data["alive_t0"]
        for a in range(NUM_AGENTS):
            if obs_t0[a] and alive_t0[a]:
                assert np.allclose(belief_t0[:, a, :], gt_t0[a][None, :], atol=1e-3)

    # Also test early frame_idx=2 (requires left-padding history window)
    early_resp = api_client.post(
        "/api/predict",
        json={
            "round_id": rid,
            "frame_idx": 2,
            "observer_side": "CT",
            "num_samples": 4,
            "num_steps": 4,
            "seed": 7,
        },
    )
    assert early_resp.status_code == 200
    assert np.all(np.isfinite(np.array(early_resp.json()["trajectories"], dtype=np.float32)))


def test_predict_counterfactual_overrides_and_validation(api_client: TestClient) -> None:
    rounds = api_client.get("/api/rounds").json()["rounds"]
    rid = rounds[0]["round_id"]
    detail = api_client.get(f"/api/rounds/{rid}").json()
    frame_idx = detail["default_frame_idx"]
    frame = detail["frames"][frame_idx]

    # Pick a living CT agent to move near B-Site
    living_ct = next(a["agent_id"] for a in frame["agents"] if a["team"] == "CT" and a["alive"])
    target_nx, target_ny = -0.58, -0.70

    cf_resp = api_client.post(
        "/api/predict",
        json={
            "round_id": rid,
            "frame_idx": frame_idx,
            "observer_side": "CT",
            "num_samples": 4,
            "num_steps": 4,
            "seed": 42,
            "counterfactual_overrides": {
                "moved_agents": {str(living_ct): [target_nx, target_ny]},
                "added_smokes": [[0.10, -0.25]],
            },
        },
    )
    assert cf_resp.status_code == 200, cf_resp.text
    cf_data = cf_resp.json()
    assert cf_data["is_counterfactual"] is True

    belief_t0 = np.array(cf_data["ghost_belief_t0"], dtype=np.float32)
    assert np.allclose(
        belief_t0[:, living_ct, :],
        np.array([[target_nx, target_ny]], dtype=np.float32),
        atol=1e-4,
    )
    assert cf_data["site_pressure"] != cf_data["baseline_site_pressure"]

    # Out-of-bounds frame_idx -> 400
    oob_resp = api_client.post(
        "/api/predict",
        json={"round_id": rid, "frame_idx": 99999, "observer_side": "CT", "num_samples": 4},
    )
    assert oob_resp.status_code == 400

    # Invalid observer_side -> 422
    bad_side = api_client.post(
        "/api/predict",
        json={"round_id": rid, "frame_idx": frame_idx, "observer_side": "SPEC", "num_samples": 4},
    )
    assert bad_side.status_code == 422

    # Invalid moved_agents index -> 422
    bad_agent = api_client.post(
        "/api/predict",
        json={
            "round_id": rid,
            "frame_idx": frame_idx,
            "observer_side": "CT",
            "num_samples": 4,
            "counterfactual_overrides": {"moved_agents": {"15": [0.0, 0.0]}},
        },
    )
    assert bad_agent.status_code == 422


def test_static_web_dist_mount(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html><body>GhostRadar UI</body></html>", encoding="utf-8")

    app = create_app(web_dist_dir=dist_dir)
    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "GhostRadar UI" in root_resp.text

        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"


def test_demo_assets_fallback_and_port(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import ghostradar.api.server as server_mod

    monkeypatch.delenv("PORT", raising=False)
    assert server_mod.get_server_port() == 7860
    monkeypatch.setenv("PORT", "8000")
    assert server_mod.get_server_port() == 8000

    monkeypatch.setattr(server_mod, "_DEFAULT_CHECKPOINT_PATH", tmp_path / "missing.pt")
    monkeypatch.setattr(server_mod, "_DEFAULT_ONNX_PATH", tmp_path / "missing.onnx")
    monkeypatch.setattr(server_mod, "_DEFAULT_DATA_DIR", tmp_path / "missing_data")

    app = server_mod.create_app()
    with TestClient(app) as client:
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["model_loaded"] is True
        assert health["checkpoint"] == "flow_dit_dust2.onnx"
        assert health["device"] == "onnx-cpu"
        assert health["num_rounds"] == 6

        rounds_resp = client.get("/api/rounds")
        assert rounds_resp.status_code == 200
        rounds = rounds_resp.json()["rounds"]
        assert len(rounds) == 6

        first = rounds[0]
        pred_resp = client.post(
            "/api/predict",
            json={
                "round_id": first["round_id"],
                "frame_idx": first["default_frame_idx"],
                "observer_side": "CT",
                "num_samples": 4,
                "num_steps": 4,
                "seed": 42,
            },
        )
        assert pred_resp.status_code == 200, pred_resp.text
        assert pred_resp.json()["num_samples"] == 4


def test_root_resolution_outside_repo(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import ghostradar.api.server as server_mod

    repo_root = Path(__file__).resolve().parents[1]
    fake_file = (
        tmp_path
        / "usr"
        / "local"
        / "lib"
        / "python3.11"
        / "site-packages"
        / "ghostradar"
        / "api"
        / "server.py"
    )
    fake_file.parent.mkdir(parents=True)
    fake_file.write_text("# simulated site-packages module", encoding="utf-8")
    monkeypatch.setattr(server_mod, "__file__", str(fake_file))

    app_root = tmp_path / "app"
    (app_root / "demo_assets").mkdir(parents=True)
    (app_root / "demo_assets" / "flow_dit_dust2.onnx").symlink_to(
        repo_root / "demo_assets" / "flow_dit_dust2.onnx"
    )
    (app_root / "demo_assets" / "rounds").symlink_to(repo_root / "demo_assets" / "rounds")
    (app_root / "docs").mkdir(parents=True)
    (app_root / "docs" / "benchmark_results.json").symlink_to(
        repo_root / "docs" / "benchmark_results.json"
    )
    (app_root / "web" / "dist").mkdir(parents=True)
    (app_root / "web" / "dist" / "index.html").write_text(
        "<html><body>Docker UI</body></html>", encoding="utf-8"
    )

    cwd_root = tmp_path / "other_cwd"
    (cwd_root / "demo_assets").mkdir(parents=True)
    empty_cwd = tmp_path / "empty"
    empty_cwd.mkdir(parents=True)

    # 1. GHOSTRADAR_ROOT takes precedence over cwd
    monkeypatch.setenv("GHOSTRADAR_ROOT", str(app_root))
    monkeypatch.chdir(cwd_root)
    assert server_mod.resolve_repo_root() == app_root.resolve()

    # 2. GHOSTRADAR_ROOT resolves all assets even when cwd has no assets and no checkpoints/ or data/ exist
    monkeypatch.chdir(empty_cwd)
    app = server_mod.create_app()
    with TestClient(app) as client:
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["checkpoint"] == "flow_dit_dust2.onnx"
        assert health["device"] == "onnx-cpu"
        assert health["num_rounds"] == 6

        bench_resp = client.get("/api/benchmarks")
        assert bench_resp.status_code == 200

        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "Docker UI" in root_resp.text


def test_backend_selection_default_frame_and_lru_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import ghostradar.api.server as server_mod

    # 1. _compute_default_frame_idx defaults to ~25s (frame 100 @ 4 Hz) on long rounds
    g_long = np.zeros((200, 16), dtype=np.float32)
    _, _, def_long = server_mod._compute_default_frame_idx(200, g_long)
    assert def_long == 100

    g_short = np.zeros((60, 16), dtype=np.float32)
    _, _, def_short = server_mod._compute_default_frame_idx(60, g_short)
    assert def_short == 30

    # 2. _resolve_checkpoint_path prefers .pt when accelerator is available, .onnx otherwise
    fake_root = tmp_path / "repo"
    (fake_root / "checkpoints").mkdir(parents=True)
    (fake_root / "demo_assets").mkdir(parents=True)
    pt_path = fake_root / "checkpoints" / "flow_dit_dust2.pt"
    onnx_path = fake_root / "demo_assets" / "flow_dit_dust2.onnx"
    pt_path.write_bytes(b"pt")
    onnx_path.write_bytes(b"onnx")

    monkeypatch.delenv("GHOSTRADAR_CHECKPOINT", raising=False)
    monkeypatch.setattr(server_mod, "_has_torch_accelerator", lambda: True)
    assert server_mod._resolve_checkpoint_path(None, root=fake_root) == pt_path

    monkeypatch.setattr(server_mod, "_has_torch_accelerator", lambda: False)
    assert server_mod._resolve_checkpoint_path(None, root=fake_root) == onnx_path

    # 3. LRU cache hit returns identical trajectories with latency_ms > 0
    app = server_mod.create_app()
    with TestClient(app) as client:
        rounds = client.get("/api/rounds").json()["rounds"]
        rid = rounds[0]["round_id"]
        payload = {
            "round_id": rid,
            "frame_idx": rounds[0]["default_frame_idx"],
            "observer_side": "CT",
            "num_samples": 4,
            "num_steps": 2,
            "seed": 42,
        }
        r1 = client.post("/api/predict", json=payload)
        assert r1.status_code == 200
        d1 = r1.json()
        r2 = client.post("/api/predict", json=payload)
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["latency_ms"] > 0.0
        assert d2["trajectories"] == d1["trajectories"]
        assert d2["site_pressure"] == d1["site_pressure"]

    # 3. With GHOSTRADAR_ROOT unset, cwd is used before __file__.parents[3]
    monkeypatch.delenv("GHOSTRADAR_ROOT", raising=False)
    monkeypatch.chdir(app_root)
    assert server_mod.resolve_repo_root() == app_root.resolve()

    app_from_cwd = server_mod.create_app()
    with TestClient(app_from_cwd) as client:
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["checkpoint"] == "flow_dit_dust2.onnx"
        assert health["num_rounds"] == 6

        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "Docker UI" in root_resp.text


def test_backend_selection_default_frame_and_lru_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import ghostradar.api.server as server_mod

    # 1. _compute_default_frame_idx defaults to ~25s (frame 100 @ 4 Hz) on long rounds
    g_long = np.zeros((200, 16), dtype=np.float32)
    _, _, def_long = server_mod._compute_default_frame_idx(200, g_long)
    assert def_long == 100

    g_short = np.zeros((60, 16), dtype=np.float32)
    _, _, def_short = server_mod._compute_default_frame_idx(60, g_short)
    assert def_short == 30

    # 2. _resolve_checkpoint_path prefers .pt when accelerator is available, .onnx otherwise
    fake_root = tmp_path / "repo"
    (fake_root / "checkpoints").mkdir(parents=True)
    (fake_root / "demo_assets").mkdir(parents=True)
    pt_path = fake_root / "checkpoints" / "flow_dit_dust2.pt"
    onnx_path = fake_root / "demo_assets" / "flow_dit_dust2.onnx"
    pt_path.write_bytes(b"pt")
    onnx_path.write_bytes(b"onnx")

    monkeypatch.delenv("GHOSTRADAR_CHECKPOINT", raising=False)
    monkeypatch.setattr(server_mod, "_has_torch_accelerator", lambda: True)
    assert server_mod._resolve_checkpoint_path(None, root=fake_root) == pt_path

    monkeypatch.setattr(server_mod, "_has_torch_accelerator", lambda: False)
    assert server_mod._resolve_checkpoint_path(None, root=fake_root) == onnx_path

    # 3. LRU cache hit returns identical trajectories with latency_ms > 0
    app = server_mod.create_app()
    with TestClient(app) as client:
        rounds = client.get("/api/rounds").json()["rounds"]
        rid = rounds[0]["round_id"]
        payload = {
            "round_id": rid,
            "frame_idx": rounds[0]["default_frame_idx"],
            "observer_side": "CT",
            "num_samples": 4,
            "num_steps": 2,
            "seed": 42,
        }
        r1 = client.post("/api/predict", json=payload)
        assert r1.status_code == 200
        d1 = r1.json()
        r2 = client.post("/api/predict", json=payload)
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["latency_ms"] > 0.0
        assert d2["trajectories"] == d1["trajectories"]
        assert d2["site_pressure"] == d1["site_pressure"]

"""Tests for schema verification, HF byte-range reader, 10-POV round assembler, and Dataset."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ghostradar.config import (
    DUST2_SITE_A_WORLD,
    FEAT_ALIVE,
    FEAT_HAS_BOMB,
    FEAT_IS_FIRING,
    FEAT_NX,
    FEAT_NY,
    FEAT_TEAM_ID,
    FEAT_VX,
    FEAT_VY,
    T_FUT,
    T_HIST,
    WEAPON_ID_C4,
    WEAPON_ID_SMOKE,
)
from ghostradar.data.dataset import GhostRadarDataset, make_dataloader
from ghostradar.data.hf_range_reader import (
    HFRangeReader,
    MemberSlice,
    RoundClipRefs,
    parse_sample_key,
)
from ghostradar.data.round_assembler import (
    IncompleteRoundError,
    assemble_round,
    build_walkable_mask,
    save_round_npz,
)

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "docs" / "schema_verified.json"

VERIFIED_STATES_DTYPE = np.dtype(
    [
        ("tick", "<u4"),
        ("pitch", "<f4"),
        ("yaw", "<f4"),
        ("pos_x", "<f4"),
        ("pos_y", "<f4"),
        ("pos_z", "<f4"),
        ("vel_x", "<f4"),
        ("vel_y", "<f4"),
        ("vel_z", "<f4"),
        ("grounded", "u1"),
        ("duck_amount", "<f4"),
        ("active_weapon_id", "<u2"),
        ("inventory_ids", "<u2", (16,)),
        ("is_scoped", "u1"),
        ("zoom_level", "u1"),
        ("is_reloading", "u1"),
        ("ammo_clip", "u1"),
        ("ammo_reserve", "<u2"),
        ("player_alive", "u1"),
        ("health", "u1"),
        ("armor_value", "u1"),
        ("has_helmet", "u1"),
        ("has_defuser", "u1"),
        ("has_bomb", "u1"),
        ("balance", "<u2"),
        ("flash_duration", "<f4"),
        ("took_fire_damage", "u1"),
        ("team_num", "u1"),
        ("t_score", "u1"),
        ("ct_score", "u1"),
        ("kills", "<u2"),
    ]
)


def _make_npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def _make_parquet_bytes(columns: dict[str, list[object]]) -> bytes:
    table = pa.table(columns)
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def _make_synthetic_clip(
    match_id: str,
    round_idx: int,
    pov_idx: int,
    team_side: str,
    num_frames: int = 440,
    start_tick: int = 5304,
    pos_x: float = -400.0,
    pos_y: float = 1200.0,
) -> tuple[np.ndarray, dict[str, object]]:
    arr = np.zeros(num_frames, dtype=VERIFIED_STATES_DTYPE)
    arr["tick"] = start_tick + np.arange(num_frames, dtype=np.uint32) * 2
    arr["pos_x"] = pos_x
    arr["pos_y"] = pos_y
    arr["pos_z"] = 10.0
    arr["yaw"] = 0.0
    arr["player_alive"] = 1
    arr["health"] = 100
    arr["armor_value"] = 100
    arr["active_weapon_id"] = 7 if team_side == "T" else 60
    arr["ammo_clip"] = 30
    arr["team_num"] = 3 if team_side == "CT" else 2

    meta = {
        "sample_key": f"match_{match_id}__r{round_idx:03d}_p{pov_idx:02d}",
        "map": "de_dust2",
        "match_id": match_id,
        "round_idx": round_idx,
        "pov_idx": pov_idx,
        "player_id": pov_idx,
        "team_side": team_side,
        "frame0_tick": start_tick,
        "frames": num_frames,
        "fps": 32,
        "frame_tick_stride": 2,
    }
    return arr, meta


def test_schema_verified_exists_and_valid() -> None:
    assert SCHEMA_PATH.exists(), f"Missing {SCHEMA_PATH}"
    data = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    required_keys = {
        "train_parquet",
        "members_parquet",
        "range_fetch",
        "states_npy",
        "metadata_json",
        "dust2_radar_projection",
    }
    assert required_keys.issubset(data.keys())

    range_fetch = data["range_fetch"]
    assert range_fetch["http_status"] == 206
    assert range_fetch["total_bytes_fetched"] < 1_000_000

    dtype_info = data["states_npy"]["dtype"]
    assert dtype_info["kind"] == "structured"
    assert dtype_info["itemsize"] == VERIFIED_STATES_DTYPE.itemsize
    field_names = {f["name"] for f in dtype_info["fields"]}
    assert {"pos_x", "pos_y", "pos_z", "player_alive"}.issubset(field_names)

    px_info = data["dust2_radar_projection"]["pixel_coords_valid"]
    assert px_info["within_0_1024"] is True
    assert 0.0 <= px_info["px_min"] <= px_info["px_max"] <= 1024.0
    assert 0.0 <= px_info["py_min"] <= px_info["py_max"] <= 1024.0


def test_parse_sample_key_and_disallowed_members() -> None:
    assert parse_sample_key("match_2b2b1b87de__r001_p00") == ("2b2b1b87de", 1, 0)
    with pytest.raises(ValueError):
        parse_sample_key("bad_key_format")

    reader = HFRangeReader()
    for forbidden in ("rgb.mp4", "audio.flac", "actions.npy", "masks.mkv"):
        bad_clip = RoundClipRefs(
            sample_key="match_abc__r001_p00",
            match_id="abc",
            round_idx=1,
            pov_idx=0,
            states=MemberSlice("match_abc__r001_p00", forbidden, "shards/a.tar", 0, 100),
            metadata=MemberSlice("match_abc__r001_p00", "metadata.json", "shards/a.tar", 200, 50),
        )
        with pytest.raises(ValueError, match="Disallowed dataset member"):
            reader.fetch_clip(bad_clip)


def test_mocked_range_fetch_and_non_206_rejection() -> None:
    arr, meta = _make_synthetic_clip("m1", 1, 0, "CT", num_frames=16)
    npy_bytes = _make_npy_bytes(arr)
    meta_bytes = json.dumps(meta).encode("utf-8")

    # Build a synthetic shard blob with a gap between states.npy and metadata.json
    shard_blob = b"\x00" * 64 + npy_bytes + b"\x00" * 128 + meta_bytes
    s_off = 64
    s_len = len(npy_bytes)
    m_off = 64 + s_len + 128
    m_len = len(meta_bytes)

    shards_pq = _make_parquet_bytes(
        {"match_id": ["m1", "m2"], "map": ["de_dust2", "de_mirage"]}
    )
    train_pq = _make_parquet_bytes(
        {"match_id": ["m1", "m2"], "demo_sha256": ["a", "b"], "split": ["train", "train"]}
    )
    members_pq = _make_parquet_bytes(
        {
            "sample_key": [
                "match_m1__r001_p00",
                "match_m1__r001_p00",
                "match_m1__r001_p00",
            ],
            "member": ["states.npy", "metadata.json", "rgb.mp4"],
            "shard_path": [
                "shards/map=de_dust2/match=m1/000000.tar",
                "shards/map=de_dust2/match=m1/000000.tar",
                "shards/map=de_dust2/match=m1/000000.tar",
            ],
            "byte_offset": [s_off, m_off, 999999],
            "byte_length": [s_len, m_len, 50000000],
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("indexes/shards.parquet"):
            return httpx.Response(200, content=shards_pq)
        if path.endswith("releases/tiny/train.parquet"):
            return httpx.Response(200, content=train_pq)
        if path.endswith("members.parquet"):
            return httpx.Response(200, content=members_pq)
        if path.endswith("000000.tar"):
            rng = request.headers.get("Range")
            if not rng:
                return httpx.Response(200, content=shard_blob)
            start_s, end_s = rng.removeprefix("bytes=").split("-")
            start, end = int(start_s), int(end_s)
            return httpx.Response(206, content=shard_blob[start : end + 1])
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    with HFRangeReader(transport=transport, async_transport=transport, max_retries=0) as reader:
        dust2_ids = reader.fetch_release_matches("tiny", "train", map_name="de_dust2")
        assert dust2_ids == ["m1"]

        clips = reader.fetch_members_index("m1", map_name="de_dust2")
        assert len(clips) == 1
        assert clips[0].states.member == "states.npy"
        assert clips[0].metadata.member == "metadata.json"

        loaded_arr, loaded_meta = reader.fetch_clip(clips[0])
        assert loaded_arr.shape == (16,)
        assert loaded_meta["sample_key"] == "match_m1__r001_p00"
        assert reader.stats.range_requests == 1  # Coalesced single Range request

        async_res = asyncio.run(reader.fetch_round_clips_async(clips, concurrency=4))
        assert len(async_res) == 1
        assert async_res[0][0].shape == (16,)

    # Verify non-206 full download response raises RuntimeError
    bad_transport = httpx.MockTransport(lambda req: httpx.Response(200, content=shard_blob))
    with (
        HFRangeReader(transport=bad_transport, max_retries=0) as bad_reader,
        pytest.raises(RuntimeError, match="Expected HTTP 206"),
    ):
        bad_reader.fetch_range_bytes("shards/map=de_dust2/match=m1/000000.tar", s_off, s_len)


def test_assemble_round_verified_dtype_and_gameplay_signals(tmp_path: Path) -> None:
    # Interleaved POV indices: CT on p00,p05,p06,p07,p08; T on p01,p02,p03,p04,p09
    ct_povs = [0, 5, 6, 7, 8]
    t_povs = [1, 2, 3, 4, 9]
    clips: list[tuple[np.ndarray, dict[str, object]]] = []

    for i, pov in enumerate(ct_povs):
        # First CT (p00) dies at frame 80 and clip stops at frame 100
        n_frames = 100 if i == 0 else 440
        arr, meta = _make_synthetic_clip(
            "2b2b1b87de",
            round_idx=2,
            pov_idx=pov,
            team_side="CT",
            num_frames=n_frames,
            pos_x=-500.0 + i * 50.0,
            pos_y=1200.0,
        )
        if i == 0:
            arr["pos_x"][:80] = -600.0
            arr["pos_y"][:80] = 1400.0
            arr["vel_x"][:80] = 150.0
            arr["player_alive"][80:] = 0
            arr["health"][80:] = 0
            arr["pos_x"][80:] = 0.0
        if i == 1:
            # Fires AK/M4 at frame 160
            arr["ammo_clip"][160:] = 29
            # Throws smoke at frame 48 (t=1.5s -> active from t=3.0s to t=21.0s)
            arr["inventory_ids"][:48, 0] = WEAPON_ID_SMOKE
            arr["active_weapon_id"][40:49] = WEAPON_ID_SMOKE
        clips.append((arr, meta))

    for i, pov in enumerate(t_povs):
        arr, meta = _make_synthetic_clip(
            "2b2b1b87de",
            round_idx=2,
            pov_idx=pov,
            team_side="T",
            num_frames=440,
            pos_x=200.0 + i * 40.0,
            pos_y=2000.0,
        )
        if i == 0:
            # T carrier holds bomb until frame 240, then plants at Site A
            arr["has_bomb"][:240] = 1
            arr["has_bomb"][240:] = 0
            arr["active_weapon_id"][220:241] = WEAPON_ID_C4
            arr["pos_x"][200:] = DUST2_SITE_A_WORLD[0]
            arr["pos_y"][200:] = DUST2_SITE_A_WORLD[1]
        clips.append((arr, meta))

    out = assemble_round(clips)
    x_arr = out["X"]
    g_arr = out["G"]

    assert x_arr.shape == (55, 10, 14)
    assert g_arr.shape == (55, 16)
    assert x_arr.dtype == np.float32
    assert g_arr.dtype == np.float32
    assert np.isfinite(x_arr).all()
    assert np.isfinite(g_arr).all()

    # Team IDs: 0..4 CT (0.0), 5..9 T (1.0)
    assert np.all(x_arr[:, :5, FEAT_TEAM_ID] == 0.0)
    assert np.all(x_arr[:, 5:, FEAT_TEAM_ID] == 1.0)

    # Early-death CT agent 0: alive early, dead after frame 10 (frame 80 / 8 = 10), pos frozen
    assert x_arr[5, 0, FEAT_ALIVE] == 1.0
    assert x_arr[20, 0, FEAT_ALIVE] == 0.0
    assert x_arr[40, 0, FEAT_ALIVE] == 0.0
    assert np.isclose(x_arr[40, 0, FEAT_NX], x_arr[5, 0, FEAT_NX])
    assert np.isclose(x_arr[40, 0, FEAT_NY], x_arr[5, 0, FEAT_NY])
    assert x_arr[40, 0, FEAT_VX] == 0.0
    assert x_arr[40, 0, FEAT_VY] == 0.0

    # Gunfire detected for CT slot 1 around frame 20 (native frame 160 -> 160/8 = 20)
    assert np.any(x_arr[19:22, 1, FEAT_IS_FIRING] > 0.5)

    # Smoke active after delay (1.5s throw + 1.5s bloom = 3.0s -> frame 12+)
    assert np.any(g_arr[12:30, 4] > 0.5)
    assert np.any(g_arr[12:30, 5] > 0.5)  # is_smoke = 1.0

    # Bomb plant: must NOT leak before frame 30 (native frame 240 -> 240/8 = 30)
    assert np.all(g_arr[:30, 1] == 0.0)
    assert np.all(g_arr[:30, 2] == 0.0)
    assert np.all(g_arr[:30, 3] == 0.0)
    assert np.all(x_arr[:30, 5, FEAT_HAS_BOMB] == 1.0)
    assert np.all(g_arr[31:, 1] == 1.0)
    assert g_arr[31, 2] != 0.0

    # Incomplete round check
    with pytest.raises(IncompleteRoundError):
        assemble_round(clips[:9])

    # Save .npz, build walkable mask, and test GhostRadarDataset + make_dataloader
    train_dir = tmp_path / "train"
    npz_path = train_dir / "2b2b1b87de_r002.npz"
    written = save_round_npz(out, npz_path)
    assert written > 0 and npz_path.exists()

    mask = build_walkable_mask([npz_path])
    assert mask.shape == (256, 256)
    assert mask.dtype == np.uint8
    assert np.any(mask > 0)
    mask_path = tmp_path / "walkable_mask.npy"
    np.save(mask_path, mask)

    ds = GhostRadarDataset(train_dir, walkable_mask_path=mask_path, stride=4)
    assert len(ds) > 0
    sample = ds[0]
    assert sample["hist"].shape == (T_HIST, 10, 15)
    assert sample["fut"].shape == (T_FUT + 1, 10, 4)
    assert sample["fut_alive"].shape == (T_FUT + 1, 10)
    assert sample["obs_mask"].shape == (T_HIST, 10)
    assert sample["cond"].shape == (T_HIST, 16)

    loader = make_dataloader(ds, batch_size=2, shuffle=False, device="cpu")
    assert loader.num_workers == 0
    assert loader.pin_memory is False
    batch = next(iter(loader))
    assert batch["hist"].shape == (2, T_HIST, 10, 15)

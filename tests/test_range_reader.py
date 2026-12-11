"""Phase 0 verification tests for docs/schema_verified.json."""

from __future__ import annotations

import json
from pathlib import Path

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "docs" / "schema_verified.json"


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
    field_names = {f["name"] for f in dtype_info["fields"]}
    assert {"pos_x", "pos_y", "pos_z", "player_alive"}.issubset(field_names)

    px_info = data["dust2_radar_projection"]["pixel_coords_valid"]
    assert px_info["within_0_1024"] is True
    assert 0.0 <= px_info["px_min"] <= px_info["px_max"] <= 1024.0
    assert 0.0 <= px_info["py_min"] <= px_info["py_max"] <= 1024.0

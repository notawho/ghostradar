"""Phase 0 schema inspection script for ArnieRamesh/CounterStrike-Dataset.

Fetches ONLY:
1. releases/tiny/train.parquet
2. One indexes/members/map=de_dust2/match=<match_id>/members.parquet
3. One .states.npy and one .metadata.json via HTTP Range: byte-offset reads
   (zero video/audio downloads).

Writes the discovered schema, NumPy dtype fields, coordinate min/max, and
Dust II radar projection verification to docs/schema_verified.json.
"""

from __future__ import annotations

import io
import json
import os
import tarfile
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl
import pyarrow.parquet as pq

HF_BASE_URL = "https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset/resolve/main"
TRAIN_PARQUET_PATH = "releases/tiny/train.parquet"

# SPEC.md Dust II Calibration (1024 x 1024)
DUST2_POS_X = -2476.0
DUST2_POS_Y = 3239.0
DUST2_SCALE = 4.4

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = REPO_ROOT / "docs" / "schema_verified.json"


def _make_headers() -> dict[str, str]:
    headers: dict[str, str] = {}
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    return headers


def _fetch_bytes(client: httpx.Client, rel_path: str) -> bytes:
    url = f"{HF_BASE_URL}/{rel_path.lstrip('/')}"
    resp = client.get(url)
    if resp.status_code != 200:
        raise RuntimeError(f"Failed to fetch {url}: HTTP {resp.status_code} - {resp.text[:300]}")
    return resp.content


def _fetch_range(client: httpx.Client, rel_path: str, start: int, end: int) -> tuple[bytes, int]:
    if start < 0 or end < start:
        raise ValueError(f"Invalid byte range [{start}, {end}] for {rel_path}")
    url = f"{HF_BASE_URL}/{rel_path.lstrip('/')}"
    headers = {"Range": f"bytes={start}-{end}"}
    resp = client.get(url, headers=headers)
    if resp.status_code != 206:
        raise RuntimeError(
            f"Expected HTTP 206 Partial Content for {url} (bytes={start}-{end}), "
            f"got HTTP {resp.status_code}: {resp.text[:300]}"
        )
    expected_len = end - start + 1
    if len(resp.content) != expected_len:
        raise RuntimeError(
            f"Range response length mismatch for {url}: expected {expected_len}, "
            f"got {len(resp.content)}"
        )
    return resp.content, resp.status_code


def _read_parquet_bytes(data: bytes) -> pl.DataFrame:
    table = pq.read_table(io.BytesIO(data))
    return pl.from_arrow(table)


def _find_column(columns: list[str], candidates: list[str], label: str) -> str:
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for col in columns:
        col_l = col.lower()
        for cand in candidates:
            if cand.lower() in col_l:
                return col
    raise KeyError(f"Could not find {label} column in {columns}")


def _unwrap_payload(raw: bytes, kind: str) -> tuple[bytes, str]:
    """Handle either direct payload or 512-byte tar header + payload."""
    if kind == "npy":
        if raw[:6] == b"\x93NUMPY":
            return raw, "direct"
        if len(raw) > 512 and raw[512:518] == b"\x93NUMPY":
            return raw[512:], "tar_header_512"
        # Try tarfile parsing if header is present
        try:
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tf:
                members = [m for m in tf.getmembers() if m.isfile()]
                if members:
                    extracted = tf.extractfile(members[0])
                    if extracted is not None:
                        return extracted.read(), "tarfile"
        except tarfile.TarError:
            pass
        raise ValueError(f"Unrecognized .npy payload header: {raw[:16]!r}")

    if kind == "json":
        stripped = raw.lstrip()
        if stripped.startswith((b"{", b"[")):
            return raw, "direct"
        if len(raw) > 512:
            after_tar = raw[512:].lstrip()
            if after_tar.startswith((b"{", b"[")):
                return raw[512:], "tar_header_512"
        try:
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tf:
                members = [m for m in tf.getmembers() if m.isfile()]
                if members:
                    extracted = tf.extractfile(members[0])
                    if extracted is not None:
                        return extracted.read(), "tarfile"
        except tarfile.TarError:
            pass
        raise ValueError(f"Unrecognized .json payload header: {raw[:16]!r}")

    raise ValueError(f"Unknown kind: {kind}")


def _extract_dtype_info(dt: np.dtype[Any]) -> dict[str, Any]:
    if dt.fields is None:
        return {"kind": "plain", "dtype": str(dt)}
    fields = []
    for name in dt.names or ():
        sub_dt, offset = dt.fields[name][:2]
        fields.append(
            {
                "name": name,
                "dtype": str(sub_dt),
                "shape": list(sub_dt.shape),
                "base_dtype": str(sub_dt.base),
                "offset": int(offset),
            }
        )
    return {"kind": "structured", "itemsize": int(dt.itemsize), "fields": fields}


def _compute_field_stats(arr: np.ndarray) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    if arr.dtype.names is None:
        if np.issubdtype(arr.dtype, np.number):
            stats["value"] = {
                "min": float(np.nanmin(arr)),
                "max": float(np.nanmax(arr)),
            }
        return stats

    for name in arr.dtype.names:
        col = arr[name]
        if np.issubdtype(col.dtype, np.number) or np.issubdtype(col.dtype, np.bool_):
            stats[name] = {
                "dtype": str(col.dtype),
                "shape_per_row": list(col.shape[1:]),
                "min": float(np.nanmin(col)),
                "max": float(np.nanmax(col)),
            }
        else:
            stats[name] = {
                "dtype": str(col.dtype),
                "shape_per_row": list(col.shape[1:]),
            }
    return stats


def _find_coord_fields(arr: np.ndarray) -> tuple[str, str, str, str | None]:
    names = list(arr.dtype.names or ())
    lower_map = {n.lower(): n for n in names}

    x_field = next(
        (lower_map[c] for c in ("pos_x", "x", "player_x", "world_x") if c in lower_map),
        None,
    )
    y_field = next(
        (lower_map[c] for c in ("pos_y", "y", "player_y", "world_y") if c in lower_map),
        None,
    )
    z_field = next(
        (lower_map[c] for c in ("pos_z", "z", "player_z", "world_z") if c in lower_map),
        None,
    )
    alive_field = next(
        (lower_map[c] for c in ("player_alive", "is_alive", "alive") if c in lower_map),
        None,
    )
    if not x_field or not y_field or not z_field:
        raise KeyError(f"Could not locate x/y/z coordinate fields in {names}")
    return x_field, y_field, z_field, alive_field


def main() -> None:
    headers = _make_headers()
    with httpx.Client(follow_redirects=True, timeout=60.0, headers=headers) as client:
        print(f"Fetching {TRAIN_PARQUET_PATH}...")
        train_bytes = _fetch_bytes(client, TRAIN_PARQUET_PATH)
        train_df = _read_parquet_bytes(train_bytes)

        train_schema = {name: str(dtype) for name, dtype in train_df.schema.items()}
        print(f"train.parquet: {train_df.height} rows, columns={list(train_schema.keys())}")

        match_col = _find_column(train_df.columns, ["match_id", "match"], "match_id")

        map_col: str | None = None
        try:
            map_col = _find_column(train_df.columns, ["map", "map_name"], "map")
        except KeyError:
            pass

        if map_col is not None:
            dust2_rows = train_df.filter(pl.col(map_col) == "de_dust2")
            if dust2_rows.height == 0:
                raise RuntimeError(
                    f"No de_dust2 rows found in {TRAIN_PARQUET_PATH}. "
                    f"Available maps: {train_df[map_col].unique().to_list()}"
                )
            candidate_matches = [str(m) for m in dust2_rows[match_col].to_list()]
        else:
            candidate_matches = [str(m) for m in train_df[match_col].to_list()]

        selected_match_id: str | None = None
        members_rel_path: str | None = None
        members_bytes: bytes | None = None
        for mid in candidate_matches:
            rel = f"indexes/members/map=de_dust2/match={mid}/members.parquet"
            url = f"{HF_BASE_URL}/{rel}"
            resp = client.get(url)
            if resp.status_code == 200:
                selected_match_id = mid
                members_rel_path = rel
                members_bytes = resp.content
                break

        if selected_match_id is None or members_rel_path is None or members_bytes is None:
            raise RuntimeError(
                f"None of the candidate matches {candidate_matches} in {TRAIN_PARQUET_PATH} "
                f"had an index at indexes/members/map=de_dust2/match=<match_id>/members.parquet"
            )

        print(f"Selected match_id={selected_match_id}; fetched {members_rel_path}")
        members_df = _read_parquet_bytes(members_bytes)
        members_schema = {name: str(dtype) for name, dtype in members_df.schema.items()}
        print(f"members.parquet: {members_df.height} rows, columns={list(members_schema.keys())}")

        member_col = _find_column(
            members_df.columns,
            ["member_name", "member", "member_path", "filename", "name", "key"],
            "member name",
        )
        shard_col = _find_column(
            members_df.columns,
            ["shard_path", "shard", "tar_path", "archive_path", "path", "url"],
            "shard path",
        )
        offset_col = _find_column(
            members_df.columns,
            ["byte_offset", "offset", "member_offset", "data_offset"],
            "byte offset",
        )
        length_col = _find_column(
            members_df.columns,
            ["byte_length", "length", "size", "member_size", "nbytes"],
            "byte length",
        )

        key_col = _find_column(
            members_df.columns,
            ["sample_key", "clip_key", "key"],
            "sample key",
        )

        unique_members = sorted(
            str(m) for m in members_df[member_col].unique().to_list() if m is not None
        )

        states_df = members_df.filter(
            (pl.col(member_col).cast(pl.Utf8) == "states.npy") & pl.col(key_col).is_not_null()
        )
        meta_df = members_df.filter(
            (pl.col(member_col).cast(pl.Utf8) == "metadata.json") & pl.col(key_col).is_not_null()
        )
        if states_df.height == 0 or meta_df.height == 0:
            raise RuntimeError(
                f"Missing states.npy ({states_df.height}) or metadata.json ({meta_df.height}) "
                f"in {members_rel_path}"
            )

        # Pair by sample_key
        meta_by_key: dict[str, dict[str, Any]] = {
            str(row[key_col]): row for row in meta_df.iter_rows(named=True)
        }

        states_row: dict[str, Any] | None = None
        meta_row: dict[str, Any] | None = None
        for row in states_df.iter_rows(named=True):
            s_key = str(row[key_col])
            if s_key in meta_by_key:
                states_row = row
                meta_row = meta_by_key[s_key]
                break

        if states_row is None or meta_row is None:
            raise RuntimeError("Could not find matching states.npy and metadata.json pair")

        s_shard = str(states_row[shard_col])
        s_off = int(states_row[offset_col])
        s_len = int(states_row[length_col])

        m_shard = str(meta_row[shard_col])
        m_off = int(meta_row[offset_col])
        m_len = int(meta_row[length_col])

        # Execute ONE coalesced HTTP Range request if same shard and adjacent/small gap
        s_end = s_off + s_len - 1
        m_end = m_off + m_len - 1
        total_span_start = min(s_off, m_off)
        total_span_end = max(s_end, m_end)
        gap = max(s_off, m_off) - (min(s_end, m_end) + 1)

        if s_shard == m_shard and gap <= 65536:
            print(
                f"Executing ONE coalesced HTTP Range request on {s_shard}: "
                f"bytes={total_span_start}-{total_span_end} ({total_span_end - total_span_start + 1} B)"
            )
            combined_bytes, http_status = _fetch_range(
                client, s_shard, total_span_start, total_span_end
            )
            raw_states = combined_bytes[s_off - total_span_start : s_end - total_span_start + 1]
            raw_meta = combined_bytes[m_off - total_span_start : m_end - total_span_start + 1]
            range_info: dict[str, Any] = {
                "mode": "single_coalesced_range",
                "http_status": http_status,
                "shard": s_shard,
                "range_header": f"bytes={total_span_start}-{total_span_end}",
                "total_bytes_fetched": len(combined_bytes),
                "gap_bytes": gap,
                "sample_key": str(states_row[key_col]),
                "states_member": str(states_row[member_col]),
                "metadata_member": str(meta_row[member_col]),
            }
        else:
            print("Fetching states.npy and metadata.json via separate minimal Range requests...")
            raw_states, s_status = _fetch_range(client, s_shard, s_off, s_end)
            raw_meta, m_status = _fetch_range(client, m_shard, m_off, m_end)
            range_info = {
                "mode": "separate_ranges",
                "http_status": s_status if s_status == m_status else [s_status, m_status],
                "sample_key": str(states_row[key_col]),
                "states_shard": s_shard,
                "states_range_header": f"bytes={s_off}-{s_end}",
                "metadata_shard": m_shard,
                "metadata_range_header": f"bytes={m_off}-{m_end}",
                "total_bytes_fetched": len(raw_states) + len(raw_meta),
                "states_member": str(states_row[member_col]),
                "metadata_member": str(meta_row[member_col]),
            }

    states_payload, states_unwrap = _unwrap_payload(raw_states, "npy")
    meta_payload, meta_unwrap = _unwrap_payload(raw_meta, "json")

    states_arr = np.load(io.BytesIO(states_payload), allow_pickle=False)
    metadata_obj = json.loads(meta_payload.decode("utf-8"))

    print(f"Loaded .states.npy: shape={states_arr.shape}, dtype={states_arr.dtype}")

    x_field, y_field, z_field, alive_field = _find_coord_fields(states_arr)
    wx = states_arr[x_field].astype(np.float64)
    wy = states_arr[y_field].astype(np.float64)
    wz = states_arr[z_field].astype(np.float64)

    if alive_field is not None:
        valid_mask = states_arr[alive_field].astype(bool)
    else:
        valid_mask = (wx != 0.0) | (wy != 0.0) | (wz != 0.0)

    if not np.any(valid_mask):
        raise RuntimeError("No valid/alive player positions found in .states.npy")

    vx = wx[valid_mask]
    vy = wy[valid_mask]
    vz = wz[valid_mask]

    px = (vx - DUST2_POS_X) / DUST2_SCALE
    py = (DUST2_POS_Y - vy) / DUST2_SCALE
    nx = (px / 512.0) - 1.0
    ny = (py / 512.0) - 1.0
    nz = np.clip(vz / 512.0, -1.0, 1.0)

    px_min, px_max = float(np.min(px)), float(np.max(px))
    py_min, py_max = float(np.min(py)), float(np.max(py))

    if not (0.0 <= px_min <= px_max <= 1024.0 and 0.0 <= py_min <= py_max <= 1024.0):
        raise RuntimeError(
            f"Dust II radar projection out of [0, 1024] bounds: "
            f"px=[{px_min:.2f}, {px_max:.2f}], py=[{py_min:.2f}, {py_max:.2f}]"
        )

    report = {
        "dataset": "ArnieRamesh/CounterStrike-Dataset",
        "train_parquet": {
            "path": TRAIN_PARQUET_PATH,
            "num_rows": int(train_df.height),
            "columns": train_schema,
            "map_column": map_col,
            "match_id_column": match_col,
            "selected_map": "de_dust2",
            "selected_match_id": selected_match_id,
        },
        "members_parquet": {
            "path": members_rel_path,
            "num_rows": int(members_df.height),
            "columns": members_schema,
            "discovered_roles": {
                "sample_key_column": key_col,
                "member_column": member_col,
                "shard_column": shard_col,
                "offset_column": offset_col,
                "length_column": length_col,
            },
            "unique_members": unique_members,
        },
        "range_fetch": {
            **range_info,
            "states_unwrap_mode": states_unwrap,
            "metadata_unwrap_mode": meta_unwrap,
        },
        "states_npy": {
            "shape": list(states_arr.shape),
            "dtype": _extract_dtype_info(states_arr.dtype),
            "field_stats": _compute_field_stats(states_arr),
        },
        "metadata_json": {
            "keys": sorted(metadata_obj.keys()) if isinstance(metadata_obj, dict) else [],
            "sample": metadata_obj,
        },
        "dust2_radar_projection": {
            "calibration": {
                "POS_X": DUST2_POS_X,
                "POS_Y": DUST2_POS_Y,
                "SCALE": DUST2_SCALE,
            },
            "coord_fields": {
                "x": x_field,
                "y": y_field,
                "z": z_field,
                "alive_filter": alive_field,
            },
            "valid_frames": int(np.sum(valid_mask)),
            "total_frames": int(wx.size),
            "world_coords_valid": {
                "x_min": float(np.min(vx)),
                "x_max": float(np.max(vx)),
                "y_min": float(np.min(vy)),
                "y_max": float(np.max(vy)),
                "z_min": float(np.min(vz)),
                "z_max": float(np.max(vz)),
            },
            "pixel_coords_valid": {
                "px_min": px_min,
                "px_max": px_max,
                "py_min": py_min,
                "py_max": py_max,
                "within_0_1024": True,
            },
            "normalized_coords_valid": {
                "nx_min": float(np.min(nx)),
                "nx_max": float(np.max(nx)),
                "ny_min": float(np.min(ny)),
                "ny_max": float(np.max(ny)),
                "nz_min": float(np.min(nz)),
                "nz_max": float(np.max(nz)),
            },
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote verified schema to {OUTPUT_PATH}")
    print(
        f"Dust II projection OK: px=[{px_min:.2f}, {px_max:.2f}], "
        f"py=[{py_min:.2f}, {py_max:.2f}] inside [0, 1024]"
    )


if __name__ == "__main__":
    main()

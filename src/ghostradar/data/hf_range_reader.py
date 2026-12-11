"""HTTP Range byte-offset reader for ArnieRamesh/CounterStrike-Dataset."""

from __future__ import annotations

import asyncio
import io
import json
import os
import random
import re
import tarfile
import time
from dataclasses import dataclass
from typing import Any, Self

import httpx
import numpy as np
import polars as pl
import pyarrow.parquet as pq

from ghostradar.config import (
    ALLOWED_MEMBERS,
    DEFAULT_MAP,
    HF_BASE_URL,
    SHARDS_PARQUET_PATH,
)

_SAMPLE_KEY_RE = re.compile(r"^match_(?P<match_id>.+)__r(?P<round_idx>\d+)_p(?P<pov_idx>\d+)$")
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_COALESCE_MAX_GAP_BYTES = 65_536


@dataclass(frozen=True)
class MemberSlice:
    """Byte-range pointer to a single member inside a WebDataset .tar shard."""

    sample_key: str
    member: str
    shard_path: str
    byte_offset: int
    byte_length: int


@dataclass(frozen=True)
class RoundClipRefs:
    """Paired states.npy and metadata.json slices for one player POV in one round."""

    sample_key: str
    match_id: str
    round_idx: int
    pov_idx: int
    states: MemberSlice
    metadata: MemberSlice


@dataclass
class FetchStats:
    """Cumulative HTTP fetch counters for verifying zero-video/audio compliance."""

    parquet_requests: int = 0
    parquet_bytes: int = 0
    range_requests: int = 0
    range_bytes: int = 0
    clips_fetched: int = 0


def parse_sample_key(sample_key: str) -> tuple[str, int, int]:
    """Parse sample_key of form 'match_{match_id}__r{round_idx}_p{pov_idx}'."""
    match = _SAMPLE_KEY_RE.match(sample_key)
    if match is None:
        raise ValueError(f"Invalid sample_key format: {sample_key!r}")
    return (
        match.group("match_id"),
        int(match.group("round_idx")),
        int(match.group("pov_idx")),
    )


def _validate_member(member: str) -> None:
    if member not in ALLOWED_MEMBERS:
        raise ValueError(
            f"Disallowed dataset member {member!r}. Only {sorted(ALLOWED_MEMBERS)} are permitted."
        )


def _unwrap_payload(raw: bytes, kind: str) -> bytes:
    """Unwrap either a direct member payload or a 512-byte tar header + payload."""
    if kind == "npy":
        if raw[:6] == b"\x93NUMPY":
            return raw
        if len(raw) > 512 and raw[512:518] == b"\x93NUMPY":
            return raw[512:]
        try:
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tf:
                members = [m for m in tf.getmembers() if m.isfile()]
                if members:
                    extracted = tf.extractfile(members[0])
                    if extracted is not None:
                        return extracted.read()
        except tarfile.TarError:
            pass
        raise ValueError(f"Unrecognized .npy payload header: {raw[:16]!r}")

    if kind == "json":
        stripped = raw.lstrip()
        if stripped.startswith((b"{", b"[")):
            return raw
        if len(raw) > 512 and raw[512:].lstrip().startswith((b"{", b"[")):
            return raw[512:]
        try:
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tf:
                members = [m for m in tf.getmembers() if m.isfile()]
                if members:
                    extracted = tf.extractfile(members[0])
                    if extracted is not None:
                        return extracted.read()
        except tarfile.TarError:
            pass
        raise ValueError(f"Unrecognized .json payload header: {raw[:16]!r}")

    raise ValueError(f"Unknown payload kind: {kind!r}")


def _decode_clip_bytes(
    raw_states: bytes, raw_meta: bytes
) -> tuple[np.ndarray, dict[str, Any]]:
    states_payload = _unwrap_payload(raw_states, "npy")
    meta_payload = _unwrap_payload(raw_meta, "json")
    states_arr = np.load(io.BytesIO(states_payload), allow_pickle=False)
    metadata_obj = json.loads(meta_payload.decode("utf-8"))
    if not isinstance(metadata_obj, dict):
        raise TypeError("Decoded metadata.json is not a JSON object")
    return states_arr, metadata_obj


def _read_parquet_bytes(data: bytes) -> pl.DataFrame:
    table = pq.read_table(io.BytesIO(data))
    return pl.from_arrow(table)


class HFRangeReader:
    """Zero-video byte-range reader for ArnieRamesh/CounterStrike-Dataset."""

    def __init__(
        self,
        base_url: str = HF_BASE_URL,
        headers: dict[str, str] | None = None,
        timeout: float = 60.0,
        max_retries: int = 6,
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        merged_headers = dict(headers or {})
        hf_token = os.environ.get("HF_TOKEN")
        if hf_token and "Authorization" not in merged_headers:
            merged_headers["Authorization"] = f"Bearer {hf_token}"
        self.headers = merged_headers
        self.timeout = timeout
        self.max_retries = max_retries
        self.transport = transport
        self.async_transport = async_transport
        self.stats = FetchStats()
        self._shards_df: pl.DataFrame | None = None
        self._sync_client: httpx.Client | None = None

    def close(self) -> None:
        if self._sync_client is not None:
            self._sync_client.close()
            self._sync_client = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _get_sync_client(self) -> httpx.Client:
        if self._sync_client is None:
            self._sync_client = httpx.Client(
                follow_redirects=True,
                timeout=self.timeout,
                headers=self.headers,
                transport=self.transport,
            )
        return self._sync_client

    def _url(self, rel_path: str) -> str:
        return f"{self.base_url}/{rel_path.lstrip('/')}"

    def _fetch_full_sync(self, rel_path: str) -> bytes:
        url = self._url(rel_path)
        client = self._get_sync_client()
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = client.get(url)
                if resp.status_code == 200:
                    self.stats.parquet_requests += 1
                    self.stats.parquet_bytes += len(resp.content)
                    return resp.content
                if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    time.sleep(min(2.0**attempt, 16.0))
                    continue
                raise RuntimeError(
                    f"Failed to fetch {url}: HTTP {resp.status_code} - {resp.text[:300]}"
                )
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0**attempt, 16.0))
                    continue
                raise RuntimeError(f"HTTP error fetching {url}: {exc}") from exc
        raise RuntimeError(f"Failed to fetch {url}: {last_exc}")

    def fetch_shards_index(self) -> pl.DataFrame:
        """Fetch and cache indexes/shards.parquet."""
        if self._shards_df is None:
            raw = self._fetch_full_sync(SHARDS_PARQUET_PATH)
            self._shards_df = _read_parquet_bytes(raw)
        return self._shards_df

    def fetch_release_matches(
        self,
        release: str,
        split: str,
        map_name: str = DEFAULT_MAP,
    ) -> list[str]:
        """Return sorted match_ids in releases/{release}/{split}.parquet matching map_name."""
        rel_path = f"releases/{release}/{split}.parquet"
        release_df = _read_parquet_bytes(self._fetch_full_sync(rel_path))
        if "match_id" not in release_df.columns:
            raise KeyError(f"Missing 'match_id' column in {rel_path}: {release_df.columns}")

        match_ids = [str(m) for m in release_df["match_id"].to_list() if m is not None]
        if "map" in release_df.columns:
            filtered = release_df.filter(pl.col("map") == map_name)
            return sorted({str(m) for m in filtered["match_id"].to_list() if m is not None})

        shards_df = self.fetch_shards_index()
        if "map" not in shards_df.columns or "match_id" not in shards_df.columns:
            raise KeyError(
                f"Expected 'map' and 'match_id' columns in {SHARDS_PARQUET_PATH}: "
                f"{shards_df.columns}"
            )
        map_matches = {
            str(m)
            for m in shards_df.filter(pl.col("map") == map_name)["match_id"].to_list()
            if m is not None
        }
        return sorted({mid for mid in match_ids if mid in map_matches})

    def fetch_members_index(
        self,
        match_id: str,
        map_name: str = DEFAULT_MAP,
    ) -> list[RoundClipRefs]:
        """Fetch members.parquet for one match and pair states.npy + metadata.json clips."""
        rel_path = f"indexes/members/map={map_name}/match={match_id}/members.parquet"
        df = _read_parquet_bytes(self._fetch_full_sync(rel_path))

        required_cols = {"sample_key", "member", "shard_path", "byte_offset", "byte_length"}
        missing = required_cols - set(df.columns)
        if missing:
            raise KeyError(f"Missing columns {sorted(missing)} in {rel_path}: {df.columns}")

        filtered = df.filter(
            pl.col("member").cast(pl.Utf8).is_in(sorted(ALLOWED_MEMBERS))
            & pl.col("sample_key").is_not_null()
        )
        states_by_key: dict[str, MemberSlice] = {}
        meta_by_key: dict[str, MemberSlice] = {}

        for row in filtered.iter_rows(named=True):
            member = str(row["member"])
            _validate_member(member)
            s_key = str(row["sample_key"])
            slc = MemberSlice(
                sample_key=s_key,
                member=member,
                shard_path=str(row["shard_path"]),
                byte_offset=int(row["byte_offset"]),
                byte_length=int(row["byte_length"]),
            )
            if member == "states.npy":
                states_by_key[s_key] = slc
            elif member == "metadata.json":
                meta_by_key[s_key] = slc

        clips: list[RoundClipRefs] = []
        for s_key in sorted(states_by_key.keys() & meta_by_key.keys()):
            parsed_mid, round_idx, pov_idx = parse_sample_key(s_key)
            clips.append(
                RoundClipRefs(
                    sample_key=s_key,
                    match_id=parsed_mid,
                    round_idx=round_idx,
                    pov_idx=pov_idx,
                    states=states_by_key[s_key],
                    metadata=meta_by_key[s_key],
                )
            )
        return clips

    @staticmethod
    def group_by_round(clips: list[RoundClipRefs]) -> dict[int, list[RoundClipRefs]]:
        """Group RoundClipRefs by round_idx, sorted by pov_idx."""
        grouped: dict[int, list[RoundClipRefs]] = {}
        for clip in clips:
            grouped.setdefault(clip.round_idx, []).append(clip)
        for r_clips in grouped.values():
            r_clips.sort(key=lambda c: c.pov_idx)
        return dict(sorted(grouped.items()))

    def fetch_range_bytes(
        self,
        shard_path: str,
        byte_offset: int,
        byte_length: int,
    ) -> bytes:
        """Fetch an exact byte slice via HTTP 206 Range request."""
        if byte_offset < 0 or byte_length <= 0:
            raise ValueError(
                f"Invalid byte range offset={byte_offset}, length={byte_length} for {shard_path}"
            )
        end = byte_offset + byte_length - 1
        url = self._url(shard_path)
        headers = {"Range": f"bytes={byte_offset}-{end}"}
        client = self._get_sync_client()

        for attempt in range(self.max_retries + 1):
            try:
                resp = client.get(url, headers=headers)
                if resp.status_code == 206:
                    if len(resp.content) != byte_length:
                        raise RuntimeError(
                            f"Range length mismatch for {url} (bytes={byte_offset}-{end}): "
                            f"expected {byte_length}, got {len(resp.content)}"
                        )
                    self.stats.range_requests += 1
                    self.stats.range_bytes += len(resp.content)
                    return resp.content
                if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    time.sleep(min(2.0**attempt, 16.0))
                    continue
                raise RuntimeError(
                    f"Expected HTTP 206 Partial Content for {url} (bytes={byte_offset}-{end}), "
                    f"got HTTP {resp.status_code}"
                )
            except httpx.HTTPError as exc:
                if attempt < self.max_retries:
                    time.sleep(min(2.0**attempt, 16.0))
                    continue
                raise RuntimeError(f"HTTP Range error for {url}: {exc}") from exc
        raise RuntimeError(f"Exhausted retries for {url} bytes={byte_offset}-{end}")

    def fetch_clip(self, clip: RoundClipRefs) -> tuple[np.ndarray, dict[str, Any]]:
        """Fetch and decode one POV's (states.npy, metadata.json) synchronously."""
        _validate_member(clip.states.member)
        _validate_member(clip.metadata.member)

        s_off, s_len = clip.states.byte_offset, clip.states.byte_length
        m_off, m_len = clip.metadata.byte_offset, clip.metadata.byte_length
        s_end = s_off + s_len - 1
        m_end = m_off + m_len - 1
        gap = max(s_off, m_off) - (min(s_end, m_end) + 1)

        if clip.states.shard_path == clip.metadata.shard_path and 0 <= gap <= _COALESCE_MAX_GAP_BYTES:
            span_start = min(s_off, m_off)
            span_end = max(s_end, m_end)
            combined = self.fetch_range_bytes(
                clip.states.shard_path, span_start, span_end - span_start + 1
            )
            raw_states = combined[s_off - span_start : s_end - span_start + 1]
            raw_meta = combined[m_off - span_start : m_end - span_start + 1]
        else:
            raw_states = self.fetch_range_bytes(clip.states.shard_path, s_off, s_len)
            raw_meta = self.fetch_range_bytes(clip.metadata.shard_path, m_off, m_len)

        self.stats.clips_fetched += 1
        return _decode_clip_bytes(raw_states, raw_meta)

    async def _fetch_range_bytes_async(
        self,
        client: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        shard_path: str,
        byte_offset: int,
        byte_length: int,
    ) -> bytes:
        if byte_offset < 0 or byte_length <= 0:
            raise ValueError(
                f"Invalid byte range offset={byte_offset}, length={byte_length} for {shard_path}"
            )
        end = byte_offset + byte_length - 1
        url = self._url(shard_path)
        headers = {"Range": f"bytes={byte_offset}-{end}"}

        async with sem:
            for attempt in range(self.max_retries + 1):
                try:
                    resp = await client.get(url, headers=headers)
                    if resp.status_code == 206:
                        if len(resp.content) != byte_length:
                            raise RuntimeError(
                                f"Range length mismatch for {url} (bytes={byte_offset}-{end}): "
                                f"expected {byte_length}, got {len(resp.content)}"
                            )
                        self.stats.range_requests += 1
                        self.stats.range_bytes += len(resp.content)
                        return resp.content
                    if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                        delay = min(2.0 ** (attempt + 1), 30.0)
                        retry_after = resp.headers.get("Retry-After")
                        if retry_after is not None:
                            try:
                                delay = max(delay, float(retry_after))
                            except ValueError:
                                pass
                        await asyncio.sleep(delay + random.uniform(0.0, 0.5))
                        continue
                    raise RuntimeError(
                        f"Expected HTTP 206 Partial Content for {url} "
                        f"(bytes={byte_offset}-{end}), got HTTP {resp.status_code}"
                    )
                except httpx.HTTPError as exc:
                    if attempt < self.max_retries:
                        await asyncio.sleep(min(2.0**attempt, 16.0))
                        continue
                    raise RuntimeError(f"HTTP Range error for {url}: {exc}") from exc
        raise RuntimeError(f"Exhausted retries for {url} bytes={byte_offset}-{end}")

    async def _fetch_clip_async(
        self,
        client: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        clip: RoundClipRefs,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        _validate_member(clip.states.member)
        _validate_member(clip.metadata.member)

        s_off, s_len = clip.states.byte_offset, clip.states.byte_length
        m_off, m_len = clip.metadata.byte_offset, clip.metadata.byte_length
        s_end = s_off + s_len - 1
        m_end = m_off + m_len - 1
        gap = max(s_off, m_off) - (min(s_end, m_end) + 1)

        if clip.states.shard_path == clip.metadata.shard_path and 0 <= gap <= _COALESCE_MAX_GAP_BYTES:
            span_start = min(s_off, m_off)
            span_end = max(s_end, m_end)
            combined = await self._fetch_range_bytes_async(
                client, sem, clip.states.shard_path, span_start, span_end - span_start + 1
            )
            raw_states = combined[s_off - span_start : s_end - span_start + 1]
            raw_meta = combined[m_off - span_start : m_end - span_start + 1]
        else:
            raw_states, raw_meta = await asyncio.gather(
                self._fetch_range_bytes_async(client, sem, clip.states.shard_path, s_off, s_len),
                self._fetch_range_bytes_async(client, sem, clip.metadata.shard_path, m_off, m_len),
            )

        self.stats.clips_fetched += 1
        return _decode_clip_bytes(raw_states, raw_meta)

    async def fetch_round_clips_async(
        self,
        clips: list[RoundClipRefs],
        concurrency: int = 16,
        client: httpx.AsyncClient | None = None,
        sem: asyncio.Semaphore | None = None,
    ) -> list[tuple[np.ndarray, dict[str, Any]]]:
        """Fetch all clips in a round concurrently using a shared AsyncClient."""
        active_sem = sem if sem is not None else asyncio.Semaphore(max(1, concurrency))
        if client is not None:
            tasks = [self._fetch_clip_async(client, active_sem, clip) for clip in clips]
            return list(await asyncio.gather(*tasks))

        async with httpx.AsyncClient(
            follow_redirects=True,
            timeout=self.timeout,
            headers=self.headers,
            transport=self.async_transport,
        ) as owned_client:
            tasks = [self._fetch_clip_async(owned_client, active_sem, clip) for clip in clips]
            return list(await asyncio.gather(*tasks))

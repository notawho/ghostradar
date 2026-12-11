"""Zero-video byte-offset downloader and 4 Hz round assembler for GhostRadar."""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path

import httpx
import numpy as np

from ghostradar.config import DEFAULT_MAP
from ghostradar.data.hf_range_reader import HFRangeReader, RoundClipRefs
from ghostradar.data.round_assembler import (
    IncompleteRoundError,
    assemble_round,
    build_walkable_mask,
    save_round_npz,
)

SPLITS: tuple[str, ...] = ("train", "val", "test")


async def _fetch_split_rounds(
    reader: HFRangeReader,
    split: str,
    match_ids: list[str],
    map_name: str,
    split_dir: Path,
    concurrency: int,
    force: bool,
) -> dict[str, int]:
    split_dir.mkdir(parents=True, exist_ok=True)
    counts = {
        "matches": len(match_ids),
        "rounds_total": 0,
        "assembled": 0,
        "skipped_existing": 0,
        "skipped_incomplete": 0,
        "bytes_written": 0,
    }

    shared_sem = asyncio.Semaphore(max(1, concurrency))

    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=reader.timeout,
        headers=reader.headers,
        transport=reader.async_transport,
    ) as client:
        for m_idx, match_id in enumerate(match_ids, start=1):
            clips = reader.fetch_members_index(match_id=match_id, map_name=map_name)
            rounds = reader.group_by_round(clips)
            counts["rounds_total"] += len(rounds)

            pending_rounds: list[tuple[int, list[RoundClipRefs], Path]] = []
            for round_idx, r_clips in rounds.items():
                out_path = split_dir / f"{match_id}_r{round_idx:03d}.npz"
                if out_path.exists() and not force:
                    counts["skipped_existing"] += 1
                    counts["bytes_written"] += out_path.stat().st_size
                    continue
                if len(r_clips) != 10:
                    counts["skipped_incomplete"] += 1
                    continue
                pending_rounds.append((round_idx, r_clips, out_path))

            async def _process_one_round(
                r_idx: int,
                r_clips: list[RoundClipRefs],
                out_p: Path,
                m_id: str = match_id,
            ) -> None:
                try:
                    clip_data = await reader.fetch_round_clips_async(
                        r_clips, concurrency=concurrency, client=client, sem=shared_sem
                    )
                    round_dict = assemble_round(clip_data)
                    nbytes = save_round_npz(round_dict, out_p)
                    counts["assembled"] += 1
                    counts["bytes_written"] += nbytes
                except IncompleteRoundError as exc:
                    counts["skipped_incomplete"] += 1
                    print(f"  [skip {split}] {m_id}_r{r_idx:03d}: {exc}")

            for batch_start in range(0, len(pending_rounds), 4):
                batch = pending_rounds[batch_start : batch_start + 4]
                await asyncio.gather(
                    *(_process_one_round(r_idx, r_clips, out_p) for r_idx, r_clips, out_p in batch)
                )

            print(
                f"[{split}] match {m_idx}/{len(match_ids)} ({match_id}): "
                f"assembled={counts['assembled']}, cached={counts['skipped_existing']}, "
                f"skipped={counts['skipped_incomplete']}, "
                f"range_mb={reader.stats.range_bytes / 1e6:.2f}"
            )

    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch .states.npy + .metadata.json via HF HTTP Range and assemble 4 Hz .npz rounds."
    )
    parser.add_argument(
        "--release",
        choices=("tiny", "0.1k", "1k", "10k"),
        default="tiny",
        help="Dataset release manifest to fetch.",
    )
    parser.add_argument(
        "--map",
        dest="map_name",
        default=DEFAULT_MAP,
        help="CS2 map name to filter from shards.parquet (default: de_dust2).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/de_dust2"),
        help="Output root directory for {train,val,test}/*.npz and walkable_mask.npy.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=16,
        help="Max concurrent HTTP Range requests per round.",
    )
    parser.add_argument(
        "--max-matches",
        type=int,
        default=None,
        help="Optional cap on matches per split (for quick debugging).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-fetch and overwrite already-existing .npz files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.monotonic()

    with HFRangeReader() as reader:
        split_summaries: dict[str, dict[str, int]] = {}
        for split in SPLITS:
            match_ids = reader.fetch_release_matches(
                release=args.release, split=split, map_name=args.map_name
            )
            if args.max_matches is not None:
                match_ids = match_ids[: args.max_matches]
            print(
                f"=== Split {split}: {len(match_ids)} {args.map_name} matches "
                f"(release={args.release}) ==="
            )
            split_dir = args.output_dir / split
            summary = asyncio.run(
                _fetch_split_rounds(
                    reader=reader,
                    split=split,
                    match_ids=match_ids,
                    map_name=args.map_name,
                    split_dir=split_dir,
                    concurrency=args.concurrency,
                    force=args.force,
                )
            )
            split_summaries[split] = summary
            valid_npz = sorted(split_dir.glob("*.npz"))
            if not valid_npz:
                raise RuntimeError(f"Split {split} produced 0 valid .npz rounds in {split_dir}")

        train_npz = sorted((args.output_dir / "train").glob("*.npz"))
        walkable_mask = build_walkable_mask(train_npz)
        mask_path = args.output_dir / "walkable_mask.npy"
        np.save(mask_path, walkable_mask)
        coverage_pct = 100.0 * float(np.mean(walkable_mask > 0))

        elapsed = time.monotonic() - t_start
        total_disk_bytes = sum(
            p.stat().st_size for s in SPLITS for p in (args.output_dir / s).glob("*.npz")
        )
        print("\n=== Fetch Summary ===")
        print(f"Release: {args.release} | Map: {args.map_name} | Elapsed: {elapsed:.1f}s")
        print(
            f"HTTP Parquet: {reader.stats.parquet_requests} reqs "
            f"({reader.stats.parquet_bytes / 1e6:.2f} MB)"
        )
        print(
            f"HTTP Range (.states.npy + .metadata.json ONLY, 0 video/audio bytes): "
            f"{reader.stats.range_requests} reqs ({reader.stats.range_bytes / 1e6:.2f} MB)"
        )
        for split in SPLITS:
            s = split_summaries[split]
            n_files = len(list((args.output_dir / split).glob("*.npz")))
            print(
                f"  {split:5s}: files={n_files}, assembled={s['assembled']}, "
                f"cached={s['skipped_existing']}, skipped={s['skipped_incomplete']}"
            )
        print(f"Total assembled .npz size on disk: {total_disk_bytes / 1e6:.2f} MB")
        print(
            f"Saved {mask_path} shape={walkable_mask.shape} dtype={walkable_mask.dtype} "
            f"(walkable coverage={coverage_pct:.2f}%)"
        )


if __name__ == "__main__":
    main()

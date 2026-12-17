"""Measure what each loader feeds a trainer: throughput, batch diversity, memory.

    uv run python bench.py --mode lance-block --lance-root data/droid_100-lance

Prints one JSON line per run, so runs can be appended to a results file.
"""

from __future__ import annotations

import argparse
import json
import threading
import time

import psutil
import torch

from loaders import MODES, LoaderConfig, make_loader


class _PeakRss:
    """Sample RSS of this process plus its DataLoader workers."""

    def __init__(self, interval_s: float = 0.25):
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(interval_s,), daemon=True)

    def _run(self, interval_s: float) -> None:
        me = psutil.Process()
        while not self._stop.is_set():
            total = me.memory_info().rss
            for child in me.children(recursive=True):
                try:
                    total += child.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            self.peak = max(self.peak, total)
            self._stop.wait(interval_s)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def _episodes_in(batch: dict) -> set[int]:
    episodes = batch["episode_index"]
    if isinstance(episodes, torch.Tensor):
        return set(episodes.flatten().tolist())
    return set(int(e) for e in episodes)


def run(cfg: LoaderConfig, warmup: int, steps: int) -> dict:
    with _PeakRss() as rss:
        loader, _ = make_loader(cfg)
        start = time.perf_counter()
        it = iter(loader)
        for _ in range(warmup):
            next(it)
        first_batch_s = time.perf_counter() - start

        per_batch_episodes, seen, samples = [], set(), 0
        t0 = time.perf_counter()
        for _ in range(steps):
            batch = next(it)
            episodes = _episodes_in(batch)
            per_batch_episodes.append(len(episodes))
            seen |= episodes
            samples += len(batch["episode_index"])
        elapsed = time.perf_counter() - t0
        del it, loader

    return {
        "mode": cfg.mode,
        "repo_id": cfg.repo_id,
        "batch_size": cfg.batch_size,
        "num_workers": cfg.num_workers,
        "block_size": cfg.block_size if cfg.mode == "lance-block" else None,
        "warmup_s": round(first_batch_s, 2),
        "samples_per_s": round(samples / elapsed, 1),
        "mean_episodes_per_batch": round(sum(per_batch_episodes) / len(per_batch_episodes), 2),
        "distinct_episodes_seen": len(seen),
        "peak_rss_gib": round(rss.peak / 2**30, 2),
        "steps": steps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--repo-id", default="lerobot/droid_100")
    parser.add_argument("--lance-root")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--window-blocks", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = LoaderConfig(
        mode=args.mode,
        repo_id=args.repo_id,
        lance_root=args.lance_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        block_size=args.block_size,
        window_blocks=args.window_blocks,
        seed=args.seed,
    )
    print(json.dumps(run(cfg, args.warmup, args.steps)), flush=True)


if __name__ == "__main__":
    main()

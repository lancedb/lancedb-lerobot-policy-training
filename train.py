"""Train a LeRobot ACT policy from any of the three loaders and log the loss.

    uv run python train.py --mode lance-block --lance-root data/droid_100-lance --steps 2000

Writes one JSON line per logged step to ``results/train-<mode>.jsonl`` so the
loss curves of different loaders can be compared on the same seed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.factory import make_policy, make_pre_post_processors

from loaders import MODES, LoaderConfig, make_loader


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--repo-id", default="lerobot/droid_100")
    parser.add_argument("--lance-root")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = _device()
    meta = LeRobotDatasetMetadata(args.repo_id)

    cfg = ACTConfig(
        device=device,
        chunk_size=args.chunk_size,
        n_action_steps=args.chunk_size,
        push_to_hub=False,
    )
    delta_timestamps = resolve_delta_timestamps(cfg, meta)
    policy = make_policy(cfg, ds_meta=meta)
    preprocessor, _ = make_pre_post_processors(cfg, dataset_stats=meta.stats)
    optim_cfg = cfg.get_optimizer_preset()
    optimizer = optim_cfg.build(policy.get_optim_params())

    loader_cfg = LoaderConfig(
        mode=args.mode,
        repo_id=args.repo_id,
        lance_root=args.lance_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        delta_timestamps=delta_timestamps,
    )

    out = Path(args.out) / f"train-{args.mode}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    policy.train()
    step, epoch, start = 0, 0, time.perf_counter()
    with out.open("w") as log:
        while step < args.steps:
            loader_cfg.epoch = epoch
            loader, _ = make_loader(loader_cfg)
            for batch in loader:
                batch = preprocessor(batch)
                loss, _ = policy(batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), optim_cfg.grad_clip_norm)
                optimizer.step()
                optimizer.zero_grad()
                step += 1
                if step % args.log_every == 0:
                    record = {
                        "mode": args.mode,
                        "step": step,
                        "epoch": epoch,
                        "loss": round(loss.item(), 5),
                        "elapsed_s": round(time.perf_counter() - start, 1),
                    }
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                    print(json.dumps(record), flush=True)
                if step >= args.steps:
                    break
            epoch += 1


if __name__ == "__main__":
    main()

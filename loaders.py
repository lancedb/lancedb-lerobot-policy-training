"""The three ways this demo feeds a LeRobot policy.

- ``lerobot-streaming``: upstream ``StreamingLeRobotDataset``. Reads Parquet + MP4
  straight from the Hub and shuffles inside a pool of whole episodes.
- ``lance-global``: ``lerobot_lancedb.LanceDBDataset`` with a plain PyTorch
  ``shuffle=True``. Every row is shuffled individually (1-phase).
- ``lance-block``: the same Lance tables read through LanceDB's
  ``StreamingDataset`` with ``block_size`` set (two-phase shuffled read). Blocks
  of neighbouring frames are shuffled, then rows are shuffled inside a bounded
  window. Neighbouring frames share MP4 byte ranges, so the video reads stay
  mostly contiguous.

In both Lance modes the frame tables live in ``--lance-root`` and the MP4s stay
where they were published (the Hub here), referenced in place.
"""

from __future__ import annotations

from dataclasses import dataclass

import lancedb
import pyarrow as pa
import torch
from lerobot_lancedb import FRAMES_TABLE, LanceDBDataset

MODES = ("lerobot-streaming", "lance-global", "lance-block")


@dataclass
class LoaderConfig:
    mode: str
    repo_id: str
    lance_root: str | None = None
    batch_size: int = 32
    num_workers: int = 8
    seed: int = 0
    epoch: int = 0
    delta_timestamps: dict[str, list[float]] | None = None
    columns: list[str] | None = None
    # Block shuffle knobs. 512 / 8 are the LanceDB defaults the GPT-2 runs validated.
    block_size: int = 512
    window_blocks: int = 8
    num_splits: int | None = None


class _DecodeFrames:
    """StreamingDataset transform: a RecordBatch of frame indices -> LeRobot items.

    Batching the lookup lets ``LanceDBDataset.__getitems__`` merge the byte ranges
    of frames that share an MP4, which is where block shuffle pays off.
    """

    def __init__(self, dataset: LanceDBDataset):
        self.dataset = dataset

    def __call__(self, batch: pa.RecordBatch) -> list[dict]:
        indices = batch.column("index").to_pylist()
        return self.dataset.__getitems__(indices)


def _lance_dataset(cfg: LoaderConfig) -> LanceDBDataset:
    return LanceDBDataset(
        repo_id=cfg.repo_id,
        root=cfg.lance_root,
        delta_timestamps=cfg.delta_timestamps,
        columns=cfg.columns,
    )


def make_loader(cfg: LoaderConfig):
    """Return ``(loader, dataset)`` for the requested mode."""
    if cfg.mode not in MODES:
        raise ValueError(f"mode={cfg.mode!r}; expected one of {MODES}")

    if cfg.mode == "lerobot-streaming":
        from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset

        dataset = StreamingLeRobotDataset(
            cfg.repo_id, delta_timestamps=cfg.delta_timestamps, seed=cfg.seed, shuffle=True
        )
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=cfg.batch_size, num_workers=cfg.num_workers
        )
        return loader, dataset

    dataset = _lance_dataset(cfg)

    if cfg.mode == "lance-global":
        generator = torch.Generator().manual_seed(cfg.seed + cfg.epoch)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=cfg.num_workers,
            multiprocessing_context="spawn" if cfg.num_workers else None,
        )
        return loader, dataset

    from lancedb.streaming import StreamingDataLoader, StreamingDataset

    if cfg.lance_root is None:
        raise ValueError("lance-block reads the frames table directly; pass --lance-root")
    table = lancedb.connect(cfg.lance_root).open_table(FRAMES_TABLE)
    workers = max(cfg.num_workers, 1)
    streaming = StreamingDataset(
        table,
        columns=["index"],
        transform=_DecodeFrames(dataset),
        # LanceDBDataset shares cached video decoders inside one instance, and
        # concurrent __getitems__ calls on it segfault in torchcodec. Parallelism
        # comes from DataLoader workers, each with its own copy, as in lance-global.
        transform_parallelism=1,
        shuffle_seed=cfg.seed,
        epoch=cfg.epoch,
        num_splits=cfg.num_splits or workers * 4,
        block_size=cfg.block_size,
        window_blocks=cfg.window_blocks,
    )
    loader = StreamingDataLoader(
        streaming, batch_size=cfg.batch_size, num_workers=cfg.num_workers
    )
    return loader, dataset

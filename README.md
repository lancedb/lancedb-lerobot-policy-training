# Train a LeRobot policy on DROID straight from the Hub with Lance

This demo trains a LeRobot ACT policy on DROID without downloading or copying
its videos. It combines two LanceDB features:

1. **Zero-copy video.** `lerobot-lance-convert` indexes the dataset's existing
   MP4s where they are published (the Hugging Face Hub, S3 or GCS). It reads
   only the MP4 headers and writes small Lance tables that point at the
   original files.
2. **Block shuffle.** LanceDB's `StreamingDataset(block_size=...)` shuffles
   blocks of neighbouring frames, then shuffles rows inside a bounded window.
   Neighbouring frames share MP4 byte ranges, so reads stay mostly contiguous
   while every batch still mixes frames from many episodes.

## Quick start

```bash
uv sync

# 1. Index DROID-100 on the Hub. Reads a few MB; the MP4s stay on the Hub.
uv run lerobot-lance-convert --repo-id lerobot/droid_100 --out data/droid_100-lance

# 2. Compare loaders: throughput, episodes per batch, memory.
uv run python bench.py --mode lance-block  --lance-root data/droid_100-lance
uv run python bench.py --mode lance-global --lance-root data/droid_100-lance
uv run python bench.py --mode lerobot-streaming

# 3. Train ACT from the block-shuffled loader.
uv run python train.py --mode lance-block --lance-root data/droid_100-lance --steps 2000
```

## The three loaders

| Mode | Reader | Shuffle |
|---|---|---|
| `lerobot-streaming` | LeRobot `StreamingLeRobotDataset` (Parquet + MP4 from the Hub) | Inside a pool of whole episodes |
| `lance-global` | `lerobot_lancedb.LanceDBDataset` + PyTorch `shuffle=True` | Every row independently |
| `lance-block` | Same Lance tables through LanceDB `StreamingDataset(block_size=512)` | Blocks, then rows within a window |

## Results

_Filled in from `results/`._

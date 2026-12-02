# PQ-BLT training and data

Set `NANOCHAT_BASE_DIR` to a data directory containing:

```text
base_data_climbmix/shard_*.parquet
tokenizer/tokenizer.pkl
tokenizer/token_bytes.pt
```

Parquet files must contain a `text` column. The loader sorts shards, uses the
last shard for validation and the earlier shards for training. Corpus identity,
shard order and tokenizer identity must be recorded for a reproducible run.
The Nanochat dataset downloader is available as `python -m nanochat.dataset`;
run its help to choose the shard count. Tokenizer preparation is provided by
Nanochat's [tokenizer-training script](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/tok_train.py).
Use tokenizer assets appropriate to your corpus and retain their identity.

The BPE tokenizer packs documents into native prediction-target batches.
The runner expands tokens back into bytes and retains token endpoints as
segmenter anchors. The same tokenizer is needed for prompt segmentation.

The default effective update contains 524,288 native packing targets, with
2,048 targets per native row and two rows per logical group. Physical group
merge defaults to two. Changing tokenizer or packing exposure changes the data
seen per optimizer step even if the displayed step number stays the same.

The runner uses AdamW and Muon parameter groups, a warmup/flat/warmdown schedule,
discounted boundary credit with gamma 0.99, a fixed call price of 0.2 nat,
and a feedback target of 0.21 Main positions per payload byte. Initial beta
is 60, clipped to [0, 512], with the 4/12/36 adaptive gain ladder. The schedule
horizon is set separately from the stopping update:

```bash
python -m pq_blt.train --output runs/train \
  --stop-at 2520 --schedule-steps 2520 \
  --total-packing-targets 524288 --physical-group-merge 2
```

Outputs include JSON metrics, validation records and resumable PyTorch
checkpoints. Checkpoints contain model configuration, beta and gain-controller
state, optimizer state, RNG state and consumed data-order information.

For continuation, pass `--resume /path/to/training-state.pt` and retain data,
tokenizer and grouping identities. The runner restores strict model
and optimizer state, replays consumed native rows, checks their order hash and
restores RNG state. Replay can take time before the opening record appears.

Stopping update, schedule horizon, validation updates and checkpoint updates
are separate settings. For an additional 2,520 updates from a completed 2,520
checkpoint, this explicit recipe repeats the original 2,520-update schedule from the
checkpoint. It retains model weights, optimizer moments, RNG and data position;
the schedule uses local update index `cumulative_update - 2520`:

```bash
python -m pq_blt.train --output runs/continue \
  --resume /path/to/full2520/training-state.pt \
  --stop-at 5040 --schedule-steps 2520 --schedule-origin 2520 \
  --total-packing-targets 524288 --physical-group-merge 2 \
  --eval-steps 3020,3520,4020,4520,5020,5040 \
  --checkpoint-steps 3520,5040
```

`--schedule-origin 2520` restarts the schedule clock for the new cycle:
40 warmup updates, the original plateau, then a 65% linear warmdown to 5% of
the original learning rates. Muon momentum and cosine weight decay use the
same local clock. Optimizer moments are retained. The origin is checkpointed
and inherited on later resume, including a pause after the first 1,000 new
updates; do not restart the clock again at that pause.

Without an explicit origin, fresh runs start at zero and resumes inherit the
saved origin. The runner validates at requested evaluation and checkpoint
steps, then validates and saves the terminal checkpoint. Run continuation and
CORE evaluation separately.

Use `--init-from` for a new corpus and a fresh schedule. It loads model
weights and learned beta, starts a new optimizer and controller window, and
starts reading the new corpus from the beginning.

By default, the guide uses the packing tokenizer. To supply an independent
guide for a new run or generation, set `PQBLT_GUIDE_TOKENIZER_DIR` to a
directory containing a trusted `tokenizer.pkl` with a tiktoken encoding.
Only byte endpoints feed the segmenter. Packing continues to use the
tokenizer and token byte table under `NANOCHAT_BASE_DIR`. Exact resume
requires both tokenizer fingerprints to match the checkpoint.

The implementation constructs the model on CUDA. Dataset preparation, model
execution and kernel compilation should use an appropriately provisioned
research machine. The source distribution does not include weights or data.

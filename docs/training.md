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

The BPE tokenizer packs documents into native prediction-target batches. Those
tokens are expanded back into bytes before PQ-BLT segmentation and generation.
BPE vocabulary size is therefore a packing setting, not PQ-BLT output capacity.

The default effective update contains 524,288 native packing targets, with
2,048 targets per native row and two rows per logical group. Physical group
merge defaults to two. Changing tokenizer or packing exposure changes the data
seen per optimizer step even if the displayed step number stays the same.

The runner uses AdamW and Muon parameter groups, a warmup/flat/warmdown schedule,
discounted boundary credit with gamma 0.99, a call price of 0.2 nats and a
feedback target of 0.14286146479880446 Main calls per payload byte. The schedule
horizon is set separately from the stopping update:

```bash
python -m cd_blt.train --output runs/train \
  --stop-at 2520 --schedule-steps 2520 \
  --total-packing-targets 524288 --physical-group-merge 2
```

Outputs include JSON metrics, validation records, generated continuations and
trusted PyTorch training checkpoints. Checkpoints contain model configuration,
optimizer state, RNG state and consumed data-order information.

For continuation, pass `--resume /path/to/training-state.pt` and retain data,
tokenizer and grouping identities. Omitted SPLIT2 settings inherit the checkpoint;
`--split-probability 0` explicitly disables it. The runner restores strict model
and optimizer state, replays consumed native rows, checks their order hash and
restores RNG state. Replay can take time before the opening record appears.

Stopping update, schedule horizon, validation updates and checkpoint updates
are separate settings. For an additional 2,520 updates from a completed 2,520
checkpoint, this explicit recipe repeats the original 2,520-update schedule from the
checkpoint. It retains model weights, optimizer moments, RNG and data position;
the schedule uses local update index `cumulative_update - 2520`:

```bash
python -m cd_blt.train --output runs/continue \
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
saved origin (old checkpoints default to zero). Stopping update and schedule
horizon remain distinct. `--hold-terminal-optimizer` is a separate opt-in
fixed-terminal recipe; it does not repeat the original training schedule.
`--skip-generation` omits endpoint sample generation at an intermediate stop;
it does not suppress validation or checkpoint saving. CORE evaluation is a
separate serial GPU workload, not an automatic action of the training command.

Optional `--split2` enables isolated auxiliary training at probability 0.02;
`--split-probability P` selects another value. `--pinned-metadata` is an explicit,
default-off cost experiment, not an adopted performance improvement.

The implementation constructs the model on CUDA. Dataset preparation, model
execution and kernel compilation should use an appropriately provisioned
research machine. The source distribution does not include weights or data.

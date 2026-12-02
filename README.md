# PQ-BLT

**Byte Latent Transformer with Progressive Query Construction — BPE Guided D12, version 15.0.0**

PQ-BLT is a byte-level language model with learned variable-length blocks,
a Transformer over 768-dimensional block latents, and sixteen independent
byte-decoding stages. Emitted 48-dimensional byte embeddings progressively
replace slices of the predicted latent in a fixed-width 768-dimensional query input.

This version uses the P3 decoder: full-width residual SwiGLU, three feature
queries, differential attention, learned fusion and a residual readout SwiGLU.
The normalized next-block prediction directly supplies the query input and current
memory. Pre-prediction token mixing has been removed.

At each byte position, the query input combines the growing known-byte prefix
with the untouched suffix of the original predicted latent. The complete
prediction remains available in fixed block-level memory. Progressive refers
to query construction across byte positions, not increasing query/head counts
or recurrent refinement of the previous attention output.

The default model combines BPE Guided Linear segmentation, the original
NanoChat D12 latent trunk and the P3 decoder. The segmenter uses BPE boundaries
as score anchors over all legal block lengths. The decoder predicts bytes and
native control symbols, including EOB, through its shared output head.

Repository: [LaurenceLong/PQ-BLT](https://github.com/LaurenceLong/PQ-BLT).

| Component | Configuration |
| --- | --- |
| Vocabulary | 256 bytes, nine native controls, separate EOB output |
| Byte embedding | Shared 48-dimensional lookup |
| Segmenter | Four causal GDN layers, width 256; BPE Guided Linear on lengths 1–16 |
| Block encoder | Zero-padded 16×48 concatenation, identity + residual SwiGLU |
| Main | Original NanoChat D12 latent trunk, width 768, six 128-dimensional heads, SSSL windows |
| Prediction | Learned 768×768 map, identity initialized |
| Decoder | 16 stages; three 256-dimensional feature queries per stage |
| Memory | Previous complete block's three slots + predicted block's three slots |
| Alignment | 0.25 × byte-weighted, unit-RMS prediction MSE; target detached |

See [architecture](docs/architecture.md), [training](docs/training.md),
[inference](docs/inference.md) and [evaluation](docs/evaluation.md).

## Component ablations and research priorities

The counts below cover the reviewed ablation rounds summarized here. Each
distinct comparison theme counts once. Its intermediate checkpoints,
continuations and repeated runs share that count.

| Component | Rounds | Evaluated changes |
| --- | ---: | --- |
| Segmenter | 7 | BPE boundary supervision, fold-reward supervision, fixed BPE substitution, linear BPE guidance, beta EMA, call-rate feedback, dual-price feedback |
| Wenc | 5 | SwiGLU encoder, causal attention without positional encoding, encoder depth, learned versus fixed skip and direct concatenation, explicit EOB markers |
| Wpred | 3 | Fixed identity, residual SwiGLU, concatenated prediction inputs |
| Decoder | 6 | Previous-block query input, explicit length scalar, post-read SwiGLU placement, progressive three-query readout, length-byte versus EOB stopping, width 256 versus 384 |

The tested component variants showed trade-offs. We retain these four
components in the default and prioritize Main capacity and architecture,
and the amount of training data, for the next experiments.

## FULL2520 research results

| Model | Complete BPB ↓ | Byte BPB ↓ | EOB BPB ↓ | Latent MSE ↓ | Calibrated CORE22 ↑ | Main positions/byte |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BPE Raw NanoChat D12 | 0.869468 | 0.868891 | — | — | 0.151571 (BPE) | 0.208239 BPE tokens/byte |
| PQ-BLT with BPE tokenizer boundaries | 0.934051 | 0.887225 | 0.046273 | 0.265735 | 0.118253 (BLT) | 0.208410 |
| **PQ-BLT BPE Guided D12** | **0.948734** | **0.904689** | **0.043440** | **0.316907** | **0.120165 (BLT)** | **0.206897** |

These are single-seed research results at 2,520 standard updates. The
fixed-boundary baseline uses the BPE tokenizer's token boundaries directly,
splitting tokens longer than 16 bytes to fit the block cap. CORE22 uses all
22 calibrated tasks under each model's native interface. See
[evaluation](docs/evaluation.md) for the metrics and protocol.

## Continued training and tokenizer changes

PQ-BLT encodes and predicts bytes and native control symbols. The BPE guide
supplies boundary positions. Use `--init-from` to load the model weights and
learned beta on a new corpus with a fresh optimizer and schedule. Exact
resume restores the original data stream and optimizer.

## Install

Use Linux with a CUDA GPU and an appropriate PyTorch build:

```bash
uv pip install --python /path/to/gpu-env/bin/python -e .
export NANOCHAT_DTYPE=bfloat16
export NANOCHAT_BASE_DIR=/path/to/data
```

Dependencies include PyTorch, Triton and `fla-core==0.5.2`. A research runtime
used Python 3.12, PyTorch 2.9.1+cu128 and Triton 3.5.1. Source/package checks
do not establish compatibility with every GPU or runtime.

## Generate

```bash
python -m pq_blt.generate --checkpoint /path/to/checkpoint.pt \
  --prompt 'The water cycle is important because' \
  --temperature 0.7 --max-new-bytes 256
```

The final prompt block is reopened and its known bytes replayed before its
unknown suffix is generated. Output JSON includes raw bytes, display text and
stopping information. Point `NANOCHAT_BASE_DIR` at the NanoChat BPE tokenizer
used for training. Download or prepare the tokenizer and data separately.
Load trusted PyTorch checkpoints with `model_config.architecture="pq-blt"`
and `model_config.preset="bpe-guided-d12"`.

## Train and evaluate

```bash
python -m pq_blt.train --output runs/train \
  --stop-at 2520 --schedule-steps 2520 \
  --total-packing-targets 524288 --physical-group-merge 2

python -m pq_blt.evaluate_core --checkpoint /path/to/checkpoint.pt \
  --output runs/core13
```

Training uses NanoChat-compatible Parquet data and the tokenizer for packing
and BPE boundary anchors. The default target is 0.21 actual Main positions
per payload byte, with initial beta 60 and a fixed call price of 0.2 nat.
See the training guide for `--schedule-origin` when repeating a complete
schedule from an existing Guided D12 checkpoint.

The packaged evaluator runs the **13 choice-task component** through pinned
official CORE task code. Its historical aggregate is Adapted CORE13, not full
CORE22. Current research comparisons require all 22 tasks and explicitly named
**BLT Calibrated CORE22**; see the evaluation guide for that scoring protocol
and the standalone package's limits.

## Source and attribution

`pq_blt/` contains model, training, generation and evaluation interfaces.
`nanochat/` contains supporting Nanochat code; vendored hashes and licenses are
under [third_party/nanochat](third_party/nanochat). The release source manifest
is [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json).

The name refers to the byte-latent Transformer family described by
[Byte Latent Transformer](https://arxiv.org/abs/2412.09871). This independent
implementation uses a different segmenter and byte decoder; it does not
distribute the original authors' implementation or weights. The latent trunk
uses [Nanochat](https://github.com/karpathy/nanochat) components.

Project-specific code is all rights reserved. Vendored components retain
their own licenses; see [LICENSE](LICENSE).

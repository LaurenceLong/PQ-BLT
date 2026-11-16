# PQ-BLT

**Byte Latent Transformer with Progressive Query Construction — P3 decoder, version 14.0.0**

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

The project was renamed from CD-BLT to PQ-BLT on 2026-11-16. Version 14.0.0
completes the clean-forward migration: distribution `pq-blt`, Python namespace
`pq_blt`, model class `pq_blt.model.PQBLT`, and checkpoint architecture `pq-blt`.
There are no legacy namespace/class aliases or checkpoint-format adapters.
Historical experiments, releases and tags retain their original names; use
their original source to reproduce them. The model equations are unchanged.

Repository: [LaurenceLong/PQ-BLT](https://github.com/LaurenceLong/PQ-BLT).

| Component | Configuration |
| --- | --- |
| Vocabulary | 256 bytes, nine native controls, separate EOB output |
| Byte embedding | Shared 48-dimensional lookup |
| Segmenter | Four causal GDN layers, width 256; learned lengths 1–16 |
| Block encoder | Zero-padded 16×48 concatenation, identity + residual SwiGLU |
| Latent Transformer | 12 layers, width 768, six 128-dimensional heads, SSSL windows |
| Prediction | Learned 768×768 map, identity initialized |
| Decoder | 16 stages; three 256-dimensional feature queries per stage |
| Memory | Previous complete block's three slots + predicted block's three slots |
| Alignment | 0.25 × byte-weighted, unit-RMS prediction MSE; target detached |
| Optional SPLIT2 | Isolated auxiliary training; disabled by default |

See [architecture](docs/architecture.md), [training](docs/training.md),
[inference](docs/inference.md) and [evaluation](docs/evaluation.md).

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
stopping information. Weights, tokenizer assets and datasets are not included.
Load only trusted PyTorch checkpoints. Current checkpoints must carry
`model_config.architecture="pq-blt"`; historical checkpoints require their
original release. Bare state dictionaries are not a supported checkpoint format.

## Train and evaluate

```bash
python -m pq_blt.train --output runs/train \
  --stop-at 2520 --schedule-steps 2520 \
  --total-packing-targets 524288 --physical-group-merge 2

python -m pq_blt.evaluate_core --checkpoint /path/to/checkpoint.pt \
  --output runs/core13
```

Training uses Nanochat-compatible Parquet data and a tokenizer for packing;
the model's output remains bytes and native controls. Optional `--split2`
enables isolated auxiliary training at probability 0.02. See the training
guide for `--schedule-origin` when repeating a complete schedule from an
existing PQ-BLT checkpoint. The continuation schedule clock retains the
previously implemented fix; the P3 model equations are unchanged.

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

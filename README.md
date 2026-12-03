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

## Core formulas

Here $R$ is the gain-free RMS normalization used inside the Decoder,
$U(x)=x/\sqrt{\operatorname{mean}(x^2)+10^{-6}}$ is unit-RMS latent normalization,
and $E(b)\in\mathbb{R}^{48}$ is the shared byte embedding.

### Segmenter

For a block starting at byte $s$, score each candidate length $L$ from 1
to 16 within the document. Its last byte is $e=s+L-1$. The four-layer
causal GDN provides a 256-dimensional state $h_e$ after byte $e$.
The endpoint feature $f_e$ concatenates $R(h_e)$ and the latest 16
next-byte entropy values in bits. The boundary head receives these
features with gradients stopped.

```math
\begin{aligned}
u_e &= B f_e \in \mathbb{R}^{64},\\
C_s(L) &= w^\top\!\left[f_e+\operatorname{SiLU}(W_g u_e+b_g)\odot W_v u_e\right]
         + \frac{q_{s-1}^{\top} k_e}{\sqrt{64}},\\
S_s(L) &= C_s(L)+\beta\,\rho_s(L).
\end{aligned}
```

$q_{s-1}$ and $k_e$ are learned 64-dimensional projections of the normalized
GDN states. The query is zero at a document start. The BPE guide
$\rho_s$ linearly interpolates between the anchors $(L_k,1/k)$, where
$L_k$ is the distance to the $k$-th BPE end from $s$. Before the first
anchor, the reward rises from zero at length 1 to one at that anchor.
If the first anchor is at length 1, its reward is one there. A BPE anchor
beyond the 16-byte cap still sets the slope inside the candidate window.
Training samples $\operatorname{softmax}(S_s/4)$. Validation and prompt
segmentation take the argmax. The default rate controller starts
$\beta$ at 60 and targets 0.21 Main positions per payload byte.

### Wenc and Wpred

For completed block $j$, concatenate its ordered byte embeddings and
pad with zero vectors to 16 slots. This gives $x_j\in\mathbb{R}^{768}$.

```math
\begin{aligned}
z_j &= W_{\mathrm{enc}}(x_j)
     = x_j+W_o\!\left[\operatorname{SiLU}(W_a x_j)\odot W_b x_j\right],\\
\hat z_{j+1} &= W_{\mathrm{pred}}\,\operatorname{Main}(z_{\le j})_j .
\end{aligned}
```

$W_{\mathrm{pred}}$ is a learned, identity-initialized $768\times768$ map.
Training aligns $U(\hat z_{j+1})$ to the detached $U(z_{j+1})$ with
byte-weighted MSE on complete ordinary blocks. The Decoder receives the
predicted latent and the previous completed latent.

### Progressive Decoder

Let $P=U(\hat z_{j+1})$. At byte stage $t$ (from 0 to 15), the Decoder
combines the $t$ known byte embeddings in the current block with the
remaining suffix of $P$. A separate memory $M$ stays fixed across the
block. It holds three 256-dimensional slots from $U(z_j)$ and three
from $R(P)$.

```math
\begin{aligned}
S_t &= [E(b_0);\ldots;E(b_{t-1});P_{48t:}] \in \mathbb{R}^{768},\\
Q_t &= \operatorname{reshape}_{3\times256}
       \!\left(R\!\left(S_t+\operatorname{SwiGLU}_{q,t}(R(S_t))\right)\right),\\
v_t &= W_{\mathrm{merge},t}\operatorname{flatten}
       \!\left(Q_t+\operatorname{DiffAttn}_t(Q_t,M)\right),\\
\operatorname{logits}_t
    &= W_{\mathrm{LM}}R\!\left(v_t+\operatorname{SwiGLU}_{o,t}(R(v_t))\right).
\end{aligned}
```

Each stage has its own projections. Differential attention subtracts a
sigmoid-gated second attention read within each adjacent query-head pair.
The LM head is shared across stages. The first stage masks EOB, and later
stages mask native control symbols. EOB ends a short block, and a block
with sixteen payload bytes closes at the cap. See the
[architecture document](docs/architecture.md) for attention details,
the complete loss and gradient paths.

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

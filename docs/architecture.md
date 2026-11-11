# Architecture

Let block b contain at most 16 bytes. The shared lookup maps each byte to 48
dimensions. The block encoder masks padding, concatenates embeddings in byte
order, and applies an identity skip plus a residual SwiGLU to obtain z_b in
768 dimensions. Padding is zero after embedding lookup, so byte zero remains
distinct from an absent position.

## Segmentation and latent prediction

The segmenter applies four causal GDN layers of width 256 to shared projected
byte embeddings. A linear endpoint scorer with a SwiGLU residual uses detached
normalized state features and next-symbol entropy. It chooses a categorical
block length from 1 through 16. Training samples lengths; prompt segmentation
uses the deterministic selection path. Learned blocks need not coincide with
words or Unicode character boundaries.

The latent Transformer consumes completed blocks. It has 12 layers, width 768,
six heads of width 128, SSSL attention windows and rotary positions. Value
embeddings are disabled. Its final normalized hidden state h_b is mapped by a
learned, identity-initialized linear Wpred to the next-block prediction p_(b+1).

## Consumptive byte decoding

There are 16 independent stages. Before predicting byte position j, indexed
from zero, the readout input is

```text
state_j = [embedding(byte_0), ..., embedding(byte_(j-1)), pending_j]
widths  = [                  48*j                     , 768-48*j]
```

The total width stays 768. After emitting an ordinary byte, a learned stage
projection reduces pending width by 48 and the emitted embedding joins the
prefix. No projection is needed after the final byte position. This is the
consumptive schedule: the pending branch shrinks as explicit byte context grows.
It does not assert irreversible destruction of information.

Each stage normalizes the whole state and forms one 256-dimensional feature:

```text
s_j = RMSNorm(state_j)
f_j = mean(reshape(s_j, [3, 256]), axis=slots)
      + stage_SwiGLU_j(s_j)
      + RMSNorm(project48to256(embedding(previous_block_last_byte)))
```

This is one query feature, not sixteen 48-dimensional query tokens. The stage
projects RMSNorm(f_j) into two differential query pairs, each with 64-dimensional
heads, reads the memory, adds a residual and normalizes before the shared output
head. Each stage has its own parameters. The previous block's last byte supplies
the local history term; all emitted current-block bytes enter through state_j.

Memory contains six 256-dimensional slots:

```text
[normalized previous block z_b: 3 slots | normalized predicted p_(b+1): 3 slots]
```

Their contents stay fixed while the block is decoded. Different stages have
different K/V projection weights, so their projected K/V tensors can differ.
New bytes change the readout state and queries; they are not written into the
six memory slots. EOB closes a block shorter than 16 bytes; the length cap closes
a 16-byte block. EOB is forbidden at the first position. Native controls are
available at the first position and masked at later byte positions.

## Optional token mixing

`token_mixing_layers` is a nonnegative constructor and training option, default
zero. A mixing layer uses the predicted three slots as queries and the previous
three plus predicted three slots as K/V. It is an ordinary attention-only
residual layer, without an FFN or byte head, with zero-initialized output.
If enabled, the mixed prediction initializes both pending and current memory.
Latent MSE is computed before mixing. Depths above one are implemented but have
not been validated as a training recipe.

## Objectives and gradient paths

The training objective combines byte/native/EOB likelihood, segmenter
next-symbol CE, discounted boundary-policy credit and latent alignment. For a
complete next block, independently FP32 RMS-normalized p_(b+1) and detached
z_(b+1) are compared with mean squared error (epsilon 1e-6). Complete ordinary
blocks are weighted by their payload byte count. Censored and native targets
receive no alignment weight. In the objective's nats units the coefficient is
ln(2) × 0.25.

Only the alignment target is detached. The prediction path backpropagates
through Wpred, Main and previous-block encodings. Generation gradients also
flow through the previous-block memory into its encoder. This is not symmetric
alignment between two freely moving target branches.

# PQ-BLT architecture (DV13 / P3)

PQ-BLT means Byte Latent Transformer with Progressive Query Construction.
The current name replaces CD-BLT; historical experiments and releases keep
their recorded names.

Let U(x)=x/sqrt(mean(x²)+1e-6), computed in FP32 and cast back to the input
dtype. R is gain-free last-axis RMS normalization with epsilon 1e-5. A byte
embedding E has width 48; each ordinary block contains at most 16 bytes.

## Encoding and latent prediction

The encoder concatenates sixteen ordered, zero-padded byte embeddings into
768 dimensions and applies identity plus a residual SwiGLU. Padding is masked
after lookup, so byte zero differs from an absent byte. A four-layer causal
GDN segmenter, width 256, uses normalized state and next-symbol entropy to
choose lengths 1–16. Its endpoint scorer combines a linear map and SwiGLU.
Training samples boundaries; prompt segmentation uses deterministic selection.

Main consumes completed blocks with a 12-layer, width-768 Nanochat trunk,
six 128-dimensional heads, SSSL attention windows and rotary positions.
Value embeddings are disabled. An identity-initialized learned Wpred maps
the final normalized Main state to the next-block latent:

```text
P = U(Wpred Main(completed block history))                  # 768
Z = U(Wenc(previous complete block))                        # 768
M = concat(reshape(Z,3,256), reshape(R(P),3,256))             # 6×256
```

## Sixteen byte stages

For stage j=0..15, all previous current-block bytes are known:

```text
Cj = concat(E(b0), ..., E(b(j-1)))                           # 48j
Sj = concat(Cj, P[48j:])                                    # 768
[g,v] = Wup_j R(Sj)                                         # 768 + 768
Xj = reshape(R(Sj + Wdown_j(SiLU(g)*v)),3,256)                # 3×256
Aj = Xj + DifferentialAttention_j(Xj,M)                     # 3×256
tj = Wmerge_j flatten(Aj)                                  # 768→256
[g2,v2] = Wpost_up_j R(tj)                                  # 256 + 256
yj = R(tj + Wpost_down_j(SiLU(g2)*v2))                       # 256
logits_j = shared_LM_head(yj)
```

This is direct slice replacement; there is no learned shrinking projection
or pre-prediction mixing layer. P and the six memory slots remain fixed
throughout a block. Stage outputs do not modify the next stage's query input.
The sixteen stages have independent parameters; three feature queries within
a stage share that stage's parameters. Different stages project the same
fixed memory with different K/V weights.

Progressive query construction refers to the growing observed-byte prefix and
shrinking original prediction suffix in Sj. Query count stays at three feature
tokens per stage; this is not recurrent refinement of the previous query.
The full prediction remains readable through M, so the architecture does not
claim that latent information is consumed or erased as bytes are emitted.

Differential attention uses four 64-dimensional Q heads and two 64-dimensional
K/V heads, with grouped-query attention. For each of the two adjacent head
pairs, d_h=Attn(q_(2h),K_h,V_h)−sigmoid(w_h·Xj)Attn(q_(2h+1),K_h,V_h).
Concatenated d_0,d_1 have width 128 and project to 256 per feature query.
The decoder intentionally retains this native P3 attention projection and its
learned 768→256 fusion. Removing mixing does not change those decoder layers.
All six memory slots are causally known feature slots, so their cross-attention
has no temporal triangular mask. Unseen target-block latents never enter Q/K/V.

Residual down projections initialize to zero; Wmerge starts at [I I I]/3
and learns. The output vocabulary has 256 bytes, nine native symbols and EOB.
EOB is forbidden at stage zero. Native symbols are forbidden at later stages.
EOB closes a short block; sixteen ordinary bytes close a block at the cap.

## Loss and gradients

For original payload byte count B:

```text
MSE_i = mean((U(pred_i) − U(stopgrad(Wenc(true_complete_block_i))))²)
Lclean = (generative_NLL + segmenter_CE
          + ln(2)*0.25*sum(eligible_complete_bytes_i*MSE_i))/B
         + stopped_advantage_policy_loss
```

Only complete ordinary blocks carry alignment weight. The alignment target is
detached. Prediction and generative history routes train Main/Wpred and the
historical encoder; generative memory gradients can reach the previous-block
encoder. Policy features and advantages retain their explicit detach boundaries.
BPB excludes alignment, segmenter and policy terms.

Optional SPLIT2 adds independent fragments u||v from selected clean documents.
Each v reads detached original pre-block history and stopgrad(Wenc(u)); targets
Wenc(v) are detached. Auxiliary suffix NLL and 0.25 alignment use original B
as denominator. Auxiliary gradients reach Main, Wpred and private decoder
parameters; encoder, segmenter, shared embedding/projection and output head
are shielded. Forks do not consume other forks; no auxiliary policy credit or
rate-controller observation is added. Default probability is zero.

# PQ-BLT inference with an open prompt tail

A supplied prompt can end inside a learned block. Encoding that fragment as a
completed block would ask Main to predict the following block too early.
Generation therefore reopens exactly the final segmented prompt block.

1. Segment the prompt deterministically.
2. Encode and prefill Main with BOS and all completed blocks before the final one.
3. Predict the latent for the final block.
4. Replay its known prompt bytes through the decoder's successive stages,
   using those bytes as observed choices.
5. Generate only the unknown suffix until EOB, a native control or the 16-byte cap.
6. After closure, encode the complete ordinary block and append it to Main.
   Continue with subsequent blocks.

Returned bytes exclude all supplied prompt bytes. Replaying known bytes replaces successive predicted-latent slices with
observed byte embeddings just as ordinary teacher forcing does; it does not
write target suffix information into memory. An already 16-byte final block
closes at the cap after replay. Empty prompts follow the BOS-only generation
path. Native termination symbols retain their model-defined stopping behavior.

The byte budget is checked after completing a block, so generation can exceed
`max_new_bytes` by up to 15 ordinary bytes. `max_blocks` separately bounds the
number of generated blocks. Raw byte output is authoritative because an output
can end in an incomplete UTF-8 sequence; decoded display text escapes invalid bytes with backslash sequences.

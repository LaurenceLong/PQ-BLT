"""Default inference: reopen exactly the last prompt block before generating."""

import torch

from nanochat.common import COMPUTE_DTYPE
from nanochat.engine import KVCache
from .config import BOS, EOB, MAX_BLOCK_BYTES, NATIVE_NAMES, STOP_IDS
from .host import host_tensor
from .layers import rms, unit_prediction


@torch.no_grad()
def finish_open_block(
    model, predicted, known_bytes, previous, previous_latent, temperature
):
    """Replay observed bytes through the depth state, then sample the suffix."""
    decoder = model.decoder
    query_previous = previous[-1:] if decoder.wenc_history else previous
    history_row = [
        len(query_previous),
        *query_previous,
        *([0] * (MAX_BLOCK_BYTES - len(query_previous))),
    ]
    table = host_tensor([history_row], device=predicted.device, dtype=torch.long)
    history = decoder.history_features(
        table, model.embed, model.embed_decoder, len(query_previous)
    )
    history_lengths = table[:, 0] if decoder.token_history else None
    if decoder.wenc_history:
        previous_latent = unit_prediction(previous_latent)
    pending = unit_prediction(predicted[None])
    if hasattr(decoder, "mix_pending"):
        pending = decoder.mix_pending(pending, previous_latent)
    current_memory = rms(pending) if decoder.fixed_current_kv else None
    prefix = pending[:, :0]
    symbols, local_byte, first_free = [], None, None
    for position in range(decoder.decode_stages):
        stage = decoder.stages[position % len(decoder.stages)]
        state = torch.cat((prefix, pending), dim=-1)
        context = decoder.query_context(history, local_byte, model.embed_decoder)
        features = decoder.stage_features(
            stage, state, context, history_lengths, previous_latent, current_memory
        )
        if position < len(known_bytes):
            # These are observed prompt bytes, not predicted bytes or gold suffix.
            selected = host_tensor(
                [known_bytes[position]], device=predicted.device, dtype=torch.long
            )
        else:
            logits = decoder.scores(features, model.lm_logits, position)[0]
            if first_free is None:
                probability = logits.float().softmax(-1)
                byte = int(logits[:256].argmax())
                first_free = dict(
                    position=position,
                    bos_probability=float(probability[BOS]),
                    eob_probability=float(probability[EOB]),
                    best_byte=byte,
                    best_byte_probability=float(probability[byte]),
                    argmax=int(logits.argmax()),
                )
            selected = (
                logits.argmax().reshape(1)
                if temperature == 0
                else torch.multinomial((logits / temperature).softmax(-1), 1)
            )
        token = int(selected)
        if token == EOB:
            return symbols, "eob", first_free
        if token >= 256:
            return [token], "native", first_free
        symbols.append(token)
        if decoder.local_byte_query:
            local_byte = selected
        if position + 1 < decoder.decode_stages and stage.compress is not None:
            prefix = torch.cat((prefix, model.embed(selected)), dim=-1)
            pending = decoder.advance_pending(stage, pending)
    return symbols, "cap16", first_free


@torch.no_grad()
def generate(model, prompt, max_new_bytes=96, temperature=0.0, max_blocks=32):
    """Do not encode the final prompt block until its decoder has closed it.

    Exactly one last block is reopened.
    Other prompt boundaries, weights, symbol masks and subsequent generation
    follow the native byte-generation path. Returned bytes exclude all supplied bytes.
    """
    if not prompt:
        return generate_empty_prompt(
            model,
            prompt,
            max_new_bytes=max_new_bytes,
            temperature=temperature,
            max_blocks=max_blocks,
        )
    spans, _, _ = model.segment(prompt, sample=False)
    packets = [[BOS]] + [list(prompt[a:b]) for a, b in spans]
    known_tail = packets.pop()
    latent = model.encode_blocks(packets)
    cache = KVCache(
        1,
        model.main.config.n_kv_head,
        len(packets) + max_blocks + 1,
        model.main.config.n_embd // model.main.config.n_head,
        model.main.config.n_layer,
        latent.device,
        COMPUTE_DTYPE,
    )
    hidden = model.main(latent[None], kv_cache=cache)[0, -1]
    previous = tuple(packets[-1])
    previous_latent = latent[-1:]
    output = bytearray()
    protocol, lengths, endings = [], [], []
    reason = "block_budget"
    first_closure = None
    first_free = None
    for block_index in range(max_blocks):
        predicted = model.prediction(hidden)
        if block_index == 0:
            block, ending, first_free = finish_open_block(
                model, predicted, known_tail, previous, previous_latent, temperature
            )
            first_closure = dict(
                full_block_hex=bytes(block).hex(),
                reason=ending,
                supplied_bytes=len(known_tail),
                new_bytes=len(block) - len(known_tail),
            )
            new_symbols = block[len(known_tail) :]
        else:
            block, ending = model.sample_block(
                predicted,
                temperature,
                previous=previous,
                previous_latent=previous_latent,
            )
            new_symbols = block
        protocol.extend(new_symbols)
        if block[0] in STOP_IDS:
            reason = NATIVE_NAMES[block[0] - 256]
            break
        lengths.append(len(block))
        endings.append(ending)
        output.extend(v for v in new_symbols if v < 256)
        if len(output) >= max_new_bytes:
            reason = "byte_budget"
            break
        # Only now is the completed tail encoded and appended to Main's cache.
        previous = tuple(block)
        encoded = model.encode_blocks([block])
        hidden = model.main(encoded[None], kv_cache=cache)[0, -1]
        previous_latent = encoded
    return dict(
        text=bytes(output).decode("utf8", errors="backslashreplace"),
        bytes_hex=bytes(output).hex(),
        protocol_ids=protocol,
        block_lengths=lengths,
        block_end_reasons=endings,
        eob_ended_blocks=endings.count("eob"),
        cap_ended_blocks=endings.count("cap16"),
        stop_reason=reason,
        inference_mode="reopen_exactly_last_prompt_block",
        known_tail_hex=bytes(known_tail).hex(),
        committed_prompt_blocks=len(packets) - 1,
        first_block_closure=first_closure,
        first_unforced_decision=first_free,
    )


def generate_empty_prompt(
    model, prompt, max_new_bytes=96, temperature=0.0, max_blocks=32
):
    from nanochat.engine import KVCache

    packets = [[BOS]]
    if prompt:
        spans, _, _ = model.segment(prompt, sample=False)
        packets.extend([list(prompt[a:b]) for a, b in spans])
    latent = model.encode_blocks(packets)
    cache = KVCache(
        1,
        model.main.config.n_kv_head,
        len(packets) + max_blocks,
        model.main.config.n_embd // model.main.config.n_head,
        model.main.config.n_layer,
        latent.device,
        COMPUTE_DTYPE,
    )
    prefill = model.main(latent[None], kv_cache=cache)[0]
    hidden = prefill[-1]
    previous = tuple(packets[-1])
    history = {"previous_latent": latent[-1:]}
    output = bytearray()
    protocol, lengths, endings = ([], [], [])
    reason = "block_budget"
    for _ in range(max_blocks):
        predicted = model.prediction(hidden)
        block, ending = model.sample_block(
            predicted, temperature, previous=previous, **history
        )
        protocol.extend(block)
        if block[0] in STOP_IDS:
            reason = NATIVE_NAMES[block[0] - 256]
            break
        lengths.append(len(block))
        endings.append(ending)
        output.extend((v for v in block if v < 256))
        if len(output) >= max_new_bytes:
            reason = "byte_budget"
            break
        previous = tuple(block)
        encoded = model.encode_blocks([block])
        hidden = model.main(encoded[None], kv_cache=cache)[0, -1]
        history["previous_latent"] = encoded
    return dict(
        text=bytes(output).decode("utf8", errors="backslashreplace"),
        bytes_hex=bytes(output).hex(),
        protocol_ids=protocol,
        block_lengths=lengths,
        block_end_reasons=endings,
        eob_ended_blocks=endings.count("eob"),
        cap_ended_blocks=endings.count("cap16"),
        stop_reason=reason,
    )

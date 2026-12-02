"""Byte-block interface for Adapted CORE evaluation.

Official prompts, task functions and aggregation are retained. The adapter uses
explicit answer spans, mean block joint NLL and complete byte/EOB block matching.
These are declared model-interface adaptations, not official-equivalent CORE.
"""

import math

from .p3_d_head import candidate_content
from .p3_bpe_guided import linear_reward
import torch
from pq_blt.config import BASE_VOCAB, BOS, EOB
from pq_blt.layers import rms
from pq_blt.host import host_tensor


def generative_packet_costs(
    self,
    latent,
    packets,
    censored,
    previous,
    previous_latent=None,
    known_prefix_lengths=None,
):
    from pq_blt.packet_tables import packet_tables

    device = latent.device
    lengths, raw_targets, _ = packet_tables(self, packets, device)
    targets = raw_targets.clone()
    ordinary = raw_targets[:, 0] < 256
    closed = ~host_tensor(censored, device=device, dtype=torch.bool)
    append_end = ordinary & closed & (lengths < self.max_block_bytes)
    rows = torch.arange(len(packets), device=device)
    column = lengths.clamp_max(self.max_block_bytes - 1)
    targets[rows, column] = torch.where(append_end, EOB, targets[rows, column])
    observed = lengths + append_end.to(lengths.dtype)
    score_lengths = [
        len(packet) + int(packet[0] < 256 and len(packet) < self.max_block_bytes)
        for packet in packets
    ]
    score_counts = host_tensor(score_lengths, device=device, dtype=lengths.dtype)
    flat, offsets, _, _ = self.decoder(
        latent,
        previous,
        targets,
        score_counts,
        score_lengths,
        self.embed,
        self.lm_logits,
        self.embed_decoder,
        self.max_block_bytes,
        previous_latent=previous_latent,
    )
    indices = torch.arange(flat.size(0), device=device)
    owner = torch.searchsorted(offsets + score_counts, indices, right=True)
    logits = flat.new_zeros((len(packets), self.max_block_bytes, flat.size(-1)))
    logits[owner, indices - offsets[owner]] = flat
    logp = logits.log_softmax(-1)
    valid = torch.arange(self.max_block_bytes, device=device)[None] < observed[:, None]
    if known_prefix_lengths is not None:
        known = host_tensor(known_prefix_lengths, device=device, dtype=lengths.dtype)
        valid = valid & (
            torch.arange(self.max_block_bytes, device=device)[None] >= known[:, None]
        )
    symbol_nll = -logp.gather(-1, targets[:, :, None]).squeeze(-1)
    token_nll = (symbol_nll * valid).sum(-1)
    byte_mask = valid & (targets < 256)
    eob_mask = valid & (targets == EOB)
    native_mask = valid & (targets >= 256) & (targets < EOB)
    best = logits.argmax(-1)
    return (
        token_nll,
        dict(
            byte_nats=(symbol_nll * byte_mask).sum(),
            native_nats=(symbol_nll * native_mask).sum(),
            eob_nats=(symbol_nll * eob_mask).sum(),
            byte_hits=((best == targets) & byte_mask).sum(),
            eob_hits=((best == targets) & eob_mask).sum(),
            eob_targets=eob_mask.sum(),
        ),
        logits,
    )


class NativeEOBBackend:
    max_seq_len = None

    def __init__(self, model):
        self.model = model
        self.ids = {(i,): i for i in range(BASE_VOCAB)}
        self.packets = {i: (i,) for i in range(BASE_VOCAB)}
        self.row_lengths = []
        self.row_known_prefixes = []
        self._open_rows = []
        self.rendered_prompts = None
        self.rendered_pairs = None
        self.observations = dict(
            examples=0, continuation_blocks=0, max_context_blocks=0, max_packet_bytes=0
        )

    def get_bos_token_id(self):
        return BOS

    def token(self, packet):
        packet = tuple(packet)
        if packet not in self.ids:
            index = len(self.ids)
            self.ids[packet] = index
            self.packets[index] = packet
        return self.ids[packet]

    @torch.no_grad()
    def split_at_boundary(self, prefix, continuation):
        return self.split_open_last_block(prefix, continuation)

    @torch.no_grad()
    def split_open_last_block(self, prefix, continuation):
        """Condition on the known tail inside its block, not as a closed latent.

        The official rendered prefix/choice is unchanged. Candidate bytes may
        select a scored block path, but
        all supplied tail bytes remain forced within the first reopened block.
        Its known-byte likelihood is omitted. An observed EOB decision at the
        prompt boundary is included; a16-byte known tail is already cap-closed.
        """
        prefix, continuation = (prefix.encode("utf8"), continuation.encode("utf8"))
        packets = [(BOS,)]
        known = 0
        cursor = len(prefix)
        open_index = None
        if prefix:
            spans, _, _ = self.model.segment(prefix, sample=False)
            packets.extend((tuple(prefix[a:b]) for a, b in spans))
            tail = packets[-1]
            if len(tail) < self.model.max_block_bytes:
                packets.pop()
                known = len(tail)
                cursor -= known
                open_index = len(packets)
        start = len(packets)
        raw = prefix + continuation
        if continuation:
            symbols = torch.tensor(
                list(raw), device=self.model.device, dtype=torch.long
            )
            codes = self.model.embed_decoder(symbols)
            cu = torch.tensor([0, len(raw)], device=symbols.device, dtype=torch.int32)
            complete = torch.tensor([False], device=symbols.device)
            states, entropy, _, _, _ = self.model.score_batch_call(
                codes, symbols, cu, complete
            )
            features = torch.cat(
                (rms(states).float(), entropy[:, None] / math.log(2)), 1
            )
            positions = torch.arange(len(raw), device=features.device)
            ages = torch.arange(self.model.max_block_bytes, device=features.device)
            endpoints = (positions[:, None] + ages).clamp_max(len(raw) - 1)
            score = candidate_content(self.model, features, [0, len(raw)], endpoints)
            guided_reward = linear_reward([raw], [0, len(raw)], endpoints)
            first = True
            while cursor < len(raw):
                count = min(self.model.max_block_bytes, len(raw) - cursor)
                lengths = torch.arange(1, count + 1, device=score.device)
                valid = lengths >= (known if first else 1)
                content = score[cursor, :count]
                reward = guided_reward[cursor, :count]
                logits = (content + self.model.boundary_rate_bias * reward).masked_fill(~valid, -torch.inf)
                end = cursor + int(logits.argmax()) + 1
                packets.append(tuple(raw[cursor:end]))
                cursor = end
                first = False
        self._open_rows.append((open_index, known))
        tokens = [self.token(packet) for packet in packets]
        self.observations["continuation_blocks"] += len(tokens) - start
        self.observations["max_context_blocks"] = max(
            self.observations["max_context_blocks"], len(tokens)
        )
        self.observations["max_packet_bytes"] = max(
            self.observations["max_packet_bytes"], max(map(len, packets))
        )
        self.observations["reopened_prompt_blocks"] = self.observations.get(
            "reopened_prompt_blocks", 0
        ) + int(known > 0)
        self.observations["forced_prompt_bytes"] = (
            self.observations.get("forced_prompt_bytes", 0) + known
        )
        return (tokens, start, len(tokens))

    def capture_boundaries(self, prompts, continuations):
        self.rendered_prompts = tuple(prompts)
        self.rendered_pairs = []
        for prompt, continuation in zip(prompts, continuations):
            if not continuation or not prompt.endswith(continuation):
                raise ValueError(
                    "Official rendered target span is empty or not a suffix"
                )
            self.rendered_pairs.append((prompt[: -len(continuation)], continuation))

    def rendered_batch(self, prompts):
        if tuple(prompts) != self.rendered_prompts:
            raise ValueError("No matching explicitly rendered CORE target span")
        return self.batch(self.rendered_pairs)

    def batch_lm(self, tokenizer, prompts):
        prefix, full = prompts
        if not full.startswith(prefix) or len(full) <= len(prefix):
            raise ValueError("No nonempty continuation in official rendered LM pair")
        return self.batch([(prefix, full[len(prefix) :])])

    def batch(self, pairs):
        self._open_rows = []
        tokens, starts, ends = map(
            list, zip(*(self.split_at_boundary(*pair) for pair in pairs))
        )
        if any((s >= e for s, e in zip(starts, ends))):
            raise ValueError("Empty continuation after CORE boundary mapping")
        self.row_lengths = ends
        self.row_known_prefixes = list(self._open_rows)
        self.observations["examples"] += 1
        return (tokens, starts, ends)

    def greedy_matches(self, logits, packets, known_prefix_lengths=None):
        """Complete-block equality of the native greedy byte/EOB sampler.

        Causal teacher forcing is equality-preserving: until the first mismatch,
        every query equals the native sampler's query. This is not joint MAP.
        The last cropped block has censored NLL. Its greedy diagnostic still
        requires complete-block equality, including the terminating decision.
        """
        best = logits.argmax(-1).tolist()
        matches = []
        known_prefix_lengths = known_prefix_lengths or [0] * len(packets)
        for prediction, packet, known in zip(best, packets, known_prefix_lengths):
            if packet[0] >= 256:
                matches.append(prediction[0] == packet[0])
            else:
                byte_equal = prediction[known : len(packet)] == list(packet)[known:]
                end_equal = (
                    len(packet) == self.model.max_block_bytes
                    or prediction[len(packet)] == EOB
                )
                matches.append(byte_equal and end_equal)
        return matches

    @torch.no_grad()
    def forward(self, ignored_model, input_ids):
        losses = torch.full(input_ids.shape, float("nan"), device=input_ids.device)
        predictions = torch.full_like(input_ids, BOS)
        for row, count in enumerate(self.row_lengths):
            packets = [self.packets[i] for i in input_ids[row, :count].tolist()]
            encoded = self.model.encode_blocks(packets)
            source = encoded[:-1]
            cu = torch.tensor([0, len(source)], device=source.device, dtype=torch.int32)
            hidden = self.model.main_call(
                source,
                cu_seqlens=cu,
                positions=torch.arange(len(source), device=source.device),
                max_length=len(source),
            )
            predicted = self.model.prediction(hidden)
            previous = host_tensor(
                [
                    [len(p), *p, *[0] * (self.model.max_block_bytes - len(p))]
                    for p in packets[:-1]
                ],
                device=source.device,
                dtype=torch.long,
            )
            censored = [False] * (count - 2) + [True]
            previous_latent = source if self.model.previous_block_in_kv else None
            known_prefix_lengths = [0] * (count - 1)
            if self.row_known_prefixes:
                index, known = self.row_known_prefixes[row]
                if index is not None:
                    known_prefix_lengths[index - 1] = known
            costs, _, logits = generative_packet_costs(
                self.model,
                predicted,
                packets[1:],
                censored,
                previous,
                previous_latent,
                known_prefix_lengths=known_prefix_lengths,
            )
            matches = self.greedy_matches(logits, packets[1:], known_prefix_lengths)
            losses[row, : count - 1] = costs
            predictions[row, : count - 1] = torch.tensor(
                [self.token(p) if ok else -1 for p, ok in zip(packets[1:], matches)],
                device=input_ids.device,
            )
        return (losses, predictions)

    def bind(self, official):
        original_mc, original_schema = (
            official.render_prompts_mc,
            official.render_prompts_schema,
        )

        def render_mc(item, continuation_delimiter, fewshot_examples=None):
            prompts = original_mc(item, continuation_delimiter, fewshot_examples)
            self.capture_boundaries(prompts, [str(c) for c in item["choices"]])
            return prompts

        def render_schema(item, continuation_delimiter, fewshot_examples=None):
            prompts = original_schema(item, continuation_delimiter, fewshot_examples)
            self.capture_boundaries(prompts, [str(item["continuation"])] * len(prompts))
            return prompts

        official.render_prompts_mc, official.render_prompts_schema = (
            render_mc,
            render_schema,
        )
        official.batch_sequences_mc = lambda tokenizer, prompts: self.rendered_batch(
            prompts
        )
        official.batch_sequences_schema = (
            lambda tokenizer, prompts: self.rendered_batch(prompts)
        )
        official.batch_sequences_lm = self.batch_lm
        official.forward_model = self.forward

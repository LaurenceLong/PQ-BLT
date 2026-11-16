"""One-position fragment forks sharing live clean per-layer Main K/V.

Only Main, Wpred and private Decoder parameters receive auxiliary gradients.
Original policy records, clean costs and rate observations are never replaced.
"""

import math
import torch
from torch.nn import functional as F
from nanochat.common import COMPUTE_DTYPE
from .host import host_tensor
from .metrics import scalar
from .runtime import packet_costs


def prepare_auxiliary(model, docs, layouts, clean_z):
    """Sample original documents once before the sole clean Main forward."""
    selected = []
    previous = []
    positions = []
    documents = []
    fragments = []
    censored = []
    base = main_base = 0
    eligible = original = 0
    selected_documents = augmented_documents = 0
    for (payload, complete), spans in zip(docs, layouts):
        # All documents keep their clean training. Only the selected2percent
        # receive auxiliary forks, one cut for EVERY eligible original block.
        augment_document = model.split_rng.random() < model.split_probability
        selected_documents += int(augment_document)
        before = len(selected)
        original += len(spans)
        for index, (left, right) in enumerate(spans):
            if right-left < 2:
                continue
            eligible += 1
            if not augment_document:
                continue
            cut = model.split_rng.randrange(left+1, right)
            u, v = payload[left:cut], payload[cut:right]
            selected.append((u, v))
            # Smear uses the ORIGINAL predecessor (BOS for the first block).
            # Per-layer masks exclude the selected whole block containing v.
            previous.append(clean_z[base+index].detach())
            positions.append(index+1)
            fragments.extend((u, v))
            censored.append(index == len(spans)-1 and not complete)
        augmented_documents += int(len(selected) > before)
        if len(selected) > before:
            documents.append(dict(begin=before, end=len(selected),
                                  main_start=main_base, prefix_count=len(spans)))
        base += len(spans)+1
        main_base += len(spans)+int(complete)
    model.split_group_metrics = dict(split_original_blocks=original,
                                    split_eligible_blocks=eligible,
                                    split_added_blocks=len(selected),
                                    split_original_documents=len(docs),
                                    split_selected_documents=selected_documents,
                                    split_augmented_documents=augmented_documents)
    if not selected:
        return None
    # Copy the small predecessor batch before a subsequent compiled fragment
    # encoder invocation; do not retain views into its reusable output buffers.
    return dict(selected=selected, previous=torch.stack(previous).detach(),
                positions=positions, documents=documents, fragments=fragments,
                censored=censored)


def auxiliary_chunks(model, plan, max_queries=512):
    """Batch fragment1 queries with shared original K/V, without prefix replay.

    Detached K/V leaves collect cotangents. backward_cached_prefix routes their
    sum through the original clean graph to Main parameters alone, exactly once.
    """
    with torch.no_grad():
        z_fragments = model.encode_blocks(plan['fragments'])
    z_u, z_v = z_fragments[0::2].detach(), z_fragments[1::2].detach()
    plan['interfaces'] = []
    for document in plan['documents']:
        start, count = document['main_start'], document['prefix_count']
        live = tuple((k[start:start+count], v[start:start+count])
                     for k, v in plan['prefix_cache'])
        proxy = tuple((k.detach().requires_grad_(True), v.detach().requires_grad_(True))
                      for k, v in live)
        plan['interfaces'].append((live, proxy))
        for begin in range(document['begin'], document['end'], max_queries):
            end = min(begin+max_queries, document['end'])
            positions = host_tensor(plan['positions'][begin:end], device=z_u.device,
                                    dtype=torch.long)
            hidden = model.cached_main_call(z_u[begin:end], plan['previous'][begin:end],
                                             positions, proxy)
            predicted = model.prediction(hidden)
            yield _chunk_objective(model, plan['selected'][begin:end], predicted,
                                   z_u[begin:end], z_v[begin:end],
                                   plan['censored'][begin:end],
                                   sum(plan['positions'][begin:end]))


def backward_cached_prefix(model, plan):
    """Preserve historical Main gradients without any auxiliary Encoder grad.

    Proxy cotangents already contain the original batch divisor from the
    branch backward. Do not divide again or accumulate into excluded leaves.
    """
    outputs, cotangents = [], []
    for live, proxy in plan['interfaces']:
        for live_pair, proxy_pair in zip(live, proxy):
            for original, interface in zip(live_pair, proxy_pair):
                if interface.grad is not None:
                    outputs.append(original)
                    cotangents.append(interface.grad)
    parameters = tuple(p for p in model.main.parameters() if p.requires_grad)
    gradients = torch.autograd.grad(outputs, parameters, grad_outputs=cotangents,
                                    retain_graph=False, allow_unused=True)
    for parameter, gradient in zip(parameters, gradients):
        if gradient is not None:
            if parameter.grad is None:
                parameter.grad = gradient.detach().clone()
            else:
                parameter.grad.add_(gradient.detach())


def _chunk_objective(model, selected, predicted, z_u, z_v, censored, reused_positions):
    device = z_u.device

    def embed(ids):
        return F.embedding(ids, model.byte_embedding.weight.detach()).to(COMPUTE_DTYPE)

    def embed_history(ids):
        value = embed(ids)
        return F.linear(value, model.shared_byte_projection.weight.detach().to(value.dtype))

    def lm_logits(features):
        weight = model.lm_head.weight.detach()[:, :features.size(-1)]
        return F.linear(features, weight.to(features.dtype)).float()

    previous = host_tensor([[len(u), *u, *([0]*(model.max_block_bytes-len(u)))]
                            for u, _ in selected], device=device,
                           dtype=torch.long)
    targets = [v for _, v in selected]
    history_lengths = [len(u) for u, _ in selected]
    # The known fragment1 latent and predicted fragment2 latent are the
    # existing previous/current memory inputs. No true z_v enters Decoder.
    costs, parts, _ = packet_costs(model, predicted, targets, censored,
                                  previous, history_lengths, previous_latent=z_u,
                                  embed=embed, lm_logits=lm_logits,
                                  embed_history=embed_history)
    shape = (predicted.size(-1),)
    relative = (F.rms_norm(predicted.float(), shape, eps=1e-6)
                - F.rms_norm(z_v.float(), shape, eps=1e-6)).square().mean(-1)
    weights = host_tensor([len(v) if not tail else 0
                           for (_, v), tail in zip(selected, censored)],
                          device=device)
    alignment = (relative*weights).sum()
    value = costs.sum()+math.log(2)*model.training_alignment_weight*alignment
    metrics = dict(auxiliary_byte_nats=scalar(model, parts['byte_nats']),
                   auxiliary_eob_nats=scalar(model, parts['eob_nats']),
                   auxiliary_latent_sum=scalar(model, alignment),
                   auxiliary_alignment_bytes=scalar(model, weights.sum(), integer=True),
                   auxiliary_main_positions=len(selected),
                   auxiliary_reused_prefix_positions=reused_positions,
                   auxiliary_target_bytes=sum(map(len, targets)))
    return value, metrics

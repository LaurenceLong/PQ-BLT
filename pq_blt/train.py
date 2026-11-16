"""Train PQBLT on the assigned remote CUDA GPU."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--stop-at", type=int, default=2520)
    p.add_argument("--schedule-steps", type=int, default=2520)
    p.add_argument("--schedule-origin", type=int, default=None,
                   help="cumulative update where this schedule begins; inherit checkpoint, else 0")
    p.add_argument("--physical-group-merge", type=int, default=2)
    p.add_argument("--total-packing-targets", type=int, default=524288)
    from .settings import SPLIT2_ENABLED_PROBABILITY

    split = p.add_mutually_exclusive_group()
    split.add_argument("--split2", dest="split_probability", action="store_const",
                       const=SPLIT2_ENABLED_PROBABILITY,
                       help="enable document-sampled SPLIT2 auxiliary training (2%%)")
    split.add_argument("--split-probability", type=float, default=None,
                       help="default: 0 (off); inherit checkpoint setting on resume")
    p.add_argument("--split-seed", type=int, default=None)
    p.add_argument("--pinned-metadata", action="store_true",
                   help="opt in to experimental direct-pinned host metadata")
    p.add_argument("--resume", type=Path)
    p.add_argument("--eval-steps", default="")
    p.add_argument("--checkpoint-steps", default="500,1000,1500,2000,2520")
    p.add_argument("--hold-terminal-optimizer", action="store_true",
                   help="after the schedule horizon, retain the last optimizer LR/momentum/decay")
    p.add_argument("--skip-generation", action="store_true",
                   help="omit native continuation generation at an intermediate training stop")
    return p.parse_args()


def dump(out, name, value):
    (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def summary(sums):
    B = sums["bytes"]
    den = B * math.log(2)
    byte = sums["byte_nats"] / den
    native = sums["native_nats"] / den
    eob = sums["eob_nats"] / den
    result = dict(
        byte_ce_nats=sums["byte_nats"] / B,
        segmenter_byte_bpb=sums["segmenter_lm_nats"] / den,
        segmenter_ce_nats_per_target=sums["segmenter_lm_nats"]
        / max(1, sums["segmenter_lm_targets"]),
        segmenter_lm_targets=sums["segmenter_lm_targets"],
        ce_bpb=byte + native + eob,
        bpb=byte + native + eob,
        byte_bpb=byte,
        native_bpb=native,
        eob_bpb=eob,
        eob_accuracy=sums["eob_hits"] / max(1, sums["eob_targets"]),
        eob_targets=sums["eob_targets"],
        latent_relative_mse=(
            sums["latent_sum"] / sums["alignment_bytes"]
            if sums["alignment_bytes"]
            else None
        ),
        paid_calls_per_byte=sums["calls"] / B,
        bytes_per_block=B / sums["blocks"],
        byte_accuracy=sums["byte_hits"] / B,
        policy_entropy_bits=sums["policy_entropy_nats"]
        / max(1, sums["policy_decisions"])
        / math.log(2),
        policy_entropy_bits_per_payload_byte=sums["policy_entropy_nats"] / den,
        policy_decisions=sums["policy_decisions"],
        policy_advantage_rms_nats=math.sqrt(
            sums["policy_advantage_square"] / max(1, sums["policy_decisions"])
        ),
        policy_loo_advantage_rms_nats=math.sqrt(
            sums["policy_loo_advantage_square"] / max(1, sums["policy_decisions"])
        ),
        boundary_task_cost_nats_per_byte=sums["boundary_task_cost"] / B,
        policy_surrogate=sums["policy_surrogate"],
        actual_main_positions=sums["actual_main_positions"],
        padded_main_positions=sums["padded_main_positions"],
        logical_attention_pairs=sums["logical_attention_pairs"],
        padded_attention_pairs=sums["padded_attention_pairs"],
        split_original_blocks=sums["split_original_blocks"],
        split_eligible_blocks=sums["split_eligible_blocks"],
        split_added_blocks=sums["split_added_blocks"],
        split_realized_eligible_fraction=sums["split_added_blocks"] / max(1, sums["split_eligible_blocks"]),
        split_selected_documents=sums["split_selected_documents"],
        split_original_documents=sums["split_original_documents"],
        split_augmented_documents=sums["split_augmented_documents"],
        split_selected_document_fraction=sums["split_selected_documents"] / max(1, sums["split_original_documents"]),
        auxiliary_byte_nats_per_payload_byte=sums["auxiliary_byte_nats"] / B,
        auxiliary_eob_nats_per_payload_byte=sums["auxiliary_eob_nats"] / B,
        auxiliary_latent_mse=(sums["auxiliary_latent_sum"] / sums["auxiliary_alignment_bytes"]
                              if sums["auxiliary_alignment_bytes"] else None),
        auxiliary_main_positions=sums["auxiliary_main_positions"],
        auxiliary_target_bytes=sums["auxiliary_target_bytes"],
        auxiliary_reused_prefix_positions=sums["auxiliary_reused_prefix_positions"],
        auxiliary_prefix_vjp_calls=sums["auxiliary_prefix_vjp_calls"],
    )
    return result


def add(sums, v):
    for k in [
        "bytes",
        "segmenter_lm_nats",
        "segmenter_lm_targets",
        "byte_nats",
        "native_nats",
        "eob_nats",
        "eob_hits",
        "eob_targets",
        "latent_sum",
        "alignment_bytes",
        "calls",
        "blocks",
        "byte_hits",
        "actual_main_positions",
        "padded_main_positions",
        "logical_attention_pairs",
        "padded_attention_pairs",
        "objective_nats",
        "policy_entropy_nats",
        "policy_decisions",
        "policy_advantage_square",
        "policy_loo_advantage_square",
        "boundary_task_cost",
        "policy_surrogate",
        "boundaries",
        "word_interior",
        "whitespace_adjacent",
        "split_original_blocks",
        "split_eligible_blocks",
        "split_added_blocks",
        "split_original_documents",
        "split_selected_documents",
        "split_augmented_documents",
        "auxiliary_byte_nats",
        "auxiliary_eob_nats",
        "auxiliary_latent_sum",
        "auxiliary_alignment_bytes",
        "auxiliary_main_positions",
        "auxiliary_target_bytes",
        "auxiliary_reused_prefix_positions",
        "auxiliary_prefix_vjp_calls",
    ]:
        sums[k] = sums.get(k, 0) + v[k]


def main():
    a = parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    import torch
    from nanochat.common import compute_init
    from nanochat.tokenizer import get_tokenizer, get_token_bytes
    from nanochat.dataloader import (
        tokenizing_distributed_data_loader_with_state_bos_bestfit,
    )
    from pq_blt.data import document_slices
    from pq_blt.config import POLICY_DISCOUNT_GAMMA, TARGET_MAIN_RATE, RATE_BIAS_GAIN

    began = time.time()
    eval_steps = {int(value) for value in a.eval_steps.split(",") if value}
    checkpoint_steps = {int(value) for value in a.checkpoint_steps.split(",") if value}
    compute_init("cuda")
    torch.manual_seed(42)
    torch._dynamo.config.recompile_limit = 128
    torch._dynamo.config.accumulated_recompile_limit = 1024
    from pq_blt.model import PQBLT
    from pq_blt.checkpoint import resolve_model_config
    from pq_blt.host import configure_pinned_metadata
    from pq_blt.settings import SPLIT2_PROBABILITY, SPLIT2_SEED
    from pq_blt.cohort import generate_cohort
    from pq_blt.metrics import materialize
    from pq_blt.typed_packet_tables import release_after_sync

    resume_state = (torch.load(a.resume, map_location="cpu", mmap=True, weights_only=False)
                    if a.resume is not None else None)
    schedule_origin = (a.schedule_origin if a.schedule_origin is not None else
                       int((resume_state or {}).get("schedule_origin", 0)))
    inherited = resolve_model_config(resume_state) if resume_state is not None else {}
    defaults = dict(split_probability=SPLIT2_PROBABILITY, split_seed=SPLIT2_SEED)
    config = {key: (getattr(a, key) if getattr(a, key) is not None
                    else inherited.get(key, default)) for key, default in defaults.items()}
    configure_pinned_metadata(a.pinned_metadata)
    m = PQBLT(**config)
    m.runtime_optim["pinned_metadata"] = a.pinned_metadata
    runtime_optim = m.runtime_optim
    scale = math.sqrt(a.total_packing_targets / 524288)
    decay = 0.28 * scale
    groups_per_update = a.total_packing_targets // (2 * 2048)
    opt = m.setup_optimizer(
        0.02 * scale, 0.008 * scale, 0.3 * scale, 0.5 * scale, decay
    )
    history = []
    metrics = []
    sha = hashlib.sha256()
    train_bytes = 0
    tok = get_tokenizer()
    sizes = get_token_bytes(device="cpu")
    table = [
        tok.decode_single_token_bytes(i) if sizes[i] > 0 else b""
        for i in range(tok.get_vocab_size())
    ]
    vl = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tok, 1, 2048, "val", device="cpu"
    )
    val = []
    vsha = hashlib.sha256()
    for _ in range(16):
        x, y, _ = next(vl)
        vsha.update(x.numpy().tobytes())
        vsha.update(y.numpy().tobytes())
        val.extend(document_slices(x, y, table, tok.get_bos_token_id()))
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tok, 1, 2048, "train", device="cpu"
    )
    initial = hashlib.sha256()
    for name, value in m.state_dict().items():
        raw = (
            value.detach()
            .cpu()
            .contiguous()
            .reshape(-1)
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )
        initial.update(name.encode())
        initial.update(raw)
    start_step = parent_bytes = 0
    recovery = None
    if a.resume is not None:
        replay_started = time.time()
        state = resume_state
        resume_state = None
        m.load_state_dict(state["model"], strict=True)
        opt.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        parent_bytes = train_bytes = int(state["train_bytes"])
        history, metrics = (state["history"], state["metrics"])
        dump(
            out,
            "status.json",
            dict(
                state="running",
                phase="restore_data_position",
                step=start_step,
                total=a.stop_at,
            ),
        )
        replayed_rows = start_step * groups_per_update * 2
        for _ in range(replayed_rows):
            x, y, _ = next(loader)
            sha.update(x.numpy().tobytes())
            sha.update(y.numpy().tobytes())
        recovery = dict(
            checkpoint=str(a.resume),
            step=start_step,
            replayed_rows=replayed_rows,
            replayed_token_sha256=sha.hexdigest(),
            parent_token_sha256=state["train_token_sha256"],
            data_position_matches=sha.hexdigest() == state["train_token_sha256"],
            seconds=time.time() - replay_started,
        )
        dump(out, "recovery.json", recovery)
        if not recovery["data_position_matches"]:
            raise RuntimeError("Restored data order differs from the parent checkpoint")
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        if "split_rng_state" in state:
            m.split_rng.setstate(state["split_rng_state"])
        elif m.split_probability:
            # P3 parents predate the optional auxiliary RNG; their clean data
            # and torch RNG restore is unchanged, while SPLIT2 starts its seed.
            recovery["split_rng"] = "new optional stream from configured split seed"
        del state
        dump(out, "history.json", history)
        with (out / "metrics.jsonl").open("w") as stream:
            for row in metrics:
                stream.write(json.dumps(row) + "\n")
    dump(
        out,
        "opening.json",
        dict(
            pid=os.getpid(),
            started=began,
            architecture_name=m.architecture_name,
            architecture_alias=m.architecture_alias,
            implementation_revision=m.implementation_revision,
            model_config=m.model_config(),
            model_initial_sha256=initial.hexdigest(),
            endpoint_scorer="linear_plus_SwiGLU",
            endpoint_scorer_hidden=24,
            entropy_preserving_initialization=True,
            boundary_features=m.boundary_feature_names,
            boundary_policy_kind=m.boundary_policy_kind,
            boundary_audit_rule=m.boundary_audit_rule,
            boundary_action_space=m.boundary_action_space,
            rate_bias_direction=m.rate_bias_direction,
            parameters=sum((v.numel() for v in m.parameters())),
            trainable_parameters=sum(
                (v.numel() for v in m.parameters() if v.requires_grad)
            ),
            max_block_bytes=m.max_block_bytes,
            lm_head_classes=m.lm_head.out_features,
            eob_symbol="<|eob|>",
            eob_embedding=False,
            decoder_prefix="earlier_current_bytes_replace_prediction_suffix",
            training_mse=m.training_alignment_weight != 0.0,
            training_reconstruction=False,
            training_decoder_execution=(
                "depth_stages_active_rows"
                if m.depth_decoder
                else "shared_exact_ragged_causal_q_and_row_kv"
            ),
            learned_start_parameter=False,
            main_width=768,
            main_depth=12,
            segmenter_width=m.segmenter_width,
            segmenter_depth=m.segmenter_depth,
            byte_embedding_width=48,
            decoder_width=m.decoder.width,
            decoder_depth=m.decoder_depth,
            encoder_depth=m.encoder_depth,
            cross_query_heads=4,
            cross_output_heads=2,
            cross_kv_heads=2,
            cross_head_width=(
                64 if m.depth_decoder else m.decoder.width // m.decoder.heads
            ),
            differential_lambda="sigmoid_token_head_projection",
            differential_gqa_pairing="adjacent_query_heads_share_KV",
            decoder_memory_readout=m.decoder_memory_readout,
            decoder_memory_slots=getattr(m.decoder, "latent_memory_slots", 16)
            * (2 if m.previous_block_in_kv else 1),
            cross_key_value_projection=getattr(
                m.decoder,
                "cross_key_value_projection",
                (
                    [48, 256]
                    if m.depth_decoder
                    else [m.decoder.width, 2 * m.decoder.width]
                ),
            ),
            cross_key_value_projection_count=(
                m.decoder.attention_stages
            ),
            main_forwards_per_physical_group=1,
            decoder_forwards_per_physical_group=m.decoder.decode_stages,
            lm_head_count=1,
            length_head_count=0,
            segmentation=m.boundary_policy_kind
            + "_train_"
            + m.boundary_audit_rule
            + "_audit",
            boundary_head_count=1,
            boundary_head_parameters=sum(
                (p.numel() for p in m.segmenter.boundary_head.parameters())
            ),
            boundary_call_cost_nats=0.2,
            target_main_rate=TARGET_MAIN_RATE,
            **m.boundary_coefficients(),
            rate_bias_gain=RATE_BIAS_GAIN,
            boundary_policy_lr=0.001,
            boundary_logq_weight=0.0,
            policy_discount_gamma=POLICY_DISCOUNT_GAMMA,
            boundary_features_gradient="detached",
            policy_reward="generation_eob" + "_plus_logical_call_cost",
            policy_baseline="GDN_future_symbol_NLL_plus_leave_one_document_out_residual_rate",
            lm_ce_weight=1.0,
            eob_counted_in_lm_ce=True,
            segmenter_ce_weight=1.0,
            native_packing_targets_per_update=a.total_packing_targets,
            native_sequence_length=2048,
            physical_group_merge=a.physical_group_merge,
            groups_per_update=groups_per_update,
            schedule_steps=a.schedule_steps,
            schedule_origin=schedule_origin,
            hold_terminal_optimizer=a.hold_terminal_optimizer,
            initial_optimizer_scalars=[{k: g[k] for k in ("kind", "lr", "initial_lr", "momentum", "weight_decay") if k in g}
                                       for g in opt.param_groups],
            start_step=start_step,
            recovery=recovery,
            terminal_step=a.stop_at,
            val_token_sha256=vsha.hexdigest(),
            runtime_optim=runtime_optim,
            dtype="bfloat16",
            torch_version=str(torch.__version__),
            cache_ownership_policy="aot.donated_buffer=0"
        ),
    )

    @torch.no_grad()
    def evaluate(step):
        m.eval()
        sums = {}
        hist = [0] * m.max_block_bytes
        position_nats = [0.0] * m.max_block_bytes
        position_count = [0] * m.max_block_bytes
        history_length_counts = [0] * m.max_block_bytes
        entropies = []
        for j in range(0, len(val), 2):
            _, v = m.forward_documents(val[j : j + 2], details=True)
            add(sums, v)
            hist = [x + y for x, y in zip(hist, v["histogram"])]
            position_nats = [
                x + y for x, y in zip(position_nats, v["byte_nats_by_position"])
            ]
            position_count = [
                x + y for x, y in zip(position_count, v["byte_count_by_position"])
            ]
            if history_length_counts:
                history_length_counts = [
                    x + y
                    for x, y in zip(history_length_counts, v["history_length_counts"])
                ]
            entropies.append(v["next_byte_entropy_bits"])
        row = dict(
            event="validation",
            step=step,
            architecture=m.architecture_alias,
            termination="eob_or_cap16",
            call_price_nats=float(m.boundary_call_cost),
            byte_nats_by_position=position_nats,
            byte_count_by_position=position_count,
            **summary(sums),
            segmentation=dict(
                length_histogram=hist,
                maximum_bin_mass=max(hist) / sum(hist),
                policy_entropy_bits=sums["policy_entropy_nats"]
                / max(1, sums["policy_decisions"])
                / math.log(2),
                predictive_entropy_bits=sum(entropies) / len(entropies),
                entropy_kind="next_byte_predictive_entropy_not_action_policy_entropy",
                boundaries=sums["boundaries"],
                word_interior=sums["word_interior"],
                whitespace_adjacent=sums["whitespace_adjacent"],
            ),
            costs=sums,
            note="Selected normalized block-path NLL per payload byte; includes native and EOB likelihood. Not exact marginal text NLL or strict byte-prefix BPB. No auxiliary terms in bpb. Training samples the "
            + m.boundary_policy_kind
            + " proposal; audit uses "
            + m.boundary_audit_rule
            + "; EOB stop probability uses the actual generated block prefix."
        )
        if history_length_counts:
            row["history_prefix_length_counts"] = history_length_counts
        history.append(row)
        dump(out, "history.json", history)
        print(json.dumps(row), flush=True)
        m.train()

    if a.resume is None:
        dump(
            out,
            "status.json",
            dict(state="running", phase="initial_validation", step=0, total=a.stop_at),
        )
        evaluate(0)
    torch.cuda.reset_peak_memory_stats()

    def save_training_state(name, completed):
        torch.save(
            dict(
                model=m.state_dict(),
                model_config=m.model_config(),
                optimizer=opt.state_dict(),
                step=completed,
                history=history,
                metrics=metrics,
                train_bytes=train_bytes,
                train_token_sha256=sha.hexdigest(),
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
                split_rng_state=m.split_rng.getstate(),
                schedule_steps=a.schedule_steps,
                schedule_origin=schedule_origin,
                model_preset=m.architecture_alias,
                boundary_policy_kind=m.boundary_policy_kind,
                implementation_revision=m.implementation_revision,
                boundary_reward="generation_eob",
                boundary_features_gradient="detached",
                boundary_logq_weight=0.0,
                policy_discount_gamma=POLICY_DISCOUNT_GAMMA,
                target_main_rate=TARGET_MAIN_RATE,
                rate_bias_gain=RATE_BIAS_GAIN,
                policy_baseline="GDN_future_symbol_NLL_plus_leave_one_document_out_residual_rate",
                max_block_bytes=m.max_block_bytes,
                native_packing_targets_per_update=a.total_packing_targets,
                decoder_memory_readout=m.decoder_memory_readout,
            ),
            out / (name + ".partial"),
        )
        os.replace(out / (name + ".partial"), out / name)

    train_seconds = 0.0
    peak = peak_reserved = 0
    profile_position_entropy = os.environ.get("PQBLT_PROFILE_POSITION_ENTROPY") == "1"
    for step in range(start_step, a.stop_at):
        clock = time.time()
        if profile_position_entropy and step == 384:
            m.position_entropy_totals = torch.zeros(
                (2, m.max_block_bytes), device=m.device, dtype=torch.float64
            )
        rate_bias_used = float(m.boundary_rate_bias)
        groups = []
        B = 0
        for _ in range(groups_per_update):
            docs = []
            for _ in range(2):
                x, y, _ = next(loader)
                sha.update(x.numpy().tobytes())
                sha.update(y.numpy().tobytes())
                docs.extend(document_slices(x, y, table, tok.get_bos_token_id()))
            groups.append(docs)
            B += sum((len(v) for v, _ in docs))
        sums = {}
        hist = [0] * m.max_block_bytes
        deferred_records = []
        for group_index in range(0, len(groups), a.physical_group_merge):
            logical = groups[group_index : group_index + a.physical_group_merge]
            docs = [document for group_docs in logical for document in group_docs]
            b = sum((len(v) for v, _ in docs))
            loss, v = m.forward_documents(docs)
            auxiliary_plan = m._split_auxiliary_plan
            m._split_auxiliary_plan = None
            # Retain the clean Main graph only when a selected document needs
            # its cached K/V VJP. No clean/auxiliary forward is replayed.
            (loss * b / B).backward(retain_graph=auxiliary_plan is not None)
            del loss
            # Preserve P3's encoder-gradient ownership across compiled calls.
            for parameter in m.encoder.parameters():
                if parameter.grad is not None:
                    parameter.grad = parameter.grad.clone()
            if auxiliary_plan is not None:
                from .split_auxiliary import auxiliary_chunks, backward_cached_prefix

                for auxiliary, auxiliary_metrics in auxiliary_chunks(m, auxiliary_plan):
                    # Sum gradients into the SAME update and original batch B.
                    # Weights remain fixed until all groups/chunks are finished.
                    (auxiliary / B).backward()
                    v["objective_nats"] = v["objective_nats"] + auxiliary.detach()
                    for key, observation in auxiliary_metrics.items():
                        v[key] = v[key] + observation
                    del auxiliary, auxiliary_metrics
                backward_cached_prefix(m, auxiliary_plan)
                v["auxiliary_prefix_vjp_calls"] += 1
            del auxiliary_plan
            deferred_records.append(dict(metrics=v))
            hist = [x + y for x, y in zip(hist, v["histogram"])]
        horizon = a.schedule_steps
        schedule_step = step - schedule_origin
        warmdown = round(0.65 * horizon)
        flat = horizon - warmdown
        mult = (
            (schedule_step + 1) / 40
            if schedule_step < 40
            else 1.0 if schedule_step <= flat else (horizon - schedule_step) / warmdown * 0.95 + 0.05
        )
        momentum = (
            0.85 + 0.12 * schedule_step / 400
            if schedule_step < 400
            else 0.97 - 0.07 * max(0, schedule_step - flat) / warmdown
        )
        if not (a.hold_terminal_optimizer and schedule_step >= horizon):
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * mult
                if group["kind"] == "muon":
                    group["momentum"] = momentum
                    group["weight_decay"] = (
                        decay * 0.5 * (1 + math.cos(math.pi * schedule_step / horizon))
                    )
        if m.depth_decoder:
            for parameter in m.decoder.parameters():
                if parameter.grad is None:
                    parameter.grad = torch.zeros_like(parameter)
        opt.step()
        m.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        release_after_sync(m)
        materialize(deferred_records)
        for record in deferred_records:
            add(sums, record["metrics"])
        actual_main_rate = sums["actual_main_positions"] / B
        bias_delta = 0.0
        if TARGET_MAIN_RATE > 0:
            bias_delta = (
                RATE_BIAS_GAIN
                * m.rate_bias_direction
                * math.log(TARGET_MAIN_RATE / actual_main_rate)
            )
            m.boundary_rate_bias.add_(bias_delta)
        next_rate_bias = rate_bias_used + bias_delta
        dt = time.time() - clock
        train_seconds += dt
        train_bytes += B
        values = summary(sums)
        if not math.isfinite(
            values["ce_bpb"]
            + values["segmenter_ce_nats_per_target"]
            + values["policy_surrogate"]
        ):
            raise FloatingPointError("Nonfinite real training objective")
        row = dict(
            event="train",
            step=step + 1,
            schedule_origin=schedule_origin,
            schedule_step=schedule_step + 1,
            schedule_lr_multiplier=mult,
            muon_lr=next(g["lr"] for g in opt.param_groups if g["kind"] == "muon"),
            architecture=m.architecture_alias,
            termination="eob_or_cap16",
            **values,
            call_price_nats=m.boundary_call_cost,
            boundary_rate_bias_logit=rate_bias_used,
            next_boundary_rate_bias_logit=next_rate_bias,
            policy_discount_gamma=POLICY_DISCOUNT_GAMMA,
            **m.boundary_coefficients(),
            actual_main_rate=actual_main_rate,
            target_main_rate=TARGET_MAIN_RATE,
            length_histogram=hist,
            seconds=dt,
            payload_bytes=B
        )
        if step == start_step:
            row["optimizer_group_scalars"] = [
                {k:g[k] for k in ("kind", "lr", "initial_lr", "momentum", "weight_decay") if k in g}
                for g in opt.param_groups
            ]
            row["profile_optimization_audits"] = {
                name: getattr(m, name, None)
                for name in (
                    "writer_layout_audit",
                    "credit_layout_audit",
                    "credit_suffix_audit",
                    "credit_vector_audit",
                    "history_policy_audit",
                    "shared_packed_audit",
                    "packed_loss_credit_audit",
                )
            }
            if m.depth_decoder:
                row["depth_active_rows_first_group"] = m.decoder.first_active_rows
        metrics.append(row)
        if profile_position_entropy and step == 399:
            sums_bits, counts = m.position_entropy_totals.tolist()
            m.position_entropy_totals = None
            dump(
                out,
                "position-entropy.json",
                dict(
                    updates=[385, 400],
                    weights_before_updates=[384, 399],
                    source="training segmenter next-symbol entropy at the preceding byte",
                    document_initial_bytes_excluded=True,
                    entropy_sums_bits=sums_bits,
                    counts=[int(count) for count in counts],
                ),
            )
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        dump(
            out,
            "status.json",
            dict(
                state="running",
                step=step + 1,
                total=a.stop_at,
                ce_bpb=values["ce_bpb"],
                seconds=time.time() - began,
            ),
        )
        print(json.dumps(row), flush=True)
        peak = max(peak, torch.cuda.max_memory_allocated())
        peak_reserved = max(peak_reserved, torch.cuda.max_memory_reserved())
        if step + 1 in eval_steps or step + 1 == a.stop_at:
            evaluate(step + 1)
            torch.cuda.reset_peak_memory_stats()
        if step + 1 in checkpoint_steps:
            name = ("training-state.pt" if step + 1 == a.stop_at else
                    f"training-state-step{step + 1}.pt")
            save_training_state(name, step + 1)
    process_seconds = time.time() - began
    dump(
        out,
        "result.json",
        dict(
            state="training_complete",
            architecture=m.architecture_alias,
            termination="eob_or_cap16",
            updates=a.stop_at,
            start_step=start_step,
            new_updates=a.stop_at - start_step,
            recovery=recovery,
            history=history,
            parameters=sum((v.numel() for v in m.parameters())),
            training_seconds=train_seconds,
            training_process_seconds=process_seconds,
            training_peak_allocated_bytes=peak,
            training_peak_reserved_bytes=peak_reserved,
            seconds=time.time() - began,
            train_payload_bytes=train_bytes,
            new_train_payload_bytes=train_bytes - parent_bytes,
            train_token_sha256=sha.hexdigest(),
            val_token_sha256=vsha.hexdigest(),
            boundary_reward="generation_eob",
            boundary_policy_kind=m.boundary_policy_kind,
            boundary_logq_weight=0.0,
            policy_discount_gamma=POLICY_DISCOUNT_GAMMA,
            target_main_rate=TARGET_MAIN_RATE,
            rate_bias_gain=RATE_BIAS_GAIN,
            policy_baseline="GDN_future_symbol_NLL_plus_leave_one_document_out_residual_rate",
            boundary_features_gradient="detached",
            note="PQBLT uses the P3 progressive768 three-query learned-fusion decoder with post SwiGLU. SPLIT2 is optional and its actual probability is recorded in model_config/opening. When enabled, original-history queries batch up to512 positions with immediate backward and one Main-only cache VJP, without prefix forward replay. Weights stay fixed until one optimizer update after all physical groups. Auxiliary Decoder reads known-fragment plus predicted-fragment slots. Audit uses "
            + m.boundary_audit_rule
            + "; generation uses prefix-conditioned EOB stopping with deterministic16-bytecap. Actor features and advantages remain stopped; bpb includes ordinary bytes, EOB and document-native NLL; auxiliary losses are excluded. Selected-partition cost, not boundary-marginal text probability.",
        ),
    )
    cfg = json.loads(
        (
            Path(__file__).resolve().parent / "resources/generation_topics12.json"
        ).read_text()
    )
    if not a.skip_generation:
        generate_cohort(m, cfg, out, a.stop_at)
    result = json.loads((out / "result.json").read_text())
    result.update(state="complete", seconds=time.time() - began)
    dump(out, "result.json", result)
    dump(
        out,
        "status.json",
        dict(
            state="complete",
            step=a.stop_at,
            total=a.stop_at,
            completed_cases=0 if a.skip_generation else cfg["outputs_per_model"],
        ),
    )


if __name__ == "__main__":
    main()

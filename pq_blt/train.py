"""Train PQ-BLT on a CUDA GPU."""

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
    p.add_argument("--physical-group-merge", type=int, default=2)
    p.add_argument("--total-packing-targets", type=int, default=524288)
    checkpoint = p.add_mutually_exclusive_group()
    checkpoint.add_argument("--resume", type=Path, help="Restore the original optimizer and data cursor")
    checkpoint.add_argument("--init-from", type=Path, help="Start a new data stream from Guided D12 weights")
    p.add_argument("--eval-steps", default="100,250,500,750,1000,1250,1500,1750,2000,2250,2520")
    p.add_argument("--checkpoint-steps", default="500,1000,1500,2000,2520")
    p.add_argument("--schedule-origin", type=int)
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
    )
    for key in ("original_bpe_tokens", "oversized_bpe_tokens", "cap_extra_blocks"):
        if key in sums:
            result[key] = sums[key]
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
    ]:
        sums[k] = sums.get(k, 0) + v[k]
    for key in ("original_bpe_tokens", "oversized_bpe_tokens", "cap_extra_blocks"):
        if key in v:
            sums[key] = sums.get(key, 0) + v[key]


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
    from .checkpoint import guide_tokenizer_sha256, packing_tokenizer_sha256, resolve_model_config
    from .config import POLICY_DISCOUNT_GAMMA
    from .native_bpe_boundaries import document_slices, reference_main_positions
    from .p3_guided_gain import AdaptiveGuidedGain, GAINS
    from .settings import GUIDED_BETA_MAX, GUIDED_TARGET_MAIN_RATE

    TARGET_MAIN_RATE = GUIDED_TARGET_MAIN_RATE
    RATE_BIAS_GAIN = GAINS[0]
    adaptive_gain = AdaptiveGuidedGain()

    began = time.time()
    checkpoint_steps = {int(value) for value in a.checkpoint_steps.split(",") if value}
    eval_steps = {int(value) for value in a.eval_steps.split(",") if value} | checkpoint_steps
    compute_init("cuda")
    torch.manual_seed(42)
    torch._dynamo.config.recompile_limit = 128
    torch._dynamo.config.accumulated_recompile_limit = 1024
    from .model import PQBLT
    from pq_blt.metrics import materialize
    from pq_blt.typed_packet_tables import release_after_sync

    tokenizer_digests = dict(packing_tokenizer_sha256=packing_tokenizer_sha256(),
                             guide_tokenizer_sha256=guide_tokenizer_sha256())
    m = PQBLT()
    if a.init_from is not None:
        state = torch.load(a.init_from, map_location="cpu", mmap=True, weights_only=False)
        resolve_model_config(state)
        m.load_state_dict(state["model"], strict=True)
        del state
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
    base_initial = hashlib.sha256()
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
        if not name.startswith("decoder.pre_token_mix."):
            base_initial.update(name.encode())
            base_initial.update(raw)
    start_step = parent_bytes = 0
    schedule_origin = a.schedule_origin or 0
    recovery = None
    if a.resume is not None:
        replay_started = time.time()
        state = torch.load(a.resume, map_location="cpu", mmap=True, weights_only=False)
        resolve_model_config(state)
        for name, digest in tokenizer_digests.items():
            if state.get(name) != digest:
                raise ValueError(f"Exact resume requires matching {name}")
        if state["native_packing_targets_per_update"] != a.total_packing_targets:
            raise ValueError("Resume requires the checkpoint packing batch size")
        if state["physical_group_merge"] != a.physical_group_merge:
            raise ValueError("Resume requires the checkpoint physical group merge")
        m.load_state_dict(state["model"], strict=True)
        opt.load_state_dict(state["optimizer"])
        adaptive_gain = AdaptiveGuidedGain(**state["guided_adaptive_gain"])
        start_step = int(state["step"])
        if a.schedule_origin is None:
            schedule_origin = state["schedule_origin"]
        if schedule_origin > start_step:
            raise ValueError("Schedule origin is after the resumed checkpoint")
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
        del state
        dump(out, "history.json", history)
        with (out / "metrics.jsonl").open("w") as stream:
            for row in metrics:
                stream.write(json.dumps(row) + "\n")
    if not 0 <= schedule_origin <= start_step < a.stop_at <= schedule_origin + a.schedule_steps:
        raise ValueError("Stopping update or schedule origin is out of range")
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
            **tokenizer_digests,
            model_initial_sha256=initial.hexdigest(),
            base_model_initial_sha256=base_initial.hexdigest(),
            endpoint_scorer="residual272-bottleneck64-pair64",
            endpoint_scorer_hidden=272,
            boundary_beta_initial=float(m.boundary_rate_bias),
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
            decoder_prefix="generated_prefix_and_previous_block_latent",
            training_mse=m.training_alignment_weight != 0.0,
            training_reconstruction=False,
            training_decoder_execution="depth_stages_active_rows",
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
            cross_head_width=64,
            differential_lambda="sigmoid_token_head_projection",
            differential_gqa_pairing="adjacent_query_heads_share_KV",
            decoder_memory_readout=m.decoder_memory_readout,
            decoder_memory_slots=runtime_optim["decoder_memory_slots"],
            cross_key_value_projection=m.decoder.cross_key_value_projection,
            cross_key_value_projection_count=m.decoder.attention_stages,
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
            boundary_call_cost_nats=m.boundary_call_cost,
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
            actual_main_rate=sums["actual_main_positions"] / sums["bytes"],
            beta=float(m.boundary_rate_bias),
            **({"bpe_reference_main_rate": reference_main_positions(val, m.max_block_bytes)
               / sums["bytes"], "target_main_rate": TARGET_MAIN_RATE}),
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
            note="Selected normalized block-path NLL per payload byte; includes native and EOB likelihood. Not exact marginal text NLL or strict byte-prefix BPB. No auxiliary terms in bpb. Block routing uses "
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
                **tokenizer_digests,
                optimizer=opt.state_dict(),
                step=completed,
                history=history,
                metrics=metrics,
                train_bytes=train_bytes,
                train_token_sha256=sha.hexdigest(),
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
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
                guided_adaptive_gain=vars(adaptive_gain).copy(),
                policy_baseline="GDN_future_symbol_NLL_plus_leave_one_document_out_residual_rate",
                max_block_bytes=m.max_block_bytes,
                native_packing_targets_per_update=a.total_packing_targets,
                physical_group_merge=a.physical_group_merge,
                decoder_memory_readout=m.decoder_memory_readout,
            ),
            out / (name + ".partial"),
        )
        os.replace(out / (name + ".partial"), out / name)

    train_seconds = 0.0
    peak = peak_reserved = 0
    for step in range(start_step, a.stop_at):
        clock = time.time()
        rate_bias_used = float(m.boundary_rate_bias)
        call_price_used = m.boundary_call_cost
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
            (loss * b / B).backward()
            for parameter in m.encoder.parameters():
                if parameter.grad is not None:
                    parameter.grad = parameter.grad.clone()
            deferred_records.append(dict(metrics=v))
            hist = [x + y for x, y in zip(hist, v["histogram"])]
        schedule_step = step - schedule_origin
        horizon = a.schedule_steps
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
        bpe_positions = sum(reference_main_positions(docs, m.max_block_bytes) for docs in groups)
        bpe_main_rate = bpe_positions / B
        direction = int(bpe_main_rate > actual_main_rate) - int(bpe_main_rate < actual_main_rate)
        gain_used = adaptive_gain.gain
        bias_delta = gain_used * direction * math.log(TARGET_MAIN_RATE / actual_main_rate)
        m.boundary_rate_bias.add_(bias_delta).clamp_(0.0, GUIDED_BETA_MAX)
        next_rate_bias = float(m.boundary_rate_bias)
        gain_observation = adaptive_gain.observe(
            payload_bytes=B, bpe_positions=bpe_positions, actual_positions=sums["actual_main_positions"],
            beta=next_rate_bias, target=TARGET_MAIN_RATE, cap=GUIDED_BETA_MAX,
        )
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
            architecture=m.architecture_alias,
            termination="eob_or_cap16",
            **values,
            call_price_nats=call_price_used,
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
        row["bpe_reference_main_rate"] = bpe_main_rate
        row["guided_rate_direction"] = direction
        row["guided_rate_feedback_delta"] = next_rate_bias - rate_bias_used
        row["guided_gain_used"] = gain_used
        row["guided_gain_next"] = adaptive_gain.gain
        if gain_observation is not None:
            row["guided_gain_window"] = gain_observation
        if step == start_step:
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
            if step + 1 != a.stop_at and step + 1 in checkpoint_steps:
                # Checkpoint cadence is separate from metric validation cadence.
                save_training_state(f"training-state-step{step + 1}.pt", step + 1)
    save_training_state("training-state.pt", a.stop_at)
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
            note="One causal GDN pass, one Main forward and one ordinary backward per physical group. The differential cross reader uses three 256d predicted-memory slots and adjacent dual-query heads with shared KV. Audit uses "
            + m.boundary_audit_rule
            + "; generation uses prefix-conditioned EOB stopping with deterministic16-bytecap. Actor features and advantages remain stopped; bpb includes ordinary bytes, EOB and document-native NLL; auxiliary losses are excluded. Selected-partition cost, not boundary-marginal text probability.",
        ),
    )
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
            completed_cases=0,
        ),
    )


if __name__ == "__main__":
    main()

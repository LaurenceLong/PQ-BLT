"""CD-BLT: byte-latent language modeling with consumptive decoding."""

import random
from types import MethodType
import torch
from torch import nn
from torch.nn import functional as F
from nanochat.common import COMPUTE_DTYPE
from nanochat.gpt import Linear
from .config import BASE_VOCAB, BOS, MAX_BLOCK_BYTES
from .initialization import seeded, projection_offset, make_lm_head
from .layers import BlockEncoder, CausalGDNStack, initialize_linear
from .main import NanoChatLatentTrunk
from .segmenter import SwiGLUWindowSegmenter, install_window_segmenter
from .host import host_tensor
from .losses import forward_documents
from .optimizer import setup_optimizer, extra_optimizer_groups as baseline_extra_groups
from .runtime import install_aten, install_vector_chunk_indices
from .decoder import DepthByteDecoder
from .settings import SPLIT2_PROBABILITY, SPLIT2_SEED


class DV13(nn.Module):
    architecture_name = "cd-blt"
    architecture_alias = "DV13"
    implementation_revision = "13.2.0"
    open_last_block_inference = True
    packed_training_loss = depth_decoder = previous_block_in_kv = True
    previous_prediction_in_kv = encoder_reads_host_lengths = False
    boundary_feature_names = ("RMS_GDN_state_256", "next_symbol_entropy_bits")
    boundary_policy_kind = "window"
    boundary_audit_rule = "offline_window_argmax"
    boundary_action_space = "categorical_lengths_up_to_16"
    rate_bias_direction = -1.0
    training_alignment_weight = 0.25
    decoder_memory_readout = "three_current_state_queries_fixed_previous_and_prediction_kv"
    io_width, segmenter_width, segmenter_depth = (48, 256, 4)
    decoder_width, decoder_depth, encoder_depth, max_block_bytes = (256, 16, 2, 16)
    defer_training_metrics = True
    latent_kind = "projected768_concat16x48_lookup_embeddings"
    encoder_name = "fixed_identity_plus_swiglu768_residual"
    setup_optimizer = setup_optimizer

    def __init__(self, split_probability=SPLIT2_PROBABILITY, split_seed=SPLIT2_SEED):
        super().__init__()
        if not 0.0 <= split_probability <= 1.0:
            raise ValueError("split_probability must be between 0 and 1")
        self.split_probability, self.split_seed = split_probability, split_seed
        self.split_rng = random.Random(split_seed)
        self.split_group_metrics = {}
        with seeded(42):
            self.main = NanoChatLatentTrunk()
        with seeded(20261122):
            self.segmenter = SwiGLUWindowSegmenter(CausalGDNStack(256))
        with seeded(20261104):
            self.encoder = BlockEncoder()
        with seeded(2026110901):
            self.decoder = DepthByteDecoder()
        with seeded(20261130):
            self.prediction = Linear(768, 768, bias=False)
            nn.init.eye_(self.prediction.weight)
        self.lm_head = make_lm_head()
        with seeded(20261128):
            self.byte_embedding = nn.Embedding(BASE_VOCAB, 48)
            nn.init.normal_(self.byte_embedding.weight, std=0.8)
        with seeded(20261127):
            projection_offset()
            self.shared_byte_projection = Linear(48, 256, bias=False)
            initialize_linear(self.shared_byte_projection)
        self.boundary_call_cost = 0.2
        self.register_buffer("boundary_rate_bias", torch.tensor(0.0))
        self.cuda()
        import torch._functorch.config as compiler_config
        import torch.compiler.config as cache_config

        compiler_config.donated_buffer = False
        policy = "aot.donated_buffer=0"
        tag = cache_config.cache_key_tag
        if policy not in tag.split("|"):
            cache_config.cache_key_tag = f"{tag}|{policy}" if tag else policy
        self.encode_call = torch.compile(self.encoder.forward, dynamic=True)
        self.runtime_optim = dict(
            metadata_aliases=install_vector_chunk_indices(),
            depth_decoder=True,
            decoder_weight_period=16,
            decoder_bytes_per_layer_call=1,
            wenc_skip="fixed_identity",
            training_alignment_weight=0.25,
            alignment_target_stop_gradient=True,
            alignment_history_through_main=True,
            direct_history_generation_gradient=True,
            decoder_memory_slots=6,
            alignment_source="raw_wpred_prediction",
            total_decoder_compute_layers=16,
            progressive_replacement=True,
            query_token_count=3,
            query_projection=True,
            progressive_swiglu_hidden=768,
            decoder_post_swiglu=True,
            stage_weight_sharing=False,
            split_probability=split_probability,
            split_seed=split_seed,
            split_policy_credit="clean_path_only_auxiliary_gradient_isolated",
            split_auxiliary="clean_prefix_plus_fragment1_predict_fragment2",
            split_auxiliary_weight=1.0,
            split_sampling_unit="original_document_slice_bernoulli_clean_plus_aux",
            split_auxiliary_execution="live_clean_layer_KV_reuse_512query_chunks_Mainonly_prefixVJP_one_update",
            split_auxiliary_attention="shared_prefix_SDPA_explicit_ancestry_window_plus_own_query_only",
            split_auxiliary_shared_parameters="detached_embedding_projection_lmhead",
        )
        install_aten(self)
        self.forward_documents = MethodType(forward_documents, self)
        install_window_segmenter(self)
        from .packet_tables import install as install_tables
        from .typed_packet_tables import install as install_typed

        install_tables(self)
        install_typed(self)
        self.reuse_writer_targets = True
        self.writer_target_statistics = dict(seeded_tables=0, seeded_rows=0)

    @torch.no_grad()
    def sample_block(
        self, predicted, temperature=0.0, previous=(BOS,), previous_latent=None
    ):
        return self.decoder.sample_block(
            predicted[None], self.embed, self.lm_logits, temperature, previous_latent
        )

    def model_config(self):
        return dict(architecture="dv13",
                    split_probability=self.split_probability, split_seed=self.split_seed)

    @torch.no_grad()
    def generate(self, prompt, max_new_bytes=96, temperature=0.0, max_blocks=32):
        from .generation import generate

        return generate(self, prompt, max_new_bytes, temperature, max_blocks)

    @property
    def device(self):
        return self.byte_embedding.weight.device

    def embed(self, ids):
        return self.byte_embedding(ids).to(COMPUTE_DTYPE)

    def embed_decoder(self, ids):
        return self.shared_byte_projection(self.embed(ids))

    def extra_embedding_parameters(self):
        return [self.byte_embedding.weight]

    def boundary_coefficients(self):
        head = self.segmenter.boundary_head
        return dict(
            boundary_swiglu_output_l2=float(head.output.weight.detach().norm()),
            boundary_swiglu_gate_l2=float(head.gate.weight.detach().norm()),
            boundary_linear_entropy_weight=float(head.linear.weight[0, -1].detach()),
        )

    def extra_optimizer_groups(self, scalar_lr):
        return baseline_extra_groups(self, scalar_lr) + [
            dict(
                kind="adamw",
                params=list(self.segmenter.boundary_head.parameters()),
                lr=0.001,
                betas=(0.8, 0.95),
                eps=1e-10,
                weight_decay=0.0,
            )
        ]

    def encode_blocks(self, packets):
        lengths_host = [len(p) for p in packets]
        lengths = host_tensor(lengths_host, device=self.device)
        ids = host_tensor(
            [list(p) + [0] * (MAX_BLOCK_BYTES - len(p)) for p in packets],
            device=self.device,
        )
        return self.encode_from_table(ids, lengths, lengths_host)

    def encode_from_table(self, ids, lengths, lengths_host):
        embedded = self.embed(ids.flatten()).reshape(
            len(ids), self.max_block_bytes, self.io_width
        )
        if self.encoder_reads_host_lengths:
            return self.encode_call(embedded, lengths, lengths_host)
        return self.encode_call(embedded, lengths)

    def lm_logits(self, features):
        if features.size(-1) != self.lm_head.in_features:
            weight = self.lm_head.weight[:, : features.size(-1)]
            return F.linear(features, weight.to(features.dtype)).float()
        return self.lm_head(features).float()


# Preserve the established adapter/import name; DV13 is the only architecture.
CDBLT = DV13

"""AdamW for embeddings/readout/scalars; shape-grouped Muon for model matrices."""

from nanochat.optim import MuonAdamW


def setup_optimizer(
    self, matrix_lr, unembedding_lr, embedding_lr, scalar_lr, weight_decay
):
    heads = [self.lm_head.weight]
    heads = [p for p in heads if p.requires_grad]
    history = self.segmenter.context_encoder
    history_embeddings = history.embedding_parameters()
    extra_embeddings = self.extra_embedding_parameters()
    embeddings = [
        p
        for p in [] + history_embeddings + extra_embeddings
        if p is not None and p.requires_grad
    ]
    used = {id(p) for p in heads + embeddings}
    extra_groups = self.extra_optimizer_groups(scalar_lr)
    used.update((id(p) for group in extra_groups for p in group["params"]))
    small = [
        p
        for name, p in self.named_parameters()
        if p.requires_grad
        and id(p) not in used
        and (p.ndim < 2 or name.endswith("dt_bias"))
    ]
    used.update((id(p) for p in small))
    matrices = [p for p in self.parameters() if p.requires_grad and id(p) not in used]
    groups = [
        dict(
            kind="adamw",
            params=heads,
            lr=unembedding_lr,
            betas=(0.8, 0.96),
            eps=1e-10,
            weight_decay=0.01,
        ),
        dict(
            kind="adamw",
            params=embeddings,
            lr=embedding_lr,
            betas=(0.8, 0.995),
            eps=1e-10,
            weight_decay=0.001,
        ),
        dict(
            kind="adamw",
            params=small,
            lr=scalar_lr,
            betas=(0.8, 0.95),
            eps=1e-10,
            weight_decay=0.0,
        ),
    ]
    groups.extend(extra_groups)
    for shape in sorted({tuple(p.shape) for p in matrices}):
        groups.append(
            dict(
                kind="muon",
                params=[p for p in matrices if tuple(p.shape) == shape],
                lr=matrix_lr,
                momentum=0.95,
                ns_steps=5,
                beta2=0.9,
                weight_decay=weight_decay,
            )
        )
    opt = MuonAdamW(groups)
    for group in opt.param_groups:
        group["initial_lr"] = group["lr"]
    return opt


def extra_optimizer_groups(self, scalar_lr):
    return [
        dict(
            kind="adamw",
            params=[self.main.resid_lambdas],
            lr=0.01 * scalar_lr,
            betas=(0.8, 0.95),
            eps=1e-10,
            weight_decay=0.05,
        ),
        dict(
            kind="adamw",
            params=[self.main.x0_lambdas],
            lr=scalar_lr,
            betas=(0.96, 0.95),
            eps=1e-10,
            weight_decay=0.0,
        ),
        dict(
            kind="adamw",
            params=[
                self.main.smear_gate.weight,
                self.main.smear_lambda,
                self.main.backout_lambda,
            ],
            lr=0.4 * scalar_lr,
            betas=(0.8, 0.95),
            eps=1e-10,
            weight_decay=0.0,
        ),
    ]

# PQ-BLT evaluation

## Likelihood metrics

Training validation reports ordinary byte BPB, EOB BPB and native-symbol BPB
separately, using payload bytes as the denominator. Complete generative BPB is
their sum. It excludes segmenter CE, policy credit, call penalties and latent
MSE. It scores the selected block partition, not the exact text likelihood
marginalized over all boundary layouts.

Latent MSE is a separate validation diagnostic: independently unit-RMS-normalized
predicted and next-block encoded latents, mean squared difference per dimension,
weighted by complete ordinary-block bytes. It does not measure text coherence
directly. Main calls per payload byte measure logical compression.

## Packaged choice-task component (historical Adapted CORE13)

`python -m pq_blt.evaluate_core` uses the official Nanochat CORE task and
aggregation code pinned at upstream commit
`92d63d4e8bb4df75c3b71618f31ddde2378b2bcd`. Exact source files and their MIT license
are packaged under `pq_blt/resources/official/`. The evaluator retains official
rendering, demonstrations, sampling, task scoring and centered macro aggregation,
with a default cap of 500 examples per task.

Prepare the official `eval_bundle` under `NANOCHAT_BASE_DIR`, including
`core.yaml`, `eval_meta_data.csv` and the referenced `eval_data` files. Its source
and preparation are documented in the pinned
[Nanochat base evaluator](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/base_eval.py).
The output records source hashes, checkpoint hash, dataset hashes, task labels,
per-task progress and the final aggregate.

The adapter scores unknown answer bytes after replaying known final-prompt-block
bytes. Observed EOB decisions enter block joint NLL; a right-censored final block
does not acquire an invented EOB likelihood. Candidate scoring uses mean scored
native-block joint NLL. Greedy diagnostics require complete byte/EOB equality,
not block-level joint MAP. These interface choices differ from native BPE token
normalization and are disclosed adaptations.

Included tasks are HellaSwag zero-shot and few-shot, ARC Easy/Challenge, COPA,
CommonsenseQA, PIQA, OpenBookQA, Winograd, WinoGrande, AGI Eval LSAT AR, BoolQ and
BIG-bench language identification. The exact labels and order are in
`pq_blt/resources/core13.json`.

The subset excludes jeopardy, bigbench_qa_wikidata, lambada_openai,
bigbench_dyck_languages, bigbench_cs_algorithms, bigbench_operators,
bigbench_repeat_copy_logic, squad and coqa. These are valid language-model tasks;
their exclusion describes the scope of this evaluation interface, not an
inherent inability of latent models to be evaluated on them. This subset's
score must be labeled **Adapted CORE13**, not official full CORE.

## Continuations

The training runner includes 12 English topic prefixes with two fixed sampling
seeds each, temperature 0.7, a 1,536-byte threshold and a 512-block ceiling.
The complete configuration is `pq_blt/resources/generation_topics12.json`.
Keep full outputs and stop reasons. A preference assessment needs the actual
texts; BPB, MSE and boundary statistics alone do not establish coherence.

## Calibrated CORE22 research reporting

Current research ranking uses **BLT Calibrated CORE22** or **BPE Calibrated
CORE22**, preserving each model's native tokenization and inference interface.
It is an explicitly changed scoring protocol, distinct from the original
official aggregate and historical Adapted CORE13.

For each choice task with actual K classes, the calibrated score is
`(sum_k(correct_k/gold_count_k) − 1)/(K − 1)`. Every constant-option predictor
therefore scores zero. Retain class counts and recalls. Nine native-text tasks
use exact UTF-8 answer-prefix completion scoring under the authorized protocol.
All 22 tasks receive equal weight; missing tasks remain pending and are never
inferred from an accuracy aggregate. Preserve the pinned official source,
datasets, prompts, demonstrations and stopping behavior, with adapter differences
recorded explicitly. Report candidate-versus-control task W/L/T only with matched
complete evidence.

The standalone `pq_blt.evaluate_core` command packages the 13 choice tasks and
their historical official-task aggregate. It does not implement the separate
nine-task completion runner or automatically emit Calibrated CORE22. Do not
label its result full CORE22 or rank models from that subset alone.

BPB comparisons also require the same documents, payload denominator and
likelihood definition. A daily validation slice and a different BPE reference
slice are not a matched comparison. BLT selected-boundary likelihood is distinct
from marginal likelihood over every possible block partition.

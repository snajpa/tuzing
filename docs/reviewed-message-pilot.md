# Reviewed-message pilot: source episodes to training and outcome review

This is a bounded extension of the existing document-work pipeline, not a new
agent orchestrator. Tuzing's core target remains OpenAI behavioral compatibility;
operator autonomous-work guidance is included in the current development target.
Future guidance-excluded runs and different-model comparisons are future-proofing,
not a prerequisite or experiment campaign here.

## What the new branch does

`extract-episodes --reviewed-views-dir` resolves the existing hash/locator-backed
catalog and exports explicitly reviewed message views. It supports normal assistant
text and native tool calls, including multi-turn histories and tool results. It
reuses `tuzing-document-sft-v1` and `tuzing-document-eval-v1`, with an explicit
`response_contract: assistant_message` branch; old fixed-field cases remain valid.

A reviewed view identifies:

- a unique ID, family, train/validation/holdout split and source episode;
- whether it is source-grounded, counterfactual or synthetic;
- review status and basis, plus attributed O/G/H contributions;
- the model-visible `packet.messages` and `packet.tools`;
- one final assistant target, distinct from historical assistant messages;
- independent action/content checks and, for open text, a semantic-review rubric.

The existing source episode provides the source-session identity. One session
cannot cross partitions. Duplicate visible prompts are rejected across the export.
Targets/checks/reviewer notes do not enter evaluation prompts. The output directory
must be new so an existing snapshot cannot be silently replaced.

These controls do not detect all paraphrase or template leakage. Source-session
separation is not automatically project separation or proof that an earlier model
never saw an ancestor of a held-out example. Document those limits for each pilot.

## Commands

Keep source payloads and outputs outside product Git. `CATALOG`, `EPISODES` and
`OUT` below are caller-selected private paths, not bundled private data.

```sh
./bin/tuzing extract-episodes \
  --catalog "$CATALOG" \
  --out "$EPISODES" \
  --reviewed-views-dir "$OUT" \
  --summary "$BUILD_SUMMARY"

./bin/tuzing precompute \
  --data "$OUT/train.jsonl" \
  --out "$TOKEN_OUT" \
  --seq-len 4096 --mask prefix
```

The output contains, for each split:

- `train.jsonl`, `validation.jsonl`, `holdout.jsonl`: training-compatible messages;
- `*-prompts.jsonl`: only inference inputs, not targets or rubric answers;
- `*-cases.json`: outcome checks and review rubrics;
- `*-references.jsonl`: curated reference messages, explicitly **not model results**.

To inspect scoring behavior without making a model call:

```sh
./bin/tuzing eval \
  --cases "$OUT/holdout-cases.json" \
  --predictions "$OUT/holdout-references.jsonl" \
  --out "$REFERENCE_CHECK"
```

Reference agreement verifies data/check consistency only. It is not a quality
score for a trained model and cannot validate the correctness of its own labels.

When a particular model evaluation is authorized, the existing HF runner accepts
these multi-turn prompts:

```sh
python bin/tuzing-hf-doc-eval.py \
  --model "$MODEL" --prompts "$OUT/holdout-prompts.jsonl" \
  --out "$PREDICTIONS" --dtype bf16 --batch-size 1 \
  --max-input-tokens 4096 --max-new-tokens 256

./bin/tuzing eval \
  --cases "$OUT/holdout-cases.json" \
  --predictions "$PREDICTIONS" --out "$SCORED"
```

Model loading, architecture support, dtype and device fit must be checked for the
selected runtime. A CLI model argument does not establish universal model support.
The message parser currently supports API-shaped assistant messages and the
JSON-style and Qwen3.5 XML-style text/tool-call rendering exercised by this pipeline.
The XML adapter removes only template framing newlines and preserves argument
content bytes; exact writes still fail if a required trailing newline is missing. Do not claim an
untested provider encoding works. Frozen evaluation inputs, tools, model identity,
batch plan and existing resume checks remain binding.

## Supervision and truncation

Reviewed rows use `loss_scope: last_assistant`. Earlier assistant messages are
context, which can include a mistake being corrected; they are not supervised
as desired output. Tool results, system instructions and user messages also stay
outside the target mask. Per-row tools override global tool defaults.

The trainer and precomputer refuse missing targets and refuse truncation of a
reviewed target. They no longer convert an empty assistant mask into supervision
of the entire prompt. Inspect precompute failure counts; a successful CLI exit
with skipped rows is not sufficient evidence that the full intended dataset was
prepared. Reviewed pilots require zero skipped or empty-supervision rows.

The legacy preference/data paths retain their existing interfaces. The new
`last_assistant` scope is explicit, not an assumption about every old transcript.

The text-only preference path computes response log probabilities with FP32
cross entropy on supervised positions only. It reuses their sum for the
token-weighted chosen-response causal-CE anchor, rather than also requesting the
model's full prompt-plus-response loss. This preserves the ordinary causal-CE
objective while avoiding unnecessary vocabulary-sized prompt buffers; it does
not include model-specific auxiliary losses. Tests compare values and both
preference-branch gradients against full CE with FP32/BF16 logits and unequal
response lengths. Such numerical tests are not evidence that every model/batch
fits a given GPU or that model quality improved.

Reference-cache identity includes this log-probability implementation. Keep old
cache/results as historical evidence, but recompute a cache whose execution
metadata no longer matches instead of silently mixing implementations.

For a full-weight preference run where retaining both branch graphs exhausts
memory, `--sequential-preference-backward` provides an opt-in, single-process
`--shard none` path. It measures detached chosen/rejected log probabilities, then
replays one branch at a time with the same PyTorch RNG state and the objective's
detached derivative coefficient. Its chosen anchor is still token-weighted CE;
logged loss is the actual DPO-plus-anchor value, not the replay surrogate. This
trades extra forward work for a smaller live graph set, not model precision or
objective changes. Accumulated gradients, dropout, checkpoint recomputation and
RNG progression are tested against the joint-graph calculation.

This path requires forwards without mutable state beyond the ordinary PyTorch
CPU/active-CUDA RNGs. Training BatchNorm is rejected; custom generators, mutable
state and multi-device/sharded models are not supported. Probe/replay mismatch
fails closed before an optimizer update. Real-model memory fit and outcome
quality must still be measured separately.

## What the scorer can and cannot establish

- Tool actions are compared by complete name and arguments, not merely function
  name. Transport-generated call IDs are excluded; opaque **argument** handles,
  source hashes, paths and proposed contents are not. Unexpected/missing calls fail.
- This checks proposed next actions, including exact bounded-write arguments. It
  does not execute arbitrary model actions or prove a live filesystem changed.
- A curated text allowlist can automatically recognize an unambiguous short reply.
  An unlisted paraphrase requires review rather than being declared semantically wrong.
- Open explanatory text always sets `review_required`. Optional phrase groups are
  reviewer cues, not proof of truth, negation, relevance or complete reasoning.
  High mechanical scores must not be called semantic acceptance.
- A model saying it has completed work does not substitute for the expected action.
  Incomplete native generations are rejected, even if their prefix looks plausible.
- Tools/roles/call-result pairs are checked before inference; missing tool results
  must not be disguised as process liveness. A running process is represented by
  a tool result that actually returned a live handle.

Keep semantic reviews tied to the exact prediction bytes and source case when
performing a later quality run. Do not let a model approve its own output by adding
review fields. No automatic semantic-judge service or paid teacher is required by
this branch.

## Current implementation evidence

The earlier pilot used a small set of real-input anchors and explicitly marked
reconstructions. Those source records are not bundled. The later curated
reconstructions under `data/native/` are documented in the dataset inventory.

Implementation checks include native-text/tool parsing, wrong-action negatives,
source-session leakage, malformed references, earlier-assistant masking, target
truncation, per-packet resume identity and actual CPU training/generation plumbing.
The tiny random CPU model is a plumbing control, not a Tuzing quality candidate.

Inspection also found14 character-array fields in the earlier pilot catalog.
They have been restored to sentence atoms and the builder rejects that malformed
supervision shape. Older result artifacts are retained unchanged. This finding
alone does not establish how much it affected any previously trained checkpoint.

## Next useful scale

This path is ready to curate and execute a larger current-target training dataset.
It does not make a few dozen seed views a sufficient main training corpus. Expand
real source diversity and meaningful transitions, keep the current heldout sources
out of training, combine with reviewed non-regression replay, and freeze the actual
candidate's acceptance before a paid run. Do not multiply identical rows and call
that new evidence or start optional model/guidance comparisons instead of the
requested working O+G target.

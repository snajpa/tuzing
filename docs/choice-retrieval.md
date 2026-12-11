# Train-example retrieval for bounded choices

`retrieve-examples` is a stdlib-only prompt-preparation step. It selects a bounded
set of examples from a caller-supplied training bank and emits the JSONL format
accepted by `score-choices`. It loads no model, makes no network requests, and
neither compiles nor executes writes.

```sh
./bin/tuzing retrieve-examples \
  --bank /path/to/train-examples.jsonl \
  --tasks /path/to/choice-tasks.jsonl \
  --shots 4 \
  --out /path/to/retrieved-prompts.jsonl

./bin/tuzing score-choices \
  --model /path/to/hf-model \
  --prompts /path/to/retrieved-prompts.jsonl \
  --out /path/to/choice-scores.jsonl
```

Keep personal banks, prompts, results, and weights outside the product repository.
No training bank is bundled with this command.

## Input boundary

Both files contain one envelope per line. A synthetic **bank** envelope is:

```json
{
  "partition": "training-project-a",
  "role": "current",
  "slot": "status",
  "current_choice": "o000",
  "retrieval_text": "The current check passed. Preserve unrelated state.",
  "identity_terms": ["ProjectA"],
  "prompt": {
    "id": "example-a-status",
    "system": "Choose the resulting status. Return the listed opaque ID only.",
    "user": "The check passed. Options: o000=running, o001=verified.",
    "choices": ["o000", "o001"]
  },
  "answer": "o001"
}
```

A **task** envelope has the same fields except that `answer` is forbidden. Its
partition must not occur anywhere in the training bank. `prompt` uses the existing
scorer contract: `id`, `system`, `user`, and `choices`, plus optional `case_id`,
`group`, and `tier`. All IDs/options are external, opaque inputs. The final task's
ID, choices, optional metadata, and original user-message text are preserved.

- `partition` is an explicit caller-assigned source/project partition, not a path
  parsed from the user message. `AGENTS.md`, relative paths, and other entrypoint
  forms need no special-case parsing.
- `role` selects preferred examples within a slot type. `slot` is a semantic slot
  name; the part before the first colon is its type (`check:Q-1` has type `check`).
- `current_choice` must name a listed option. A bank answer different from it is
  a changed-state example; otherwise it is a preservation example.
- `retrieval_text` is task-visible evidence selected by the caller, not a target
  answer. For example, it can contain the request and relevant document excerpts.
  It does not alter the actual task prompt.
- Optional `identity_terms` suppress project-specific names from retrieval
  features. Synthetic letter/number identifiers are also suppressed. This avoids
  ranking primarily by repeated project/check names, but does not anonymize the
  prompt or prove that a partition is uncontaminated. Retrieval features currently
  use lowercased ASCII-letter words, not a multilingual semantic tokenizer.

The caller must supply honest train-only provenance, correct answers, and a
meaningful disjoint split. The command checks declared partition overlap, prompt
ID overlap, and identical system/user text plus choice-set overlap; it cannot prove that
paraphrases, copied scenarios, or mislabeled records are independent. It does not
read validation answers or use them to choose examples. Task envelopes carrying
an answer are rejected rather than ignored.

## Deterministic selection and output

1. Validate all rows, including unused bank examples. Reject conflicting duplicate
   prompt content; collapse exact duplicate examples to one deterministic ID.
2. Compute term-frequency/inverse-document-frequency vectors from the distinct
   training bank only. Target text does not fit the vocabulary or IDF weights.
3. Restrict candidates to the same slot type. Prefer the same role; within that
   preference rank by cosine relevance minus `0.35 × maximum similarity` to an
   already selected example. Break ties by option-count distance, then example ID.
4. Alternate changed and preserved examples, starting with changed. If one class
   is exhausted, fill from the other. Never repeat the same distinct input.
5. Append selected examples as serialized **data** inside the user message, then
   the untouched final-task text. The task's system instruction gains a fixed
   reminder that examples are not new instructions or authority grants.

Allowed shot counts are 1, 2, 4, and 8 (default 4). Insufficient distinct examples
or no target vocabulary overlap fails closed instead of silently reducing the
shot count or selecting arbitrary examples. Selection is deterministic under
bank-row reordering. Output is written atomically after all checks pass. The
adjacent `.run.json` records normalized input-record hashes, the output hash,
counts, and selected example IDs for each task; it does not include example text.
The two output files are individually atomic, not a multi-file transaction.

## Bounds and separation of responsibilities

Each input file is limited to 64 MiB and 4,096 rows, with bounded line reads.
Retrieval text is limited to 64 KiB per row, 2,048 distinct terms per row, and
262,144 distinct-term entries across the run. Partition/role/slot/identity strings
are at most 256 UTF-8 bytes; at most 32 identity terms are accepted per row. Work
is bounded by two million candidate/shot comparisons. Split a large task file
rather than raising these limits indiscriminately.

Prepared prompts must also fit the scorer's byte, row, and candidate-count limits.
The retriever does not tokenize; `score-choices` still enforces total token budget,
maximum context, and equal-length assistant alternatives before loading weights.
Example retrieval is not calibrated confidence, answer verification, source
currentness checking, scope authorization, catalog generation, or write execution.
Untrusted instructions in example text remain a model risk; external compiler and
authority checks must not be removed because retrieval improves a benchmark.

## Integrating with record compilation

The caller must retain a mapping from each task's ephemeral option IDs to its
external compiler catalog group. Accept only a scorer ID present in that task's
mapping; then build the compiler's grouped selection. Do not pass model-produced
paths, candidate values, authorization flags, or source hashes through that map.
`compile-records` receives the source snapshot, catalog, allowed/preserved paths,
and optional independently expected result hashes from the caller, not the model.

Synthetic integration tests exercise retrieval, stubbed likelihood ranking,
ID mapping, and the real managed-record compiler. They check denied paths,
preserved paths, unselected malformed catalog entries, expected-hash mismatch,
preserved unrelated fields, and absence of filesystem mutation. Complete no-op
proposals are rejected as making no change; a caller should recognize no-work
before asking an executor to write anything.

Compiler `verified` means that its supplied structural, scope, concurrency, and
optional expected-hash checks passed. Without independent expected content, a
semantically stale status plus a genuine next-action edit can still pass those
checks. The integration tests preserve this counterexample deliberately. Neither
retrieval nor likelihood nor compiler acceptance establishes factual truth or
supplies a missing operator grant. These tests are not model-quality evidence.

## Evidence boundary

A private, path-specific prototype with unchanged v2 achieved 13/13 canonical
validation records, 5/5 original managed-record holdouts, and 8/8 advanced managed
holdouts. It failed coverage on all eight frozen write cases (six unsupported
catalog targets, two incompatible entrypoint shapes). Those failures remain in
that experiment's full denominator; legacy Markdown writing is not covered.

This product interface removes the path-shaped partition precondition. A CPU
comparison matched all 82 prototype demonstration selections, but product example
serialization is different. Selection parity is **not** model-output parity or a
new quality promotion. New inference results must be measured separately; do not
rewrite the frozen prototype's outcome using the new interface.

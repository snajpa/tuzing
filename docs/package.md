# Tuzing architecture

Tuzing targets document-grounded work on a 9B language model. The context
compiler ranks project records by role and relevance. It emits bounded excerpts
with provenance so a model can distinguish current state from history or a
proposal. `ask` emits a prompt locally unless an endpoint is supplied.

The training pipeline renders native chat messages with the model's tokenizer.
It can supervise every assistant turn or only the last assistant decision. Use
precomputed tokens to move chat-template work off the training hot path. The
trainer supports full-parameter SFT, LoRA diagnostics, and reference-based
preference tuning. Fit and evaluation are separate: score the untuned baseline
and candidate under the same runtime and keep held-out cases out of selection.

`compile-records` and `verify-writes` construct candidates from supplied source
snapshots. They do not execute model proposals or grant permission to apply a
candidate. The runtime has no tool executor.

See the [training runbook](training.md), [dataset inventory](../data/README.md),
and [research status](research-status.md).

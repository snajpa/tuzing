# Data preparation

Start with the included fictional and curated data. For new source material, use
`./bin/tuzing ingest --help` with sources you are allowed to process. Ingest and
redaction are not a sharing boundary. Keep raw observations local, review text
and metadata separately, and do not copy source journals or credentials into
this repository.

Before building training examples, split on the underlying project or task
family, not on individual turns. Do not select training items based on held-out
answers or feed evaluation cases back into the trainer. Use the native chat
format for tool calls and observations. Retain the output/effect check for any
case whose success requires an actual artifact, not just plausible prose.

The [reviewed-message guide](reviewed-message-pilot.md) covers admission and
scoring. See the [dataset inventory](../data/README.md) for what is present here.

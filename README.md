# Tuzing

Tuzing turns a folder of project notes into a small, traceable context packet for
an LLM. A current-state note, a retired runbook, and an unapproved proposal can
all match the same query. Tuzing labels those roles and ranks the records before
the model sees them.

## Try it locally

You need Python 3.9 or later and Git. No install, model, or API key is needed for
the example. From the repository root, compile the fictional greenhouse notes:

```sh
python3 bin/tuzing-doc-compile.py \
  'What is the current state of the greenhouse dashboard, and what should I check next?' \
  --projects-root examples/projects --project greenhouse --max-records 2
```

The JSON packet includes a `read_order`, an excerpt for each selected record, and
`ranking_reasons` that explain why it was included. This example selects the
current state and the project README, leaving the retired setup out of the
packet.

To see exactly what a model would receive, emit the message packet:

```sh
python3 bin/tuzing-runtime.py \
  'What is the current state of the greenhouse dashboard, and what should I check next?' \
  --projects-root examples/projects --project greenhouse
```

This step makes no network request unless you explicitly add `--endpoint`.
Treat the packet as sensitive if it contains your own notes: redaction is
best effort. Review it before sending it to a model provider.

## Scope

This research preview covers document selection, ranking, excerpts, and
prompt construction. It does not include training data, model weights, or prior
experiment results. It does not execute model-proposed actions. A ranked
excerpt is context, not proof that its instructions are current or authorized.

Run the offline smoke tests with `python3 -m unittest discover -s tests -v`.

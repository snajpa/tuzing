# Tuzing

Tuzing fine-tunes an existing 9B language model for work grounded in durable
project notes. It combines a deterministic context compiler with native-message
training and evaluation. The compiler distinguishes current state, historical
records, proposed work, and missing authority. Training covers reading and
synthesis, next actions, and verification of completed work.

## Start here

- [Train and evaluate from a fresh clone](docs/training.md): supervised
  fine-tuning, preference tuning, token preparation, and baseline evaluation.
- [Included datasets](data/README.md): 768 fictional examples, 84 curated
  training prefixes, frozen eval cases, and six native starting conversations.
- [Research status and next experiment](docs/research-status.md): what improved,
  what regressed, and how to continue without the original notebooks.
- [Architecture](docs/package.md) and [data preparation](docs/data-pipeline.md).

## Try the compiler without a model

From the repository root, run:

```sh
./bin/tuzing doctor
./bin/tuzing compile \
  'What is the current state of the greenhouse dashboard, and what should I check next?' \
  --projects-root examples/projects --project greenhouse --max-records 2
```

The compiler reads the fictional greenhouse notes and emits the ranked snippets
and the reason for each selection. Use `ask` instead of `compile` to see the
messages that would go to a model. Without `--endpoint`, this does not contact
any service. Neither command executes model proposals.

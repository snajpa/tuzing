# Data included in this repository

| Path | Content | Use |
|---|---|---|
| `independent/train.jsonl` | 664 independently generated fictional document-work examples | SFT only |
| `independent/validation.jsonl` | 52 fictional validation examples | Selection and debugging, not training |
| `independent/holdout.jsonl` | 52 fictional holdout examples | Evaluation, not training or selection |
| `document-eval/cases.json` | 32 frozen document-work cases | Deterministic evaluator; distinct from the independent corpus |
| `native/train.jsonl` | 84 last-assistant prefixes from 12 curated Python-standard-library demonstrations | Native-message SFT. Multiple prefixes belong to the same episode. These are curator reconstructions, not model trajectories. |
| `native/holdout-prompts.jsonl` | Six separate native evaluation starting conversations | Diagnostic prompts. Five have matching fixtures and review criteria under `native/cases/`; N05 is prompt-only. |
| `sft/` | Tokenizer, native chat template, and tool schema | Render training rows consistently. See `THIRD_PARTY.md`. |

The native training rows retain the task, tool messages, and supervision scope
but omit private provenance receipts. Tool calls in these files are training
data, not commands to run. Historical raw journals, session corpora, source
catalogs containing private locators, predictions, and checkpoints are not
included. The included datasets do not reconstruct every historical split or fit.

To run a native case, copy its `seed/` into a disposable workspace and create
empty `.home/` and `tmp/` directories there. Keep `rubric.json` out of the model
context. Check the real output, protected-file hashes, and verification evidence
after the run. N05 lacks its archive fixture and is not runnable here.

Regenerate the fictional corpus with:

```sh
./bin/tuzing generate-cases --out-dir runs/regenerated
```

Do not mix the held-out outputs into the training split.

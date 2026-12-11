# Train and evaluate Tuzing

Run commands from the repository root. The CPU validation environment uses
Python 3.14 and the versions in `requirements.txt`. For GPU training, use a
CUDA-capable PyTorch build compatible with your device and driver. No provider
account, credentials, or external notes are required for offline checks.

## Validate a fresh checkout

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
./bin/tuzing doctor
```

## Prepare training data

Precompute the included native-message examples with the pinned tokenizer:

```sh
./bin/tuzing precompute --data data/native/train.jsonl \
  --out runs/native-tokens --seq-len 5120
```

For fictional document-work SFT instead, use `data/independent/train.jsonl` and a
separate output directory. Review the counts and dropped rows before loading a
model. The binary and index are a pair: use them together for training.

## Fit the 9B model

Download the upstream base snapshot into an ignored directory. This uses network
and disk but does not start a rental or submit data to a model provider:

```sh
hf download empero-ai/Qwen3.8-9B-Distill \
  --revision 0934f3d2327ff2df2197495278c4c46ae5a56bd9 \
  --local-dir models/base-9b
```

Use a GPU environment sized for full-parameter training when running a full fit.
The following one-step command is a starting point for validating that setup,
not a recommended production hyperparameter recipe or a measured 9B result:

```sh
torchrun --standalone --nproc-per-node=1 train/train.py \
  --model models/base-9b \
  --tokens runs/native-tokens/train.bin --tokens-index runs/native-tokens/index.json \
  --out runs/native-sft --seq-len 5120 --shard none --dtype bf16 \
  --grad-accum 1 --max-steps 1
```

Add `--lora-r` for a LoRA diagnostic (`--shard none`; install `peft` separately).
For preference training, supply reviewed chosen/rejected records through
`--preference-data` instead of `--tokens`. The `build-preferences` subcommand
creates examples from scored, reviewed cases. Cache reference scores only with
an explicit immutable base identity, and do not reuse them for another dataset.

## Evaluate a candidate

```sh
mkdir -p runs/eval
./bin/tuzing eval --cases data/document-eval/cases.json \
  --emit-prompts runs/eval/prompts.jsonl
python bin/tuzing-hf-doc-eval.py --model models/base-9b \
  --prompts runs/eval/prompts.jsonl --out runs/eval/base.jsonl
./bin/tuzing eval --cases data/document-eval/cases.json \
  --predictions runs/eval/base.jsonl --out runs/eval/base-summary.json
```

Repeat with the candidate under the same settings, using a distinct output file.
The [native cases](../data/README.md) include five fixture directories with
review criteria and no bundled execution harness. Verify the real output and
preservation separately in an isolated workspace. A model-proposed command does not count as an executed result.

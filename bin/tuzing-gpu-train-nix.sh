#!/bin/bash
# GPU fine-tune on a host that received the Nix environment streamed from the
# workhorse (see train/pascal-env.nix for the prefetch + `nix copy` recipe).
#
# Usage: tuzing-gpu-train-nix.sh /nix/store/<hash>-python3-3.12.7-env
#
# Why a script at all: the CUDA *driver* is the one piece Nix cannot carry (it
# is bound to the host kernel and driver version), so a slim directory holding
# the system driver libraries is put on the loader path. nixpkgs' torch is built
# with autoPatchelfIgnoreMissingDeps = ["libcuda.so.1"] precisely for this.
set -x
ENV_PATH="$1"
if [ -z "$ENV_PATH" ] || [ ! -x "$ENV_PATH/bin/python" ]; then
  echo "usage: $0 <nix python env path>" >&2
  exit 2
fi

DRIVER_LIBS="${TZ_DRIVER_LIBS:-$HOME/tz/driver-libs}"
mkdir -p "$DRIVER_LIBS"
for l in libcuda.so.1 libnvidia-ml.so.1 libnvidia-ptxjitcompiler.so.1 libcudadebugger.so.1; do
  src=$(ls /usr/lib/x86_64-linux-gnu/${l}* 2>/dev/null | head -1)
  [ -n "$src" ] && ln -sf "$src" "$DRIVER_LIBS/$l"
done
export LD_LIBRARY_PATH="$DRIVER_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# One process, one GPU: gloo is enough, and the lean torch build has no NCCL.
export TZ_BACKEND="${TZ_BACKEND:-gloo}"

echo "env python: $("$ENV_PATH/bin/python" -c 'import torch; print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no gpu")')"
# No `exec` here: the exit marker below is what the surrounding automation (and
# anyone reading the log) waits for.
# Corpus: the JSONL (rendered here) or the precomputed token corpus shipped from
# home (TZ_TOKENS=/path/train.bin, with index.json beside it) - the latter costs
# the rented box no rendering time at all.
CORPUS=(--data "${TZ_DATA:-$HOME/tz/slice.jsonl}")
if [ -n "${TZ_TOKENS:-}" ]; then
  CORPUS=(--tokens "$TZ_TOKENS")
fi
"$ENV_PATH/bin/python" -m torch.distributed.run --master_port "${TZ_MASTER_PORT:-29556}" \
  --nproc_per_node=1 "${TZ_TRAIN_DIR:-$HOME/tz/repo/train}/train.py" \
  --model "${TZ_MODEL:-$HOME/models/qwen2.5-0.5b-instruct}" \
  "${CORPUS[@]}" \
  --out "${TZ_OUT:-$HOME/tz/runs/small-nix}" \
  --seq-len "${TZ_SEQ:-512}" --micro-batch "${TZ_MICRO_BATCH:-1}" --grad-accum "${TZ_GRAD_ACCUM:-2}" \
  --limit "${TZ_LIMIT:-150}" --max-steps "${TZ_MAX_STEPS:-60}" --warmup-steps "${TZ_WARMUP:-2}" \
  --save-every "${TZ_SAVE_EVERY:-30}" --log-every 5 \
  --shard none --dtype "${TZ_DTYPE:-fp16}" --optim adafactor

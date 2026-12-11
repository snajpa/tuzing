#!/usr/bin/env python3
"""Full-parameter SFT for the tuzing operator model.

Runs on N GPUs with FSDP FULL_SHARD (torchrun). Data is the chat-format JSONL
produced by tuzing-build-sft: one system message plus user/assistant/tool turns,
with function-style tool_calls. The loss is computed on assistant tokens only
(tool results and prompts are masked), which is what we want the model to learn
to produce.

Example (4x A100 40 GB):
  torchrun --nproc_per_node=4 train.py \
    --model empero-ai/Qwen3.8-9B-Distill \
    --data data/sft/train.jsonl --out runs/smoke \
    --seq-len 4096 --micro-batch 1 --grad-accum 4 --max-steps 20 --limit 64
"""
import argparse
import copy
import functools
import hashlib
import json
import math
import os
import re
import struct
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import FullStateDictConfig, MixedPrecision, ShardingStrategy, StateDictType
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer


# The checkpoint's template refuses to render a conversation with no user query,
# and half of the SFT set are continuation chunks that legitimately have none.
# Strip that one guard for training-data rendering; it is verified
# format-neutral for conversations that do have a user turn (see
# tests/test_precompute_tokens.py).
USER_GUARD = re.compile(
    r"\{\%- if ns\.multi_step_tool %\}\s*"
    r"\{\{- raise_exception\('No user query found in messages\.'\) \}\}\s*"
    r"\{\%- endif %\}\n?"
)
REFERENCE_CACHE_FORMAT = "tuzing-reference-logps-v2"



def training_precision(dtype, fp32_master_weights=False):
    """Keep parameter storage distinct from autocast compute precision."""
    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if dtype not in dtypes:
        raise ValueError("unsupported training dtype: %s" % dtype)
    if fp32_master_weights and dtype != "bf16":
        raise ValueError("--fp32-master-weights requires --dtype bf16")
    return {
        "compute_dtype": dtypes[dtype],
        "parameter_dtype": torch.float32 if fp32_master_weights else dtypes[dtype],
        # Otherwise autocast can retain an additional full BF16 copy alongside
        # FP32 parameters and gradients. Recompute casts to bound peak memory.
        "autocast_cache_enabled": not fp32_master_weights,
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tokenizer_fingerprint(tokenizer):
    payload = {
        "chat_template": getattr(tokenizer, "chat_template", None),
        "special_tokens": tokenizer.special_tokens_map,
        "vocab_size": len(tokenizer),
    }
    return hashlib.sha256(json.dumps(
        payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def reference_cache_metadata(data_path, tools_path, model_key, tokenizer,
                             seq_len, limit, rows, execution=None):
    return {
        "format": REFERENCE_CACHE_FORMAT,
        "model_key": model_key,
        "data_sha256": sha256_file(data_path),
        "tools_sha256": sha256_file(tools_path) if tools_path and os.path.exists(tools_path) else None,
        "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
        "seq_len": seq_len,
        "limit": limit,
        "rows": rows,
        "execution": execution,
    }


def load_reference_cache(path, expected):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError("reference cache metadata mismatch for %s" % key)
    values = payload.get("values")
    if not isinstance(values, list) or len(values) != expected["rows"]:
        raise ValueError("reference cache value count does not match preference data")
    checked = []
    for i, pair in enumerate(values):
        if (not isinstance(pair, list) or len(pair) != 2
                or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in pair)):
            raise ValueError("invalid reference cache value at row %d" % i)
        checked.append((float(pair[0]), float(pair[1])))
    return checked


def save_reference_cache(path, metadata, values):
    payload = dict(metadata)
    payload["values"] = [[float(chosen), float(rejected)]
                         for chosen, rejected in values]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = "%s.tmp.%d" % (path, os.getpid())
    with open(temporary, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, sort_keys=True)
        fh.write("\n")
    os.replace(temporary, path)


class ChatSFT(Dataset):
    """Chat-format examples rendered with the model's template + tool schema."""

    def __init__(self, path, tokenizer, tools, seq_len, limit=0, cache=True):
        self.rows = []
        with open(path, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if limit and i >= limit:
                    break
                self.rows.append(json.loads(line))
        self.tok = copy.copy(tokenizer)  # strip the template on our copy only
        template = getattr(self.tok, "chat_template", None)
        if template:
            stripped, removed = USER_GUARD.subn("", template)
            if removed == 1:
                self.tok.chat_template = stripped
        self.tools = tools
        self.seq_len = seq_len
        self._t0 = time.time()
        # Rendering a chat template is Python/Jinja bound, so doing it inside
        # __getitem__ caps throughput at a few tokens/s (the first smoke ran at
        # 6-7 tok/s for exactly this reason). Render once up front instead.
        self.cache = [self._example(i) for i in range(len(self.rows))] if cache else None
        if cache and os.environ.get("RANK", "0") == "0":
            unsup = sum(1 for item in self.cache
                        if all(t == -100 for t in item["labels"]))
            print("rendered %d examples (%d with no supervision) in %.0fs"
                  % (len(self.cache), unsup, time.time() - self._t0), flush=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        if self.cache is not None:
            return self.cache[idx]
        return self._example(idx)

    def _example(self, idx):
        row = self.rows[idx]
        scope = row.get("loss_scope", "all_assistant")
        if scope not in {"all_assistant", "last_assistant"}:
            raise ValueError("unknown loss_scope: %s" % scope)
        ids, mask = self._encode(self._prepare(row["messages"]),
                                 tools=row.get("tools"),
                                 last_only=scope == "last_assistant")
        labels = [t if m else -100 for t, m in zip(ids, mask)]
        return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)}

    def _prepare(self, msgs):
        """OpenAI-style tool-call arguments -> the mapping the template expects."""
        # The Qwen chat template expects tool-call arguments as a mapping; the
        # SFT builder stores them the OpenAI way (a JSON string). Convert before
        # rendering, otherwise the template's `| items` filter raises
        # "Can only get item pairs from a mapping."
        msgs = [dict(m) for m in msgs]
        for m in msgs:
            calls = m.get("tool_calls")
            if not calls:
                continue
            converted = []
            for call in calls:
                call = dict(call)
                fn = dict(call.get("function") or {})
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"])
                    except ValueError:
                        # 2,686 recorded blobs are raw patch bodies, not JSON.
                        # The template needs a mapping, so keep the text in one.
                        fn["arguments"] = {"_raw": fn["arguments"]}
                call["function"] = fn
                converted.append(call)
            m["tool_calls"] = converted
        return msgs

    def _render(self, msgs, tools=None, truncation=True):
        enc = self.tok.apply_chat_template(
            msgs, tools=self.tools if tools is None else tools, tokenize=True, return_dict=True,
            truncation=truncation, max_length=self.seq_len, enable_thinking=False,
        )
        return enc["input_ids"]

    def _encode(self, msgs, strict=False, tools=None, last_only=False):
        """Supervise assistant turns only.

        The template's own `return_assistant_tokens_mask` comes back empty for
        this checkpoint's chat template, which yields an all -100 label row and
        therefore a NaN loss. Derive the assistant spans by diffing consecutive
        prefix renders instead: whatever a message adds is what we train on.
        """
        if last_only and (not msgs or msgs[-1].get("role") != "assistant"):
            raise ValueError("last_assistant supervision requires a final assistant target")
        ids = self._render(msgs, tools=tools, truncation=not last_only)
        if last_only and len(ids) > self.seq_len:
            raise ValueError("reviewed target would be truncated; increase context or revise the packet")
        mask = [0] * len(ids)
        for i, m in enumerate(msgs):
            if m.get("role") != "assistant" or (last_only and i != len(msgs) - 1):
                continue
            start = min(len(self._render(msgs[:i], tools=tools)), len(ids))
            end = min(len(self._render(msgs[: i + 1], tools=tools)), len(ids))
            for j in range(start, end):
                mask[j] = 1
        if not any(mask):
            raise ValueError("assistant response missing or truncated before supervision")
        return ids, mask


class PreferenceDataset(ChatSFT):
    """Chosen/rejected document-work pairs rendered with one shared prompt."""

    def __init__(self, path, tokenizer, tools, seq_len, limit=0, cache=True):
        self.rows = []
        with open(path, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if limit and i >= limit:
                    break
                row = json.loads(line)
                if row.get("format") != "tuzing-document-preference-v1":
                    raise ValueError("unsupported preference row format")
                self.rows.append(row)
        self.tok = copy.copy(tokenizer)
        template = getattr(self.tok, "chat_template", None)
        if template:
            stripped, removed = USER_GUARD.subn("", template)
            if removed == 1:
                self.tok.chat_template = stripped
        self.tools = tools
        self.seq_len = seq_len
        self._t0 = time.time()
        self.cache = [self._example(i) for i in range(len(self.rows))] if cache else None
        if cache and os.environ.get("RANK", "0") == "0":
            print("rendered %d preference pairs in %.0fs"
                  % (len(self.cache), time.time() - self._t0), flush=True)

    def _branch(self, prompt, response):
        messages = list(prompt) + [{"role": "assistant", "content": response}]
        ids, mask = self._encode(self._prepare(messages), strict=True)
        labels = [token if supervised else -100 for token, supervised in zip(ids, mask)]
        return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)}

    def _example(self, idx):
        row = self.rows[idx]
        prompt = row.get("messages")
        if not isinstance(prompt, list) or any(m.get("role") == "assistant" for m in prompt):
            raise ValueError("preference prompt must contain no assistant response")
        chosen, rejected = row.get("chosen"), row.get("rejected")
        if not isinstance(chosen, str) or not isinstance(rejected, str) or chosen == rejected:
            raise ValueError("preference row needs distinct chosen/rejected strings")
        out = {"chosen": self._branch(prompt, chosen),
               "rejected": self._branch(prompt, rejected),
               "id": row.get("id")}
        return out

    def set_reference(self, values):
        if self.cache is None or len(values) != len(self.cache):
            raise ValueError("reference log-probability count does not match preference data")
        for item, (chosen, rejected) in zip(self.cache, values):
            item["reference_chosen_logp"] = float(chosen)
            item["reference_rejected_logp"] = float(rejected)


class TokenSFT(Dataset):
    """Precomputed corpus from bin/tuzing-precompute-tokens.py.

    Layout per example: [n_ids][ids...][n_labels][labels...] (int32), with an
    index.json carrying each example's offset. Rendering a chat template is
    Jinja-bound and costs paid minutes on a rented box, so the artifact is built
    at home and shipped instead. Labels are already -100 where no assistant text
    is present - nothing is re-derived here.
    """

    def __init__(self, bin_path, index_path, seq_len, limit=0):
        with open(bin_path, "rb") as fh:
            self.blob = fh.read()
        with open(index_path) as fh:
            index = json.load(fh)
        # An example whose labels are all -100 carries no supervision and makes
        # the loss NaN. The builder skips such chunks (no assistant turn); this
        # drops any that predate that fix rather than letting them reach the
        # optimizer - silently skipping is the one thing that must not happen.
        self.index = [e for e in index if e.get("supervised", 1) > 0]
        dropped = len(index) - len(self.index)
        if dropped:
            print("TokenSFT: dropped %d example(s) with no supervision" % dropped, flush=True)
        if limit:
            self.index = self.index[:limit]
        self.seq_len = seq_len

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        entry = self.index[idx]
        off = entry["offset"]
        (n_ids,) = struct.unpack_from("<i", self.blob, off)
        off += 4
        ids = list(struct.unpack_from("<%di" % n_ids, self.blob, off))
        off += 4 * n_ids
        (n_labels,) = struct.unpack_from("<i", self.blob, off)
        off += 4
        labels = list(struct.unpack_from("<%di" % n_labels, self.blob, off))
        ids, labels = ids[: self.seq_len], labels[: self.seq_len]
        return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)}


def collate(batch, pad_id):
    width = max(len(b["input_ids"]) for b in batch)
    out = {"input_ids": [], "labels": [], "attention_mask": []}
    for b in batch:
        pad = width - len(b["input_ids"])
        out["input_ids"].append(b["input_ids"] + [pad_id] * pad)
        out["labels"].append(b["labels"] + [-100] * pad)
        out["attention_mask"].append(b["attention_mask"] + [0] * pad)
    return {k: torch.tensor(v) for k, v in out.items()}


def preference_collate(batch, pad_id):
    out = {}
    for branch in ("chosen", "rejected"):
        rendered = collate([item[branch] for item in batch], pad_id)
        for key, value in rendered.items():
            out[f"{branch}_{key}"] = value
    if all("reference_chosen_logp" in item for item in batch):
        out["reference_chosen_logp"] = torch.tensor(
            [item["reference_chosen_logp"] for item in batch], dtype=torch.float32)
        out["reference_rejected_logp"] = torch.tensor(
            [item["reference_rejected_logp"] for item in batch], dtype=torch.float32)
    return out


def response_logps(logits, labels):
    """Sum autoregressive log probabilities over supervised response tokens.

    Select response positions before FP32 cross entropy. Computing prompt-token
    CE and masking it afterwards retains vocabulary-sized backward buffers for
    both preference branches even though those positions have zero gradient.
    """
    shifted_logits = logits[:, :-1, :]
    shifted_labels = labels[:, 1:]
    mask = shifted_labels.ne(-100)
    if not bool(mask.any()):
        # Keep the zero differentiable without reducing over the vocabulary.
        return shifted_logits[:, :, 0].float().sum(dim=-1) * 0
    selected_nll = F.cross_entropy(
        shifted_logits[mask].float(), shifted_labels[mask], reduction="none")
    token_nll = selected_nll.new_zeros(shifted_labels.shape).masked_scatter(
        mask, selected_nll)
    return -token_nll.sum(dim=-1)


def mean_response_nll(logps, labels):
    """Reuse summed log-probabilities for the token-weighted chosen CE anchor."""
    count = labels[:, 1:].ne(-100).sum()
    if not bool(count):
        raise ValueError("response NLL requires a supervised next-token target")
    return -logps.sum() / count


def dpo_logits(policy_chosen, policy_rejected, reference_chosen,
               reference_rejected, beta):
    policy_margin = policy_chosen - policy_rejected
    reference_margin = reference_chosen - reference_rejected
    return beta * (policy_margin - reference_margin)


def dpo_losses(policy_chosen, policy_rejected, reference_chosen,
               reference_rejected, beta):
    return -F.logsigmoid(dpo_logits(
        policy_chosen, policy_rejected, reference_chosen,
        reference_rejected, beta))


def sequential_preference_backward(model, chosen, rejected, reference_chosen,
                                   reference_rejected, beta, sft_weight,
                                   grad_scale, device, model_dtype,
                                   autocast_cache_enabled=True):
    """Differentiate the same anchored DPO objective with one live branch graph.

    Probe and immediately detach each branch, then replay it with its original
    PyTorch RNG state and detached d(loss)/d(logp) coefficient. Probes use the
    same grad mode as replays so autograd-dependent kernel selection is unchanged.
    Parameters must not change between the probes and backwards. This assumes
    a forward without mutable training state other than default PyTorch RNGs;
    training BatchNorm is rejected. Custom generators/stateful forwards are not
    supported. The CLI additionally restricts this path to one unsharded process.
    """
    if device.type not in ("cpu", "cuda"):
        raise ValueError("sequential preference backward supports CPU/CUDA only")
    if (not math.isfinite(beta) or beta <= 0 or not math.isfinite(sft_weight)
            or sft_weight < 0 or not math.isfinite(grad_scale) or grad_scale <= 0):
        raise ValueError("invalid sequential preference loss scaling")
    if any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.training
           for m in model.modules()):
        raise ValueError("sequential preference backward rejects mutable BatchNorm state")
    cuda = device.type == "cuda"
    index = (device.index if device.index is not None else torch.cuda.current_device()) if cuda else None
    devices = [index] if cuda else []

    def rng_state():
        return (torch.get_rng_state(), torch.cuda.get_rng_state(index) if cuda else None)

    def restore_rng(state):
        torch.set_rng_state(state[0])
        if cuda:
            torch.cuda.set_rng_state(state[1], index)

    def forward_logps(batch):
        with torch.autocast("cuda", dtype=model_dtype,
                            enabled=cuda and model_dtype != torch.float32,
                            cache_enabled=autocast_cache_enabled):
            out = model(input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"])
            result = response_logps(out.logits, batch["labels"])
        return result

    with torch.enable_grad():
        chosen_rng = rng_state()
        probe_chosen = forward_logps(chosen).detach()
        rejected_rng = rng_state()
        probe_rejected = forward_logps(rejected).detach()
    with torch.no_grad():
        preference_logits = dpo_logits(probe_chosen, probe_rejected,
                                       reference_chosen, reference_rejected, beta)
        preference_loss = -F.logsigmoid(preference_logits).mean()
        chosen_sft = mean_response_nll(probe_chosen, chosen["labels"])
        # d mean(-logsigmoid(z)) / d chosen_logp; rejected has the opposite sign.
        coefficient = -beta * torch.sigmoid(-preference_logits) / probe_chosen.numel()
        metrics = {
            "loss": float(preference_loss + sft_weight * chosen_sft),
            "dpo": float(preference_loss), "sft": float(chosen_sft),
            "dpo_delta": float((preference_logits / beta).mean()),
            "dpo_logit": float(preference_logits.mean()),
            "pref_acc": float((preference_logits > 0).float().mean()),
        }
    # fork_rng restores the post-probe RNG state, so recomputation does not add
    # random draws to the caller's sequence. Each graph is freed before the next.
    for batch, state, probe, sign, anchor in (
            (chosen, chosen_rng, probe_chosen, 1, sft_weight),
            (rejected, rejected_rng, probe_rejected, -1, 0)):
        with torch.random.fork_rng(devices=devices, device_type="cuda"), torch.enable_grad():
            restore_rng(state)
            logps = forward_logps(batch)
            if not torch.allclose(logps.detach(), probe, rtol=1e-5, atol=1e-5):
                raise ValueError("preference replay differs from probe; stateful/grad-dependent forward unsupported")
            branch_loss = (logps * coefficient * sign).sum()
            if anchor:
                branch_loss = branch_loss + anchor * mean_response_nll(logps, batch["labels"])
            (branch_loss * grad_scale).backward()
            del branch_loss, logps
    # Report the actual probe objective, never the linearized backward surrogate.
    return metrics


def mean_metrics(totals, count):
    if count <= 0:
        raise ValueError("metric count must be positive")
    return {key: value / count for key, value in totals.items()}


def branch_batch(batch, branch, device):
    return {
        "input_ids": batch[f"{branch}_input_ids"].to(device),
        "labels": batch[f"{branch}_labels"].to(device),
        "attention_mask": batch[f"{branch}_attention_mask"].to(device),
    }


def masked_causal_loss(logits, labels):
    """Ordinary causal CE, materializing FP32 scores for supervised tokens only."""
    targets = labels[:, 1:]
    valid = targets != -100
    selected_targets = targets[valid]
    if selected_targets.numel() == 0:
        raise ValueError("causal loss requires a supervised next-token target")
    selected_logits = logits[:, :-1, :][valid].float()
    return F.cross_entropy(selected_logits, selected_targets, reduction="mean")


def cache_reference_logps(model, dataset, pad_id, batch_size, device,
                          model_dtype, is_main, autocast_cache_enabled=True):
    """Measure the unchanged starting policy once; no second model is retained."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=functools.partial(preference_collate, pad_id=pad_id))
    values = []
    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(loader, 1):
            chosen = branch_batch(batch, "chosen", device)
            rejected = branch_batch(batch, "rejected", device)
            enabled = device.type == "cuda" and model_dtype != torch.float32
            with torch.autocast("cuda", dtype=model_dtype, enabled=enabled,
                                cache_enabled=autocast_cache_enabled):
                chosen_out = model(input_ids=chosen["input_ids"],
                                   attention_mask=chosen["attention_mask"])
                chosen_logps = response_logps(chosen_out.logits, chosen["labels"])
                del chosen_out
                rejected_out = model(input_ids=rejected["input_ids"],
                                     attention_mask=rejected["attention_mask"])
                rejected_logps = response_logps(rejected_out.logits, rejected["labels"])
                del rejected_out
            values.extend(zip(chosen_logps.cpu().tolist(), rejected_logps.cpu().tolist()))
            if is_main and (i == 1 or i % 25 == 0 or i == len(loader)):
                print("reference log-probs: %d/%d batches" % (i, len(loader)), flush=True)
    dataset.set_reference(values)
    model.train()
    return values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=None,
                    help="SFT jsonl, rendered with the chat template at start-up")
    ap.add_argument("--preference-data", default=None,
                    help="chosen/rejected JSONL for cached-reference DPO")
    ap.add_argument("--tokens", default=None,
                    help="precomputed corpus (train.bin) - no rendering on the box")
    ap.add_argument("--tokens-index", default=None,
                    help="index.json for --tokens; defaults to its directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0, help="0 = full epochs")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N examples (smoke)")
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--no-final-save", action="store_true",
                    help="skip the final checkpoint (useful for bounded memory/throughput diagnostics)")
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--tools", default=None, help="tools.json; defaults to data dir")
    ap.add_argument("--optim", choices=["adamw", "adafactor"], default="adamw",
                    help="adafactor keeps the optimizer state small enough for 40 GB GPUs")
    ap.add_argument("--shard", choices=["fsdp", "none"], default="fsdp",
                    help="none = plain single-GPU training (for small models on older cards)")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16",
                    help="Pascal/Volta have no bf16; use fp16 or fp32 there")
    ap.add_argument("--fp32-master-weights", action="store_true",
                    help="keep full-model parameters/gradients in FP32 with BF16 compute; "
                         "requires --dtype bf16 --shard none and more memory")
    ap.add_argument("--masked-sft-loss", action="store_true",
                    help="compute ordinary causal CE only at supervised positions; SFT only")
    ap.add_argument("--lora-r", type=int, default=0,
                    help="nonzero enables a parameter-efficient diagnostic adapter")
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-targets",
                    default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    ap.add_argument("--dpo-beta", type=float, default=0.1,
                    help="preference strength for --preference-data")
    ap.add_argument("--dpo-sft-weight", type=float, default=0.2,
                    help="chosen-response SFT anchor added to DPO loss")
    ap.add_argument("--sequential-preference-backward", action="store_true",
                    help="recompute one preference branch graph at a time (single process, shard none)")
    ap.add_argument("--reference-cache",
                    help="persistent cached reference log-probabilities for preference reruns")
    ap.add_argument("--reference-cache-key",
                    help="reviewed immutable base-model identity required with --reference-cache")
    args = ap.parse_args()
    modes = [bool(args.data), bool(args.tokens), bool(args.preference_data)]
    if sum(modes) != 1:
        ap.error("give exactly one of --data, --tokens, or --preference-data")
    if args.dpo_beta <= 0 or args.dpo_sft_weight < 0:
        ap.error("--dpo-beta must be positive and --dpo-sft-weight non-negative")
    preference_mode = bool(args.preference_data)
    if args.sequential_preference_backward and (not preference_mode or args.shard != "none"):
        ap.error("--sequential-preference-backward requires --preference-data and --shard none")
    if bool(args.reference_cache) != bool(args.reference_cache_key):
        ap.error("--reference-cache and --reference-cache-key must be given together")
    if args.reference_cache and not preference_mode:
        ap.error("--reference-cache is only valid with --preference-data")
    if args.lora_r and args.shard != "none":
        ap.error("the LoRA diagnostic path currently requires --shard none")

    try:
        precision = training_precision(args.dtype, args.fp32_master_weights)
    except ValueError as exc:
        ap.error(str(exc))
    if args.fp32_master_weights and (args.shard != "none" or args.lora_r):
        ap.error("--fp32-master-weights currently requires full training with --shard none")

    if args.masked_sft_loss and preference_mode:
        ap.error("--masked-sft-loss is only supported for SFT")

    use_cuda = torch.cuda.is_available()
    # A single-process run needs no NCCL, and a torch built without it (see
    # train/pascal-env.nix) must not try: TZ_BACKEND lets the caller choose.
    backend = os.environ.get("TZ_BACKEND") or ("nccl" if use_cuda else "gloo")
    dist.init_process_group(backend)
    rank, world = dist.get_rank(), dist.get_world_size()
    if preference_mode and world != 1:
        ap.error("cached-reference preference training currently requires one process")
    if use_cuda:
        torch.cuda.set_device(rank)
    device = torch.device("cuda:%d" % rank) if use_cuda else torch.device("cpu")
    is_main = rank == 0
    if is_main:
        os.makedirs(args.out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    source_path = args.data or args.preference_data
    tools_path = args.tools or (
        os.path.join(os.path.dirname(source_path), "tools.json") if source_path else "")
    tools = None
    if os.path.exists(tools_path):
        raw = json.load(open(tools_path))
        tools = [{
            "type": "function",
            "function": {
                "name": t["name"],
                "description": "Codex tool %s" % t["name"],
                "parameters": {
                    "type": "object",
                    "properties": {k: {"type": "string"} for k in t.get("argument_keys", [])},
                },
            },
        } for t in raw]

    if args.tokens:
        index_path = args.tokens_index or os.path.join(os.path.dirname(args.tokens), "index.json")
        ds = TokenSFT(args.tokens, index_path, args.seq_len, args.limit)
        if is_main:
            print("corpus: %d precomputed examples from %s" % (len(ds), args.tokens), flush=True)
    elif preference_mode:
        ds = PreferenceDataset(args.preference_data, tok, tools, args.seq_len, args.limit)
        if is_main:
            print("corpus: %d preference pairs from %s"
                  % (len(ds), args.preference_data), flush=True)
    else:
        ds = ChatSFT(args.data, tok, tools, args.seq_len, args.limit)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=17)
    collate_fn = (functools.partial(preference_collate, pad_id=tok.pad_token_id)
                  if preference_mode else functools.partial(collate, pad_id=tok.pad_token_id))
    reference_values = None
    reference_metadata = None
    if preference_mode and args.reference_cache:
        reference_metadata = reference_cache_metadata(
            args.preference_data, tools_path, args.reference_cache_key, tok,
            args.seq_len, args.limit, len(ds), execution={
                "compute_dtype": args.dtype,
                "parameter_dtype": "fp32" if args.fp32_master_weights else args.dtype,
                "autocast_cache_enabled": precision["autocast_cache_enabled"],
                "micro_batch": args.micro_batch,
                "response_logps_kernel": "supervised-fp32-ce",
            })
        reference_values = load_reference_cache(args.reference_cache, reference_metadata)
        if reference_values is not None:
            ds.set_reference(reference_values)
            if is_main:
                print("loaded %d cached reference log-probability pairs from %s"
                      % (len(reference_values), args.reference_cache), flush=True)

    model_dtype = precision["compute_dtype"]
    autocast_cache_enabled = precision["autocast_cache_enabled"]
    if is_main:
        print("training precision: parameters=%s compute=%s autocast_cache=%s"
              % (precision["parameter_dtype"], model_dtype, autocast_cache_enabled), flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=precision["parameter_dtype"], attn_implementation="sdpa")
    if args.lora_r:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout, bias="none", task_type="CAUSAL_LM",
            target_modules=[x.strip() for x in args.lora_targets.split(",") if x.strip()],
        ))
        model.enable_input_require_grads()
        if is_main:
            model.print_trainable_parameters()
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    if args.shard == "fsdp":
        layer_cls = type(model.model.layers[0])
        wrap_policy = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={layer_cls})
        mixed = None if model_dtype == torch.float32 else MixedPrecision(
            param_dtype=model_dtype, reduce_dtype=model_dtype, buffer_dtype=model_dtype)
        model = FSDP(
            model, auto_wrap_policy=wrap_policy,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            mixed_precision=mixed,
            device_id=rank,
        )
    else:
        model = model.to(device)

    if preference_mode and reference_values is None:
        reference_values = cache_reference_logps(
            model, ds, tok.pad_token_id, args.micro_batch,
            device, model_dtype, is_main, autocast_cache_enabled)
        if args.reference_cache:
            save_reference_cache(args.reference_cache, reference_metadata, reference_values)
            if is_main:
                print("saved %d reference log-probability pairs to %s"
                      % (len(reference_values), args.reference_cache), flush=True)
    loader = DataLoader(ds, batch_size=args.micro_batch, sampler=sampler,
                        collate_fn=collate_fn)

    if args.optim == "adafactor":
        from transformers.optimization import Adafactor
        optim = Adafactor((p for p in model.parameters() if p.requires_grad),
                          lr=args.lr, scale_parameter=False,
                          relative_step=False, warmup_init=False, weight_decay=0.0)
    else:
        optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    total_steps = args.max_steps or int(len(loader) * args.epochs / args.grad_accum)
    total_steps = max(total_steps, 1)

    def lr_at(step):
        if step < args.warmup_steps:
            return args.lr * (step + 1) / args.warmup_steps
        prog = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        return args.lr * 0.5 * (1 + torch.cos(torch.tensor(3.141592653589793 * min(prog, 1.0)))).item()

    step, micro, t0 = 0, 0, time.time()
    tokens_seen = 0
    metric_totals = {}
    metric_count = 0
    model.train()
    done = False
    for epoch in range(int(args.epochs) + 1):
        sampler.set_epoch(epoch)
        for batch in loader:
            backward_done = False
            enabled = use_cuda and model_dtype != torch.float32
            if preference_mode:
                chosen = branch_batch(batch, "chosen", device)
                rejected = branch_batch(batch, "rejected", device)
                reference_chosen = batch["reference_chosen_logp"].to(device)
                reference_rejected = batch["reference_rejected_logp"].to(device)
                if args.sequential_preference_backward:
                    metrics = sequential_preference_backward(
                        model, chosen, rejected, reference_chosen, reference_rejected,
                        args.dpo_beta, args.dpo_sft_weight, 1.0 / args.grad_accum,
                        device, model_dtype, autocast_cache_enabled)
                    backward_done = True
                else:
                    with torch.autocast("cuda", dtype=model_dtype, enabled=enabled,
                                        cache_enabled=autocast_cache_enabled):
                        chosen_out = model(input_ids=chosen["input_ids"],
                                           attention_mask=chosen["attention_mask"])
                        policy_chosen = response_logps(chosen_out.logits, chosen["labels"])
                        chosen_sft = mean_response_nll(policy_chosen, chosen["labels"])
                        rejected_out = model(input_ids=rejected["input_ids"],
                                             attention_mask=rejected["attention_mask"])
                        policy_rejected = response_logps(rejected_out.logits, rejected["labels"])
                        preference_loss = dpo_losses(
                            policy_chosen, policy_rejected,
                            reference_chosen, reference_rejected, args.dpo_beta).mean()
                        unscaled_loss = preference_loss + args.dpo_sft_weight * chosen_sft
                    preference_logits = dpo_logits(
                        policy_chosen, policy_rejected,
                        reference_chosen, reference_rejected, args.dpo_beta)
                    metrics = {
                        "loss": float(unscaled_loss.detach()),
                        "dpo": float(preference_loss.detach()),
                        "sft": float(chosen_sft.detach()),
                        "dpo_delta": float((preference_logits / args.dpo_beta).mean().detach()),
                        "dpo_logit": float(preference_logits.mean().detach()),
                        "pref_acc": float((preference_logits > 0).float().mean().detach()),
                    }
                    del chosen_out, rejected_out
                tokens_seen += int(chosen["attention_mask"].sum().item())
                tokens_seen += int(rejected["attention_mask"].sum().item())
            else:
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast("cuda", dtype=model_dtype, enabled=enabled,
                                    cache_enabled=autocast_cache_enabled):
                    if args.masked_sft_loss:
                        out = model(input_ids=batch["input_ids"],
                                    attention_mask=batch["attention_mask"])
                    else:
                        out = model(**batch)
                unscaled_loss = (masked_causal_loss(out.logits, batch["labels"])
                                 if args.masked_sft_loss else out.loss)
                # Do not keep output logits alive until the next forward call.
                del out
                metrics = {"loss": float(unscaled_loss.detach())}
                tokens_seen += int(batch["attention_mask"].sum().item())
            for key, value in metrics.items():
                metric_totals[key] = metric_totals.get(key, 0.0) + value
            metric_count += 1
            if not backward_done:
                loss = unscaled_loss / args.grad_accum
                loss.backward()
                del loss, unscaled_loss
            micro += 1
            if micro % args.grad_accum == 0:
                for g in optim.param_groups:
                    g["lr"] = lr_at(step)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
                optim.zero_grad(set_to_none=True)
                step_metrics = mean_metrics(metric_totals, metric_count)
                metric_totals = {}
                metric_count = 0
                step += 1
                if is_main and step % args.log_every == 0:
                    el = time.time() - t0
                    if preference_mode:
                        print(("step %d/%d loss %.4f dpo %.4f sft %.4f "
                               "dpo_delta %.3f dpo_logit %.3f pref_acc %.3f "
                               "lr %.2e tokens %d tok/s %.0f")
                              % (step, total_steps, step_metrics["loss"], step_metrics["dpo"],
                                 step_metrics["sft"], step_metrics["dpo_delta"],
                                 step_metrics["dpo_logit"], step_metrics["pref_acc"], lr_at(step),
                                 tokens_seen, tokens_seen / max(el, 1e-6)),
                              flush=True)
                    else:
                        print("step %d/%d loss %.4f lr %.2e tokens %d tok/s %.0f"
                              % (step, total_steps, step_metrics["loss"], lr_at(step),
                                 tokens_seen, tokens_seen / max(el, 1e-6)), flush=True)
                if args.save_every and step % args.save_every == 0:
                    save(model, tok, args.out, "step-%d" % step, rank)
                if step >= total_steps:
                    done = True
                    break
        if done:
            break

    if not args.no_final_save:
        save(model, tok, args.out, "final", rank)
    if is_main:
        print("done: %d steps, %d tokens, %.1f min%s"
              % (step, tokens_seen, (time.time() - t0) / 60,
                 " (final save skipped)" if args.no_final_save else ""))
    dist.destroy_process_group()


def save(model, tok, out, tag, rank):
    """Gather a full state dict on rank 0 and write HF-format weights."""
    if isinstance(model, FSDP):
        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
            sd = model.state_dict()
    else:
        sd = model.state_dict()  # --shard none: a plain module already holds it all
    if rank == 0:
        target = os.path.join(out, tag)
        os.makedirs(target, exist_ok=True)
        inner = model
        while hasattr(inner, "module"):
            inner = inner.module
        if hasattr(inner, "peft_config"):
            # Keep diagnostics as small deltas; merge only after a candidate passes.
            inner.save_pretrained(target, safe_serialization=True)
        else:
            inner.save_pretrained(target, state_dict=sd, safe_serialization=True)
        tok.save_pretrained(target)
        print("saved %s" % target, flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Rank bounded opaque choices by assistant-response likelihood."""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import tempfile
import time
from typing import Any

FORMAT = "tuzing-slot-choice-v1"
PROMPT_ID_RX = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,255}")
CHOICE_ID_RX = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
MAX_PROMPTS = 4096
MAX_CHOICES = 256
MAX_SEQUENCES = 65536
MAX_TEXT_BYTES = 1_048_576
MAX_INPUT_BYTES = 64 * 1_048_576
MAX_LINE_BYTES = 6 * MAX_TEXT_BYTES + 65_536
MAX_TOKEN_IDS = 8_388_608
ALLOWED_KEYS = {"id", "system", "user", "choices", "group", "case_id", "tier"}


def atomic_write(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
        pathlib.Path(temporary).replace(path)
    except BaseException:
        pathlib.Path(temporary).unlink(missing_ok=True)
        raise


def batches(items: list[dict[str, Any]], size: int):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def candidate_response(choice: str) -> str:
    return json.dumps({"format": FORMAT, "choice": choice}, ensure_ascii=False,
                      separators=(",", ":"), sort_keys=True)


def validate_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    if len(value.encode("utf-8")) > MAX_TEXT_BYTES:
        raise ValueError(f"{field} exceeds {MAX_TEXT_BYTES} UTF-8 bytes")
    return value


def validate_prompt(row: Any, index: int) -> dict[str, Any]:
    prefix = f"prompt[{index}]"
    if not isinstance(row, dict):
        raise ValueError(f"{prefix} must be an object")
    unknown = sorted(set(row) - ALLOWED_KEYS)
    missing = sorted({"id", "system", "user", "choices"} - set(row))
    if unknown:
        raise ValueError(f"{prefix} has unknown keys: {', '.join(unknown)}")
    if missing:
        raise ValueError(f"{prefix} is missing keys: {', '.join(missing)}")
    prompt_id = validate_text(row["id"], f"{prefix}.id")
    if not PROMPT_ID_RX.fullmatch(prompt_id):
        raise ValueError(f"{prefix}.id is not a managed prompt ID")
    validate_text(row["system"], f"{prefix}.system")
    validate_text(row["user"], f"{prefix}.user")
    choices = row["choices"]
    if not isinstance(choices, list) or not 2 <= len(choices) <= MAX_CHOICES:
        raise ValueError(f"{prefix}.choices must contain 2-{MAX_CHOICES} IDs")
    if any(not isinstance(choice, str) or not CHOICE_ID_RX.fullmatch(choice)
           for choice in choices):
        raise ValueError(f"{prefix}.choices contains an invalid ID")
    if len(choices) != len(set(choices)):
        raise ValueError(f"{prefix}.choices contains duplicate IDs")
    for key in ("group", "case_id", "tier"):
        if key in row:
            validate_text(row[key], f"{prefix}.{key}")
    return row


def load_prompts(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    ids = set()
    total_bytes = sequences = line_number = 0
    with path.open("rb") as source:
        while True:
            line = source.readline(MAX_LINE_BYTES + 1)
            if not line:
                break
            line_number += 1
            total_bytes += len(line)
            if len(line) > MAX_LINE_BYTES or total_bytes > MAX_INPUT_BYTES:
                raise ValueError(f"prompt file exceeds byte limit on line {line_number}")
            if not line.strip():
                continue
            if len(rows) >= MAX_PROMPTS:
                raise ValueError(f"prompt file exceeds {MAX_PROMPTS} rows")
            try:
                raw = json.loads(line.decode("utf-8"), object_pairs_hook=unique_object,
                                 parse_constant=reject_constant)
            except ValueError as exc:
                raise ValueError(f"invalid JSON on line {line_number}: {exc}") from exc
            row = validate_prompt(raw, len(rows))
            if row["id"] in ids:
                raise ValueError("prompt file contains duplicate IDs")
            ids.add(row["id"])
            sequences += len(row["choices"])
            if sequences > MAX_SEQUENCES:
                raise ValueError(f"prompt file exceeds {MAX_SEQUENCES} candidate sequences")
            rows.append(row)
    if not rows:
        raise ValueError("prompt file is empty")
    return rows


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {value}")


def rank_choice_scores(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float | None]:
    if not rows:
        raise ValueError("choice score list is empty")
    if any(not math.isfinite(row["sum_logprob"]) for row in rows):
        raise ValueError("choice scores must be finite")
    ranked = sorted(rows, key=lambda row: (-row["sum_logprob"], row["choice"]))
    margin = (ranked[0]["sum_logprob"] - ranked[1]["sum_logprob"]
              if len(ranked) > 1 else None)
    return ranked, margin


def prepare_samples(prompts: list[dict[str, Any]], tokenizer: Any,
                    max_tokens: int) -> tuple[list[dict[str, Any]], int]:
    samples: list[dict[str, Any]] = []
    max_seen = 0
    total_tokens = 0
    for prompt in prompts:
        messages = [{"role": "system", "content": prompt["system"]},
                    {"role": "user", "content": prompt["user"]}]
        prefix = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=True)["input_ids"]
        if not prefix:
            raise ValueError(f"chat-template prefix is empty: {prompt['id']}")
        response_lengths = set()
        for choice in prompt["choices"]:
            response = candidate_response(choice)
            full = tokenizer.apply_chat_template(
                messages + [{"role": "assistant", "content": response}],
                tokenize=True, add_generation_prompt=False, enable_thinking=False,
                return_dict=True)["input_ids"]
            if full[:len(prefix)] != prefix:
                raise ValueError(f"chat-template prefix mismatch: {prompt['id']}")
            if len(full) > max_tokens:
                raise ValueError(
                    f"candidate exceeds --max-tokens: {prompt['id']} {len(full)}")
            if len(full) <= len(prefix):
                raise ValueError(f"candidate has no assistant tokens: {prompt['id']}")
            response_lengths.add(len(full) - len(prefix))
            total_tokens += len(full)
            if total_tokens > MAX_TOKEN_IDS:
                raise ValueError(f"candidate tokens exceed {MAX_TOKEN_IDS}; split the input run")
            samples.append({"id": prompt["id"], "choice": choice,
                            "input_ids": full, "prompt_len": len(prefix)})
            max_seen = max(max_seen, len(full))
        if len(response_lengths) != 1:
            raise ValueError(
                f"choices tokenize to unequal assistant lengths: {prompt['id']} "
                f"{sorted(response_lengths)}; remap them to fixed-width opaque IDs")

    return samples, max_seen


def score_batch(logits: Any, ids: Any, batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Score only assistant positions, excluding prompt and right-padding tokens."""
    import torch

    results = []
    for position, row in enumerate(batch):
        end = len(row["input_ids"])
        start = row["prompt_len"]
        # Slice before converting to FP32: prompt-wide probabilities are unused
        # and can consume tens of GB for a long-context candidate batch.
        log_probs = torch.log_softmax(logits[position, start - 1:end - 1].float(), dim=-1)
        targets = ids[position, start:end]
        token_scores = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        total = float(token_scores.sum().item())
        mean = float(token_scores.mean().item())
        if not math.isfinite(total) or not math.isfinite(mean):
            raise ValueError(f"non-finite model scores: {row['id']} {row['choice']}")
        results.append({"choice": row["choice"], "sum_logprob": total,
                        "mean_logprob": mean, "response_tokens": end - start})
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error("--batch-size must be positive")
    if args.max_tokens < 1:
        ap.error("--max-tokens must be positive")

    prompts = load_prompts(pathlib.Path(args.prompts))
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16,
             "fp32": torch.float32}[args.dtype]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    samples, max_seen = prepare_samples(prompts, tokenizer, args.max_tokens)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, device_map="auto", attn_implementation="sdpa")
    label = args.model
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        label = args.adapter
    model.eval()

    scores: dict[str, list[dict[str, Any]]] = {row["id"]: [] for row in prompts}
    started = time.monotonic()
    completed = 0
    with torch.inference_mode():
        for batch in batches(samples, args.batch_size):
            width = max(len(row["input_ids"]) for row in batch)
            input_ids = []
            attention_mask = []
            for row in batch:
                padding = width - len(row["input_ids"])
                input_ids.append(row["input_ids"] + [tokenizer.pad_token_id] * padding)
                attention_mask.append([1] * len(row["input_ids"]) + [0] * padding)
            ids = torch.tensor(input_ids, dtype=torch.long, device=model.device)
            mask = torch.tensor(attention_mask, dtype=torch.long, device=model.device)
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            for row, score in zip(batch, score_batch(logits, ids, batch)):
                scores[row["id"]].append(score)
            del logits, ids, mask
            completed += len(batch)
            if completed % max(args.batch_size * 10, 1) == 0 or completed == len(samples):
                print(f"[{completed}/{len(samples)}]", flush=True)

    results = []
    by_id = {row["id"]: row for row in prompts}
    for prompt_id in [row["id"] for row in prompts]:
        ranked, margin = rank_choice_scores(scores[prompt_id])
        prompt = by_id[prompt_id]
        result = {
            "id": prompt_id, "model": label, "choice": ranked[0]["choice"],
            "response": candidate_response(ranked[0]["choice"]),
            "margin": margin, "scores": ranked,
        }
        for key in ("group", "case_id", "tier"):
            if key in prompt:
                result[key] = prompt[key]
        results.append(result)

    out_path = pathlib.Path(args.out)
    atomic_write(out_path, "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in results))
    summary = {
        "format": "tuzing-hf-choice-run-v1", "model": args.model,
        "adapter": args.adapter, "prompts": len(prompts),
        "candidate_sequences": len(samples), "batch_size": args.batch_size,
        "max_sequence_tokens": max_seen,
        "equal_length_choices": True,
        "elapsed_s": round(time.monotonic() - started, 3),
    }
    atomic_write(pathlib.Path(str(out_path) + ".run.json"),
                 json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

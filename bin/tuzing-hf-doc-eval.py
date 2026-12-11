#!/usr/bin/env python3
"""Run frozen document prompts directly against a HF base or PEFT adapter."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import pathlib
import tempfile
import time
from typing import Any

MAX_ROWS = 4096
MAX_FILE_BYTES = 64 * 1_048_576
MAX_LINE_BYTES = 8 * 1_048_576
MAX_TEXT_BYTES = 1_048_576


def atomic_write(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
        pathlib.Path(tmp).replace(path)
    except BaseException:
        pathlib.Path(tmp).unlink(missing_ok=True)
        raise


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"non-finite JSON constant: {value}")


def finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("non-finite JSON number")
    return result


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    total = 0
    with path.open("rb") as source:
        while True:
            line = source.readline(MAX_LINE_BYTES + 1)
            if not line:
                break
            total += len(line)
            if len(line) > MAX_LINE_BYTES or total > MAX_FILE_BYTES:
                raise ValueError("JSONL input exceeds byte limit")
            if not line.strip():
                continue
            if len(rows) >= MAX_ROWS:
                raise ValueError("JSONL input exceeds row limit")
            row = json.loads(line.decode("utf-8"), object_pairs_hook=unique_object,
                             parse_constant=reject_constant, parse_float=finite_float)
            if not isinstance(row, dict):
                raise ValueError("JSONL records must be objects")
            rows.append(row)
    return rows


def load_prompts(path: pathlib.Path, tiers: set[str], ids: set[str]) -> list[dict[str, Any]]:
    rows = load_jsonl(path)
    seen = set()
    for row in rows:
        native = row.get("response_contract") == "assistant_message"
        for field in (("id", "tier") if native else ("id", "tier", "system", "user")):
            value = row.get(field)
            if (not isinstance(value, str) or not value.strip()
                    or len(value.encode("utf-8")) > MAX_TEXT_BYTES):
                raise ValueError(f"prompt {field} must be nonempty, bounded text")
        if native:
            import importlib.util
            spec = importlib.util.spec_from_file_location("tz_message_eval", pathlib.Path(__file__).with_name("tuzing-doc-eval.py"))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.validate_message_packet(row)
            if len(json.dumps(row, ensure_ascii=False).encode()) > MAX_TEXT_BYTES:
                raise ValueError("message prompt exceeds byte limit")
        if len(row["id"].encode("utf-8")) > 256 or row["id"] in seen:
            raise ValueError("prompt IDs must be unique and at most 256 bytes")
        seen.add(row["id"])
    if ids - seen:
        raise ValueError("requested prompt IDs are absent from input")
    rows = [row for row in rows if (not tiers or row["tier"] in tiers)
            and (not ids or row["id"] in ids)]
    if not rows:
        raise ValueError("prompt selection is empty")
    return rows


def snapshot_identity(reference: str | None) -> dict[str, Any] | None:
    """Detect ordinary local snapshot changes, without hashing huge weight files."""
    if reference is None:
        return None
    root = pathlib.Path(reference)
    if not root.is_dir():
        return {"reference": reference, "local_snapshot": None}
    entries = []
    pending = [root]
    inspected = 0
    while pending:
        for item in pending.pop().iterdir():
            inspected += 1
            if inspected > 4096:
                raise ValueError("model snapshot exceeds entry-count limit")
            if item.is_dir():
                if item.is_symlink():
                    raise ValueError("nested symlink directories are not supported for snapshot identity")
                pending.append(item)
                continue
            if item.suffix not in {".json", ".safetensors", ".bin", ".model", ".txt", ".jinja", ".tiktoken"}:
                continue
            if not item.is_file():
                raise ValueError(f"snapshot input is not a regular file: {item.name}")
            stat = item.stat()
            entries.append({"name": item.relative_to(root).as_posix(), "path": str(item.resolve()),
                            "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                            "ctime_ns": stat.st_ctime_ns, "inode": stat.st_ino,
                            "device": stat.st_dev})
    entries.sort(key=lambda entry: entry["name"])
    if not entries:
        raise ValueError("local model snapshot has no model/tokenizer/config files")
    return {"reference": reference, "local_snapshot": str(root.resolve()), "files": entries}


def runtime_versions() -> dict[str, str | None]:
    versions = {}
    for name in ("torch", "transformers", "peft", "tokenizers", "accelerate"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def resume_contract(prompts: list[dict[str, Any]], *, model: str, adapter: str | None,
                    dtype: str, batch_size: int, max_input_tokens: int,
                    max_new_tokens: int) -> dict[str, Any]:
    actual_inputs = [{k: row[k] for k in
                      (("id", "tier", "response_contract", "messages", "tools")
                       if row.get("response_contract") == "assistant_message"
                       else ("id", "tier", "system", "user")) if k in row} for row in prompts]
    payload = json.dumps(actual_inputs, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {"format": "tuzing-hf-document-resume-v1",
            "prompts_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            "prompts": len(prompts), "model": snapshot_identity(model),
            "adapter": snapshot_identity(adapter), "dtype": dtype,
            "batch_size": batch_size, "max_input_tokens": max_input_tokens,
            "max_new_tokens": max_new_tokens, "do_sample": False,
            "padding_side": "left", "enable_thinking": False,
            "runtime": runtime_versions(),
            "evaluator_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()}


def load_resume(out: pathlib.Path, prompts: list[dict[str, Any]],
                contract: dict[str, Any]) -> list[dict[str, Any]]:
    for name in ("model", "adapter"):
        if contract[name] is not None and contract[name]["local_snapshot"] is None:
            raise ValueError("resume requires immutable local model/adapter snapshots, not remote aliases")
    identity_path = pathlib.Path(str(out) + ".resume.json")
    if not identity_path.is_file():
        raise ValueError("resume contract missing; preserve legacy output and start a separate run")
    with identity_path.open("rb") as source:
        encoded = source.read(4 * 1_048_576 + 1)
    if len(encoded) > 4 * 1_048_576:
        raise ValueError("resume contract exceeds byte limit")
    saved = json.loads(encoded.decode("utf-8"), object_pairs_hook=unique_object,
                       parse_constant=reject_constant, parse_float=finite_float)
    if canonical_json(saved) != canonical_json(contract):
        raise ValueError("resume contract mismatch: prompts, snapshot, runtime, or generation settings changed")
    rows = load_jsonl(out) if out.exists() else []
    if len(rows) > len(prompts):
        raise ValueError("resume output has more rows than prompts")
    size = contract["batch_size"]
    if len(rows) != len(prompts) and len(rows) % size:
        raise ValueError("resume output ends inside an original batch")
    label = (contract["adapter"] or contract["model"])["reference"]
    for i, row in enumerate(rows):
        batch_start = (i // size) * size
        expected_size = min(size, len(prompts) - batch_start)
        if (row.get("id") != prompts[i]["id"] or row.get("tier") != prompts[i]["tier"]
                or row.get("model") != label or type(row.get("batch_size")) is not int
                or row["batch_size"] != expected_size):
            raise ValueError("resume output is not an exact prefix of the original batch plan")
        if (type(row.get("valid_json_extracted")) is not bool
                or not isinstance(row.get("raw"), str) or not isinstance(row.get("response"), str)):
            raise ValueError("resume prediction has invalid response fields")
        parsed = first_object(row["raw"])
        if (row["valid_json_extracted"] != (parsed is not None)
                or row["response"] != (parsed if parsed is not None else row["raw"])):
            raise ValueError("resume prediction has inconsistent raw/response fields")
        for key, maximum in (("input_tokens", contract["max_input_tokens"]),
                             ("output_tokens", contract["max_new_tokens"])):
            if type(row.get(key)) is not int or not 0 <= row[key] <= maximum:
                raise ValueError("resume prediction has invalid token counts")
        if (type(row.get("latency_s")) not in (int, float)
                or not math.isfinite(row["latency_s"]) or row["latency_s"] < 0):
            raise ValueError("resume prediction has invalid latency")
    return rows


def write_summary(out, contract, rows, elapsed_s, resumed_rows):
    summary = {"format": "tuzing-hf-document-eval-run-v1",
               "model": contract["model"]["reference"],
               "adapter": contract["adapter"]["reference"] if contract["adapter"] else None,
               "prompts": contract["prompts"], "completed": len(rows),
               "valid_json_extracted": sum(row["valid_json_extracted"] for row in rows),
               "batch_size": contract["batch_size"], "dtype": contract["dtype"],
               "max_input_tokens": contract["max_input_tokens"],
               "max_new_tokens": contract["max_new_tokens"],
               "resume_contract": str(out) + ".resume.json", "resumed_rows": resumed_rows,
               "elapsed_s": round(elapsed_s, 3)}
    atomic_write(pathlib.Path(str(out) + ".run.json"), json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def batches(items: list[dict[str, Any]], size: int):
    """Yield stable bounded groups; generation may depend on group composition."""
    for start in range(0, len(items), size):
        yield items[start:start + size]


def first_object(text: str) -> str | None:
    start = None
    depth = 0
    quoted = False
    escape = False
    for i, char in enumerate(text):
        if quoted:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char == "{":
            if depth == 0:
                start = i
            depth += 1
        elif char == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                candidate = text[start:i + 1]
                try:
                    value = json.loads(candidate)
                    if isinstance(value, dict):
                        return json.dumps(value, ensure_ascii=False, sort_keys=True)
                except json.JSONDecodeError:
                    start = None
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tier", action="append", default=[])
    ap.add_argument("--id", action="append", default=[])
    ap.add_argument("--max-input-tokens", type=int, default=32768)
    ap.add_argument("--max-new-tokens", type=int, default=3072)
    ap.add_argument("--batch-size", type=int, default=1,
                    help="generation batch size; keep fixed when comparing checkpoints")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if min(args.batch_size, args.max_input_tokens, args.max_new_tokens) < 1:
        ap.error("batch size and token limits must be positive")

    prompts_path, out_path = pathlib.Path(args.prompts), pathlib.Path(args.out)
    identity_path = pathlib.Path(str(out_path) + ".resume.json")
    summary_path = pathlib.Path(str(out_path) + ".run.json")
    if prompts_path.resolve() in {out_path.resolve(), identity_path.resolve(), summary_path.resolve()}:
        ap.error("outputs must not overwrite prompt input")
    for reference in (args.model, args.adapter):
        if reference and pathlib.Path(reference).is_dir():
            root = pathlib.Path(reference).resolve()
            if any(path.resolve().is_relative_to(root) for path in (out_path, identity_path, summary_path)):
                ap.error("evaluation outputs must be outside immutable model/adapter snapshots")
    prompts = load_prompts(prompts_path, set(args.tier), set(args.id))
    contract = resume_contract(
        prompts, model=args.model, adapter=args.adapter, dtype=args.dtype,
        batch_size=args.batch_size, max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens)
    if args.resume:
        rows = load_resume(out_path, prompts, contract)
    else:
        if out_path.exists():
            raise ValueError("prediction output exists; use compatible --resume or a separate output path")
        rows = []
        atomic_write(identity_path, json.dumps(contract, indent=2, sort_keys=True) + "\n")
    completed = resumed_rows = len(rows)
    pending = prompts[completed:]
    started = time.monotonic()
    if not pending:
        write_summary(out_path, contract, rows, 0.0, resumed_rows)
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, device_map="auto", attn_implementation="sdpa")
    label = args.model
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        label = args.adapter
    model.eval()
    if (snapshot_identity(args.model) != contract["model"]
            or snapshot_identity(args.adapter) != contract["adapter"]):
        raise ValueError("model snapshot changed while loading; no predictions were written")
    for prompt_batch in batches(pending, args.batch_size):
        rendered = []
        for prompt in prompt_batch:
            messages = prompt.get("messages") or [{"role": "system", "content": prompt["system"]},
                                                   {"role": "user", "content": prompt["user"]}]
            messages = json.loads(json.dumps(messages))
            for message in messages:
                for call in message.get("tool_calls", []):
                    fn = call["function"]
                    if isinstance(fn.get("arguments"), str):
                        fn["arguments"] = json.loads(fn["arguments"])
            rendered.append(tokenizer.apply_chat_template(
                messages, tools=prompt.get("tools"), tokenize=False, add_generation_prompt=True,
                enable_thinking=False))
            if prompt.get("response_contract") == "assistant_message":
                if len(tokenizer.encode(rendered[-1], add_special_tokens=False)) > args.max_input_tokens:
                    raise ValueError("message packet would be truncated; refuse changed evaluation input")
        inputs = tokenizer(rendered, return_tensors="pt", padding=True,
                           truncation=True, max_length=args.max_input_tokens).to(model.device)
        began = time.monotonic()
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        batch_latency = round(time.monotonic() - began, 3)
        input_width = inputs["input_ids"].shape[1]
        for position, prompt in enumerate(prompt_batch):
            new_tokens = generated[position, input_width:]
            raw = tokenizer.decode(new_tokens, skip_special_tokens=True)
            parsed = first_object(raw)
            output_tokens = int(new_tokens.shape[0])
            eos = (new_tokens == tokenizer.eos_token_id).nonzero()
            if eos.numel():
                output_tokens = int(eos[0].item()) + 1
            native = prompt.get("response_contract") == "assistant_message"
            if native:
                # Keep tool-call delimiters; skip_special_tokens can erase their meaning.
                end = output_tokens - 1 if eos.numel() else output_tokens
                raw = tokenizer.decode(new_tokens[:end], skip_special_tokens=False)
                parsed = None
            row = {"id": prompt["id"], "tier": prompt["tier"], "model": label,
                   "response": parsed if parsed is not None else raw,
                   "raw": raw, "valid_json_extracted": parsed is not None,
                   "input_tokens": int(inputs["attention_mask"][position].sum().item()),
                   "output_tokens": output_tokens,
                   "latency_s": batch_latency, "batch_size": len(prompt_batch)}
            if native:
                row["response_contract"] = "assistant_message"
                row["finish_reason"] = "stop" if eos.numel() else "length"
            rows.append(row)
            completed += 1
            print(f"[{completed}/{len(prompts)}] {prompt['id']} input={row['input_tokens']} "
                  f"output={row['output_tokens']} json={row['valid_json_extracted']} "
                  f"batch={len(prompt_batch)} {row['latency_s']}s", flush=True)
        encoded_rows = "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in rows)
        if len(encoded_rows.encode("utf-8")) > MAX_FILE_BYTES:
            raise ValueError("prediction output exceeds byte limit; split the prompt run")
        atomic_write(out_path, encoded_rows)
    write_summary(out_path, contract, rows, time.monotonic() - started, resumed_rows)


if __name__ == "__main__":
    main()

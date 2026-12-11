#!/usr/bin/env python3
"""Precompute token ids + assistant-only labels for the SFT set, fully offline.

Why: rendering a chat template is Python/Jinja bound. Doing it on the rented box
costs paid minutes and hid three bugs (tool-call argument shape, an all-zero
assistant mask -> NaN loss, a tools schema the template rejects). This does the
work here for free and ships ~1 byte per token instead.

Outputs (under --out):
  train.bin    int32 stream: [n_ids, ids..., n_labels, labels...] per example
  index.json   per-example offsets, lengths, supervised-token counts, flags
  stats.json   rate, length percentiles, empty-supervision count, tools verdict
"""
import argparse
import json
import os
import re
import struct
import time

# The checkpoint's template refuses to render a conversation with no real user
# query ("No user query found in messages."). 51% of the SFT set are
# continuation chunks that legitimately have none, so the guard is stripped for
# training-data rendering. Verified format-neutral: conversations that do have a
# user turn render byte-identically with and without it.
USER_GUARD = re.compile(
    r"\{\%- if ns\.multi_step_tool %\}\s*"
    r"\{\{- raise_exception\('No user query found in messages\.'\) \}\}\s*"
    r"\{\%- endif %\}\n?"
)

COERCED_ARGS = []


def fix_tool_args(msgs):
    """OpenAI tool-call arguments -> mapping, as the template wants.

    Some recorded calls carry a raw patch body instead of JSON (2,686 of 7,156
    argument blobs); those are wrapped as {"_raw": ...} so the template can
    still render the call instead of dying on `arguments|items`.
    """
    out = []
    for m in msgs:
        m = dict(m)
        calls = m.get("tool_calls")
        if calls:
            converted = []
            for call in calls:
                call = dict(call)
                fn = dict(call.get("function") or {})
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"])
                    except ValueError:
                        fn["arguments"] = {"_raw": fn["arguments"]}
                        COERCED_ARGS.append(1)
                call["function"] = fn
                converted.append(call)
            m["tool_calls"] = converted
        out.append(m)
    return out


def load_tokenizer(tok_file, template_file, tok_config_file, strip_user_guard=True):
    try:
        from transformers import PreTrainedTokenizerFast
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "token precomputation requires transformers; run in the pinned train environment"
        ) from exc
    kw = {"tokenizer_file": tok_file}
    if template_file and os.path.exists(template_file):
        template = open(template_file, encoding="utf-8").read()
        if strip_user_guard:
            template, removed = USER_GUARD.subn("", template)
            if removed != 1:
                raise SystemExit(
                    "expected exactly one user-query guard in the template, removed %d" % removed
                )
        kw["chat_template"] = template
    if tok_config_file and os.path.exists(tok_config_file):
        cfg = json.load(open(tok_config_file, encoding="utf-8"))
        for key in ("eos_token", "pad_token", "bos_token", "unk_token"):
            if isinstance(cfg.get(key), str):
                kw[key] = cfg[key]
    return PreTrainedTokenizerFast(**kw)


def render(tok, msgs, tools, seq_len):
    return tok.apply_chat_template(
        msgs, tools=tools, tokenize=True, return_dict=True,
        truncation=True, max_length=seq_len,
    )["input_ids"]


MASK_FALLBACKS = []


def mask_by_prefix(tok, msgs, tools, seq_len, ids):
    """Reference implementation: diff consecutive prefix renders.

    Correct for any template, but costs one full render per assistant turn
    (~n renders of up to seq_len tokens per example) - far too slow for the
    whole corpus. Kept as the fallback and as the oracle the fast path is
    tested against.
    """
    mask = [0] * len(ids)
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        start = min(len(render(tok, msgs[:i], tools, seq_len)), len(ids))
        end = min(len(render(tok, msgs[: i + 1], tools, seq_len)), len(ids))
        for j in range(start, end):
            mask[j] = 1
    return mask


def mask_fast(tok, msgs, tools, seq_len, ids):
    """Single pass: render each message alone and require the concatenation to
    reproduce the full render exactly. If it does, the token ranges are known
    without any prefix re-rendering. Otherwise fall back."""
    parts = []
    for m in msgs:
        try:
            parts.append(render(tok, [m], tools, seq_len))
        except Exception:  # a message that cannot stand alone -> fallback
            MASK_FALLBACKS.append(1)
            return mask_by_prefix(tok, msgs, tools, seq_len, ids)
    cat = [t for p in parts for t in p][: len(ids)]
    if cat != ids:
        MASK_FALLBACKS.append(1)
        return mask_by_prefix(tok, msgs, tools, seq_len, ids)
    mask = [0] * len(ids)
    pos = 0
    for m, p in zip(msgs, parts):
        if m.get("role") == "assistant":
            for j in range(pos, min(pos + len(p), len(ids))):
                mask[j] = 1
        pos += len(p)
    return mask


def encode(tok, msgs, tools, seq_len, fast=True, last_only=False):
    """ids + assistant-only mask."""
    if last_only and (not msgs or msgs[-1].get("role") != "assistant"):
        raise ValueError("last_assistant supervision requires a final assistant target")
    ids = render(tok, msgs, tools, seq_len + 1 if last_only else seq_len)
    if last_only:
        if len(ids) > seq_len:
            raise ValueError("reviewed target would be truncated")
        start = len(render(tok, msgs[:-1], tools, seq_len))
        mask = [int(i >= start) for i in range(len(ids))]
    else:
        mask = mask_fast(tok, msgs, tools, seq_len, ids) if fast else mask_by_prefix(tok, msgs, tools, seq_len, ids)
    if not any(mask):
        raise ValueError("assistant response missing or truncated before supervision")
    return ids, mask


def percentile(values, q):
    if not values:
        return 0
    index = min(len(values) - 1, int(round(q * (len(values) - 1))))
    return sorted(values)[index]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/independent/train.jsonl")
    ap.add_argument("--tools", default="data/sft/tools.json")
    # Defaults point at the files checked into the repo, so a clean checkout
    # needs no network and no /tmp staging.
    ap.add_argument("--tokenizer", default="data/sft/tokenizer.json.resolved")
    ap.add_argument("--template", default="data/sft/chat_template.jinja")
    ap.add_argument("--tokenizer-config", default="data/sft/tokenizer_config.json")
    ap.add_argument("--out", default="runs/tokens")
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--keep-user-guard", action="store_true",
                    help="render with the unmodified template (drops ~51%% of the set)")
    ap.add_argument("--mask", choices=["fast", "prefix"], default="fast",
                    help="fast = single-pass with a prefix-diff fallback; prefix = oracle only")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tok = load_tokenizer(args.tokenizer, args.template, args.tokenizer_config,
                         strip_user_guard=not args.keep_user_guard)
    if getattr(tok, "chat_template", None):
        open(os.path.join(args.out, "chat_template_training.jinja"), "w", encoding="utf-8").write(tok.chat_template)
    tools = json.load(open(args.tools, encoding="utf-8")) if os.path.exists(args.tools) else None
    rows = []
    with open(args.data, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if args.limit and i >= args.limit:
                break
            rows.append(json.loads(line))

    # tools verdict: does the template accept our OpenAI-style tool list at all?
    tools_verdict = {"skipped": True}
    if tools and rows:
        try:
            render(tok, fix_tool_args(rows[0]["messages"]), tools, args.seq_len)
            tools_verdict = {"skipped": False, "ok": True}
        except Exception as exc:  # noqa: BLE001 - we want the message for the record
            tools_verdict = {"skipped": False, "ok": False, "error": str(exc)[:200]}

    t0 = time.time()
    index, lengths, sup_counts, empties, truncated = [], [], [], 0, 0
    failures = []
    with open(os.path.join(args.out, "train.bin"), "wb") as blob:
        for i, row in enumerate(rows):
            msgs = fix_tool_args(row["messages"])
            if not any(m.get("role") == "assistant" for m in msgs):
                # Chunks that end on a tool result carry no target to learn.
                failures.append({"i": i, "reason": "no assistant turn (no target)"})
                continue
            try:
                # tools off is the plan's default: the message history still
                # carries the recorded calls, and the schema shape is unresolved.
                scope = row.get("loss_scope", "all_assistant")
                if scope not in {"all_assistant", "last_assistant"}:
                    raise ValueError("unknown loss_scope")
                ids, mask = encode(tok, msgs, row.get("tools"), args.seq_len,
                                   fast=(args.mask == "fast"), last_only=scope == "last_assistant")
            except Exception as exc:  # noqa: BLE001 - record why, keep going
                failures.append({"i": i, "reason": "%s: %s" % (type(exc).__name__, str(exc)[:90])})
                continue
            labels = [t if m else -100 for t, m in zip(ids, mask)]
            offset = blob.tell()
            blob.write(struct.pack("<i", len(ids)))
            blob.write(struct.pack("<%di" % len(ids), *ids))
            blob.write(struct.pack("<i", len(labels)))
            blob.write(struct.pack("<%di" % len(labels), *labels))
            supervised = sum(mask)
            if supervised == 0:
                empties += 1
            if len(ids) >= args.seq_len:
                truncated += 1
            lengths.append(len(ids))
            sup_counts.append(supervised)
            index.append({"i": i, "offset": offset, "n": len(ids), "supervised": supervised})
            if (i + 1) % 25 == 0:
                rate = (i + 1) / max(time.time() - t0, 1e-6)
                print("  %d/%d examples, %.2f/s, %.1f min elapsed" % (i + 1, len(rows), rate, (time.time() - t0) / 60), flush=True)

    elapsed = time.time() - t0
    reasons = {}
    for f in failures:
        reasons[f["reason"]] = reasons.get(f["reason"], 0) + 1
    stats = {
        "examples": len(rows),
        "examples_written": len(index),
        "examples_skipped": len(failures),
        "skip_reasons": reasons,
        "non_json_args_coerced": len(COERCED_ARGS),
        "mask_fallbacks": len(MASK_FALLBACKS),
        "mask_mode": args.mask,
        "user_guard_stripped": not args.keep_user_guard,
        "seq_len": args.seq_len,
        "seconds": round(elapsed, 1),
        "examples_per_second": round(len(rows) / max(elapsed, 1e-6), 3),
        "tokens_total": sum(lengths),
        "supervised_tokens_total": sum(sup_counts),
        "length_p50": percentile(lengths, 0.50),
        "length_p90": percentile(lengths, 0.90),
        "length_p99": percentile(lengths, 0.99),
        "length_max": max(lengths) if lengths else 0,
        "at_or_over_seq_len": truncated,
        "empty_supervision_rows": empties,
        "supervised_p50": percentile(sup_counts, 0.50),
        "tools_verdict": tools_verdict,
        "tokenizer_vocab": tok.vocab_size,
    }
    json.dump(stats, open(os.path.join(args.out, "stats.json"), "w"), indent=2)
    json.dump(index, open(os.path.join(args.out, "index.json"), "w"))
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()

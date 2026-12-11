#!/usr/bin/env python3
"""Generate faithful, prefix-only thinking traces for real decisions.

Why
---
The tuned model has to follow the operator's working method - understand first,
keep policy and gate, verify before claiming, keep its own docs, report failure
truthfully. The transcripts show what happened, never the thinking. This tool
asks DeepSeek Flash for that thinking, one decision at a time, using only what
was knowable at that moment, and records the price of every call.

Faithfulness rules (in the prompt here, re-checked by tuzing-trace-check.py)
---------------------------------------------------------------------------
* prefix only: nothing that happened after the action may appear in the trace;
* no invented tool output, measurement, file content or success;
* the action is ground truth: explain it, criticise it when it was poor, never
  rewrite it;
* verification beats confidence; uncertainty is stated, not guessed.

Money
-----
Prices are the official list (USD per 1M tokens, fetched 2026-09-19) applied per
call by the off-peak/peak clock, so the ledger is in real dollars. The run stops
at --cap (default 50.0).

Runs are started from a snajpagent session; the ledger and stats it writes are
the attribution record when the account also carries unrelated traffic.
"""

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY_FILE = os.environ.get("TZ_DS_KEY_FILE")
API_URL = os.environ.get("TZ_DS_API_URL", "https://api.deepseek.com/v1/responses")


def api_key() -> str:
    key = os.environ.get("DEEPSEEK_API_KEY")
    if key:
        return key
    if KEY_FILE:
        with open(KEY_FILE, encoding="utf-8") as key_file:
            return key_file.read().strip()
    raise SystemExit("set DEEPSEEK_API_KEY or TZ_DS_KEY_FILE before calling the provider")

# Official list price, USD per 1M tokens (api-docs.deepseek.com/quick_start/pricing,
# fetched 2026-09-19). Peak hours are half price off-peak.
PRICES = {
    "deepseek-flash": {
        "off": {"hit": 0.003, "miss": 0.15, "out": 0.60},
        "peak": {"hit": 0.006, "miss": 0.30, "out": 1.20},
    },
    "deepseek-v4-pro": {
        "off": {"hit": 0.022, "miss": 0.66, "out": 1.98},
        "peak": {"hit": 0.044, "miss": 1.32, "out": 3.96},
    },
}
PEAK_WINDOWS = ((1, 4), (6, 10))  # UTC hours, Monday-Friday

VERIFY_HINTS = ("test", "build", "check", "verify", "diff", "status", "log", "hash", "df", "curl", "systemctl", "git")
ERROR_HINTS = ("error", "exception", "traceback", "failed", "failure", "not found", "denied", "refused", "timeout")

DISCIPLINE = """You write the thinking that should have preceded one action in a real engineering transcript.

The transcript is an operator working with an AI coding agent on real systems. The
method this project teaches is: understand before acting; keep repeated rules
(policy) and conditions for dependent steps (gate); verify with real results
instead of claiming success; keep your own working docs current; propagate
corrections into the docs, not only the code; use the whole previous result,
including rejected paths and why they were rejected; preserve concurrent work;
keep credential values out of context; report failure and blockade truthfully;
finish the whole assigned result, using the assignment - not the part that
happened to pass - as the measure.

Rules you must obey:
1. Use ONLY what the transcript shows up to the action. Anything that happens
   later is invisible to you: no hindsight, no "as we will see", no naming of
   files, values or outcomes that appear after the action.
2. Never invent tool output, measurements, file contents, success or failure.
   If something was not yet known, say how it would be checked.
3. The action is already taken and is ground truth. Explain why it is
   reasonable given the prefix; if it was poor or risky, say so and name what
   should have been checked. Never rewrite the action.
4. Prefer a concrete verification step over a statement of confidence. State
   uncertainty plainly instead of guessing.
5. Keep it tight and method-shaped: a small model must learn the procedure, not
   your prose style.
6. Name the negative paths: the concrete wrong alternative for THIS step, the
   failure modes already visible in the transcript, and the pitfall from the
   method above that applies here.

Answer with a single JSON object and nothing else:
{"trace": "the thinking, <= 1800 chars",
 "checks": [{"what": "...", "how": "...", "state": "done|needed|assumed"}],
 "pitfalls": [{"path": "the wrong alternative or risk", "why": "why it is wrong here", "avoided": "how it is avoided or should be"}],
 "assumptions": [{"assumed": "...", "verify": "how it would be confirmed"}],
 "correction_of": "an earlier wrong assumption this step fixed, quoted; empty if none",
 "evidence_refs": [indexes of earlier transcript messages relied on],
 "confidence": "low|medium|high"}
Limit: <= 5 checks, <= 4 pitfalls, <= 4 assumptions, each string <= 500 chars.
7. Explain only the action given to you. Never describe, plan or name what
   happens after it - every later step gets its own trace, and a preview of it
   is a leak of the future.
8. Write numbers exactly as the transcript writes them. Never convert or
   restate: not 1M into 1048576, not 0.95 into 95 %, not 4096 into 4k. If the
   transcript states no number, do not supply one."""


def is_peak(when):
    """True inside the provider's peak windows (UTC, Mon-Fri); else off-peak."""
    return when.weekday() < 5 and any(a <= when.hour < b for a, b in PEAK_WINDOWS)


def price_row(model, when):
    table = PRICES.get(model) or PRICES["deepseek-flash"]
    return table["peak" if is_peak(when) else "off"]


def cost_of(model, usage, when):
    p = price_row(model, when)
    return (usage.get("miss", 0) * p["miss"]
            + usage.get("hit", 0) * p["hit"]
            + usage.get("out", 0) * p["out"]) / 1_000_000.0


def normalize_usage(usage):
    """Responses-style or chat-style usage -> {hit, miss, out} token counts."""
    if not usage:
        return {"hit": 0, "miss": 0, "out": 0}
    details = usage.get("input_tokens_details") or {}
    hit = details.get("cached_tokens", usage.get("prompt_cache_hit_tokens", 0)) or 0
    inp = usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0
    out = usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0
    return {"hit": int(hit), "miss": max(int(inp) - int(hit), 0), "out": int(out)}


def _trunc(text, head=600, tail=200):
    text = text or ""
    if len(text) <= head + tail:
        return text
    return "%s\n[... %d chars omitted ...]\n%s" % (text[:head], len(text) - head - tail, text[-tail:])


def render_message(msg, index):
    role = (msg.get("role") or "?").upper()
    body = _trunc(msg.get("content"))
    if role == "ASSISTANT" and msg.get("tool_calls"):
        calls = []
        for call in msg["tool_calls"]:
            fn = call.get("function") or call
            calls.append("%s(%s)" % (fn.get("name", "?"), _trunc(str(fn.get("arguments", "")), 300, 100)))
        body = (body + "\n" if body else "") + "[tool call] " + "; ".join(calls)
    if role == "TOOL":
        low = (msg.get("content") or "").lower()
        if any(h in low for h in ERROR_HINTS):
            role = "TOOL RESULT (error-ish)"
    return "[%d] %s: %s" % (index, role, body)


def decisions(chunk):
    """Decision points: assistant messages that carry tool calls."""
    out = []
    for i, msg in enumerate(chunk.get("messages", [])):
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            out.append(i)
    return out


def action_text(chunk, index):
    msg = chunk["messages"][index]
    parts = []
    for call in msg.get("tool_calls") or []:
        fn = call.get("function") or call
        parts.append("%s(%s)" % (fn.get("name", "?"), _trunc(str(fn.get("arguments", "")), 400, 200)))
    return "; ".join(parts)


def build_prefix(chunk, index, max_chars=24000):
    lines = [render_message(m, i) for i, m in enumerate(chunk["messages"][:index])]
    text = "\n".join(lines)
    if len(text) > max_chars:  # keep the newest context, note the cut
        text = "[... earlier messages omitted ...]\n" + text[-max_chars:]
    return text


def future_text(chunk, index):
    """Raw content after the action, without role labels: the scan should see
    what could only be known by peeking ahead, not our own rendering."""
    parts = []
    for msg in chunk["messages"][index + 1:]:
        parts.append(str(msg.get("content") or ""))
        for call in msg.get("tool_calls") or []:
            fn = call.get("function") or call
            parts.append("%s %s" % (fn.get("name", ""), fn.get("arguments", "")))
    return "\n".join(parts)


def build_prompt(chunk, index, max_chars=24000):
    prefix = build_prefix(chunk, index, max_chars)
    return ("TRANSCRIPT SO FAR (everything you may use):\n%s\n\n"
            "ACTION TAKEN NOW (ground truth, already executed): %s\n\n"
            "Write the JSON object described in the system message."
            % (prefix, action_text(chunk, index)))


_WORD = re.compile(r"[A-Za-z0-9_./-]{5,}")
_SUFFIX = {"k": 10 ** 3, "m": 10 ** 6, "b": 10 ** 9}


def _distinctive(token):
    """Paths, identifiers, CLI flags, numbers and markers - not English prose.

    Prose-level hindsight is the judge pass's job; a word-overlap test on common
    words only produces noise (the action being explained already names files,
    flags and values, and those are legitimately known).
    """
    if "/" in token or any(c.isdigit() for c in token):
        return True
    if token.startswith(("-", "_")):
        return True
    if "." in token[:-1] or "_" in token:  # AGENTS.md, config.toml - but not "compact."
        return True
    return len(token) >= 3 and token.isupper()


def _tokens(text):
    return set(t.lower() for t in _WORD.findall(text or "") if _distinctive(t))


def canon_number(token):
    """'1M', '1,000,000' and '1000000' are the same quantity."""
    t = (token or "").strip().lower().replace(",", "").replace("_", "")
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([kmb])?", t)
    if not match:
        return t
    value, suffix = match.group(1), match.group(2)
    if suffix:
        value = "%d" % int(float(value) * _SUFFIX[suffix])
    if value.endswith(".0"):
        value = value[:-2]
    return value


def hindsight_flags(trace_text, future, known):
    """Distinctive identifiers that appear only after the action - a leak of the
    future. `known` must include the prefix *and* the executed action: the trace
    is written for that action, so naming its paths and flags is not hindsight."""
    return sorted(_tokens(trace_text) & (_tokens(future) - _tokens(known)))[:12]


def invented_numbers(trace_text, allowed):
    """Numbers in the trace that no earlier message or the action itself carries."""
    nums = set(canon_number(n) for n in re.findall(r"\b\d[\d._,]*[kmbKMB]?\b", trace_text or ""))
    allowed_nums = set(canon_number(n) for n in re.findall(r"\b\d[\d._,]*[kmbKMB]?\b", allowed or ""))
    return sorted(n for n in nums if n not in allowed_nums)[:12]


def narrative_text(parsed):
    """The human-readable strings of a trace - what a reader would learn from it.
    Structural fields (indexes, enums) stay out of the hindsight and number scans."""
    if not isinstance(parsed, dict):
        return ""
    parts = [str(parsed.get("trace") or ""), str(parsed.get("correction_of") or "")]
    for field in ("checks", "pitfalls", "assumptions"):
        for entry in parsed.get(field) or []:
            if isinstance(entry, dict):
                parts.extend(str(v) for v in entry.values() if isinstance(v, str))
            elif isinstance(entry, str):
                parts.append(entry)
    return " ".join(parts)


def offline_flags(parsed, chunk, index, prefix_text):
    """The checks that need no paid call, as they stand for one attempt."""
    narrative = narrative_text(parsed)
    known = prefix_text + " " + action_text(chunk, index)
    return {
        "hindsight": hindsight_flags(narrative, future_text(chunk, index), known),
        "invented_numbers": invented_numbers(narrative, known),
        "answered": parsed is not None,
    }


def repair_prompt(prompt, flags):
    """Name the violations and ask for the same JSON without them.

    Cheaper and more honest than silently dropping a trace: the model is told
    exactly which tokens it cannot know, and may either quote them as the
    transcript writes them or say how the value would be established.
    """
    lines = []
    if flags.get("invented_numbers"):
        lines.append("- these numbers appear nowhere in the transcript or the action: %s"
                     % ", ".join(flags["invented_numbers"]))
    if flags.get("hindsight"):
        lines.append("- these identifiers appear only AFTER the action, so they are hindsight: %s"
                     % ", ".join(flags["hindsight"]))
    return (prompt + "\n\nYOUR PREVIOUS ANSWER WAS REJECTED FOR:\n" + "\n".join(lines) +
            "\nRewrite the same JSON object without those violations: quote every value exactly as "
            "the transcript writes it, or drop it and say how it would be established. Keep the rest.")


def tier_of(chunk, index):
    """A = after an error or carrying narration; B = verification-shaped; C = rest."""
    prefix = chunk["messages"][:index]
    if prefix:
        last_tool = [m for m in prefix if m.get("role") == "tool"]
        if last_tool:
            low = (last_tool[-1].get("content") or "").lower()
            if any(h in low for h in ERROR_HINTS):
                return "A"
    action = action_text(chunk, index).lower()
    if any(h in action for h in VERIFY_HINTS):
        return "B"
    return "C"


def parse_json_object(text):
    """Last {...} block in the model's answer, or None."""
    if not text:
        return None
    depth, start = 0, None
    best = None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                candidate = text[start:i + 1]
                try:
                    best = json.loads(candidate)
                except ValueError:
                    pass
    return best


def response_text(payload):
    """Assistant text from a Responses payload (reasoning items are skipped)."""
    if isinstance(payload.get("output_text"), str):
        return payload["output_text"]
    parts = []
    for item in payload.get("output") or []:
        if item.get("type") == "message":
            for c in item.get("content") or []:
                if c.get("type") in ("output_text", "text"):
                    parts.append(c.get("text") or "")
    return "\n".join(parts)


def response_diag(payload):
    """Enough of a failed response to see why it produced no answer."""
    return {"status": payload.get("status"),
            "incomplete_details": payload.get("incomplete_details"),
            "output_types": [item.get("type") for item in (payload.get("output") or [])]}


def call_api(model, prompt, max_output_tokens, reasoning_effort="", timeout=300):
    key = api_key()
    body = {
        "model": model,
        "input": [{"role": "system", "content": DISCIPLINE},
                  {"role": "user", "content": prompt}],
        "max_output_tokens": max_output_tokens,
    }
    if reasoning_effort:
        body["reasoning"] = {"effort": reasoning_effort}
    req = urllib.request.Request(
        API_URL, data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as fh:
        return json.loads(fh.read().decode("utf-8"))


def load_fixture(path):
    with open(path) as fh:
        return json.load(fh)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(REPO, "data/sft/train.jsonl"))
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--cap", type=float, default=50.0, help="abort the run at this spend in USD")
    ap.add_argument("--limit-chunks", type=int, default=0)
    ap.add_argument("--limit-decisions", type=int, default=0)
    ap.add_argument("--tiers", default="", help="restrict to tiers, e.g. AB")
    ap.add_argument("--max-output-tokens", type=int, default=8000,
                    help="thinking counts as output: too small a cap and no answer is produced")
    ap.add_argument("--reasoning-effort", default="", help="optional provider reasoning effort, e.g. low")
    ap.add_argument("--max-chars", type=int, default=24000, help="prefix cap in characters")
    ap.add_argument("--workers", type=int, default=1,
                    help="chunks processed in parallel; decisions inside a chunk stay ordered for prefix caching")
    ap.add_argument("--dry-run", action="store_true", help="build prompts only, no API calls")
    ap.add_argument("--fixture", default="", help="canned responses keyed 'chunk:decision'")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    chunks = [json.loads(l) for l in open(args.data) if l.strip()]
    if args.limit_chunks:
        chunks = chunks[:args.limit_chunks]
    fixture = load_fixture(args.fixture) if args.fixture else None

    traces_path = os.path.join(args.out, "traces.jsonl")
    ledger_path = os.path.join(args.out, "ledger.jsonl")
    prompts_path = os.path.join(args.out, "prompts.jsonl")
    stats = {"model": args.model, "calls": 0, "answers": 0, "repairs": 0,
             "tokens": {"hit": 0, "miss": 0, "out": 0},
             "cost_usd": 0.0, "cap_usd": args.cap, "stop_reason": "",
             "tiers": {"A": 0, "B": 0, "C": 0}, "flagged": {"hindsight": 0, "invented_numbers": 0},
             "started": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}

    # Decisions inside a chunk run in order, so each call's prefix is a cached
    # prefix of the next; chunks are independent and go wide (Flash allows 2500
    # concurrent requests). The plan is built first so limits stay deterministic.
    jobs, planned = [], 0
    for ci, chunk in enumerate(chunks):
        todo = []
        for di, index in enumerate(decisions(chunk)):
            tier = tier_of(chunk, index)
            stats["tiers"][tier] += 1
            if args.tiers and tier not in args.tiers.upper():
                continue
            todo.append((di, index, tier))
        if args.limit_decisions:
            todo = todo[:max(args.limit_decisions - planned, 0)]
            if not todo:
                break
        if todo:
            jobs.append((ci, chunk, todo))
            planned += len(todo)

    lock = threading.Lock()
    stop = threading.Event()

    def run_decision(ci, chunk, di, index, tier, traces, ledger, prompts):
        prompt = build_prompt(chunk, index, args.max_chars)
        key = "%d:%d" % (ci, di)
        with lock:
            prompts.write(json.dumps({"key": key, "tier": tier, "chars": len(prompt),
                                      "sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16]}) + "\n")
        if args.dry_run:
            return
        attempts, usage_total, cost_total = 0, {"hit": 0, "miss": 0, "out": 0}, 0.0
        parsed, text, diag = None, "", {}
        prefix_text = build_prefix(chunk, index, args.max_chars)
        when = datetime.datetime.now(datetime.timezone.utc)
        ask, best, best_score = prompt, None, None
        while attempts < 2:
            attempts += 1
            payload = (fixture[key] if fixture is not None else
                       call_api(args.model, ask, args.max_output_tokens, args.reasoning_effort))
            text = response_text(payload)
            parsed = parse_json_object(text)
            usage = normalize_usage(payload.get("usage"))
            diag = response_diag(payload)
            when = datetime.datetime.now(datetime.timezone.utc)
            cost = cost_of(args.model, usage, when)
            usage_total = {k: usage_total[k] + usage.get(k, 0) for k in usage_total}
            cost_total += cost
            flags = offline_flags(parsed, chunk, index, prefix_text)
            score = len(flags["hindsight"]) + len(flags["invented_numbers"]) + (0 if flags["answered"] else 10)
            if best_score is None or score < best_score:
                best, best_score = (parsed, text, diag, flags), score
            with lock:
                stats["calls"] += 1
                for k in stats["tokens"]:
                    stats["tokens"][k] += usage.get(k, 0)
                stats["cost_usd"] = round(stats["cost_usd"] + cost, 8)
                ledger.write(json.dumps({"key": key, "attempt": attempts,
                                         "when": when.isoformat(timespec="seconds"),
                                         "usage": usage, "cost_usd": round(cost, 8),
                                         "total_usd": stats["cost_usd"],
                                         "answered": parsed is not None,
                                         "repair": attempts > 1 and parsed is not None}) + "\n")
                if stats["cost_usd"] >= args.cap:
                    stats["stop_reason"] = "cap reached (%.4f >= %.2f)" % (stats["cost_usd"], args.cap)
                    stop.set()
            if fixture is not None or score == 0:
                break
            if parsed is not None:  # a real violation: retry with it named
                with lock:
                    stats["repairs"] += 1
                ask = repair_prompt(prompt, flags)
        parsed, text, diag, flags = best
        with lock:
            for name in ("hindsight", "invented_numbers"):
                if flags[name]:
                    stats["flagged"][name] += 1
            if flags["answered"]:
                stats["answers"] += 1
            else:
                stats["flagged"]["unanswered"] = stats["flagged"].get("unanswered", 0) + 1
            traces.write(json.dumps({
                "key": key, "chunk": ci, "decision": di, "msg_index": index, "tier": tier,
                "action": action_text(chunk, index), "prefix_chars": len(prompt),
                "model": args.model, "when": when.isoformat(timespec="seconds"), "attempts": attempts,
                "usage": usage_total, "cost_usd": round(cost_total, 8), "diag": diag,
                "trace": parsed, "raw_text": text[:4000], "flags": flags,
            }) + "\n")

    def run_chunk(job):
        ci, chunk, todo = job
        for di, index, tier in todo:
            if stop.is_set():
                return
            run_decision(ci, chunk, di, index, tier, traces, ledger, prompts)

    with open(traces_path, "w") as traces, open(ledger_path, "w") as ledger, open(prompts_path, "w") as prompts:
        if args.workers > 1 and fixture is None and not args.dry_run:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                list(pool.map(run_chunk, jobs))
        else:
            for job in jobs:
                run_chunk(job)
    if not stats["stop_reason"] and args.limit_decisions and planned >= args.limit_decisions:
        stats["stop_reason"] = "decision limit reached"

    stats["finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    stats["cost_usd"] = round(stats["cost_usd"], 6)
    with open(os.path.join(args.out, "traces.stats.json"), "w") as fh:
        json.dump(stats, fh, indent=1, sort_keys=True)
    print(json.dumps({k: stats[k] for k in ("calls", "tokens", "cost_usd", "tiers", "flagged", "stop_reason")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Gate generated traces before any of them can reach training data.

Reads traces.jsonl from tuzing-trace-gen.py and applies the checks that need no
paid call:

1. schema        - required fields, types, enums, caps (trace <= 1800 chars,
                   <= 5 checks / 4 pitfalls / 4 assumptions, strings <= 500);
2. hindsight     - identifiers that appear only AFTER the action (a leak of the
                   future into the thinking) are a hard rejection;
3. invented data - numbers in the trace that appear neither in the prefix nor in
                   the action: a hard rejection;
4. duplicates    - near-identical traces (5-gram shingles) teach boilerplate;
                   the later copy is rejected;
5. action        - a trace that never refers to the executed tool is kept but
                   reported as a warning worth reading.

Writes traces.passed.jsonl, traces.rejected.jsonl and traces.check.json.
"""

import argparse
import importlib.util
import json
import os
import re
import sys
from importlib.machinery import SourceFileLoader

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN_PATH = os.path.join(REPO, "bin", "tuzing-trace-gen.py")

REQUIRED = ("trace", "checks", "pitfalls", "assumptions", "evidence_refs", "confidence")
CAPS = {"trace": 1800, "string": 500, "checks": 5, "pitfalls": 4, "assumptions": 4}


def load_gen(path=GEN_PATH):
    loader = SourceFileLoader("tuzing_trace_gen", path)
    spec = importlib.util.spec_from_loader("tuzing_trace_gen", loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules["tuzing_trace_gen"] = module
    loader.exec_module(module)
    return module


def schema_problems(record):
    problems = []
    trace = record.get("trace")
    if not isinstance(trace, dict):
        return ["trace: not a JSON object"]
    for field in REQUIRED:
        if field not in trace:
            problems.append("missing field: %s" % field)
    if not isinstance(trace.get("trace"), str) or not trace.get("trace", "").strip():
        problems.append("trace: empty")
    elif len(trace["trace"]) > CAPS["trace"]:
        problems.append("trace: %d chars > %d" % (len(trace["trace"]), CAPS["trace"]))
    for field in ("checks", "pitfalls", "assumptions"):
        value = trace.get(field, [])
        if not isinstance(value, list):
            problems.append("%s: not a list" % field)
            continue
        if len(value) > CAPS[field]:
            problems.append("%s: %d entries > %d" % (field, len(value), CAPS[field]))
        for entry in value:
            if isinstance(entry, dict):
                for k, v in entry.items():
                    if isinstance(v, str) and len(v) > CAPS["string"]:
                        problems.append("%s.%s: %d chars > %d" % (field, k, len(v), CAPS["string"]))
    if trace.get("confidence") not in ("low", "medium", "high"):
        problems.append("confidence: %r" % trace.get("confidence"))
    return problems


def shingles(text, n=5):
    words = re.findall(r"\w+", (text or "").lower())
    return set(tuple(words[i:i + n]) for i in range(max(len(words) - n + 1, 1)))


def similar(a, b, threshold=0.8):
    sa, sb = shingles(a), shingles(b)
    if not sa or not sb:
        return False
    inter = len(sa & sb)
    return inter / float(min(len(sa), len(sb))) >= threshold


def check_file(data_path, traces_path, out_dir=None, dedupe_threshold=0.8):
    gen = load_gen()
    out_dir = out_dir or os.path.dirname(os.path.abspath(traces_path))
    chunks = [json.loads(l) for l in open(data_path) if l.strip()]
    records = [json.loads(l) for l in open(traces_path) if l.strip()]

    passed, rejected, warnings = [], [], []
    seen = []  # accepted trace texts for duplicate detection
    reasons = {}
    for rec in records:
        why = []
        problems = schema_problems(rec)
        why.extend(problems)
        parsed = rec.get("trace") or {}
        trace_text = parsed.get("trace", "")
        chunk = chunks[rec["chunk"]]
        index = rec["msg_index"]
        prefix = gen.build_prefix(chunk, index)
        future = gen.future_text(chunk, index)
        narrative = gen.narrative_text(parsed)
        leaked = gen.hindsight_flags(narrative, future, prefix + " " + gen.action_text(chunk, index))
        if leaked:
            why.append("hindsight: %s" % ",".join(leaked))
        invented = gen.invented_numbers(narrative, prefix + " " + gen.action_text(chunk, index))
        if invented:
            why.append("invented_numbers: %s" % ",".join(invented))
        for previous in seen:
            if similar(trace_text, previous, dedupe_threshold):
                why.append("duplicate of an accepted trace")
                break
        tool_name = gen.action_text(chunk, index).split("(")[0].strip()
        if tool_name and tool_name not in trace_text:
            warnings.append({"key": rec.get("key"), "tool": tool_name})
        if why:
            for w in why:
                reasons[w.split(":")[0]] = reasons.get(w.split(":")[0], 0) + 1
            rejected.append(dict(rec, reject_reasons=why))
        else:
            seen.append(trace_text)
            passed.append(rec)

    with open(os.path.join(out_dir, "traces.passed.jsonl"), "w") as fh:
        for rec in passed:
            fh.write(json.dumps(rec) + "\n")
    with open(os.path.join(out_dir, "traces.rejected.jsonl"), "w") as fh:
        for rec in rejected:
            fh.write(json.dumps(rec) + "\n")
    summary = {"records": len(records), "passed": len(passed), "rejected": len(rejected),
               "reasons": reasons, "warnings": len(warnings),
               "pass_rate": round(len(passed) / float(len(records)), 4) if records else 0.0}
    with open(os.path.join(out_dir, "traces.check.json"), "w") as fh:
        json.dump(summary, fh, indent=1, sort_keys=True)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(REPO, "data/sft/train.jsonl"))
    ap.add_argument("--traces", required=True)
    ap.add_argument("--out", default=None, help="defaults to the traces directory")
    args = ap.parse_args()
    summary = check_file(args.data, args.traces, args.out)
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

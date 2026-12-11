#!/usr/bin/env python3
"""Inject accepted reasoning traces into the SFT corpus.

The checkpoint's chat template renders `message.reasoning_content` inside a
<think> block before the assistant content (see data/sft/chat_template.jinja), so
a trace becomes a real thinking block rather than added narration. It is attached
to exactly the assistant message whose action it explains - never to the whole
conversation, and never to an action we did not annotate.

Input : data/sft/train.jsonl + traces.passed.jsonl (from tuzing-trace-check.py)
Output: a new corpus jsonl with reasoning_content added, plus stats: messages
        annotated, characters added, coverage per tier, and traces that matched
        nothing (stale files are reported, not silently dropped).

The action is never modified and the original corpus is never mutated in place.
"""

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def trace_text(record, with_scaffolding=True):
    """The thinking block: the trace, then the method it was written with.

    The scaffolding lines (checks / pitfalls / assumptions) are what teach the
    procedure - the operator asked specifically for negative-path control - so
    they travel with the trace into training.
    """
    parsed = record.get("trace") or {}
    parts = [str(parsed.get("trace") or "").strip()]
    if with_scaffolding:
        checks = [c for c in (parsed.get("checks") or []) if isinstance(c, dict)]
        if checks:
            parts.append("Checks: " + "; ".join(
                "%s (%s)" % (c.get("what", ""), c.get("how", "")) for c in checks))
        pitfalls = [p for p in (parsed.get("pitfalls") or []) if isinstance(p, dict)]
        if pitfalls:
            parts.append("Pitfalls avoided: " + "; ".join(
                "%s - %s" % (p.get("path", ""), p.get("why", "")) for p in pitfalls))
        assumptions = [a for a in (parsed.get("assumptions") or []) if isinstance(a, dict)]
        if assumptions:
            parts.append("Assumptions: " + "; ".join(
                "%s (verify: %s)" % (a.get("assumed", ""), a.get("verify", "")) for a in assumptions))
    return "\n".join(p for p in parts if p).strip()


def merge(chunks, traces, with_scaffolding=True, inline=False):
    by_point = {}
    for rec in traces:
        by_point[(rec["chunk"], rec.get("msg_index"))] = rec

    stats = {"chunks": len(chunks), "traces": len(traces), "annotated": 0,
             "added_chars": 0, "tiers": {}, "unmatched": 0, "inline": bool(inline)}
    out = []
    for ci, chunk in enumerate(chunks):
        new_chunk = json.loads(json.dumps(chunk))  # deep copy: never mutate input
        for mi, msg in enumerate(new_chunk.get("messages", [])):
            rec = by_point.get((ci, mi))
            if rec is None:
                continue
            text = trace_text(rec, with_scaffolding)
            if not text:
                continue
            if inline:
                # The chat template renders a <think> block only for assistant
                # turns after the last user query, so a separate reasoning_content
                # field is dropped for most continuation chunks. Message content is
                # rendered and supervised unconditionally - that is where the
                # method has to live for the trace to reach training.
                body = msg.get("content") or ""
                msg["content"] = (text + "\n\n" + body).strip() if body else text
            else:
                msg["reasoning_content"] = text
            stats["annotated"] += 1
            stats["added_chars"] += len(text)
            tier = rec.get("tier", "?")
            stats["tiers"][tier] = stats["tiers"].get(tier, 0) + 1
        out.append(new_chunk)

    existing = set()
    for ci, chunk in enumerate(chunks):
        for mi in range(len(chunk.get("messages", []))):
            existing.add((ci, mi))
    stats["unmatched"] = len(set(by_point) - existing)
    return out, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(REPO, "data/sft/train.jsonl"))
    ap.add_argument("--traces", required=True, help="traces.passed.jsonl")
    ap.add_argument("--out", required=True, help="output corpus jsonl")
    ap.add_argument("--no-scaffolding", action="store_true",
                    help="attach only the trace text, without checks/pitfalls/assumptions")
    ap.add_argument("--inline", action="store_true",
                    help="write the method into message content (always rendered) "
                         "instead of reasoning_content (rendered only after the last user query)")
    args = ap.parse_args()

    chunks = [json.loads(l) for l in open(args.data) if l.strip()]
    traces = [json.loads(l) for l in open(args.traces) if l.strip()]
    merged, stats = merge(chunks, traces, with_scaffolding=not args.no_scaffolding,
                          inline=args.inline)
    with open(args.out, "w") as fh:
        for chunk in merged:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    stats_path = os.path.splitext(args.out)[0] + ".stats.json"
    with open(stats_path, "w") as fh:
        json.dump(stats, fh, indent=1, sort_keys=True)
    print(json.dumps(stats, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

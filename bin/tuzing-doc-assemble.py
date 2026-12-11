#!/usr/bin/env python3
"""Assemble uncontaminated synthetic and independently grounded SFT views."""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import pathlib
from typing import Any


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def canonical_messages(row: dict[str, Any]) -> str:
    return json.dumps(row["messages"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def validate_row(row: dict[str, Any]) -> None:
    if row.get("format") != "tuzing-document-sft-v1":
        raise ValueError(f"{row.get('id')}: unsupported row format")
    if row.get("split") not in {"train", "validation", "holdout"}:
        raise ValueError(f"{row.get('id')}: invalid split")
    if "source_case_id" in row or row.get("source") == "controlled-variant":
        raise ValueError(f"{row.get('id')}: frozen-eval-derived row is forbidden")
    messages = row.get("messages") or []
    if row.get("response_contract") == "assistant_message":
        spec = importlib.util.spec_from_file_location("tz_assemble_eval", pathlib.Path(__file__).with_name("tuzing-doc-eval.py"))
        evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evaluator)
        if row.get("loss_scope") != "last_assistant" or not messages:
            raise ValueError("reviewed message rows require final-target-only supervision")
        evaluator.validate_message_packet({"messages": messages[:-1], "tools": row.get("tools", [])})
        if evaluator.parse_assistant_message(messages[-1]) is None:
            raise ValueError("invalid reviewed assistant target")
        return
    if [m.get("role") for m in messages] != ["system", "user", "assistant"]:
        raise ValueError(f"{row.get('id')}: messages must be system,user,assistant")
    try:
        assistant = json.loads(messages[-1]["content"])
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{row.get('id')}: assistant target is not JSON") from exc
    if not isinstance(assistant, dict) or not assistant.get("response_mode"):
        raise ValueError(f"{row.get('id')}: assistant target lacks response_mode")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic-dir", required=True)
    ap.add_argument("--grounded", required=True)
    ap.add_argument("--grounded-judge", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--real-repeat", type=int, default=2)
    ap.add_argument("--minimum-judge-score", type=float, default=0.85)
    args = ap.parse_args()
    if "controlled-variants" in str(args.synthetic_dir):
        raise SystemExit("refusing frozen-eval-derived controlled variants")
    synthetic_dir = pathlib.Path(args.synthetic_dir)
    synthetic = []
    for split in ("train", "validation", "holdout"):
        synthetic.extend(load_jsonl(synthetic_dir / f"{split}.jsonl"))
    grounded = load_jsonl(pathlib.Path(args.grounded))
    judges = {row["id"]: row for row in load_jsonl(pathlib.Path(args.grounded_judge))}
    missing = sorted({row["id"] for row in grounded} - set(judges))
    if missing:
        raise ValueError(f"grounded examples missing judge rows: {missing[:5]}")
    grounded_kept = []
    grounded_rejected = []
    for row in grounded:
        judge = judges[row["id"]]
        if judge.get("pass") and float(judge.get("semantic_score", 0)) >= args.minimum_judge_score:
            grounded_kept.append(row)
        else:
            grounded_rejected.append({"id": row["id"], "judge": judge})
    rows = []
    for row in synthetic:
        validate_row(row)
        rows.append(dict(row))
    for row in grounded_kept:
        validate_row(row)
        repeats = args.real_repeat if row["split"] == "train" else 1
        for repeat in range(repeats):
            copy = dict(row)
            copy.setdefault("source", "grounded-real-project")
            copy.setdefault("tier", copy.get("case", {}).get("tier", "unknown"))
            if repeat:
                copy["id"] = f"{row['id']}::repeat-{repeat + 1}"
                copy["source_id"] = row["id"]
            rows.append(copy)
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        counts = collections.Counter(ids)
        raise ValueError(f"duplicate ids: {[k for k,v in counts.items() if v > 1][:5]}")
    # Duplicate message payloads are allowed only for explicit real-example weighting.
    payload_to_ids: dict[str, list[str]] = collections.defaultdict(list)
    for row in rows:
        payload_to_ids[canonical_messages(row)].append(row["id"])
    accidental = [group for group in payload_to_ids.values()
                  if len(group) > 1 and not all("::repeat-" in item or any(item == x.get("source_id") for x in rows if x["id"] in group)
                                                for item in group)]
    if accidental:
        raise ValueError(f"accidental duplicate payloads: {accidental[:3]}")
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    by_split = {}
    by_source: dict[str, int] = collections.Counter()
    by_tier: dict[str, int] = collections.Counter()
    for split in ("train", "validation", "holdout"):
        selected = [row for row in rows if row["split"] == split]
        selected.sort(key=lambda row: row["id"])
        target = out / f"{split}.jsonl"
        target.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in selected), encoding="utf-8")
        by_split[split] = len(selected)
        for row in selected:
            by_source[row.get("source", "grounded-real-project")] += 1
            by_tier[row.get("tier", "unknown")] += 1
    files = {}
    for split in ("train", "validation", "holdout"):
        path = out / f"{split}.jsonl"
        files[path.name] = {"bytes": path.stat().st_size,
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    summary = {
        "format": "tuzing-document-sft-mixture-v1",
        "rows": len(rows), "by_split": by_split, "by_source": dict(sorted(by_source.items())),
        "by_tier": dict(sorted(by_tier.items())), "real_repeat_train": args.real_repeat,
        "grounded_input": len(grounded), "grounded_kept": len(grounded_kept),
        "grounded_rejected_by_judge": grounded_rejected,
        "frozen_eval_derived_rows": 0, "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

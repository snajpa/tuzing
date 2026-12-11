#!/usr/bin/env python3
"""Run frozen document-eval prompts against an OpenAI-compatible chat endpoint."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any


def atomic_write(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def load_prompts(path: pathlib.Path, tiers: set[str], ids: set[str]) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if tiers and row.get("tier") not in tiers:
                continue
            if ids and row.get("id") not in ids:
                continue
            rows.append(row)
    return rows


def request_once(endpoint: str, model: str, prompt: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt["system"]},
            {"role": "user", "content": prompt["user"]},
        ],
        "temperature": args.temperature,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "stream": False,
    }
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    with urllib.request.urlopen(req, timeout=args.timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    choice = (payload.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    return {
        "response": message.get("content") or "",
        "reasoning": message.get("reasoning_content") or "",
        "finish_reason": choice.get("finish_reason"),
        "usage": payload.get("usage") or {},
        "timings": payload.get("timings") or {},
        "latency_s": round(time.monotonic() - started, 3),
    }


def run_one(endpoint: str, model: str, prompt: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    errors = []
    for attempt in range(args.retries + 1):
        try:
            result = request_once(endpoint, model, prompt, args)
            return {"id": prompt["id"], "tier": prompt["tier"], "model": model,
                    "attempts": attempt + 1, **result}
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            errors.append(f"{type(exc).__name__}: {exc}"[:500])
            if attempt < args.retries:
                time.sleep(args.retry_delay)
    return {"id": prompt["id"], "tier": prompt["tier"], "model": model,
            "attempts": args.retries + 1, "error": errors[-1], "errors": errors,
            "response": ""}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="runs/eval-prompts.jsonl")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tier", action="append", default=[])
    ap.add_argument("--id", action="append", default=[])
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--retry-delay", type=float, default=2.0)
    args = ap.parse_args()

    prompts = load_prompts(pathlib.Path(args.prompts), set(args.tier), set(args.id))
    if not prompts:
        raise SystemExit("no prompts selected")
    rows = []
    started = time.monotonic()
    for index, prompt in enumerate(prompts, 1):
        row = run_one(args.endpoint, args.model, prompt, args)
        rows.append(row)
        atomic_write(pathlib.Path(args.out), "".join(
            json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in rows
        ))
        state = "error" if row.get("error") else f"{row.get('latency_s', 0):.1f}s"
        print(f"[{index}/{len(prompts)}] {prompt['id']} {state}", file=sys.stderr, flush=True)
    text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    atomic_write(pathlib.Path(args.out), text)
    summary = {
        "format": "tuzing-document-eval-run-v1",
        "model": args.model,
        "endpoint": args.endpoint,
        "prompts": len(prompts),
        "completed": sum(not row.get("error") for row in rows),
        "errors": sum(bool(row.get("error")) for row in rows),
        "elapsed_s": round(time.monotonic() - started, 3),
        "output": args.out,
    }
    atomic_write(pathlib.Path(args.out + ".run.json"), json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True), file=sys.stderr)
    if summary["errors"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

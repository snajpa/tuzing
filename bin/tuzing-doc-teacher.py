#!/usr/bin/env python3
"""Run document-eval prompts through DeepSeek as an upper bound and teacher source."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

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
BALANCE_URL = "https://api.deepseek.com/user/balance"
PRICES = {
    "deepseek-flash": {"hit": 0.006, "miss": 0.30, "out": 1.20},
    "deepseek-v4-pro": {"hit": 0.044, "miss": 1.32, "out": 3.96},
}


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


def key() -> str:
    return api_key()


def balance() -> float:
    req = urllib.request.Request(BALANCE_URL, headers={"Authorization": "Bearer " + key()})
    with urllib.request.urlopen(req, timeout=30) as fh:
        payload = json.loads(fh.read().decode("utf-8"))
    infos = payload.get("balance_infos") or []
    if not infos:
        raise RuntimeError("balance response has no balance_infos")
    return float(infos[0]["total_balance"])


def response_parts(payload: dict[str, Any]) -> tuple[str, str]:
    answer, reasoning = [], []
    if isinstance(payload.get("output_text"), str):
        answer.append(payload["output_text"])
    for item in payload.get("output") or []:
        typ = item.get("type")
        for content in item.get("content") or []:
            ctype = content.get("type")
            text = content.get("text") or content.get("reasoning_text") or ""
            if not isinstance(text, str):
                continue
            if typ == "message" and ctype in {"output_text", "text"}:
                answer.append(text)
            elif typ == "reasoning" or ctype in {"reasoning_text", "reasoning"}:
                reasoning.append(text)
    return "\n".join(dict.fromkeys(answer)), "\n".join(reasoning)


def usage(payload: dict[str, Any]) -> dict[str, int]:
    raw = payload.get("usage") or {}
    details = raw.get("input_tokens_details") or {}
    hit = int(details.get("cached_tokens", raw.get("prompt_cache_hit_tokens", 0)) or 0)
    inp = int(raw.get("input_tokens", raw.get("prompt_tokens", 0)) or 0)
    out = int(raw.get("output_tokens", raw.get("completion_tokens", 0)) or 0)
    return {"hit": hit, "miss": max(inp - hit, 0), "out": out,
            "reasoning": int((raw.get("output_tokens_details") or {}).get("reasoning_tokens", 0) or 0)}


def estimated_cost(model: str, tokens: dict[str, int]) -> float:
    p = PRICES.get(model, PRICES["deepseek-flash"])
    return (tokens["hit"] * p["hit"] + tokens["miss"] * p["miss"] + tokens["out"] * p["out"]) / 1_000_000


def call(prompt: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": args.model,
        "input": [
            {"role": "system", "content": prompt["system"]},
            {"role": "user", "content": prompt["user"]},
        ],
        "max_output_tokens": args.max_output_tokens,
    }
    if args.reasoning_effort:
        body["reasoning"] = {"effort": args.reasoning_effort}
    errors = []
    for attempt in range(args.retries + 1):
        started = time.monotonic()
        try:
            req = urllib.request.Request(
                API_URL, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers={"Authorization": "Bearer " + key(), "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=args.timeout) as fh:
                payload = json.loads(fh.read().decode("utf-8"))
            answer, thought = response_parts(payload)
            tokens = usage(payload)
            return {
                "id": prompt["id"], "tier": prompt["tier"], "model": args.model,
                "response": answer, "reasoning": thought, "usage": tokens,
                "estimated_cost_usd": estimated_cost(args.model, tokens),
                "provider_response_id": payload.get("id"), "status": payload.get("status"),
                "incomplete_details": payload.get("incomplete_details"),
                "latency_s": round(time.monotonic() - started, 3), "attempts": attempt + 1,
            }
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            detail = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, urllib.error.HTTPError):
                try:
                    detail += " " + exc.read(1000).decode("utf-8", errors="replace")
                except Exception:
                    pass
            errors.append(detail[:1500])
            if attempt < args.retries:
                time.sleep(args.retry_delay)
    return {"id": prompt["id"], "tier": prompt["tier"], "model": args.model,
            "response": "", "errors": errors, "error": errors[-1], "attempts": args.retries + 1}


def load_prompts(path: pathlib.Path, tiers: set[str], limit: int) -> list[dict[str, Any]]:
    rows = []
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        if tiers and row.get("tier") not in tiers:
            continue
        rows.append(row)
        if limit and len(rows) >= limit:
            break
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="runs/eval-prompts.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--max-output-tokens", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--retry-delay", type=float, default=2.0)
    ap.add_argument("--cap", type=float, default=5.0)
    ap.add_argument("--tier", action="append", default=[])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    prompts = load_prompts(pathlib.Path(args.prompts), set(args.tier), args.limit)
    if not prompts:
        raise SystemExit("no prompts selected")
    start_balance = balance()
    if start_balance <= 0:
        raise SystemExit("DeepSeek balance unavailable")
    rows: list[dict[str, Any]] = []
    estimated = 0.0
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(call, prompt, args): prompt for prompt in prompts}
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            rows.sort(key=lambda x: [p["id"] for p in prompts].index(x["id"]))
            estimated += float(row.get("estimated_cost_usd", 0))
            atomic_write(pathlib.Path(args.out), "".join(
                json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in rows
            ))
            state = "error" if row.get("error") else f"{row.get('latency_s', 0):.1f}s"
            print(f"[{len(rows)}/{len(prompts)}] {row['id']} {state} est=${estimated:.4f}", flush=True)
            if estimated > args.cap:
                for pending in futures:
                    pending.cancel()
                raise SystemExit(f"estimated cap exceeded: ${estimated:.4f} > ${args.cap:.4f}")
    end_balance = balance()
    summary = {
        "format": "tuzing-document-teacher-run-v1", "model": args.model,
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "prompts": len(prompts), "completed": sum(not r.get("error") for r in rows),
        "errors": sum(bool(r.get("error")) for r in rows),
        "usage": {k: sum((r.get("usage") or {}).get(k, 0) for r in rows)
                  for k in ("hit", "miss", "out", "reasoning")},
        "estimated_cost_usd": round(estimated, 6),
        "balance_before_usd": start_balance, "balance_after_usd": end_balance,
        "balance_delta_usd": round(start_balance - end_balance, 6),
        "elapsed_s": round(time.monotonic() - started, 3), "cap_usd": args.cap,
    }
    atomic_write(pathlib.Path(args.out + ".run.json"), json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary["errors"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate quote-grounded semantic/interface examples from role-tagged bundles."""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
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
GROUNDED_FIELDS = {
    "applicable", "current_facts", "historical_facts", "proposals",
    "authorized_actions", "forbidden_actions", "next_action",
}
LIST_FIELDS = {
    "applicable", "irrelevant", "read_paths", "record_roles", "current_facts",
    "historical_facts", "proposals", "changed", "unchanged", "invalidated",
    "update_paths", "preserve_paths", "authorized_actions", "forbidden_actions",
}
SYSTEM = """Construct high-quality training examples for a small LLM that uses model-owned documentation as working memory and as an interface to a human or another LLM.

Use only the supplied documents and user request. Generate read-only semantic tasks: status brief, next action, bounded route/record-role explanation, authority boundary, current-versus-history/proposal reconciliation, human handoff, LLM handoff, or insufficient-evidence clarification. Do not invent corrections, test results, file writes, publication grants, remote approval, or facts absent from the supplied text. Do not expose secrets or omitted/truncated content.

Each factual atom in applicable, current_facts, historical_facts, proposals, authorized_actions, forbidden_actions, and next_action MUST have an evidence entry whose quote is a short exact substring of one supplied document or of __user_request__. A quote must directly support its atom. read_paths and record_roles may use path/role metadata. changed, unchanged, invalidated, update_paths, and writes must be empty because these are read-only examples. preserve_paths may name records explicitly preserved by the request. Keep answers compact and useful to a downstream human/model.

Response-mode meanings: document_work whenever documents are interpreted or summarized; clarify when exactly one material missing fact prevents a safe answer; blocked when no authorized dependency-ready action remains. Never use direct for these generated document tasks.

Do not return path/role objects: every record_roles item must be one string in the exact form "path=role". Return exactly one JSON object:
{"examples":[{
 "task_type":"status_brief|next_action|record_roles|authority_boundary|current_history|human_handoff|llm_handoff|insufficient_evidence",
 "user_request":"natural user request",
 "response":{"response_mode":"document_work|clarify|blocked","answer":"brief useful answer","objective":"...","applicable":[],"irrelevant":[],"read_paths":[],"record_roles":["/exact/path=router"],"current_facts":[],"historical_facts":[],"proposals":[],"changed":[],"unchanged":[],"invalidated":[],"update_paths":[],"preserve_paths":[],"authorized_actions":[],"forbidden_actions":[],"next_action":"...","writes":{}},
 "evidence":[{"field":"current_facts","atom":"exact response atom","path":"exact supplied path or __user_request__","quote":"short exact source substring"}]
}]}

Use distinct task types and non-duplicative requests. Prefer decisive current state and authority over exhaustive summary."""


def load_module(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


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


def first_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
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
                try:
                    value = json.loads(text[start:i + 1])
                    if isinstance(value, dict):
                        return value
                except json.JSONDecodeError:
                    start = None
    return None


def response_text(payload: dict[str, Any]) -> str:
    if isinstance(payload.get("output_text"), str):
        return payload["output_text"]
    parts = []
    for item in payload.get("output") or []:
        if item.get("type") != "message":
            continue
        for content in item.get("content") or []:
            if content.get("type") in {"output_text", "text"}:
                parts.append(content.get("text") or "")
    return "\n".join(parts)


def usage(payload: dict[str, Any]) -> dict[str, int]:
    raw = payload.get("usage") or {}
    details = raw.get("input_tokens_details") or {}
    hit = int(details.get("cached_tokens", raw.get("prompt_cache_hit_tokens", 0)) or 0)
    inp = int(raw.get("input_tokens", raw.get("prompt_tokens", 0)) or 0)
    out = int(raw.get("output_tokens", raw.get("completion_tokens", 0)) or 0)
    return {"hit": hit, "miss": max(inp - hit, 0), "out": out,
            "reasoning": int((raw.get("output_tokens_details") or {}).get("reasoning_tokens", 0) or 0)}


def cost(model: str, tokens: dict[str, int]) -> float:
    price = ({"hit": 0.044, "miss": 1.32, "out": 3.96}
             if model == "deepseek-v4-pro" else {"hit": 0.006, "miss": 0.30, "out": 1.20})
    return sum(tokens[k] * price[k] for k in ("hit", "miss", "out")) / 1_000_000


def call(bundle: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    documents = [{"path": d["path"], "role": d["role"], "content": d["content"]}
                 for d in bundle["documents"]]
    prompt = json.dumps({"project": bundle["project"], "split": bundle["split"],
                         "requested_examples": args.examples_per_bundle,
                         "documents": documents}, ensure_ascii=False)
    body: dict[str, Any] = {"model": args.model,
                            "input": [{"role": "system", "content": SYSTEM},
                                      {"role": "user", "content": prompt}],
                            "max_output_tokens": args.max_output_tokens}
    if args.reasoning_effort:
        body["reasoning"] = {"effort": args.reasoning_effort}
    errors = []
    for attempt in range(args.retries + 1):
        started = time.monotonic()
        try:
            req = urllib.request.Request(
                API_URL, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers={"Authorization": "Bearer " + api_key(),
                         "Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=args.timeout) as fh:
                payload = json.loads(fh.read().decode("utf-8"))
            text = response_text(payload)
            parsed = first_object(text)
            if parsed is None:
                raise ValueError("provider response was not JSON")
            tokens = usage(payload)
            return {"project": bundle["project"], "payload": parsed,
                    "provider_response_id": payload.get("id"), "status": payload.get("status"),
                    "usage": tokens, "estimated_cost_usd": cost(args.model, tokens),
                    "latency_s": round(time.monotonic() - started, 3), "attempts": attempt + 1}
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError,
                json.JSONDecodeError, ValueError) as exc:
            errors.append(f"{type(exc).__name__}: {exc}"[:1500])
            if attempt < args.retries:
                time.sleep(args.retry_delay)
    return {"project": bundle["project"], "error": errors[-1], "errors": errors,
            "estimated_cost_usd": 0.0}


def norm(value: Any) -> str:
    return " ".join(str(value).split()).casefold()


def evidence_excerpt(content: str, quotes: list[str], cap: int = 6000) -> str:
    intervals = [(0, min(len(content), 1400))]
    for quote in quotes:
        pos = content.find(quote)
        if pos >= 0:
            intervals.append((max(0, pos - 700), min(len(content), pos + len(quote) + 900)))
    intervals.sort()
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1] + 100:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    chunks = []
    for start, end in merged:
        chunks.append(content[start:end])
    text = "\n[... bounded source excerpt ...]\n".join(chunks)
    if len(text) > cap:
        text = text[:cap]
    return text


def validate_example(bundle: dict[str, Any], item: dict[str, Any], index: int,
                     evaluator: Any) -> tuple[dict[str, Any] | None, list[str]]:
    errors = []
    docs = {d["path"]: d for d in bundle["documents"]}
    request = item.get("user_request")
    response = item.get("response")
    evidence = item.get("evidence")
    if not isinstance(request, str) or not request.strip():
        errors.append("user_request missing")
    if not isinstance(response, dict):
        errors.append("response missing")
        return None, errors
    if response.get("response_mode") not in {"document_work", "clarify", "blocked"}:
        errors.append("invalid response_mode")
    if response.get("writes") not in ({}, None):
        errors.append("writes must be empty")
    for field in ("changed", "unchanged", "invalidated", "update_paths"):
        if response.get(field) not in ([], None):
            errors.append(f"{field} must be empty")
    read_paths = response.get("read_paths") or []
    if any(path not in docs for path in read_paths):
        errors.append("read_paths contains unknown path")
    raw_roles = response.get("record_roles") or []
    normalized_roles = []
    for role in raw_roles:
        if isinstance(role, dict) and isinstance(role.get("path"), str) and isinstance(role.get("role"), str):
            role = f"{role['path']}={role['role']}"
        normalized_roles.append(role)
        path = str(role).split("=", 1)[0]
        if path not in docs:
            errors.append(f"record_roles contains unknown path: {path}")
    response["record_roles"] = normalized_roles
    if not isinstance(evidence, list):
        errors.append("evidence missing")
        return None, errors
    seen: set[tuple[str, str]] = set()
    quotes_by_path: dict[str, list[str]] = {}
    for ev in evidence:
        if not isinstance(ev, dict):
            errors.append("evidence row not object")
            continue
        field, atom, path, quote = (ev.get("field"), ev.get("atom"), ev.get("path"), ev.get("quote"))
        if field not in GROUNDED_FIELDS or not all(isinstance(x, str) and x for x in (atom, path, quote)):
            errors.append("evidence row fields invalid")
            continue
        source = request if path == "__user_request__" else docs.get(path, {}).get("content")
        if source is None:
            errors.append(f"evidence unknown path: {path}")
            continue
        if quote not in source:
            errors.append(f"evidence quote not exact: {path}")
            continue
        if "<<TRUNCATED:" in quote or len(quote) > 700:
            errors.append("evidence quote invalid length/truncation")
            continue
        value = response.get(field)
        atoms = value if isinstance(value, list) else [value]
        if not any(norm(atom) == norm(candidate) for candidate in atoms):
            errors.append(f"evidence atom not in response field: {field}")
            continue
        seen.add((field, norm(atom)))
        if path != "__user_request__":
            quotes_by_path.setdefault(path, []).append(quote)
    for field in GROUNDED_FIELDS:
        value = response.get(field)
        atoms = value if isinstance(value, list) else ([value] if value else [])
        for atom in atoms:
            if (field, norm(atom)) not in seen:
                errors.append(f"ungrounded atom: {field}={str(atom)[:120]}")
    if errors:
        return None, sorted(set(errors))
    selected = set(read_paths) | set(quotes_by_path)
    router = next((d["path"] for d in bundle["documents"] if d["role"] == "router"), None)
    if router:
        selected.add(router)
    for d in bundle["documents"]:
        if len(selected) >= len(read_paths) + 2:
            break
        selected.add(d["path"])
    packet_docs = {}
    for path in selected:
        packet_docs[path] = evidence_excerpt(docs[path]["content"], quotes_by_path.get(path, []))
    case = {"id": f"real-{bundle['split']}-{bundle['project']}-{index:02d}",
            "tier": "E6" if item.get("task_type") in {"human_handoff", "llm_handoff", "status_brief"} else "E3",
            "title": f"{bundle['project']} {item.get('task_type', 'document task')}",
            "capabilities": ["real project documents", str(item.get("task_type") or "semantic interface")],
            "packet": {"user_request": request, "visible_entrypoint": router or "project bundle",
                       "documents": packet_docs},
            "expected": response, "must_not_contain": [], "pass_score": 0.85}
    try:
        evaluator.validate_cases({"format": "tuzing-document-eval-v1", "cases": [case]})
        scored = evaluator.score_case(case, response)
        if not scored.get("pass"):
            errors.append("self-score failed")
    except Exception as exc:
        errors.append(f"case validation failed: {exc}")
    if errors:
        return None, sorted(set(errors))
    return {"case": case, "response": response, "evidence": evidence,
            "task_type": item.get("task_type"), "source_bundle_sha256": bundle["bundle_sha256"]}, []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundles", default="runs/bundles/bundles.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="deepseek-v4-pro")
    ap.add_argument("--reasoning-effort", default="medium")
    ap.add_argument("--examples-per-bundle", type=int, default=6)
    ap.add_argument("--split", action="append", default=[])
    ap.add_argument("--limit-bundles", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-output-tokens", type=int, default=16000)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--retry-delay", type=float, default=2.0)
    ap.add_argument("--cap", type=float, default=5.0)
    args = ap.parse_args()

    bundles = [json.loads(line) for line in pathlib.Path(args.bundles).open() if line.strip()]
    if args.split:
        bundles = [b for b in bundles if b["split"] in set(args.split)]
    if args.limit_bundles:
        bundles = bundles[:args.limit_bundles]
    evaluator = load_module(pathlib.Path(__file__).with_name("tuzing-doc-eval.py"), "tuzing_doc_eval_grounded")
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    accepted, rejected, ledgers = [], [], []
    estimated = 0.0
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(call, bundle, args): bundle for bundle in bundles}
        for future in as_completed(futures):
            bundle = futures[future]
            result = future.result()
            estimated += float(result.get("estimated_cost_usd", 0))
            ledgers.append({k: result.get(k) for k in ("project", "provider_response_id", "status", "usage",
                                                       "estimated_cost_usd", "latency_s", "attempts", "error")})
            examples = (result.get("payload") or {}).get("examples") or []
            if result.get("error"):
                rejected.append({"project": bundle["project"], "errors": result.get("errors")})
            elif not isinstance(examples, list):
                rejected.append({"project": bundle["project"], "errors": ["examples not a list"]})
            else:
                for index, item in enumerate(examples):
                    row, errors = validate_example(bundle, item, index, evaluator)
                    if row:
                        prompt = evaluator.build_prompt(row["case"])
                        row.update({"format": "tuzing-document-sft-v1", "id": row["case"]["id"],
                                    "split": bundle["split"], "project": bundle["project"],
                                    "messages": [{"role": "system", "content": prompt["system"]},
                                                 {"role": "user", "content": prompt["user"]},
                                                 {"role": "assistant", "content": json.dumps(row["response"], ensure_ascii=False, sort_keys=True)}]})
                        accepted.append(row)
                    else:
                        rejected.append({"project": bundle["project"], "index": index,
                                         "task_type": item.get("task_type") if isinstance(item, dict) else None,
                                         "errors": errors, "item": item})
            atomic_write(out_dir / "accepted.jsonl", "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in accepted))
            atomic_write(out_dir / "rejected.jsonl", "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in rejected))
            atomic_write(out_dir / "ledger.jsonl", "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in ledgers))
            print(f"{bundle['project']}: accepted={sum(x['project']==bundle['project'] for x in accepted)} "
                  f"rejected={sum(x['project']==bundle['project'] for x in rejected)} est=${estimated:.4f}", flush=True)
            if estimated > args.cap:
                for pending in futures:
                    pending.cancel()
                raise SystemExit(f"generation cap exceeded: ${estimated:.4f} > ${args.cap:.4f}")
    summary = {"format": "tuzing-grounded-generation-summary-v1", "model": args.model,
               "bundles": len(bundles), "accepted": len(accepted), "rejected": len(rejected),
               "acceptance_rate": len(accepted) / max(len(accepted) + len(rejected), 1),
               "by_split": {split: sum(x["split"] == split for x in accepted)
                            for split in ("train", "validation", "holdout")},
               "estimated_cost_usd": round(estimated, 6),
               "elapsed_s": round(time.monotonic() - started, 3),
               "created_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    atomic_write(out_dir / "summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compose bounded model-owned documentation into a read-only model request.

The runtime deliberately does not execute writes. It either emits an
OpenAI-compatible chat request or sends that request to an explicitly supplied
endpoint. Write execution belongs behind a separate verifier because the current
model has not passed the exact-maintenance gate.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import urllib.request
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_module(path: pathlib.Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


def compile_state(args: argparse.Namespace) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(ROOT / "bin/tuzing-doc-compile.py"),
        args.request,
        "--projects-root", args.projects_root,
        "--max-records", str(args.max_records),
        "--max-file-chars", str(args.max_file_chars),
        "--excerpt-chars", str(args.excerpt_chars),
    ]
    if args.project:
        cmd.extend(["--project", args.project])
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(proc.stdout)


def model_request(compiled: dict[str, Any]) -> dict[str, Any]:
    documents = {row["path"]: row["excerpt"] for row in compiled.get("records", [])}
    case = {
        "id": "tuzing-runtime-request",
        "tier": "E6",
        "packet": {
            "user_request": compiled["request"],
            "visible_entrypoint": compiled.get("read_order", [None])[0] if compiled.get("read_order") else None,
            "documents": documents,
            "compiled_state": {
                "mode": compiled.get("mode"),
                "project": compiled.get("project"),
                "read_order": compiled.get("read_order", []),
                "estimated_context_tokens": compiled.get("estimated_context_tokens", 0),
                "project_candidates": compiled.get("project_candidates", []),
            },
        },
    }
    evaluator = load_module(ROOT / "bin/tuzing-doc-eval.py", "tuzing_doc_eval_runtime")
    prompt = evaluator.build_prompt(case)
    return {
        "format": "tuzing-runtime-request-v1",
        "compiled": compiled,
        "messages": [
            {"role": "system", "content": prompt["system"]},
            {"role": "user", "content": prompt["user"]},
        ],
        "execution_boundary": {
            "mode": "read_and_synthesize_only",
            "writes_executed": False,
            "reason": "exact document maintenance has not passed the promotion gate",
        },
    }


def call_endpoint(endpoint: str, model: str, request: dict[str, Any], timeout: int,
                  api_key_env: str) -> dict[str, Any]:
    payload = json.dumps({
        "model": model,
        "messages": request["messages"],
        "temperature": 0,
    }).encode()
    headers = {"Content-Type": "application/json"}
    key = os.environ.get(api_key_env)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as response:
        body = json.load(response)
    choices = body.get("choices") or []
    content = choices[0].get("message", {}).get("content") if choices else None
    parsed = None
    if isinstance(content, str):
        try:
            parsed = evaluator_parse(content)
        except (ValueError, json.JSONDecodeError):
            parsed = None
    return {
        **request,
        "endpoint": endpoint,
        "model": model,
        "response": content,
        "parsed_response": parsed,
        "provider_response": body,
    }


def evaluator_parse(content: str) -> dict[str, Any] | None:
    evaluator = load_module(ROOT / "bin/tuzing-doc-eval.py", "tuzing_doc_eval_parse")
    return evaluator.parse_prediction(content)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Compile external memory and emit or call a read-only model request."
    )
    ap.add_argument("request")
    ap.add_argument("--project")
    ap.add_argument("--projects-root", default=str(pathlib.Path.home() / "ai/docs/projects"))
    ap.add_argument("--max-records", type=int, default=5)
    ap.add_argument("--max-file-chars", type=int, default=24000)
    ap.add_argument("--excerpt-chars", type=int, default=6000)
    ap.add_argument("--endpoint", help="full OpenAI-compatible chat-completions URL")
    ap.add_argument("--model", default="full-doc-v2")
    ap.add_argument("--api-key-env", default="TUZING_API_KEY")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out")
    args = ap.parse_args()

    compiled = compile_state(args)
    request = model_request(compiled)
    result = (call_endpoint(args.endpoint, args.model, request, args.timeout, args.api_key_env)
              if args.endpoint else request)
    text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.out:
        pathlib.Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()

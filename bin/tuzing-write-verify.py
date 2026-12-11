#!/usr/bin/env python3
"""Construct exact write candidates from bounded edits without touching files."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
from typing import Any

PLAN_FORMAT = "tuzing-document-edit-plan-v1"
RESULT_FORMAT = "tuzing-verified-write-bundle-v1"
SHA256_RX = re.compile(r"^[0-9a-f]{64}$")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_sources(payload: dict[str, Any]) -> dict[str, str]:
    if not isinstance(payload, dict):
        raise ValueError("sources must be a JSON object")
    documents = payload.get("documents")
    if not isinstance(documents, dict):
        raise ValueError("sources must contain a documents object")
    result: dict[str, str] = {}
    for path, value in documents.items():
        if not isinstance(path, str) or not path:
            raise ValueError("every source path must be a non-empty string")
        content = value.get("content") if isinstance(value, dict) else value
        if not isinstance(content, str):
            raise ValueError(f"source content must be text: {path}")
        result[path] = content
    return result


def parse_path_hash(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected PATH=SHA256")
    path, digest = value.rsplit("=", 1)
    if not path or not SHA256_RX.fullmatch(digest):
        raise argparse.ArgumentTypeError("expected non-empty PATH and lowercase SHA256")
    return path, digest


def verify_plan(sources: dict[str, str], plan: dict[str, Any],
                allowed_paths: set[str], preserve_paths: set[str],
                expected_hashes: dict[str, str] | None = None) -> dict[str, Any]:
    errors: list[str] = []
    expected_hashes = expected_hashes or {}
    if not isinstance(plan, dict):
        plan = {}
        errors.append("plan must be a JSON object")
    if plan.get("format") != PLAN_FORMAT:
        errors.append(f"plan format must be {PLAN_FORMAT}")
    edits = plan.get("edits")
    if not isinstance(edits, list):
        errors.append("plan edits must be a list")
        edits = []
    if not allowed_paths:
        errors.append("an external authorized-path allowlist is required")
    overlap = sorted(allowed_paths & preserve_paths)
    if overlap:
        errors.append("paths cannot be both authorized and preserved: " + ", ".join(overlap))

    writes: dict[str, str] = {}
    edit_reports: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, edit in enumerate(edits):
        prefix = f"edit[{index}]"
        if not isinstance(edit, dict):
            errors.append(f"{prefix} must be an object")
            continue
        path = edit.get("path")
        if not isinstance(path, str) or not path:
            errors.append(f"{prefix}.path must be a non-empty string")
            continue
        if path in seen:
            errors.append(f"duplicate edit path: {path}")
            continue
        seen.add(path)
        if path not in allowed_paths:
            errors.append(f"path is not externally authorized: {path}")
        if path in preserve_paths:
            errors.append(f"preserved path cannot be edited: {path}")

        operations = edit.get("operations")
        if not isinstance(operations, list) or not operations:
            errors.append(f"{prefix}.operations must be a non-empty list")
            continue
        source = sources.get(path)
        source_digest = sha256_text(source) if source is not None else None
        supplied_digest = edit.get("source_sha256")
        current = source

        if source is None:
            if supplied_digest not in (None, ""):
                errors.append(f"new path must not claim a source hash: {path}")
            if (len(operations) != 1 or not isinstance(operations[0], dict)
                    or operations[0].get("op") != "create"):
                errors.append(f"missing source requires one create operation: {path}")
                continue
            content = operations[0].get("content")
            if not isinstance(content, str):
                errors.append(f"create content must be text: {path}")
                continue
            current = content
        else:
            if not isinstance(supplied_digest, str) or not SHA256_RX.fullmatch(supplied_digest):
                errors.append(f"existing path requires a lowercase source_sha256: {path}")
            elif supplied_digest != source_digest:
                errors.append(f"source hash mismatch: {path}")
            for op_index, operation in enumerate(operations):
                op_prefix = f"{prefix}.operations[{op_index}]"
                if not isinstance(operation, dict) or operation.get("op") != "replace_exact":
                    errors.append(f"{op_prefix} must be a replace_exact object")
                    continue
                old, new = operation.get("old"), operation.get("new")
                if not isinstance(old, str) or not old:
                    errors.append(f"{op_prefix}.old must be non-empty text")
                    continue
                if not isinstance(new, str):
                    errors.append(f"{op_prefix}.new must be text")
                    continue
                matches = current.count(old) if current is not None else 0
                if matches != 1:
                    errors.append(f"exact source fragment occurs {matches} times in {path}")
                    continue
                current = current.replace(old, new, 1)

        if current is None:
            continue
        result_digest = sha256_text(current)
        expected = expected_hashes.get(path)
        if expected is not None and result_digest != expected:
            errors.append(f"result hash mismatch: {path}")
        writes[path] = current
        edit_reports.append({
            "path": path,
            "source_sha256": source_digest,
            "result_sha256": result_digest,
            "operations": len(operations),
        })

    for path in sorted(expected_hashes):
        if path not in seen:
            errors.append(f"expected result path was not edited: {path}")
    preserved = {}
    for path in sorted(preserve_paths):
        if path not in sources:
            errors.append(f"preserved path missing from source snapshot: {path}")
        else:
            preserved[path] = sha256_text(sources[path])

    verified = not errors
    return {
        "format": RESULT_FORMAT,
        "verified": verified,
        "errors": errors,
        "authorized_paths": sorted(allowed_paths),
        "preserved_paths": preserved,
        "edits": edit_reports,
        "writes": writes if verified else {},
        "filesystem_mutated": False,
    }


def atomic_write(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", required=True, help="JSON snapshot with a documents object")
    ap.add_argument("--plan", required=True, help=f"{PLAN_FORMAT} JSON plan")
    ap.add_argument("--allow-path", action="append", default=[], help="externally authorized path; repeatable")
    ap.add_argument("--preserve-path", action="append", default=[], help="path that must not be edited; repeatable")
    ap.add_argument("--expect-sha", action="append", default=[], type=parse_path_hash,
                    metavar="PATH=SHA256", help="externally supplied expected result hash")
    ap.add_argument("--out")
    args = ap.parse_args()

    sources_payload = json.loads(pathlib.Path(args.sources).read_text(encoding="utf-8"))
    plan = json.loads(pathlib.Path(args.plan).read_text(encoding="utf-8"))
    sources = load_sources(sources_payload)
    expected_hashes = dict(args.expect_sha)
    if len(expected_hashes) != len(args.expect_sha):
        ap.error("duplicate --expect-sha path")
    report = verify_plan(sources, plan, set(args.allow_path), set(args.preserve_path), expected_hashes)
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.out:
        atomic_write(pathlib.Path(args.out), text)
    else:
        sys.stdout.write(text)
    raise SystemExit(0 if report["verified"] else 1)


if __name__ == "__main__":
    main()

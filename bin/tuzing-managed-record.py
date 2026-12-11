#!/usr/bin/env python3
"""Compile typed updates to canonical managed records without touching files."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
from typing import Any


INTENT_FORMAT = "tuzing-managed-record-intent-v1"
PROPOSAL_FORMAT = "tuzing-managed-fields-v1"
CATALOG_FORMAT = "tuzing-managed-choice-catalog-v1"
SELECTION_FORMAT = "tuzing-managed-selection-v1"
RECORD_FORMAT = "tuzing-managed-record-v1"
BUNDLE_FORMAT = "tuzing-managed-record-bundle-v1"
SHA256_RX = re.compile(r"^[0-9a-f]{64}$")
NAME_RX = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
MAX_UPDATES = 64
MAX_GROUPS = 64
MAX_CANDIDATES_PER_GROUP = 256
MAX_TOTAL_CANDIDATES = 4096
MAX_CONTAINER_ITEMS = 256
MAX_DEPTH = 8
MAX_STRING_BYTES = 262_144
MAX_RECORD_BYTES = 1_048_576
MAX_PATH_BYTES = 4_096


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
        if (not isinstance(path, str) or not path
                or len(path.encode("utf-8")) > MAX_PATH_BYTES):
            raise ValueError("every source path must be non-empty and at most 4096 UTF-8 bytes")
        content = value.get("content") if isinstance(value, dict) else value
        if not isinstance(content, str):
            raise ValueError(f"source content must be text: {path}")
        result[path] = content
    return result


def parse_path_hash(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected PATH=SHA256")
    path, digest = value.rsplit("=", 1)
    if not path or len(path.encode("utf-8")) > MAX_PATH_BYTES or not SHA256_RX.fullmatch(digest):
        raise argparse.ArgumentTypeError(
            "expected PATH up to 4096 UTF-8 bytes and lowercase SHA256")
    return path, digest


def normalize_value(value: Any, prefix: str = "value", depth: int = 0) -> Any:
    """Accept bounded deterministic JSON and reject ambiguous numeric encodings."""
    if depth > MAX_DEPTH:
        raise ValueError(f"{prefix} exceeds maximum nesting depth {MAX_DEPTH}")
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, str):
        if len(value.encode("utf-8")) > MAX_STRING_BYTES:
            raise ValueError(f"{prefix} exceeds maximum string size")
        return value
    if isinstance(value, float):
        raise ValueError(f"{prefix} must not contain floating-point numbers")
    if isinstance(value, list):
        if len(value) > MAX_CONTAINER_ITEMS:
            raise ValueError(f"{prefix} exceeds maximum list items {MAX_CONTAINER_ITEMS}")
        return [normalize_value(item, f"{prefix}[{index}]", depth + 1)
                for index, item in enumerate(value)]
    if isinstance(value, dict):
        if len(value) > MAX_CONTAINER_ITEMS:
            raise ValueError(f"{prefix} exceeds maximum object fields {MAX_CONTAINER_ITEMS}")
        result = {}
        for key, item in value.items():
            if not isinstance(key, str) or not NAME_RX.fullmatch(key):
                raise ValueError(f"{prefix} has invalid field name: {key!r}")
            result[key] = normalize_value(item, f"{prefix}.{key}", depth + 1)
        return result
    raise ValueError(f"{prefix} contains unsupported JSON value")


def render_record(kind: str, fields: dict[str, Any]) -> str:
    if not isinstance(kind, str) or not NAME_RX.fullmatch(kind):
        raise ValueError("record kind must be a lowercase managed name")
    normalized = normalize_value(fields, "fields")
    if not isinstance(normalized, dict):
        raise ValueError("record fields must be an object")
    record = {"fields": normalized, "format": RECORD_FORMAT, "kind": kind}
    rendered = json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if len(rendered.encode("utf-8")) > MAX_RECORD_BYTES:
        raise ValueError(f"managed record exceeds maximum size {MAX_RECORD_BYTES}")
    return rendered


def parse_record(text: str, path: str) -> tuple[str, dict[str, Any]]:
    if len(text.encode("utf-8")) > MAX_RECORD_BYTES:
        raise ValueError(f"managed record exceeds maximum size {MAX_RECORD_BYTES}: {path}")
    try:
        record = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"managed record is not JSON: {path}: {exc.msg}") from exc
    if not isinstance(record, dict):
        raise ValueError(f"managed record must be an object: {path}")
    if set(record) != {"format", "kind", "fields"}:
        raise ValueError(f"managed record has unsupported top-level fields: {path}")
    if record.get("format") != RECORD_FORMAT:
        raise ValueError(f"managed record format must be {RECORD_FORMAT}: {path}")
    kind = record.get("kind")
    fields = record.get("fields")
    canonical = render_record(kind, fields)
    if canonical != text:
        raise ValueError(f"managed record is not canonically serialized: {path}")
    return kind, normalize_value(fields, "fields")


def compile_intent(sources: dict[str, str], intent: dict[str, Any],
                   allowed_paths: set[str], preserve_paths: set[str],
                   expected_hashes: dict[str, str] | None = None) -> dict[str, Any]:
    errors: list[str] = []
    expected_hashes = expected_hashes or {}
    if not isinstance(intent, dict):
        intent = {}
        errors.append("intent must be a JSON object")
    elif set(intent) != {"format", "updates"}:
        errors.append("intent must contain only format and updates")
    if intent.get("format") != INTENT_FORMAT:
        errors.append(f"intent format must be {INTENT_FORMAT}")
    updates = intent.get("updates")
    if not isinstance(updates, list) or not updates:
        errors.append("intent updates must be a non-empty list")
        updates = []
    elif len(updates) > MAX_UPDATES:
        errors.append(f"intent exceeds maximum updates {MAX_UPDATES}")
        updates = updates[:MAX_UPDATES]
    if not allowed_paths:
        errors.append("an external authorized-path allowlist is required")
    overlap = sorted(allowed_paths & preserve_paths)
    if overlap:
        errors.append("paths cannot be both authorized and preserved: " + ", ".join(overlap))

    writes: dict[str, str] = {}
    reports: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, update in enumerate(updates):
        prefix = f"update[{index}]"
        if not isinstance(update, dict):
            errors.append(f"{prefix} must be an object")
            continue
        allowed_update_fields = {"path", "kind", "source_sha256", "set", "remove"}
        required_update_fields = {"path", "kind", "source_sha256"}
        extra_fields = sorted(set(update) - allowed_update_fields)
        missing_fields = sorted(required_update_fields - set(update))
        if extra_fields:
            errors.append(f"{prefix} has unsupported fields: " + ", ".join(extra_fields))
        if missing_fields:
            errors.append(f"{prefix} is missing fields: " + ", ".join(missing_fields))
            continue
        path = update.get("path")
        if (not isinstance(path, str) or not path
                or len(path.encode("utf-8")) > MAX_PATH_BYTES):
            errors.append(f"{prefix}.path must be non-empty and at most 4096 UTF-8 bytes")
            continue
        if path in seen:
            errors.append(f"duplicate update path: {path}")
            continue
        seen.add(path)
        if path not in allowed_paths:
            errors.append(f"path is not externally authorized: {path}")
        if path in preserve_paths:
            errors.append(f"preserved path cannot be updated: {path}")

        kind = update.get("kind")
        if not isinstance(kind, str) or not NAME_RX.fullmatch(kind):
            errors.append(f"{prefix}.kind must be a lowercase managed name")
            continue
        set_fields = update.get("set", {})
        remove_fields = update.get("remove", [])
        if not isinstance(set_fields, dict):
            errors.append(f"{prefix}.set must be an object")
            continue
        if not isinstance(remove_fields, list) or any(
                not isinstance(field, str) or not NAME_RX.fullmatch(field)
                for field in remove_fields):
            errors.append(f"{prefix}.remove must be a list of managed field names")
            continue
        if len(set(remove_fields)) != len(remove_fields):
            errors.append(f"{prefix}.remove contains duplicate fields")
            continue
        overlap_fields = sorted(set(set_fields) & set(remove_fields))
        if overlap_fields:
            errors.append(f"{prefix} cannot set and remove the same fields: "
                          + ", ".join(overlap_fields))
            continue
        if not set_fields and not remove_fields:
            errors.append(f"{prefix} must set or remove at least one field")
            continue
        try:
            normalized_set = normalize_value(set_fields, f"{prefix}.set")
        except ValueError as exc:
            errors.append(str(exc))
            continue

        source = sources.get(path)
        source_digest = sha256_text(source) if source is not None else None
        supplied_digest = update.get("source_sha256")
        if source is None:
            if supplied_digest not in (None, ""):
                errors.append(f"new managed path must not claim a source hash: {path}")
            if remove_fields:
                errors.append(f"new managed path cannot remove fields: {path}")
                continue
            fields: dict[str, Any] = {}
        else:
            if not isinstance(supplied_digest, str) or not SHA256_RX.fullmatch(supplied_digest):
                errors.append(f"existing managed path requires a lowercase source_sha256: {path}")
            elif supplied_digest != source_digest:
                errors.append(f"source hash mismatch: {path}")
            try:
                source_kind, fields = parse_record(source, path)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if source_kind != kind:
                errors.append(f"managed record kind mismatch: {path}")
                continue
            fields = dict(fields)

        missing = sorted(field for field in remove_fields if field not in fields)
        if missing:
            errors.append(f"cannot remove absent managed fields from {path}: " + ", ".join(missing))
            continue
        for field in remove_fields:
            del fields[field]
        fields.update(normalized_set)
        try:
            target = render_record(kind, fields)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if source is not None and target == source:
            errors.append(f"managed update makes no change: {path}")
            continue
        result_digest = sha256_text(target)
        expected = expected_hashes.get(path)
        if expected is not None and result_digest != expected:
            errors.append(f"result hash mismatch: {path}")
        writes[path] = target
        reports.append({
            "path": path,
            "kind": kind,
            "source_sha256": source_digest,
            "result_sha256": result_digest,
            "set_fields": sorted(normalized_set),
            "removed_fields": sorted(remove_fields),
        })

    for path in sorted(expected_hashes):
        if path not in seen:
            errors.append(f"expected result path was not updated: {path}")
    preserved = {}
    for path in sorted(preserve_paths):
        if path not in sources:
            errors.append(f"preserved path missing from source snapshot: {path}")
        else:
            preserved[path] = sha256_text(sources[path])

    verified = not errors
    return {
        "format": BUNDLE_FORMAT,
        "verified": verified,
        "errors": errors,
        "authorized_paths": sorted(allowed_paths),
        "preserved_paths": preserved,
        "records": reports,
        "writes": writes if verified else {},
        "path_binding": "intent",
        "source_hash_binding": "intent",
        "filesystem_mutated": False,
    }


def compile_proposal(sources: dict[str, str], proposal: dict[str, Any],
                     target_path: str, kind: str, allowed_paths: set[str],
                     preserve_paths: set[str],
                     expected_hashes: dict[str, str] | None = None) -> dict[str, Any]:
    """Wrap a pathless model proposal with external path, kind, and source state."""
    proposal_errors: list[str] = []
    if not isinstance(proposal, dict):
        proposal = {}
        proposal_errors.append("proposal must be a JSON object")
    elif set(proposal) != {"format", "set", "remove"}:
        proposal_errors.append("proposal must contain only format, set, and remove")
    if proposal.get("format") != PROPOSAL_FORMAT:
        proposal_errors.append(f"proposal format must be {PROPOSAL_FORMAT}")
    source = sources.get(target_path)
    wrapped = {
        "format": INTENT_FORMAT,
        "updates": [{
            "path": target_path,
            "kind": kind,
            "source_sha256": sha256_text(source) if source is not None else None,
            "set": proposal.get("set", {}),
            "remove": proposal.get("remove", []),
        }],
    }
    report = compile_intent(
        sources, wrapped, allowed_paths, preserve_paths, expected_hashes)
    if proposal_errors:
        report["errors"] = proposal_errors + report["errors"]
        report["verified"] = False
        report["writes"] = {}
    report["path_binding"] = "external"
    report["source_hash_binding"] = "derived_from_snapshot"
    return report


def parse_catalog_candidate(candidate: Any, prefix: str) -> tuple[dict[str, Any], list[str]]:
    if not isinstance(candidate, dict) or set(candidate) != {"set", "remove"}:
        raise ValueError(f"{prefix} must contain only set and remove")
    set_fields = candidate.get("set")
    remove_fields = candidate.get("remove")
    if not isinstance(set_fields, dict):
        raise ValueError(f"{prefix}.set must be an object")
    if not isinstance(remove_fields, list) or any(
            not isinstance(field, str) or not NAME_RX.fullmatch(field)
            for field in remove_fields):
        raise ValueError(f"{prefix}.remove must be a list of managed field names")
    if len(set(remove_fields)) != len(remove_fields):
        raise ValueError(f"{prefix}.remove contains duplicate fields")
    overlap = sorted(set(set_fields) & set(remove_fields))
    if overlap:
        raise ValueError(f"{prefix} cannot set and remove the same fields: "
                         + ", ".join(overlap))
    normalized = normalize_value(set_fields, f"{prefix}.set")
    return normalized, list(remove_fields)


def compile_selection(sources: dict[str, str], selection: dict[str, Any],
                      catalog: dict[str, Any], target_path: str, kind: str,
                      allowed_paths: set[str], preserve_paths: set[str],
                      expected_hashes: dict[str, str] | None = None) -> dict[str, Any]:
    """Compile opaque per-group model choices from an external typed catalog."""
    errors: list[str] = []
    if not isinstance(catalog, dict):
        catalog = {}
        errors.append("catalog must be a JSON object")
    elif set(catalog) != {"format", "groups"}:
        errors.append("catalog must contain only format and groups")
    if catalog.get("format") != CATALOG_FORMAT:
        errors.append(f"catalog format must be {CATALOG_FORMAT}")
    groups = catalog.get("groups")
    if not isinstance(groups, dict) or not groups:
        errors.append("catalog groups must be a non-empty object")
        groups = {}
    elif len(groups) > MAX_GROUPS:
        errors.append(f"catalog exceeds maximum groups {MAX_GROUPS}")

    parsed: dict[str, dict[str, tuple[dict[str, Any], list[str]]]] = {}
    total_candidates = 0
    for group, candidates in groups.items():
        prefix = f"catalog.groups.{group}"
        if not isinstance(group, str) or not NAME_RX.fullmatch(group):
            errors.append(f"catalog has invalid group name: {group!r}")
            continue
        if not isinstance(candidates, dict) or not candidates:
            errors.append(f"{prefix} must be a non-empty candidate object")
            continue
        if len(candidates) > MAX_CANDIDATES_PER_GROUP:
            errors.append(
                f"{prefix} exceeds maximum candidates {MAX_CANDIDATES_PER_GROUP}")
        parsed[group] = {}
        total_candidates += len(candidates)
        for candidate_id, candidate in candidates.items():
            candidate_prefix = f"{prefix}.{candidate_id}"
            if not isinstance(candidate_id, str) or not NAME_RX.fullmatch(candidate_id):
                errors.append(f"{prefix} has invalid candidate ID: {candidate_id!r}")
                continue
            try:
                parsed[group][candidate_id] = parse_catalog_candidate(
                    candidate, candidate_prefix)
            except ValueError as exc:
                errors.append(str(exc))
    if total_candidates > MAX_TOTAL_CANDIDATES:
        errors.append(f"catalog exceeds maximum total candidates {MAX_TOTAL_CANDIDATES}")

    if not isinstance(selection, dict):
        selection = {}
        errors.append("selection must be a JSON object")
    elif set(selection) != {"format", "choices"}:
        errors.append("selection must contain only format and choices")
    if selection.get("format") != SELECTION_FORMAT:
        errors.append(f"selection format must be {SELECTION_FORMAT}")
    choices = selection.get("choices")
    if not isinstance(choices, dict):
        errors.append("selection choices must be an object")
        choices = {}
    else:
        missing = sorted(set(groups) - set(choices))
        extra = sorted(set(choices) - set(groups))
        if missing:
            errors.append("selection is missing catalog groups: " + ", ".join(missing))
        if extra:
            errors.append("selection has unknown catalog groups: " + ", ".join(extra))

    merged_set: dict[str, Any] = {}
    merged_remove: list[str] = []
    touched: dict[str, str] = {}
    selected: dict[str, str] = {}
    for group in sorted(groups):
        candidate_id = choices.get(group)
        if not isinstance(candidate_id, str) or not NAME_RX.fullmatch(candidate_id):
            errors.append(f"selection choice for {group} must be a candidate ID")
            continue
        if candidate_id not in parsed.get(group, {}):
            errors.append(f"selection choice is not in catalog group {group}: {candidate_id}")
            continue
        selected[group] = candidate_id
        set_fields, remove_fields = parsed[group][candidate_id]
        for field, value in set_fields.items():
            if field in touched:
                errors.append(
                    f"selected catalog groups conflict on field {field}: "
                    f"{touched[field]}, {group}")
                continue
            touched[field] = group
            merged_set[field] = value
        for field in remove_fields:
            if field in touched:
                errors.append(
                    f"selected catalog groups conflict on field {field}: "
                    f"{touched[field]}, {group}")
                continue
            touched[field] = group
            merged_remove.append(field)

    proposal = {"format": PROPOSAL_FORMAT, "set": merged_set,
                "remove": merged_remove}
    report = compile_proposal(
        sources, proposal, target_path, kind, allowed_paths, preserve_paths,
        expected_hashes)
    if errors:
        report["errors"] = errors + report["errors"]
        report["verified"] = False
        report["writes"] = {}
    report["choice_binding"] = "external_catalog"
    report["selected_choices"] = selected
    report["catalog_groups"] = sorted(groups)
    return report


def atomic_write(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", required=True, help="JSON snapshot with a documents object")
    input_group = ap.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--proposal", help=f"pathless {PROPOSAL_FORMAT} JSON")
    input_group.add_argument("--selection", help=f"opaque {SELECTION_FORMAT} JSON")
    input_group.add_argument("--intent", help=f"trusted multi-record {INTENT_FORMAT} JSON")
    ap.add_argument("--catalog", help=f"external {CATALOG_FORMAT} JSON for --selection")
    ap.add_argument("--target-path", help="externally selected path for --proposal/--selection")
    ap.add_argument("--kind", help="externally selected managed-record kind for --proposal/--selection")
    ap.add_argument("--allow-path", action="append", default=[], help="externally authorized path; repeatable")
    ap.add_argument("--preserve-path", action="append", default=[], help="path that must not change; repeatable")
    ap.add_argument("--expect-sha", action="append", default=[], type=parse_path_hash,
                    metavar="PATH=SHA256", help="externally supplied expected result hash")
    ap.add_argument("--out")
    args = ap.parse_args()

    if args.proposal and (not args.target_path or not args.kind):
        ap.error("--proposal requires --target-path and --kind")
    if args.selection and (not args.target_path or not args.kind or not args.catalog):
        ap.error("--selection requires --catalog, --target-path, and --kind")
    if args.intent and (args.target_path or args.kind or args.catalog):
        ap.error("--target-path, --kind, and --catalog are not valid with --intent")
    if args.proposal and args.catalog:
        ap.error("--catalog is only valid with --selection")
    sources_payload = json.loads(pathlib.Path(args.sources).read_text(encoding="utf-8"))
    candidate_path = args.proposal or args.selection or args.intent
    candidate = json.loads(pathlib.Path(candidate_path).read_text(encoding="utf-8"))
    catalog = (json.loads(pathlib.Path(args.catalog).read_text(encoding="utf-8"))
               if args.catalog else None)
    sources = load_sources(sources_payload)
    expected_hashes = dict(args.expect_sha)
    if len(expected_hashes) != len(args.expect_sha):
        ap.error("duplicate --expect-sha path")
    if args.proposal:
        report = compile_proposal(
            sources, candidate, args.target_path, args.kind,
            set(args.allow_path), set(args.preserve_path), expected_hashes)
    elif args.selection:
        report = compile_selection(
            sources, candidate, catalog, args.target_path, args.kind,
            set(args.allow_path), set(args.preserve_path), expected_hashes)
    else:
        report = compile_intent(
            sources, candidate, set(args.allow_path), set(args.preserve_path),
            expected_hashes)
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.out:
        atomic_write(pathlib.Path(args.out), text)
    else:
        sys.stdout.write(text)
    raise SystemExit(0 if report["verified"] else 1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build traceable document-work episodes from private local evidence.

The tracked catalog contains only compact locators and reviewed semantic keys.
This tool resolves those locators against snajpagent journals, Codex history,
and Git, redacts payloads, and writes private JSONL suitable for inspection or
later view generation. It never guesses a journal/commit join.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import importlib.util
import json
import pathlib
import re
import subprocess
import sys
from typing import Any

ANSI = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")
REDACTIONS = [
    ("private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S)),
    ("openai-key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("anthropic-key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("github-token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}\b")),
    ("hf-token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{20,}=*")),
    ("secret-assignment", re.compile(
        r"(?i)\b(?:password|passwd|passphrase|secret|api[_-]?key|access[_-]?token|private[_-]?key)"
        r"\b\s*[:=]\s*[\"']?([^\s\"']{8,})")),
]
URL_USERINFO = re.compile(r"(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*://)[^/@\s:]+:[^@\s]+@")
PRIVATE_IP = re.compile(r"\b(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})\b")
LABELS = {"gold", "silver", "rejected", "ambiguous", "evidence-only"}
OUTCOMES = {"verified", "partial", "corrected", "rejected", "active", "historical"}
SOURCE_KINDS = {"snajpagent_journal", "codex_history", "normalized_record"}


def validate_semantic_key(key: dict[str, Any]) -> None:
    for name, value in key.items():
        if isinstance(value, list):
            if len(value) > 12 and all(isinstance(x, str) for x in value) and sum(len(x) == 1 for x in value) > .8 * len(value):
                raise ValueError(f"semantic field {name} is a sentence split into characters")
            if any(not isinstance(item, str) or not item.strip() for item in value):
                raise ValueError(f"semantic field {name} must contain nonempty string atoms")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def redact(text: str) -> tuple[str, collections.Counter[str]]:
    hits: collections.Counter[str] = collections.Counter()
    text = ANSI.sub("", text or "")
    text, n = URL_USERINFO.subn(r"\g<scheme><<REDACTED-URL-USERINFO>>@", text)
    hits["url-userinfo"] += n
    text, n = PRIVATE_IP.subn("<<REDACTED:private-ip>>", text)
    hits["private-ip"] += n
    for name, rx in REDACTIONS:
        text, n = rx.subn(f"<<REDACTED:{name}>>", text)
        hits[name] += n
    return text, hits


def bounded(text: str, cap: int) -> tuple[str, bool, collections.Counter[str]]:
    text, hits = redact(text)
    if cap and len(text) > cap:
        digest = sha256_bytes(text.encode("utf-8"))
        omitted = len(text) - cap
        return text[:cap] + f"\n<<TRUNCATED:{omitted}:sha256={digest}>>", True, hits
    return text, False, hits


def iso_ms(value: int | None) -> str | None:
    if value is None:
        return None
    return dt.datetime.fromtimestamp(value / 1000, dt.timezone.utc).isoformat()


def run_git(repo: str, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", repo, *args], text=True, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, check=False,
    )
    if proc.returncode:
        raise ValueError(f"git -C {repo} {' '.join(args)}: {proc.stderr.strip()}")
    return proc.stdout


def validate_catalog(catalog: dict[str, Any]) -> None:
    if catalog.get("format") != "tuzing-document-work-catalog-v1":
        raise ValueError("unsupported catalog format")
    episodes = catalog.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("catalog episodes must be a non-empty list")
    ids: set[str] = set()
    for ep in episodes:
        eid = ep.get("id")
        if not isinstance(eid, str) or not eid:
            raise ValueError("episode id missing")
        if eid in ids:
            raise ValueError(f"duplicate episode id: {eid}")
        ids.add(eid)
        if ep.get("label") not in LABELS:
            raise ValueError(f"{eid}: invalid label")
        if ep.get("outcome") not in OUTCOMES:
            raise ValueError(f"{eid}: invalid outcome")
        src = ep.get("source") or {}
        if src.get("kind") not in SOURCE_KINDS:
            raise ValueError(f"{eid}: invalid source kind")
        if not isinstance(ep.get("semantic_key"), dict) or not ep["semantic_key"].get("objective"):
            raise ValueError(f"{eid}: semantic_key.objective missing")
        validate_semantic_key(ep["semantic_key"])
        if ep.get("label") in {"gold", "silver", "rejected"} and not ep.get("views"):
            raise ValueError(f"{eid}: trainable/rejected episode needs views")


def load_events(path: pathlib.Path, start: int, end: int) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            obj = json.loads(line)
            seq = obj.get("seq")
            if not isinstance(seq, int) or seq < start:
                continue
            if seq > end:
                break
            events.append(obj)
    return events


def extract_journal(source: dict[str, Any], args: argparse.Namespace) -> tuple[dict[str, Any], collections.Counter[str]]:
    path = pathlib.Path(source["path"])
    start = int(source["input_seq"])
    end = int(source.get("end_seq", start))
    events = load_events(path, start, end)
    if not events:
        raise ValueError(f"no events at {path}:{start}-{end}")
    first = next((e for e in events if e.get("seq") == start), None)
    if not first or first.get("type") not in {"input_received", "steering_added"}:
        raise ValueError(f"{path}:{start} is not an operator input_received/steering_added event")
    if first.get("event_sha256") != source.get("event_sha256"):
        raise ValueError(f"{path}:{start} event hash mismatch")
    request, req_trunc, hits = bounded(first.get("data", {}).get("text", ""), args.request_cap)

    chunks: dict[str, dict[int, str]] = collections.defaultdict(dict)
    chunk_meta: dict[str, dict[str, Any]] = {}
    calls: dict[str, dict[str, Any]] = {}
    results: dict[str, dict[str, Any]] = {}
    usage = collections.Counter()
    for event in events:
        typ = event.get("type")
        data = event.get("data") or {}
        if typ == "response_output":
            item = data.get("item") or {}
            if item.get("kind") != "assistant" or not isinstance(item.get("text"), str):
                continue
            iid = item.get("<redacted:secret>_item_id") or item.get("provider_item_id") or f"seq-{event.get('seq')}"
            chunks[iid][int(data.get("offset") or 0)] = item["text"]
            chunk_meta[iid] = {"phase": item.get("phase"), "turn_id": data.get("turn_id")}
        elif typ == "response_completed":
            for key, value in (data.get("usage") or {}).items():
                if isinstance(value, int):
                    usage[key] += value
            for item in data.get("items") or []:
                if item.get("kind") != "tool_call":
                    continue
                call_id = item.get("call_id") or item.get("provider_call_id")
                if not call_id:
                    continue
                raw = item.get("arguments")
                if not isinstance(raw, str):
                    raw = json.dumps(raw, ensure_ascii=False, sort_keys=True)
                text, trunc, h = bounded(raw, args.tool_cap)
                hits.update(h)
                calls[call_id] = {"call_id": call_id, "name": item.get("name"), "arguments": text,
                                  "truncated": trunc, "turn_id": data.get("turn_id")}
        elif typ == "tool_finished":
            call_id = data.get("call_id")
            result = data.get("result") or {}
            raw = result.get("model_text")
            if not isinstance(raw, str):
                raw = json.dumps(result, ensure_ascii=False, sort_keys=True)
            text, trunc, h = bounded(raw, args.tool_result_cap)
            hits.update(h)
            results[call_id] = {"call_id": call_id, "status": result.get("status"),
                                "exit_code": result.get("exit_code"), "output": text,
                                "truncated": trunc, "turn_id": data.get("turn_id")}

    assistant = []
    for iid, parts in chunks.items():
        text = "".join(parts[k] for k in sorted(parts))
        text, trunc, h = bounded(text, args.assistant_cap)
        hits.update(h)
        assistant.append({"item_id": iid, "text": text, "truncated": trunc, **chunk_meta.get(iid, {})})
    tools = []
    for call_id, call in calls.items():
        row = dict(call)
        if call_id in results:
            row["result"] = results[call_id]
        tools.append(row)
    return {
        "kind": "snajpagent_journal",
        "path": str(path),
        "session_id": first.get("session_id"),
        "input_seq": start,
        "end_seq": end,
        "event_sha256": first.get("event_sha256"),
        "received_at": iso_ms(first.get("time_ms")),
        "request": request,
        "request_truncated": req_trunc,
        "assistant_items": assistant,
        "tool_actions": tools,
        "usage": dict(usage),
    }, hits


def extract_codex_history(source: dict[str, Any], args: argparse.Namespace) -> tuple[dict[str, Any], collections.Counter[str]]:
    path = pathlib.Path(source["path"])
    wanted = int(source["line"])
    found = None
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line_no, line in enumerate(fh, 1):
            if line_no == wanted:
                found = json.loads(line)
                break
    if found is None:
        raise ValueError(f"missing {path}:{wanted}")
    if found.get("session_id") != source.get("session_id"):
        raise ValueError(f"{path}:{wanted} session mismatch")
    if int(found.get("ts", -1)) != int(source.get("ts", -2)):
        raise ValueError(f"{path}:{wanted} timestamp mismatch")
    text, trunc, hits = bounded(found.get("text", ""), args.request_cap)
    return {
        "kind": "codex_history",
        "path": str(path),
        "line": wanted,
        "session_id": found.get("session_id"),
        "timestamp": dt.datetime.fromtimestamp(found["ts"], dt.timezone.utc).isoformat(),
        "request": text,
        "request_truncated": trunc,
        "assistant_items": [],
        "tool_actions": [],
        "usage": {},
    }, hits


def extract_normalized_record(source: dict[str, Any]) -> tuple[dict[str, Any], collections.Counter[str]]:
    """Resolve one already-redacted record from tuzing-ingest.py by stable id."""
    path = pathlib.Path(source["path"])
    wanted = source["id"]
    found = None
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            row = json.loads(line)
            if row.get("id") == wanted:
                found = row
                break
    if found is None:
        raise ValueError(f"missing normalized record {wanted} in {path}")
    if found.get("format") != "tuzing-source-record-v1":
        raise ValueError(f"{wanted}: unsupported normalized record format")
    unsigned = dict(found)
    claimed = unsigned.pop("record_sha256", None)
    actual = hashlib.sha256(json.dumps(
        unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    if claimed != actual:
        raise ValueError(f"{wanted}: normalized record integrity check failed")
    expected = source.get("record_sha256")
    if expected and actual != expected:
        raise ValueError(f"{wanted}: normalized record hash mismatch")
    return {
        "kind": "normalized_record",
        "path": str(path),
        "id": wanted,
        "record_sha256": found.get("record_sha256"),
        "source_kind": found.get("kind"),
        "project": found.get("project"),
        "timestamp": found.get("occurred_at"),
        "payload": found.get("payload") or {},
        "source_locator": (found.get("source") or {}).get("locator") or {},
    }, collections.Counter()


def git_evidence(spec: dict[str, Any]) -> dict[str, Any]:
    repo = spec["repo"]
    commit = run_git(repo, "rev-parse", f"{spec['commit']}^{{commit}}").strip()
    meta = run_git(repo, "show", "-s", "--format=%H%n%P%n%aI%n%s", commit).splitlines()
    paths = [p for p in run_git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", commit).splitlines() if p]
    return {"repo": repo, "commit": commit, "parents": meta[1].split() if len(meta) > 1 else [],
            "authored_at": meta[2] if len(meta) > 2 else None,
            "subject": meta[3] if len(meta) > 3 else None, "paths": paths,
            "role": spec.get("role")}


def document_evidence(spec: dict[str, Any]) -> dict[str, Any]:
    repo = spec["repo"]
    ref = spec["ref"]
    payload = run_git(repo, "show", ref).encode("utf-8")
    return {"repo": repo, "ref": ref, "bytes": len(payload), "sha256": sha256_bytes(payload),
            "role": spec.get("role")}


def build(catalog_path: pathlib.Path, out_path: pathlib.Path, args: argparse.Namespace) -> dict[str, Any]:
    raw = catalog_path.read_bytes()
    catalog = json.loads(raw)
    validate_catalog(catalog)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts = collections.Counter()
    redactions = collections.Counter()
    with out_path.open("w", encoding="utf-8") as out:
        for ep in catalog["episodes"]:
            if ep["source"]["kind"] == "snajpagent_journal":
                source, hits = extract_journal(ep["source"], args)
            elif ep["source"]["kind"] == "codex_history":
                source, hits = extract_codex_history(ep["source"], args)
            else:
                source, hits = extract_normalized_record(ep["source"])
            redactions.update(hits)
            record = {
                "format": "tuzing-document-work-episode-v1",
                "catalog_sha256": sha256_bytes(raw),
                "id": ep["id"], "title": ep["title"], "family": ep["family"],
                "label": ep["label"], "outcome": ep["outcome"],
                "include_in_training": bool(ep.get("include_in_training")),
                "source": source,
                "git_evidence": [git_evidence(x) for x in ep.get("commits", [])],
                "document_evidence": [document_evidence(x) for x in ep.get("documents", [])],
                "semantic_key": ep["semantic_key"],
                "views": ep.get("views", []),
                "review": ep.get("review", {}),
            }
            out.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            counts[ep["label"]] += 1
            counts[f"family:{ep['family']}"] += 1
            counts["episodes"] += 1
            counts["training"] += bool(ep.get("include_in_training"))
    payload = out_path.read_bytes()
    return {"catalog": str(catalog_path), "catalog_sha256": sha256_bytes(raw),
            "output": str(out_path), "output_sha256": sha256_bytes(payload),
            "output_bytes": len(payload), "counts": dict(sorted(counts.items())),
            "redactions": {k: v for k, v in sorted(redactions.items()) if v}}


def emit_reviewed_views(episodes_path: pathlib.Path, out: pathlib.Path) -> dict[str, Any]:
    """Export explicitly reviewed message views; no generation or paid teacher call."""
    spec = importlib.util.spec_from_file_location("tz_views_eval", pathlib.Path(__file__).with_name("tuzing-doc-eval.py"))
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    episodes = [json.loads(line) for line in episodes_path.read_text().splitlines() if line.strip()]
    rows: dict[str, list[dict[str, Any]]] = {s: [] for s in ("train", "validation", "holdout")}
    cases = {s: [] for s in rows}
    groups: dict[str, str] = {}
    fingerprints: dict[str, str] = {}
    ids: set[str] = set()
    for ep in episodes:
        validate_semantic_key(ep["semantic_key"])
        source = ep["source"]
        group = source.get("session_id") or source.get("source_locator", {}).get("session_id")
        if not group:
            raise ValueError(f"{ep['id']}: source session identity missing")
        if source.get("request_truncated"):
            raise ValueError(f"{ep['id']}: truncated operator request cannot be admitted")
        for view in ep.get("views", []):
            if not isinstance(view, dict):
                continue  # Old named views are leads, not reviewed training rows.
            if view.get("reviewed") is not True or not view.get("review_basis"):
                raise ValueError(f"{ep['id']}: view needs explicit review and basis")
            split = view.get("split")
            if split not in rows:
                raise ValueError("view split must be train, validation or holdout")
            if split == "train" and not ep.get("include_in_training"):
                raise ValueError("source episode is not admitted to training")
            if group in groups and groups[group] != split:
                raise ValueError("source-session leakage across partitions")
            groups[group] = split
            vid = view.get("id")
            if not isinstance(vid, str) or not vid or vid in ids:
                raise ValueError("reviewed view IDs must be unique")
            ids.add(vid)
            if view.get("origin") not in {"source-grounded", "counterfactual", "synthetic"}:
                raise ValueError("view must distinguish source-grounded, counterfactual and synthetic")
            contributions = view.get("contributions", [])
            if "O" not in contributions or set(contributions) - {"O", "G", "H"}:
                raise ValueError("O is core; contributions must be attributed O/G/H")
            packet = view["packet"]
            target = view["target"]
            case = {"id": vid, "tier": view["tier"], "response_contract": "assistant_message",
                    "packet": packet, "expected": view["expected"]}
            evaluator.validate_cases({"format": "tuzing-document-eval-v1", "cases": [case]})
            result = evaluator.score_case(case, target)
            if not result.get("deterministic_pass"):
                raise ValueError(f"{vid}: reference fails its mechanical outcome checks")
            # Reference agreement checks plumbing only, never model competence.
            prompt = evaluator.build_prompt(case)
            fingerprint = sha256_bytes(json.dumps({k: prompt[k] for k in ("messages", "tools")},
                                                  ensure_ascii=False, sort_keys=True).encode())
            if fingerprint in fingerprints:
                raise ValueError("duplicate visible prompt (including cross-split leakage)")
            fingerprints[fingerprint] = split
            provenance = {"episode_id": ep["id"], "source_group": group,
                          "source_sha256": sha256_bytes(json.dumps(source, sort_keys=True, ensure_ascii=False).encode()),
                          "source_locator": {k: source[k] for k in ("kind", "path", "input_seq", "end_seq", "line", "record_sha256") if k in source},
                          "origin": view["origin"], "review_basis": view["review_basis"],
                          "contributions": contributions}
            row = {"format": "tuzing-document-sft-v1", "id": vid, "split": split,
                   "response_contract": "assistant_message", "loss_scope": "last_assistant",
                   "family": view.get("family", ep["family"]), "tier": view["tier"],
                   "messages": packet["messages"] + [target], "tools": packet.get("tools", []),
                   "provenance": provenance}
            # Payloads and reviewer annotations stay separate; no expectations enter the prompt.
            rows[split].append(row)
            case["provenance"] = provenance
            cases[split].append(case)
    if not ids:
        raise ValueError("no explicitly reviewed message views")
    if out.exists():
        raise ValueError("reviewed output directory already exists; preserve previous snapshots")
    out.mkdir(parents=True)
    files = {}
    for split in rows:
        selected = sorted(rows[split], key=lambda row: row["id"])
        selected_cases = sorted(cases[split], key=lambda case: case["id"])
        payloads = {
            f"{split}.jsonl": selected,
            f"{split}-prompts.jsonl": [evaluator.build_prompt(case) for case in selected_cases],
            f"{split}-references.jsonl": [{"id": row["id"], "response": row["messages"][-1]} for row in selected],
        }
        for filename, values in payloads.items():
            data = "".join(json.dumps(v, ensure_ascii=False, sort_keys=True) + "\n" for v in values).encode()
            (out / filename).write_bytes(data)
            files[filename] = {"sha256": sha256_bytes(data), "bytes": len(data)}
        filename = f"{split}-cases.json"
        data = (json.dumps({"format": "tuzing-document-eval-v1", "cases": selected_cases},
                           ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
        (out / filename).write_bytes(data)
        files[filename] = {"sha256": sha256_bytes(data), "bytes": len(data)}
    return {"rows": {k: len(v) for k, v in rows.items()}, "source_groups": groups,
            "families": dict(collections.Counter(row["family"] for split in rows.values() for row in split)),
            "files": files, "out": str(out), "model_quality_measured": False}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default="data/document-work/pilot-catalog.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary")
    ap.add_argument("--reviewed-views-dir", help="emit reviewed native-message SFT/eval views into a new directory")
    ap.add_argument("--request-cap", type=int, default=12000)
    ap.add_argument("--assistant-cap", type=int, default=12000)
    ap.add_argument("--tool-cap", type=int, default=6000)
    ap.add_argument("--tool-result-cap", type=int, default=3000)
    args = ap.parse_args()
    try:
        summary = build(pathlib.Path(args.catalog), pathlib.Path(args.out), args)
        if args.reviewed_views_dir:
            summary["reviewed_views"] = emit_reviewed_views(pathlib.Path(args.out), pathlib.Path(args.reviewed_views_dir))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
    text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.summary:
        pathlib.Path(args.summary).write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()

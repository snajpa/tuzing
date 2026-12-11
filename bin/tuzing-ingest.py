#!/usr/bin/env python3
"""Normalize a person's own work sources into inspectable Tuzing records.

The intermediate is deliberately simple:

  OUT/records.jsonl      one versioned record per source unit
  OUT/blobs/<sha>.txt    deduplicated redacted document/system/patch bodies
  OUT/summary.json       deterministic counts, byte totals, and output hash

Supported sources match the corpus work used to build Tuzing: Codex rollouts and
history, snajpagent journals, OpenAI-style chat JSONL, documentation trees, and
Git history. Extraction is streaming where source formats permit it. Nothing in
this command calls a model or makes a source record trainable by itself.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
from importlib.machinery import SourceFileLoader
from types import SimpleNamespace
from typing import Any, Iterable

TEXT_SUFFIXES = {".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".rst"}


def load_script(path: pathlib.Path, name: str):
    loader = SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


HERE = pathlib.Path(__file__).resolve().parent
CORPUS = load_script(HERE / "tuzing-doc-corpus.py", "tuzing_ingest_corpus")
BUNDLES = load_script(HERE / "tuzing-doc-bundles.py", "tuzing_ingest_bundles")
CODEX = load_script(HERE / "tuzing-extract", "tuzing_ingest_codex")


def canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_id(kind: str, source_path: str, locator: dict[str, Any]) -> str:
    digest = hashlib.sha256(canonical([kind, source_path, locator])).hexdigest()[:24]
    return f"{kind}:{digest}"


def iso_timestamp(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number > 10_000_000_000:
        number /= 1000
    return dt.datetime.fromtimestamp(number, dt.timezone.utc).isoformat()


def relative_label(path: pathlib.Path, root: pathlib.Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def clean(text: Any, cap: int) -> tuple[str, bool, collections.Counter[str]]:
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False, sort_keys=True)
    return CORPUS.bounded(text, cap)


def merge_hits(target: collections.Counter[str], hits: collections.Counter[str]) -> None:
    target.update({key: value for key, value in hits.items() if value})


def sanitize_messages(messages: Any, text_cap: int, tool_cap: int) -> tuple[list[dict[str, Any]], collections.Counter[str], list[str]]:
    out: list[dict[str, Any]] = []
    hits: collections.Counter[str] = collections.Counter()
    truncated: list[str] = []
    if not isinstance(messages, list):
        return out, hits, truncated
    for index, raw in enumerate(messages):
        if not isinstance(raw, dict):
            continue
        role = str(raw.get("role") or "user")
        row: dict[str, Any] = {"role": role}
        if raw.get("name") is not None:
            row["name"] = str(raw["name"])
        cap = tool_cap if role in {"tool", "tool_call", "tool_output"} else text_cap
        content, was_truncated, found = clean(raw.get("content", ""), cap)
        merge_hits(hits, found)
        row["content"] = content
        if was_truncated:
            truncated.append(f"messages[{index}].content")
        for key in ("tool_call_id", "id"):
            if raw.get(key) is not None:
                row[key] = str(raw[key])
        if raw.get("tool_calls") is not None:
            value, was_truncated, found = clean(raw["tool_calls"], tool_cap)
            merge_hits(hits, found)
            try:
                row["tool_calls"] = json.loads(value)
            except json.JSONDecodeError:
                row["tool_calls_text"] = value
            if was_truncated:
                truncated.append(f"messages[{index}].tool_calls")
        out.append(row)
    return out, hits, truncated


class Writer:
    def __init__(self, out_dir: pathlib.Path, force: bool, max_records: int = 0):
        self.out_dir = out_dir
        self.max_records = max_records
        self.records_path = out_dir / "records.jsonl"
        self.summary_path = out_dir / "summary.json"
        self.blobs_dir = out_dir / "blobs"
        if not force and (self.records_path.exists() or self.summary_path.exists()):
            raise ValueError(f"refusing to replace existing output in {out_dir}; pass --force")
        out_dir.mkdir(parents=True, exist_ok=True)
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix="records.", suffix=".tmp", dir=out_dir)
        self.tmp_path = pathlib.Path(name)
        self.fh = os.fdopen(fd, "w", encoding="utf-8")
        self.output_hash = hashlib.sha256()
        self.counts: collections.Counter[str] = collections.Counter()
        self.redactions: collections.Counter[str] = collections.Counter()
        self.truncated_fields = 0
        self.blob_hashes: set[str] = set()
        self.blob_bytes = 0
        self.ids: set[str] = set()

    def at_limit(self) -> bool:
        return bool(self.max_records and sum(self.counts.values()) >= self.max_records)

    def put_blob(self, text: str) -> dict[str, Any]:
        payload = text.encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()
        path = self.blobs_dir / f"{digest}.txt"
        if not path.exists():
            fd, name = tempfile.mkstemp(prefix=digest + ".", dir=self.blobs_dir)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(payload)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(name, path)
            except BaseException:
                try:
                    os.unlink(name)
                except FileNotFoundError:
                    pass
                raise
        elif path.read_bytes() != payload:
            raise ValueError(f"content-addressed blob mismatch: {path}")
        if digest not in self.blob_hashes:
            self.blob_hashes.add(digest)
            self.blob_bytes += len(payload)
        return {"sha256": digest, "bytes": len(payload), "path": f"blobs/{digest}.txt"}

    def write(self, record: dict[str, Any]) -> None:
        if self.at_limit():
            raise ValueError(f"record limit reached: {self.max_records}")
        if record["id"] in self.ids:
            raise ValueError(f"duplicate normalized record id: {record['id']}")
        self.ids.add(record["id"])
        unsigned = dict(record)
        unsigned.pop("record_sha256", None)
        record["record_sha256"] = hashlib.sha256(canonical(unsigned)).hexdigest()
        line = canonical(record) + b"\n"
        self.fh.write(line.decode("utf-8"))
        self.output_hash.update(line)
        self.counts[record["kind"]] += 1
        privacy = record.get("privacy") or {}
        self.redactions.update(privacy.get("redactions") or {})
        self.truncated_fields += len(privacy.get("truncated_fields") or [])

    def finish(self, inputs: dict[str, list[str]], skipped: collections.Counter[str]) -> dict[str, Any]:
        self.fh.flush()
        os.fsync(self.fh.fileno())
        self.fh.close()
        os.replace(self.tmp_path, self.records_path)
        summary = {
            "format": "tuzing-source-ingest-summary-v1",
            "records": sum(self.counts.values()),
            "by_kind": dict(sorted(self.counts.items())),
            "redactions": dict(sorted((k, v) for k, v in self.redactions.items() if v)),
            "truncated_fields": self.truncated_fields,
            "records_bytes": self.records_path.stat().st_size,
            "records_sha256": self.output_hash.hexdigest(),
            "blobs": len(self.blob_hashes),
            "blob_bytes": self.blob_bytes,
            "inputs": inputs,
            "skipped": dict(sorted((k, v) for k, v in skipped.items() if v)),
        }
        text = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        fd, name = tempfile.mkstemp(prefix="summary.", suffix=".tmp", dir=self.out_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(name, self.summary_path)
        except BaseException:
            try:
                os.unlink(name)
            except FileNotFoundError:
                pass
            raise
        return summary

    def abort(self) -> None:
        try:
            self.fh.close()
        finally:
            try:
                self.tmp_path.unlink()
            except FileNotFoundError:
                pass


def base_record(kind: str, source_path: str, locator: dict[str, Any], project: str | None,
                occurred_at: str | None, payload: dict[str, Any], hits: collections.Counter[str],
                truncated: list[str], integrity: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "format": "tuzing-source-record-v1",
        "id": stable_id(kind, source_path, locator),
        "kind": kind,
        "project": project,
        "occurred_at": occurred_at,
        "source": {"path": source_path, "locator": locator, "integrity": integrity or {}},
        "payload": payload,
        "privacy": {
            "redactions": dict(sorted((key, value) for key, value in hits.items() if value)),
            "truncated_fields": truncated,
        },
    }


def walk_files(root: pathlib.Path, predicate) -> Iterable[pathlib.Path]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name != ".git" and not name.startswith(".cache"))
        for name in sorted(filenames):
            path = pathlib.Path(dirpath) / name
            if path.is_symlink() or not predicate(path):
                continue
            yield path


def ingest_codex(root: pathlib.Path, writer: Writer, args: argparse.Namespace,
                 skipped: collections.Counter[str]) -> None:
    parser_args = SimpleNamespace(max_records=args.max_events_per_file,
                                  text_cap=args.text_cap, tool_cap=args.tool_cap)
    paths = walk_files(root, lambda p: p.name.startswith("rollout-") and p.suffix == ".jsonl")
    for index, path in enumerate(paths):
        if writer.at_limit():
            skipped["global_record_cap"] += 1
            return
        if args.max_files and index >= args.max_files:
            skipped["codex_max_files"] += 1
            break
        if args.max_source_bytes and path.stat().st_size > args.max_source_bytes:
            skipped["codex_too_large"] += 1
            continue
        try:
            parsed = CODEX.parse_rollout(str(path), parser_args)
        except (OSError, ValueError, json.JSONDecodeError):
            skipped["codex_parse_error"] += 1
            continue
        if not parsed:
            skipped["codex_no_signal"] += 1
            continue
        messages, hits, truncated = sanitize_messages(parsed.get("messages"), args.text_cap, args.tool_cap)
        system, system_truncated, system_hits = clean(parsed.pop("_system_text", ""), args.system_cap)
        merge_hits(hits, system_hits)
        if system_truncated:
            truncated.append("system")
        system_blob = writer.put_blob(system) if system else None
        source_path = relative_label(path, root)
        locator = {"session_id": parsed.get("id") or path.name}
        cwd = parsed.get("cwd")
        project = args.project or (pathlib.Path(cwd).name if isinstance(cwd, str) and cwd else None)
        payload = {
            "messages": messages,
            "system_blob": system_blob,
            "cwd": cwd,
            "provider": parsed.get("provider"),
            "model": parsed.get("model"),
            "tools": parsed.get("tools") or [],
            "turns_completed": parsed.get("turns_completed", 0),
            "turns_aborted": parsed.get("turns_aborted", 0),
            "source_class": parsed.get("source"),
        }
        writer.write(base_record("codex_rollout", source_path, locator, project,
                                 parsed.get("ts"), payload, hits, truncated,
                                 {"source_sha256": sha256_file(path)}))


def journal_files(root: pathlib.Path) -> Iterable[pathlib.Path]:
    if root.is_file():
        yield root
    else:
        yield from walk_files(root, lambda p: p.name == "events.jsonl")


def ingest_journals(root: pathlib.Path, writer: Writer, args: argparse.Namespace,
                    skipped: collections.Counter[str]) -> None:
    for file_index, path in enumerate(journal_files(root)):
        if writer.at_limit():
            skipped["global_record_cap"] += 1
            return
        if args.max_files and file_index >= args.max_files:
            skipped["journal_max_files"] += 1
            break
        source_path = relative_label(path, root if root.is_dir() else root.parent)
        current: dict[str, Any] | None = None

        def flush() -> None:
            nonlocal current
            if current is None:
                return
            if writer.at_limit():
                skipped["global_record_cap"] += 1
                current = None
                return
            hits: collections.Counter[str] = current["hits"]
            truncated: list[str] = current["truncated"]
            assistant_items = []
            for item_id, parts in current["chunks"].items():
                text = "".join(parts[offset] for offset in sorted(parts))
                text, was_truncated, found = clean(text, args.assistant_cap)
                merge_hits(hits, found)
                if was_truncated:
                    truncated.append(f"assistant_items[{item_id}]")
                assistant_items.append({"item_id": item_id, "text": text,
                                        **current["chunk_meta"].get(item_id, {})})
            tools = []
            for call_id, call in current["calls"].items():
                row = dict(call)
                if call_id in current["results"]:
                    row["result"] = current["results"][call_id]
                tools.append(row)
            first = current["first"]
            data = first.get("data") or {}
            request, request_truncated, found = clean(data.get("text", ""), args.text_cap)
            merge_hits(hits, found)
            if request_truncated:
                truncated.append("request")
            locator = {"session_id": first.get("session_id"), "input_seq": first.get("seq"),
                       "end_seq": current["end_seq"], "event_sha256": first.get("event_sha256")}
            payload = {"request": request, "assistant_items": assistant_items,
                       "tool_actions": tools, "usage": dict(current["usage"])}
            writer.write(base_record(
                "snajpagent_turn", source_path, locator,
                args.project or data.get("project"), iso_timestamp(first.get("time_ms")),
                payload, hits, truncated,
                {"input_event_sha256": first.get("event_sha256")},
            ))
            current = None

        with path.open(encoding="utf-8", errors="replace") as fh:
            for event_index, line in enumerate(fh):
                if args.max_events_per_file and event_index >= args.max_events_per_file:
                    skipped["journal_event_cap"] += 1
                    break
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    skipped["journal_bad_json"] += 1
                    continue
                typ = event.get("type")
                data = event.get("data") or {}
                if typ == "input_received":
                    flush()
                    current = {
                        "first": event, "end_seq": event.get("seq"),
                        "chunks": collections.defaultdict(dict), "chunk_meta": {},
                        "calls": {}, "results": {}, "usage": collections.Counter(),
                        "hits": collections.Counter(), "truncated": [],
                    }
                    continue
                if current is None:
                    continue
                current["end_seq"] = event.get("seq", current["end_seq"])
                if typ == "response_output":
                    item = data.get("item") or {}
                    if item.get("kind") != "assistant" or not isinstance(item.get("text"), str):
                        continue
                    item_id = item.get("local_item_id") or item.get("provider_item_id") or f"seq-{event.get('seq')}"
                    text, was_truncated, found = clean(item["text"], args.assistant_cap)
                    merge_hits(current["hits"], found)
                    if was_truncated:
                        current["truncated"].append(f"response_output[{item_id}]")
                    current["chunks"][item_id][int(data.get("offset") or 0)] = text
                    current["chunk_meta"][item_id] = {"phase": item.get("phase"), "turn_id": data.get("turn_id")}
                elif typ == "response_completed":
                    for key, value in (data.get("usage") or {}).items():
                        if isinstance(value, int):
                            current["usage"][key] += value
                    for item in data.get("items") or []:
                        if item.get("kind") != "tool_call":
                            continue
                        call_id = item.get("call_id") or item.get("provider_call_id")
                        if not call_id:
                            continue
                        text, was_truncated, found = clean(item.get("arguments", ""), args.tool_cap)
                        merge_hits(current["hits"], found)
                        if was_truncated:
                            current["truncated"].append(f"tool_call[{call_id}]")
                        current["calls"][call_id] = {"call_id": call_id, "name": item.get("name"),
                                                     "arguments": text, "turn_id": data.get("turn_id")}
                elif typ == "tool_finished":
                    call_id = data.get("call_id")
                    result = data.get("result") or {}
                    text, was_truncated, found = clean(result.get("model_text", result), args.tool_result_cap)
                    merge_hits(current["hits"], found)
                    if was_truncated:
                        current["truncated"].append(f"tool_result[{call_id}]")
                    current["results"][call_id] = {"call_id": call_id, "status": result.get("status"),
                                                   "exit_code": result.get("exit_code"), "output": text,
                                                   "turn_id": data.get("turn_id")}
        flush()


def ingest_history(path: pathlib.Path, writer: Writer, args: argparse.Namespace,
                   skipped: collections.Counter[str]) -> None:
    file_sha256 = sha256_file(path)
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line_no, line in enumerate(fh, 1):
            if writer.at_limit():
                skipped["global_record_cap"] += 1
                return
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                skipped["history_bad_json"] += 1
                continue
            request, was_truncated, hits = clean(row.get("text", ""), args.text_cap)
            locator = {"line": line_no, "session_id": row.get("session_id"), "ts": row.get("ts"),
                       "source_file_sha256": file_sha256}
            writer.write(base_record(
                "codex_history", path.name, locator, args.project,
                iso_timestamp(row.get("ts")), {"request": request}, hits,
                ["request"] if was_truncated else [],
                {"source_line_sha256": hashlib.sha256(line.encode("utf-8")).hexdigest()},
            ))


def ingest_chat(path: pathlib.Path, writer: Writer, args: argparse.Namespace,
                skipped: collections.Counter[str]) -> None:
    file_sha256 = sha256_file(path)
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line_no, line in enumerate(fh, 1):
            if writer.at_limit():
                skipped["global_record_cap"] += 1
                return
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                skipped["chat_bad_json"] += 1
                continue
            messages, hits, truncated = sanitize_messages(row.get("messages"), args.text_cap, args.tool_cap)
            if not messages:
                skipped["chat_no_messages"] += 1
                continue
            locator = {"line": line_no, "source_id": row.get("id"),
                       "source_file_sha256": file_sha256}
            project = row.get("project") or args.project or path.stem
            writer.write(base_record(
                "openai_chat", path.name, locator, project,
                row.get("timestamp") or row.get("created_at"), {"messages": messages}, hits, truncated,
                {"source_line_sha256": hashlib.sha256(line.encode("utf-8")).hexdigest()},
            ))


def git_root(path: pathlib.Path) -> pathlib.Path | None:
    proc = subprocess.run(["git", "-C", str(path), "rev-parse", "--show-toplevel"],
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return pathlib.Path(proc.stdout.strip()) if proc.returncode == 0 else None


def ingest_documents(root: pathlib.Path, writer: Writer, args: argparse.Namespace,
                     skipped: collections.Counter[str]) -> None:
    repo = git_root(root)
    for index, path in enumerate(walk_files(root, lambda p: p.suffix.lower() in TEXT_SUFFIXES)):
        if writer.at_limit():
            skipped["global_record_cap"] += 1
            return
        if args.max_files and index >= args.max_files:
            skipped["document_max_files"] += 1
            break
        if args.max_source_bytes and path.stat().st_size > args.max_source_bytes:
            skipped["document_source_too_large"] += 1
            continue
        raw = path.read_bytes()
        text, was_truncated, hits = clean(raw.decode("utf-8", errors="replace"), args.document_cap)
        rel = relative_label(path, root)
        blob = writer.put_blob(text)
        payload = {"role": BUNDLES.classify_role(path, root), "content_blob": blob}
        if repo:
            payload["git"] = BUNDLES.git_meta(repo, path)
        writer.write(base_record(
            "document", rel, {"source_sha256": hashlib.sha256(raw).hexdigest()},
            args.project or root.name, None, payload, hits,
            ["content"] if was_truncated else [],
            {"source_sha256": hashlib.sha256(raw).hexdigest(), "source_bytes": len(raw)},
        ))


def git_output(repo: pathlib.Path, *command: str) -> str:
    proc = subprocess.run(["git", "-C", str(repo), *command], text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode:
        raise ValueError(proc.stderr.strip() or "git command failed")
    return proc.stdout


def ingest_git(repo: pathlib.Path, writer: Writer, args: argparse.Namespace,
               skipped: collections.Counter[str]) -> None:
    commits = [line for line in git_output(repo, "rev-list", f"--max-count={args.git_limit}",
                                           args.git_ref).splitlines() if line]
    for commit in commits:
        if writer.at_limit():
            skipped["global_record_cap"] += 1
            return
        meta = git_output(repo, "show", "-s", "--format=%H%x00%P%x00%aI%x00%s%x00%b", commit).split("\0", 4)
        paths = [line for line in git_output(repo, "diff-tree", "--root", "--no-commit-id", "--name-only", "-r", commit).splitlines() if line]
        patch = git_output(repo, "show", "--format=", "--no-ext-diff", "--no-renames", "--unified=3", commit)
        patch, was_truncated, hits = clean(patch, args.patch_cap)
        subject, subject_truncated, subject_hits = clean(meta[3] if len(meta) > 3 else "", args.text_cap)
        body, body_truncated, body_hits = clean(meta[4] if len(meta) > 4 else "", args.text_cap)
        merge_hits(hits, subject_hits)
        merge_hits(hits, body_hits)
        truncated = []
        if was_truncated:
            truncated.append("patch")
        if subject_truncated:
            truncated.append("subject")
        if body_truncated:
            truncated.append("body")
        patch_blob = writer.put_blob(patch) if patch else None
        payload = {"commit": commit, "parents": meta[1].split() if len(meta) > 1 else [],
                   "subject": subject, "body": body, "paths": paths, "patch_blob": patch_blob}
        writer.write(base_record(
            "git_commit", repo.name, {"commit": commit}, args.project or repo.name,
            meta[2] if len(meta) > 2 else None, payload, hits, truncated,
            {"commit": commit},
        ))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--codex-rollouts", action="append", default=[], metavar="DIR")
    ap.add_argument("--codex-history", action="append", default=[], metavar="JSONL")
    ap.add_argument("--snajpagent-journals", action="append", default=[], metavar="PATH")
    ap.add_argument("--chat-jsonl", action="append", default=[], metavar="JSONL")
    ap.add_argument("--documents", action="append", default=[], metavar="DIR")
    ap.add_argument("--git-repo", action="append", default=[], metavar="DIR")
    ap.add_argument("--project", help="fallback/override project label")
    ap.add_argument("--force", action="store_true", help="replace records.jsonl and summary.json")
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--max-records", type=int, default=0)
    ap.add_argument("--max-events-per-file", type=int, default=200000)
    ap.add_argument("--max-source-bytes", type=int, default=25 * 1024 * 1024)
    ap.add_argument("--text-cap", type=int, default=20000)
    ap.add_argument("--system-cap", type=int, default=40000)
    ap.add_argument("--assistant-cap", type=int, default=20000)
    ap.add_argument("--tool-cap", type=int, default=6000)
    ap.add_argument("--tool-result-cap", type=int, default=6000)
    ap.add_argument("--document-cap", type=int, default=40000)
    ap.add_argument("--patch-cap", type=int, default=40000)
    ap.add_argument("--git-ref", default="HEAD")
    ap.add_argument("--git-limit", type=int, default=200)
    args = ap.parse_args()
    inputs = {
        "codex_rollouts": args.codex_rollouts,
        "codex_history": args.codex_history,
        "snajpagent_journals": args.snajpagent_journals,
        "chat_jsonl": args.chat_jsonl,
        "documents": args.documents,
        "git_repo": args.git_repo,
    }
    if not any(inputs.values()):
        ap.error("at least one source option is required")
    writer = Writer(pathlib.Path(args.out), args.force, args.max_records)
    skipped: collections.Counter[str] = collections.Counter()
    try:
        for raw in args.codex_rollouts:
            ingest_codex(pathlib.Path(raw), writer, args, skipped)
        for raw in args.codex_history:
            ingest_history(pathlib.Path(raw), writer, args, skipped)
        for raw in args.snajpagent_journals:
            ingest_journals(pathlib.Path(raw), writer, args, skipped)
        for raw in args.chat_jsonl:
            ingest_chat(pathlib.Path(raw), writer, args, skipped)
        for raw in args.documents:
            ingest_documents(pathlib.Path(raw), writer, args, skipped)
        for raw in args.git_repo:
            ingest_git(pathlib.Path(raw), writer, args, skipped)
        summary = writer.finish(inputs, skipped)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        writer.abort()
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

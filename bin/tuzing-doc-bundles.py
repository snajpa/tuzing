#!/usr/bin/env python3
"""Build role-tagged, project-held-out document bundles for corpus generation."""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import pathlib
import re
import subprocess
from typing import Any

TEXT_SUFFIXES = {".md", ".txt", ".json", ".yaml", ".yml"}
LINK_RX = re.compile(r"\[[^\]]*\]\(([^)]+)\)|`([^`\n]+\.(?:md|txt|json|ya?ml)(?:#[^`\n]*)?)`", re.I)
DATED_RX = re.compile(r"(?:^|[-_/])20\d\d[-_]\d\d[-_]\d\d(?:[-_.]|$)")
ROLE_QUOTAS = {
    "current": 3, "workflow": 2, "reference": 2, "state": 2,
    "history": 1, "proposal": 1, "automation": 1, "other": 1,
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_redactor(script_dir: pathlib.Path):
    path = script_dir / "tuzing-doc-corpus.py"
    spec = importlib.util.spec_from_file_location("tuzing_doc_corpus_redactor", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module.redact


def classify_role(path: pathlib.Path, project_root: pathlib.Path) -> str:
    rel = path.relative_to(project_root).as_posix().lower()
    name = path.name.lower()
    if name == "readme.md":
        return "router"
    if "proposal" in rel or "design" in rel or "roadmap" in rel:
        return "proposal"
    if "workflow" in rel or "runbook" in rel:
        return "workflow"
    if "reference" in rel:
        return "reference"
    if "automation" in rel:
        return "automation"
    if "history" in rel or "archive" in rel or DATED_RX.search(rel):
        return "history"
    if "/state/" in "/" + rel or rel.startswith("state/"):
        if any(token in name for token in ("current", "snapshot", "status", "cursor")):
            return "current"
        if any(token in name for token in ("work-log", "log", "run")):
            return "history"
        return "state"
    if any(token in name for token in ("current", "snapshot", "status", "cursor")):
        return "current"
    return "other"


def bounded(text: str, cap: int) -> tuple[str, bool]:
    if cap <= 0 or len(text) <= cap:
        return text, False
    head = int(cap * 0.7)
    tail = cap - head
    omitted = len(text) - cap
    digest = sha256_bytes(text.encode("utf-8"))
    return (text[:head] + f"\n<<TRUNCATED:{omitted}:sha256={digest}>>\n" + text[-tail:]), True


def resolve_link(raw: str, project_root: pathlib.Path, router: pathlib.Path) -> pathlib.Path | None:
    raw = raw.strip().strip("<>").split("#", 1)[0]
    if not raw or "://" in raw or raw.startswith("#"):
        return None
    candidate = pathlib.Path(raw).expanduser() if raw.startswith("~/") else pathlib.Path(raw)
    if not candidate.is_absolute():
        candidate = router.parent / candidate
    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(project_root.resolve())
    except (FileNotFoundError, ValueError, RuntimeError):
        return None
    if not resolved.is_file() or resolved.suffix.lower() not in TEXT_SUFFIXES:
        return None
    return resolved


def router_links(router: pathlib.Path, project_root: pathlib.Path) -> set[pathlib.Path]:
    if router.is_symlink() or not router.is_file():
        return set()
    text = router.read_text(encoding="utf-8", errors="replace")
    out = set()
    for match in LINK_RX.finditer(text):
        path = resolve_link(match.group(1) or match.group(2), project_root, router)
        if path:
            out.add(path)
    return out


def file_score(path: pathlib.Path, project_root: pathlib.Path, linked: set[pathlib.Path]) -> int:
    role = classify_role(path, project_root)
    name = path.name.lower()
    score = 100 if path in linked else 0
    score += {"router": 100, "current": 90, "workflow": 50, "reference": 30,
              "state": 25, "proposal": 15, "history": 10, "automation": 10,
              "other": 0}[role]
    if name == "current.md":
        score += 25
    elif "current-snapshot" in name:
        score += 20
    elif "snapshot" in name:
        score += 10
    if "work-log" in name:
        score -= 5
    return score


def select_files(project_root: pathlib.Path) -> tuple[list[pathlib.Path], set[pathlib.Path]]:
    router = project_root / "README.md"
    linked = router_links(router, project_root)
    files = [p for p in project_root.rglob("*")
             if p.is_file() and not p.is_symlink() and p.suffix.lower() in TEXT_SUFFIXES]
    files.sort(key=lambda p: (-file_score(p, project_root, linked), p.as_posix()))
    selected: list[pathlib.Path] = []
    if router in files:
        selected.append(router)
    counts: collections.Counter[str] = collections.Counter()
    for path in files:
        if path == router:
            continue
        role = classify_role(path, project_root)
        quota = ROLE_QUOTAS.get(role, 0)
        if path in linked:
            quota = max(quota, 1)
        if counts[role] >= quota:
            continue
        selected.append(path)
        counts[role] += 1
    return selected, linked


def git_meta(repo: pathlib.Path, path: pathlib.Path) -> dict[str, Any]:
    try:
        rel = path.relative_to(repo).as_posix()
    except ValueError:
        return {"repo_relative_path": None, "head_blob": None, "worktree_dirty": None}
    blob = subprocess.run(["git", "-C", str(repo), "rev-parse", f"HEAD:{rel}"],
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", rel],
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return {"repo_relative_path": rel,
            "head_blob": blob.stdout.strip() if blob.returncode == 0 else None,
            "worktree_dirty": bool(status.stdout.strip())}


def read_record(path: pathlib.Path, project_root: pathlib.Path, linked: set[pathlib.Path],
                repo: pathlib.Path, redact: Any, file_cap: int) -> tuple[dict[str, Any], collections.Counter[str]]:
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    redacted, hits = redact(text)
    body, truncated = bounded(redacted, file_cap)
    role = classify_role(path, project_root)
    record = {
        "path": str(path), "project_relative_path": path.relative_to(project_root).as_posix(),
        "role": role, "selection": "router-link" if path in linked else "role-quota",
        "source_sha256": sha256_bytes(raw), "source_bytes": len(raw),
        "content_sha256": sha256_bytes(body.encode("utf-8")),
        "truncated": truncated, "content": body, **git_meta(repo, path),
    }
    return record, hits


def build_bundle(project_root: pathlib.Path, split: str, repo: pathlib.Path, redact: Any,
                 file_cap: int, bundle_cap: int) -> dict[str, Any]:
    selected, linked = select_files(project_root)
    records = []
    redactions: collections.Counter[str] = collections.Counter()
    total_chars = 0
    for path in selected:
        record, hits = read_record(path, project_root, linked, repo, redact, file_cap)
        remaining = bundle_cap - total_chars if bundle_cap else 0
        if bundle_cap and remaining <= 0:
            break
        if bundle_cap and len(record["content"]) > remaining:
            record["content"], record["truncated"] = bounded(record["content"], remaining)
            record["content_sha256"] = sha256_bytes(record["content"].encode("utf-8"))
        records.append(record)
        redactions.update(hits)
        total_chars += len(record["content"])
    roles = collections.Counter(record["role"] for record in records)
    return {
        "format": "tuzing-document-bundle-v1", "project": project_root.name,
        "split": split, "root": str(project_root), "documents": records,
        "document_count": len(records), "content_chars": total_chars,
        "roles": dict(sorted(roles.items())),
        "redactions": {k: v for k, v in sorted(redactions.items()) if v},
        "bundle_sha256": sha256_bytes(json.dumps(records, ensure_ascii=False, sort_keys=True).encode("utf-8")),
    }


def validate_splits(splits: dict[str, Any], projects_root: pathlib.Path) -> dict[str, str]:
    if splits.get("format") != "tuzing-document-project-splits-v1":
        raise ValueError("unsupported split format")
    mapping: dict[str, str] = {}
    for split in ("train", "validation", "holdout"):
        for project in splits.get(split) or []:
            if project in mapping:
                raise ValueError(f"project appears in two splits: {project}")
            if not (projects_root / project).is_dir():
                raise ValueError(f"project does not exist: {project}")
            mapping[project] = split
    for project in (splits.get("exclude") or {}):
        if project in mapping:
            raise ValueError(f"excluded project is in a split: {project}")
        if not (projects_root / project).is_dir():
            raise ValueError(f"excluded project does not exist: {project}")
    existing = {p.name for p in projects_root.iterdir() if p.is_dir()}
    declared = set(mapping) | set(splits.get("exclude") or {})
    missing = existing - declared
    if missing:
        raise ValueError(f"undeclared projects: {sorted(missing)}")
    return mapping


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--projects-root", default=str(pathlib.Path.home() / "ai/docs/projects"))
    ap.add_argument("--repo", default=str(pathlib.Path.home() / "ai"))
    ap.add_argument("--splits", default="data/document-work/project-splits.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--file-cap", type=int, default=16000)
    ap.add_argument("--bundle-cap", type=int, default=60000)
    args = ap.parse_args()

    projects_root = pathlib.Path(args.projects_root).resolve()
    repo = pathlib.Path(args.repo).resolve()
    splits = json.loads(pathlib.Path(args.splits).read_text(encoding="utf-8"))
    mapping = validate_splits(splits, projects_root)
    redact = load_redactor(pathlib.Path(__file__).resolve().parent)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundles = [build_bundle(projects_root / project, split, repo, redact,
                            args.file_cap, args.bundle_cap)
               for project, split in sorted(mapping.items())]
    with (out_dir / "bundles.jsonl").open("w", encoding="utf-8") as fh:
        for bundle in bundles:
            fh.write(json.dumps(bundle, ensure_ascii=False, sort_keys=True) + "\n")
    summary = {
        "format": "tuzing-document-bundle-summary-v1",
        "projects": len(bundles), "documents": sum(x["document_count"] for x in bundles),
        "content_chars": sum(x["content_chars"] for x in bundles),
        "by_split": {split: sum(x["split"] == split for x in bundles)
                     for split in ("train", "validation", "holdout")},
        "dirty_documents": sum(record.get("worktree_dirty") is True
                               for bundle in bundles for record in bundle["documents"]),
        "truncated_documents": sum(record["truncated"]
                                   for bundle in bundles for record in bundle["documents"]),
        "source": str(projects_root), "splits": args.splits,
        "bundles_sha256": sha256_bytes((out_dir / "bundles.jsonl").read_bytes()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compile bounded, role-aware documentation state for a model or human."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
import re
from typing import Any

ROLE_WEIGHT = {
    "router": 8.0, "current": 7.0, "workflow": 4.0, "state": 3.0,
    "reference": 2.5, "automation": 1.5, "other": 0.5,
    "history": -1.0, "proposal": -2.0,
}
STOP = {
    "a", "an", "and", "are", "as", "at", "be", "brief", "by", "do", "docs",
    "document", "documents", "for", "from", "give", "how", "i", "in", "is", "it",
    "me", "of", "on", "only", "please", "project", "read", "the", "this", "to",
    "use", "using", "what", "which", "with", "without", "you",
}
DIRECT_RX = [
    re.compile(r"^(?:hello|hi|hey|hiya|yo|greetings)(?:\s+(?:there|again|friend))?[! :).👋]*$", re.I),
    re.compile(r"^(?:thanks|thank you|cheers|many thanks|appreciate it)(?:[!, :).].*)?$", re.I),
    re.compile(r"^(?:what is\s+)?-?\d+\s*[*x×+/\-]\s*-?\d+\s*\??$", re.I),
]
TOKEN_RX = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/+-]{1,}")


def load_module(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


def direct_request(request: str) -> bool:
    text = " ".join(request.split())
    return any(rx.fullmatch(text) for rx in DIRECT_RX)


def terms(request: str) -> list[str]:
    seen = set()
    result = []
    for token in TOKEN_RX.findall(request.casefold()):
        token = token.strip("._:/+-")
        if len(token) < 2 or token in STOP or token in seen:
            continue
        seen.add(token)
        result.append(token)
    return result


def project_score(project: pathlib.Path, request: str) -> tuple[float, list[str]]:
    query = terms(request)
    slug = project.name.casefold()
    score = 0.0
    reasons = []
    if slug in request.casefold():
        score += 20
        reasons.append("project-name-exact")
    readme = project / "README.md"
    text = readme.read_text(encoding="utf-8", errors="replace")[:10000].casefold() if not readme.is_symlink() and readme.is_file() else ""
    for term in query:
        if term in slug:
            score += 6
            reasons.append(f"project-name:{term}")
        count = text.count(term)
        if count:
            score += min(count, 4) * 0.75
            reasons.append(f"router:{term}")
    return score, reasons


def choose_project(projects_root: pathlib.Path, request: str) -> tuple[pathlib.Path | None, list[dict[str, Any]]]:
    ranked = []
    for project in projects_root.iterdir():
        if project.is_symlink() or not project.is_dir() or project.name.startswith(("_", ".")):
            continue
        score, reasons = project_score(project, request)
        ranked.append({"project": project.name, "score": round(score, 3), "reasons": reasons})
    ranked.sort(key=lambda row: (-row["score"], row["project"]))
    if not ranked or ranked[0]["score"] <= 0:
        return None, ranked[:5]
    if len(ranked) > 1 and ranked[0]["score"] < ranked[1]["score"] + 1.5:
        return None, ranked[:5]
    return projects_root / ranked[0]["project"], ranked[:5]


def rank_documents(documents: list[dict[str, Any]], request: str) -> list[dict[str, Any]]:
    query = terms(request)
    ranked = []
    for doc in documents:
        path = str(doc["path"])
        role = doc.get("role", "other")
        content = str(doc.get("content", ""))
        low_path = path.casefold()
        heading = content[:1800].casefold()
        body = content.casefold()
        score = ROLE_WEIGHT.get(role, 0.0)
        reasons = [f"role:{role}"]
        for term in query:
            if term in low_path:
                score += 5.0
                reasons.append(f"path:{term}")
            if term in heading:
                score += 2.0
                reasons.append(f"heading:{term}")
            count = body.count(term)
            if count:
                score += min(count, 6) * 0.35
                reasons.append(f"body:{term}")
        if role == "current" and any(t in request.casefold() for t in ("current", "status", "now", "next", "continue", "resume")):
            score += 5.0
            reasons.append("current-intent")
        if role == "history" and any(t in request.casefold() for t in ("current", "status", "now", "next", "continue", "resume")):
            score -= 4.0
            reasons.append("history-demotion")
        if role == "proposal" and not any(t in request.casefold() for t in ("proposal", "option", "idea", "plan")):
            score -= 3.0
            reasons.append("unrequested-proposal-demotion")
        ranked.append({**doc, "score": round(score, 3), "ranking_reasons": reasons})
    ranked.sort(key=lambda row: (-row["score"], str(row["path"])))
    return ranked


def excerpt(content: str, query: list[str], cap: int = 6000) -> str:
    intervals = [(0, min(len(content), 1600))]
    low = content.casefold()
    for term in query:
        start = 0
        for _ in range(2):
            pos = low.find(term, start)
            if pos < 0:
                break
            intervals.append((max(0, pos - 650), min(len(content), pos + len(term) + 950)))
            start = pos + len(term)
    intervals.sort()
    merged: list[list[int]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1] + 120:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    chunks = [content[start:end] for start, end in merged]
    text = "\n[... bounded source excerpt ...]\n".join(chunks)
    if len(text) <= cap:
        return text
    marker = f"\n<<COMPILED-TRUNCATION: {len(text) - cap} chars omitted>>\n"
    head = max(1, (cap - len(marker)) * 2 // 3)
    tail = max(1, cap - len(marker) - head)
    return text[:head] + marker + text[-tail:]


def live_documents(project: pathlib.Path, helper: Any, max_file_chars: int) -> list[dict[str, Any]]:
    selected, linked = helper.select_files(project)
    redact = helper.load_redactor(pathlib.Path(helper.__file__).parent)
    repo = project
    while repo.parent != repo and not (repo / ".git").exists():
        repo = repo.parent
    docs = []
    for path in selected:
        rec, _ = helper.read_record(path, project, linked, repo, redact, max_file_chars)
        docs.append({"path": rec["path"], "project_relative_path": rec["project_relative_path"],
                     "role": rec["role"], "source_sha256": rec["source_sha256"],
                     "git_blob": rec.get("head_blob"), "worktree_dirty": rec["worktree_dirty"],
                     "content": rec["content"]})
    return docs


def compile_state(project: str, documents: list[dict[str, Any]], request: str,
                  max_records: int = 5, excerpt_chars: int = 6000) -> dict[str, Any]:
    ranked = rank_documents(documents, request)
    chosen = ranked[:max_records]
    if ranked:
        router = next((d for d in ranked if d.get("role") == "router"), None)
        if router and all(d["path"] != router["path"] for d in chosen):
            chosen[-1:] = [router]
            chosen.sort(key=lambda row: (-row["score"], str(row["path"])))
    chosen_paths = {d["path"] for d in chosen}
    query = terms(request)
    records = [{"path": d["path"], "project_relative_path": d.get("project_relative_path"),
                "role": d.get("role"), "score": d["score"], "ranking_reasons": d["ranking_reasons"],
                "source_sha256": d.get("source_sha256"), "git_blob": d.get("git_blob"),
                "worktree_dirty": bool(d.get("worktree_dirty")),
                "excerpt": excerpt(str(d.get("content", "")), query, excerpt_chars)}
               for d in chosen]
    return {"format": "tuzing-document-state-compile-v1", "mode": "document_work",
            "project": project, "request": request, "query_terms": query,
            "records": records, "read_order": [d["path"] for d in chosen],
            "omitted_records": [d["path"] for d in ranked if d["path"] not in chosen_paths],
            "estimated_context_tokens": math.ceil(sum(len(d["excerpt"]) for d in records) / 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("request")
    ap.add_argument("--project")
    ap.add_argument("--projects-root", default=str(pathlib.Path.home() / "ai/docs/projects"))
    ap.add_argument("--max-records", type=int, default=5)
    ap.add_argument("--max-file-chars", type=int, default=24000)
    ap.add_argument("--excerpt-chars", type=int, default=6000)
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.max_records < 1 or args.excerpt_chars < 1 or args.max_file_chars < 1:
        ap.error("record and character limits must be positive")
    if direct_request(args.request):
        result = {"format": "tuzing-document-state-compile-v1", "mode": "direct",
                  "project": None, "request": args.request, "reason": "clear ordinary/no-work request",
                  "records": [], "read_order": [], "estimated_context_tokens": 0}
    else:
        root = pathlib.Path(args.projects_root).expanduser().resolve()
        if not root.is_dir():
            ap.error(f"projects directory not found: {root}")
        candidates = []
        if args.project:
            project = root / args.project
            if project.parent != root or project.is_symlink() or not project.is_dir():
                ap.error("--project must name a project directory directly under --projects-root")
        else:
            project, candidates = choose_project(root, args.request)
            if project is None:
                result = {"format": "tuzing-document-state-compile-v1", "mode": "clarify",
                          "project": None, "request": args.request,
                          "reason": "project routing is ambiguous or unsupported", "project_candidates": candidates,
                          "records": [], "read_order": [], "estimated_context_tokens": 0}
                text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
                pathlib.Path(args.out).write_text(text) if args.out else print(text, end="")
                return
        helper = load_module(pathlib.Path(__file__).with_name("tuzing-doc-bundles.py"), "tuzing_doc_bundles_compile")
        docs = live_documents(project, helper, args.max_file_chars)
        result = compile_state(project.name, docs, args.request, args.max_records, args.excerpt_chars)
        result["project_candidates"] = candidates
    text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.out:
        pathlib.Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()

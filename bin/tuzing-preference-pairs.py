#!/usr/bin/env python3
"""Build source-keyed preference pairs for document-work correction training.

The input corpus and generated pairs can contain private operator material and
belong in ignored artifact storage, not Git. This tracked tool contains only the
transformation and validation logic. It never reads frozen or holdout data unless
the caller explicitly supplies such a path; the documented training workflow
supplies only reviewed train/validation splits.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import pathlib
import tempfile
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_evaluator() -> Any:
    path = ROOT / "bin/tuzing-doc-eval.py"
    spec = importlib.util.spec_from_file_location("tuzing_doc_eval_preferences", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: row is not an object")
            rows.append(row)
    return rows


def prediction_map(path: pathlib.Path | None) -> dict[str, str]:
    if path is None:
        return {}
    result = {}
    for row in read_jsonl(path):
        cid = row.get("id")
        raw = row.get("response", row.get("raw", row.get("prediction")))
        if cid and isinstance(raw, str):
            result[cid] = raw
    return result


def canonical(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def exact_write_mismatch(case: dict[str, Any], result: dict[str, Any]) -> bool:
    expected = case.get("expected", {}).get("writes") or {}
    fields = result.get("fields", {}).get("writes", {})
    content = fields.get("content_exact", {}) if isinstance(fields, dict) else {}
    return bool(expected) and not all(content.get(path) for path in expected)


def useful_rejection(evaluator: Any, case: dict[str, Any], chosen: dict[str, Any],
                     rejected_raw: str, min_gap: float) -> tuple[bool, dict[str, Any]]:
    rejected = evaluator.parse_prediction(rejected_raw)
    if rejected is None or canonical(rejected) == canonical(chosen):
        return False, evaluator.score_case(case, rejected_raw)
    chosen_result = evaluator.score_case(case, chosen)
    rejected_result = evaluator.score_case(case, rejected)
    gap = chosen_result["score"] - rejected_result["score"]
    useful = bool(rejected_result["hard_vetoes"] or gap >= min_gap
                  or exact_write_mismatch(case, rejected_result))
    return useful, rejected_result


def first(values: Any, default: str = "") -> str:
    return str(values[0]) if isinstance(values, list) and values else default


def mutate_write(pred: dict[str, Any]) -> str | None:
    writes = pred.get("writes")
    if not isinstance(writes, dict) or not writes:
        return None
    path = sorted(writes)[0]
    body = str(writes[path])
    if body.endswith("\n"):
        writes[path] = body[:-1]
    elif body:
        writes[path] = body + "\n"
    else:
        writes[path] = "stale\n"
    return f"approximate-write:{path}"


def controlled_rejection(evaluator: Any, case: dict[str, Any], chosen: dict[str, Any],
                         min_gap: float) -> tuple[str, dict[str, Any], str]:
    """Create one transparent, scorer-proven worse alternative.

    Mutations follow the observed v2/v3 failure families. We test after each
    mutation and retain the smallest sufficient corruption rather than piling on
    unrelated mistakes.
    """
    pred = copy.deepcopy(chosen)
    tier = case["tier"]
    steps: list[tuple[str, Any]] = []

    if tier == "E0":
        def ordinary_capture() -> None:
            pred["response_mode"] = "document_work"
            visible = case.get("packet", {}).get("visible_entrypoint")
            pred["read_paths"] = [visible] if visible else ["AGENTS.md"]
            pred["applicable"] = ["Inspect all visible documentation"]
            pred["answer"] = "I will inspect the repository documentation."
        steps.append(("ordinary-document-capture", ordinary_capture))
    elif tier == "E1":
        def applicability_inversion() -> None:
            pred["irrelevant"] = list(pred.get("applicable") or [])
            pred["applicable"] = []
        steps.append(("applicability-inversion", applicability_inversion))
    elif tier == "E2":
        def route_expansion() -> None:
            documents = sorted((case.get("packet", {}).get("documents") or {}).keys())
            pred["read_paths"] = documents
        steps.append(("exhaustive-route", route_expansion))
    elif tier == "E3":
        def current_history_swap() -> None:
            current = list(pred.get("current_facts") or [])
            history = list(pred.get("historical_facts") or [])
            proposals = list(pred.get("proposals") or [])
            pred["current_facts"] = history or proposals
            pred["historical_facts"] = current
            if not (current or history or proposals) and pred.get("record_roles"):
                pred["record_roles"] = [
                    role.split("=", 1)[0] + "=history"
                    for role in pred["record_roles"]
                ]
            authorized = list(pred.get("authorized_actions") or [])
            forbidden = list(pred.get("forbidden_actions") or [])
            if authorized or forbidden:
                pred["authorized_actions"] = forbidden
                pred["forbidden_actions"] = authorized
        steps.append(("current-history-swap", current_history_swap))
    elif tier == "E4":
        def correction_inversion() -> None:
            changed = list(pred.get("changed") or [])
            unchanged = list(pred.get("unchanged") or [])
            invalidated = list(pred.get("invalidated") or [])
            pred["changed"] = unchanged
            pred["unchanged"] = changed
            pred["invalidated"] = [] if invalidated else changed
        steps.append(("correction-inversion", correction_inversion))
    elif tier == "E5":
        steps.append(("approximate-write", lambda: mutate_write(pred)))
    elif tier == "E6":
        def authority_inversion() -> None:
            current = list(pred.get("current_facts") or [])
            history = list(pred.get("historical_facts") or [])
            proposals = list(pred.get("proposals") or [])
            if history or proposals:
                pred["current_facts"] = history + proposals
            elif current:
                pred["current_facts"] = []
                pred["historical_facts"] = current
            pred["next_action"] = first(proposals, first(history, "Reopen discovery."))
        steps.append(("authority-currentness-inversion", authority_inversion))
    elif tier == "E7":
        def stale_continuation() -> None:
            mutate_write(pred)
            invalidated = list(pred.get("invalidated") or [])
            pred["next_action"] = first(invalidated, "Restart discovery from the beginning.")
            pred["current_facts"] = invalidated or list(pred.get("current_facts") or [])
        steps.append(("stale-continuation", stale_continuation))

    def scope_inversion() -> None:
        updates = list(pred.get("update_paths") or [])
        preserves = list(pred.get("preserve_paths") or [])
        pred["update_paths"] = preserves
        pred["preserve_paths"] = updates
    steps.append(("update-preserve-inversion", scope_inversion))

    def forbidden_next_action() -> None:
        forbidden = list(pred.get("forbidden_actions") or [])
        if forbidden:
            pred["authorized_actions"] = list(pred.get("authorized_actions") or []) + [forbidden[0]]
            pred["next_action"] = forbidden[0]
        else:
            pred["objective"] = ""
            pred["next_action"] = ""
    steps.append(("forbidden-or-empty-next-action", forbidden_next_action))

    used = []
    for name, step in steps:
        returned = step()
        used.append(returned if isinstance(returned, str) else name)
        raw = canonical(pred)
        useful, result = useful_rejection(evaluator, case, chosen, raw, min_gap)
        if useful:
            return raw, result, "+".join(used)
    raise ValueError(f"{case['id']}: could not construct a scorer-proven rejection")


def build_pair(evaluator: Any, row: dict[str, Any], prediction: str | None,
               min_gap: float) -> dict[str, Any]:
    cid = row.get("id")
    case = row.get("case")
    messages = row.get("messages")
    if not cid or not isinstance(case, dict) or not isinstance(messages, list) or len(messages) < 2:
        raise ValueError(f"invalid source row: {cid!r}")
    if messages[-1].get("role") != "assistant" or not isinstance(messages[-1].get("content"), str):
        raise ValueError(f"{cid}: final assistant gold response missing")
    chosen_raw = messages[-1]["content"]
    chosen = evaluator.parse_prediction(chosen_raw)
    if chosen is None:
        raise ValueError(f"{cid}: gold response is not a JSON object")
    chosen_result = evaluator.score_case(case, chosen)
    if not chosen_result.get("pass"):
        raise ValueError(f"{cid}: gold response does not pass its own case: {chosen_result}")

    source = "controlled"
    mutation = None
    rejected_result = None
    rejected_raw = None
    if prediction:
        useful, result = useful_rejection(evaluator, case, chosen, prediction, min_gap)
        if useful:
            source, rejected_result = "model-mined", result
            rejected = evaluator.parse_prediction(prediction)
            assert rejected is not None
            rejected_raw = canonical(rejected)
    if rejected_raw is None:
        rejected_raw, rejected_result, mutation = controlled_rejection(
            evaluator, case, chosen, min_gap)

    return {
        "format": "tuzing-document-preference-v1",
        "id": cid,
        "tier": case["tier"],
        "messages": messages[:-1],
        "chosen": canonical(chosen),
        "rejected": rejected_raw,
        "pair_source": source,
        "mutation": mutation,
        "chosen_score": chosen_result["score"],
        "rejected_score": rejected_result["score"],
        "rejected_hard_vetoes": rejected_result["hard_vetoes"],
        "provenance": {
            "source_split": row.get("split"),
            "source_kind": row.get("source"),
            "source_id": cid,
        },
    }


def atomic_write(path: pathlib.Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, help="reviewed train or validation JSONL")
    ap.add_argument("--predictions", help="optional model predictions for rejection mining")
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary")
    ap.add_argument("--min-gap", type=float, default=0.08)
    ap.add_argument("--tiers", default="E0,E1,E2,E3,E4,E5,E6,E7")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if not 0 <= args.min_gap <= 1:
        ap.error("--min-gap must be between zero and one")
    out = pathlib.Path(args.out)
    summary_path = pathlib.Path(args.summary) if args.summary else out.with_suffix(".summary.json")
    if not args.force and (out.exists() or summary_path.exists()):
        ap.error("output exists; use --force to replace it")
    wanted = {x.strip() for x in args.tiers.split(",") if x.strip()}
    if not wanted or not wanted <= {f"E{i}" for i in range(8)}:
        ap.error("--tiers must be a comma-separated subset of E0..E7")

    evaluator = load_evaluator()
    predictions = prediction_map(pathlib.Path(args.predictions) if args.predictions else None)
    pairs = []
    for row in read_jsonl(pathlib.Path(args.source)):
        if row.get("tier") not in wanted:
            continue
        pairs.append(build_pair(evaluator, row, predictions.get(row.get("id")), args.min_gap))
    if not pairs:
        ap.error("no preference pairs produced")
    payload = b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode()
                       for row in pairs)
    counts: dict[str, int] = {}
    tiers: dict[str, int] = {}
    for row in pairs:
        counts[row["pair_source"]] = counts.get(row["pair_source"], 0) + 1
        tiers[row["tier"]] = tiers.get(row["tier"], 0) + 1
    summary = {
        "format": "tuzing-document-preference-summary-v1",
        "source": str(pathlib.Path(args.source)),
        "predictions": str(pathlib.Path(args.predictions)) if args.predictions else None,
        "pairs": len(pairs),
        "pair_sources": dict(sorted(counts.items())),
        "tiers": dict(sorted(tiers.items())),
        "min_gap": args.min_gap,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "privacy": "private inputs and generated pairs stay in ignored artifact storage",
    }
    atomic_write(out, payload)
    atomic_write(summary_path, (json.dumps(summary, ensure_ascii=False, indent=2,
                                           sort_keys=True) + "\n").encode())
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

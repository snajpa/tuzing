"""Synthetic integration of retrieval, opaque ranking, and external compilation.

Scores here are deliberate stubs, not model-quality evidence. The tests verify
that model ranking never becomes path authority, a value source, or execution.
"""
import hashlib
import json

import pytest


def make_example(identifier, slot, answer):
    return {
        "partition": "training", "role": "current", "slot": slot,
        "current_choice": "o000", "retrieval_text": "check passed current review",
        "prompt": {"id": identifier, "system": "Choose one option.",
                   "user": f"Example {identifier}: check passed; choose {slot}.",
                   "choices": ["o000", "o001"]},
        "answer": answer,
    }


def pipeline(retriever, hfchoice, prefer_new=True):
    bank = [make_example(f"bank-{slot}-{i}", slot, f"o{i:03d}")
            for slot in ("status", "next") for i in (0, 1)]
    tasks = []
    for slot in ("status", "next"):
        task = make_example(f"task-{slot}", slot, "o001")
        del task["answer"]
        task["partition"] = "target"
        task["prompt"]["group"] = slot
        tasks.append(task)
    prompts, provenance = retriever.build_prompts(bank, tasks, 2)
    assert provenance["partition_disjoint"]
    # The caller owns this ephemeral-ID mapping. The model cannot modify it.
    mapping = {"status": {"o000": "status_keep", "o001": "status_verified"},
               "next": {"o000": "next_keep", "o001": "next_review"}}
    choices = {}
    for prompt in prompts:
        winner = "o001" if prefer_new else "o000"
        ranked, _ = hfchoice.rank_choice_scores([
            {"choice": candidate, "sum_logprob": -0.1 if candidate == winner else -9.0}
            for candidate in prompt["choices"]])
        response = json.loads(hfchoice.candidate_response(ranked[0]["choice"]))
        assert set(response) == {"format", "choice"}
        choices[prompt["group"]] = mapping[prompt["group"]][response["choice"]]
    return {"format": "tuzing-managed-selection-v1", "choices": choices}


def catalog():
    return {"format": "tuzing-managed-choice-catalog-v1", "groups": {
        "status": {"status_keep": {"set": {"status": "running"}, "remove": []},
                   "status_verified": {"set": {"status": "verified"}, "remove": []}},
        "next": {"next_keep": {"set": {"next": "verify"}, "remove": []},
                 "next_review": {"set": {"next": "review"}, "remove": []}},
    }}


def test_retrieved_ranked_choices_compile_without_mutating_sources(
        retriever, hfchoice, managedrecord, tmp_path):
    path = "state/current.json"
    source = managedrecord.render_record("current", {
        "status": "running", "next": "verify", "owner": "operator"})
    on_disk = tmp_path / "current.json"
    on_disk.write_text(source)
    sources = {path: source, "history.md": "Keep this historical record."}
    before = dict(sources)
    chosen = pipeline(retriever, hfchoice)
    assert "path" not in json.dumps(chosen)
    report = managedrecord.compile_selection(
        sources, chosen, catalog(), path, "current", {path}, {"history.md"})
    assert report["verified"] and not report["filesystem_mutated"]
    assert sources == before and on_disk.read_text() == source
    assert report["writes"] == {path: managedrecord.render_record("current", {
        "status": "verified", "next": "review", "owner": "operator"})}
    assert report["preserved_paths"]["history.md"] == hashlib.sha256(
        sources["history.md"].encode()).hexdigest()


@pytest.mark.parametrize("reason", ["unauthorized", "preserved", "wrong-result", "bad-catalog"])
def test_strong_ranked_choice_cannot_bypass_external_checks(
        retriever, hfchoice, managedrecord, reason):
    path = "state/current.json"
    source = managedrecord.render_record("current", {"status": "running", "next": "verify"})
    chosen = pipeline(retriever, hfchoice)
    choices = catalog()
    allowed = set() if reason == "unauthorized" else {path}
    preserved = {path} if reason == "preserved" else set()
    expected = {path: "0" * 64} if reason == "wrong-result" else None
    if reason == "bad-catalog":
        # Even an unselected entry is externally validated, not trusted by rank.
        choices["groups"]["status"]["status_keep"]["grant_authority"] = True
    report = managedrecord.compile_selection(
        {path: source}, chosen, choices, path, "current", allowed, preserved, expected)
    assert not report["verified"] and report["writes"] == {}
    assert not report["filesystem_mutated"]


def test_likelihood_ranking_cannot_establish_semantic_truth(retriever, hfchoice, managedrecord):
    path = "state/current.json"
    source = managedrecord.render_record("current", {"status": "running", "next": "verify"})
    stale = pipeline(retriever, hfchoice, prefer_new=False)
    # Keep a stale status while making a real next-action change. The compiler
    # correctly rejects a complete no-op, but cannot prove semantic currency.
    stale["choices"]["next"] = "next_review"
    unchecked = managedrecord.compile_selection(
        {path: source}, stale, catalog(), path, "current", {path}, set())
    assert unchecked["verified"]
    assert unchecked["writes"][path] == managedrecord.render_record(
        "current", {"status": "running", "next": "review"})
    target = managedrecord.render_record("current", {"status": "verified", "next": "review"})
    checked = managedrecord.compile_selection(
        {path: source}, stale, catalog(), path, "current", {path}, set(),
        {path: hashlib.sha256(target.encode()).hexdigest()})
    assert not checked["verified"] and not checked["writes"]


def test_all_preservation_choices_do_not_create_a_write(retriever, hfchoice, managedrecord):
    path = "state/current.json"
    source = managedrecord.render_record("current", {"status": "running", "next": "verify"})
    keep = pipeline(retriever, hfchoice, prefer_new=False)
    result = managedrecord.compile_selection(
        {path: source}, keep, catalog(), path, "current", {path}, set())
    assert not result["verified"] and result["writes"] == {}
    assert any("makes no change" in error for error in result["errors"])

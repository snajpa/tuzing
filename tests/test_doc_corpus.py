"""Focused invariants for the document-work corpus builder."""
import argparse
import json

import pytest


def args():
    return argparse.Namespace(
        request_cap=12000,
        assistant_cap=12000,
        tool_cap=6000,
        tool_result_cap=3000,
    )


def test_redact_covers_url_userinfo_private_network_and_tokens(doccorpus):
    text = (
        "https://alice:correct-horse@example.test/x "
        "172.16.4.9 sk-abcdefghijklmnopqrstuvwxyz123456 "
        "password=super-secret-value"
    )
    clean, hits = doccorpus.redact(text)
    assert "alice" not in clean and "correct-horse" not in clean
    assert "172.16.4.9" not in clean
    assert "sk-abcdefghijklmnopqrstuvwxyz123456" not in clean
    assert "super-secret-value" not in clean
    assert "REDACTED-URL-USERINFO" in clean
    assert hits["url-userinfo"] == 1
    assert hits["private-ip"] == 1
    assert hits["openai-key"] == 1
    assert hits["secret-assignment"] == 1
    assert not doccorpus.URL_USERINFO.search(clean)


def test_catalog_rejects_duplicate_ids(doccorpus):
    episode = {
        "id": "same",
        "label": "gold",
        "outcome": "verified",
        "source": {"kind": "codex_history"},
        "semantic_key": {"objective": "do it"},
        "views": ["document_map"],
    }
    catalog = {"format": "tuzing-document-work-catalog-v1", "episodes": [episode, episode]}
    with pytest.raises(ValueError, match="duplicate episode id"):
        doccorpus.validate_catalog(catalog)


def test_extract_journal_verifies_event_hash_and_collects_turn(tmp_path, doccorpus):
    journal = tmp_path / "events.jsonl"
    events = [
        {"seq": 10, "type": "input_received", "session_id": "s1", "time_ms": 1000,
         "event_sha256": "event-10", "data": {"text": "fix the current note"}},
        {"seq": 11, "type": "response_output", "data": {"turn_id": "t1", "offset": 0,
         "item": {"kind": "assistant", "<redacted:secret>_item_id": "a1",
                  "phase": "commentary", "text": "I will inspect it."}}},
        {"seq": 12, "type": "response_completed", "data": {"turn_id": "t1",
         "usage": {"input_tokens": 4, "output_tokens": 3}, "items": [
             {"kind": "tool_call", "call_id": "c1", "name": "read_file",
              "arguments": {"path": "/work/current.md"}}]}},
        {"seq": 13, "type": "tool_finished", "data": {"turn_id": "t1", "call_id": "c1",
         "result": {"status": "succeeded", "exit_code": 0, "model_text": "current state"}}},
    ]
    journal.write_text("".join(json.dumps(e) + "\n" for e in events))
    source = {"path": str(journal), "input_seq": 10, "end_seq": 13,
              "event_sha256": "event-10"}
    out, hits = doccorpus.extract_journal(source, args())
    assert out["request"] == "fix the current note"
    assert out["assistant_items"][0]["text"] == "I will inspect it."
    assert out["tool_actions"][0]["name"] == "read_file"
    assert out["tool_actions"][0]["result"]["output"] == "current state"
    assert out["usage"] == {"input_tokens": 4, "output_tokens": 3}
    assert not any(hits.values())

    source["event_sha256"] = "wrong"
    with pytest.raises(ValueError, match="event hash mismatch"):
        doccorpus.extract_journal(source, args())


def test_extract_codex_history_verifies_line_session_and_timestamp(tmp_path, doccorpus):
    history = tmp_path / "history.jsonl"
    history.write_text(
        json.dumps({"session_id": "old", "ts": 1, "text": "ignore"}) + "\n" +
        json.dumps({"session_id": "wanted", "ts": 2, "text": "proposal only"}) + "\n"
    )
    source = {"path": str(history), "line": 2, "session_id": "wanted", "ts": 2}
    out, _ = doccorpus.extract_codex_history(source, args())
    assert out["request"] == "proposal only"
    source["session_id"] = "wrong"
    with pytest.raises(ValueError, match="session mismatch"):
        doccorpus.extract_codex_history(source, args())


def test_truncation_records_digest_after_redaction(doccorpus):
    out, truncated, _ = doccorpus.bounded("A" * 20, 8)
    assert truncated
    assert out.startswith("A" * 8)
    assert "TRUNCATED:12:sha256=" in out

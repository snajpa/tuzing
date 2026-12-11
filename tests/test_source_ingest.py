import argparse
import json
import pathlib
import subprocess

from conftest import REPO


def read_jsonl(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if line]


def test_ingest_normalizes_used_source_families_and_redacts(tmp_path):
    codex = tmp_path / "codex"
    codex.mkdir()
    rollout = codex / "rollout-demo.jsonl"
    rollout.write_text("".join(json.dumps(row) + "\n" for row in [
        {"type": "session_meta", "payload": {"id": "cx-1", "timestamp": "2026-09-21T10:00:00Z",
          "cwd": "/work/alpha", "base_instructions": "token sk-abcdefghijklmnopqrstuvwxyz123456"}},
        {"type": "response_item", "payload": {"type": "message", "role": "user",
          "content": [{"type": "input_text", "text": "summarize current state"}]}},
        {"type": "response_item", "payload": {"type": "message", "role": "assistant",
          "content": [{"type": "output_text", "text": "I will inspect it"}]}},
        {"type": "event_msg", "payload": {"type": "task_complete"}},
    ]), encoding="utf-8")

    history = tmp_path / "history.jsonl"
    history.write_text(json.dumps({"session_id": "h1", "ts": 1790000000,
                                   "text": "password=correct-horse-battery"}) + "\n")

    journals = tmp_path / "journals" / "s1"
    journals.mkdir(parents=True)
    (journals / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in [
        {"seq": 1, "type": "input_received", "session_id": "s1", "time_ms": 1790000000000,
         "event_sha256": "event-one", "data": {"text": "continue alpha"}},
        {"seq": 2, "type": "response_output", "data": {"turn_id": "t1", "offset": 0,
         "item": {"kind": "assistant", "local_item_id": "a1", "text": "reading 172.16.4.9"}}},
        {"seq": 3, "type": "response_completed", "data": {"turn_id": "t1",
         "usage": {"input_tokens": 2, "output_tokens": 3}, "items": []}},
    ]), encoding="utf-8")

    chats = tmp_path / "chats.jsonl"
    chats.write_text(json.dumps({"id": "chat-1", "project": "alpha", "messages": [
        {"role": "user", "content": "what is current?"},
        {"role": "assistant", "content": "read the current record"},
    ]}) + "\n", encoding="utf-8")

    docs = tmp_path / "alpha-docs"
    (docs / "state").mkdir(parents=True)
    (docs / "README.md").write_text("# Alpha\n\nCurrent: `state/current.md`.\n", encoding="utf-8")
    (docs / "state/current.md").write_text("# Current\n\nReady for review.\n", encoding="utf-8")

    out = tmp_path / "normalized"
    command = [
        str(REPO / "bin/tuzing"), "ingest", "--out", str(out),
        "--codex-rollouts", str(codex), "--codex-history", str(history),
        "--snajpagent-journals", str(journals.parent), "--chat-jsonl", str(chats),
        "--documents", str(docs),
    ]
    subprocess.run(command, cwd=REPO, check=True, capture_output=True, text=True)
    records = read_jsonl(out / "records.jsonl")
    kinds = {row["kind"] for row in records}
    assert kinds == {"codex_rollout", "codex_history", "snajpagent_turn", "openai_chat", "document"}
    assert all(row["format"] == "tuzing-source-record-v1" for row in records)
    assert all(len(row["record_sha256"]) == 64 for row in records)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["records"] == 6
    assert summary["blobs"] == 3  # one system and two documents
    assert summary["redactions"]["openai-key"] == 1
    assert summary["redactions"]["private-ip"] == 1
    combined = (out / "records.jsonl").read_text() + "".join(
        path.read_text() for path in (out / "blobs").iterdir())
    assert "correct-horse-battery" not in combined
    assert "172.16.4.9" not in combined
    assert "sk-abcdefghijklmnopqrstuvwxyz123456" not in combined

    before = (out / "records.jsonl").read_bytes()
    subprocess.run(command + ["--force"], cwd=REPO, check=True, capture_output=True, text=True)
    assert (out / "records.jsonl").read_bytes() == before

    (docs / "oversized.md").write_text("x" * 128, encoding="utf-8")
    bounded = tmp_path / "bounded-docs"
    subprocess.run([
        str(REPO / "bin/tuzing"), "ingest", "--documents", str(docs),
        "--out", str(bounded), "--max-source-bytes", "64",
    ], cwd=REPO, check=True, capture_output=True, text=True)
    assert len(read_jsonl(bounded / "records.jsonl")) == 2
    bounded_summary = json.loads((bounded / "summary.json").read_text())
    assert bounded_summary["skipped"]["document_source_too_large"] == 1


def test_normalized_record_is_a_supported_episode_source(tmp_path, doccorpus):
    records = tmp_path / "records.jsonl"
    unsigned = {
        "format": "tuzing-source-record-v1", "id": "openai_chat:abc", "kind": "openai_chat",
        "project": "alpha", "occurred_at": "2026-09-21T10:00:00Z",
        "source": {"path": "chat.jsonl", "locator": {"line": 1}, "integrity": {}},
        "payload": {"messages": [{"role": "user", "content": "status"}]},
        "privacy": {"redactions": {}, "truncated_fields": []},
    }
    import hashlib
    canonical = json.dumps(unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    unsigned["record_sha256"] = hashlib.sha256(canonical).hexdigest()
    records.write_text(json.dumps(unsigned) + "\n", encoding="utf-8")
    source, hits = doccorpus.extract_normalized_record({
        "path": str(records), "id": unsigned["id"], "record_sha256": unsigned["record_sha256"],
    })
    assert source["source_kind"] == "openai_chat"
    assert source["payload"]["messages"][0]["content"] == "status"
    assert not hits

    try:
        doccorpus.extract_normalized_record({
            "path": str(records), "id": unsigned["id"], "record_sha256": "wrong",
        })
    except ValueError as exc:
        assert "hash mismatch" in str(exc)
    else:
        raise AssertionError("hash mismatch was accepted")


def test_git_ingest_captures_commit_paths_patch_and_redaction(tmp_path):
    repo = tmp_path / "owned-repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "owner@example.test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Owner"], cwd=repo, check=True)
    (repo / "state.md").write_text("# State\n\npassword=do-not-retain-this\n", encoding="utf-8")
    subprocess.run(["git", "add", "state.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "record current state"], cwd=repo, check=True)

    out = tmp_path / "git-normalized"
    subprocess.run([
        str(REPO / "bin/tuzing"), "ingest", "--git-repo", str(repo),
        "--out", str(out), "--git-limit", "1",
    ], cwd=REPO, check=True, capture_output=True, text=True)
    records = read_jsonl(out / "records.jsonl")
    assert len(records) == 1 and records[0]["kind"] == "git_commit"
    payload = records[0]["payload"]
    assert payload["paths"] == ["state.md"]
    assert payload["subject"] == "record current state"
    patch = (out / payload["patch_blob"]["path"]).read_text()
    assert "do-not-retain-this" not in patch
    assert "REDACTED:secret-assignment" in patch


def test_ingest_global_record_cap_finishes_a_valid_summary(tmp_path):
    history = tmp_path / "history.jsonl"
    history.write_text("".join(json.dumps({"session_id": f"s{i}", "ts": i + 1, "text": f"request {i}"}) + "\n"
                               for i in range(3)), encoding="utf-8")
    out = tmp_path / "capped"
    subprocess.run([
        str(REPO / "bin/tuzing"), "ingest", "--codex-history", str(history),
        "--out", str(out), "--max-records", "1",
    ], cwd=REPO, check=True, capture_output=True, text=True)
    assert len(read_jsonl(out / "records.jsonl")) == 1
    summary = json.loads((out / "summary.json").read_text())
    assert summary["records"] == 1
    assert summary["skipped"]["global_record_cap"] == 1


def test_project_split_is_deterministic_disjoint_and_review_gated(tmp_path):
    projects = tmp_path / "projects"
    projects.mkdir()
    names = [f"project-{index}" for index in range(10)]
    for name in names:
        (projects / name).mkdir()
    first = tmp_path / "split-1.json"
    second = tmp_path / "split-2.json"
    base = [str(REPO / "bin/tuzing"), "split-projects", "--projects-root", str(projects),
            "--seed", "stable-seed", "--exclude", "project-9=private"]
    subprocess.run(base + ["--out", str(first)], cwd=REPO, check=True, capture_output=True, text=True)
    subprocess.run(base + ["--out", str(second)], cwd=REPO, check=True, capture_output=True, text=True)
    assert first.read_bytes() == second.read_bytes()
    result = json.loads(first.read_text())
    train, validation, holdout = map(set, (result["train"], result["validation"], result["holdout"]))
    assert train and validation and holdout
    assert not (train & validation or train & holdout or validation & holdout)
    assert train | validation | holdout | set(result["exclude"]) == set(names)
    assert result["review_required"] is True

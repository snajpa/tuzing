"""Direct tests for bin/tuzing-build-sft - the producer, not just its artifact.

Builds a tiny synthetic corpus in tmp_path (one human session, a duplicate id,
a worker session, a holdout id, a tool-less session) and asserts the builder's
contract: only human sessions survive, duplicates collapse to the richest
record, orphan tool outputs are dropped, and the output keeps the chat-format
invariants the trainer relies on.
"""
import json
import subprocess
import sys

from conftest import DATA, REPO

HUMAN = "Please list the files in /tmp and summarise what you find there for me."
WORKER = "managed tidefs codex worker: keep the mailbox tidy and stay idle."


def _rec(sid, n_messages, human=True, tool=True):
    msgs = [{"role": "user", "content": HUMAN if human else WORKER},
            {"role": "assistant", "content": "On it."}]
    if tool:
        msgs += [{"role": "tool_call", "name": "exec_command",
                  "content": json.dumps({"cmd": "ls /tmp"})},
                 {"role": "tool_output", "name": "exec_command", "content": "a b c"}]
    msgs.append({"role": "assistant", "content": "Three files."})
    return {"id": sid, "n_messages": n_messages, "system_path": "systems/sys1.txt",
            "system_sha256": "deadbeef", "cwd": "/workspace", "ts": "2026-09-19T00:00:00Z",
            "messages": msgs}


def _fixture(tmp_path):
    root = tmp_path / "corpus"
    (root / "systems").mkdir(parents=True)
    (root / "systems" / "sys1.txt").write_text("You are a coding operator.", encoding="utf-8")
    rows = [
        _rec("s1", 5),                 # human, richest -> kept
        _rec("s1", 3),                 # same id, fewer messages -> deduped
        _rec("s2", 5, human=False),    # worker -> skipped
        _rec("s3", 5),                 # in the holdout -> skipped
        _rec("s4", 5, tool=False),     # no tool traffic -> skipped
    ]
    (root / "sessions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (root / "holdout.jsonl").write_text(json.dumps({"id": "s3"}) + "\n", encoding="utf-8")
    return root


def _run(root, out):
    cmd = [sys.executable, str(REPO / "bin" / "tuzing-build-sft"),
           "--dataset", str(root / "sessions.jsonl"),
           "--systems", str(root / "systems"),
           "--holdout", str(root / "holdout.jsonl"),
           "--out", str(out),
           "--tokenizer", str(DATA / "tokenizer.json.resolved"),
           "--max-chunk-tokens", "2048", "--chunks-per-session", "1"]
    return subprocess.run(cmd, capture_output=True, text=True)


def test_builder_keeps_human_sessions_and_drops_the_rest(tmp_path):
    root = _fixture(tmp_path)
    out = tmp_path / "out"
    done = _run(root, out)
    assert done.returncode == 0, done.stderr[-600:]

    stats = json.loads((out / "stats.json").read_text())
    assert stats["sessions_seen"] == 5
    assert stats["skipped_holdout"] == 1
    assert stats["skipped_worker"] >= 1
    assert stats["skipped_no_tools"] == 1
    assert stats["deduped"] >= 1

    rows = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines() if line.strip()]
    assert rows, "builder wrote no examples"
    for row in rows:
        msgs = row["messages"]
        assert msgs[0]["role"] == "system"
        assert sum(1 for m in msgs if m["role"] == "system") == 1
        assert all(m["role"] in {"system", "user", "assistant", "tool"} for m in msgs)
        announced = set()
        for m in msgs:
            for call in m.get("tool_calls") or []:
                announced.add(call["id"])
            if m["role"] == "tool":
                assert m["tool_call_id"] in announced, "orphan tool output survived"
        assert any(m.get("tool_calls") for m in msgs), "example carries no tool call"
        assert row["id"] == "s1" and row["n_tokens"] > 0


def test_builder_is_deterministic(tmp_path):
    root = _fixture(tmp_path)
    first, second = tmp_path / "a", tmp_path / "b"
    assert _run(root, first).returncode == 0
    assert _run(root, second).returncode == 0
    assert (first / "train.jsonl").read_bytes() == (second / "train.jsonl").read_bytes()

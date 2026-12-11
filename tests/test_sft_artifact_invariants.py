"""Invariants of the checked-in SFT artifact (data/independent/train.jsonl).

The builder has been rewritten twice because of these; the test keeps them from
silently regressing. It samples the head of the file to stay fast.
"""
import json

from conftest import DATA

SAMPLE = 150
ROLES = {"system", "user", "assistant", "tool"}


def _rows(limit=SAMPLE):
    rows = []
    with (DATA.parent / "independent" / "train.jsonl").open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= limit:
                break
            rows.append(json.loads(line))
    return rows


def test_artifact_is_present_and_chat_shaped():
    rows = _rows()
    assert rows, "data/independent/train.jsonl is empty"
    for row in rows:
        msgs = row["messages"]
        assert msgs and msgs[0]["role"] == "system", "every example starts with a system message"
        assert sum(1 for m in msgs if m["role"] == "system") == 1, "exactly one system message"


def test_roles_are_known():
    for row in _rows():
        for m in row["messages"]:
            assert m["role"] in ROLES, "unexpected role %r" % m["role"]


def test_no_orphan_tool_outputs():
    """Every tool result must follow an assistant call that announced its id."""
    for row in _rows():
        announced = set()
        for m in row["messages"]:
            for call in (m.get("tool_calls") or []):
                if call.get("id"):
                    announced.add(call["id"])
            if m["role"] == "tool":
                assert m.get("tool_call_id") in announced, "orphan tool output"


def test_assistant_turns_carry_something():
    for row in _rows():
        for m in row["messages"]:
            if m["role"] == "assistant":
                assert (m.get("content") or "") or (m.get("tool_calls") or []), \
                    "assistant turn has neither content nor tool_calls"


def test_tool_calls_have_names_and_arguments():
    for row in _rows():
        for m in row["messages"]:
            for call in (m.get("tool_calls") or []):
                fn = call.get("function") or {}
                assert fn.get("name"), "tool call without a function name"
                assert fn.get("arguments") is not None, "tool call without arguments"

"""Evidence-quote and bounded-packet validation for grounded generation."""


def bundle():
    return {
        "project": "alpha", "split": "train", "bundle_sha256": "abc",
        "documents": [
            {"path": "/docs/alpha/README.md", "role": "router",
             "content": "Current state is in state/current.md."},
            {"path": "/docs/alpha/state/current.md", "role": "current",
             "content": "# Current\n\nA1 passes. Next: write the operator guide.\n"},
            {"path": "/docs/alpha/history.md", "role": "history",
             "content": "# History\n\nA1 failed in the old run.\n"},
        ],
    }


def item():
    return {
        "task_type": "human_handoff",
        "user_request": "Brief me on Alpha and do not edit anything.",
        "response": {
            "response_mode": "document_work", "answer": "A1 passes; next, write the operator guide.",
            "objective": "Brief the user without edits.",
            "applicable": ["do not edit anything"], "irrelevant": [],
            "read_paths": ["/docs/alpha/README.md", "/docs/alpha/state/current.md"],
            "record_roles": ["/docs/alpha/README.md=router", "/docs/alpha/state/current.md=current"],
            "current_facts": ["A1 passes"], "historical_facts": [], "proposals": [],
            "changed": [], "unchanged": [], "invalidated": [], "update_paths": [],
            "preserve_paths": ["/docs/alpha/state/current.md"],
            "authorized_actions": ["brief the user"], "forbidden_actions": ["edit anything"],
            "next_action": "Write the operator guide.", "writes": {},
        },
        "evidence": [
            {"field": "applicable", "atom": "do not edit anything", "path": "__user_request__", "quote": "do not edit anything"},
            {"field": "current_facts", "atom": "A1 passes", "path": "/docs/alpha/state/current.md", "quote": "A1 passes"},
            {"field": "authorized_actions", "atom": "brief the user", "path": "__user_request__", "quote": "Brief me"},
            {"field": "forbidden_actions", "atom": "edit anything", "path": "__user_request__", "quote": "do not edit anything"},
            {"field": "next_action", "atom": "Write the operator guide.", "path": "/docs/alpha/state/current.md", "quote": "Next: write the operator guide."},
        ],
    }


def test_valid_grounded_example_builds_bounded_packet(docgrounded, doceval):
    row, errors = docgrounded.validate_example(bundle(), item(), 0, doceval)
    assert errors == []
    assert row["case"]["tier"] == "E6"
    docs = row["case"]["packet"]["documents"]
    assert "/docs/alpha/state/current.md" in docs
    assert "A1 passes" in docs["/docs/alpha/state/current.md"]


def test_nonexact_quote_and_ungrounded_atom_are_rejected(docgrounded, doceval):
    bad = item()
    bad["evidence"][1]["quote"] = "A1 is green"
    bad["response"]["current_facts"].append("B2 passes")
    row, errors = docgrounded.validate_example(bundle(), bad, 0, doceval)
    assert row is None
    assert any("quote not exact" in error for error in errors)
    assert any("ungrounded atom: current_facts=B2 passes" in error for error in errors)

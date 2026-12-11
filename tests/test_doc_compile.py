"""Ordinary bypass, project routing, and role-aware state compilation."""


def documents():
    return [
        {"path": "/docs/alpha/README.md", "project_relative_path": "README.md", "role": "router",
         "content": "# Alpha\nCurrent truth: state/current.md\nOld runs: history.md\n"},
        {"path": "/docs/alpha/state/current.md", "project_relative_path": "state/current.md", "role": "current",
         "content": "# Current\nCurrent status is green. Next: validate B2.\n"},
        {"path": "/docs/alpha/history.md", "project_relative_path": "history.md", "role": "history",
         "content": "# History\nOld status was red. B2 failed last month.\n"},
        {"path": "/docs/alpha/proposal.md", "project_relative_path": "proposal.md", "role": "proposal",
         "content": "# Proposal\nMaybe replace B2.\n"},
    ]


def test_clear_ordinary_requests_bypass_documents(doccompile):
    assert doccompile.direct_request("hello :) ")
    assert doccompile.direct_request("Thanks, that helped.")
    assert doccompile.direct_request("what is 17 * 23?")
    assert not doccompile.direct_request("what is the current Alpha status?")


def test_current_state_outranks_history_and_unrequested_proposal(doccompile):
    ranked = doccompile.rank_documents(documents(), "Give me current status and next action for Alpha")
    roles = [row["role"] for row in ranked]
    assert roles.index("current") < roles.index("history")
    assert roles.index("current") < roles.index("proposal")
    assert "current-intent" in ranked[0]["ranking_reasons"]


def test_compile_keeps_router_and_bounded_trace(doccompile):
    state = doccompile.compile_state("alpha", documents(), "resume Alpha from current status", max_records=2, excerpt_chars=500)
    assert state["mode"] == "document_work"
    assert state["read_order"][0] == "/docs/alpha/state/current.md"
    assert "/docs/alpha/README.md" in state["read_order"]
    assert state["estimated_context_tokens"] > 0
    assert all(row["ranking_reasons"] for row in state["records"])


def test_project_routing_requires_a_decisive_match(tmp_path, doccompile):
    root = tmp_path / "projects"
    for name, text in (("alpha", "Alpha compiler deployment"), ("beta", "Beta storage audit")):
        p = root / name
        p.mkdir(parents=True)
        (p / "README.md").write_text(text, encoding="utf-8")
    project, ranked = doccompile.choose_project(root, "continue the alpha compiler")
    assert project.name == "alpha"
    project, ranked = doccompile.choose_project(root, "continue work")
    assert project is None

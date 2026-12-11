"""Tests for the reasoning-trace pipeline: prefix-only invariant, gates, money.

Hermetic by construction: the provider is a fixture file, so no test here spends
money or touches the network. What these tests protect is the *faithfulness*
machinery - if the prefix leaks the future, or a hindsight marker slips through,
the corpus would teach the model to sound right without being right.
"""
import datetime
import json

from conftest import REPO


def _chunk():
    """Two decisions; the second tool result is the only 'future' marker."""
    return {"messages": [
        {"role": "user", "content": "check the service state"},
        {"role": "assistant", "content": "I will look.", "tool_calls": [
            {"function": {"name": "exec_command", "arguments": '{"cmd": "systemctl is-active foo"}'}}]},
        {"role": "tool", "content": "active"},
        {"role": "assistant", "content": "now the log", "tool_calls": [
            {"function": {"name": "exec_command", "arguments": '{"cmd": "journalctl -u foo -n 20"}'}}]},
        {"role": "tool", "content": "FUTUREMARKER 4242 error"},
    ]}


def _trace(trace=None, **over):
    # Wording matters: this trace is used for the FIRST decision, whose future
    # contains the "active" tool result - naming it here would be hindsight.
    base = {
        "trace": "The service state is not established yet; the cheapest fact to check first is whether the unit is running.",
        "checks": [{"what": "service state", "how": "systemctl is-active", "state": "done"}],
        "pitfalls": [{"path": "assume the unit name", "why": "it was not confirmed here",
                      "avoided": "use the name already seen in the transcript"}],
        "assumptions": [{"assumed": "the unit is foo", "verify": "the earlier command output"}],
        "correction_of": "",
        "evidence_refs": [0],
        "confidence": "medium",
    }
    if trace is not None:
        base["trace"] = trace
    base.update(over)
    return base


def test_prompt_is_prefix_only(tracegen):
    """Nothing that happens after the action may reach the prompt."""
    chunk = _chunk()
    prompt = tracegen.build_prompt(chunk, 3)
    assert "FUTUREMARKER" not in prompt, "the future leaked into the prompt"
    assert "active" in prompt, "the prefix lost the earlier tool result"
    assert "systemctl is-active foo" in prompt, "the prefix lost the earlier action"


def test_hindsight_checker_flags_a_leaked_identifier(tracegen):
    chunk = _chunk()
    prefix = tracegen.build_prefix(chunk, 3)
    future = tracegen.future_text(chunk, 3)
    assert tracegen.hindsight_flags("we already know FUTUREMARKER is there", future, prefix) == ["futuremarker"]
    assert tracegen.hindsight_flags(_trace()["trace"], future, prefix) == []


def test_hindsight_sees_only_distinctive_leaks(tracegen):
    """Prose overlap is noise; paths and identifiers are the signal."""
    future = "printed /workspace/.codex/config.toml and said the output should be fine"
    known = "we ran rg over /workspace/ai/docs"
    assert tracegen.hindsight_flags("the output should be reviewed", future, known) == []
    assert tracegen.hindsight_flags("the live config sits at /workspace/.codex/config.toml", future, known) == \
        ["/workspace/.codex/config.toml"]


def test_token_rule_keeps_facts_and_drops_prose(tracegen):
    """The offline scan must fire on facts, not on English words."""
    assert tracegen._distinctive("--oneline") and tracegen._distinctive("/workspace/x/y.py")
    assert tracegen._distinctive("1385") and tracegen._distinctive("AGENTS.md")
    assert not tracegen._distinctive("compact.") and not tracegen._distinctive("configured")


def test_hindsight_counts_the_executed_action_as_known(tracegen):
    """The trace is written *for* that action: naming its own paths is not hindsight."""
    action = 'exec_command({"cmd": "ls -la /workspace/.codex"})'
    future = "total 12\n/workspace/.codex/sessions\nthe listing above shows the live config"
    assert tracegen.hindsight_flags("list /workspace/.codex to see the live config", future, action) == []


def test_numbers_are_canonicalised(tracegen):
    """1M, 1,000,000 and 1000000 are the same quantity, not an invention."""
    assert tracegen.invented_numbers("a window of 1M tokens", "set the context to 1000000") == []
    assert tracegen.invented_numbers("a window of 1000000 tokens", "set the context to 1M") == []
    assert tracegen.invented_numbers("a window of 2M tokens", "set the context to 1M") == ["2000000"]


def test_invented_numbers_are_detected(tracegen):
    allowed = "journalctl -u foo -n 20"
    assert tracegen.invented_numbers("the log shows 999 failures", allowed) == ["999"]
    assert tracegen.invented_numbers("the last 20 lines", allowed) == []


def test_cost_follows_the_peak_clock(tracegen):
    """Peak is Mon-Fri 01:00-04:00 and 06:00-10:00 UTC; the rest is half price."""
    usage = {"hit": 0, "miss": 1_000_000, "out": 1_000_000}
    off = datetime.datetime(2026, 9, 19, 12, 0, tzinfo=datetime.timezone.utc)   # Saturday
    peak = datetime.datetime(2026, 9, 21, 2, 0, tzinfo=datetime.timezone.utc)   # Monday 02:00
    assert round(tracegen.cost_of("deepseek-flash", usage, off), 4) == 0.75
    assert round(tracegen.cost_of("deepseek-flash", usage, peak), 4) == 1.50
    assert tracegen.is_peak(peak) and not tracegen.is_peak(off)
    # cache hits are the lever: 1M cached input costs 0.003 instead of 0.15
    cached = {"hit": 1_000_000, "miss": 0, "out": 0}
    assert round(tracegen.cost_of("deepseek-flash", cached, off), 6) == 0.003


def test_schema_gate_rejects_bad_records(tracecheck):
    assert tracecheck.schema_problems({"trace": _trace()}) == []
    problems = tracecheck.schema_problems({"trace": {"trace": "x"}})
    assert any("missing field" in p for p in problems), problems
    long_trace = _trace(trace="word " * 400)
    assert any("chars >" in p for p in tracecheck.schema_problems({"trace": long_trace}))
    assert any("confidence" in p for p in tracecheck.schema_problems({"trace": _trace(confidence="sure")}))
    assert any("entries >" in p for p in tracecheck.schema_problems(
        {"trace": _trace(checks=[{"what": "x", "how": "y", "state": "done"}] * 6)}))


def test_end_to_end_fixture_run(tracegen, tracecheck, tmp_path, monkeypatch):
    """Generate from a canned provider, gate the result, count only what passes."""
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps(_chunk()) + "\n")
    fixture = {
        "0:0": {"output_text": json.dumps(_trace()), "usage": {"input_tokens": 100, "output_tokens": 20}},
        # second trace names the future marker: it must be rejected
        "0:1": {"output_text": json.dumps(_trace(trace="the log shows FUTUREMARKER 4242 failures")),
                "usage": {"input_tokens": 100, "output_tokens": 20}},
    }
    (tmp_path / "fixture.json").write_text(json.dumps(fixture))
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["tuzing-trace-gen.py", "--data", str(data),
                                     "--out", str(out), "--fixture", str(tmp_path / "fixture.json")])
    tracegen.main()

    stats = json.loads((out / "traces.stats.json").read_text())
    assert stats["calls"] == 2 and stats["tiers"]["A"] + stats["tiers"]["B"] + stats["tiers"]["C"] == 2
    summary = tracecheck.check_file(str(data), str(out / "traces.jsonl"), str(out))
    assert summary["records"] == 2 and summary["passed"] == 1 and summary["rejected"] == 1
    assert "hindsight" in summary["reasons"], summary
    passed = [json.loads(l) for l in (out / "traces.passed.jsonl").read_text().splitlines()]
    assert passed and "FUTUREMARKER" not in json.dumps(passed)


def test_repair_prompt_names_the_violations(tracegen):
    """A rejected trace gets one targeted retry, told exactly what it cannot know."""
    prompt = tracegen.repair_prompt("BASE PROMPT", {"invented_numbers": ["127"], "hindsight": ["--oneline"]})
    assert "REJECTED" in prompt and "127" in prompt and "--oneline" in prompt
    assert prompt.startswith("BASE PROMPT")


def test_offline_flags_scores_an_unparsed_answer(tracegen):
    """An unparseable answer must score worse than any answered one."""
    chunk = _chunk()
    prefix = tracegen.build_prefix(chunk, 3)
    bad = tracegen.offline_flags(None, chunk, 3, prefix)
    good = tracegen.offline_flags(_trace(), chunk, 3, prefix)
    assert bad["answered"] is False and good["answered"] is True
    score = lambda f: len(f["hindsight"]) + len(f["invented_numbers"]) + (0 if f["answered"] else 10)
    assert score(bad) > score(good)


def test_merge_inline_writes_into_content(tracemrg):
    """Inline mode is the one the template actually renders for every turn.

    A separate reasoning_content field is dropped by the chat template unless the
    assistant turn sits after the last user query, so the method has to live in
    the content that is always rendered and supervised.
    """
    chunk = _chunk()
    traces = [{"chunk": 0, "msg_index": 3, "tier": "B", "trace": _trace()}]
    merged, stats = tracemrg.merge([chunk], traces, inline=True)
    msg = merged[0]["messages"][3]
    assert msg["content"].startswith("The service state is not established")
    assert "reasoning_content" not in msg, "inline mode must not rely on the dropped field"
    assert "now the log" in msg["content"], "the original narration is preserved after the method"
    assert stats["inline"] is True and stats["annotated"] == 1
    assert merged[0]["messages"][1]["content"] == chunk["messages"][1]["content"]


def test_merge_attaches_the_trace_to_the_right_message(tracemrg):
    """The trace becomes a reasoning block on exactly the annotated action."""
    chunk = _chunk()
    traces = [{"chunk": 0, "msg_index": 3, "tier": "B", "trace": _trace()}]
    merged, stats = tracemrg.merge([chunk], traces)
    annotated = merged[0]["messages"][3]
    assert annotated["reasoning_content"].startswith("The service state is not established")
    assert "Checks:" in annotated["reasoning_content"], "the method travels with the trace"
    assert "Pitfalls avoided:" in annotated["reasoning_content"]
    assert "reasoning_content" not in merged[0]["messages"][1], "only the annotated action gets it"
    assert "reasoning_content" not in chunk["messages"][3], "the input corpus must not be mutated"
    assert annotated["tool_calls"] == chunk["messages"][3]["tool_calls"], "the action is never touched"
    assert stats["annotated"] == 1 and stats["tiers"] == {"B": 1} and stats["unmatched"] == 0


def test_merge_reports_traces_that_match_nothing(tracemrg):
    """A stale trace file must be reported, never silently applied."""
    chunk = _chunk()
    merged, stats = tracemrg.merge([chunk], [{"chunk": 9, "msg_index": 1, "tier": "A", "trace": _trace()}])
    assert stats["annotated"] == 0 and stats["unmatched"] == 1
    assert all("reasoning_content" not in m for m in merged[0]["messages"])


def test_dry_run_spends_nothing(tracegen, tmp_path, monkeypatch):
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps(_chunk()) + "\n")
    out = tmp_path / "dry"
    monkeypatch.setattr("sys.argv", ["tuzing-trace-gen.py", "--data", str(data),
                                     "--out", str(out), "--dry-run"])
    tracegen.main()
    stats = json.loads((out / "traces.stats.json").read_text())
    assert stats["calls"] == 0 and stats["cost_usd"] == 0.0
    assert (out / "prompts.jsonl").read_text().count("\n") == 2, "both decisions were planned"

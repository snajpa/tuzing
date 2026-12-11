"""Tests for bin/tuzing-eval-run's scoring - the Layer-1 comparison harness.

These pin the metric definitions, because every "did tuning help?" claim rests
on them: valid_json / name_match / arg_exact / arg_primary / narration, all
computed from a raw model response and a recorded decision point.
"""
import json


def test_norm_collapses_whitespace(evalrun):
    assert evalrun.norm("a  b\n c") == evalrun.norm("a b c")
    assert evalrun.norm(None) == ""


def test_parse_prediction_accepts_json_object(evalrun):
    pred = evalrun.parse_prediction('{"name": "exec_command", "arguments": {"cmd": "ls"}}')
    assert pred and pred["name"] == "exec_command"
    assert pred["arguments"] == {"cmd": "ls"}


def test_parse_prediction_does_not_rescan_past_a_nameless_object(evalrun):
    """Frozen semantics: only a name-bearing object parses, and the harness does
    not rescan past a nameless one. This is deliberate - changing it would move
    every previously recorded base-model score."""
    assert evalrun.parse_prediction('{"arguments": {"cmd": "ls"}}') is None
    assert evalrun.parse_prediction('thinking {"foo": 1} then {"name": "exec"}') is None
    pred = evalrun.parse_prediction('prose first\n{"name": "exec", "arguments": {"cmd": "pwd"}}')
    assert pred and pred["name"] == "exec"


def test_parse_prediction_rejects_garbage(evalrun):
    assert evalrun.parse_prediction("no json here") is None
    assert evalrun.parse_prediction('{"arguments": {"cmd": "ls"}}') is None


def test_primary_value_uses_primary_keys(evalrun):
    assert evalrun.primary_value({"cmd": "ls -la"}) == "ls -la"
    assert evalrun.primary_value({"other": 1}) == ""
    for key in evalrun.PRIMARY_KEYS[:3]:
        assert evalrun.primary_value({key: "x"}) == "x"


def test_score_exact_match_scores_all(evalrun):
    point = {"target": {"name": "exec_command", "arguments": json.dumps({"cmd": "ls -la"})}}
    out = evalrun.score(point, '{"name": "exec_command", "arguments": {"cmd": "ls -la"}}')
    assert out["valid_json"] and out["name_match"] and out["arg_exact"] and out["arg_primary"]
    assert out["narration"] is False


def test_score_wrong_name_and_narration(evalrun):
    point = {"target": {"name": "exec_command", "arguments": json.dumps({"cmd": "ls -la"})}}
    out = evalrun.score(point, 'I will list it.\n{"name": "exec", "arguments": {"cmd": "ls -la"}}')
    assert out["valid_json"] and out["narration"] is True
    assert out["name_match"] is False
    # argument metrics are independent of the name: the arguments here are exact
    assert out["arg_primary"] is True
    assert out["arg_exact"] is True


def test_score_unparseable_output(evalrun):
    point = {"target": {"name": "exec_command", "arguments": json.dumps({"cmd": "ls"})}}
    out = evalrun.score(point, "sorry, I cannot help with that")
    assert out["valid_json"] is False
    assert out["name_match"] is False and out["arg_exact"] is False
    assert out["narration"] is True


def test_score_survives_non_json_target_arguments(evalrun):
    """Some recorded targets carry patch bodies rather than JSON."""
    point = {"target": {"name": "apply_patch", "arguments": "*** Begin Patch\n*** Update File: x"}}
    out = evalrun.score(point, '{"name": "apply_patch", "arguments": {"_raw": "*** Begin Patch"}}')
    assert out["valid_json"] and out["name_match"]

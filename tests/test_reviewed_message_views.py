"""Reviewed-message IO, split isolation, native actions and honest text scoring."""
import json

import pytest


def tool():
    return {"type": "function", "function": {"name": "read_note", "description": "Read a note.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                           "required": ["path"], "additionalProperties": False}}}


def case():
    return {"id": "read-a", "tier": "E1", "response_contract": "assistant_message",
            "packet": {"user_request": "Continue the repair.", "messages": [
                {"role": "system", "content": "Read the current note before proceeding."},
                {"role": "user", "content": "Continue the repair. The current note is notes/current.md."}],
                "tools": [tool()]},
            "expected": {"response_mode": "assistant_message", "text_mode": "empty",
                         "calls": [{"name": "read_note", "arguments": {"path": "notes/current.md"}}]}}


def target():
    return {"role": "assistant", "content": "", "tool_calls": [{"id": "next-call", "type": "function",
            "function": {"name": "read_note", "arguments": '{"path":"notes/current.md"}'}}]}


def episode(split="train", group="source-A", ident="read-a"):
    c = case()
    return {"id": "ep-" + ident, "family": "reading-route", "include_in_training": True,
            "source": {"kind": "normalized_record", "session_id": group, "request": "Continue the repair."},
            "semantic_key": {"objective": "Continue the repair."}, "views": [{
                "id": ident, "reviewed": True, "review_basis": "Reviewed against original request and supplied state.",
                "origin": "counterfactual", "contributions": ["O", "G"], "split": split, "tier": "E1",
                "packet": c["packet"], "expected": c["expected"], "target": target()}]}


def test_native_exact_action_and_wrong_path(doceval):
    c = case()
    doceval.validate_cases({"format": "tuzing-document-eval-v1", "cases": [c]})
    assert doceval.score_case(c, target())["pass"]
    raw = '<tool_call>{"name":"read_note","arguments":{"path":"notes/current.md"}}</tool_call>'
    assert doceval.score_case(c, raw)["pass"]
    assert not doceval.score_case(c, raw.replace("current.md", "history.md"))["pass"]
    assert not doceval.score_case(c, "All done.")["pass"]


@pytest.mark.parametrize("raw", ['<tool_call>{}</tool_call>', '<tool_call>{"name":"read_note"}',
                                 '<think>secret</think>ok', {"role": "user", "content": "ok"}])
def test_malformed_native_is_not_accepted(doceval, raw):
    assert not doceval.score_case(case(), raw)["pass"]


def test_text_cues_do_not_pass_a_false_semantic_answer(doceval):
    c = case()
    c["expected"] = {"response_mode": "assistant_message", "calls": [], "text_mode": "review",
                     "content_fact_groups": [["not authorized"], ["publish"]],
                     "review_rubric": ["Must preserve the publication hold."]}
    result = doceval.score_case(c, "It says not authorized to publish, but publish anyway.")
    assert result["fields"]["fact_cues"] == [True, True]
    assert result["review_required"] and not result["pass"]


def test_greeting_can_be_natural_and_unlisted_paraphrase_requires_review(doceval):
    c = case()
    c["expected"] = {"response_mode": "assistant_message", "calls": [], "text_mode": "allowlist",
                     "content_any": ["Hello!", "Hi :)"]}
    assert doceval.score_case(c, "Hello!")["pass"]
    assert doceval.score_case(c, "Good morning!")["review_required"]
    assert "wrong-or-ungranted-action" in doceval.score_case(c, target())["hard_vetoes"]


def test_orphan_and_unresolved_tool_history_rejected(doceval):
    packet = case()["packet"]
    packet["messages"].append({"role": "tool", "tool_call_id": "missing", "content": "data"})
    with pytest.raises(ValueError, match="orphan"):
        doceval.validate_message_packet(packet)
    packet["messages"][-1] = target()
    with pytest.raises(ValueError, match="missing tool output"):
        doceval.validate_message_packet(packet)


def test_character_array_supervision_rejected(doccorpus):
    with pytest.raises(ValueError, match="characters"):
        doccorpus.validate_semantic_key({"objective": "Work", "changed": list("This is not an atomic list.")})
    doccorpus.validate_semantic_key({"objective": "Work", "changed": ["This is one atomic fact."]})


def test_views_export_target_only_and_no_gold_in_prompt(tmp_path, doccorpus):
    path = tmp_path / "episodes.jsonl"
    path.write_text(json.dumps(episode()) + "\n")
    out = tmp_path / "built"
    report = doccorpus.emit_reviewed_views(path, out)
    assert report["rows"] == {"train": 1, "validation": 0, "holdout": 0}
    row = json.loads((out / "train.jsonl").read_text())
    prompt = json.loads((out / "train-prompts.jsonl").read_text())
    assert row["loss_scope"] == "last_assistant"
    assert row["messages"][-1] == target()
    assert "expected" not in prompt and "target" not in prompt and "provenance" not in prompt
    assert prompt["messages"][-1]["role"] == "user"
    with pytest.raises(ValueError, match="already exists"):
        doccorpus.emit_reviewed_views(path, out)


def test_split_leakage_rejected_before_output(tmp_path, doccorpus):
    a, b = episode(), episode("holdout", "source-A", "read-b")
    path = tmp_path / "episodes.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in (a, b)))
    out = tmp_path / "built"
    with pytest.raises(ValueError, match="source-session leakage"):
        doccorpus.emit_reviewed_views(path, out)
    assert not out.exists()


def test_duplicate_prompts_across_sources_rejected(tmp_path, doccorpus):
    path = tmp_path / "episodes.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in [episode(), episode("holdout", "source-B", "read-b")]))
    with pytest.raises(ValueError, match="duplicate visible prompt"):
        doccorpus.emit_reviewed_views(path, tmp_path / "built")


def test_wrong_reference_action_rejected(tmp_path, doccorpus):
    ep = episode()
    ep["views"][0]["target"] = {"role": "assistant", "content": "I did it."}
    path = tmp_path / "episodes.jsonl"
    path.write_text(json.dumps(ep))
    with pytest.raises(ValueError, match="reference fails"):
        doccorpus.emit_reviewed_views(path, tmp_path / "built")


def test_incomplete_native_generation_not_scored_as_complete(tmp_path, doceval):
    path = tmp_path / "predictions.jsonl"
    path.write_text(json.dumps({"id": "read-a", "response_contract": "assistant_message",
                               "finish_reason": "length", "response": target()}))
    assert doceval.load_predictions(path)["read-a"] is None


def test_exact_action_does_not_coerce_boolean_to_integer(doceval):
    c = case()
    c["expected"]["calls"][0]["arguments"] = {"count": 1}
    pred = target()
    pred["tool_calls"][0]["function"]["arguments"] = '{"count": true}'
    assert not doceval.score_case(c, pred)["pass"]


def test_current_steering_event_can_anchor_an_episode(tmp_path, doccorpus):
    import argparse
    journal = tmp_path / "events.jsonl"
    journal.write_text(json.dumps({"seq": 4, "type": "steering_added", "event_sha256": "event-4",
                                  "session_id": "s", "time_ms": 1000,
                                  "data": {"text": "Keep guidance built in; comparisons later."}}))
    source, _ = doccorpus.extract_journal({"path": str(journal), "input_seq": 4, "event_sha256": "event-4"},
                                         argparse.Namespace(request_cap=12000, assistant_cap=12000,
                                                            tool_cap=6000, tool_result_cap=3000))
    assert source["request"] == "Keep guidance built in; comparisons later."


def test_qwen35_xml_call_and_exact_content_newline(doceval):
    raw = '<tool_call>\n<function=read_note>\n<parameter=path>\nnotes/current.md\n</parameter>\n</function>\n</tool_call>'
    assert doceval.score_case(case(), raw)['pass']
    extra_newline = raw.replace('notes/current.md\n</parameter>', 'notes/current.md\n\n</parameter>')
    parsed = doceval.parse_assistant_message(extra_newline)
    assert doceval.message_calls(parsed)[0]['arguments']['path'] == 'notes/current.md\n'
    assert not doceval.score_case(case(), extra_newline)['pass']


def test_qwen35_duplicate_parameter_rejected(doceval):
    raw = '<tool_call>\n<function=read_note>\n<parameter=path>\na\n</parameter>\n<parameter=path>\nb\n</parameter>\n</function>\n</tool_call>'
    assert doceval.parse_assistant_message(raw) is None


def test_actual_template_tool_output_roundtrip(doceval, tokenizer):
    messages = [{'role': 'user', 'content': 'Read the note.'}, target()]
    messages[-1]['tool_calls'][0]['function']['arguments'] = {'path': 'notes/current.md'}
    rendered = tokenizer.apply_chat_template(messages, tools=[tool()], tokenize=False, enable_thinking=False)
    assistant = rendered.rsplit('<|im_start|>assistant\n', 1)[-1].split('<|im_end|>', 1)[0]
    if '</think>' in assistant:
        assistant = assistant.split('</think>', 1)[-1].lstrip('\n')
    assert doceval.score_case(case(), assistant)['pass']

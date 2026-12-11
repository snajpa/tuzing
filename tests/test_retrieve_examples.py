"""Synthetic-only tests for bounded, explicitly partitioned example retrieval."""
import copy
import json
import subprocess
import sys

import pytest

from conftest import REPO


def row(identifier, *, bank=False, changed=False, text="current check passed verify",
        role="current", slot="status", partition=None):
    result = {
        "partition": partition or ("training" if bank else "evaluation"),
        "role": role, "slot": slot, "current_choice": "o000",
        "retrieval_text": text,
        "prompt": {"id": identifier, "system": "Choose one listed opaque ID.",
                   "user": f"{identifier}: {text}", "choices": ["o000", "o001"],
                   "case_id": identifier, "group": slot},
    }
    if bank:
        result["answer"] = "o001" if changed else "o000"
    return result


def bank():
    return [row("a-pass", bank=True, changed=True, text="check passed evidence verified"),
            row("b-keep", bank=True, text="check passed keep existing state"),
            row("c-fail", bank=True, changed=True, text="regression failed repair blocked"),
            row("d-wait", bank=True, text="regression failing wait confirmation")]


def write_rows(path, rows):
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))


def test_retrieval_is_deterministic_and_preserves_final_task(retriever):
    task = row("target", text="check passed evidence verified")
    before = copy.deepcopy(task)
    examples = bank()
    bank_before = copy.deepcopy(examples)
    output, report = retriever.build_prompts(examples, [task], 4)
    again, repeated = retriever.build_prompts(list(reversed(examples)), [task], 4)
    assert output == again and report == repeated
    assert task == before and examples == bank_before
    prompt = output[0]
    assert prompt["user"].split("FINAL TASK INPUT\n", 1)[1] == task["prompt"]["user"]
    assert prompt["choices"] == task["prompt"]["choices"]
    assert prompt["id"] == "target" and prompt["group"] == "status"
    assert report["selected_example_ids"]["target"][:2] == ["a-pass", "b-keep"]
    assert "authority grant" in prompt["system"]


def test_explicit_partition_accepts_any_entrypoint_shape(retriever):
    task = row("target", text="check passed evidence")
    task["prompt"]["user"] = '{"visible_entrypoint":"AGENTS.md","request":"check passed"}'
    output, _ = retriever.build_prompts(bank(), [task], 2)
    assert 'AGENTS.md' in output[0]["user"]


@pytest.mark.parametrize("kind", ["partition", "id", "content"])
def test_bank_task_overlap_rejected(retriever, kind):
    examples = bank()
    task = row("target")
    if kind == "partition":
        task["partition"] = "training"
    elif kind == "id":
        task["prompt"]["id"] = examples[0]["prompt"]["id"]
    else:
        for key in ("system", "user", "choices"):
            task["prompt"][key] = examples[0]["prompt"][key]
    with pytest.raises(ValueError, match="overlap|identical"):
        retriever.build_prompts(examples, [task], 2)


def test_target_answers_are_never_accepted(retriever):
    task = row("target")
    task["answer"] = "o000"
    with pytest.raises(ValueError, match="target answers"):
        retriever.build_prompts(bank(), [task], 2)


def test_duplicate_inputs_are_not_repeated_demonstrations(retriever):
    examples = bank()
    duplicate = copy.deepcopy(examples[0])
    duplicate["prompt"]["id"] = "z-duplicate"
    examples.append(duplicate)
    _, report = retriever.build_prompts(examples, [row("target")], 4)
    assert report["bank_rows"] == 5 and report["distinct_bank_rows"] == 4
    assert "z-duplicate" not in report["selected_example_ids"]["target"]
    with pytest.raises(ValueError, match="insufficient distinct"):
        retriever.build_prompts(examples, [row("target")], 8)


def test_conflicting_duplicates_are_rejected(retriever):
    examples = bank()
    duplicate = copy.deepcopy(examples[0])
    duplicate["prompt"]["id"] = "z-duplicate"
    duplicate["answer"] = "o000"
    with pytest.raises(ValueError, match="conflicting duplicate"):
        retriever.build_prompts(examples + [duplicate], [row("target")], 2)


def test_partition_check_precedes_duplicate_removal(retriever):
    examples = bank()
    duplicate = copy.deepcopy(examples[0])
    duplicate["prompt"]["id"] = "z-duplicate"
    duplicate["partition"] = "evaluation"
    with pytest.raises(ValueError, match="partitions overlap"):
        retriever.build_prompts(examples + [duplicate], [row("target")], 2)


def test_role_preference_and_missing_balance_class(retriever):
    examples = [row("a-other", bank=True, changed=True, role="router", text="check passed"),
                row("b-current", bank=True, changed=True, text="check evidence")]
    _, report = retriever.build_prompts(examples, [row("target", text="check passed")], 2)
    assert report["selected_example_ids"]["target"] == ["b-current", "a-other"]


def test_different_slot_types_are_never_selected(retriever):
    examples = bank()
    for example in examples:
        example["slot"] = "route:current"
    with pytest.raises(ValueError, match="insufficient"):
        retriever.build_prompts(examples, [row("target")], 2)


def test_identity_and_number_tokens_do_not_drive_similarity(retriever):
    a = row("a", text="Alpha check Q-123 passed; R4 verify")
    b = row("b", text="Beta check Z-997 passed; T22 verify")
    a["identity_terms"] = ["Alpha"]
    b["identity_terms"] = ["Beta"]
    assert retriever.features(a) == retriever.features(b)


@pytest.mark.parametrize("field,value", [
    ("current_choice", "not-listed"), ("role", ""), ("slot", ":empty"),
    ("partition", "bad\npartition"), ("partition", " training"),
    ("role", " "), ("retrieval_text", ""),
    ("identity_terms", ["x"] * 33),
])
def test_malformed_envelopes_rejected(retriever, field, value):
    task = row("target")
    task[field] = value
    with pytest.raises(ValueError):
        retriever.build_prompts(bank(), [task], 2)


@pytest.mark.parametrize("name,value", [
    ("MAX_ROWS", 2), ("MAX_RETRIEVAL_BYTES", 3),
    ("MAX_TERMS_PER_ROW", 1), ("MAX_TOTAL_TERMS", 3), ("MAX_COMPARISONS", 1),
])
def test_retrieval_budgets_fail_closed(retriever, monkeypatch, name, value):
    monkeypatch.setattr(retriever, name, value)
    with pytest.raises(ValueError):
        retriever.build_prompts(bank(), [row("target")], 2)


def test_no_vocabulary_overlap_fails_instead_of_selecting_arbitrary_examples(retriever):
    with pytest.raises(ValueError, match="vocabulary overlap"):
        retriever.build_prompts(bank(), [row("target", text="zzzz yyyyy")], 2)


@pytest.mark.parametrize("name,value", [("MAX_INPUT_BYTES", 20), ("MAX_LINE_BYTES", 20),
                                       ("MAX_ROWS", 1)])
def test_streaming_input_budgets(retriever, monkeypatch, tmp_path, name, value):
    path = tmp_path / "bank.jsonl"
    write_rows(path, bank())
    monkeypatch.setattr(retriever, name, value)
    with pytest.raises(ValueError, match="limit"):
        retriever.load_rows(path, True)


@pytest.mark.parametrize("content", ['{"partition":"a","partition":"b"}', '{"answer":NaN}'])
def test_input_json_is_strict(retriever, tmp_path, content):
    path = tmp_path / "bank.jsonl"
    path.write_text(content)
    with pytest.raises(ValueError):
        retriever.load_rows(path, True)


def test_output_budgets_checked_before_writing(retriever, monkeypatch):
    monkeypatch.setattr(retriever.choice, "MAX_INPUT_BYTES", 40)
    with pytest.raises(ValueError, match="output exceeds"):
        retriever.build_prompts(bank(), [row("target")], 2)


def test_cli_emits_scorer_compatible_packet_and_provenance(tmp_path, hfchoice):
    examples, tasks, out = (tmp_path / name for name in ("bank.jsonl", "tasks.jsonl", "prompts.jsonl"))
    write_rows(examples, bank())
    write_rows(tasks, [row("target")])
    result = subprocess.run([sys.executable, str(REPO / "bin/tuzing"), "retrieve-examples",
                             "--bank", str(examples), "--tasks", str(tasks),
                             "--out", str(out), "--shots", "4"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert len(hfchoice.load_prompts(out)) == 1
    summary = json.loads(out.with_name(out.name + ".run.json").read_text())
    assert len(summary["selected_example_ids"]["target"]) == 4
    assert summary["partition_disjoint"] is True
    assert "answer" not in hfchoice.load_prompts(out)[0]


def test_cli_failure_preserves_existing_output(tmp_path):
    examples, tasks, out = (tmp_path / name for name in ("bank.jsonl", "tasks.jsonl", "prompts.jsonl"))
    write_rows(examples, bank())
    task = row("target")
    task["answer"] = "o001"
    write_rows(tasks, [task])
    out.write_text("keep this existing artifact")
    result = subprocess.run([sys.executable, str(REPO / "bin/tuzing"), "retrieve-examples",
                             "--bank", str(examples), "--tasks", str(tasks), "--out", str(out)],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert out.read_text() == "keep this existing artifact"


def test_choice_order_cannot_evade_content_overlap(retriever):
    examples = bank()
    task = row("target")
    for key in ("system", "user", "choices"):
        task["prompt"][key] = copy.deepcopy(examples[0]["prompt"][key])
    task["prompt"]["choices"].reverse()
    with pytest.raises(ValueError, match="identical bank and task"):
        retriever.build_prompts(examples, [task], 2)


def test_cli_output_cannot_replace_training_bank(tmp_path):
    examples, tasks = tmp_path / "bank.jsonl", tmp_path / "tasks.jsonl"
    write_rows(examples, bank())
    write_rows(tasks, [row("target")])
    original = examples.read_bytes()
    result = subprocess.run([sys.executable, str(REPO / "bin/tuzing"), "retrieve-examples",
                             "--bank", str(examples), "--tasks", str(tasks), "--out", str(examples)],
                            capture_output=True, text=True)
    assert result.returncode != 0 and "overwrite inputs" in result.stderr
    assert examples.read_bytes() == original

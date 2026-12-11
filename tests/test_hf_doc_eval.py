import copy
import json
import pathlib
import subprocess
import sys

import pytest

from conftest import REPO


def test_batches_preserve_order_and_bound_size(hfdoceval):
    rows = [{"id": str(i)} for i in range(5)]
    assert list(hfdoceval.batches(rows, 2)) == [
        [{"id": "0"}, {"id": "1"}],
        [{"id": "2"}, {"id": "3"}],
        [{"id": "4"}],
    ]


def test_first_object_extracts_canonical_json(hfdoceval):
    assert hfdoceval.first_object('prefix {"b": 2, "a": 1} suffix') == (
        '{"a": 1, "b": 2}'
    )



def prompts(count=5):
    return [{"id": f"case-{i}", "tier": "E0", "system": "Return JSON.",
             "user": f"Task {i}"} for i in range(count)]


def model_snapshot(tmp_path):
    path = tmp_path / "model"
    path.mkdir()
    (path / "config.json").write_text('{"model_type":"synthetic-test-only"}')
    (path / "model.safetensors").write_bytes(b"synthetic metadata fixture, not model weights")
    return path


def contract(hfdoceval, rows, model, **overrides):
    settings = dict(model=str(model), adapter=None, dtype="bf16", batch_size=2,
                    max_input_tokens=512, max_new_tokens=64)
    settings.update(overrides)
    return hfdoceval.resume_contract(rows, **settings)


def prediction(row, model, batch_size):
    return {"id": row["id"], "tier": row["tier"], "model": str(model),
            "response": "{}", "raw": "{}", "valid_json_extracted": True,
            "batch_size": batch_size, "input_tokens": 10, "output_tokens": 2,
            "latency_s": 0.01}


def write_cache(out, identity, predictions):
    pathlib.Path(str(out) + ".resume.json").write_text(json.dumps(identity))
    out.write_text("".join(json.dumps(row) + "\n" for row in predictions))


def test_resume_preserves_original_batch_suffix(hfdoceval, tmp_path):
    rows = prompts()
    model = model_snapshot(tmp_path)
    identity = contract(hfdoceval, rows, model)
    cached = [prediction(row, model, 2) for row in rows[:2]]
    out = tmp_path / "predictions.jsonl"
    write_cache(out, identity, cached)
    resumed = hfdoceval.load_resume(out, rows, identity)
    assert resumed == cached
    assert list(hfdoceval.batches(rows[len(resumed):], 2)) == [rows[2:4], rows[4:]]


@pytest.mark.parametrize("change", ["prompt", "order", "batch", "dtype", "input_limit", "output_limit", "runtime"])
def test_changed_run_contract_rejected(hfdoceval, tmp_path, change):
    rows = prompts()
    model = model_snapshot(tmp_path)
    identity = contract(hfdoceval, rows, model)
    out = tmp_path / "predictions.jsonl"
    write_cache(out, identity, [prediction(row, model, 2) for row in rows[:2]])
    other_rows = copy.deepcopy(rows)
    kwargs = {}
    if change == "prompt": other_rows[0]["user"] += " different task"
    if change == "order": other_rows.reverse()
    if change == "batch": kwargs["batch_size"] = 1
    if change == "dtype": kwargs["dtype"] = "fp32"
    if change == "input_limit": kwargs["max_input_tokens"] = 256
    if change == "output_limit": kwargs["max_new_tokens"] = 32
    other = contract(hfdoceval, other_rows, model, **kwargs)
    if change == "runtime": other["runtime"]["torch"] = "different"
    with pytest.raises(ValueError, match="contract mismatch"):
        hfdoceval.load_resume(out, other_rows, other)


@pytest.mark.parametrize("change", ["weight", "nested_weight", "new_file"])
def test_snapshot_mutation_rejects_resume(hfdoceval, tmp_path, change):
    rows = prompts()
    model = model_snapshot(tmp_path)
    nested = model / "shards"
    nested.mkdir()
    (nested / "part.bin").write_bytes(b"one")
    identity = contract(hfdoceval, rows, model)
    out = tmp_path / "predictions.jsonl"
    write_cache(out, identity, [])
    if change == "weight": (model / "model.safetensors").write_bytes(b"different")
    elif change == "nested_weight": (nested / "part.bin").write_bytes(b"different")
    else: (model / "tokenizer.json").write_text("{}")
    with pytest.raises(ValueError, match="contract mismatch"):
        hfdoceval.load_resume(out, rows, contract(hfdoceval, rows, model))


@pytest.mark.parametrize("change", ["hole", "duplicate", "partial", "wrong_model", "wrong_batch", "wrong_tier", "bad_response", "changed_response", "tokens", "latency"])
def test_resume_requires_exact_complete_batch_prefix(hfdoceval, tmp_path, change):
    rows = prompts()
    model = model_snapshot(tmp_path)
    identity = contract(hfdoceval, rows, model)
    cached = [prediction(row, model, 2) for row in rows[:2]]
    if change == "hole": cached[1]["id"] = rows[3]["id"]
    if change == "duplicate": cached[1]["id"] = rows[0]["id"]
    if change == "partial": cached.pop()
    if change == "wrong_model": cached[0]["model"] = "another-model"
    if change == "wrong_batch": cached[0]["batch_size"] = 1
    if change == "wrong_tier": cached[0]["tier"] = "E7"
    if change == "bad_response": cached[0]["valid_json_extracted"] = "yes"
    if change == "changed_response": cached[0]["response"] = '{"changed": true}'
    if change == "tokens": cached[0]["output_tokens"] = 1000
    if change == "latency": cached[0]["latency_s"] = -1
    out = tmp_path / "predictions.jsonl"
    write_cache(out, identity, cached)
    with pytest.raises(ValueError, match="batch|prefix|response|token counts|latency"):
        hfdoceval.load_resume(out, rows, identity)


def test_complete_final_partial_batch_can_restore_missing_summary(hfdoceval, tmp_path):
    rows = prompts()
    model = model_snapshot(tmp_path)
    identity = contract(hfdoceval, rows, model)
    cached = [prediction(row, model, 2 if i < 4 else 1) for i, row in enumerate(rows)]
    out = tmp_path / "predictions.jsonl"
    write_cache(out, identity, cached)
    resumed = hfdoceval.load_resume(out, rows, identity)
    report = hfdoceval.write_summary(out, identity, resumed, 0.0, len(resumed))
    assert report["completed"] == report["resumed_rows"] == 5
    assert pathlib.Path(str(out) + ".run.json").is_file()


def test_legacy_cache_without_contract_rejected(hfdoceval, tmp_path):
    rows = prompts()
    model = model_snapshot(tmp_path)
    out = tmp_path / "predictions.jsonl"
    out.write_text(json.dumps(prediction(rows[0], model, 1)))
    with pytest.raises(ValueError, match="contract missing"):
        hfdoceval.load_resume(out, rows, contract(hfdoceval, rows, model))


def test_remote_alias_cannot_be_used_for_resuming(hfdoceval, tmp_path):
    rows = prompts()
    identity = contract(hfdoceval, rows, "nonexistent-organization/model")
    out = tmp_path / "predictions.jsonl"
    write_cache(out, identity, [])
    with pytest.raises(ValueError, match="local model/adapter snapshots"):
        hfdoceval.load_resume(out, rows, identity)


def test_prompt_ids_and_selection_are_validated(hfdoceval, tmp_path):
    path = tmp_path / "prompts.jsonl"
    rows = prompts(2)
    path.write_text("\n".join(json.dumps(row) for row in rows))
    assert hfdoceval.load_prompts(path, {"E0"}, {"case-1"}) == [rows[1]]
    with pytest.raises(ValueError, match="absent"):
        hfdoceval.load_prompts(path, set(), {"unknown"})
    with pytest.raises(ValueError, match="empty"):
        hfdoceval.load_prompts(path, {"E7"}, set())
    path.write_text("\n".join(json.dumps(rows[0]) for _ in range(2)))
    with pytest.raises(ValueError, match="unique"):
        hfdoceval.load_prompts(path, set(), set())


@pytest.mark.parametrize("content", ['{"id":"one","id":"two"}', '{"id":NaN}', '{"value":1e999}', '[]'])
def test_jsonl_is_strict(hfdoceval, tmp_path, content):
    path = tmp_path / "prompts.jsonl"
    path.write_text(content)
    with pytest.raises(ValueError):
        hfdoceval.load_jsonl(path)


@pytest.mark.parametrize("name,value", [("MAX_ROWS", 1), ("MAX_FILE_BYTES", 20), ("MAX_LINE_BYTES", 20)])
def test_jsonl_budgets(hfdoceval, tmp_path, monkeypatch, name, value):
    path = tmp_path / "prompts.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in prompts(2)))
    monkeypatch.setattr(hfdoceval, name, value)
    with pytest.raises(ValueError, match="limit"):
        hfdoceval.load_jsonl(path)


def test_invalid_resume_fails_before_model_loading(hfdoceval, tmp_path):
    model = model_snapshot(tmp_path)
    source, out = tmp_path / "prompts.jsonl", tmp_path / "predictions.jsonl"
    source.write_text(json.dumps(prompts(1)[0]))
    out.write_text("preserve incompatible artifact")
    original = out.read_bytes()
    result = subprocess.run([
        sys.executable, str(REPO / "bin/tuzing-hf-doc-eval.py"), "--model", str(model),
        "--prompts", str(source), "--out", str(out), "--resume",
    ], capture_output=True, text=True)
    assert result.returncode != 0
    assert "contract missing" in result.stderr
    assert out.read_bytes() == original


def test_nonresume_cannot_overwrite_prediction_file(hfdoceval, tmp_path):
    model = model_snapshot(tmp_path)
    source, out = tmp_path / "prompts.jsonl", tmp_path / "predictions.jsonl"
    source.write_text(json.dumps(prompts(1)[0]))
    out.write_text("keep")
    result = subprocess.run([
        sys.executable, str(REPO / "bin/tuzing-hf-doc-eval.py"), "--model", str(model),
        "--prompts", str(source), "--out", str(out),
    ], capture_output=True, text=True)
    assert result.returncode != 0 and "prediction output exists" in result.stderr
    assert out.read_text() == "keep"


def test_complete_resume_needs_no_model_load(hfdoceval, tmp_path):
    model = model_snapshot(tmp_path)
    source, out = tmp_path / "prompts.jsonl", tmp_path / "predictions.jsonl"
    rows = prompts(1)
    source.write_text(json.dumps(rows[0]))
    identity = contract(hfdoceval, rows, model, batch_size=1,
                        max_input_tokens=32768, max_new_tokens=3072)
    write_cache(out, identity, [prediction(rows[0], model, 1)])
    result = subprocess.run([
        sys.executable, str(REPO / "bin/tuzing-hf-doc-eval.py"), "--model", str(model),
        "--prompts", str(source), "--out", str(out), "--resume",
    ], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["completed"] == 1



def test_output_cannot_mutate_snapshot_identity(hfdoceval, tmp_path):
    model = model_snapshot(tmp_path)
    source = tmp_path / "prompts.jsonl"
    source.write_text(json.dumps(prompts(1)[0]))
    out = model / "predictions.jsonl"
    before = hfdoceval.snapshot_identity(str(model))
    result = subprocess.run([
        sys.executable, str(REPO / "bin/tuzing-hf-doc-eval.py"), "--model", str(model),
        "--prompts", str(source), "--out", str(out),
    ], capture_output=True, text=True)
    assert result.returncode == 2 and "outside immutable" in result.stderr
    assert not out.exists() and hfdoceval.snapshot_identity(str(model)) == before


def test_tiny_cpu_generation_resumes_same_batch_plan(hfdoceval, tmp_path, request):
    """Actual HF generation; a synthetic tiny model, no network or GPU required."""
    import os

    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizer = copy.deepcopy(request.getfixturevalue("tokenizer"))
    tokenizer.eos_token = "<|im_end|>"
    tokenizer.pad_token = "<|endoftext|>"
    assert tokenizer.eos_token_id is not None and tokenizer.pad_token_id is not None
    torch.manual_seed(17)
    model_path = tmp_path / "tiny-model"
    config = transformers.GPT2Config(
        vocab_size=len(tokenizer), n_positions=128, n_embd=16, n_layer=1, n_head=2,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    model = transformers.GPT2LMHeadModel(config)
    model.save_pretrained(model_path)
    tokenizer.save_pretrained(model_path)
    del model
    source, out = tmp_path / "prompts.jsonl", tmp_path / "predictions.jsonl"
    rows = prompts(5)
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    command = [sys.executable, str(REPO / "bin/tuzing-hf-doc-eval.py"),
               "--model", str(model_path), "--prompts", str(source), "--out", str(out),
               "--dtype", "fp32", "--batch-size", "2", "--max-input-tokens", "64",
               "--max-new-tokens", "3"]
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    first = subprocess.run(command, capture_output=True, text=True, env=environment)
    assert first.returncode == 0, first.stderr[-1500:]
    original = hfdoceval.load_jsonl(out)
    assert len(original) == 5
    # Recreate interruption after the first atomic batch; preserve its rows and
    # the full original input contract, then regenerate only the original suffix.
    out.write_text("".join(json.dumps(row) + "\n" for row in original[:2]))
    pathlib.Path(str(out) + ".run.json").unlink()
    resumed = subprocess.run(command + ["--resume"], capture_output=True, text=True,
                             env=environment)
    assert resumed.returncode == 0, resumed.stderr[-1500:]
    final = hfdoceval.load_jsonl(out)
    assert final[:2] == original[:2]
    for key in ("id", "tier", "raw", "response", "input_tokens", "output_tokens", "batch_size"):
        assert [row[key] for row in final] == [row[key] for row in original]
    summary = json.loads(pathlib.Path(str(out) + ".run.json").read_text())
    assert summary["completed"] == 5 and summary["resumed_rows"] == 2



def test_resume_contract_type_coercion_is_rejected(hfdoceval, tmp_path):
    rows = prompts(1)
    model = model_snapshot(tmp_path)
    expected = contract(hfdoceval, rows, model, batch_size=1)
    malformed = dict(expected, batch_size=True)
    out = tmp_path / "predictions.jsonl"
    write_cache(out, malformed, [])
    with pytest.raises(ValueError, match="contract mismatch"):
        hfdoceval.load_resume(out, rows, expected)


def test_native_history_and_tools_are_bound_in_resume_contract(hfdoceval, tmp_path):
    rows = [{"id": "native-1", "tier": "E4", "response_contract": "assistant_message",
             "messages": [{"role": "system", "content": "Follow scope."},
                          {"role": "user", "content": "Hello."}], "tools": []}]
    path = tmp_path / "native.jsonl"
    path.write_text(json.dumps(rows[0]))
    assert hfdoceval.load_prompts(path, set(), set()) == rows
    model = model_snapshot(tmp_path)
    original = contract(hfdoceval, rows, model)
    changed = copy.deepcopy(rows)
    changed[0]["messages"][-1]["content"] = "New scope."
    assert contract(hfdoceval, changed, model) != original
    changed = copy.deepcopy(rows)
    changed[0]["tools"] = [{"type": "function", "function": {"name": "read", "parameters": {}}}]
    assert contract(hfdoceval, changed, model) != original

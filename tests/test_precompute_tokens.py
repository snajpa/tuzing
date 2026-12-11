"""Tests for bin/tuzing-precompute-tokens.py - the training-data path.

These pin down the three traps that were found the hard way:

* the checkpoint's template refuses a conversation with no user query, and 51%
  of the SFT set are continuation chunks that legitimately have none - so the
  guard is stripped, and the strip must be format-neutral for everything else;
* 2,686 recorded tool-call argument blobs are raw patch bodies, not JSON - they
  must be coerced or the template dies on `arguments|items`;
* the artifact must round-trip and be deterministic, and the fast single-pass
  mask must agree with the slow prefix-diff oracle.
"""
import json
import struct
import subprocess
import sys

from conftest import DATA, REPO


def _run(tmp_path, synth_jsonl, extra=()):
    out = tmp_path / ("tokens%d" % len(list(tmp_path.iterdir())))
    cmd = [
        sys.executable, str(REPO / "bin" / "tuzing-precompute-tokens.py"),
        "--data", str(synth_jsonl),
        "--tokenizer", str(DATA / "tokenizer.json.resolved"),
        "--template", str(DATA / "chat_template.jinja"),
        "--tokenizer-config", str(DATA / "tokenizer_config.json"),
        "--out", str(out), "--seq-len", "4096",
    ] + list(extra)
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out


def test_guard_strip_is_format_neutral(precompute, tokenizer, conv):
    """Conversations that render before must render byte-identically after."""
    from transformers import PreTrainedTokenizerFast

    stripped = precompute.load_tokenizer(
        str(DATA / "tokenizer.json.resolved"),
        str(DATA / "chat_template.jinja"),
        str(DATA / "tokenizer_config.json"),
        strip_user_guard=True,
    )
    msgs = precompute.fix_tool_args(conv(with_user=True)["messages"])
    a = tokenizer.apply_chat_template(msgs, tokenize=True, return_dict=True,
                                      truncation=True, max_length=4096)["input_ids"]
    b = stripped.apply_chat_template(msgs, tokenize=True, return_dict=True,
                                     truncation=True, max_length=4096)["input_ids"]
    assert a == b and len(a) > 0
    assert isinstance(tokenizer, PreTrainedTokenizerFast)


def test_guard_strip_unblocks_continuation_chunks(precompute, tokenizer, conv):
    """A continuation chunk (no user turn) is unusable as-is, usable stripped."""
    msgs = precompute.fix_tool_args(conv(with_user=False)["messages"])
    try:
        tokenizer.apply_chat_template(msgs, tokenize=True, return_dict=True,
                                      truncation=True, max_length=4096)
        raise AssertionError("expected the unmodified template to refuse this")
    except Exception as exc:  # noqa: BLE001
        assert "user query" in str(exc)

    ids, mask = precompute.encode(precompute.load_tokenizer(
        str(DATA / "tokenizer.json.resolved"), str(DATA / "chat_template.jinja"),
        str(DATA / "tokenizer_config.json"), strip_user_guard=True), msgs, None, 4096)
    assert sum(mask) > 0, "continuation chunks must still carry supervision"
    assert len(ids) == len(mask)


def test_non_json_args_are_coerced(precompute, conv):
    """Patch bodies must become mappings, and be counted."""
    precompute.COERCED_ARGS.clear()
    fixed = precompute.fix_tool_args(conv(with_user=True, bad_args=True)["messages"])
    calls = [tc for m in fixed for tc in (m.get("tool_calls") or [])]
    raw = [tc["function"]["arguments"] for tc in calls
           if isinstance(tc["function"]["arguments"], dict) and "_raw" in tc["function"]["arguments"]]
    assert raw and raw[0]["_raw"].startswith("*** Begin Patch")
    assert len(precompute.COERCED_ARGS) == 1


def test_fast_mask_matches_prefix_oracle(precompute, conv):
    """The cheap mask must equal the expensive reference on our shapes.

    Loads the guard-stripped tokenizer, i.e. exactly what the tool uses: the
    continuation case legitimately has no user turn.
    """
    stripped = precompute.load_tokenizer(
        str(DATA / "tokenizer.json.resolved"),
        str(DATA / "chat_template.jinja"),
        str(DATA / "tokenizer_config.json"),
        strip_user_guard=True,
    )
    for make in (conv(with_user=True), conv(with_user=False),
                 conv(with_user=True, bad_args=True)):
        msgs = precompute.fix_tool_args(make["messages"])
        ids = precompute.render(stripped, msgs, None, 4096)
        fast = precompute.mask_fast(stripped, msgs, None, 4096, ids)
        slow = precompute.mask_by_prefix(stripped, msgs, None, 4096, ids)
        assert fast == slow, "fast mask diverged from the prefix-diff oracle"
        assert sum(fast) > 0


def test_artifact_round_trip_and_determinism(tmp_path, synth_jsonl):
    """Two runs agree byte for byte; labels are -100 exactly off the mask."""
    first = _run(tmp_path, synth_jsonl)
    second = _run(tmp_path, synth_jsonl)
    assert (first / "train.bin").read_bytes() == (second / "train.bin").read_bytes()

    stats = json.loads((first / "stats.json").read_text())
    index = json.loads((first / "index.json").read_text())
    assert stats["examples"] == 4
    assert stats["examples_skipped"] == 0, stats.get("skip_reasons")
    assert stats["examples_written"] == 4
    assert stats["non_json_args_coerced"] >= 2
    assert stats["mask_mode"] == "fast"
    assert (first / "chat_template_training.jinja").exists()

    blob = (first / "train.bin").read_bytes()
    for entry in index:
        off = entry["offset"]
        (n_ids,) = struct.unpack_from("<i", blob, off)
        off += 4
        ids = struct.unpack_from("<%di" % n_ids, blob, off)
        off += 4 * n_ids
        (n_lab,) = struct.unpack_from("<i", blob, off)
        off += 4
        labels = struct.unpack_from("<%di" % n_lab, blob, off)
        assert n_ids == n_lab == entry["n"]
        supervised = [(idx, lab) for idx, lab in enumerate(labels) if lab != -100]
        assert supervised, "every written example needs at least one trained token"
        for idx, lab in supervised:
            assert lab == ids[idx], "labels must equal ids where supervised"
        assert entry["supervised"] == len(supervised)

import json

import pytest


def prompt(prompt_id="p1", choices=None, **extra):
    return {
        "id": prompt_id,
        "system": "Choose one opaque ID.",
        "user": "The externally controlled catalog is available.",
        "choices": choices or ["o000", "o001"],
        **extra,
    }


def test_candidate_response_is_canonical_and_value_free(hfchoice):
    assert hfchoice.candidate_response("o017") == (
        '{"choice":"o017","format":"tuzing-slot-choice-v1"}'
    )


def test_load_prompts_validates_bounds_and_preserves_metadata(tmp_path, hfchoice):
    path = tmp_path / "prompts.jsonl"
    rows = [prompt("case::current::00", group="status", case_id="case-1", tier="E5"),
            prompt("p2", ["o010", "o011", "o012"])]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert hfchoice.load_prompts(path) == rows


@pytest.mark.parametrize("rows,error", [
    ([prompt(), prompt()], "duplicate IDs"),
    ([prompt(choices=["o000", "o000"])], "duplicate IDs"),
    ([prompt(choices=["bad choice", "o001"])], "invalid ID"),
    ([prompt(extra="not allowed")], "unknown keys"),
    ([{"id": "p1", "system": "s", "user": "u"}], "missing keys"),
])
def test_load_prompts_fails_closed(tmp_path, hfchoice, rows, error):
    path = tmp_path / "bad.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        hfchoice.load_prompts(path)


def test_rank_choice_scores_uses_sum_logprob_and_stable_tie_break(hfchoice):
    ranked, margin = hfchoice.rank_choice_scores([
        {"choice": "o002", "sum_logprob": -3.0},
        {"choice": "o001", "sum_logprob": -1.0},
        {"choice": "o000", "sum_logprob": -1.0},
    ])
    assert [row["choice"] for row in ranked] == ["o000", "o001", "o002"]
    assert margin == 0.0


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -float("inf")])
def test_rank_rejects_nonfinite_scores(hfchoice, score):
    with pytest.raises(ValueError, match="finite"):
        hfchoice.rank_choice_scores([{"choice": "o000", "sum_logprob": score}])


@pytest.mark.parametrize("content,error", [
    ('{"id":"one","id":"two"}', "duplicate JSON key"),
    ('{"id":NaN}', "non-finite JSON constant"),
    ("\n  \n", "empty"),
    ('{"id":', "invalid JSON"),
])
def test_json_parse_is_strict(tmp_path, hfchoice, content, error):
    path = tmp_path / "input.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        hfchoice.load_prompts(path)


@pytest.mark.parametrize("limit,value,error", [
    ("MAX_INPUT_BYTES", 8, "byte limit"),
    ("MAX_LINE_BYTES", 8, "byte limit"),
    ("MAX_PROMPTS", 1, "rows"),
    ("MAX_SEQUENCES", 3, "candidate sequences"),
])
def test_input_limits_fail_before_unbounded_loading(tmp_path, monkeypatch, hfchoice,
                                                   limit, value, error):
    path = tmp_path / "input.jsonl"
    path.write_text("\n".join(json.dumps(prompt(x)) for x in ("a", "b")))
    monkeypatch.setattr(hfchoice, limit, value)
    with pytest.raises(ValueError, match=error):
        hfchoice.load_prompts(path)


class ToyTokenizer:
    def __init__(self, mode="ok"):
        self.mode = mode

    def apply_chat_template(self, messages, **kwargs):
        if kwargs["add_generation_prompt"]:
            return {"input_ids": [] if self.mode == "empty" else [1, 2]}
        choice = json.loads(messages[-1]["content"])["choice"]
        full = [1, 2, 3, 4]
        if self.mode == "unequal" and choice == "o001":
            full.append(5)
        elif self.mode == "mismatch":
            full[0] = 6
        elif self.mode == "no-answer":
            full = [1, 2]
        return {"input_ids": full}


def test_prepare_samples_has_exact_answer_boundary(hfchoice):
    samples, maximum = hfchoice.prepare_samples([prompt()], ToyTokenizer(), 4)
    assert maximum == 4
    assert [row["prompt_len"] for row in samples] == [2, 2]
    assert [row["choice"] for row in samples] == ["o000", "o001"]


@pytest.mark.parametrize("mode,limit,error", [
    ("ok", 3, "exceeds --max-tokens"),
    ("empty", 4, "prefix is empty"),
    ("mismatch", 4, "prefix mismatch"),
    ("no-answer", 4, "no assistant tokens"),
    ("unequal", 5, "unequal assistant lengths"),
])
def test_token_preflight_rejects_unsafe_samples(hfchoice, mode, limit, error):
    with pytest.raises(ValueError, match=error):
        hfchoice.prepare_samples([prompt()], ToyTokenizer(mode), limit)


def test_total_token_budget(hfchoice, monkeypatch):
    monkeypatch.setattr(hfchoice, "MAX_TOKEN_IDS", 7)
    with pytest.raises(ValueError, match="candidate tokens exceed"):
        hfchoice.prepare_samples([prompt()], ToyTokenizer(), 4)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_answer_only_scores_match_full_tensor_formula(hfchoice, dtype):
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(73)
    logits = torch.randn(2, 7, 11, generator=gen).to(getattr(torch, dtype))
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7], [3, 4, 5, 6, 0, 0, 0]])
    batch = [
        {"id": "a", "choice": "o000", "input_ids": ids[0].tolist(), "prompt_len": 5},
        {"id": "b", "choice": "o001", "input_ids": ids[1, :4].tolist(), "prompt_len": 2},
    ]
    # Unused prefix and padding positions must not contribute, even if non-finite.
    logits[0, :4] = float("nan")
    logits[1, 4:] = float("nan")
    whole = torch.log_softmax(logits.float(), dim=-1)
    result = hfchoice.score_batch(logits, ids, batch)
    for i, row in enumerate(batch):
        start, end = row["prompt_len"], len(row["input_ids"])
        reference = whole[i, torch.arange(start - 1, end - 1), ids[i, start:end]]
        assert result[i]["sum_logprob"] == float(reference.sum())
        assert result[i]["mean_logprob"] == float(reference.mean())
        assert result[i]["response_tokens"] == end - start


def test_answer_scores_reject_nonfinite_model_output(hfchoice):
    torch = pytest.importorskip("torch")
    logits = torch.full((1, 4, 8), float("nan"))
    ids = torch.tensor([[1, 2, 3, 4]])
    batch = [{"id": "a", "choice": "o000", "input_ids": [1, 2, 3, 4], "prompt_len": 2}]
    with pytest.raises(ValueError, match="non-finite model scores"):
        hfchoice.score_batch(logits, ids, batch)

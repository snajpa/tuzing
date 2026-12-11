"""Tests for train/train.py's data path.

The trainer is loaded as a module (it has an ``if __name__ == "__main__"``
guard), so this exercises the real ChatSFT/collate code the rented run uses -
masking, the cache path, and padding - without needing a GPU.
"""
import json
import pytest


def test_reviewed_last_target_does_not_train_on_earlier_mistake(trainer, tokenizer, tmp_path):
    messages = [{"role": "system", "content": "Follow corrections."},
                {"role": "user", "content": "What is the scope?"},
                {"role": "assistant", "content": "WRONG: publish immediately."},
                {"role": "user", "content": "Correction: research only; no publication."},
                {"role": "assistant", "content": "Research only; publication is held."}]
    path = tmp_path / "reviewed.jsonl"
    path.write_text(json.dumps({"messages": messages, "tools": [], "loss_scope": "last_assistant"}) + "\n")
    ds = trainer.ChatSFT(str(path), tokenizer, None, seq_len=4096)
    item = ds[0]
    start = len(ds._render(messages[:-1], tools=[]))
    assert all(x == -100 for x in item["labels"][:start])
    assert item["labels"][start:] == item["input_ids"][start:]
    assert start < len(item["labels"])


def test_reviewed_target_never_silently_truncates(trainer, tokenizer, tmp_path):
    path = tmp_path / "long.jsonl"
    path.write_text(json.dumps({"messages": [{"role": "user", "content": "context " * 200},
                                            {"role": "assistant", "content": "target"}],
                                "loss_scope": "last_assistant"}))
    with pytest.raises(ValueError, match="truncated"):
        trainer.ChatSFT(str(path), tokenizer, None, seq_len=16)


def test_reviewed_precompute_matches_training_target_mask(trainer, precompute, tokenizer, tmp_path):
    messages = [{"role": "user", "content": "Earlier question."},
                {"role": "assistant", "content": "Old answer."},
                {"role": "user", "content": "Now correct it."},
                {"role": "assistant", "content": "Corrected answer."}]
    path = tmp_path / "row.jsonl"
    path.write_text(json.dumps({"messages": messages, "tools": [], "loss_scope": "last_assistant"}))
    ds = trainer.ChatSFT(str(path), tokenizer, None, seq_len=4096)
    ids, mask = precompute.encode(ds.tok, messages, [], 4096, last_only=True)
    assert ids == ds[0]["input_ids"]
    assert [i if m else -100 for i, m in zip(ids, mask)] == ds[0]["labels"]


def test_missing_target_cannot_turn_into_prompt_supervision(trainer, tokenizer, tmp_path):
    path = tmp_path / "no-target.jsonl"
    path.write_text(json.dumps({"messages": [{"role": "user", "content": "Just context"}]}))
    with pytest.raises(ValueError, match="missing or truncated"):
        trainer.ChatSFT(str(path), tokenizer, None, seq_len=4096)

import pytest


def test_supervision_is_assistant_only(trainer, tokenizer, synth_jsonl):
    ds = trainer.ChatSFT(str(synth_jsonl), tokenizer, None, seq_len=4096, cache=True)
    assert len(ds) == 4
    for idx in range(len(ds)):
        item = ds[idx]
        ids, labels = item["input_ids"], item["labels"]
        assert len(ids) == len(labels) == len(item["attention_mask"])
        supervised = [(i, l) for i, l in enumerate(labels) if l != -100]
        assert supervised, "example %d has no supervision (would be a NaN loss)" % idx
        for i, l in supervised:
            assert l == ids[i]


def test_cache_and_lazy_paths_agree(trainer, tokenizer, synth_jsonl):
    cached = trainer.ChatSFT(str(synth_jsonl), tokenizer, None, seq_len=4096, cache=True)
    lazy = trainer.ChatSFT(str(synth_jsonl), tokenizer, None, seq_len=4096, cache=False)
    for idx in range(len(cached)):
        assert cached[idx] == lazy[idx], "cached path diverged from the lazy path"


def test_tools_schema_renders(trainer, tokenizer, synth_jsonl, tools):
    """The tool catalog must render; the real run trains with it."""
    ds = trainer.ChatSFT(str(synth_jsonl), tokenizer, tools, seq_len=4096, cache=True)
    item = ds[0]
    assert len(item["input_ids"]) > 0
    assert any(l != -100 for l in item["labels"])


def test_cli_surface_exposes_single_gpu_options():
    """--shard none / --dtype are what make an older single GPU usable."""
    import subprocess
    import sys as _sys

    from conftest import REPO

    out = subprocess.run([_sys.executable, str(REPO / "train" / "train.py"), "--help"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-400:]
    for flag in ("--shard", "--dtype", "--optim", "--seq-len", "--limit",
                 "--no-final-save", "--preference-data", "--dpo-beta",
                 "--dpo-sft-weight", "--reference-cache",
                 "--reference-cache-key", "--fp32-master-weights", "--masked-sft-loss",
                 "--sequential-preference-backward"):
        assert flag in out.stdout, "missing CLI flag %s" % flag
    assert "--tokens" in out.stdout, "missing --tokens (precomputed corpus reader)"


def test_token_sft_reads_the_precomputed_layout(trainer, tmp_path):
    """--tokens must reproduce exactly what bin/tuzing-precompute-tokens.py wrote."""
    import struct

    ids = [11, 12, 13, 14, 15]
    labels = [-100, -100, 13, 14, 15]
    blob = tmp_path / "train.bin"
    with blob.open("wb") as fh:
        fh.write(struct.pack("<i", len(ids)))
        fh.write(struct.pack("<%di" % len(ids), *ids))
        fh.write(struct.pack("<i", len(labels)))
        fh.write(struct.pack("<%di" % len(labels), *labels))
    (tmp_path / "index.json").write_text(
        json.dumps([{"i": 0, "offset": 0, "n": len(ids), "supervised": 3}]))

    truncated = trainer.TokenSFT(str(blob), str(tmp_path / "index.json"), 4, limit=0)[0]
    assert truncated["input_ids"] == ids[:4], "the reader must honour --seq-len"
    assert truncated["labels"] == labels[:4]
    assert truncated["attention_mask"] == [1] * 4

    full = trainer.TokenSFT(str(blob), str(tmp_path / "index.json"), 8192, limit=0)[0]
    assert full["input_ids"] == ids and full["labels"] == labels, "no truncation when it fits"


def test_token_sft_drops_examples_without_supervision(trainer, tmp_path):
    """An all -100 row would make the loss NaN, so it must never reach the loader."""
    import struct

    blob = tmp_path / "train.bin"
    with blob.open("wb") as fh:
        ids = [1, 2, 3]
        fh.write(struct.pack("<i", len(ids)))
        fh.write(struct.pack("<%di" % len(ids), *ids))
        fh.write(struct.pack("<i", len(ids)))
        fh.write(struct.pack("<%di" % len(ids), -100, -100, -100))  # no supervision
        ids2 = [4, 5]
        fh.write(struct.pack("<i", len(ids2)))
        fh.write(struct.pack("<%di" % len(ids2), *ids2))
        fh.write(struct.pack("<i", len(ids2)))
        fh.write(struct.pack("<%di" % len(ids2), -100, 5))
    (tmp_path / "index.json").write_text(json.dumps([
        {"i": 0, "offset": 0, "n": 3, "supervised": 0},
        {"i": 1, "offset": 32, "n": 2, "supervised": 1},
    ]))

    ds = trainer.TokenSFT(str(blob), str(tmp_path / "index.json"), 8192, limit=0)
    assert len(ds) == 1, "the unsupervised example must be dropped, not trained on"
    assert ds[0]["input_ids"] == [4, 5] and ds[0]["labels"] == [-100, 5]


def test_collate_pads_labels_and_attention(trainer, tokenizer, synth_jsonl):
    ds = trainer.ChatSFT(str(synth_jsonl), tokenizer, None, seq_len=4096, cache=True)
    batch = [ds[0], ds[1]]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    out = trainer.collate(batch, pad_id)
    width = max(len(batch[0]["input_ids"]), len(batch[1]["input_ids"]))
    for i in range(2):
        ids, labels, attn = (out["input_ids"][i].tolist(),
                             out["labels"][i].tolist(),
                             out["attention_mask"][i].tolist())
        assert len(ids) == width and len(labels) == width and len(attn) == width
        padded = width - len(batch[i]["input_ids"])
        if padded:
            assert attn[-padded:] == [0] * padded
            assert labels[-padded:] == [-100] * padded
            assert ids[-padded:] == [pad_id] * padded
    assert (out["input_ids"].shape == out["labels"].shape
            == out["attention_mask"].shape)


def test_preference_dataset_and_collate(trainer, tokenizer, tmp_path):
    path = tmp_path / "preferences.jsonl"
    row = {
        "format": "tuzing-document-preference-v1",
        "id": "pair-1",
        "messages": [
            {"role": "system", "content": "Return JSON."},
            {"role": "user", "content": "Which state is current?"},
        ],
        "chosen": '{"answer":"current state","response_mode":"document_work"}',
        "rejected": '{"answer":"old history","response_mode":"direct"}',
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    ds = trainer.PreferenceDataset(str(path), tokenizer, None, seq_len=4096, cache=True)
    assert len(ds) == 1
    for branch in ("chosen", "rejected"):
        item = ds[0][branch]
        assert any(label != -100 for label in item["labels"])
        assert len(item["input_ids"]) == len(item["labels"])
    ds.set_reference([(-10.0, -14.0)])
    out = trainer.preference_collate([ds[0]], tokenizer.pad_token_id or 0)
    assert out["reference_chosen_logp"].tolist() == [-10.0]
    assert out["reference_rejected_logp"].tolist() == [-14.0]
    assert out["chosen_input_ids"].shape[0] == out["rejected_input_ids"].shape[0] == 1


def test_dpo_objective_rewards_a_better_policy_margin(trainer):
    import torch

    reference_chosen = torch.tensor([-10.0])
    reference_rejected = torch.tensor([-12.0])
    baseline = trainer.dpo_losses(
        torch.tensor([-10.0]), torch.tensor([-12.0]),
        reference_chosen, reference_rejected, beta=0.1)
    improved = trainer.dpo_losses(
        torch.tensor([-8.0]), torch.tensor([-13.0]),
        reference_chosen, reference_rejected, beta=0.1)
    assert improved.item() < baseline.item()
    logits = trainer.dpo_logits(
        torch.tensor([-8.0]), torch.tensor([-13.0]),
        reference_chosen, reference_rejected, beta=0.1)
    assert logits.item() == pytest.approx(0.3)


def test_metric_logging_averages_the_full_accumulation_window(trainer):
    averaged = trainer.mean_metrics({"loss": 3.0, "pref_acc": 2.0}, 4)
    assert averaged == {"loss": 0.75, "pref_acc": 0.5}
    with pytest.raises(ValueError, match="positive"):
        trainer.mean_metrics({}, 0)


def test_response_logps_ignore_prompt_tokens(trainer):
    import torch

    logits = torch.zeros((1, 4, 5))
    labels = torch.tensor([[-100, -100, 2, 3]])
    logits[0, 1, 2] = 5.0
    logits[0, 2, 3] = 5.0
    good = trainer.response_logps(logits, labels)
    logits[0, 1, 2] = -5.0
    bad = trainer.response_logps(logits, labels)
    assert good.item() > bad.item()


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_response_logps_and_anchor_match_full_ce_and_gradients(trainer, dtype_name):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(81)
    dtype = getattr(torch, dtype_name)
    labels = torch.tensor([[-100, -100, 3, 4, 2],
                           [-100, 2, -100, -100, 0]])
    actual_logits = torch.randn(2, 5, 7, dtype=dtype, requires_grad=True)
    reference_logits = actual_logits.detach().clone().requires_grad_(True)
    actual = trainer.response_logps(actual_logits, labels)
    full_nll = F.cross_entropy(reference_logits[:, :-1, :].float().transpose(1, 2),
                               labels[:, 1:], ignore_index=-100, reduction="none")
    reference = -full_nll.sum(dim=-1)
    assert torch.allclose(actual, reference, atol=2e-6, rtol=2e-6)
    anchor = trainer.mean_response_nll(actual, labels)
    full_anchor = full_nll.sum() / labels[:, 1:].ne(-100).sum()
    assert torch.allclose(anchor, full_anchor, atol=2e-6, rtol=2e-6)
    (actual.sum() + .2 * anchor).backward()
    (reference.sum() + .2 * full_anchor).backward()
    tolerance = 2e-5 if dtype == torch.float32 else 0.008
    assert torch.allclose(actual_logits.grad, reference_logits.grad,
                          atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_anchored_dpo_matches_full_ce_value_and_both_branch_gradients(trainer, dtype_name):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(82)
    dtype = getattr(torch, dtype_name)
    chosen_labels = torch.tensor([[-100, -100, 2, 3, 1],
                                  [-100, 1, -100, -100, 0]])
    rejected_labels = torch.tensor([[-100, -100, 3, 1, -100],
                                    [-100, 4, 0, 2, 1]])
    chosen = torch.randn(2, 5, 7, dtype=dtype, requires_grad=True)
    rejected = torch.randn(2, 5, 7, dtype=dtype, requires_grad=True)
    ref_chosen = chosen.detach().clone().requires_grad_(True)
    ref_rejected = rejected.detach().clone().requires_grad_(True)
    reference_chosen_logp = torch.tensor([-8.0, -7.0])
    reference_rejected_logp = torch.tensor([-6.0, -10.0])
    pc = trainer.response_logps(chosen, chosen_labels)
    pr = trainer.response_logps(rejected, rejected_labels)
    actual = trainer.dpo_losses(pc, pr, reference_chosen_logp,
                                reference_rejected_logp, beta=.1).mean()
    actual = actual + .2 * trainer.mean_response_nll(pc, chosen_labels)
    cnll = F.cross_entropy(ref_chosen[:, :-1, :].float().transpose(1, 2),
                           chosen_labels[:, 1:], ignore_index=-100, reduction="none")
    rnll = F.cross_entropy(ref_rejected[:, :-1, :].float().transpose(1, 2),
                           rejected_labels[:, 1:], ignore_index=-100, reduction="none")
    expected = trainer.dpo_losses(-cnll.sum(-1), -rnll.sum(-1),
                                  reference_chosen_logp, reference_rejected_logp,
                                  beta=.1).mean()
    expected = expected + .2 * cnll.sum() / chosen_labels[:, 1:].ne(-100).sum()
    assert torch.allclose(actual, expected, atol=2e-6, rtol=2e-6)
    actual.backward()
    expected.backward()
    tolerance = 2e-5 if dtype == torch.float32 else 0.008
    for a, b in ((chosen, ref_chosen), (rejected, ref_rejected)):
        assert torch.allclose(a.grad, b.grad, atol=tolerance, rtol=tolerance)


def test_response_logps_select_before_vocabulary_ce(trainer, monkeypatch):
    import torch

    original = trainer.F.cross_entropy
    seen = []

    def observe(logits, labels, **kwargs):
        seen.append((tuple(logits.shape), tuple(labels.shape), logits.dtype))
        return original(logits, labels, **kwargs)

    monkeypatch.setattr(trainer.F, "cross_entropy", observe)
    logits = torch.randn(2, 5, 7, requires_grad=True)
    labels = torch.tensor([[-100, -100, 2, -100, 3],
                           [-100, -100, -100, -100, -100]])
    result = trainer.response_logps(logits, labels)
    assert seen == [((2, 7), (2,), torch.float32)]
    assert result.shape == (2,) and result[1].item() == 0
    result.sum().backward()
    assert torch.count_nonzero(logits.grad[1]).item() == 0


def test_empty_response_logps_are_zero_but_anchor_rejects_them(trainer):
    import torch

    logits = torch.randn(2, 4, 7, requires_grad=True)
    labels = torch.full((2, 4), -100)
    result = trainer.response_logps(logits, labels)
    assert result.tolist() == [0, 0]
    result.sum().backward()
    assert torch.count_nonzero(logits.grad).item() == 0
    with pytest.raises(ValueError, match="supervised"):
        trainer.mean_response_nll(result, labels)


@pytest.mark.parametrize("dropout", [0.0, 0.35])
@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
@pytest.mark.parametrize("checkpointed", [False, True])
def test_sequential_preference_matches_joint_gradients_and_rng(trainer, dropout, dtype_name, checkpointed):
    import copy
    from types import SimpleNamespace
    import torch
    from torch.utils.checkpoint import checkpoint

    class TinyPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(9, 6)
            self.dropout = torch.nn.Dropout(dropout)
            self.head = torch.nn.Linear(6, 9)
            self.grad_enabled_forward_calls = []

        def forward(self, input_ids, attention_mask):
            self.grad_enabled_forward_calls.append(torch.is_grad_enabled())
            hidden = self.embed(input_ids)
            block = lambda x: self.head(self.dropout(x))
            logits = checkpoint(block, hidden, use_reentrant=False) if checkpointed else block(hidden)
            return SimpleNamespace(logits=logits)

    torch.manual_seed(83)
    dtype = getattr(torch, dtype_name)
    joint = TinyPolicy().to(dtype=dtype).train()
    sequential = copy.deepcopy(joint)
    chosen = {"input_ids": torch.tensor([[1, 2, 3, 4, 5], [2, 1, 4, 3, 0]]),
              "labels": torch.tensor([[-100, -100, 3, 4, 5], [-100, 1, -100, -100, 0]]),
              "attention_mask": torch.ones(2, 5, dtype=torch.long)}
    rejected = {"input_ids": torch.tensor([[1, 2, 7, 6], [2, 1, 8, 7]]),
                "labels": torch.tensor([[-100, -100, 7, 6], [-100, 1, 8, -100]]),
                "attention_mask": torch.ones(2, 4, dtype=torch.long)}
    reference_chosen = torch.tensor([-6.0, -5.0])
    reference_rejected = torch.tensor([-4.0, -7.0])
    beta, anchor, scale = .1, .2, 1 / 8
    # Include existing accumulated gradients: the helper must add, not replace.
    for a, b in zip(joint.parameters(), sequential.parameters()):
        a.grad = torch.full_like(a, .01)
        b.grad = a.grad.clone()
    start_rng = torch.get_rng_state().clone()
    pc = trainer.response_logps(joint(**{k: v for k, v in chosen.items() if k != "labels"}).logits,
                                chosen["labels"])
    pr = trainer.response_logps(joint(**{k: v for k, v in rejected.items() if k != "labels"}).logits,
                                rejected["labels"])
    loss = trainer.dpo_losses(pc, pr, reference_chosen, reference_rejected, beta).mean()
    loss = loss + anchor * trainer.mean_response_nll(pc, chosen["labels"])
    (loss * scale).backward()
    end_rng = torch.get_rng_state().clone()
    torch.set_rng_state(start_rng)
    metrics = trainer.sequential_preference_backward(
        sequential, chosen, rejected, reference_chosen, reference_rejected,
        beta, anchor, scale, torch.device("cpu"), dtype)
    assert metrics["loss"] == pytest.approx(loss.item(), rel=2e-6, abs=2e-6)
    assert sequential.grad_enabled_forward_calls == [True, True, True, True]
    assert torch.equal(torch.get_rng_state(), end_rng)
    tolerance = 3e-6 if dtype == torch.float32 else .001
    for a, b in zip(joint.parameters(), sequential.parameters()):
        assert torch.allclose(a.grad, b.grad, atol=tolerance, rtol=.01)


def test_sequential_preference_rejects_mutable_training_state(trainer):
    import torch

    model = torch.nn.Sequential(torch.nn.BatchNorm1d(3)).train()
    with pytest.raises(ValueError, match="BatchNorm"):
        trainer.sequential_preference_backward(
            model, {}, {}, torch.tensor([0.]), torch.tensor([0.]),
            .1, .2, 1., torch.device("cpu"), torch.float32)


def test_sequential_preference_rejects_probe_replay_mismatch(trainer):
    from types import SimpleNamespace
    import torch

    class StatefulPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(.3))
            self.calls = 0

        def forward(self, input_ids, attention_mask):
            self.calls += 1
            logits = self.scale * self.calls * torch.arange(5, dtype=torch.float32)
            return SimpleNamespace(logits=logits.expand(*input_ids.shape, 5))

    model = StatefulPolicy()
    batch = {"input_ids": torch.tensor([[1, 2, 3]]),
             "labels": torch.tensor([[-100, 2, 3]]),
             "attention_mask": torch.ones(1, 3, dtype=torch.long)}
    with pytest.raises(ValueError, match="replay differs"):
        trainer.sequential_preference_backward(
            model, batch, batch, torch.tensor([-4.]), torch.tensor([-5.]),
            .1, .2, 1., torch.device("cpu"), torch.float32)
    assert model.scale.grad is None


def test_sequential_preference_flag_rejects_sft_before_launch(trainer):
    import subprocess
    import sys
    from conftest import REPO

    result = subprocess.run([sys.executable, str(REPO / "train/train.py"),
                             "--model", "not-loaded", "--data", "not-read",
                             "--out", "not-created", "--shard", "none",
                             "--sequential-preference-backward"],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "requires --preference-data and --shard none" in result.stderr


def test_reference_cache_round_trip_and_rejects_stale_metadata(trainer, tmp_path):
    data = tmp_path / "pairs.jsonl"
    tools = tmp_path / "tools.json"
    data.write_text('{"id":"a"}\n', encoding="utf-8")
    tools.write_text('[]\n', encoding="utf-8")

    class Tokenizer:
        chat_template = "template"
        special_tokens_map = {"eos_token": "<eos>"}

        def __len__(self):
            return 17

    metadata = trainer.reference_cache_metadata(
        str(data), str(tools), "model-sha", Tokenizer(), 5120, 0, 2)
    cache = tmp_path / "reference.json"
    values = [(-10.25, -14.5), (-7.0, -8.0)]
    trainer.save_reference_cache(str(cache), metadata, values)
    assert trainer.load_reference_cache(str(cache), metadata) == values
    stale = dict(metadata, model_key="different-model")
    with pytest.raises(ValueError, match="model_key"):
        trainer.load_reference_cache(str(cache), stale)


@pytest.mark.parametrize("dtype", ["bf16", "fp16", "fp32"])
def test_training_precision_keeps_legacy_storage_by_default(trainer, dtype):
    config = trainer.training_precision(dtype)
    assert config["compute_dtype"] == config["parameter_dtype"]
    assert config["autocast_cache_enabled"] is True


def test_fp32_master_storage_retains_small_updates(trainer):
    import torch
    from transformers.optimization import Adafactor

    config = trainer.training_precision("bf16", True)
    assert config["compute_dtype"] == torch.bfloat16
    assert config["parameter_dtype"] == torch.float32
    assert config["autocast_cache_enabled"] is False
    # Start from the exact same BF16-representable value. The persistent FP32
    # parameter must accumulate updates too small for each BF16 rounding step.
    initial = torch.full((8, 8), 0.01, dtype=torch.bfloat16)
    master = torch.nn.Parameter(initial.to(config["parameter_dtype"]))
    low = torch.nn.Parameter(initial.clone())
    for parameter in (master, low):
        optimizer = Adafactor([parameter], lr=4e-7, scale_parameter=False,
                              relative_step=False, warmup_init=False)
        for _ in range(32):
            parameter.grad = torch.full_like(parameter, 0.01)
            optimizer.step()
    assert torch.equal(low.detach(), initial)
    assert torch.all(master.detach() < initial.float())
    # Bound accumulated FP32 roundoff, rather than demanding exact decimal updates.
    tolerance = 32 * torch.finfo(torch.float32).eps * float(initial.max())
    assert torch.allclose(master.detach(), initial.float() - 32 * 4e-7,
                          atol=tolerance, rtol=0)
    assert master.grad.dtype == torch.float32


@pytest.mark.parametrize("dtype", ["fp16", "fp32", "invalid"])
def test_fp32_master_rejects_unsupported_compute_precision(trainer, dtype):
    with pytest.raises(ValueError):
        trainer.training_precision(dtype, True)


def test_reference_cache_rejects_changed_execution_precision(trainer, tokenizer, synth_jsonl, tmp_path):
    metadata = trainer.reference_cache_metadata(
        data_path=str(synth_jsonl), tools_path=None, model_key="model",
        tokenizer=tokenizer, seq_len=128, limit=0, rows=1,
        execution={"parameter_dtype": "bf16", "compute_dtype": "bf16", "micro_batch": 1})
    path = tmp_path / "reference.json"
    trainer.save_reference_cache(str(path), metadata, [(0.0, -1.0)])
    assert trainer.load_reference_cache(str(path), metadata) == [(0.0, -1.0)]
    changed = dict(metadata, execution=dict(metadata["execution"], parameter_dtype="fp32"))
    with pytest.raises(ValueError, match="execution"):
        trainer.load_reference_cache(str(path), changed)


@pytest.mark.parametrize("flags", [
    ["--dtype", "fp16", "--shard", "none"],
    ["--dtype", "bf16", "--shard", "fsdp"],
    ["--dtype", "bf16", "--shard", "none", "--lora-r", "4"],
])
def test_master_precision_cli_rejects_invalid_modes_before_loading(flags):
    import subprocess
    import sys
    from conftest import REPO

    result = subprocess.run([
        sys.executable, str(REPO / "train/train.py"), "--model", "unused",
        "--data", "unused", "--out", "unused", "--fp32-master-weights", *flags,
    ], capture_output=True, text=True)
    assert result.returncode == 2
    assert "--fp32-master-weights" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_masked_causal_loss_matches_full_ce_and_gradients(trainer, dtype_name):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(17)
    values = torch.randn(2, 7, 13, dtype=getattr(torch, dtype_name))
    masked = values.clone().requires_grad_()
    full = values.clone().requires_grad_()
    labels = torch.tensor([[-100, -100, 2, 5, 7, -100, -100],
                           [-100, -100, -100, 4, 1, 9, 3]])
    actual = trainer.masked_causal_loss(masked, labels)
    expected = F.cross_entropy(full[:, :-1].float().reshape(-1, 13),
                               labels[:, 1:].reshape(-1), ignore_index=-100)
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)
    actual.backward()
    expected.backward()
    assert torch.allclose(masked.grad, full.grad, atol=1e-6, rtol=1e-6)
    assert torch.count_nonzero(masked.grad[:, -1]) == 0


def test_masked_causal_loss_rejects_empty_shifted_supervision(trainer):
    import torch

    logits = torch.zeros(1, 3, 5)
    with pytest.raises(ValueError, match="supervised next-token"):
        trainer.masked_causal_loss(logits, torch.tensor([[1, -100, -100]]))

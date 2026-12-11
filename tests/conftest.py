"""Shared test fixtures: repo paths, script loaders, synthetic SFT data.

Hermetic by design: the tokenizer/template/tools checked into data/sft/ are used
directly, so no test touches the network or the 38 MB corpus.
"""
import importlib.util
import json
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
BIN = REPO / "bin"
DATA = REPO / "data" / "sft"


def load_script(path, name):
    """Import a hyphenated, extension-less script by path."""
    from importlib.machinery import SourceFileLoader

    loader = SourceFileLoader(name, str(pathlib.Path(path)))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def precompute():
    return load_script(BIN / "tuzing-precompute-tokens.py", "tz_precompute")


@pytest.fixture(scope="session")
def trainer():
    return load_script(REPO / "train" / "train.py", "tz_train")


@pytest.fixture(scope="session")
def evalrun():
    return load_script(BIN / "tuzing-eval-run", "tz_evalrun")


@pytest.fixture(scope="session")
def tracegen():
    return load_script(BIN / "tuzing-trace-gen.py", "tz_tracegen")


@pytest.fixture(scope="session")
def tracecheck():
    return load_script(BIN / "tuzing-trace-check.py", "tz_tracecheck")


@pytest.fixture(scope="session")
def tracemrg():
    return load_script(BIN / "tuzing-build-sft-traces.py", "tz_tracemrg")


@pytest.fixture(scope="session")
def doccorpus():
    return load_script(BIN / "tuzing-doc-corpus.py", "tz_doccorpus")


@pytest.fixture(scope="session")
def doceval():
    return load_script(BIN / "tuzing-doc-eval.py", "tz_doceval")


@pytest.fixture(scope="session")
def preference_builder():
    return load_script(BIN / "tuzing-preference-pairs.py", "tz_preference_builder")


@pytest.fixture(scope="session")
def hfdoceval():
    return load_script(BIN / "tuzing-hf-doc-eval.py", "tz_hfdoceval")


@pytest.fixture(scope="session")
def retriever():
    return load_script(BIN / "tuzing-retrieve-examples.py", "tz_retriever")


@pytest.fixture(scope="session")
def hfchoice():
    return load_script(BIN / "tuzing-hf-choice.py", "tz_hfchoice")


@pytest.fixture(scope="session")
def docbundles():
    return load_script(BIN / "tuzing-doc-bundles.py", "tz_docbundles")


@pytest.fixture(scope="session")
def docgrounded():
    return load_script(BIN / "tuzing-doc-grounded.py", "tz_docgrounded")


@pytest.fixture(scope="session")
def doccompile():
    return load_script(BIN / "tuzing-doc-compile.py", "tz_doccompile")


@pytest.fixture(scope="session")
def writeverify():
    return load_script(BIN / "tuzing-write-verify.py", "tz_writeverify")


@pytest.fixture(scope="session")
def managedrecord():
    return load_script(BIN / "tuzing-managed-record.py", "tz_managedrecord")


@pytest.fixture(scope="session")
def tokenizer():
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast(
        tokenizer_file=str(DATA / "tokenizer.json.resolved"),
        chat_template=(DATA / "chat_template.jinja").read_text(encoding="utf-8"),
    )


@pytest.fixture(scope="session")
def tools():
    return json.loads((DATA / "tools.json").read_text(encoding="utf-8"))


def _conv(with_user=True, bad_args=False):
    """One synthetic conversation shaped like the SFT builder's output."""
    msgs = [{"role": "system", "content": "You are a coding operator."}]
    if with_user:
        msgs.append({"role": "user", "content": "list the files in /tmp"})
    args = ("*** Begin Patch\n*** Update File: /tmp/x\n@@\n-a\n+b" if bad_args
            else '{"cmd": "ls /tmp"}')
    msgs.append({
        "role": "assistant",
        "content": "running it",
        "tool_calls": [{"id": "call_1", "type": "function",
                        "function": {"name": "exec_command", "arguments": args}}],
    })
    msgs.append({"role": "tool", "tool_call_id": "call_1", "content": "/tmp/x"})
    msgs.append({"role": "assistant", "content": "done",
                 "tool_calls": [{"id": "call_2", "type": "function",
                                 "function": {"name": "exec", "arguments": '{"cmd": "pwd"}'}}]})
    return {"messages": msgs}


@pytest.fixture
def conv():
    """Factory for a synthetic conversation (see _conv)."""
    return _conv


@pytest.fixture
def synth_jsonl(tmp_path):
    """A few synthetic examples covering the awkward cases."""
    rows = [
        _conv(with_user=True),
        _conv(with_user=False),                # continuation chunk: no user turn
        _conv(with_user=True, bad_args=True),  # patch body instead of JSON
        _conv(with_user=False, bad_args=True),
    ]
    path = tmp_path / "synth.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return path

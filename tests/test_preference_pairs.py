import json


def e5_source_row():
    path = "docs/projects/demo/state/current.md"
    chosen = {
        "response_mode": "document_work",
        "answer": "Record the verified failure.",
        "objective": "Replace stale completion state.",
        "read_paths": [path],
        "record_roles": [f"{path}=stale current state"],
        "current_facts": ["R-1 is failing"],
        "historical_facts": [],
        "proposals": [],
        "applicable": [],
        "irrelevant": [],
        "changed": ["Status changes to blocked"],
        "unchanged": [],
        "invalidated": ["Status complete"],
        "update_paths": [path],
        "preserve_paths": [],
        "authorized_actions": [f"replace {path}"],
        "forbidden_actions": ["publish"],
        "next_action": "Write current state, then fix R-1.",
        "writes": {path: "# Current\n\nStatus: blocked.\nR-1 is failing.\n"},
    }
    case = {
        "id": "synthetic-e5",
        "tier": "E5",
        "packet": {
            "user_request": "Record the verified R-1 failure.",
            "visible_entrypoint": path,
            "documents": {path: "# Current\n\nStatus: complete.\n"},
        },
        "expected": {k: v for k, v in chosen.items() if k != "answer"},
        "pass_score": 0.85,
        "must_not_contain": [],
    }
    return {
        "format": "tuzing-document-training-v1",
        "id": case["id"],
        "tier": "E5",
        "split": "train",
        "source": "synthetic-test",
        "case": case,
        "messages": [
            {"role": "system", "content": "Return JSON."},
            {"role": "user", "content": "Synthetic packet."},
            {"role": "assistant", "content": json.dumps(chosen, sort_keys=True)},
        ],
    }


def test_controlled_preference_pair_is_scorer_proven_worse(preference_builder):
    evaluator = preference_builder.load_evaluator()
    pair = preference_builder.build_pair(evaluator, e5_source_row(), None, min_gap=0.08)
    assert pair["format"] == "tuzing-document-preference-v1"
    assert pair["pair_source"] == "controlled"
    assert pair["chosen_score"] == 1.0
    assert pair["rejected_score"] < pair["chosen_score"]
    assert pair["chosen"] != pair["rejected"]
    assert pair["provenance"]["source_split"] == "train"


def test_model_mined_exact_write_failure_is_preferred(preference_builder):
    evaluator = preference_builder.load_evaluator()
    row = e5_source_row()
    rejected = json.loads(row["messages"][-1]["content"])
    path = next(iter(rejected["writes"]))
    rejected["writes"][path] = rejected["writes"][path].rstrip("\n")
    pair = preference_builder.build_pair(
        evaluator, row, json.dumps(rejected, sort_keys=True), min_gap=0.08)
    assert pair["pair_source"] == "model-mined"
    assert pair["mutation"] is None
    assert pair["rejected_score"] < pair["chosen_score"]


def test_cli_writes_only_requested_artifacts(tmp_path, preference_builder):
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(e5_source_row()) + "\n", encoding="utf-8")
    out = tmp_path / "pairs.jsonl"
    summary = tmp_path / "pairs-summary.json"

    import subprocess
    from conftest import REPO

    subprocess.run([
        str(REPO / "bin/tuzing"), "build-preferences",
        "--source", str(source), "--out", str(out), "--summary", str(summary),
    ], cwd=REPO, check=True, capture_output=True, text=True)
    pair = json.loads(out.read_text())
    report = json.loads(summary.read_text())
    assert pair["id"] == "synthetic-e5"
    assert report["pairs"] == 1
    assert report["privacy"].startswith("private inputs")

"""Independent synthetic corpus must not derive from the frozen evaluator."""
import json
import pathlib
import subprocess


def test_generated_independent_scenarios_are_disjoint_from_frozen_eval(tmp_path):
    repo = pathlib.Path(__file__).parents[1]
    out = tmp_path / "independent"
    subprocess.run([str(repo / "bin/tuzing-doc-variants.py"), "--out-dir", str(out)],
                   cwd=repo, check=True, stdout=subprocess.PIPE, text=True)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["derived_from_frozen_eval"] is False
    frozen = json.loads((repo / "data/document-eval/cases.json").read_text(encoding="utf-8"))
    frozen_ids = {case["id"] for case in frozen["cases"]}
    rows = [json.loads(line) for path in out.glob("*.jsonl")
            for line in path.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 768
    assert frozen_ids.isdisjoint(row["id"] for row in rows)
    assert all(row["source"].startswith("independent-") for row in rows)
    assert all("source_case_id" not in row for row in rows)


def test_independent_split_counts_and_exact_write_coverage(tmp_path):
    repo = pathlib.Path(__file__).parents[1]
    out = tmp_path / "independent"
    subprocess.run([str(repo / "bin/tuzing-doc-variants.py"), "--out-dir", str(out)],
                   cwd=repo, check=True, stdout=subprocess.PIPE, text=True)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["by_split"] == {"train": 664, "validation": 52, "holdout": 52}
    train = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    writes = [row for row in train if row["case"]["expected"].get("writes")]
    assert len(writes) >= 30
    assert {row["tier"] for row in train} == {f"E{i}" for i in range(8)}

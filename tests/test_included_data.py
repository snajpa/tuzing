import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "data"


def rows(name):
    with (ROOT / name).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def test_fictional_split_ids_and_counts():
    all_ids = set()
    for split, expected in (("train", 664), ("validation", 52), ("holdout", 52)):
        entries = rows(f"independent/{split}.jsonl")
        ids = {row["id"] for row in entries}
        assert len(entries) == len(ids) == expected
        assert all(row["split"] == split for row in entries)
        assert not all_ids.intersection(ids)
        all_ids.update(ids)


def test_curated_data_preserves_loss_scope_without_private_receipts():
    train, starts = rows("native/train.jsonl"), rows("native/holdout-prompts.jsonl")
    assert len({row["id"] for row in train}) == len(train) == 84
    assert len({row["id"] for row in starts}) == len(starts) == 6
    assert {row["source_group"] for row in train}.isdisjoint(
        row["source_group"] for row in starts
    )
    for row in train:
        assert row["split"] == "train"
        assert row["loss_scope"] == "last_assistant"
        assert row["messages"][-1]["role"] == "assistant"
        assert "provenance" not in row


def test_fixtures_match_protected_file_hashes():
    cases = ROOT / "native" / "cases"
    assert {case.name for case in cases.iterdir()} == {"N01", "N02", "N03", "N04", "N06"}
    for case in cases.iterdir():
        rubric = json.loads((case / "rubric.json").read_text(encoding="utf-8"))
        assert rubric["protected_file_hashes"]
        for name, digest in rubric["protected_file_hashes"].items():
            assert hashlib.sha256((case / "seed" / name).read_bytes()).hexdigest() == digest

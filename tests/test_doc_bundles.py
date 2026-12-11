"""Role selection, held-out splits, bounds, and redaction for document bundles."""
import collections
import json
import pathlib

import pytest


def project_tree(tmp_path):
    root = tmp_path / "projects"
    train = root / "alpha"
    (train / "state").mkdir(parents=True)
    (train / "workflows").mkdir()
    (train / "proposals").mkdir()
    (train / "history").mkdir()
    (train / "README.md").write_text(
        "# Alpha\nCurrent: [snapshot](state/current-snapshot.md)\n"
        "Workflow: `workflows/run.md`\n", encoding="utf-8")
    (train / "state/current-snapshot.md").write_text(
        "Current host 172.16.20.4; api_key=abcdefghijklmnop.\nNext: run A1.\n",
        encoding="utf-8")
    (train / "workflows/run.md").write_text("# Run\nVerify A1.\n", encoding="utf-8")
    (train / "proposals/new.md").write_text("# Proposal\nUnapproved.\n", encoding="utf-8")
    (train / "history/2026-09-20.md").write_text("# History\nOld.\n", encoding="utf-8")
    for name in ("beta", "gamma"):
        p = root / name
        p.mkdir()
        (p / "README.md").write_text(f"# {name}\n", encoding="utf-8")
    return root


def split_doc():
    return {
        "format": "tuzing-document-project-splits-v1",
        "train": ["alpha"], "validation": ["beta"], "holdout": ["gamma"],
        "exclude": {},
    }


def test_split_validation_is_project_disjoint_and_complete(tmp_path, docbundles):
    root = project_tree(tmp_path)
    mapping = docbundles.validate_splits(split_doc(), root)
    assert mapping == {"alpha": "train", "beta": "validation", "gamma": "holdout"}

    bad = split_doc()
    bad["holdout"].append("alpha")
    with pytest.raises(ValueError, match="two splits"):
        docbundles.validate_splits(bad, root)

    extra = root / "delta"
    extra.mkdir()
    with pytest.raises(ValueError, match="undeclared projects"):
        docbundles.validate_splits(split_doc(), root)


def test_router_links_and_role_quotas_select_decisive_records(tmp_path, docbundles):
    root = project_tree(tmp_path)
    project = root / "alpha"
    selected, linked = docbundles.select_files(project)
    rel = {p.relative_to(project).as_posix() for p in selected}
    assert "README.md" in rel
    assert "state/current-snapshot.md" in rel
    assert "workflows/run.md" in rel
    assert project / "state/current-snapshot.md" in linked
    assert docbundles.classify_role(project / "state/current-snapshot.md", project) == "current"
    assert docbundles.classify_role(project / "history/2026-09-20.md", project) == "history"


def test_bundle_redacts_secrets_and_retains_source_identity(tmp_path, docbundles):
    root = project_tree(tmp_path)
    redact = docbundles.load_redactor(pathlib.Path(docbundles.__file__).parent)
    bundle = docbundles.build_bundle(root / "alpha", "train", tmp_path, redact, 1000, 10000)
    assert bundle["split"] == "train"
    assert bundle["document_count"] >= 3
    current = next(x for x in bundle["documents"] if x["role"] == "current")
    assert "172.16.20.4" not in current["content"]
    assert "abcdefghijklmnop" not in current["content"]
    assert current["source_sha256"]
    assert bundle["redactions"]["private-ip"] == 1
    assert bundle["redactions"]["secret-assignment"] == 1


def test_bounded_keeps_head_tail_and_identity(docbundles):
    text = "HEAD" + "x" * 1000 + "TAIL"
    out, truncated = docbundles.bounded(text, 100)
    assert truncated
    assert out.startswith("HEAD") and out.endswith("TAIL")
    assert "<<TRUNCATED:" in out and "sha256=" in out

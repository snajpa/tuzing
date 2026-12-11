"""Deterministic construction and verification of model-proposed edits."""
import hashlib
import json
import pathlib
import subprocess
import sys


SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "bin" / "tuzing-write-verify.py"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def plan(path, source, old, new):
    return {
        "format": "tuzing-document-edit-plan-v1",
        "edits": [{
            "path": path,
            "source_sha256": digest(source),
            "operations": [{"op": "replace_exact", "old": old, "new": new}],
        }],
    }


def test_exact_replacement_preserves_unrelated_bytes(writeverify):
    path = "docs/project/README.md"
    source = "# Project\n\nPartner: keep\nCurrent: state/old.md\nWorkflow: keep\n"
    expected = source.replace("Current: state/old.md", "Current: state/current.md")
    result = writeverify.verify_plan(
        {path: source}, plan(path, source, "Current: state/old.md", "Current: state/current.md"),
        {path}, set(), {path: digest(expected)},
    )
    assert result["verified"]
    assert result["writes"] == {path: expected}
    assert result["filesystem_mutated"] is False


def test_authority_and_preservation_are_external(writeverify):
    path = "state/current.md"
    source = "status: pending\n"
    candidate = plan(path, source, "pending", "passed")
    ungranted = writeverify.verify_plan({path: source}, candidate, set(), set())
    assert not ungranted["verified"]
    assert any("not externally authorized" in e for e in ungranted["errors"])
    preserved = writeverify.verify_plan({path: source}, candidate, {path}, {path})
    assert not preserved["verified"]
    assert any("preserved path cannot be edited" in e for e in preserved["errors"])
    assert preserved["writes"] == {}


def test_stale_or_ambiguous_source_is_rejected(writeverify):
    path = "state/current.md"
    source = "old\nold\n"
    candidate = plan(path, source, "old", "new")
    candidate["edits"][0]["source_sha256"] = "0" * 64
    result = writeverify.verify_plan({path: source}, candidate, {path}, set())
    assert not result["verified"]
    assert any("source hash mismatch" in e for e in result["errors"])
    assert any("occurs 2 times" in e for e in result["errors"])


def test_create_requires_absent_authorized_path(writeverify):
    path = "state/handoff.md"
    candidate = {
        "format": "tuzing-document-edit-plan-v1",
        "edits": [{"path": path, "source_sha256": None,
                    "operations": [{"op": "create", "content": "ready\n"}]}],
    }
    result = writeverify.verify_plan({}, candidate, {path}, set(), {path: digest("ready\n")})
    assert result["verified"]
    assert result["writes"][path] == "ready\n"
    exists = writeverify.verify_plan({path: "old\n"}, candidate, {path}, set())
    assert not exists["verified"]


def test_expected_hash_is_not_controlled_by_plan(writeverify):
    path = "state/current.md"
    source = "pending\n"
    candidate = plan(path, source, "pending", "passed")
    result = writeverify.verify_plan({path: source}, candidate, {path}, set(), {path: "0" * 64})
    assert not result["verified"]
    assert any("result hash mismatch" in e for e in result["errors"])


def test_cli_emits_bundle_without_mutating_source_snapshot(tmp_path):
    path = "state/current.md"
    source = "status: pending\n"
    sources = tmp_path / "sources.json"
    proposal = tmp_path / "plan.json"
    output = tmp_path / "verified.json"
    sources.write_text(json.dumps({"documents": {path: source}}), encoding="utf-8")
    proposal.write_text(json.dumps(plan(path, source, "pending", "passed")), encoding="utf-8")
    before = sources.read_bytes()
    subprocess.run(
        [sys.executable, str(SCRIPT), "--sources", str(sources), "--plan", str(proposal),
         "--allow-path", path, "--out", str(output)],
        check=True,
    )
    assert sources.read_bytes() == before
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["verified"]
    assert result["writes"][path] == "status: passed\n"

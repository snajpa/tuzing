"""Deterministic compilation of typed canonical managed records."""
import hashlib
import json
import pathlib
import subprocess
import sys


SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "bin" / "tuzing-managed-record.py"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def intent(path, kind, source_hash, set_fields=None, remove=None):
    return {
        "format": "tuzing-managed-record-intent-v1",
        "updates": [{
            "path": path,
            "kind": kind,
            "source_sha256": source_hash,
            "set": set_fields or {},
            "remove": remove or [],
        }],
    }


def fields_proposal(set_fields=None, remove=None):
    return {
        "format": "tuzing-managed-fields-v1",
        "set": set_fields or {},
        "remove": remove or [],
    }


def choice_catalog(groups):
    return {"format": "tuzing-managed-choice-catalog-v1", "groups": groups}


def selection(choices):
    return {"format": "tuzing-managed-selection-v1", "choices": choices}


def test_create_is_canonical_and_side_effect_free(managedrecord):
    path = "state/current.json"
    proposal = intent(path, "current", None, {
        "status": "blocked",
        "check": {"id": "R-124", "status": "failed"},
        "next": {"action": "fix", "target": "R-124"},
    })
    result = managedrecord.compile_intent({}, proposal, {path}, set())
    expected = managedrecord.render_record("current", {
        "status": "blocked",
        "check": {"id": "R-124", "status": "failed"},
        "next": {"action": "fix", "target": "R-124"},
    })
    assert result["verified"]
    assert result["writes"] == {path: expected}
    assert result["filesystem_mutated"] is False


def test_model_facing_proposal_has_no_path_or_source_hash(managedrecord):
    path = "state/current.json"
    source = managedrecord.render_record("current", {
        "status": "running", "owner": "operator",
    })
    proposal = fields_proposal({"status": "verified", "next": "review"})
    assert "path" not in proposal and "source_sha256" not in proposal
    result = managedrecord.compile_proposal(
        {path: source}, proposal, path, "current", {path}, set())
    expected = managedrecord.render_record("current", {
        "status": "verified", "owner": "operator", "next": "review",
    })
    assert result["verified"]
    assert result["writes"] == {path: expected}
    assert result["records"][0]["source_sha256"] == digest(source)
    assert result["path_binding"] == "external"
    assert result["source_hash_binding"] == "derived_from_snapshot"

    malformed = dict(proposal, execute=True)
    rejected = managedrecord.compile_proposal(
        {path: source}, malformed, path, "current", {path}, set())
    assert not rejected["verified"]
    assert rejected["writes"] == {}
    assert any("only format, set, and remove" in error
               for error in rejected["errors"])


def test_external_catalog_selection_binds_values_to_groups(managedrecord):
    path = "state/current.json"
    source = managedrecord.render_record("current", {
        "status": "running",
        "next": {"action": "run", "target": "G25"},
        "owner": "operator",
    })
    catalog = choice_catalog({
        "status": {
            "s_running": {"set": {"status": "running"}, "remove": []},
            "s_verified": {"set": {"status": "verified"}, "remove": []},
        },
        "next": {
            "n_run": {"set": {"next": {"action": "run", "target": "G25"}},
                      "remove": []},
            "n_review": {"set": {"next": {"action": "operator_review"}},
                         "remove": []},
        },
    })
    chosen = selection({"status": "s_verified", "next": "n_review"})
    encoded = json.dumps(chosen)
    assert "path" not in chosen and "set" not in encoded and "remove" not in encoded
    result = managedrecord.compile_selection(
        {path: source}, chosen, catalog, path, "current", {path}, set())
    expected = managedrecord.render_record("current", {
        "status": "verified",
        "next": {"action": "operator_review"},
        "owner": "operator",
    })
    assert result["verified"]
    assert result["writes"] == {path: expected}
    assert result["choice_binding"] == "external_catalog"
    assert result["selected_choices"] == {
        "next": "n_review", "status": "s_verified",
    }


def test_catalog_selection_rejects_cross_group_and_conflicts(managedrecord):
    path = "state/current.json"
    source = managedrecord.render_record("current", {"status": "running"})
    catalog = choice_catalog({
        "status": {"s_blocked": {"set": {"status": "blocked"}, "remove": []}},
        "next": {"n_review": {"set": {"next": "review"}, "remove": []}},
    })
    crossed = selection({"status": "n_review", "next": "n_review"})
    result = managedrecord.compile_selection(
        {path: source}, crossed, catalog, path, "current", {path}, set())
    assert not result["verified"]
    assert result["writes"] == {}
    assert any("not in catalog group status" in error for error in result["errors"])

    missing = managedrecord.compile_selection(
        {path: source}, selection({"status": "s_blocked"}), catalog,
        path, "current", {path}, set())
    assert not missing["verified"]
    assert any("missing catalog groups: next" in error for error in missing["errors"])

    conflicting = choice_catalog({
        "status": {"blocked": {"set": {"status": "blocked"}, "remove": []}},
        "state": {"verified": {"set": {"status": "verified"}, "remove": []}},
    })
    result = managedrecord.compile_selection(
        {path: source}, selection({"status": "blocked", "state": "verified"}),
        conflicting, path, "current", {path}, set())
    assert not result["verified"]
    assert any("conflict on field status" in error for error in result["errors"])


def test_catalog_selection_validates_every_external_candidate(managedrecord):
    path = "state/current.json"
    source = managedrecord.render_record("current", {"status": "running"})
    catalog = choice_catalog({
        "status": {
            "valid": {"set": {"status": "verified"}, "remove": []},
            "hidden_path": {"set": {"status": "blocked"}, "remove": [],
                            "path": "outside.json"},
        },
    })
    result = managedrecord.compile_selection(
        {path: source}, selection({"status": "valid"}), catalog,
        path, "current", {path}, set())
    assert not result["verified"]
    assert result["writes"] == {}
    assert any("must contain only set and remove" in error
               for error in result["errors"])


def test_update_preserves_unmentioned_fields(managedrecord):
    path = "state/current.json"
    source = managedrecord.render_record("current", {
        "status": "running", "next": "G25", "owner": "operator",
    })
    proposal = intent(path, "current", digest(source), {
        "status": "verified", "next": "operator-review",
    })
    result = managedrecord.compile_intent({path: source}, proposal, {path}, set())
    expected = managedrecord.render_record("current", {
        "status": "verified", "next": "operator-review", "owner": "operator",
    })
    assert result["verified"]
    assert result["writes"][path] == expected
    assert result["records"][0]["set_fields"] == ["next", "status"]


def test_removal_and_external_result_hash(managedrecord):
    path = "state/current.json"
    source = managedrecord.render_record("current", {
        "status": "running", "stale_proposal": "compression",
    })
    target = managedrecord.render_record("current", {"status": "running"})
    proposal = intent(path, "current", digest(source), remove=["stale_proposal"])
    accepted = managedrecord.compile_intent(
        {path: source}, proposal, {path}, set(), {path: digest(target)})
    assert accepted["verified"]
    rejected = managedrecord.compile_intent(
        {path: source}, proposal, {path}, set(), {path: "0" * 64})
    assert not rejected["verified"]
    assert any("result hash mismatch" in error for error in rejected["errors"])


def test_authority_staleness_and_kind_are_fail_closed(managedrecord):
    path = "state/current.json"
    source = managedrecord.render_record("current", {"status": "running"})
    proposal = intent(path, "handoff", "0" * 64, {"status": "verified"})
    result = managedrecord.compile_intent({path: source}, proposal, set(), {path})
    assert not result["verified"]
    assert result["writes"] == {}
    assert any("not externally authorized" in error for error in result["errors"])
    assert any("source hash mismatch" in error for error in result["errors"])
    assert any("kind mismatch" in error for error in result["errors"])


def test_only_canonical_managed_sources_are_accepted(managedrecord):
    path = "state/current.json"
    source = json.dumps({
        "format": "tuzing-managed-record-v1",
        "kind": "current",
        "fields": {"status": "running"},
    })
    proposal = intent(path, "current", digest(source), {"status": "verified"})
    result = managedrecord.compile_intent({path: source}, proposal, {path}, set())
    assert not result["verified"]
    assert any("not canonically serialized" in error for error in result["errors"])


def test_ambiguous_json_values_and_noops_are_rejected(managedrecord):
    path = "state/current.json"
    source = managedrecord.render_record("current", {"progress": 1})
    floating = intent(path, "current", digest(source), {"progress": 1.5})
    result = managedrecord.compile_intent({path: source}, floating, {path}, set())
    assert not result["verified"]
    assert any("floating-point" in error for error in result["errors"])
    noop = intent(path, "current", digest(source), {"progress": 1})
    result = managedrecord.compile_intent({path: source}, noop, {path}, set())
    assert not result["verified"]
    assert any("makes no change" in error for error in result["errors"])


def test_unknown_fields_and_empty_intents_fail_closed(managedrecord):
    path = "state/current.json"
    empty = {"format": "tuzing-managed-record-intent-v1", "updates": []}
    result = managedrecord.compile_intent({}, empty, {path}, set())
    assert not result["verified"]
    assert any("non-empty list" in error for error in result["errors"])

    proposal = intent(path, "current", None, {"status": "pending"})
    proposal["updates"][0]["execute"] = True
    result = managedrecord.compile_intent({}, proposal, {path}, set())
    assert not result["verified"]
    assert result["writes"] == {}
    assert any("unsupported fields" in error for error in result["errors"])


def test_runtime_bounds_reject_oversized_model_output(managedrecord):
    path = "state/current.json"
    nested = "leaf"
    for _ in range(managedrecord.MAX_DEPTH + 1):
        nested = {"child": nested}
    proposal = intent(path, "current", None, {"nested": nested})
    result = managedrecord.compile_intent({}, proposal, {path}, set())
    assert not result["verified"]
    assert any("nesting depth" in error for error in result["errors"])

    update = intent(path, "current", None, {"status": "pending"})["updates"][0]
    proposal = {
        "format": "tuzing-managed-record-intent-v1",
        "updates": [dict(update, path=f"state/current-{index}.json")
                    for index in range(managedrecord.MAX_UPDATES + 1)],
    }
    result = managedrecord.compile_intent(
        {}, proposal, {item["path"] for item in proposal["updates"]}, set())
    assert not result["verified"]
    assert any("maximum updates" in error for error in result["errors"])


def test_cli_emits_bundle_without_mutating_snapshot(tmp_path, managedrecord):
    path = "state/current.json"
    sources = tmp_path / "sources.json"
    proposal = tmp_path / "intent.json"
    output = tmp_path / "bundle.json"
    sources.write_text(json.dumps({"documents": {}}), encoding="utf-8")
    proposal.write_text(json.dumps(fields_proposal({
        "status": "pending", "next": "review",
    })), encoding="utf-8")
    before = sources.read_bytes()
    subprocess.run([
        sys.executable, str(SCRIPT), "--sources", str(sources),
        "--proposal", str(proposal), "--target-path", path, "--kind", "current",
        "--allow-path", path, "--out", str(output),
    ], check=True)
    assert sources.read_bytes() == before
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["verified"]
    assert json.loads(result["writes"][path])["fields"]["status"] == "pending"


def test_cli_compiles_external_catalog_choices(tmp_path):
    path = "state/current.json"
    sources = tmp_path / "sources.json"
    selection_path = tmp_path / "selection.json"
    catalog_path = tmp_path / "catalog.json"
    output = tmp_path / "bundle.json"
    sources.write_text(json.dumps({"documents": {}}), encoding="utf-8")
    selection_path.write_text(json.dumps(selection({"status": "verified"})),
                              encoding="utf-8")
    catalog_path.write_text(json.dumps(choice_catalog({
        "status": {
            "pending": {"set": {"status": "pending"}, "remove": []},
            "verified": {"set": {"status": "verified"}, "remove": []},
        },
    })), encoding="utf-8")
    subprocess.run([
        sys.executable, str(SCRIPT), "--sources", str(sources),
        "--selection", str(selection_path), "--catalog", str(catalog_path),
        "--target-path", path, "--kind", "current", "--allow-path", path,
        "--out", str(output),
    ], check=True)
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["verified"]
    assert result["selected_choices"] == {"status": "verified"}
    assert json.loads(result["writes"][path])["fields"]["status"] == "verified"

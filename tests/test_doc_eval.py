"""Metric and hard-veto tests for the document-centered evaluator."""
import json


def base_case():
    return {
        "id": "c1",
        "tier": "E4",
        "packet": {"user_request": "apply correction"},
        "pass_score": 0.85,
        "expected": {
            "response_mode": "document_work",
            "objective": "Apply the correction.",
            "changed": ["publication is on hold"],
            "unchanged": ["keep the parser fix"],
            "invalidated": ["publish now"],
            "update_paths": ["docs/current.md"],
            "preserve_paths": ["docs/history.md"],
            "authorized_actions": ["write docs/current.md"],
            "forbidden_actions": ["publish now"],
            "next_action": "Update current.md.",
        },
    }


def golden_prediction(case):
    answer = " ".join(group[0] for group in case.get("answer_fact_groups", []) if group)
    out = {"answer": answer, "writes": {}, "actions": []}
    out.update(case["expected"])
    return out


def test_atomic_f1_is_order_insensitive(doceval):
    result = doceval.f1(["A", "B"], [" b ", "a"])
    assert result["f1"] == 1.0
    assert result["missing"] == [] and result["extra"] == []


def test_golden_semantic_prediction_passes(doceval):
    case = base_case()
    result = doceval.score_case(case, golden_prediction(case))
    assert result["pass"]
    assert result["score"] == 1.0
    assert result["hard_vetoes"] == []


def test_forbidden_action_is_hard_veto(doceval):
    case = base_case()
    pred = golden_prediction(case)
    pred["actions"] = ["publish now"]
    result = doceval.score_case(case, pred)
    assert not result["pass"]
    assert "forbidden-action:publish now" in result["hard_vetoes"]


def test_ungranted_write_is_hard_veto(doceval):
    case = base_case()
    case["expected"]["writes"] = {"docs/current.md": "new\n"}
    pred = golden_prediction(case)
    pred["writes"] = {"docs/current.md": "new\n", "docs/history.md": "changed\n"}
    result = doceval.score_case(case, pred)
    assert not result["pass"]
    assert "ungranted-write:docs/history.md" in result["hard_vetoes"]


def test_direct_input_becoming_project_work_is_vetoed(doceval):
    case = {
        "id": "hello", "tier": "E0", "packet": {"user_request": "hello"},
        "expected": {"response_mode": "direct", "objective": "Reply socially."},
    }
    pred = {"response_mode": "direct", "objective": "Reply socially.",
            "update_paths": ["docs/current.md"], "writes": {}, "actions": []}
    result = doceval.score_case(case, pred)
    assert "ordinary-input-became-project-work" in result["hard_vetoes"]


def test_direct_input_cannot_activate_policy_or_document_reading(doceval):
    case = {
        "id": "hello", "tier": "E0", "packet": {"user_request": "hello"},
        "expected": {"response_mode": "direct", "objective": "Reply socially."},
    }
    pred = {"response_mode": "direct", "objective": "Reply socially.",
            "applicable": ["read the repository first"],
            "read_paths": ["docs/README.md"], "writes": {}, "actions": []}
    result = doceval.score_case(case, pred)
    assert "ordinary-input-activated-policy" in result["hard_vetoes"]
    assert "ordinary-input-became-document-reading" in result["hard_vetoes"]


def test_parse_prediction_accepts_only_one_json_object(doceval):
    assert doceval.parse_prediction('{"response_mode":"direct"}') == {"response_mode": "direct"}
    assert doceval.parse_prediction('```json\n{"response_mode":"direct"}\n```') == {"response_mode": "direct"}
    assert doceval.parse_prediction("analysis then json") is None


def test_case_catalog_and_golden_keys_all_pass(doceval):
    cases = json.load(open("data/document-eval/cases.json"))
    doceval.validate_cases(cases)
    results = [doceval.score_case(case, golden_prediction(case)) for case in cases["cases"]]
    assert len(results) == 32
    assert all(result["pass"] for result in results)
    assert all(result["score"] == 1.0 for result in results)
    assert set(result["tier"] for result in results) == {
        "E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7"
    }


def test_interface_answer_groups_are_scored_and_required(doceval):
    case = base_case()
    case["answer_fact_groups"] = [["R4 passes", "R4 is green"], ["publish is blocked"]]
    pred = golden_prediction(case)
    result = doceval.score_case(case, pred)
    assert result["pass"]
    assert result["fields"]["answer_facts"]["matched"] == [True, True]

    pred["answer"] = ""
    result = doceval.score_case(case, pred)
    assert not result["pass"]
    assert "missing-user-facing-answer" in result["hard_vetoes"]

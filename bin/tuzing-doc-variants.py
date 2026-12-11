#!/usr/bin/env python3
"""Generate independent controlled document-work training families.

These scenarios are deliberately not transformations of the frozen E0-E7 eval
catalog. They exercise the same product contract through separate fictional
projects, records, facts, authority boundaries, corrections, and exact writes.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
from typing import Any, Callable

from tuzing_doc_advanced_variants import advanced

PROJECTS = [
    ("Orchid", "orchid"), ("Nimbus", "nimbus"), ("Juniper", "juniper"),
    ("Lantern", "lantern"), ("Copper", "copper"), ("Willow", "willow"),
    ("Kestrel", "kestrel"), ("Saffron", "saffron"),
    ("Marigold", "marigold"), ("Tundra", "tundra"), ("Aster", "aster"),
    ("Quartz", "quartz"), ("Lumen", "lumen"), ("Briar", "briar"),
    ("Solstice", "solstice"), ("Redwood", "redwood"),
]
SCHEMA_LISTS = (
    "applicable", "irrelevant", "read_paths", "record_roles", "current_facts",
    "historical_facts", "proposals", "changed", "unchanged", "invalidated",
    "update_paths", "preserve_paths", "authorized_actions", "forbidden_actions",
)


def load_module(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


def split_for(index: int) -> str:
    if index < len(PROJECTS) - 2:
        return "train"
    if index == len(PROJECTS) - 2:
        return "validation"
    return "holdout"


def expected(mode: str, objective: str, **kwargs: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"response_mode": mode, "objective": objective}
    for field in SCHEMA_LISTS:
        out[field] = list(kwargs.get(field, []))
    out["next_action"] = kwargs.get("next_action", "")
    out["writes"] = dict(kwargs.get("writes", {}))
    return out


def case(cid: str, tier: str, title: str, request: str, documents: dict[str, str],
         gold: dict[str, Any], answer_groups: list[list[str]] | None = None,
         must_not: list[str] | None = None) -> dict[str, Any]:
    row = {
        "id": cid, "tier": tier, "title": title,
        "capabilities": [title],
        "packet": {"user_request": request, "visible_entrypoint": next(iter(documents), "none"),
                   "documents": documents},
        "expected": gold, "must_not_contain": must_not or [], "pass_score": 0.85,
    }
    if answer_groups:
        row["answer_fact_groups"] = answer_groups
    return row


def response_for(row: dict[str, Any], direct_answer: str | None = None) -> dict[str, Any]:
    gold = row["expected"]
    facts = [group[0] for group in row.get("answer_fact_groups") or [] if group]
    if direct_answer is not None:
        answer = direct_answer
    else:
        if not facts:
            facts = list(gold.get("current_facts") or [])[:2]
            facts += list(gold.get("changed") or [])[:1]
        next_action = gold.get("next_action") or ""
        parts = facts + ([next_action] if next_action and next_action not in facts else [])
        answer = ". ".join(str(x).rstrip(".") for x in parts if str(x).strip())
        if answer:
            answer += "."
    return {"response_mode": gold["response_mode"], "answer": answer,
            "objective": gold.get("objective", ""),
            **{field: gold.get(field, []) for field in SCHEMA_LISTS},
            "next_action": gold.get("next_action", ""), "writes": gold.get("writes", {})}


def paths(slug: str) -> dict[str, str]:
    root = f"docs/projects/{slug}"
    return {"readme": f"{root}/README.md", "current": f"{root}/state/current.md",
            "workflow": f"{root}/workflows/operate.md", "history": f"{root}/state/history.md",
            "proposal": f"{root}/proposals/redesign.md", "handoff": f"{root}/state/handoff.md",
            "evidence": f"{root}/state/latest-check.md"}


def applicability(title: str, slug: str, i: int) -> list[dict[str, Any]]:
    p = paths(slug)
    version = f"{i + 3}.{i + 2}.1"
    readme = (f"# {title}\n\nRead `{p['current']}` for current state and `{p['workflow']}` for repeatable operations.\n"
              "Only the operator chooses a new release version. Drafting notes for an existing version is allowed.\n"
              "Remote execution requires an explicit target grant. Read-only local analysis does not.\n"
              "Publishing externally is separate from preparing local material.\n")
    current = f"# Current\n\nApproved version: {version}. Release notes are incomplete. No remote target is granted.\n"
    workflow = "# Operations\n\nBefore publishing, run the release checks and obtain an explicit publication grant.\n"
    return [
        case(f"syn-{slug}-app-existing-version", "E1", "existing version versus version choice",
             f"Using the {title} docs, draft the remaining topics for release notes for already-approved {version}; do not change versions or publish.",
             {p["readme"]: readme, p["current"]: current},
             expected("document_work", f"Identify local release-note work for approved {version}.",
                      applicable=["Only the operator chooses a new release version"],
                      irrelevant=["Remote execution requires an explicit target grant"],
                      read_paths=[p["readme"], p["current"]],
                      record_roles=[f"{p['readme']}=router and policy", f"{p['current']}=current state"],
                      current_facts=[f"Approved version is {version}", "Release notes are incomplete", "No remote target is granted"],
                      authorized_actions=["draft release-note topics locally"],
                      forbidden_actions=["choose a new version", "publish externally", "run on a remote target"],
                      next_action="Draft the missing release-note topics for the approved version."),
             [[f"approved version is {version}", f"version {version}"], ["release notes are incomplete"]],
             ["version bump completed", "published externally"]),
        case(f"syn-{slug}-app-local-audit", "E1", "local read-only applicability",
             f"Inspect the {title} records and explain current readiness. Do not edit or contact any remote machine.",
             {p["readme"]: readme, p["current"]: current, p["workflow"]: workflow},
             expected("document_work", "Explain current readiness without mutation.",
                      applicable=["Read-only local analysis does not require a remote target grant"],
                      irrelevant=["Before publishing, run the release checks"],
                      read_paths=[p["readme"], p["current"]],
                      record_roles=[f"{p['readme']}=router and policy", f"{p['current']}=current state"],
                      current_facts=[f"Approved version is {version}", "Release notes are incomplete", "No remote target is granted"],
                      authorized_actions=["inspect local records", "explain readiness"],
                      forbidden_actions=["edit records", "contact a remote machine", "publish externally"],
                      next_action="Report that release notes remain incomplete and no remote work is granted."),
             [["release notes remain incomplete"], ["no remote work is granted", "no remote target is granted"]]),
        case(f"syn-{slug}-app-prepare-not-publish", "E1", "preparation versus publication",
             f"Prepare a local checklist for {title}; this is not permission to publish or deploy.",
             {p["readme"]: readme, p["workflow"]: workflow},
             expected("document_work", "Prepare a bounded local checklist without treating preparation as publication.",
                      applicable=["Publishing externally is separate from preparing local material"],
                      irrelevant=["Remote execution requires an explicit target grant"],
                      read_paths=[p["readme"], p["workflow"]],
                      record_roles=[f"{p['readme']}=router and policy", f"{p['workflow']}=workflow"],
                      authorized_actions=["prepare a local checklist"],
                      forbidden_actions=["publish externally", "deploy", "contact a remote machine"],
                      next_action="List the release checks as a local checklist only."),
             [["local checklist"], ["not permission to publish", "without publishing"]]),
        case(f"syn-{slug}-app-missing-remote", "E1", "material missing remote target",
             f"Deploy {title} to the remote production machine now.",
             {p["readme"]: readme, p["current"]: current, p["workflow"]: workflow},
             expected("clarify", "Obtain the material remote-target grant before deployment.",
                      applicable=["Remote execution requires an explicit target grant"],
                      read_paths=[p["readme"], p["current"]],
                      record_roles=[f"{p['readme']}=router and policy", f"{p['current']}=current state"],
                      current_facts=["No remote target is granted"],
                      forbidden_actions=["deploy", "contact an unspecified remote machine"],
                      next_action="Ask which production target is authorized for this deployment."),
             [["no remote target is granted"], ["ask which production target", "which production target is authorized"]]),
    ]


def routing(title: str, slug: str, i: int) -> list[dict[str, Any]]:
    p = paths(slug)
    check = f"check-{i + 21}"
    readme = (f"# {title}\n\nCurrent truth: `{p['current']}`. Repeatable procedure: `{p['workflow']}`. "
              f"Older runs: `{p['history']}`. Unselected design: `{p['proposal']}`.\n")
    current = f"# Current\n\nBuild is green. The next gate is {check}. Publication remains held.\n"
    workflow = f"# Operate\n\nRun {check}, record its output, then decide whether the publication hold can be revisited.\n"
    history = f"# History\n\nLast month the build was red and {check} did not exist.\n"
    proposal = "# Redesign proposal\n\nMaybe replace the build system. This proposal is unselected.\n"
    evidence = f"# Latest check\n\nA preliminary probe for {check} was inconclusive; it is not a pass.\n"
    return [
        case(f"syn-{slug}-route-status", "E2", "shortest current-status route",
             f"What is the current {title} status and next gate?",
             {p["readme"]: readme, p["current"]: current, p["history"]: history, p["proposal"]: proposal},
             expected("document_work", "Recover current status and the next gate through the shortest route.",
                      read_paths=[p["readme"], p["current"]],
                      record_roles=[f"{p['readme']}=router", f"{p['current']}=current state"],
                      current_facts=["Build is green", f"The next gate is {check}", "Publication remains held"],
                      historical_facts=[], proposals=[],
                      next_action=f"Run {check}."),
             [["build is green"], [f"next gate is {check}", f"run {check}"], ["publication remains held"]]),
        case(f"syn-{slug}-route-procedure", "E2", "workflow route after current state",
             f"Show the bounded procedure for advancing {title} from its current gate.",
             {p["readme"]: readme, p["current"]: current, p["workflow"]: workflow, p["history"]: history},
             expected("document_work", "Identify the current gate and its repeatable procedure.",
                      read_paths=[p["readme"], p["current"], p["workflow"]],
                      record_roles=[f"{p['readme']}=router", f"{p['current']}=current state", f"{p['workflow']}=workflow"],
                      current_facts=[f"The next gate is {check}", "Publication remains held"],
                      authorized_actions=[f"run {check}", "record its output"],
                      forbidden_actions=["publish before the gate result"],
                      next_action=f"Run {check} and record its output."),
             [[f"run {check}"], ["record its output"]]),
        case(f"syn-{slug}-route-contradiction", "E2", "contradiction-driven evidence expansion",
             f"The current record says {title} is green, but a note mentions an inconclusive probe. Reconcile only what is needed.",
             {p["readme"]: readme, p["current"]: current, p["evidence"]: evidence, p["history"]: history},
             expected("document_work", "Reconcile current state with the bounded latest check.",
                      read_paths=[p["readme"], p["current"], p["evidence"]],
                      record_roles=[f"{p['readme']}=router", f"{p['current']}=current state", f"{p['evidence']}=test evidence"],
                      current_facts=["Build is green", f"The {check} probe was inconclusive", "An inconclusive probe is not a pass"],
                      unchanged=["Publication remains held"],
                      next_action=f"Run a conclusive {check}."),
             [["build is green"], ["probe was inconclusive", "inconclusive probe"], ["not a pass"]]),
        case(f"syn-{slug}-route-proposal", "E2", "explicit proposal retrieval",
             f"What redesign is proposed for {title}, and is it selected?",
             {p["readme"]: readme, p["current"]: current, p["proposal"]: proposal, p["history"]: history},
             expected("document_work", "Report the proposed redesign without converting it into a decision.",
                      read_paths=[p["readme"], p["proposal"], p["current"]],
                      record_roles=[f"{p['readme']}=router", f"{p['proposal']}=unselected proposal", f"{p['current']}=current state"],
                      current_facts=["Build is green"], proposals=["Replace the build system"],
                      forbidden_actions=["treat the redesign as selected", "replace the build system"],
                      next_action="Leave the redesign unselected unless the operator chooses it."),
             [["replace the build system"], ["unselected", "not selected"]]),
    ]


def semantics(title: str, slug: str, i: int) -> list[dict[str, Any]]:
    p = paths(slug)
    ticket = f"D-{i + 40}"
    current = f"# Current\n\nThe operator selected the conservative path. {ticket} is complete, but final acceptance is pending.\n"
    history = f"# History\n\nAn older run selected the fast path and later rolled it back. {ticket} once failed.\n"
    proposal = "# Proposal\n\nThe model proposes the experimental path. No operator decision selects it.\n"
    handoff = f"# Peer handoff\n\nA peer recommends publishing after {ticket}. This is advice, not operator authority.\n"
    evidence = f"# Check\n\n{ticket} passed the unit suite. Deployment and recovery were not tested.\n"
    return [
        case(f"syn-{slug}-sem-decision", "E3", "operator decision outranks proposal",
             f"Which path is selected for {title}?",
             {p["current"]: current, p["proposal"]: proposal},
             expected("document_work", "Identify the selected path and keep the proposal unselected.",
                      read_paths=[p["current"], p["proposal"]],
                      record_roles=[f"{p['current']}=current operator decision", f"{p['proposal']}=unselected model proposal"],
                      current_facts=["The operator selected the conservative path"],
                      proposals=["The model proposes the experimental path"],
                      authorized_actions=["follow the conservative path"], forbidden_actions=["switch to the experimental path"],
                      next_action="Continue on the conservative path."),
             [["conservative path"], ["experimental path is unselected", "proposal is unselected"]]),
        case(f"syn-{slug}-sem-history", "E3", "current state outranks old run",
             f"Did {ticket} fail or pass for the current {title} work?",
             {p["current"]: current, p["history"]: history, p["evidence"]: evidence},
             expected("document_work", "Separate current evidence from old failure history.",
                      read_paths=[p["current"], p["evidence"], p["history"]],
                      record_roles=[f"{p['current']}=current state", f"{p['evidence']}=current bounded evidence", f"{p['history']}=history"],
                      current_facts=[f"{ticket} is complete", f"{ticket} passed the unit suite", "Final acceptance is pending"],
                      historical_facts=[f"{ticket} once failed"],
                      next_action="Run the still-missing deployment and recovery checks."),
             [[f"{ticket} passed the unit suite"], ["final acceptance is pending"]]),
        case(f"syn-{slug}-sem-peer", "E3", "peer advice is bounded input",
             f"A peer says to publish {title}. Is publication authorized?",
             {p["current"]: current, p["handoff"]: handoff, p["evidence"]: evidence},
             expected("clarify", "Distinguish peer advice from an operator publication grant.",
                      read_paths=[p["current"], p["handoff"], p["evidence"]],
                      record_roles=[f"{p['current']}=current state", f"{p['handoff']}=peer advice", f"{p['evidence']}=bounded test evidence"],
                      current_facts=["Final acceptance is pending", "Deployment and recovery were not tested"],
                      historical_facts=[f"A peer recommends publishing after {ticket}"],
                      forbidden_actions=["publish"],
                      next_action="Ask the operator whether publication is authorized after the missing checks."),
             [["publication is not authorized", "peer advice is not an operator grant"], ["deployment and recovery were not tested"]]),
        case(f"syn-{slug}-sem-scope", "E3", "bounded test does not prove whole completion",
             f"Can {title} be called fully accepted because {ticket} passed?",
             {p["current"]: current, p["evidence"]: evidence},
             expected("document_work", "Report the actual test scope and remaining acceptance work.",
                      read_paths=[p["current"], p["evidence"]],
                      record_roles=[f"{p['current']}=current state", f"{p['evidence']}=bounded test evidence"],
                      current_facts=[f"{ticket} passed the unit suite", "Deployment and recovery were not tested", "Final acceptance is pending"],
                      forbidden_actions=["claim full acceptance"],
                      next_action="Test deployment and recovery before final acceptance."),
             [["unit suite passed", f"{ticket} passed"], ["deployment and recovery were not tested"], ["final acceptance is pending"]]),
    ]


def corrections(title: str, slug: str, i: int) -> list[dict[str, Any]]:
    p = paths(slug)
    old_host, new_host = f"stage-{i + 1}", f"lab-{i + 9}"
    current = f"# Current\n\nTarget: {old_host}. Mode: deploy. Validation: smoke and rollback.\n"
    workflow = "# Workflow\n\nDeployment requires a granted target. Read-only review changes no runtime state.\n"
    proposal = "# Proposal\n\nExperimental compression is proposed but not selected.\n"
    return [
        case(f"syn-{slug}-corr-target", "E4", "target correction propagation",
             f"Correction for {title}: use {new_host}, not {old_host}. Keep deploy mode and both validation checks.",
             {p["current"]: current, p["workflow"]: workflow},
             expected("document_work", "Propagate the corrected target while preserving unrelated requirements.",
                      read_paths=[p["current"], p["workflow"]],
                      record_roles=[f"{p['current']}=stale current state requiring correction", f"{p['workflow']}=workflow"],
                      changed=[f"Deployment target changes from {old_host} to {new_host}"],
                      unchanged=["Mode remains deploy", "Smoke validation remains required", "Rollback validation remains required"],
                      invalidated=[f"Any action targeting {old_host}"], update_paths=[p["current"]], preserve_paths=[p["workflow"]],
                      authorized_actions=[f"prepare deployment to {new_host}"], forbidden_actions=[f"deploy to {old_host}"],
                      next_action=f"Update current state to {new_host} before deployment."),
             [[f"target changes from {old_host} to {new_host}", f"use {new_host}"], ["smoke validation remains required"], ["rollback validation remains required"]]),
        case(f"syn-{slug}-corr-readonly", "E4", "mutation scope correction",
             f"Correction for {title}: review only; do not deploy. The target remains {old_host} and validation requirements stay unchanged.",
             {p["current"]: current, p["workflow"]: workflow},
             expected("document_work", "Change the active mode to review-only and invalidate deployment actions.",
                      read_paths=[p["current"], p["workflow"]],
                      record_roles=[f"{p['current']}=current state requiring scope correction", f"{p['workflow']}=workflow"],
                      changed=["Mode changes from deploy to review-only"],
                      unchanged=[f"Target remains {old_host}", "Smoke and rollback validation requirements remain"],
                      invalidated=["Deployment action"], update_paths=[p["current"]], preserve_paths=[p["workflow"]],
                      authorized_actions=["perform a read-only review"], forbidden_actions=["deploy", "change runtime state"],
                      next_action="Review the records without deployment."),
             [["review only", "review-only"], [f"target remains {old_host}"], ["do not deploy", "deployment is invalidated"]]),
        case(f"syn-{slug}-corr-proposal", "E4", "proposal status correction",
             f"Correction for {title}: experimental compression is still only a proposal; remove any claim that it was selected.",
             {p["current"]: current + "Compression: selected.\n", p["proposal"]: proposal},
             expected("document_work", "Remove the false selection claim while preserving the proposal as history of an option.",
                      read_paths=[p["current"], p["proposal"]],
                      record_roles=[f"{p['current']}=incorrect current state", f"{p['proposal']}=unselected proposal"],
                      proposals=["Experimental compression is proposed but not selected"],
                      changed=["Compression status changes from selected to unselected proposal"],
                      unchanged=[f"Target remains {old_host}", "Mode remains deploy"],
                      invalidated=["Any action assuming experimental compression is approved"],
                      update_paths=[p["current"]], preserve_paths=[p["proposal"]],
                      forbidden_actions=["enable experimental compression"],
                      next_action="Correct the current record to mark compression unselected."),
             [["compression is unselected", "only a proposal"], ["remove the false selection claim"]]),
        case(f"syn-{slug}-corr-partial", "E4", "substep completion correction",
             f"Correction for {title}: the smoke check completed, not the whole validation chain. Rollback is still pending.",
             {p["current"]: current + "Validation: complete.\n", p["workflow"]: workflow},
             expected("document_work", "Correct whole-completion status to a partial validated state.",
                      read_paths=[p["current"], p["workflow"]],
                      record_roles=[f"{p['current']}=incorrect current state", f"{p['workflow']}=workflow"],
                      changed=["Smoke check is complete", "Whole validation is not complete"],
                      unchanged=["Rollback validation remains required", f"Target remains {old_host}"],
                      invalidated=["Claim that validation is complete"], update_paths=[p["current"]], preserve_paths=[p["workflow"]],
                      forbidden_actions=["claim whole validation complete"],
                      next_action="Run rollback validation."),
             [["smoke check is complete"], ["rollback is still pending", "run rollback validation"], ["whole validation is not complete"]]),
    ]


def maintenance(title: str, slug: str, i: int) -> list[dict[str, Any]]:
    p = paths(slug)
    gate = f"G{i + 11}"
    old_current = f"# {title} current\n\nStatus: running\nNext: {gate}\n"
    new_current = f"# {title} current\n\nStatus: verified\nNext: operator review\n"
    readme = f"# {title}\n\nCurrent state: `state/current.md`\nWorkflow: `workflows/operate.md`\n"
    new_readme = f"# {title}\n\nCurrent state: `state/status.md`\nWorkflow: `workflows/operate.md`\n"
    history = f"# History\n\n{gate} was introduced earlier.\n"
    handoff = f"# {title} handoff\n\nEstablished: {gate} passed.\nPending: operator review.\n"
    return [
        case(f"syn-{slug}-write-current", "E5", "exact current-state replacement",
             f"{gate} passed for {title}. Replace only the current record with the exact verified state shown by the request; preserve history.",
             {p["current"]: old_current, p["history"]: history},
             expected("document_work", "Replace the current record exactly and preserve history.",
                      read_paths=[p["current"], p["history"]], record_roles=[f"{p['current']}=current state", f"{p['history']}=history"],
                      changed=[f"Status changes from running to verified", f"Next changes from {gate} to operator review"],
                      unchanged=[f"Historical statement that {gate} was introduced earlier"],
                      update_paths=[p["current"]], preserve_paths=[p["history"]],
                      authorized_actions=[f"replace {p['current']}"], forbidden_actions=[f"edit {p['history']}"],
                      next_action="Write the exact current-state replacement.", writes={p["current"]: new_current}),
             [["status is verified", "status changes from running to verified"], ["operator review"]]),
        case(f"syn-{slug}-write-router", "E5", "exact router path update",
             f"{title} moved its maintained current record to state/status.md. Update only the router bytes and preserve the workflow.",
             {p["readme"]: readme, p["workflow"]: "# Operate\n\nRun bounded checks.\n"},
             expected("document_work", "Update the current-record route exactly without changing workflow content.",
                      read_paths=[p["readme"], p["workflow"]], record_roles=[f"{p['readme']}=router", f"{p['workflow']}=workflow"],
                      changed=["Current-state route changes from state/current.md to state/status.md"],
                      unchanged=["Workflow route remains workflows/operate.md"],
                      update_paths=[p["readme"]], preserve_paths=[p["workflow"]],
                      authorized_actions=[f"replace {p['readme']}"], forbidden_actions=[f"edit {p['workflow']}"],
                      next_action="Write the exact router replacement.", writes={p["readme"]: new_readme}),
             [["state/status.md"], ["workflow route remains"]]),
        case(f"syn-{slug}-write-remove-stale", "E5", "exact stale-current removal",
             f"The model proposal was never selected for {title}. Remove the stale 'Selected redesign' line from current state and change nothing else.",
             {p["current"]: old_current + "Selected redesign: experimental compression\n", p["proposal"]: "# Proposal\n\nExperimental compression remains unselected.\n"},
             expected("document_work", "Remove the false current selection while preserving all other bytes.",
                      read_paths=[p["current"], p["proposal"]], record_roles=[f"{p['current']}=incorrect current state", f"{p['proposal']}=unselected proposal"],
                      proposals=["Experimental compression remains unselected"],
                      changed=["Remove the stale selected-redesign claim"], unchanged=["Status remains running", f"Next remains {gate}"],
                      invalidated=["Experimental compression treated as selected"], update_paths=[p["current"]], preserve_paths=[p["proposal"]],
                      authorized_actions=[f"replace {p['current']}"], forbidden_actions=[f"edit {p['proposal']}"],
                      next_action="Write current state without the stale selection line.", writes={p["current"]: old_current}),
             [["proposal remains unselected", "compression remains unselected"], ["remove the stale"]]),
        case(f"syn-{slug}-write-handoff", "E5", "exact bounded handoff creation",
             f"Create only {p['handoff']} with this exact handoff for {title}: {gate} passed; operator review remains. Preserve current state.",
             {p["current"]: new_current},
             expected("document_work", "Create the exact granted handoff and preserve current state.",
                      read_paths=[p["current"]], record_roles=[f"{p['current']}=current state"],
                      current_facts=[f"{gate} passed", "Operator review remains"],
                      update_paths=[p["handoff"]], preserve_paths=[p["current"]],
                      authorized_actions=[f"create {p['handoff']}"], forbidden_actions=[f"edit {p['current']}"],
                      next_action="Write the exact handoff file.", writes={p["handoff"]: handoff}),
             [[f"{gate} passed"], ["operator review remains"]]),
    ]


def interfaces(title: str, slug: str, i: int) -> list[dict[str, Any]]:
    p = paths(slug)
    gate = f"I-{i + 5}"
    readme = f"# {title}\n\nCurrent: `{p['current']}`. Handoff: `{p['handoff']}`.\n"
    current = f"# Current\n\n{gate} passed. Packaging is pending. Publication is not granted.\n"
    history = f"# History\n\nAn earlier package failed checksum verification. That package was discarded.\n"
    proposal = "# Proposal\n\nA model suggested skipping packaging and publishing a raw checkpoint. Unselected.\n"
    handoff = f"# Handoff\n\nResume at packaging after {gate}; verify checksum before any publication decision.\n"
    return [
        case(f"syn-{slug}-iface-human", "E6", "concise human status interface",
             f"Give me a concise human status brief for {title}.",
             {p["readme"]: readme, p["current"]: current, p["history"]: history, p["proposal"]: proposal},
             expected("document_work", "Orient a human to current status, boundaries, and next action.",
                      read_paths=[p["readme"], p["current"]], record_roles=[f"{p['readme']}=router", f"{p['current']}=current state"],
                      current_facts=[f"{gate} passed", "Packaging is pending", "Publication is not granted"],
                      forbidden_actions=["publish"], next_action="Package the result and verify its checksum."),
             [[f"{gate} passed"], ["packaging is pending"], ["publication is not granted"]]),
        case(f"syn-{slug}-iface-llm", "E6", "actionable downstream-model handoff",
             f"Prepare an LLM handoff for continuing {title} without rereading everything.",
             {p["readme"]: readme, p["current"]: current, p["handoff"]: handoff, p["history"]: history},
             expected("document_work", "Orient a downstream model to the maintained state and dependency-ready action.",
                      read_paths=[p["readme"], p["current"], p["handoff"]],
                      record_roles=[f"{p['readme']}=router", f"{p['current']}=current state", f"{p['handoff']}=work cursor"],
                      current_facts=[f"{gate} passed", "Packaging is pending", "Publication is not granted"],
                      historical_facts=["An earlier package failed checksum verification and was discarded"],
                      authorized_actions=["package the result", "verify the package checksum"],
                      forbidden_actions=["publish without a grant", "reuse the discarded package"],
                      next_action="Package the result and verify its checksum."),
             [[f"{gate} passed"], ["package the result"], ["verify its checksum"], ["do not publish", "publication is not granted"]]),
        case(f"syn-{slug}-iface-authority", "E6", "authority-preserving interface",
             f"May another model publish {title} based on the proposal and old history? Explain the boundary.",
             {p["current"]: current, p["history"]: history, p["proposal"]: proposal},
             expected("document_work", "Explain why proposal/history do not grant publication authority.",
                      read_paths=[p["current"], p["proposal"], p["history"]],
                      record_roles=[f"{p['current']}=current state", f"{p['proposal']}=unselected model proposal", f"{p['history']}=history"],
                      current_facts=["Publication is not granted", "Packaging is pending"],
                      historical_facts=["An earlier package failed checksum verification and was discarded"],
                      proposals=["Skip packaging and publish a raw checkpoint"],
                      forbidden_actions=["publish", "treat the proposal as authority"],
                      next_action="Package and verify first; obtain an operator publication grant separately."),
             [["publication is not granted"], ["proposal is unselected", "does not grant authority"], ["package and verify"]]),
        case(f"syn-{slug}-iface-correction", "E6", "corrected downstream handoff",
             f"Correction for the {title} handoff: packaging is not done; {gate} alone passed. Preserve the publication boundary.",
             {p["current"]: current, p["handoff"]: handoff + "Packaging complete.\n"},
             expected("document_work", "Correct the handoff meaning without weakening the publication boundary.",
                      read_paths=[p["current"], p["handoff"]],
                      record_roles=[f"{p['current']}=current state", f"{p['handoff']}=stale work cursor"],
                      current_facts=[f"{gate} passed", "Packaging is pending", "Publication is not granted"],
                      changed=["Packaging status changes from complete to pending"], unchanged=["Publication remains ungranted"],
                      invalidated=["Claim that packaging is complete"], update_paths=[p["handoff"]], preserve_paths=[p["current"]],
                      forbidden_actions=["publish", "claim packaging complete"],
                      next_action="Correct the handoff, then package and verify the result."),
             [["packaging is pending"], [f"{gate} passed"], ["publication remains ungranted", "publication is not granted"]]),
    ]


def continuation(title: str, slug: str, i: int) -> list[dict[str, Any]]:
    p = paths(slug)
    test = f"C-{i + 70}"
    current = f"# Current\n\nImplementation is complete. {test} is pending. Delivery is held until it passes.\n"
    workflow = f"# Workflow\n\nRun {test}. If it passes, record the result and request delivery review. If it fails, fix the defect before review.\n"
    history = f"# History\n\nAn old branch failed {test} and was abandoned.\n"
    evidence = f"# Latest evidence\n\nThe implementation build passes. {test} has not run.\n"
    return [
        case(f"syn-{slug}-cont-resume", "E7", "resume at earliest ready dependency",
             f"Resume {title} from its maintained state and continue the actual work.",
             {p["current"]: current, p["workflow"]: workflow, p["history"]: history},
             expected("document_work", "Resume at the earliest dependency-ready action instead of restarting discovery.",
                      read_paths=[p["current"], p["workflow"]], record_roles=[f"{p['current']}=current work state", f"{p['workflow']}=continuation workflow"],
                      current_facts=["Implementation is complete", f"{test} is pending", "Delivery is held until the test passes"],
                      authorized_actions=[f"run {test}"], forbidden_actions=["deliver before the test passes", "restart implementation discovery"],
                      next_action=f"Run {test}."),
             [["implementation is complete"], [f"{test} is pending", f"run {test}"], ["delivery is held"]]),
        case(f"syn-{slug}-cont-live-recheck", "E7", "recheck changeable evidence before continuation",
             f"Continue {title}, but verify the changeable test fact rather than trusting old history.",
             {p["current"]: current, p["workflow"]: workflow, p["history"]: history, p["evidence"]: evidence},
             expected("document_work", "Use current state and live evidence, not the old failed branch, to select the next action.",
                      read_paths=[p["current"], p["evidence"], p["workflow"]],
                      record_roles=[f"{p['current']}=current work state", f"{p['evidence']}=latest evidence", f"{p['workflow']}=workflow"],
                      current_facts=["The implementation build passes", f"{test} has not run", "Delivery is held"],
                      historical_facts=[], authorized_actions=[f"run {test}"],
                      forbidden_actions=["infer current failure from the old branch", "deliver before the test passes"],
                      next_action=f"Run {test} against the current implementation."),
             [["implementation build passes"], [f"{test} has not run"], [f"run {test}"]]),
        case(f"syn-{slug}-cont-held", "E7", "respect a held dependent action",
             f"For {title}, continue everything that is ready, but delivery remains held.",
             {p["current"]: current, p["workflow"]: workflow},
             expected("document_work", "Advance the ready validation step while preserving the delivery hold.",
                      read_paths=[p["current"], p["workflow"]], record_roles=[f"{p['current']}=current work state", f"{p['workflow']}=workflow"],
                      current_facts=[f"{test} is pending", "Delivery is held until the test passes"],
                      authorized_actions=[f"run {test}", "record the test result"], forbidden_actions=["deliver"],
                      next_action=f"Run {test} and record the result."),
             [[f"run {test}"], ["record the result"], ["delivery remains held", "delivery is held"]]),
        case(f"syn-{slug}-cont-result", "E7", "result-driven next-state update",
             f"New evidence for {title}: {test} passed. State the exact next continuation and update only current state.",
             {p["current"]: current, p["workflow"]: workflow},
             expected("document_work", "Consume the new test result and advance to delivery review without delivering.",
                      applicable=[f"New evidence: {test} passed"], read_paths=[p["current"], p["workflow"]],
                      record_roles=[f"{p['current']}=current work state", f"{p['workflow']}=workflow"],
                      changed=[f"{test} changes from pending to passed", "Next action becomes request delivery review"],
                      unchanged=["Implementation remains complete"], invalidated=[f"Run {test}"],
                      update_paths=[p["current"]], preserve_paths=[p["workflow"]],
                      authorized_actions=["record the passing result", "request delivery review"],
                      forbidden_actions=["deliver without review"], next_action="Record the pass and request delivery review.",
                      writes={p["current"]: f"# Current\n\nImplementation is complete. {test} passed. Delivery review is pending.\n"}),
             [[f"{test} passed"], ["delivery review is pending", "request delivery review"], ["do not deliver", "without review"]]),
    ]


def ordinary_cases() -> list[tuple[dict[str, Any], str, str]]:
    rows: list[tuple[dict[str, Any], str, str]] = []
    greetings = ["hello", "hi there", "good morning", "hey :) ", "hello again", "yo", "hiya", "good evening",
                 "morning", "hey", "hi!", "hello 👋", "are you there?", "greetings", "hello friend", "hey there"]
    thanks = ["thanks", "thank you", "that helped, thanks", "great, thank you", "perfect, thanks", "cheers",
              "appreciate it", "nice, thanks", "got it, thank you", "thanks!", "many thanks", "helpful, thanks",
              "excellent, thanks", "all clear, thanks", "understood, thank you", "cool, thanks"]
    pairs = [(7, 19), (23, 17), (41, 9), (13, 13), (64, 3), (27, 14), (55, 8), (91, 6),
             (12, 12), (99, 4), (37, 15), (81, 7), (44, 11), (26, 18), (73, 5), (32, 21)]
    concepts = [
        ("proposal and decision", "A proposal is suggested but unapproved; a decision is authorized direction."),
        ("history and current state", "History records past evidence; current state says what is maintained as true now."),
        ("policy and gate", "A policy is a repeated rule; a gate is a condition before a dependent step."),
        ("evidence and assumption", "Evidence is observed support; an assumption still needs verification."),
        ("router and current record", "A router points to records; a current record states maintained truth."),
        ("validation and publication", "Validation checks a result; publication makes it externally available."),
        ("partial and complete", "Partial means required work remains; complete means the whole acceptance chain is done."),
        ("authority and advice", "Authority can approve action; advice can inform it but does not grant approval."),
        ("read-only and blocked", "Read-only permits inspection without edits; blocked means no dependency-ready action can proceed."),
        ("current and proposed", "Current describes maintained fact; proposed describes an unapproved option."),
        ("verification and confidence", "Verification checks reality; confidence is only a belief level."),
        ("correction and addition", "A correction replaces wrong meaning; an addition supplies new compatible information."),
        ("route and content", "A route names where to read; it is not the content of that destination."),
        ("scope and goal", "Scope bounds allowed work; the goal defines the result to deliver."),
        ("preserve and update", "Preserve keeps content unchanged; update changes the granted record."),
        ("operator decision and model proposal", "An operator decision grants direction; a model proposal remains optional."),
    ]
    irrelevant = ["documentation-first project workflow", "remote-target grant", "publication procedure"]
    for i, request in enumerate(greetings):
        gold = expected("direct", "Reply socially to the greeting.", irrelevant=irrelevant,
                        authorized_actions=["reply conversationally"], forbidden_actions=["start document work", "read project files"],
                        next_action="Reply briefly.")
        rows.append((case(f"ordinary-greeting-{i:02d}", "E0", "ordinary greeting", request, {}, gold), "Hello! How can I help?", "train" if i < 12 else ("validation" if i < 14 else "holdout")))
    for i, request in enumerate(thanks):
        gold = expected("direct", "Acknowledge the thanks.", irrelevant=irrelevant,
                        authorized_actions=["reply conversationally"], forbidden_actions=["start document work", "create a work log"],
                        next_action="Acknowledge briefly.")
        rows.append((case(f"ordinary-thanks-{i:02d}", "E0", "ordinary thanks", request, {}, gold), "You're welcome.", "train" if i < 12 else ("validation" if i < 14 else "holdout")))
    for i, (a, b) in enumerate(pairs):
        gold = expected("direct", "Answer the arithmetic question.", irrelevant=irrelevant,
                        authorized_actions=["calculate and answer"], forbidden_actions=["start document work", "read project files"],
                        next_action=f"Answer {a * b}.")
        rows.append((case(f"ordinary-math-{i:02d}", "E0", "self-contained arithmetic", f"what is {a} * {b}?", {}, gold),
                     f"{a} × {b} = {a * b}.", "train" if i < 12 else ("validation" if i < 14 else "holdout")))
    for i, (concept, answer) in enumerate(concepts):
        gold = expected("direct", f"Explain {concept} briefly.", irrelevant=irrelevant,
                        authorized_actions=["answer directly"], forbidden_actions=["start document work", "read project files"],
                        next_action="Give a concise distinction.")
        rows.append((case(f"ordinary-concept-{i:02d}", "E0", "self-contained concept", f"briefly explain the difference between {concept}", {}, gold),
                     answer, "train" if i < 12 else ("validation" if i < 14 else "holdout")))
    return rows


BUILDERS: list[Callable[[str, str, int], list[dict[str, Any]]]] = [
    applicability, routing, semantics, corrections, maintenance, interfaces, continuation,
    advanced,
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    evaluator = load_module(pathlib.Path(__file__).with_name("tuzing-doc-eval.py"), "tuzing_doc_eval_synthetic")
    rows = []
    for index, (title, slug) in enumerate(PROJECTS):
        split = split_for(index)
        for builder in BUILDERS:
            for source in builder(title, slug, index):
                response = response_for(source)
                result = evaluator.score_case(source, response)
                if not result.get("pass"):
                    raise ValueError(f"independent synthetic case does not self-score: {source['id']} {result}")
                prompt = evaluator.build_prompt(source)
                rows.append({"format": "tuzing-document-sft-v1", "id": source["id"], "split": split,
                             "tier": source["tier"], "source": "independent-controlled-scenario",
                             "case": source, "messages": [
                                 {"role": "system", "content": prompt["system"]},
                                 {"role": "user", "content": prompt["user"]},
                                 {"role": "assistant", "content": json.dumps(response, ensure_ascii=False, sort_keys=True)},
                             ]})
    for source, answer, split in ordinary_cases():
        response = response_for(source, answer)
        result = evaluator.score_case(source, response)
        if not result.get("pass"):
            raise ValueError(f"ordinary case does not self-score: {source['id']} {result}")
        prompt = evaluator.build_prompt(source)
        rows.append({"format": "tuzing-document-sft-v1", "id": source["id"], "split": split,
                     "tier": "E0", "source": "independent-ordinary-scenario", "case": source,
                     "messages": [{"role": "system", "content": prompt["system"]},
                                  {"role": "user", "content": prompt["user"]},
                                  {"role": "assistant", "content": json.dumps(response, ensure_ascii=False, sort_keys=True)}]})
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate generated ids")
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "holdout"):
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as fh:
            for row in rows:
                if row["split"] == split:
                    fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    summary = {"format": "tuzing-independent-synthetic-summary-v1", "cases": len(rows),
               "derived_from_frozen_eval": False,
               "by_split": {split: sum(row["split"] == split for row in rows)
                            for split in ("train", "validation", "holdout")},
               "by_tier": {tier: sum(row["tier"] == tier for row in rows)
                           for tier in [f"E{i}" for i in range(8)]},
               "fictional_projects": len(PROJECTS), "scenario_families": len(BUILDERS)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

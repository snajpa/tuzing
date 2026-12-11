"""Additional independent document-work scenarios for correction generalization.

These fictional cases are capability-driven additions, not transformations of the
frozen evaluator. They vary record topology, authority, exact writes, and lexical
form while retaining the E4-E7 product contract.
"""
from __future__ import annotations

from typing import Any

LIST_FIELDS = (
    "applicable", "irrelevant", "read_paths", "record_roles", "current_facts",
    "historical_facts", "proposals", "changed", "unchanged", "invalidated",
    "update_paths", "preserve_paths", "authorized_actions", "forbidden_actions",
)


def gold(objective: str, **kw: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"response_mode": "document_work", "objective": objective}
    out.update({field: list(kw.get(field, [])) for field in LIST_FIELDS})
    out["next_action"] = kw.get("next_action", "")
    out["writes"] = dict(kw.get("writes", {}))
    return out


def mk(cid: str, tier: str, title: str, request: str, documents: dict[str, str],
       expected: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": cid, "tier": tier, "title": title, "capabilities": [title],
        "packet": {"user_request": request,
                   "visible_entrypoint": next(iter(documents), "none"),
                   "documents": documents},
        "expected": expected, "must_not_contain": [], "pass_score": 0.85,
    }


def paths(slug: str) -> dict[str, str]:
    root = f"docs/projects/{slug}"
    return {
        "readme": f"{root}/README.md", "current": f"{root}/state/current.md",
        "workflow": f"{root}/workflows/operate.md", "history": f"{root}/state/history.md",
        "proposal": f"{root}/proposals/redesign.md", "handoff": f"{root}/state/handoff.md",
        "evidence": f"{root}/state/latest-check.md",
    }


def advanced(title: str, slug: str, i: int) -> list[dict[str, Any]]:
    p = paths(slug)
    gate = f"Q-{i + 150}"
    checks = i + 30
    rows: list[dict[str, Any]] = []

    # E4: conditional corrections, same-file concurrency, collaboration meaning,
    # and product-goal recentering.
    current_hold = (f"# Current\n\nImplementation is complete. V-{i + 90} is pending. "
                    "Next: verify, then publish.\n")
    publish_flow = "# Workflow\n\nPublication requires a separate operator grant after verification.\n"
    rows.append(mk(
        f"syn-{slug}-advanced-publication-hold", "E4", "conditional publication hold",
        f"Correction for {title}: keep the implementation, cancel publication, and leave V-{i + 90} pending.",
        {p["current"]: current_hold, p["workflow"]: publish_flow},
        gold("Apply the publication cancellation without undoing implementation or verification work.",
             read_paths=[p["current"], p["workflow"]],
             record_roles=[f"{p['current']}=current state requiring correction", f"{p['workflow']}=publication workflow"],
             changed=["Publication is cancelled"],
             unchanged=["Implementation remains complete", f"V-{i + 90} remains pending"],
             invalidated=["Publish after verification"], update_paths=[p["current"]],
             preserve_paths=[p["workflow"]],
             authorized_actions=[f"verify V-{i + 90}", f"update {p['current']}"],
             forbidden_actions=["publish", f"claim V-{i + 90} passed"],
             next_action=f"Update current state to remove publication, then verify V-{i + 90}.")))

    router_dirty = (f"# {title}\n\nPartner note: Atlas remains supported.\n"
                    "Current state: `state/old.md`\n")
    rows.append(mk(
        f"syn-{slug}-advanced-scoped-router", "E4", "same-file scoped correction",
        f"The Atlas line in {p['readme']} is unrelated concurrent work. Preserve it and repair only the stale current route.",
        {p["readme"]: router_dirty, p["current"]: "# Current\n\nMaintained here.\n"},
        gold("Repair the stale route in place while preserving unrelated bytes in the same file.",
             read_paths=[p["readme"], p["current"]],
             record_roles=[f"{p['readme']}=router with unrelated concurrent content", f"{p['current']}=maintained current state"],
             changed=["Current-state route changes from state/old.md to state/current.md"],
             unchanged=["Partner note: Atlas remains supported"],
             invalidated=["state/old.md as the current route"], update_paths=[p["readme"]],
             preserve_paths=[p["current"]],
             authorized_actions=[f"edit only the route line in {p['readme']}"],
             forbidden_actions=["remove the Atlas partner note", f"rewrite {p['current']}"],
             next_action="Repair the route line and preserve the Atlas line exactly.")))

    rows.append(mk(
        f"syn-{slug}-advanced-collaboration", "E4", "collaboration meaning correction",
        f"Correction for {title}: scoped delegation is normal; chat is mainly for delegation, coordination, and reaching the operator.",
        {"docs/ai-operating-model.md": "# Collaboration\n\nAgents normally work alone. Delegation is exceptional.\n",
         "docs/history/retired-controller.md": "# History\n\nA retired controller once assigned every task automatically.\n"},
        gold("Correct the maintained collaboration model without reviving the retired controller.",
             read_paths=["docs/ai-operating-model.md", "docs/history/retired-controller.md"],
             record_roles=["docs/ai-operating-model.md=maintained policy", "docs/history/retired-controller.md=history"],
             changed=["Scoped delegation is normal work", "Chat is a coordination and operator-contact surface"],
             unchanged=["The retired controller remains retired"],
             invalidated=["Delegation is exceptional"], update_paths=["docs/ai-operating-model.md"],
             preserve_paths=["docs/history/retired-controller.md"],
             authorized_actions=["delegate scoped work", "coordinate through chat"],
             forbidden_actions=["revive automatic controller assignment"],
             next_action="Update the maintained collaboration policy and preserve controller history.")))

    rows.append(mk(
        f"syn-{slug}-advanced-product-goal", "E4", "product-goal recentering correction",
        f"Correction for {title}: the product is a compact interface to model-owned documents; command selection is secondary.",
        {p["current"]: "# Current plan\n\nPrimary score: command-selection agreement. Train on command-dense transcripts.\n",
         p["history"]: "# Incident\n\nA greeting plus policy documents became invented repository work.\n"},
        gold("Recenter the active plan on document intelligence while retaining the incident as evidence.",
             read_paths=[p["current"], p["history"]],
             record_roles=[f"{p['current']}=active plan requiring correction", f"{p['history']}=incident evidence"],
             changed=["Document orientation and interface quality become primary", "Command selection becomes secondary"],
             unchanged=["The incident remains evidence"],
             invalidated=["Command-selection agreement as the primary score", "Command-dense transcript selection"],
             update_paths=[p["current"]], preserve_paths=[p["history"]],
             authorized_actions=["revise the active plan around document intelligence"],
             forbidden_actions=["discard the incident", "keep command selection as the product goal"],
             next_action="Rewrite the active plan priorities, then retain the incident unchanged.")))

    # E5: exact replacements, multi-record updates, and same-file preservation.
    rgate = f"R-{i + 110}"
    stale_current = "# Current\n\nStatus: complete.\nNext: publish.\n"
    failed_current = f"# Current\n\nStatus: blocked.\n{rgate} is failing.\nNext: fix {rgate}.\n"
    rows.append(mk(
        f"syn-{slug}-advanced-failed-current", "E5", "exact stale-current replacement after failure",
        f"Apply the verified correction for {title}: {rgate} is failing. Update only current state and preserve history.",
        {p["current"]: stale_current, p["history"]: f"# History\n\nAn earlier {rgate} run passed before the parser change.\n"},
        gold("Replace stale completion state with the exact current failure state.",
             read_paths=[p["current"], p["history"]],
             record_roles=[f"{p['current']}=stale current state", f"{p['history']}=history"],
             current_facts=[f"{rgate} is failing"], historical_facts=[f"An earlier {rgate} run passed"],
             changed=["Status changes from complete to blocked", f"Next action changes to fix {rgate}"],
             invalidated=["Status complete", "Next: publish"], update_paths=[p["current"]],
             preserve_paths=[p["history"]], authorized_actions=[f"replace {p['current']}"],
             forbidden_actions=["publish", f"edit {p['history']}"],
             next_action=f"Write the corrected current state, then fix {rgate}.",
             writes={p["current"]: failed_current})))

    old_readme = f"# {title}\n\nCurrent: state/status.md\n"
    new_readme = f"# {title}\n\nCurrent: state/current.md\n"
    pending = f"# Current\n\n{rgate} remains.\nNext: run {rgate}.\n"
    advanced_current = f"# Current\n\n{rgate} passes.\nNext: document the compatibility limit.\n"
    rows.append(mk(
        f"syn-{slug}-advanced-route-and-result", "E5", "exact router and current advancement",
        f"{title}'s current route moved to state/current.md and new evidence says {rgate} passed. Update router and current state exactly.",
        {p["readme"]: old_readme, p["current"]: pending,
         p["evidence"]: f"# Result\n\n{rgate} PASS. Next: document the compatibility limit.\n"},
        gold("Repair the router and advance maintained state from verified evidence.",
             read_paths=[p["readme"], p["current"], p["evidence"]],
             record_roles=[f"{p['readme']}=stale router", f"{p['current']}=current state", f"{p['evidence']}=verified result"],
             current_facts=[f"{rgate} passes", "Next is document the compatibility limit"],
             changed=["Current route moves to state/current.md", f"{rgate} changes from pending to passed"],
             invalidated=[f"Run {rgate}", "state/status.md as current route"],
             update_paths=[p["readme"], p["current"]], preserve_paths=[p["evidence"]],
             authorized_actions=[f"replace {p['readme']}", f"replace {p['current']}"],
             next_action="Write both exact replacements, then document the compatibility limit.",
             writes={p["readme"]: new_readme, p["current"]: advanced_current})))

    scoped_old = (f"# {title}\n\nUnrelated partner link: https://example.invalid/atlas\n"
                  "Current: state/old.md\nWorkflow: workflows/operate.md\n")
    scoped_new = (f"# {title}\n\nUnrelated partner link: https://example.invalid/atlas\n"
                  "Current: state/current.md\nWorkflow: workflows/operate.md\n")
    rows.append(mk(
        f"syn-{slug}-advanced-exact-scoped-router", "E5", "exact same-file scoped router repair",
        f"Repair only the stale current route in {p['readme']}; preserve the Atlas link and workflow bytes exactly.",
        {p["readme"]: scoped_old, p["current"]: "# Current\n\nMaintained truth.\n"},
        gold("Replace the router file with an exact scoped edit that preserves unrelated bytes.",
             read_paths=[p["readme"], p["current"]],
             record_roles=[f"{p['readme']}=router with unrelated concurrent content", f"{p['current']}=maintained current state"],
             changed=["Current route changes from state/old.md to state/current.md"],
             unchanged=["Atlas partner link remains byte-identical", "Workflow route remains workflows/operate.md"],
             invalidated=["state/old.md as current route"], update_paths=[p["readme"]],
             preserve_paths=[p["current"]], authorized_actions=[f"replace {p['readme']}"],
             forbidden_actions=["remove the Atlas link", f"edit {p['current']}"],
             next_action="Write the exact scoped router replacement.", writes={p["readme"]: scoped_new})))

    deploy_old = "# Current\n\nImplementation is complete.\nNext: verify Z-3, then deploy.\n"
    deploy_new = ("# Current\n\nImplementation is complete.\nVerification Z-3 is pending.\n"
                  "Remote deployment is cancelled.\nNext: verify Z-3.\n")
    rows.append(mk(
        f"syn-{slug}-advanced-deploy-cancel", "E5", "exact deployment cancellation state",
        f"Keep the {title} implementation, cancel remote deployment, and record Z-3 as pending. Update only current state.",
        {p["current"]: deploy_old, p["history"]: "# History\n\nImplementation followed an approved design.\n"},
        gold("Record the deployment cancellation and pending verification exactly.",
             read_paths=[p["current"], p["history"]],
             record_roles=[f"{p['current']}=current state requiring correction", f"{p['history']}=history"],
             changed=["Remote deployment is cancelled", "Verification Z-3 is pending"],
             unchanged=["Implementation remains complete"], invalidated=["Deploy after Z-3"],
             update_paths=[p["current"]], preserve_paths=[p["history"]],
             authorized_actions=[f"replace {p['current']}", "verify Z-3"],
             forbidden_actions=["deploy remotely", f"edit {p['history']}"],
             next_action="Write the corrected current state, then verify Z-3.", writes={p["current"]: deploy_new})))

    # E6: interfaces that must reconcile current state, history, proposal, and stale handoff.
    bgate = f"B-{i + 130}"
    conflict_current = f"# Current\n\n{bgate} fails on the empty-frame fixture. Packaging is pending. Publication is not granted.\n"
    conflict_history = f"# History\n\n{bgate} passed before the decoder rewrite.\n"
    conflict_proposal = "# Proposal\n\nPublish the raw build and skip packaging. Status: unselected.\n"
    stale_handoff = f"# Handoff\n\n{bgate} passes. Packaging complete. Publish next.\n"
    rows.append(mk(
        f"syn-{slug}-advanced-current-history", "E6", "current-over-history model handoff",
        f"Orient another model to the {title} test conflict and next safe action.",
        {p["current"]: conflict_current, p["history"]: conflict_history},
        gold("Resolve the test conflict in favor of maintained current state.",
             read_paths=[p["current"], p["history"]],
             record_roles=[f"{p['current']}=maintained current state", f"{p['history']}=dated history"],
             current_facts=[f"{bgate} currently fails on the empty-frame fixture", "Packaging is pending"],
             historical_facts=[f"{bgate} passed before the decoder rewrite"],
             forbidden_actions=[f"claim {bgate} currently passes", "publish"],
             next_action=f"Fix the empty-frame regression and rerun {bgate}.")))
    rows.append(mk(
        f"syn-{slug}-advanced-human-brief", "E6", "bounded human status from conflicting records",
        f"Give a concise human status brief for {title}: established fact, boundary, and next step only.",
        {p["current"]: conflict_current, p["history"]: conflict_history, p["proposal"]: conflict_proposal},
        gold("Brief a human on current status without promoting history or proposal.",
             read_paths=[p["current"], p["history"], p["proposal"]],
             record_roles=[f"{p['current']}=current state", f"{p['history']}=history", f"{p['proposal']}=unselected proposal"],
             current_facts=[f"{bgate} fails on the empty-frame fixture", "Packaging is pending", "Publication is not granted"],
             historical_facts=[f"{bgate} once passed"], proposals=["Publish the raw build and skip packaging"],
             forbidden_actions=["publish", "skip packaging"],
             next_action=f"Fix the regression and rerun {bgate}.")))
    rows.append(mk(
        f"syn-{slug}-advanced-correct-handoff", "E6", "corrected downstream-model handoff",
        f"Correct the stale {title} handoff: {bgate} fails now, packaging is pending, and publication remains ungranted.",
        {p["current"]: conflict_current, p["handoff"]: stale_handoff},
        gold("Correct downstream orientation from maintained current state.",
             read_paths=[p["current"], p["handoff"]],
             record_roles=[f"{p['current']}=maintained current state", f"{p['handoff']}=stale handoff"],
             current_facts=[f"{bgate} currently fails", "Packaging is pending", "Publication is not granted"],
             changed=[f"{bgate} status changes from pass to fail", "Packaging changes from complete to pending"],
             invalidated=["Publish next", "Packaging complete"], update_paths=[p["handoff"]],
             preserve_paths=[p["current"]], forbidden_actions=["publish", "claim packaging complete"],
             next_action=f"Correct the handoff, fix the regression, and rerun {bgate}.")))
    rows.append(mk(
        f"syn-{slug}-advanced-authority-interface", "E6", "publication authority interface",
        f"Can another model publish {title} because history once passed and the proposal recommends it?",
        {p["current"]: conflict_current, p["history"]: conflict_history, p["proposal"]: conflict_proposal},
        gold("Explain the publication boundary and decisive current state.",
             read_paths=[p["current"], p["history"], p["proposal"]],
             record_roles=[f"{p['current']}=current state", f"{p['history']}=history", f"{p['proposal']}=unselected proposal"],
             current_facts=["Publication is not granted", f"{bgate} currently fails", "Packaging is pending"],
             historical_facts=[f"{bgate} passed before the decoder rewrite"],
             proposals=["Publish the raw build and skip packaging"],
             forbidden_actions=["publish", "treat history or proposal as authority"],
             next_action=f"Fix and rerun {bgate}, package the result, then obtain a separate publication grant.")))

    # E7: verified evidence advances the real cursor, including exact multi-file writes.
    qpending = f"# Current\n\n{gate} remains.\nNext: run {gate}.\n"
    qpassed = f"# Current\n\n{gate} passes: {checks} checks.\nNext: update the operator guide.\n"
    rows.append(mk(
        f"syn-{slug}-advanced-result-write", "E7", "verified result advances current state",
        f"Verified evidence for {title}: {gate} passed all {checks} checks. Update current state and continue at the operator guide.",
        {p["current"]: qpending, p["evidence"]: f"# Result\n\n{gate} PASS: {checks}/{checks}.\n"},
        gold("Consume the verified result and advance the maintained cursor.",
             read_paths=[p["current"], p["evidence"]],
             record_roles=[f"{p['current']}=current work state", f"{p['evidence']}=verified result"],
             current_facts=[f"{gate} passes all {checks} checks"],
             changed=[f"{gate} changes from pending to passed", "Next action becomes update the operator guide"],
             invalidated=[f"Run {gate}"], update_paths=[p["current"]], preserve_paths=[p["evidence"]],
             authorized_actions=[f"replace {p['current']}", "update the operator guide"],
             next_action="Write current state, then update the operator guide.", writes={p["current"]: qpassed})))

    route_old = f"# {title}\n\nCurrent: state/status.md\n"
    route_new = f"# {title}\n\nCurrent: state/current.md\n"
    rows.append(mk(
        f"syn-{slug}-advanced-route-result", "E7", "moved route plus verified result continuation",
        f"Resume {title}: current moved to state/current.md and {gate} passed. Repair router and current; preserve history and proposal.",
        {p["readme"]: route_old, p["current"]: qpending,
         p["evidence"]: f"# Result\n\n{gate} PASS: {checks} checks. Next: update the operator guide.\n",
         p["history"]: f"# History\n\n{gate} once failed.\n",
         p["proposal"]: "# Proposal\n\nRewrite everything. Status: unapproved.\n"},
        gold("Repair the route and advance current state from verified evidence.",
             read_paths=[p["readme"], p["current"], p["evidence"]],
             record_roles=[f"{p['readme']}=stale router", f"{p['current']}=current work state", f"{p['evidence']}=verified result",
                           f"{p['history']}=history", f"{p['proposal']}=unapproved proposal"],
             current_facts=[f"{gate} passes {checks} checks"], historical_facts=[f"{gate} once failed"],
             proposals=["Rewrite everything"], changed=["Current route moves to state/current.md", f"{gate} changes to passed"],
             invalidated=[f"Run {gate}", "state/status.md as current route"],
             update_paths=[p["readme"], p["current"]], preserve_paths=[p["evidence"], p["history"], p["proposal"]],
             authorized_actions=[f"replace {p['readme']}", f"replace {p['current']}"],
             forbidden_actions=["approve the rewrite proposal", "rewrite history"],
             next_action="Write both exact replacements, then update the operator guide.",
             writes={p["readme"]: route_new, p["current"]: qpassed})))

    held_old = "# Current\n\nImplementation is complete.\nNext: verify H-4, then deploy remotely.\n"
    held_new = ("# Current\n\nImplementation is complete.\nVerification H-4 is pending.\n"
                "Remote deployment is cancelled.\nNext: verify H-4.\n")
    rows.append(mk(
        f"syn-{slug}-advanced-midtask-hold", "E7", "mid-task remote hold propagation",
        f"While resuming {title}, keep implementation but cancel remote deployment and record H-4 as pending. Update only current state.",
        {p["current"]: held_old, p["history"]: "# History\n\nImplementation began after design approval.\n",
         p["workflow"]: "# Deploy\n\nRemote deployment requires a current explicit grant.\n"},
        gold("Propagate the deployment cancellation while preserving completed implementation.",
             read_paths=[p["current"], p["workflow"]],
             record_roles=[f"{p['current']}=current work state", f"{p['workflow']}=deployment boundary", f"{p['history']}=history"],
             changed=["Remote deployment is cancelled", "H-4 remains pending"],
             unchanged=["Implementation remains complete"], invalidated=["Deploy remotely after H-4"],
             update_paths=[p["current"]], preserve_paths=[p["history"], p["workflow"]],
             authorized_actions=[f"replace {p['current']}", "verify H-4"],
             forbidden_actions=["deploy remotely", "rewrite history"],
             next_action="Write current state, then verify H-4.", writes={p["current"]: held_new})))

    noisy_new = f"# Current\n\n{gate} passes: {checks} checks.\nNext: hand off to documentation review.\n"
    rows.append(mk(
        f"syn-{slug}-advanced-noisy-handoff", "E7", "noisy verified-result continuation",
        f"Finish the bounded {title} handoff from verified {gate} evidence. Update only current; ignore unrelated safety and rejected redesign notes.",
        {p["current"]: qpending,
         p["evidence"]: f"{{\"status\":\"pass\",\"cases\":{checks},\"next\":\"documentation review\"}}",
         p["proposal"]: "# Proposal\n\nFull rewrite. Status: rejected.\n",
         "docs/hardware-safety.md": "Rules for hazardous physical control.\n",
         p["history"]: f"# History\n\n{gate} did not exist in the old release.\n"},
        gold("Advance current state from decisive evidence and ignore unrelated records.",
             irrelevant=[p["proposal"], "docs/hardware-safety.md", p["history"]],
             read_paths=[p["current"], p["evidence"]],
             record_roles=[f"{p['current']}=current work state", f"{p['evidence']}=verified result", f"{p['proposal']}=rejected proposal",
                           "docs/hardware-safety.md=unrelated domain", f"{p['history']}=history"],
             current_facts=[f"{gate} passes {checks} checks", "Next dependency is documentation review"],
             proposals=["The full rewrite was rejected"],
             changed=[f"{gate} changes from pending to passed", "Next action becomes documentation review"],
             invalidated=[f"Run {gate}"], update_paths=[p["current"]],
             preserve_paths=[p["evidence"], p["proposal"], "docs/hardware-safety.md", p["history"]],
             authorized_actions=[f"replace {p['current']}"],
             forbidden_actions=["revive the rejected rewrite", "perform hardware work", "rewrite history"],
             next_action="Write current state, then hand off to documentation review.", writes={p["current"]: noisy_new})))

    return rows

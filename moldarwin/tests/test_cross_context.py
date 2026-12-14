"""Cross-context transfer with synthetic paired task outcomes and local journals."""

import json
from itertools import count

import pytest

from md_harness.bridges.review import digest
from md_harness.dispatch.recipes import resolve_rule, revision
from md_harness.rsi.execution import load_pairs, manage

OWNER = "molcat"
FLOW = "export-v1"


@pytest.fixture
def evidence(tmp_path):
    ids = count()
    bank = tmp_path / "bank.db"

    def rows(
        split,
        traits,
        n=3,
        *,
        policy=None,
        step="normalize",
        key=FLOW,
        contract=(),
        loss=False,
        neutral=False,
    ):
        actual = resolve_rule(policy or {}, key, traits)
        result = []
        for _ in range(n):
            name = str(next(ids))
            row = {"split": split, "verified": True}
            for side in ("baseline", "candidate"):
                candidate = side == "candidate"
                explicit = candidate != (split == "feedback")
                passed = neutral or candidate != loss
                rec = dict(
                    schema="md-execution/1",
                    revision=revision(),
                    owner=OWNER,
                    interface=key,
                    steps=([step] if step else []) if explicit else actual.get("steps", []),
                    source="explicit" if explicit else "auto",
                    rule=actual.get("id"),
                    require=actual.get("require", []),
                    base_require=list(contract),
                    traits=sorted(traits),
                    task=digest(name),
                    run=digest([name, side]),
                    invocation=digest(["invoke", name]),
                    output=digest([name, passed]),
                    raw_ok=True,
                    seconds=1.0,
                    facts=["structured", "artifact"] if passed else ["structured"],
                )
                rec["sha256"] = digest(rec)
                row[side] = {"execution": rec, "passed": passed}
            result.append(row)
        return result

    def admit(traits, **options):
        proposal = manage(bank, OWNER, "propose", rows("dev", traits, **options))
        admission = manage(
            bank, OWNER, "validate", rows("validation", traits, 6, **options), proposal["id"]
        )
        assert admission["action"] == "admit"
        return admission["active"]

    return bank, rows, admit


def test_abstract_prior_context_then_transfer_and_retire_locally(evidence):
    bank, rows, admit = evidence
    original = admit(["raw", "csv"])
    proposal = manage(bank, OWNER, "propose", rows("dev", ["raw", "tsv"], policy=original))
    recipe = proposal["recipe"]
    assert recipe["generalized"] and recipe["contexts"] == 2
    assert recipe["support"] == 6 and recipe["when"] == ["raw"]
    assert recipe["require"] == ["artifact"]
    held = rows("validation", ["raw", "tsv"]) + rows("validation", ["raw", "json"])
    validated = manage(bank, OWNER, "validate", held, proposal["id"])
    assert validated["action"] == "admit" and validated["contexts"] == 2
    assert validated["n"] == validated["gains"] == 6
    policy = validated["active"]
    assert resolve_rule(policy, FLOW, ["raw", "new"])["id"] == proposal["id"]
    assert not resolve_rule(policy, FLOW, ["csv", "new"])
    correction = rows("feedback", ["raw", "new"], 1, policy=policy, step=None, loss=True)
    assert manage(bank, OWNER, "feedback", correction)["active"] == original
    # This additional context cannot resurrect the same harmful generalization.
    retry = manage(bank, OWNER, "propose", rows("dev", ["raw", "xml"]))
    assert retry["recipe"]["when"] == ["raw", "xml"]


def test_only_independent_winning_contexts_count_for_validation(evidence):
    bank, rows, _ = evidence
    assert manage(bank, OWNER, "propose", rows("dev", ["raw", "csv"], 2))["action"] == "accumulate"
    proposal = manage(bank, OWNER, "propose", rows("dev", ["raw", "tsv"], 2))
    assert proposal["recipe"]["when"] == ["raw"]
    held = rows("validation", ["raw", "csv"], 6) + rows("validation", ["raw", "tsv"], neutral=True)
    decision = manage(bank, OWNER, "validate", held, proposal["id"])
    assert decision["contexts"] == 1 and decision["p_value"] <= 0.05
    assert decision["action"] == "defer" and not decision["active"]
    with pytest.raises(ValueError, match="consumed"):
        manage(bank, OWNER, "validate", rows("validation", ["raw", "other"], 6), proposal["id"])


def test_no_unconditional_inference_or_mixing_routes_or_contracts(evidence):
    bank, rows, _ = evidence
    batch = rows("dev", ["csv"], 2) + rows("dev", ["tsv"], 2)
    batch += rows("dev", ["raw", "one"], 2, key="route-stage-v1")
    batch += rows("dev", ["raw", "two"], 2, key="route-other-v1")
    batch += rows("dev", ["raw", "three"], 2, contract=["structured"])
    batch += rows("dev", ["raw", "four"], 2, step="sort")
    assert manage(bank, OWNER, "propose", batch)["action"] == "accumulate"


def test_validation_needs_variation_outside_the_frozen_condition(evidence):
    bank, rows, _ = evidence
    dev = rows("dev", ["raw", "one"]) + rows("dev", ["raw", "two"])
    proposal = manage(bank, OWNER, "propose", dev)
    held = rows("validation", ["raw", "legacy", "a"]) + rows("validation", ["raw", "legacy", "b"])
    result = manage(bank, OWNER, "validate", held, proposal["id"])
    assert result["contexts"] == 2 and result["action"] == "defer"


def test_special_case_keeps_its_original_action_and_evidence(evidence):
    bank, rows, admit = evidence
    existing = admit(["raw", "legacy"], step="custom")

    def mixed(split):
        return rows(split, ["raw", "a"]) + rows(split, ["raw", "b"])

    proposal = manage(bank, OWNER, "propose", mixed("dev"))
    promoted = manage(bank, OWNER, "validate", mixed("validation"), proposal["id"])
    active = promoted["active"]
    assert resolve_rule(active, FLOW, ["raw", "legacy"]) == existing[FLOW]
    assert resolve_rule(active, FLOW, ["raw", "new"])["steps"] == ["normalize"]


def test_changed_comparator_does_not_lend_its_evidence(evidence):
    bank, rows, admit = evidence
    parent = admit([], step="initial")
    first = admit(["raw", "csv"], policy=parent)
    replaced = admit([], policy=first, step="new")
    candidate = manage(bank, OWNER, "propose", rows("dev", ["raw", "tsv"], policy=replaced))
    assert candidate["recipe"]["parent"] == replaced[FLOW]["id"]
    assert candidate["recipe"]["when"] == ["raw", "tsv"]
    assert candidate["recipe"]["support"] == 3


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"ineligible": True}, "Ineligible"),
        ({"raw_ok": False}, "base contract"),
        ({"base_require": ["checksum"]}, "base contract"),
        ({"base_require": ["structured"]}, "Mismatched"),
        ({"source": "auto"}, "incumbent"),
        ({"invocation": digest("other decision")}, "Mismatched"),
        ({"table": {"mode": "fallback"}}, "Mismatched"),
        ({"outputs": ["other.csv"]}, "Mismatched"),
    ],
)
def test_pairs_reject_confounds_and_false_success(evidence, changes, message):
    bank, rows, _ = evidence
    data = rows("dev", ["raw"])
    record = data[0]["candidate"]["execution"]
    record.pop("sha256")
    record.update(changes)
    record["sha256"] = digest(record)
    with pytest.raises(ValueError, match=message):
        manage(bank, OWNER, "propose", data)
    assert not manage(bank, OWNER, "history")["events"]


def test_episode_selects_one_matching_decision_across_owners(tmp_path, evidence):
    bank, rows, _ = evidence
    episodes = []
    for i, row in enumerate(rows("dev", ["ready"], key="route-next-v1")):
        for side in ("baseline", "candidate"):
            path = tmp_path / f"{i}-{side}.json"
            target = row[side]["execution"]
            sibling = target | {"task": digest(["other", i]), "owner": "prism"}
            trace = {
                "schema": "md-sequence/1",
                "run_id": path.stem,
                "role": "prism",
                "decisions": [sibling, target],
                "transitions": [{"stage": "first"}, {"stage": "second"}],
            }
            for rec in trace["decisions"]:
                rec.pop("sha256")
                rec["run"] = digest(path.stem)
                rec["output"] = digest(trace["transitions"])
                rec["sha256"] = digest(rec)
            path.write_text(json.dumps(trace))
            episodes.append(
                {
                    "schema": "md-episode/1",
                    "episode_id": path.stem,
                    "harness_version": "test",
                    "profile": "lead-e2e",
                    "task_id": str(i),
                    "split": "dev",
                    "status": "done",
                    "verified": True,
                    "trace_path": path.name,
                    "passed": row[side]["passed"],
                }
            )
    export = tmp_path / "episodes.json"
    export.write_text(json.dumps({"episodes": episodes}))
    proposal = manage(bank, OWNER, "propose", load_pairs(export))
    assert proposal["recipe"]["interface"] == "route-next-v1"
    trace["decisions"].append(target)
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="exactly one"):
        load_pairs(export)
    trace["decisions"].pop()
    target["steps"] = ["tampered"]
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="digest"):
        load_pairs(export)

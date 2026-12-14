"""A missing, reproducible table capability can be learned across isolated dev tasks."""

import json

import pytest

from md_harness.bridges.review import digest
from md_harness.dispatch.adaptation import prepare_table
from md_harness.dispatch.synthesis import synthesize
from md_harness.dispatch.table_tools import transform
from md_harness.host.installer import install_profile
from md_harness.rsi import cli
from md_harness.rsi.table_tools import manage
from md_harness.rsi.transfer import snapshot

OWNER = "molcat"


def example(i, split="dev"):
    return {
        "owner": OWNER,
        "task_id": f"private-ticket-{i}",
        "split": split,
        "verified": True,
        "input": [{"part": f"  PRIVATE-{i} ", "partNo": f"{i:03}"}],
        "output": [{"label": f"private-{i}", "number": i}],
    }


def validation():
    return [example(i, "validation") for i in (4, 5, 6)]


def test_discovery_admission_live_reuse_and_retirement(tmp_path, capsys):
    bank = tmp_path / "tools.db"
    for i in (1, 2):
        assert manage(bank, OWNER, "observe", [example(i)])["action"] == "accumulate"
    path = tmp_path / "dev.json"
    path.write_text(json.dumps([example(3)]))
    args = ["--bank", str(bank), "--owner", OWNER, "--examples", str(path), "--json"]
    assert cli.main(["tool", "observe", *args]) == 0
    candidate = json.loads(capsys.readouterr().out)
    assert candidate["action"] == "propose" and candidate["support"] == 3
    assert candidate["program"] == synthesize(
        [{k: example(i)[k] for k in ("input", "output")} for i in range(1, 4)]
    )
    assert "tools" not in snapshot(bank, "lead-e2e")
    unrelated = example(14)
    unrelated["input"][0]["extra"] = True
    manage(bank, OWNER, "observe", [unrelated])
    admitted = manage(bank, OWNER, "validate", validation(), candidate["id"])
    name = admitted["tool"]
    assert admitted["action"] == "admit" and name == candidate["tool"]
    assert "tools" not in snapshot(bank, "sub-prism")
    ws = tmp_path / "case"
    install_profile("codex", "lead-e2e", ws, transfer_bank=bank)
    item = example(7, "feedback")
    (ws / "source.json").write_text(json.dumps(item["input"]))
    folder = ws / "bound"
    binding = {"input": "source.json", "fields": ["label", "number"]}
    receipt = prepare_table(OWNER, binding, ws, folder)
    assert receipt["mode"] == "exact" and receipt["tool"] == name
    assert json.loads((folder / "prepared.json").read_text()) == item["output"]
    assert prepare_table(OWNER, binding, ws, folder, replay=True) == receipt
    assert manage(bank, OWNER, "observe", [example(8)])["action"] == "covered"
    assert all(value not in bank.read_bytes() for value in (b"PRIVATE-", b"private-ticket"))

    _, item["receipt"] = transform(OWNER, name, candidate["program"], item["input"])
    item["output"][0]["number"] = 100
    event = manage(bank, OWNER, "feedback", [item], name)
    assert event["action"] == "auto_rollback"
    assert event["counterexamples"] == [digest(item["input"])]
    assert "tools" not in snapshot(bank, "lead-e2e")
    assert manage(bank, OWNER, "observe", [example(9)])["action"] == "blocked"


def test_holdout_and_partial_input_reuse_fail_atomically(tmp_path):
    bank = tmp_path / "tools.db"
    for invalid in [
        validation(),
        [example(1) | {"verified": False}],
        [example(1) | {"owner": "prism"}],
    ]:
        with pytest.raises(ValueError, match="verified dev"):
            manage(bank, OWNER, "observe", invalid)
    candidate = manage(bank, OWNER, "observe", [example(i) for i in (1, 2, 3)])
    dirty = validation()
    for key in ("input", "output"):
        dirty[-1][key].extend(example(1)[key])
    with pytest.raises(ValueError, match="Reused"):
        manage(bank, OWNER, "validate", dirty, candidate["id"])
    fresh = validation()
    fresh[-1]["output"][0]["label"] = "wrong"
    assert manage(bank, OWNER, "validate", fresh, candidate["id"])["action"] == "reject"
    assert manage(bank, OWNER, "observe", [example(7)])["action"] == "blocked"


def test_wait_for_distinguishing_examples_and_keep_negative_evidence(tmp_path):
    bank = tmp_path / "tools.db"
    for i in (1, 2, 3):
        row = example(i)
        row["input"][0]["alias"] = row["input"][0]["part"]
        assert manage(bank, OWNER, "observe", [row])["action"] == "accumulate"
    row = example(4)
    row["input"][0]["alias"] = "other"
    candidate = manage(bank, OWNER, "observe", [row])
    assert candidate["program"]["columns"]["label"]["source"] == "part"
    for i in (5, 6):
        row = example(i)
        row["input"][0]["alias"] = "other"
        if i == 5:
            row["output"][0]["label"] = "incompatible"
        assert manage(bank, OWNER, "observe", [row])["action"] == "conflict"
    with pytest.raises(ValueError, match="Stale"):
        manage(
            bank, OWNER, "validate", [example(i, "validation") for i in (7, 8, 9)], candidate["id"]
        )
    assert "tools" not in snapshot(bank, "lead-e2e")


def test_late_variation_and_longer_derivation(tmp_path):
    bank = tmp_path / "tools.db"
    for i in (1, 2, 3, 4):
        row = example(i)
        if i < 4:
            row["input"][0]["part"] = row["output"][0]["label"] = "same"
        result = manage(bank, OWNER, "observe", [row])
        if i < 4:
            assert result["action"] == "accumulate"
    assert result["action"] == "propose"
    assert result["program"]["columns"]["label"]["ops"] == ["strip", "lower"]


def test_identity_is_not_a_missing_capability(tmp_path):
    bank = tmp_path / "tools.db"
    for i, text in enumerate(("ready", " SAVE ", " FIND ", " KEEP ")):
        row = example(i)
        row["input"] = [{"name": text}]
        row["output"] = [{"name": text.strip().lower()}]
        event = manage(bank, OWNER, "observe", [row])
        assert event["support"] == i
        assert event["action"] == ("covered", "accumulate", "accumulate", "propose")[i]

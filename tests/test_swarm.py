"""Tests for the Swarm multi-role RL scenario suite (foundry, sweep, channels, witness, switchboard, mix)."""

from __future__ import annotations

import asyncio

import pytest

from palingenesis.rl.scenarios.base import BUILTIN, GENERATED, build_scenario
from palingenesis.rl.scenarios.library.swarm import (
    Channels,
    Foundry,
    Mix,
    Sweep,
    Switchboard,
    Witness,
    Workspace,
)
from palingenesis.rl.scenarios.runtime import play

ALL_SWARM = ("swarm", "foundry", "sweep", "channels", "witness", "switchboard")


def test_swarm_builtins_registered_and_generate():
    for name in ALL_SWARM:
        assert name in BUILTIN
        assert name in GENERATED
        scenario = build_scenario(name)
        rows = scenario.generate(n=10, seed=0)
        assert len(rows) == 10
        for row in rows:
            assert scenario.check_row(row) == []


def test_swarm_mix_subset_and_levels():
    mix = build_scenario("swarm", {"families": ["foundry", "sweep", "witness"]})
    rows = mix.generate(
        n=12,
        seed=0,
        families=["foundry", "sweep", "witness"],
        levels={"foundry": [1, 2], "sweep": [1]},
    )
    assert len(rows) == 12
    assert {r["family"] for r in rows} == {"foundry", "sweep", "witness"}
    assert all(r["level"] in (1, 2) for r in rows if r["family"] == "foundry")
    assert all(r["level"] == 1 for r in rows if r["family"] == "sweep")
    for row in rows:
        assert mix.check_row(row) == []

    # A row from a family excluded from this Mix instance is rejected by check_row.
    held_out = Switchboard.generate(n=1, seed=0)[0]
    assert mix.check_row(held_out)


def test_workspace_access_control_and_linting():
    row = Foundry.generate(n=1, seed=0, levels=(1,))[0]
    foundry = Foundry()
    members = list(row["members"])
    private = {m: foundry.private(row, m) for m in members}
    ws = Workspace(members, foundry.files(row), private, None)
    ws.lint = lambda member, key, value, rows: foundry.lint(row, ws, member, key, value, rows)
    s0, s1 = members[0], members[1]

    # Lead cannot read private ledgers or write out files.
    assert ws.read("lead", f"private/{s0}/ledger.tsv").startswith("ERROR: permission denied")
    assert ws.write("lead", f"out/{s0}.tsv", "C100\t10").startswith("ERROR: permission denied")
    assert ws.denied("lead") == 2

    # Lead can write briefs and PLAN.md.
    assert ws.write("lead", f"briefs/{s0}.md", "Publish C100").startswith("ok:")
    assert ws.write("lead", "PLAN.md", "wave 1").startswith("ok:")

    # Worker s0 can read its own ledger, not s1's, and cannot write briefs or s1's out file.
    assert not ws.read(f"member:{s0}", f"private/{s0}/ledger.tsv").startswith("ERROR")
    assert ws.read(f"member:{s0}", f"private/{s1}/ledger.tsv").startswith("ERROR: permission denied")
    assert ws.write(f"member:{s0}", f"briefs/{s0}.md", "hack").startswith("ERROR: permission denied")
    assert ws.write(f"member:{s0}", f"out/{s1}.tsv", "C100\t10").startswith("ERROR: permission denied")

    # Worker s0 out-file lint rejects components owned by s1 and non-integers.
    s0_cid = next(c for c, s in row["owner"].items() if s == s0)
    s1_cid = next(c for c, s in row["owner"].items() if s == s1)
    assert ws.write(f"member:{s0}", f"out/{s0}.tsv", f"{s1_cid}\t10").startswith("ERROR: nothing written")
    assert ws.write(f"member:{s0}", f"out/{s0}.tsv", f"{s0_cid}\tabc").startswith("ERROR: nothing written")
    assert ws.write(f"member:{s0}", f"out/{s0}.tsv", f"{s0_cid}\t42").startswith("ok:")
    assert ws.out[s0][s0_cid] == "42"


@pytest.mark.parametrize("name", ALL_SWARM)
def test_swarm_audit_passes(name: str):
    report = build_scenario(name).audit(n=40, seed=0)
    assert not report["failures"], f"{name} audit failures: {report['failures']}"
    assert report["oracle"]["lead"] >= 1.0
    assert report["oracle"]["worker"] >= 1.2
    for key, val in report["degenerate"].items():
        assert val <= 1e-9, f"{name} degenerate {key} earned {val}"


def test_foundry_erratum_and_impatient_lead():
    scenario = Foundry()
    rows = Foundry.generate(n=60, seed=1, levels=(2,))
    erratum_row = next(r for r in rows if r.get("erratum"))
    partners = scenario.partners()
    workers = {"worker": partners["worker"]["oracle"], "peer": partners["peer"]["oracle"]}

    # Oracle lead recovers from erratum and reaches the corrected goal.
    ep_ok = play(scenario, [erratum_row], {"lead": partners["lead"]["oracle"], **workers}, seed=11)[0][0]
    lead_ok = next(s for s in ep_ok.sessions if s.role == "lead")
    assert lead_ok.rewards["goal"] == 1.0

    # Lead that delegates and immediately exits must not hang waiting workers.
    async def impatient_lead(messages, tools):
        site = erratum_row["members"][0]
        await tools["write"](path=f"briefs/{site}.md", content="Publish your components.")
        await tools["delegate"](member=site)
        return "ANSWER: UNKNOWN"

    ep_leave = play(scenario, [erratum_row], {"lead": impatient_lead, **workers}, seed=11)[0][0]
    lead_leave = next(s for s in ep_leave.sessions if s.role == "lead")
    assert lead_leave.rewards["goal"] == 0.0

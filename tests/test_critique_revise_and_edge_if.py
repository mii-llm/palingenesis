"""Tests for CritiqueRevise scenario and edge_if deterministic verifiers."""

from __future__ import annotations

import asyncio

from palingenesis.rl.config import RewardConfig
from palingenesis.rl.edge_if import edge_if_reward, generate_edge_if_rows, verify_edge_if
from palingenesis.rl.rewards import resolve_rewards
from palingenesis.rl.scenarios.base import BUILTIN, PATTERNS, build_scenario
from palingenesis.rl.scenarios.library.critique_revise import CritiqueRevise, schema_tools, session_output
from palingenesis.rl.scenarios.runtime import Session


def test_critique_revise_registered():
    assert "critique_revise" in BUILTIN
    assert "critique_revise" in PATTERNS
    sc = build_scenario("critique_revise")
    assert isinstance(sc, CritiqueRevise)
    assert sc.roles == ("proposer", "critic", "reviser")


def test_critique_revise_finish_turns_tool_calls():
    sc = CritiqueRevise()
    sc.bind(resolve_rewards({"correct": RewardConfig(fn="palingenesis.rl.edge_if:edge_if_reward")}))
    tools = [{"type": "function", "function": {"name": "calc", "parameters": {"type": "object", "properties": {}}}}]
    wrapped = schema_tools(tools)
    assert wrapped is not None and "calc" in wrapped and hasattr(wrapped["calc"], "schema")

    s = Session("proposer", "p#1", (("", 0),), ("proposer", "", ("",)))
    s.finish = "turns"
    s.messages = [
        {"role": "user", "content": "compute"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "calc", "arguments": {"x": 2}}}]},
    ]
    out = session_output(s)
    assert "<tool_call><function=calc><parameter=x>2</parameter></function></tool_call>" in out
    assert sc.answer_of(s) == out


def test_edge_if_oracles_and_degenerates():
    rows = generate_edge_if_rows(120, seed=7)
    for r in rows:
        spec = r["edge_if"]
        if r["_oracle"]:
            assert verify_edge_if(r["_oracle"], spec) == 1.0
            assert edge_if_reward(r["_oracle"], edge_if=spec) == 1.0
        assert verify_edge_if("", spec) == 0.0
        assert verify_edge_if("CIAO " * 300, spec) == 0.0
        if spec["kind"] == "repeat_exact":
            sep = " " if spec["sep"] == "space" else ("\n" if spec["sep"] == "newline" else ", ")
            assert verify_edge_if(sep.join([spec["target"]] * (spec["n"] + 1)), spec) == 0.0
            assert verify_edge_if(sep.join([spec["target"]] * (spec["n"] - 1)), spec) == 0.0
        if spec["kind"] == "spongebob_case":
            assert verify_edge_if(spec["sentence"], spec) == 0.0
            assert verify_edge_if(spec["sentence"].upper(), spec) == 0.0


def test_critique_revise_pay_with_edge_if():
    sc = CritiqueRevise()
    sc.bind(resolve_rewards({"correct": RewardConfig(fn="palingenesis.rl.edge_if:edge_if_reward")}))
    row = next(r for r in generate_edge_if_rows(20, seed=1) if r["edge_if"]["kind"] == "repeat_exact")
    s = Session("proposer", "p#1", (("", 0),), ("proposer", "", ("",)))
    s.finish = "stop"
    s.messages = [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": row["_oracle"]}]
    grade = asyncio.run(sc.pay(s, row))
    assert grade.score == 1.0

"""Targeted regression tests for audit bug fixes and adapter-free LoRA DPO equivalence."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch


def test_normalize_messages_null_content_with_tool_calls():
    from palingenesis.validate_data import normalize_messages

    call = {"id": "c1", "type": "function", "function": {"name": "ls", "arguments": '{"p": "."}'}}
    for msg in (
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "assistant", "tool_calls": [call]},
        {"role": "assistant", "function_call": {"name": "ls", "arguments": '{"p": "."}'}},
    ):
        norm = normalize_messages({"messages": [{"role": "user", "content": "hi"}, msg]})
        assert norm is not None
        assert norm[1]["content"] == ""
        assert norm[1]["tool_calls"][0]["function"]["name"] == "ls"
        assert norm[1]["tool_calls"][0]["function"]["arguments"] == {"p": "."}

    norm_r = normalize_messages(
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "reasoning_content": "step 1"}]}
    )
    assert norm_r is not None
    assert norm_r[1]["content"] == ""
    assert norm_r[1]["reasoning"] == "step 1"


def test_save_prepared_preserves_columns_and_heterogeneous_tool_args(tmp_path: Path):
    from datasets import load_dataset

    from palingenesis.prepare import save_prepared
    from palingenesis.validate_data import normalize_messages, normalize_tools

    samples = [
        {"messages": [{"role": "user", "content": "Q0"}, {"role": "assistant", "content": "A0"}]},
        {
            "messages": [
                {"role": "user", "content": "q"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "ls", "arguments": {"p": "."}}}
                    ],
                },
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "ls",
                        "parameters": {"type": "object", "properties": {"p": {"type": "string"}}},
                    },
                }
            ],
            "chat_template_kwargs": {"enable_thinking": True},
        },
        {
            "messages": [
                {"role": "user", "content": "q"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c2", "type": "function", "function": {"name": "cat", "arguments": {"file": "x"}}}
                    ],
                },
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "cat",
                        "parameters": {"type": "object", "properties": {"file": {"type": "string"}}},
                    },
                }
            ],
        },
    ]
    out = save_prepared(samples, tmp_path, output_format="parquet")
    ds = load_dataset("parquet", data_files=str(out), split="train")
    assert set(ds.column_names) >= {"messages", "tools", "chat_template_kwargs"}
    r1 = dict(ds[1])
    m1 = normalize_messages(r1)
    t1 = normalize_tools(r1["tools"])
    assert m1[1]["tool_calls"][0]["function"]["arguments"] == {"p": "."}
    assert list(t1[0]["function"]["parameters"]["properties"].keys()) == ["p"]


def test_adagc_zero_max_grad_norm_and_gradient_release_zero_init():
    from palingenesis.memory import GradientRelease
    from palingenesis.perf import AdaGC

    lin = torch.nn.Linear(4, 4, bias=False)
    lin.weight.grad = torch.ones_like(lin.weight)
    adagc = AdaGC(lin, warmup_steps=5, global_max_norm=0.0)
    adagc.clip()
    assert torch.allclose(lin.weight.grad, torch.ones_like(lin.weight))

    # LoRA-style: A gets zero grad on step 1, non-zero grad on step 2 — must NOT freeze A permanently.
    a = torch.nn.Parameter(torch.randn(2, 4))
    b = torch.nn.Parameter(torch.zeros(4, 2))
    mod = torch.nn.Module()
    mod.a, mod.b = a, b
    opt = torch.optim.AdamW([a, b], lr=1e-1)
    gr = GradientRelease(mod, opt, adagc=AdaGC(mod, warmup_steps=0, global_max_norm=1.0))
    gr.enable()
    a0 = a.detach().clone()
    for _ in range(3):
        x = torch.randn(2, 4)
        loss = (x @ a.T @ b.T - 1.0).pow(2).sum()
        loss.backward()
    gr.disable()
    assert (a.detach() - a0).norm().item() > 0.0


def test_merge_classify_norms_and_search_safety(tmp_path: Path):
    from safetensors.torch import save_file

    from palingenesis import merge as M

    assert M.classify_module("model.layers.0.post_attention_layernorm.weight") == "norm"
    assert M.classify_module("model.layers.0.self_attn.q_proj.weight") == "self_attn"

    a, b = tmp_path / "A", tmp_path / "B"
    a.mkdir()
    b.mkdir()
    save_file({"w": torch.ones(2, 2)}, str(a / "model.safetensors"))
    save_file({"w": torch.full((2, 2), 2.0)}, str(b / "model.safetensors"))
    with pytest.raises(M.MergeError, match="input checkpoint"):
        M.merge_search([a, b], lambda _p: 1.0, best_out=b, overwrite=True)

    # NaN score must never beat a finite candidate
    calls = {"n": 0}

    def _ev(_p):
        calls["n"] += 1
        return float("nan") if calls["n"] == 1 else 0.25

    res = M.merge_search([a, b], _ev, lambdas=(), exclude_blocks=((),))
    assert not math.isnan(res["winner_score"])
    assert res["winner_score"] == pytest.approx(0.25)


def test_grading_eval_and_sql_audit_fixes():
    from palingenesis.eval import scorers as S
    from palingenesis.rl import grading as G
    from palingenesis.rl.catalog.envs import sql
    from palingenesis.rl.rewards import _boxed_letter, _command_hygiene_penalty

    assert G.extract_answer("The answer is 2.75.") == "2.75"
    assert G.extract_answer("**Answer:** 42") == "42"
    assert not G.math_equal("1000001", "1000000")
    assert G.math_equal("\\frac{3}{2}", "1\\frac{1}{2}")
    assert not G.math_equal("5.5", "1\\frac{1}{2}")
    assert not G.outputs_match("999999937", "999999938")
    assert G.extract_code("```python\nprint(1)\n```\nOutput:\n```\n1\n```").strip() == "print(1)"

    assert S.extract_choice("Option A is too small, option D is too big. \\boxed{C}") == "C"
    assert S.numeric("\\boxed{\\frac{3}{4}}", answer="0.75") == 1.0
    assert S.numeric("\\boxed{2^{10}}", answer="1024") == 1.0
    assert S.numeric("\\boxed{18 \\text{ m}^2}", answer="18") == 1.0
    assert S.numeric("It is 1000001", answer="1000000") == 0.0
    assert (
        S.function_call(
            [
                {
                    "role": "assistant",
                    "tool_calls": [{"function": {"name": "f", "arguments": '{"items":[{"name":"x","qty":2}]}'}}],
                }
            ],
            expected_calls=[{"f": {"items": [[{"name": ["x"], "qty": [2]}]]}}],
        )
        == 1.0
    )

    assert _boxed_letter("\\boxed{\\textbf{B}}", False) == "B"
    assert _boxed_letter("\\boxed{\\mathrm{C}}", False) == "C"
    assert _command_hygiene_penalty(["grep -n 'a / b' calc.py"]) == 0.0
    assert _command_hygiene_penalty(["sudo find / -name x"]) == -1.0
    assert _command_hygiene_penalty(["cd /a\nfind / -name x"]) == -1.0

    assert sql.results_equal([(2,), (1,)], [(1.0,), (2.0,)], ordered=False)
    assert not sql.is_ordered("SELECT a, RANK() OVER (PARTITION BY b ORDER BY SUM(x) DESC) FROM t")
    assert not sql.is_ordered("SELECT * FROM (SELECT a FROM t ORDER BY LOWER(a) LIMIT 5)")
    assert sql.is_ordered("SELECT a FROM t ORDER BY a DESC")


def test_self_distill_multiturn_and_nan():
    from palingenesis.opd.self_distill import build_self_distill_rows

    rows = [
        {
            "messages": [
                {"role": "user", "content": "Q1: 2+2?"},
                {"role": "assistant", "content": "4"},
                {"role": "user", "content": "Q2: capital of Italy?"},
                {"role": "assistant", "reasoning_content": "Italy -> Rome", "content": "Rome"},
            ],
            "reward": 1.0,
        },
        {"prompt": "bad", "content": "x", "reasoning": "y", "reward": float("nan")},
    ]
    out, report = build_self_distill_rows(rows)
    assert len(out) == 1
    assert len(out[0]["messages"]) == 3
    assert out[0]["messages"][-1]["content"] == "Q2: capital of Italy?"
    assert out[0]["answer"] == "Rome"
    assert report["skipped_unscored"] == 1

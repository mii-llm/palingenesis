"""CPU unit tests for Tier 1-3 post-training primitives:
- Tier 1A: DriftSentinel (embed_head vs trunk L2^2 drift, sharpening alert, mismatch_k3 LR backoff)
- Tier 1B: Block-wise merge_search & `pgs merge search` CLI (soup, interp, exclude_blocks, paired CI, Pareto)
- Tier 1C: Screen triage (`screen.triage`, `--triage`) & zero-pass hint bootstrapping (`_with_hint`, `_group`)
- Tier 2A: Mid-episode forking / Tree-GRPO (`error_fork_prefix`, `_branch_from_errors`)
- Tier 2B: Verified self-distillation (`teachers.<name>.model: self`, `build_self_distill_rows`, `pgs distill-self`)
- Tier 2C: Annealed grammar/schema-guided rollouts (`_annealed_guided_sampling`, `Sampling.guided_json/regex`)
- Tier 3:  Closed-loop regression diff & DPO repair exporter (`diff_runs`, `_first_diverging_turn`, `pgs diff-run`)
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file

from palingenesis.diff_run import _first_diverging_turn, diff_runs
from palingenesis.diff_run import main as diff_run_main
from palingenesis.merge import main as merge_main
from palingenesis.merge import merge_search
from palingenesis.opd.config import OPDConfig
from palingenesis.opd.rollout import Sampling
from palingenesis.opd.self_distill import build_self_distill_rows
from palingenesis.opd.self_distill import main as distill_self_main
from palingenesis.rl.config import RLConfig, RLConfigError
from palingenesis.rl.pipeline import (
    RLPipeline,
    Trajectory,
    _annealed_guided_sampling,
    _with_hint,
    error_fork_prefix,
    fork_prefix_with_reason,
)
from palingenesis.rl.screen import triage
from palingenesis.rl.sentinel import DriftSentinel

# ---------------------------------------------------------------------------
# Tier 1A: DriftSentinel
# ---------------------------------------------------------------------------


class _TinyLM(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(16, 8)
        self.layers = torch.nn.Linear(8, 8, bias=False)
        self.lm_head = torch.nn.Linear(8, 16, bias=False)


def test_drift_sentinel_embed_vs_trunk_and_warning(caplog: pytest.LogCaptureFixture) -> None:
    model = _TinyLM()
    sentinel = DriftSentinel(model, drift_every=2, embed_energy_warn=0.40)

    # Perturb embed_tokens by +1.0 (128 elems -> sq=128) and layers by +0.1 (64 elems -> sq=0.64)
    with torch.no_grad():
        model.embed_tokens.weight.add_(1.0)
        model.layers.weight.add_(0.1)

    # Step 1: not a multiple of drift_every -> no drift metrics
    assert sentinel.observe_step(1, {}, model) == {}

    # Step 2: emits exact L2 norms and warns once when embed_energy > 0.40
    with caplog.at_level(logging.WARNING):
        m = sentinel.observe_step(2, {}, model)
    assert math.isclose(m["drift/embed_l2"], math.sqrt(128.0), rel_tol=1e-4)
    assert math.isclose(m["drift/trunk_l2"], math.sqrt(0.64), rel_tol=1e-4)
    assert math.isclose(m["drift/embed_energy"], 128.0 / 128.64, rel_tol=1e-4)
    assert any("train.embed_eps: 1e-8" in rec.message for rec in caplog.records)

    # Second drift check does not duplicate warning
    caplog.clear()
    m2 = sentinel.observe_step(4, {}, model)
    assert "drift/embed_energy" in m2
    assert not caplog.records


def test_drift_sentinel_sharpening_and_mismatch_backoff(caplog: pytest.LogCaptureFixture) -> None:
    sentinel = DriftSentinel(
        drift_every=0,
        sharpening_window=4,
        sharpening_delta=0.05,
        mismatch_threshold=0.02,
        backoff_factor=0.5,
        min_lr_scale=0.25,
    )
    # 2 early steps: pass@1=0.40, pass@4=0.80 -> 2 late steps: pass@1=0.55, pass@4=0.70 (sharpening!)
    seq = [
        {"pass@1": 0.40, "pass@4": 0.80, "policy/mismatch_k3": 0.005},
        {"pass@1": 0.42, "pass@4": 0.80, "policy/mismatch_k3": 0.03},  # backoff #1 -> 0.5
        {"pass@1": 0.54, "pass@4": 0.72, "policy/mismatch_k3": 0.04},  # backoff #2 -> 0.25 (floor)
        {"pass@1": 0.56, "pass@4": 0.68, "policy/mismatch_k3": 0.05},  # stays at 0.25 floor, sharpening alert!
    ]
    out_last: dict[str, float] = {}
    with caplog.at_level(logging.WARNING):
        for step, metrics in enumerate(seq, 1):
            out_last = sentinel.observe_step(step, metrics)

    assert out_last["sentinel/sharpening_alert"] == 1.0
    assert out_last["sentinel/lr_scale"] == pytest.approx(0.25)
    assert out_last["sentinel/lr_backoffs"] == 2.0
    assert any("loss.pass_k: 2" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# Tier 1B: Block-Wise Merge & Soup Pareto Search
# ---------------------------------------------------------------------------


def _write_tiny_ckpt(path: Path, embed_val: float, trunk_val: float) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "model.embed_tokens.weight": torch.full((4, 4), embed_val, dtype=torch.float32),
            "model.layers.0.self_attn.q_proj.weight": torch.full((4, 4), trunk_val, dtype=torch.float32),
            "lm_head.weight": torch.full((4, 4), embed_val, dtype=torch.float32),
        },
        str(path / "model.safetensors"),
    )
    (path / "config.json").write_text(json.dumps({"model_type": "tiny"}))
    return path


def test_merge_search_selects_embed_excluded_transplant_and_cleans_temps(tmp_path: Path) -> None:
    # Anchor A has good embed (0.0), weak trunk (0.0).
    # Candidate B has corrupted embed (10.0), strong trunk (2.0).
    # Only transplant excluding embed_head keeps embed=0.0 AND trunk=2.0 -> highest score!
    ckpt_a = _write_tiny_ckpt(tmp_path / "ckpt_a", embed_val=0.0, trunk_val=0.0)
    ckpt_b = _write_tiny_ckpt(tmp_path / "ckpt_b", embed_val=10.0, trunk_val=2.0)
    work_dir = tmp_path / "work"
    best_out = tmp_path / "winner"

    def evaluator(model_dir: Path) -> dict[str, Any]:
        tensors = load_file(str(model_dir / "model.safetensors"))
        emb = float(tensors["model.embed_tokens.weight"].mean().item())
        trunk = float(tensors["model.layers.0.self_attn.q_proj.weight"].mean().item())
        # Reward high trunk, penalize drifted embed
        primary = trunk - 0.5 * abs(emb)
        aux = -abs(emb)
        item_scores = [primary + 0.01 * i for i in range(6)]
        return {"score": primary, "embed_clean": aux, "scores": item_scores}

    res = merge_search(
        [ckpt_a, ckpt_b],
        evaluator,
        lambdas=(0.25, 0.75),
        exclude_blocks=((), ("embed_head",)),
        primary_metric="score",
        pareto_metrics=("score", "embed_clean"),
        best_out=best_out,
        work_dir=work_dir,
        seed=42,
    )

    assert res["winner"] == "transplant_ckpt_b_no_embed_head"
    assert res["winner_score"] == pytest.approx(2.0, abs=1e-4)
    # Temp candidate dirs cleaned up when keep_all=False
    assert list(work_dir.iterdir()) == []
    # Winning checkpoint materialized with clean embed=0.0 and trunk=2.0
    win_tensors = load_file(str(best_out / "model.safetensors"))
    assert float(win_tensors["model.embed_tokens.weight"].mean().item()) == pytest.approx(0.0, abs=1e-5)
    assert float(win_tensors["model.layers.0.self_attn.q_proj.weight"].mean().item()) == pytest.approx(2.0, abs=1e-5)
    # Paired bootstrap CI populated on non-baseline candidates
    winner_row = res["candidates"][0]
    assert winner_row["pareto"] is True
    assert winner_row["paired_vs_base"]["diff"] == pytest.approx(2.0, abs=1e-4)


def test_merge_search_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ckpt_a = _write_tiny_ckpt(tmp_path / "a", embed_val=0.0, trunk_val=0.0)
    ckpt_b = _write_tiny_ckpt(tmp_path / "b", embed_val=4.0, trunk_val=3.0)
    out_dir = tmp_path / "best_cli"

    # Tiny inline python evaluator called via --eval-cmd (uses safetensors.numpy to avoid torch import latency)
    eval_script = tmp_path / "eval_one.py"
    eval_script.write_text(
        "import json, sys\n"
        "from safetensors import safe_open\n"
        "with safe_open(sys.argv[1] + '/model.safetensors', framework='numpy') as f:\n"
        "    e = float(f.get_tensor('model.embed_tokens.weight').mean())\n"
        "    tr = float(f.get_tensor('model.layers.0.self_attn.q_proj.weight').mean())\n"
        "print(json.dumps({'score': tr - e}))\n"
    )
    rc = merge_main(
        [
            "search",
            str(ckpt_a),
            str(ckpt_b),
            "--eval-cmd",
            f"{sys.executable} {eval_script} {{model}}",
            "--lambdas",
            "0.5",
            "--exclude-blocks",
            "embed_head",
            "-o",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["winner"] == "transplant_b_no_embed_head"
    assert (out_dir / "model.safetensors").exists()


# ---------------------------------------------------------------------------
# Tier 1C: Screen Triage & Zero-Pass Hint Bootstrapping
# ---------------------------------------------------------------------------


def test_screen_triage_buckets_and_zero_pass_warning() -> None:
    records = [
        ({"family": "hard_if", "prompt": "p1"}, {"n": 4, "scored": 4, "passed": 0, "pass_rate": 0.0}),
        ({"family": "hard_if", "prompt": "p2"}, {"n": 4, "scored": 4, "passed": 0, "pass_rate": 0.0}),
        ({"family": "hard_if", "prompt": "p3"}, {"n": 4, "scored": 4, "passed": 2, "pass_rate": 0.5}),
        ({"family": "easy_math", "prompt": "p4"}, {"n": 4, "scored": 4, "passed": 4, "pass_rate": 1.0}),
        ({"family": "easy_math", "prompt": "p5"}, {"n": 4, "scored": 4, "passed": 2, "pass_rate": 0.5}),
    ]
    report = triage(records, families=["family"], zero_pass_warn=0.5)
    assert report["zero_pass"] == 2
    assert report["frontier"] == 2
    assert report["too_easy"] == 1
    assert report["families"]["hard_if"]["zero_pass_share"] == pytest.approx(2 / 3, rel=1e-3)
    assert len(report["warnings"]) == 1
    assert "hard_if" in report["warnings"][0]


def test_with_hint_formats_string_and_messages_prompts() -> None:
    r_str = _with_hint({"prompt": "Solve x+1=3", "hint": "Subtract 1"}, "hint", "Hint: {hint}", "prompt")
    assert "Solve x+1=3" in r_str["prompt"]
    assert "Hint: Subtract 1" in r_str["prompt"]

    r_msg = _with_hint(
        {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}], "hint": "Try bash"},
        "hint",
        "Hint: {hint}",
        "messages",
    )
    assert r_msg["messages"][-1]["content"] == "Q\n\nHint: Try bash"
    assert r_msg["messages"][0]["content"] == "S"


def test_rl_group_hint_bootstrapping_rescues_zero_pass_group() -> None:
    cfg = RLConfig()
    cfg.rollout.group_size = 2
    cfg.rollout.hint_field = "hint"
    cfg.rollout.hint_rollouts = 1
    cfg.data.success_threshold = 0.5

    pipe = RLPipeline.__new__(RLPipeline)
    pipe.config = cfg
    pipe.env_pool = None
    pipe.group_ids = iter(range(100))
    pipe.weights = type("_W", (), {"version": 0})()
    pipe.sampler = type("_S", (), {"observe": lambda *a, **kw: None})()

    async def fake_episode(row, gid, temperature, training, skip=False, replay_prefix=None):
        is_hinted = "Hint:" in str(row.get("prompt", ""))
        t = Trajectory(row, gid, [1, 2], [{"role": "user", "content": str(row.get("prompt"))}])
        t.scored = True
        t.reward = 1.0 if is_hinted else 0.0
        t.info["raw_reward"] = t.reward
        return t, None

    async def fake_score(group, envs):
        return None

    pipe._episode = fake_episode  # type: ignore[method-assign]
    pipe._score = fake_score  # type: ignore[method-assign]

    group = asyncio.run(pipe._group(0, {"prompt": "Hard task", "hint": "Check line 5"}, 1.0, 2, training=True))
    assert len(group) == 2
    rescued = [t for t in group if t.info.get("hint_rescued")]
    assert len(rescued) == 1
    assert rescued[0].reward == 1.0
    assert sum(t.reward for t in group) == 1.0


# ---------------------------------------------------------------------------
# Tier 2A: Mid-Episode Forking / Tree-GRPO
# ---------------------------------------------------------------------------


def _make_multiturn_failed_trajectory() -> Trajectory:
    prompt = [{"role": "user", "content": "Fix the bug in app.py"}]
    turn0_asst = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path":"app.py"}'}}
        ],
    }
    turn0_tool = {"role": "tool", "tool_call_id": "c1", "name": "read", "content": "def f(): return 1"}
    turn1_asst = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "bash", "arguments": '{"cmd":"bad"}'}}],
    }
    turn1_tool = {"role": "tool", "tool_call_id": "c2", "name": "bash", "content": "error"}
    traj = Trajectory(
        {"prompt": "Fix the bug in app.py"},
        0,
        [1, 2, 3],
        prompt + [turn0_asst, turn0_tool, turn1_asst, turn1_tool],
    )
    traj.scored = True
    traj.reward = 0.0
    traj.info["raw_reward"] = 0.0
    traj.info["prompt"] = prompt
    traj.info["timing"] = {
        "turns": [
            {"tools": [{"name": "read", "failed": False}]},
            {"tools": [{"name": "bash", "failed": True}]},
        ]
    }
    return traj


def test_error_fork_prefix_and_branch_from_errors() -> None:
    traj = _make_multiturn_failed_trajectory()
    prefix = error_fork_prefix(traj)
    assert prefix is not None
    # Prefix must include turn 0 assistant + tool result, stopping strictly before turn 1 failing call
    assert len(prefix) == 2
    assert prefix[0]["role"] == "assistant"
    assert prefix[1]["role"] == "tool"

    cfg = RLConfig()
    cfg.rollout.branch_at_error = True
    cfg.rollout.branch_max_forks = 1
    cfg.rollout.branch_size = 3
    cfg.data.success_threshold = 0.5

    pipe = RLPipeline.__new__(RLPipeline)
    pipe.config = cfg
    pipe.env_pool = None
    pipe.group_ids = iter(range(10, 50))
    seen_prefixes: list[Any] = []

    async def fake_episode(row, gid, temperature, training, skip=False, replay_prefix=None):
        seen_prefixes.append(replay_prefix)
        t = Trajectory(row, gid, [10, 11, 12], [{"role": "user", "content": "p"}])
        t.scored = True
        t.reward = 1.0 if len(seen_prefixes) == 1 else 0.0
        return t, None

    async def fake_score(group, envs):
        return None

    pipe._episode = fake_episode  # type: ignore[method-assign]
    pipe._score = fake_score  # type: ignore[method-assign]

    fork_groups = asyncio.run(pipe._branch_from_errors([traj], 1.0))
    assert len(fork_groups) == 1
    assert len(fork_groups[0]) == 3
    assert all(p == prefix for p in seen_prefixes)
    assert all(t.info.get("forked_prefix_messages") == 2 for t in fork_groups[0])
    assert all(t.info.get("forked_reason") == "error" for t in fork_groups[0])
    # All sibling forks share identical prompt_ids -> collapses under train.packing: tree
    assert len({tuple(t.prompt_ids) for t in fork_groups[0]}) == 1


def _make_turn_trajectory(turns_spec: list[tuple[str, dict[str, Any], str, bool]]) -> Trajectory:
    """Build a multi-turn failed Trajectory from `(tool_name, args_dict, result_text, failed)` tuples."""
    prompt = [{"role": "user", "content": "Fix the failing tests"}]
    msgs: list[dict[str, Any]] = list(prompt)
    timing_turns: list[dict[str, Any]] = []
    for idx, (name, args, result, failed) in enumerate(turns_spec):
        cid = f"c{idx}"
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": cid, "name": name, "content": result})
        timing_turns.append({"tools": [{"name": name, "failed": failed}]})
    traj = Trajectory({"prompt": "Fix the failing tests"}, 0, [1, 2, 3], msgs)
    traj.scored = True
    traj.reward = 0.0
    traj.info["raw_reward"] = 0.0
    traj.info["prompt"] = prompt
    traj.info["timing"] = {"turns": timing_turns}
    return traj


def test_branch_at_loop_prefix_selection_and_interaction_with_branch_at_error() -> None:
    # 1) 16-turn episode with NO tool failures that loops starting at turn 5 (repeating pytest after turn 3 edit)
    turns_16: list[tuple[str, dict[str, Any], str, bool]] = [
        ("read", {"path": "a.py"}, "code a", False),  # turn 0
        ("read", {"path": "b.py"}, "code b", False),  # turn 1
        ("bash", {"command": "pytest"}, "1 failed in 0.02s", False),  # turn 2
        ("edit", {"path": "a.py", "new_str": "fix"}, "edited", False),  # turn 3 (resets read history)
        ("bash", {"command": "pytest"}, "1 failed in 0.03s", False),  # turn 4 (fresh check after edit)
    ]
    # Turns 5..15 repeat identical pytest call with same normalized output
    for k in range(5, 16):
        turns_16.append(("bash", {"command": "pytest"}, f"1 failed in 0.{k:02d}s", False))
    looping_16 = _make_turn_trajectory(turns_16)

    # Default branch_at_loop=False preserves exact error_fork_prefix fallback (last turn = turn 15 -> 30 msgs)
    err_only = fork_prefix_with_reason(looping_16, branch_at_error=True, branch_at_loop=False)
    assert err_only is not None
    assert len(err_only[0]) == 30
    assert err_only[1] == "error"
    assert error_fork_prefix(looping_16) == err_only[0]

    # branch_at_loop=True alone cuts strictly before turn 5 (10 messages: turns 0..4), NOT turn 15
    loop_only = fork_prefix_with_reason(looping_16, branch_at_error=False, branch_at_loop=True)
    assert loop_only is not None
    assert len(loop_only[0]) == 10
    assert loop_only[1] == "loop"
    assert error_fork_prefix(looping_16, branch_at_error=False, branch_at_loop=True) == loop_only[0]

    # Both enabled on non-failing looping episode still cuts at turn 5 (loop), not fallback turn 15
    both_no_err = fork_prefix_with_reason(looping_16, branch_at_error=True, branch_at_loop=True)
    assert both_no_err is not None
    assert len(both_no_err[0]) == 10
    assert both_no_err[1] == "loop"

    # 2) Non-looping failed episode: branch_at_loop=True alone must NOT fork (returns None)
    non_looping = _make_turn_trajectory(
        [
            ("read", {"path": "a.py"}, "code a", False),
            ("read", {"path": "b.py"}, "code b", False),
            ("edit", {"path": "a.py", "new_str": "try1"}, "edited", False),
        ]
    )
    assert fork_prefix_with_reason(non_looping, branch_at_error=False, branch_at_loop=True) is None
    assert error_fork_prefix(non_looping, branch_at_error=False, branch_at_loop=True) is None

    # 3) Both enabled: loop BEFORE error -> picks earlier (loop at turn 1 < error at turn 2)
    loop_before_error = _make_turn_trajectory(
        [
            ("read", {"path": "a.py"}, "code a", False),  # turn 0
            ("read", {"path": "a.py"}, "code a", False),  # turn 1: first repeat
            ("bash", {"command": "bad"}, "exit 1", True),  # turn 2: first tool failure
        ]
    )
    res_lbe = fork_prefix_with_reason(loop_before_error, branch_at_error=True, branch_at_loop=True)
    assert res_lbe is not None
    assert len(res_lbe[0]) == 2  # turns 0 only (before turn 1)
    assert res_lbe[1] == "loop"

    # 4) Both enabled: error BEFORE loop -> picks earlier (error at turn 1 < loop at turn 3)
    error_before_loop = _make_turn_trajectory(
        [
            ("read", {"path": "a.py"}, "code a", False),  # turn 0
            ("bash", {"command": "bad"}, "exit 1", True),  # turn 1: first tool failure
            ("read", {"path": "b.py"}, "code b", False),  # turn 2
            ("read", {"path": "b.py"}, "code b", False),  # turn 3: first repeat
        ]
    )
    res_ebl = fork_prefix_with_reason(error_before_loop, branch_at_error=True, branch_at_loop=True)
    assert res_ebl is not None
    assert len(res_ebl[0]) == 2  # turn 0 only (before turn 1)
    assert res_ebl[1] == "error"


def test_branch_at_loop_end_to_end_and_outcome_stats() -> None:
    looping = _make_turn_trajectory(
        [
            ("read", {"path": "a.py"}, "code a", False),
            ("read", {"path": "a.py"}, "code a", False),
            ("read", {"path": "a.py"}, "code a", False),
        ]
    )
    non_looping = _make_turn_trajectory(
        [
            ("read", {"path": "a.py"}, "code a", False),
            ("read", {"path": "b.py"}, "code b", False),
        ]
    )

    cfg = RLConfig()
    cfg.rollout.branch_at_error = False
    cfg.rollout.branch_at_loop = True
    cfg.rollout.branch_max_forks = 2
    cfg.rollout.branch_size = 3
    cfg.data.success_threshold = 0.5

    pipe = RLPipeline.__new__(RLPipeline)
    pipe.config = cfg
    pipe.env_pool = None
    pipe.sampler = SimpleNamespace(queue_on=False)
    pipe.group_ids = iter(range(10, 50))
    seen_prefixes: list[Any] = []

    async def fake_episode(row, gid, temperature, training, skip=False, replay_prefix=None):
        seen_prefixes.append(replay_prefix)
        t = Trajectory(row, gid, [10, 11], [{"role": "user", "content": "p"}])
        t.append_generated([12], [-0.1], 1)
        t.finish = "stop"
        t.scored = True
        # ALL loop forks pass -> zero-variance group (would be dropped from `kept`, still tracked in `_outcome_stats`)
        t.reward = 1.0
        t.info["raw_reward"] = 1.0
        return t, None

    async def fake_score(group, envs):
        return None

    pipe._episode = fake_episode  # type: ignore[method-assign]
    pipe._score = fake_score  # type: ignore[method-assign]

    # Only the looping trajectory forks; the non-looping trajectory is skipped
    orig_group = [non_looping, looping]
    fork_groups = asyncio.run(pipe._branch_from_errors(orig_group, 1.0))
    assert len(fork_groups) == 1
    assert len(fork_groups[0]) == 3
    assert all(len(p) == 2 for p in seen_prefixes)
    assert all(t.info.get("forked_reason") == "loop" for t in fork_groups[0])
    assert all(t.info.get("forked_prefix_messages") == 2 for t in fork_groups[0])

    # _outcome_stats sees ALL finished groups (including all-pass zero-variance fork groups) while keeping
    # outcome/pass@1 uncontaminated by mid-episode forks.
    stats = pipe._outcome_stats([orig_group, *fork_groups])
    assert stats["rollout/loop_fork_share"] == pytest.approx(3 / 5)
    assert stats["rollout/loop_fork_pass"] == pytest.approx(1.0)
    assert stats["outcome/pass@1"] == pytest.approx(0.0)

    # Partial solve rate (1 of 3 loop forks passes)
    fork_groups[0][1].reward = 0.0
    fork_groups[0][1].info["raw_reward"] = 0.0
    fork_groups[0][2].reward = 0.0
    fork_groups[0][2].info["raw_reward"] = 0.0
    stats_partial = pipe._outcome_stats([orig_group, *fork_groups])
    assert stats_partial["rollout/loop_fork_share"] == pytest.approx(3 / 5)
    assert stats_partial["rollout/loop_fork_pass"] == pytest.approx(1 / 3)

    # Error-only forks must NOT emit loop_fork metrics
    for t in fork_groups[0]:
        t.info["forked_reason"] = "error"
    stats_err = pipe._outcome_stats([orig_group, *fork_groups])
    assert "rollout/loop_fork_share" not in stats_err
    assert "rollout/loop_fork_pass" not in stats_err


def test_branch_at_loop_config_validation(tmp_path: Path) -> None:
    ds = tmp_path / "train.jsonl"
    ds.write_text('{"prompt": "hi", "answer": "1"}\n')

    def _base_cfg() -> RLConfig:
        cfg = RLConfig()
        cfg.set("model.policy", "Qwen/Qwen3-0.6B", where="test")
        cfg.set("data.dataset", str(ds), where="test")
        cfg.set("rewards.exact.fn", "exact", where="test")
        return cfg

    # branch_at_loop alone validates cleanly
    c1 = _base_cfg()
    c1.set("rollout.branch_at_loop", True, where="test")
    c1.validate()
    assert c1.rollout.branch_at_loop is True
    assert c1.rollout.branch_at_error is False

    # branch_at_loop + branch_at_error together validate cleanly
    c2 = _base_cfg()
    c2.set("rollout.branch_at_error", True, where="test")
    c2.set("rollout.branch_at_loop", True, where="test")
    c2.validate()
    assert c2.rollout.branch_at_error is True
    assert c2.rollout.branch_at_loop is True

    # Invalid branch_size rejected when branch_at_loop is enabled
    c3 = _base_cfg()
    c3.set("rollout.branch_at_loop", True, where="test")
    c3.set("rollout.branch_size", 1, where="test")
    with pytest.raises(RLConfigError, match="branch_size"):
        c3.validate()


# ---------------------------------------------------------------------------
# Tier 2B: Verified Self-Distillation (model: self + pgs distill-self)
# ---------------------------------------------------------------------------


def test_opd_config_resolves_self_teacher(tmp_path: Path) -> None:
    dummy_data = tmp_path / "prompts.jsonl"
    dummy_data.write_text('{"messages": [{"role": "user", "content": "hi"}]}\n')
    cfg = OPDConfig()
    cfg.set("model.student", "Qwen/Qwen3.5-0.8B", where="test")
    cfg.set("teachers.self_priv.model", "self", where="test")
    cfg.set("sources.s1.path", str(dummy_data), where="test")
    cfg.set("sources.s1.teacher", "self_priv", where="test")
    cfg.validate()
    assert cfg.teachers["self_priv"].model == "Qwen/Qwen3.5-0.8B"


def test_self_distill_builder_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = [
        # Same prompt: two passing Think traces -> prefer shorter verified reasoning
        {
            "prompt": "What is 17 * 23?",
            "response": "<think>17*20=340, 17*3=51, 340+51=391.</think>391",
            "reward": 1.0,
            "family": "math",
        },
        {
            "prompt": "What is 17 * 23?",
            "response": "<think>Let me think very long and carefully... 17 times 23 is 391 indeed.</think>391",
            "reward": 1.0,
            "family": "math",
        },
        # Failed trace -> filtered out
        {
            "prompt": "What is 2 + 2?",
            "response": "<think>Maybe 5?</think>5",
            "reward": 0.0,
        },
        # No reasoning -> filtered out in think_to_plain mode
        {
            "prompt": "Capital of Italy?",
            "response": "Rome",
            "reward": 1.0,
        },
    ]
    out, report = build_self_distill_rows(rows, mode="think_to_plain")
    assert report["prompts_kept"] == 1
    assert report["skipped_failed"] == 1
    assert report["skipped_no_reasoning"] == 1
    rec = out[0]
    assert rec["answer"] == "391"
    assert "17*20=340" in rec["privileged"]
    assert rec["chat_template_kwargs"] == {"enable_thinking": False}
    assert rec["family"] == "math"

    # Best-of-K mode keeps non-reasoning passing rows too
    out_bok, _ = build_self_distill_rows(rows, mode="best_of_k")
    assert len(out_bok) == 2

    # CLI end-to-end
    in_file = tmp_path / "eval_think.jsonl"
    in_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out_file = tmp_path / "self_kd.jsonl"
    rc = distill_self_main([str(in_file), "-o", str(out_file), "--mode", "think_to_plain", "--json"])
    assert rc == 0
    cli_rep = json.loads(capsys.readouterr().out)
    assert cli_rep["prompts_kept"] == 1
    assert out_file.exists()


# ---------------------------------------------------------------------------
# Tier 2C: Annealed Grammar/Schema-Guided Rollouts
# ---------------------------------------------------------------------------


def test_annealed_guided_sampling_decays_to_unconstrained() -> None:
    cfg = RLConfig()
    cfg.rollout.guided_steps = 10
    cfg.rollout.guided_schema_field = "schema"

    schema_row = {"prompt": "Return JSON", "schema": {"type": "object", "properties": {"x": {"type": "integer"}}}}
    regex_row = {"prompt": "Return code", "schema": r"[A-Z]{3}-\d{2}"}

    # At version 0 (prob=1.0), always attaches guided_json or guided_regex
    s_json = _annealed_guided_sampling(0.8, schema_row, cfg.rollout, version=0, training=True)
    assert isinstance(s_json, Sampling)
    assert '"properties"' in s_json.guided_json
    assert s_json.guided_regex == ""

    s_re = _annealed_guided_sampling(0.8, regex_row, cfg.rollout, version=0, training=True)
    assert isinstance(s_re, Sampling)
    assert s_re.guided_regex == r"[A-Z]{3}-\d{2}"
    assert s_re.guided_json == ""

    # At version >= guided_steps, returns original temperature untouched (unconstrained)
    assert _annealed_guided_sampling(0.8, schema_row, cfg.rollout, version=10, training=True) == 0.8
    # During eval (training=False), never constrains rollouts
    assert _annealed_guided_sampling(0.8, schema_row, cfg.rollout, version=0, training=False) == 0.8


# ---------------------------------------------------------------------------
# Tier 3: Closed-Loop Regression Diff & DPO Repair Exporter
# ---------------------------------------------------------------------------


def test_diff_run_isolates_flips_first_diverging_turn_and_mines_dpo_pairs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = [
        # Item 1: regression (pass -> fail) diverging at assistant turn 1
        {
            "id": "task_1",
            "score": 1.0,
            "messages": [
                {"role": "user", "content": "Fix bug"},
                {"role": "assistant", "content": "Let me read", "tool_calls": [{"function": {"name": "read"}}]},
                {"role": "tool", "content": "code"},
                {"role": "assistant", "content": "Patched cleanly", "tool_calls": [{"function": {"name": "edit"}}]},
            ],
        },
        # Item 2: improvement (fail -> pass)
        {"id": "task_2", "score": 0.0, "prompt": "Q2", "response": "Wrong"},
        # Item 3: both pass
        {"id": "task_3", "score": 1.0, "prompt": "Q3", "response": "Right"},
    ]
    after = [
        {
            "id": "task_1",
            "score": 0.0,
            "messages": [
                {"role": "user", "content": "Fix bug"},
                {"role": "assistant", "content": "Let me read", "tool_calls": [{"function": {"name": "read"}}]},
                {"role": "tool", "content": "code"},
                {"role": "assistant", "content": "Deleted file!", "tool_calls": [{"function": {"name": "rm"}}]},
            ],
        },
        {"id": "task_2", "score": 1.0, "prompt": "Q2", "response": "Correct"},
        {"id": "task_3", "score": 1.0, "prompt": "Q3", "response": "Right"},
    ]

    report, pairs = diff_runs(before, after, seed=0)
    assert report["matched_items"] == 3
    assert report["regressions"] == 1
    assert report["improvements"] == 1
    assert report["both_pass"] == 1
    assert report["mcnemar_p"] == pytest.approx(1.0)
    assert report["paired_bootstrap"]["diff"] == pytest.approx(0.0)

    reg = report["regression_examples"][0]
    assert reg["id"] == "task_1"
    assert reg["divergence"]["turn"] == 1
    assert reg["divergence"]["before_tools"] == ["edit"]
    assert reg["divergence"]["after_tools"] == ["rm"]

    assert len(pairs) == 1
    assert pairs[0]["id"] == "task_1"
    assert pairs[0]["chosen_reward"] == 1.0
    assert pairs[0]["rejected_reward"] == 0.0
    assert pairs[0]["source"] == "diff_run_regression"

    # CLI end-to-end with --mine-out
    f_before = tmp_path / "before.jsonl"
    f_after = tmp_path / "after.jsonl"
    f_mine = tmp_path / "repairs.jsonl"
    f_before.write_text("\n".join(json.dumps(r) for r in before) + "\n")
    f_after.write_text("\n".join(json.dumps(r) for r in after) + "\n")

    rc = diff_run_main([str(f_before), str(f_after), "--mine-out", str(f_mine), "--json"])
    assert rc == 0
    cli_rep = json.loads(capsys.readouterr().out)
    assert cli_rep["mined_regression_pairs"] == 1
    mined = [json.loads(line) for line in f_mine.read_text().splitlines() if line.strip()]
    assert len(mined) == 1
    assert mined[0]["id"] == "task_1"

    # Verify helper directly on identical turns -> None
    assert _first_diverging_turn(before[0]["messages"][1:], before[0]["messages"][1:]) is None

    # Prompt-only `messages` paired with separate `response` + `set`-scoped IDs (eval_suite format)
    eval_a = [
        {
            "set": "gsm8k",
            "id": "1",
            "messages": [{"role": "user", "content": "1+1"}],
            "response": "2",
            "correct_bool": True,
        },
        {
            "set": "ifeval",
            "id": "1",
            "messages": [{"role": "user", "content": "Say hi"}],
            "response": "hi",
            "strict": True,
        },
    ]
    eval_b = [
        {
            "set": "gsm8k",
            "id": "1",
            "messages": [{"role": "user", "content": "1+1"}],
            "response": "3",
            "correct_bool": False,
        },
        {
            "set": "ifeval",
            "id": "1",
            "messages": [{"role": "user", "content": "Say hi"}],
            "response": "hi",
            "strict": True,
        },
    ]
    rep_sc, pairs_sc = diff_runs(eval_a, eval_b, seed=0)
    assert rep_sc["matched_items"] == 2
    assert rep_sc["regressions"] == 1
    assert len(pairs_sc) == 1
    assert pairs_sc[0]["id"] == "gsm8k:1"

    kd_rows, kd_rep = build_self_distill_rows(
        [
            {
                "set": "gsm8k",
                "id": "1",
                "messages": [{"role": "user", "content": "1+1"}],
                "response": "1+1 is 2</think>2",
                "correct_bool": True,
            }
        ],
        mode="think_to_plain",
    )
    assert kd_rep["prompts_kept"] == 1
    assert kd_rows[0]["answer"] == "2"

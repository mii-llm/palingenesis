"""Tests for ASPO, CISPO is_floor, family_balance aggregation, retirement asymmetry warning, DPO length_norm/length_penalty, and pgs dpo mine."""

import json
import logging

import pytest
import torch

from palingenesis.config import Config, DPOConfig
from palingenesis.dpo import preference_loss
from palingenesis.pairs import main as pairs_main
from palingenesis.pairs import mine_preference_pairs
from palingenesis.rl.config import RewardConfig, RLConfig, RLConfigError, RLDataConfig, RLLossConfig, RLModelConfig
from palingenesis.rl.data import PromptSampler
from palingenesis.rl.losses import policy_loss, token_weights
from palingenesis.rl.trajectory import Trajectory


def _traj(family: str, n_tokens: int, group: int = 0) -> Trajectory:
    t = Trajectory(row={"task": family}, group=group, prompt_ids=[1, 2], messages=[])
    t.tokens = [3] * n_tokens
    t.mask = [True] * n_tokens
    t.logprobs = [-0.5] * n_tokens
    t.reward = 1.0
    return t


def test_aspo_flips_positive_ratio_and_lower_clips_negative():
    # Three tokens:
    # 0: A > 0, rho = 0.8 (lagging token -> 1/rho = 1.25 <= 1.28 -> boosted to 1.25!)
    # 1: A > 0, rho = 2.0 (over-confident -> 1/rho = 0.5 -> soft-clamped to 1 - eps_low = 0.8)
    # 2: A < 0, rho = 0.5 (already suppressed below 1 - eps_low = 0.8 -> masked to 0!)
    # 3: A < 0, rho = 1.5 (not suppressed -> weight = 1.5 * (-1) = -1.5)
    beh = torch.tensor([-1.0, -1.0, -1.0, -1.0])
    ratios = torch.tensor([0.8, 2.0, 0.5, 1.5])
    lp = (beh + ratios.log()).detach().requires_grad_(True)
    adv = torch.tensor([1.0, 1.0, -1.0, -1.0])
    w = torch.ones(4)
    seq = torch.tensor([0, 0, 1, 1])
    seq_len = torch.tensor([2.0, 2.0])

    cfg = RLLossConfig(type="aspo", eps_low=0.2, eps_high=0.28, is_cap=5.0, seq_mask=0.0)
    loss, stats = policy_loss(lp, beh, adv, w, seq, 2, seq_len, cfg)
    g = torch.autograd.grad(loss, lp)[0]
    # loss = -(w * coef * lp), so dL/dlp = -coef
    assert g[0].item() == pytest.approx(-1.25, rel=1e-4)  # boosted lagging positive token!
    assert g[1].item() == pytest.approx(-0.80, rel=1e-4)  # damped over-confident positive token!
    assert g[2].item() == pytest.approx(0.0, abs=1e-6)  # lower-clipped negative token!
    assert g[3].item() == pytest.approx(1.5, rel=1e-4)  # unclipped negative token!
    assert stats["clipped"].item() == pytest.approx(2.0)  # token 1 (soft-clamped) + token 2 (masked)


def test_cispo_is_floor_masks_suppressed_negative_tokens():
    beh = torch.tensor([-1.0, -1.0, -1.0])
    ratios = torch.tensor([0.4, 0.4, 1.2])
    lp = (beh + ratios.log()).detach().requires_grad_(True)
    adv = torch.tensor([-1.0, 1.0, -1.0])
    w = torch.ones(3)
    seq = torch.tensor([0, 0, 0])
    seq_len = torch.tensor([3.0])

    # Vanilla CISPO (is_floor=0.0): keeps token 0 at -0.4 * (-1) = +0.4
    loss0, _ = policy_loss(lp, beh, adv, w, seq, 1, seq_len, RLLossConfig(type="cispo", is_floor=0.0, seq_mask=0.0))
    g0 = torch.autograd.grad(loss0, lp)[0]
    assert g0[0].item() == pytest.approx(0.4, rel=1e-4)

    # CISPO with is_floor=0.6: masks token 0 (A < 0, rho=0.4 < 0.6), keeps token 1 (A > 0) and token 2 (rho=1.2)
    loss1, stats1 = policy_loss(lp, beh, adv, w, seq, 1, seq_len, RLLossConfig(type="cispo", is_floor=0.6, seq_mask=0.0))
    g1 = torch.autograd.grad(loss1, lp)[0]
    assert g1[0].item() == pytest.approx(0.0, abs=1e-6)
    assert g1[1].item() == pytest.approx(-0.4, rel=1e-4)
    assert g1[2].item() == pytest.approx(1.2, rel=1e-4)
    assert stats1["clipped"].item() == pytest.approx(1.0)


def test_family_balance_gives_equal_loss_mass_per_active_family():
    # 3 short "r1" groups (20 tok each) vs 1 long "harbor" group (600 tok)
    groups = [
        [_traj("r1", 10, group=0), _traj("r1", 10, group=0)],
        [_traj("r1", 10, group=1), _traj("r1", 10, group=1)],
        [_traj("r1", 10, group=2), _traj("r1", 10, group=2)],
        [_traj("harbor", 300, group=3), _traj("harbor", 300, group=3)],
    ]
    for agg in ("prompt", "token", "sqrt_prompt"):
        w = token_weights(
            groups,
            agg,
            budget=2048,
            family_balance=True,
            family_keys=["task"],
            families=("harbor", "r1", "empty_fam"),
        )
        mass_r1 = sum(w[id(t)] * t.sampled_tokens for g in groups[:3] for t in g)
        mass_harbor = sum(w[id(t)] * t.sampled_tokens for g in groups[3:] for t in g)
        assert mass_r1 == pytest.approx(0.5, rel=1e-6)
        assert mass_harbor == pytest.approx(0.5, rel=1e-6)

    # Config validation refuses family_balance without data.metrics_key
    with pytest.raises(RLConfigError, match="metrics_key"):
        RLConfig(
            model=RLModelConfig(policy="toy"),
            data=RLDataConfig(dataset="toy.jsonl"),
            rewards={"r": RewardConfig(fn="exact")},
            loss=RLLossConfig(family_balance=True),
        ).validate()


def test_retirement_asymmetry_logs_warning_and_per_family_shares(caplog):
    rows = [{"task": "r1_call", "i": i} for i in range(10)] + [{"task": "r1_ask", "i": i} for i in range(10)]
    sampler = PromptSampler(rows, seed=0, retire_above=0.9, family_keys=["task"])
    # Retire 5/10 of r1_call (50%) while r1_ask stays at 0% (gap 50% >= 25%)
    for idx in range(5):
        sampler.observe(idx, mean_reward=1.0, solved=1.0, version=0)
    with caplog.at_level(logging.WARNING):
        metrics = sampler.retirement_metrics()
    assert metrics["family/r1_call/retired_share"] == pytest.approx(0.5)
    assert metrics["family/r1_ask/retired_share"] == pytest.approx(0.0)
    assert any("asymmetric prompt retirement" in rec.message for rec in caplog.records)


def test_dpo_length_norm_and_rdpo_length_penalty():
    policy = torch.tensor([-10.0, -20.0])  # chosen, rejected
    ref = torch.tensor([-12.0, -22.0])  # policy - ref = +2.0 on both!
    lengths = torch.tensor([10.0, 40.0])  # chosen is 4x shorter

    # Plain sigmoid: delta = (+2) - (+2) = 0 -> loss = log(2)
    l_plain = preference_loss(policy, ref, lengths, loss_type="sigmoid", beta=0.5)
    assert l_plain.item() == pytest.approx(torch.log(torch.tensor(2.0)).item(), rel=1e-5)

    # With length_norm=True: delta_avg = (+2/10) - (+2/40) = +0.15 -> loss < log(2)
    l_norm = preference_loss(policy, ref, lengths, loss_type="sigmoid", beta=0.5, length_norm=True)
    l_signorm = preference_loss(policy, ref, lengths, loss_type="sigmoid_norm", beta=0.5)
    assert l_norm.item() == pytest.approx(l_signorm.item(), rel=1e-6)
    assert l_norm.item() < l_plain.item()

    # R-DPO length_penalty > 0 penalizes longer chosen; here chosen is shorter (len_c - len_r = -30),
    # so -length_penalty * (-30) = +0.3 boosts margin -> lower loss than plain!
    l_rdpo = preference_loss(policy, ref, lengths, loss_type="sigmoid", beta=0.5, length_penalty=0.01)
    assert l_rdpo.item() < l_plain.item()
    # Reversed lengths (chosen longer by +30) increases loss under positive length_penalty
    l_rdpo_long = preference_loss(policy, ref, torch.tensor([40.0, 10.0]), loss_type="sigmoid", beta=0.5, length_penalty=0.01)
    assert l_rdpo_long.item() > l_plain.item()

    # Config validates finite length_penalty
    cfg = Config(dpo=DPOConfig(enabled=True, length_norm=True, length_penalty=0.01))
    assert cfg.dpo.length_norm and cfg.dpo.length_penalty == 0.01


def test_pgs_dpo_mine_length_matched_and_balanced_cli(tmp_path, capsys):
    # Prompt 0 has two winners (short 10 chars, long 80 chars) and one loser (78 chars)
    # length_matched MUST pick the 80-char winner (diff 2 chars), NOT the 10-char winner (diff 68 chars)!
    rows = [
        {"prompt": [{"role": "user", "content": "q0"}], "response": [{"role": "assistant", "content": "short win."}], "reward": 1.0, "task": "math"},
        {"prompt": [{"role": "user", "content": "q0"}], "response": [{"role": "assistant", "content": "a" * 80}], "reward": 1.0, "task": "math"},
        {"prompt": [{"role": "user", "content": "q0"}], "response": [{"role": "assistant", "content": "b" * 78}], "reward": 0.0, "task": "math"},
        # Prompt 1 (tool family) in rollout-dump `messages` format
        {"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "call ok"}], "reward": 1.0, "task": "tool", "finish": "stop"},
        {"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "call bad"}], "reward": 0.0, "task": "tool", "finish": "stop"},
        # Truncated loser should be skipped by default
        {"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "x" * 500}], "reward": 0.0, "task": "tool", "finish": "length"},
    ]
    pairs, report = mine_preference_pairs(rows, strategy="length_matched", min_margin=0.5)
    assert len(pairs) == 2
    p0 = [p for p in pairs if p["task"] == "math"][0]
    assert p0["chosen_len"] == 80 and p0["rejected_len"] == 78
    assert report["skipped_finish"] == 1
    assert abs(report["mean_len_diff"]) < 5.0

    # CLI test (`pgs dpo mine` / `pgs pairs mine`) with train/eval split
    inp = tmp_path / "rollouts.jsonl"
    inp.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out_tr = tmp_path / "train.jsonl"
    out_ev = tmp_path / "eval.jsonl"
    code = pairs_main(
        ["mine", str(inp), "-o", str(out_tr), "--eval-out", str(out_ev), "--eval-frac", "0.5", "--json"]
    )
    assert code == 0
    cli_rep = json.loads(capsys.readouterr().out)
    assert cli_rep["train_pairs"] == 1 and cli_rep["eval_pairs"] == 1
    assert len(out_tr.read_text().splitlines()) == 1 and len(out_ev.read_text().splitlines()) == 1

    # Passing a rollout directory directly expands *.jsonl automatically
    rdir = tmp_path / "rollouts_dir"
    rdir.mkdir()
    (rdir / "step_1.jsonl").write_text("\n".join(json.dumps(r) for r in rows[:3]) + "\n")
    (rdir / "step_2.jsonl").write_text("\n".join(json.dumps(r) for r in rows[3:]) + "\n")
    out_dir_tr = tmp_path / "dir_train.jsonl"
    assert pairs_main(["mine", str(rdir), "-o", str(out_dir_tr), "--json"]) == 0
    dir_rep = json.loads(capsys.readouterr().out)
    assert dir_rep["pairs"] == 2 and dir_rep["rows_in"] == len(rows)


def test_mine_report(tmp_path, capsys):
    def row(q, answer, reward, task, finish="stop"):
        return {"prompt": q, "response": answer, "reward": reward, "task": task, "finish": finish}

    rows = [row(q, a, r, t) for q, t in (("q1", "math"), ("q2", "math"), ("q3", "tool")) for a, r in (("good", 1), ("bad", 0))]
    rows += [row("q4", "alone", 1, "math"), row("q5", "cut", 1, "math", "length"), {"prompt": "q6"}]
    inp = tmp_path / "rollouts.jsonl"
    inp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out_file = tmp_path / "pairs.jsonl"
    mine = ["mine", str(inp), "-o", str(out_file)]

    assert pairs_main([*mine, "--balance-by", "task", "--max-len-ratio", "3"]) == 0
    out = capsys.readouterr().out
    assert "2 of 3 found, after balancing by task" in out and "OK: 2 pairs written." in out
    assert "1 row: failed or cut off" in out and "1 row: no reward" in out and "1 prompt: one usable row" in out
    assert "0 candidate pairs over the length ratio" in out
    assert [line.split() for line in out.splitlines() if line.split()[:1] in (["math"], ["tool"])] == [
        ["math", "2", "1"], ["tool", "1", "1"]
    ]  # fmt: skip

    assert pairs_main([*mine, "--balance-by", "task", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["by_bucket"] == {"math": 1, "tool": 1}

    assert pairs_main([*mine, "--min-margin", "5"]) == 1
    assert "CRITICAL: No pairs" in capsys.readouterr().out

    inp.write_text("".join(json.dumps(r) + "\n" for r in rows[:2]))  # one prompt: it goes to the eval split
    assert pairs_main([*mine, "--eval-out", str(tmp_path / "eval.jsonl"), "--eval-frac", "0.5"]) == 0
    assert "WARNING: Every pair went to the eval split" in capsys.readouterr().out

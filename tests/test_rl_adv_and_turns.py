"""Tests for asymmetric advantage scaling (pos/neg_adv_scale), deterministic turn_rewards, and DPO length telemetry."""

import pytest
import torch
from torch import nn

from palingenesis.dpo import preference_step
from palingenesis.rl.config import RewardConfig, RLConfig, RLConfigError, RLDataConfig, RLLossConfig, RLModelConfig
from palingenesis.rl.losses import assign_advantages, policy_loss
from palingenesis.rl.rewards import group_shell_hygiene_turns, shell_hygiene_turn_penalties
from palingenesis.rl.trajectory import Trajectory, group_is_informative


def test_asymmetric_adv_scale_matches_exact_weights():
    lp = torch.tensor([-1.0, -2.0], requires_grad=True)
    beh = lp.detach().clone()
    adv = torch.tensor([1.0, -1.0])
    w = torch.tensor([0.5, 0.5])
    seq = torch.tensor([0, 1])
    seq_len = torch.tensor([1.0, 1.0])

    # Symmetric baseline: grad_lp = -[0.5 * 1.0, 0.5 * (-1.0)] = [-0.5, +0.5]
    cfg_sym = RLLossConfig(type="cispo")
    loss_sym, _ = policy_loss(lp, beh, adv, w, seq, 2, seq_len, cfg_sym)
    g_sym = torch.autograd.grad(loss_sym, lp)[0]
    assert torch.allclose(g_sym, torch.tensor([-0.5, 0.5]))

    # W-REINFORCE style (pos=0.1, neg=1.0): positive token scaled by 0.1, negative unchanged
    cfg_wr = RLLossConfig(type="cispo", pos_adv_scale=0.1, neg_adv_scale=1.0)
    loss_wr, _ = policy_loss(lp, beh, adv, w, seq, 2, seq_len, cfg_wr)
    g_wr = torch.autograd.grad(loss_wr, lp)[0]
    assert torch.allclose(g_wr, torch.tensor([-0.05, 0.5]))

    # Damped negative push (pos=1.0, neg=0.4): negative token scaled by 0.4 across masked_is too
    cfg_damp = RLLossConfig(type="masked_is", pos_adv_scale=1.0, neg_adv_scale=0.4)
    loss_damp, _ = policy_loss(lp, beh, adv, w, seq, 2, seq_len, cfg_damp)
    g_damp = torch.autograd.grad(loss_damp, lp)[0]
    assert torch.allclose(g_damp, torch.tensor([-0.5, 0.2]))


def test_asymmetric_adv_scale_config_validation():
    def make_cfg(loss):
        return RLConfig(
            model=RLModelConfig(policy="toy"),
            data=RLDataConfig(dataset="toy.jsonl"),
            rewards={"r": RewardConfig(fn="exact")},
            loss=loss,
        )

    make_cfg(RLLossConfig(pos_adv_scale=0.1, neg_adv_scale=1.0)).validate()
    make_cfg(RLLossConfig(pos_adv_scale=0.0, neg_adv_scale=1.0)).validate()  # pure NSR
    make_cfg(RLLossConfig(pos_adv_scale=1.0, neg_adv_scale=0.0)).validate()  # pure PSR
    with pytest.raises(RLConfigError, match=">= 0"):
        make_cfg(RLLossConfig(neg_adv_scale=-0.1)).validate()
    with pytest.raises(RLConfigError, match="cannot both be 0"):
        make_cfg(RLLossConfig(pos_adv_scale=0.0, neg_adv_scale=0.0)).validate()


def test_turn_rewards_localize_credit_to_offending_turn():
    # Two passing trajectories (both episode reward 1.0 -> episode advantage 0.0),
    # except traj 0 had an unhygienic `find /` on turn 1 out of 3 turns.
    prompt = [{"role": "user", "content": "fix bug"}]
    t0 = Trajectory(
        row={"messages": prompt},
        group=0,
        prompt_ids=[1, 2],
        messages=prompt
        + [
            {"role": "assistant", "tool_calls": [{"function": {"name": "bash", "arguments": '{"command": "ls /workdir"}'}}]},
            {"role": "tool", "content": "ok"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "bash", "arguments": '{"command": "find / -name foo"}'}}]},
            {"role": "tool", "content": "timeout"},
            {"role": "assistant", "content": "done"},
        ],
        reward=1.0,
    )
    t0.append_generated([10, 11], [-0.2, -0.3], version=0)
    t0.append_context([99])
    t0.append_generated([12, 13], [-0.4, -0.5], version=0)
    t0.append_context([99])
    t0.append_generated([14], [-0.1], version=0)

    t1 = Trajectory(
        row={"messages": prompt},
        group=0,
        prompt_ids=[1, 2],
        messages=prompt + [{"role": "assistant", "content": "done"}],
        reward=1.0,
    )
    t1.append_generated([20, 21], [-0.2, -0.2], version=0)

    pens = shell_hygiene_turn_penalties(t0.messages, prompt)
    assert pens == [0.0, -1.0, 0.0]

    # Before group_shell_hygiene_turns, identical rewards -> not informative
    assert not group_is_informative([t0, t1])
    group_shell_hygiene_turns([t0, t1], {"messages": prompt}, weight=0.1)
    assert t0.turn_rewards == [0.0, -0.1, 0.0]
    assert t1.turn_rewards == []
    # Now informative because turn 1 carries deterministic turn-level credit!
    assert group_is_informative([t0, t1])

    stats = assign_advantages([[t0, t1]], std="batch", floor=0.5)
    assert "turn_credit_abs" in stats
    # Clean turns (0 and 2) stay at 0.0; offending turn 1 gets -0.1 / 0.5 = -0.2
    assert t0.turn_advantages[0] == pytest.approx(0.0, abs=1e-6)
    assert t0.turn_advantages[1] == pytest.approx(-0.2, rel=1e-4)
    assert t0.turn_advantages[2] == pytest.approx(0.0, abs=1e-6)
    sampled = [j for j, m in enumerate(t0.mask) if m]
    tok_adv = t0.token_advantages(sampled)
    # Tokens [0,1] -> turn 0 (0.0); tokens [2,3] -> turn 1 (-0.2); token [4] -> turn 2 (0.0)
    assert tok_adv[0] == pytest.approx(0.0, abs=1e-6)
    assert tok_adv[1] == pytest.approx(0.0, abs=1e-6)
    assert tok_adv[2] == pytest.approx(-0.2, rel=1e-4)
    assert tok_adv[3] == pytest.approx(-0.2, rel=1e-4)
    assert tok_adv[4] == pytest.approx(0.0, abs=1e-6)


def test_dpo_preference_step_logs_length_skew_metrics():
    torch.manual_seed(0)
    head = nn.Linear(8, 16, bias=False)
    # 1 pair (2 rows): chosen has 3 scored tokens, rejected has 6 scored tokens -> len_diff = -3.0, ratio = 0.5
    hidden = torch.randn(2, 8, 8, requires_grad=True)
    labels = torch.full((2, 8), -100, dtype=torch.long)
    labels[0, 1:4] = torch.tensor([1, 2, 3])
    labels[1, 1:7] = torch.tensor([1, 2, 3, 4, 5, 6])
    ref_logps = torch.zeros(2, 8)

    step = preference_step(hidden, labels, head, ref_logps, num_pairs=1, loss_type="sigmoid", beta=0.1)
    assert step.metrics["dpo/len_chosen"] == pytest.approx(3.0)
    assert step.metrics["dpo/len_rejected"] == pytest.approx(6.0)
    assert step.metrics["dpo/len_diff"] == pytest.approx(-3.0)
    assert step.metrics["dpo/len_ratio"] == pytest.approx(0.5)

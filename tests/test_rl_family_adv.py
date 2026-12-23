"""Tests for loss.advantage_std=family (+ advantage_std_floor) and loss.aggregation=sqrt_prompt."""

import math

import pytest

from palingenesis.rl.config import (
    RewardConfig,
    RLConfig,
    RLConfigError,
    RLDataConfig,
    RLLossConfig,
    RLModelConfig,
)
from palingenesis.rl.losses import assign_advantages, token_weights
from palingenesis.rl.trajectory import Trajectory


def _traj(family: str, reward: float, n_tokens: int = 10, group: int = 0) -> Trajectory:
    t = Trajectory(row={"task": family}, group=group, prompt_ids=[1, 2], messages=[])
    t.tokens = [3] * n_tokens
    t.mask = [True] * n_tokens
    t.logprobs = [-0.5] * n_tokens
    t.reward = reward
    return t


def test_family_advantage_std_isolates_scales_and_respects_floor():
    # Family "wide" has binary 0/1 rewards (centred +-0.5, std=0.5).
    # Family "shaped" has tiny shaping jitter 0.99 / 1.01 (centred +-0.01, std=0.01).
    g_wide = [_traj("wide", 1.0, group=0), _traj("wide", 0.0, group=0)]
    g_shaped = [_traj("shaped", 1.01, group=1), _traj("shaped", 0.99, group=1)]

    # Without floor, family std normalizes both to +-1.0 (blowing up micro-variance shaped jitter!)
    stats_no_floor = assign_advantages([g_wide, g_shaped], std="family", floor=0.0, family_keys=["task"])
    assert g_wide[0].advantage == pytest.approx(1.0, rel=1e-4)
    assert g_shaped[0].advantage == pytest.approx(1.0, rel=1e-4)
    assert stats_no_floor["family/wide/advantage_std"] == pytest.approx(0.5, rel=1e-4)
    assert stats_no_floor["family/shaped/advantage_std"] == pytest.approx(0.01, rel=1e-4)

    # With floor=0.1, wide stays at +-1.0 (std 0.5 > 0.1) while micro-variance shaped is damped to +-0.1
    stats_floor = assign_advantages([g_wide, g_shaped], std="family", floor=0.1, family_keys=["task"])
    assert g_wide[0].advantage == pytest.approx(1.0, rel=1e-4)
    assert g_shaped[0].advantage == pytest.approx(0.1, rel=1e-4)
    assert g_shaped[1].advantage == pytest.approx(-0.1, rel=1e-4)
    assert stats_floor["family/shaped/advantage_abs"] == pytest.approx(0.01, rel=1e-4)


def test_family_advantage_std_distributed_reduce_matches_single_rank():
    # Rank 0 holds only "wide"; Rank 1 holds "wide" and "shaped". Fixed `families` order aligns reductions.
    r0_groups = [[_traj("wide", 1.0, group=0), _traj("wide", 0.0, group=0)]]
    r1_groups = [
        [_traj("wide", 2.0, group=1), _traj("wide", 0.0, group=1)],
        [_traj("shaped", 1.02, group=2), _traj("shaped", 0.98, group=2)],
    ]
    all_groups = [
        [_traj("wide", 1.0, group=0), _traj("wide", 0.0, group=0)],
        [_traj("wide", 2.0, group=1), _traj("wide", 0.0, group=1)],
        [_traj("shaped", 1.02, group=2), _traj("shaped", 0.98, group=2)],
    ]
    fams = ("shaped", "wide")
    assign_advantages(all_groups, std="family", floor=0.1, family_keys=["task"], families=fams)

    # Simulate exact 2-rank all-reduce sum
    captured = []

    def sim_reduce_factory(rank_idx):
        def _reduce(vals):
            captured.append((rank_idx, vals))
            return vals  # placeholder replaced in 2-pass check below

        return _reduce

    # Compute exact pooled sums across ranks
    s_wide_sq = 0.5**2 * 2 + 1.0**2 * 2
    s_shaped_sq = 0.02**2 * 2

    def exact_reduce(vals):
        assert len(vals) == 6  # (sq, n, abs) x 2 families in ("shaped", "wide") order
        return [s_shaped_sq, 2.0, 0.04, s_wide_sq, 4.0, 3.0]

    assign_advantages(r0_groups, std="family", floor=0.1, family_keys=["task"], families=fams, reduce=exact_reduce)
    assign_advantages(r1_groups, std="family", floor=0.1, family_keys=["task"], families=fams, reduce=exact_reduce)
    assert r0_groups[0][0].advantage == pytest.approx(all_groups[0][0].advantage, rel=1e-6)
    assert r1_groups[0][0].advantage == pytest.approx(all_groups[1][0].advantage, rel=1e-6)
    assert r1_groups[1][0].advantage == pytest.approx(all_groups[2][0].advantage, rel=1e-6)


def test_sqrt_prompt_aggregation_bounds_length_skew_and_sums_to_one():
    # Mix a 120-token short prompt with a 3,600-token multi-turn agentic prompt (30x ratio)
    g_short = [_traj("short", 1.0, n_tokens=60, group=0), _traj("short", 0.0, n_tokens=60, group=0)]
    g_long = [_traj("long", 1.0, n_tokens=1800, group=1), _traj("long", 0.0, n_tokens=1800, group=1)]
    groups = [g_short, g_long]

    w_prompt = token_weights(groups, "prompt", budget=4096)
    w_token = token_weights(groups, "token", budget=4096)
    w_sqrt = token_weights(groups, "sqrt_prompt", budget=4096)

    # Total weight over all tokens is exactly 1.0 (same effective LR scale as prompt/token)
    total_mass = sum(w_sqrt[id(t)] * t.sampled_tokens for g in groups for t in g)
    assert total_mass == pytest.approx(1.0, rel=1e-9)

    # Per-token leverage ratio short/long: prompt=30x, token=1x, sqrt_prompt=sqrt(30)~5.48x
    ratio_prompt = w_prompt[id(g_short[0])] / w_prompt[id(g_long[0])]
    ratio_token = w_token[id(g_short[0])] / w_token[id(g_long[0])]
    ratio_sqrt = w_sqrt[id(g_short[0])] / w_sqrt[id(g_long[0])]
    assert ratio_prompt == pytest.approx(30.0, rel=1e-6)
    assert ratio_token == pytest.approx(1.0, rel=1e-6)
    assert ratio_sqrt == pytest.approx(math.sqrt(30.0), rel=1e-6)

    # Prompt-total mass ratio long/short is ALSO sqrt(30) (exact geometric midpoint!)
    mass_short = sum(w_sqrt[id(t)] * t.sampled_tokens for t in g_short)
    mass_long = sum(w_sqrt[id(t)] * t.sampled_tokens for t in g_long)
    assert mass_long / mass_short == pytest.approx(math.sqrt(30.0), rel=1e-6)

    # Equal-length groups: sqrt_prompt == prompt == token identically
    eq_a = [_traj("a", 1.0, n_tokens=50, group=0), _traj("a", 0.0, n_tokens=50, group=0)]
    eq_b = [_traj("b", 1.0, n_tokens=50, group=1), _traj("b", 0.0, n_tokens=50, group=1)]
    assert token_weights([eq_a, eq_b], "sqrt_prompt", 512) == pytest.approx(token_weights([eq_a, eq_b], "prompt", 512))


def test_family_and_sqrt_prompt_config_validation():
    def make_cfg(loss=None, data=None):
        return RLConfig(
            model=RLModelConfig(policy="toy"),
            data=data or RLDataConfig(dataset="toy.jsonl", metrics_key=["task"]),
            rewards={"r": RewardConfig(fn="exact")},
            loss=loss or RLLossConfig(),
        )

    make_cfg(loss=RLLossConfig(advantage_std="family", advantage_std_floor=0.1, aggregation="sqrt_prompt")).validate()
    make_cfg(loss=RLLossConfig(advantage_std="batch", advantage_std_floor=0.05)).validate()

    # family without data.metrics_key is refused
    with pytest.raises(RLConfigError, match="metrics_key"):
        make_cfg(
            data=RLDataConfig(dataset="toy.jsonl"),
            loss=RLLossConfig(advantage_std="family"),
        ).validate()

    # floor with advantage_std=none is refused
    with pytest.raises(RLConfigError, match="advantage_std none"):
        make_cfg(loss=RLLossConfig(advantage_std="none", advantage_std_floor=0.1)).validate()

    # negative floor is refused
    with pytest.raises(RLConfigError, match="advantage_std_floor"):
        make_cfg(loss=RLLossConfig(advantage_std="batch", advantage_std_floor=-0.1)).validate()

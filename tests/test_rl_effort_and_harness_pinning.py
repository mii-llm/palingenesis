"""Unit tests for automatic reasoning-effort escalation, harness_profile pinning on forks/hints,
and trajectory tool-schema recording in RLPipeline.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from palingenesis.rl.config import RLConfig, RLConfigError
from palingenesis.rl.pipeline import RLPipeline, _next_reasoning_effort
from palingenesis.rl.trajectory import Trajectory


def test_next_reasoning_effort_ladder():
    assert _next_reasoning_effort({"chat_template_kwargs": {"enable_thinking": False}}) == "medium"
    assert _next_reasoning_effort({"chat_template_kwargs": {"reasoning_effort": "none"}}) == "medium"
    assert _next_reasoning_effort({"chat_template_kwargs": {"reasoning_effort": "off"}}) == "medium"
    assert _next_reasoning_effort({"chat_template_kwargs": {"reasoning_effort": "minimal"}}) == "high"
    assert _next_reasoning_effort({"chat_template_kwargs": {"reasoning_effort": "low"}}) == "high"
    assert _next_reasoning_effort({"chat_template_kwargs": {"reasoning_effort": "medium"}}) == "max"
    assert _next_reasoning_effort({"chat_template_kwargs": {"reasoning_effort": "med"}}) == "max"
    # auto, high, max, and unset do not escalate further
    assert _next_reasoning_effort({"chat_template_kwargs": {"reasoning_effort": "auto"}}) is None
    assert _next_reasoning_effort({"chat_template_kwargs": {"reasoning_effort": "high"}}) is None
    assert _next_reasoning_effort({"chat_template_kwargs": {"reasoning_effort": "max"}}) is None
    assert _next_reasoning_effort({}) is None


def test_effort_escalation_rescues_zero_pass_group_and_pins_harness():
    cfg = RLConfig()
    cfg.rollout.effort_escalation = True
    cfg.rollout.effort_escalation_rollouts = 2
    cfg.rollout.hint_field = ""
    cfg.data.success_threshold = 0.99

    pipe = object.__new__(RLPipeline)
    pipe.config = cfg
    pipe.sampler = SimpleNamespace(queue_on=False)
    pipe.group_ids = iter(range(100))
    pipe.env_pool = None
    pipe.rewards = []
    pipe.weights = SimpleNamespace(version=1)
    observed = []
    pipe.sampler = SimpleNamespace(observe=lambda idx, mean, solved, ver: observed.append((idx, mean, solved, ver)))

    calls = []

    async def fake_episode(row, gid, temperature, training, skip=False, replay_prefix=None):
        calls.append((dict(row), gid))
        eff = (row.get("chat_template_kwargs") or {}).get("reasoning_effort")
        t = Trajectory(row=dict(row), group=gid, prompt_ids=[1, 2], messages=[{"role": "assistant", "content": "ok"}])
        t.append_generated([3], [-0.1], 1)
        t.finish = "stop"
        t.scored = True
        t.info["harness_profile"] = row.get("harness_profile") or "opencode"
        # Fails at low effort, succeeds once escalated to high
        t.reward = 1.0 if eff == "high" else 0.0
        t.info["raw_reward"] = t.reward
        return t, None

    async def fake_score(group, envs):
        return None

    pipe._episode = fake_episode
    pipe._score = fake_score

    row = {"messages": [{"role": "user", "content": "solve"}], "chat_template_kwargs": {"reasoning_effort": "low"}}
    group = asyncio.run(pipe._group(0, row, temperature=0.7, size=4, training=True))

    # 4 initial low rollouts + 2 escalated high rollouts
    assert len(calls) == 6
    esc_rows = [r for r, _ in calls[4:]]
    assert all(r["chat_template_kwargs"]["reasoning_effort"] == "high" for r in esc_rows)
    assert all(r["chat_template_kwargs"]["enable_thinking"] is True for r in esc_rows)
    assert all(r["harness_profile"] == "opencode" for r in esc_rows)

    # Group size stayed 4, with 2 rescued high-effort trajectories replacing 2 failed low ones
    assert len(group) == 4
    rescued = [t for t in group if t.info.get("effort_escalated") == "high"]
    assert len(rescued) == 2
    assert sum(t.reward >= 0.99 for t in group) == 2

    # Sampler observed unaided solved=0.0 (never counting escalated rescues as unaided passes)
    assert observed == [(0, 0.0, 0.0, 1)]

    # Metrics: rollout/effort_escalated reported, while outcome/pass@1 remains 0.0 (unaided only)
    stats = pipe._group_stats(group)
    assert stats["rollout/effort_escalated"] == 0.5
    outcome = pipe._outcome_stats([group])
    assert outcome["outcome/pass@1"] == 0.0


def test_unaided_pass_uses_raw_reward_before_group_shaping():
    cfg = RLConfig()
    cfg.data.success_threshold = 0.99
    pipe = object.__new__(RLPipeline)
    pipe.config = cfg
    pipe.sampler = SimpleNamespace(queue_on=False)

    t = Trajectory(row={}, group=0, prompt_ids=[1], messages=[])
    t.append_generated([2], [-0.2], 1)
    t.scored = True
    t.info["raw_reward"] = 1.0
    t.reward = 0.85  # shaped down by pass-gated brevity/effort multiplier

    outcome = pipe._outcome_stats([[t]])
    assert outcome["outcome/pass@1"] == 1.0


def test_branch_from_errors_pins_parent_harness_profile():
    cfg = RLConfig()
    cfg.rollout.branch_max_forks = 1
    cfg.rollout.branch_size = 2
    cfg.data.success_threshold = 0.99

    pipe = object.__new__(RLPipeline)
    pipe.config = cfg
    pipe.sampler = SimpleNamespace(queue_on=False)
    pipe.group_ids = iter(range(10, 20))
    pipe.env_pool = None

    fork_calls = []

    async def fake_episode(row, gid, temperature, training, skip=False, replay_prefix=None):
        fork_calls.append((dict(row), gid, replay_prefix))
        t = Trajectory(row=dict(row), group=gid, prompt_ids=[1], messages=[])
        t.scored = True
        return t, None

    async def fake_score(group, envs):
        return None

    pipe._episode = fake_episode
    pipe._score = fake_score

    prompt_msgs = [{"role": "user", "content": "fix bug"}]
    parent = Trajectory(
        row={"messages": prompt_msgs},
        group=1,
        prompt_ids=[1],
        messages=[
            *prompt_msgs,
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "bash", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c2", "content": "exit code 1: error"},
        ],
    )
    parent.scored = True
    parent.reward = 0.0
    parent.info["raw_reward"] = 0.0
    parent.info["prompt"] = prompt_msgs
    parent.info["timing"] = {"turns": [{"tools": [{"failed": False}]}, {"tools": [{"failed": True}]}]}
    parent.info["harness_profile"] = "openhands-sdk"

    fork_groups = asyncio.run(pipe._branch_from_errors([parent], temperature=0.7))
    assert len(fork_groups) == 1
    assert len(fork_calls) == 2
    assert all(r.get("harness_profile") == "openhands-sdk" for r, _, _ in fork_calls)


def _make_trajectory(row: dict, gid: int, reward: float, *, profile: str = "opencode") -> Trajectory:
    t = Trajectory(row=dict(row), group=gid, prompt_ids=[1, 2], messages=[{"role": "assistant", "content": "ok"}])
    t.append_generated([3], [-0.1], 1)
    t.finish = "stop"
    t.scored = True
    t.reward = reward
    t.info["raw_reward"] = reward
    t.info["harness_profile"] = row.get("harness_profile") or profile
    return t


def test_concurrent_effort_escalation_and_hint_prefers_escalation_and_overlaps():
    cfg = RLConfig()
    cfg.rollout.effort_escalation = True
    cfg.rollout.effort_escalation_rollouts = 2
    cfg.rollout.hint_field = "hint"
    cfg.rollout.hint_rollouts = 2
    cfg.data.success_threshold = 0.99

    released_envs: list[str] = []

    class FakeEnvPool:
        has_reward = False

        async def release(self, env):
            released_envs.append(env)

    observed = []
    pipe = object.__new__(RLPipeline)
    pipe.config = cfg
    pipe.group_ids = iter(range(100))
    pipe.env_pool = FakeEnvPool()
    pipe.rewards = []
    pipe.weights = SimpleNamespace(version=1)
    pipe.sampler = SimpleNamespace(
        queue_on=False,
        observe=lambda idx, mean, solved, ver: observed.append((idx, mean, solved, ver)),
    )

    async def run():
        esc_started = asyncio.Event()
        hint_started = asyncio.Event()
        calls = []
        env_counter = iter(range(100))

        async def fake_episode(row, gid, temperature, training, skip=False, replay_prefix=None):
            calls.append(dict(row))
            eff = (row.get("chat_template_kwargs") or {}).get("reasoning_effort")
            user_text = row["messages"][0]["content"]
            is_hinted = "Hint:" in user_text
            env_id = f"env-{next(env_counter)}"
            if eff == "high":
                # Deterministic concurrency barrier: sequential execution would time out here.
                if is_hinted:
                    hint_started.set()
                    await asyncio.wait_for(esc_started.wait(), timeout=1.0)
                else:
                    esc_started.set()
                    await asyncio.wait_for(hint_started.wait(), timeout=1.0)
                return _make_trajectory(row, gid, reward=1.0), env_id
            return _make_trajectory(row, gid, reward=0.0), env_id

        async def fake_score(group, envs):
            return None

        pipe._episode = fake_episode
        pipe._score = fake_score

        row = {
            "messages": [{"role": "user", "content": "solve"}],
            "hint": "check edge case",
            "chat_template_kwargs": {"reasoning_effort": "low"},
        }
        group = await pipe._group(0, row, temperature=0.7, size=4, training=True)
        return group, calls

    group, calls = asyncio.run(run())

    # 4 initial + 2 escalated + 2 hinted launched concurrently in one rescue wave
    assert len(calls) == 8
    esc_rows = [r for r in calls[4:] if "Hint:" not in r["messages"][0]["content"]]
    hint_rows = [r for r in calls[4:] if "Hint:" in r["messages"][0]["content"]]
    assert len(esc_rows) == 2 and len(hint_rows) == 2
    assert all(r["chat_template_kwargs"]["reasoning_effort"] == "high" for r in esc_rows + hint_rows)
    assert all(r["chat_template_kwargs"]["enable_thinking"] is True for r in esc_rows + hint_rows)
    assert all(r["harness_profile"] == "opencode" for r in esc_rows + hint_rows)
    assert all("Hint: check edge case" in r["messages"][0]["content"] for r in hint_rows)

    # Every acquired environment (initial + escalated + hinted) was released cleanly
    assert len(released_envs) == 8

    # Strict preference: escalated rescues replace failed slots and hint rollouts are ignored
    assert len(group) == 4
    assert sum(t.info.get("effort_escalated") == "high" for t in group) == 2
    assert sum(bool(t.info.get("hint_rescued")) for t in group) == 0
    assert sum(t.reward >= 0.99 for t in group) == 2

    # Unaided metrics and sampler observation remain strictly unaided
    assert observed == [(0, 0.0, 0.0, 1)]
    stats = pipe._group_stats(group)
    assert stats["rollout/effort_escalated"] == 0.5
    assert "rollout/hint_rescued" not in stats
    assert pipe._outcome_stats([group])["outcome/pass@1"] == 0.0


def test_concurrent_rescue_falls_back_to_hint_when_escalation_fails():
    cfg = RLConfig()
    cfg.rollout.effort_escalation = True
    cfg.rollout.effort_escalation_rollouts = 2
    cfg.rollout.hint_field = "hint"
    cfg.rollout.hint_rollouts = 2
    cfg.data.success_threshold = 0.99

    observed = []
    pipe = object.__new__(RLPipeline)
    pipe.config = cfg
    pipe.group_ids = iter(range(100))
    pipe.env_pool = None
    pipe.rewards = []
    pipe.weights = SimpleNamespace(version=1)
    pipe.sampler = SimpleNamespace(
        queue_on=False,
        observe=lambda idx, mean, solved, ver: observed.append((idx, mean, solved, ver)),
    )

    async def run():
        esc_started = asyncio.Event()
        hint_started = asyncio.Event()

        async def fake_episode(row, gid, temperature, training, skip=False, replay_prefix=None):
            eff = (row.get("chat_template_kwargs") or {}).get("reasoning_effort")
            is_hinted = "Hint:" in row["messages"][0]["content"]
            if eff == "high":
                if is_hinted:
                    hint_started.set()
                    await asyncio.wait_for(esc_started.wait(), timeout=1.0)
                    return _make_trajectory(row, gid, reward=1.0), None
                esc_started.set()
                await asyncio.wait_for(hint_started.wait(), timeout=1.0)
                return _make_trajectory(row, gid, reward=0.0), None
            return _make_trajectory(row, gid, reward=0.0), None

        async def fake_score(group, envs):
            return None

        pipe._episode = fake_episode
        pipe._score = fake_score

        row = {
            "messages": [{"role": "user", "content": "solve"}],
            "hint": "use binary search",
            "chat_template_kwargs": {"reasoning_effort": "low"},
        }
        return await pipe._group(0, row, temperature=0.7, size=4, training=True)

    group = asyncio.run(run())

    assert len(group) == 4
    assert sum(bool(t.info.get("effort_escalated")) for t in group) == 0
    rescued = [t for t in group if t.info.get("hint_rescued") is True]
    assert len(rescued) == 2
    assert all(t.row["chat_template_kwargs"]["reasoning_effort"] == "high" for t in rescued)
    assert all(t.row["harness_profile"] == "opencode" for t in rescued)
    assert observed == [(0, 0.0, 0.0, 1)]
    stats = pipe._group_stats(group)
    assert stats["rollout/hint_rescued"] == 0.5
    assert "rollout/effort_escalated" not in stats
    assert pipe._outcome_stats([group])["outcome/pass@1"] == 0.0


def test_hint_only_when_effort_cannot_escalate_further():
    cfg = RLConfig()
    cfg.rollout.effort_escalation = True
    cfg.rollout.effort_escalation_rollouts = 2
    cfg.rollout.hint_field = "hint"
    cfg.rollout.hint_rollouts = 1
    cfg.data.success_threshold = 0.99

    pipe = object.__new__(RLPipeline)
    pipe.config = cfg
    pipe.group_ids = iter(range(100))
    pipe.env_pool = None
    pipe.rewards = []
    pipe.weights = SimpleNamespace(version=1)
    pipe.sampler = SimpleNamespace(queue_on=False, observe=lambda *a: None)

    calls = []

    async def fake_episode(row, gid, temperature, training, skip=False, replay_prefix=None):
        calls.append(dict(row))
        is_hinted = "Hint:" in row["messages"][0]["content"]
        return _make_trajectory(row, gid, reward=1.0 if is_hinted else 0.0), None

    async def fake_score(group, envs):
        return None

    pipe._episode = fake_episode
    pipe._score = fake_score

    row = {
        "messages": [{"role": "user", "content": "solve"}],
        "hint": "only hint",
        "chat_template_kwargs": {"reasoning_effort": "high"},
    }
    group = asyncio.run(pipe._group(0, row, temperature=0.7, size=4, training=True))

    # Already at high effort -> no escalation episodes, only 1 hinted episode
    assert len(calls) == 5
    assert sum(bool(t.info.get("hint_rescued")) for t in group) == 1
    assert sum(bool(t.info.get("effort_escalated")) for t in group) == 0


def _make_collect_pipeline(cfg: RLConfig) -> RLPipeline:
    cfg.logging.behavior_metrics = False
    pipe = object.__new__(RLPipeline)
    pipe.config = cfg
    pipe.carry = []
    pipe.continuing = set()
    pipe.drop_rate = 0.0
    pipe.allowance = None
    pipe.duet = None
    pipe.env_pool = None
    pipe.batches = 0
    pipe.dropped = []
    pipe._metrics_executor = None
    pipe.weights = SimpleNamespace(version=1)
    counter = iter(range(1000))
    pipe.sampler = SimpleNamespace(
        queue_on=False,
        last_revisit=False,
        draw=lambda _ver: (idx := next(counter), {"id": idx}),
    )
    return pipe


def _informative_group(idx: int) -> list[Trajectory]:
    return [
        _make_trajectory({"id": idx}, idx, reward=0.0),
        _make_trajectory({"id": idx}, idx, reward=1.0),
    ]


def _zero_var_group(idx: int) -> list[Trajectory]:
    return [
        _make_trajectory({"id": idx}, idx, reward=0.0),
        _make_trajectory({"id": idx}, idx, reward=0.0),
    ]


def test_straggler_carry_returns_early_and_next_collect_adopts_continuing():
    cfg = RLConfig()
    cfg.rollout.group_size = 2
    cfg.rollout.max_refill = 0.0
    cfg.rollout.max_staleness = 2
    cfg.rollout.straggler_carry = 2
    pipe = _make_collect_pipeline(cfg)

    async def run():
        release_stragglers = asyncio.Event()
        cancelled = []

        async def fake_group_tagged(index, row, temperature, n, training=True, revisit=False):
            if index in (2, 3):
                try:
                    await release_stragglers.wait()
                except asyncio.CancelledError:
                    cancelled.append(index)
                    raise
            elif index >= 4:
                await asyncio.sleep(0.01)
            return _informative_group(index)

        pipe._group_tagged = fake_group_tagged

        # Batch 1: budget=4; prompts 0,1 finish immediately, 2,3 block on release_stragglers.
        # With straggler_carry=2, _collect returns early with 2 kept groups and leaves 2,3 in self.continuing.
        kept1, stats1 = await asyncio.wait_for(pipe._collect(target=4, temperature=0.7), timeout=1.0)
        assert len(kept1) == 2
        assert {g[0].row["id"] for g in kept1} == {0, 1}
        assert stats1["groups/launched"] == 4
        assert stats1["groups/kept"] == 2
        assert stats1["groups/continued"] == 0
        assert len(pipe.continuing) == 2
        assert all(not task.done() and not task.cancelled() for task in pipe.continuing)

        # Batch 2: release stragglers; _collect adopts them (groups/continued == 2) without cancelling anything.
        release_stragglers.set()
        kept2, stats2 = await asyncio.wait_for(pipe._collect(target=4, temperature=0.7), timeout=1.0)
        assert stats2["groups/continued"] == 2
        assert len(kept2) == 4
        assert not cancelled
        assert {2, 3}.issubset({g[0].row["id"] for g in kept2})
        # Drain any remaining batch-2 tasks cleanly so the loop exits with no pending warnings
        if pipe.continuing:
            await asyncio.gather(*pipe.continuing)
            pipe.continuing.clear()

    asyncio.run(run())


def test_straggler_carry_zero_drains_all_in_flight():
    cfg = RLConfig()
    cfg.rollout.group_size = 2
    cfg.rollout.max_refill = 0.0
    cfg.rollout.max_staleness = 2
    cfg.rollout.straggler_carry = 0
    pipe = _make_collect_pipeline(cfg)

    async def run():
        async def fake_group_tagged(index, row, temperature, n, training=True, revisit=False):
            if index == 2:
                await asyncio.sleep(0.02)
                return _zero_var_group(index)
            if index == 3:
                await asyncio.sleep(0.04)
            return _informative_group(index)

        pipe._group_tagged = fake_group_tagged
        kept, stats = await asyncio.wait_for(pipe._collect(target=4, temperature=0.7), timeout=1.0)
        # Budget exhausted at 4 with 1 zero-variance group: straggler_carry=0 drains all 4 in-flight groups
        assert len(kept) == 3
        assert stats["groups/launched"] == 4
        assert stats["groups/kept"] == 3
        assert len(pipe.continuing) == 0

    asyncio.run(run())


def test_straggler_carry_waits_for_at_least_one_kept_group():
    cfg = RLConfig()
    cfg.rollout.group_size = 2
    cfg.rollout.max_refill = 0.0
    cfg.rollout.max_staleness = 2
    cfg.rollout.straggler_carry = 2
    pipe = _make_collect_pipeline(cfg)

    async def run():
        release_slowest = asyncio.Event()

        async def fake_group_tagged(index, row, temperature, n, training=True, revisit=False):
            if index in (0, 1):
                return _zero_var_group(index)
            if index == 2:
                await asyncio.sleep(0.02)
                return _informative_group(index)
            await release_slowest.wait()
            return _informative_group(index)

        pipe._group_tagged = fake_group_tagged
        kept, _ = await asyncio.wait_for(pipe._collect(target=4, temperature=0.7), timeout=1.0)
        # Prompts 0,1 finished zero-variance leaving 2 in_flight with len(kept)==0 -> must NOT return empty.
        # Once prompt 2 finishes (len(kept)==1, len(in_flight)==1 <= 2), returns early leaving prompt 3 continuing.
        assert [g[0].row["id"] for g in kept] == [2]
        assert len(pipe.continuing) == 1
        release_slowest.set()
        await asyncio.gather(*pipe.continuing)
        pipe.continuing.clear()

    asyncio.run(run())


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"rollout.straggler_carry": 2, "rollout.max_staleness": 0}, "straggler_carry > 0 requires"),
        ({"rollout.straggler_carry": -1, "rollout.max_staleness": 2}, "rollout.straggler_carry must be an integer"),
        ({"rollout.straggler_carry": True, "rollout.max_staleness": 2}, "rollout.straggler_carry must be an integer"),
    ],
)
def test_straggler_carry_config_validation_rejects_invalid(overrides, match):
    cfg = RLConfig()
    for key, value in {"model.policy": "p", "data.dataset": "d", "rollout.backend": "vllm", **overrides}.items():
        if key == "rollout.straggler_carry" and isinstance(value, bool):
            cfg.rollout.straggler_carry = value
        else:
            cfg.set(key, value)
    with pytest.raises(RLConfigError, match=match):
        cfg.validate(python_rewards=True)


def test_straggler_carry_config_validation_accepts_valid():
    cfg = RLConfig()
    for key, value in {
        "model.policy": "p",
        "data.dataset": "d",
        "rollout.backend": "vllm",
        "rollout.max_staleness": 2,
        "rollout.straggler_carry": 2,
    }.items():
        cfg.set(key, value)
    cfg.validate(python_rewards=True)

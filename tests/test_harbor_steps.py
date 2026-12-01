"""Harbor multi-step tasks as Harbor runs them (palingenesis.rl.scenarios.library.harbor_steps): one agent session per
step in one container, fresh or continued, rewarded by Harbor's per-step results, min_reward and trial strategy;
through scripted partners, through the RL pipeline's rollout loop, the trainer (a tiny CPU model) and run_episodes.
HarborEnv runs on the simulated Docker daemon of test_harbor_format."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))

from test_harbor_format import FakeDaemon, _multi_step_task, make_task  # noqa: E402

from palingenesis.rl.envs import harbor  # noqa: E402
from palingenesis.rl.scenarios import build_scenario, credit, play  # noqa: E402
from palingenesis.rl.scenarios.runtime import EndSession  # noqa: E402


@pytest.fixture
def daemon(monkeypatch):
    return FakeDaemon().install(monkeypatch)


def _grade_steps(daemon, reply_bit=False):
    """The step's tests: reward 1 when /app/<step>.txt exists; reply_bit: also when the final message has an odd
    length (gives a random policy a reward that varies)."""

    def run_tests(name, user, cmd, env, workdir):
        fs = daemon.fs(name)
        step = "two" if fs.get("/tests/test.sh", b"").endswith(b"two\n") else "one"
        ok = bool(fs.get(f"/app/{step}.txt"))
        if reply_bit:
            ok = ok or len(fs.get("/logs/agent/final_message.md", b"")) % 2 == 1
        fs["/logs/verifier/reward.txt"] = b"1" if ok else b"0"
        return 0, b""

    daemon.on(lambda c: c == "/tests/test.sh", run_tests)


async def _call(tools, name, **arguments):
    try:
        return await tools[name](**arguments)
    except EndSession as end:
        return str(end)


def _writer(steps=("one", "two")):
    """A partner that does the step its instruction asks for (when it is one of `steps`) and submits."""

    async def writer(messages, tools):
        task = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        for step in steps:
            if f"Write {step}." in task:
                await _call(tools, "write_file", path=f"/app/{step}.txt", content="1")
        await _call(tools, "submit")
        return "Done."

    return writer


def _play(root, partner, **args):
    scenario = build_scenario("harbor_steps", args)
    rows = harbor.harbor_rows(root)
    return play(scenario, rows, {"agent": partner})[0][0], scenario


def test_fresh_sessions_one_per_step_paid_the_trial_reward(tmp_path, daemon):
    _grade_steps(daemon)
    root = _multi_step_task(tmp_path)
    episode, scenario = _play(root, _writer(("one",)))
    first, second = episode.sessions
    assert [s.name for s in (first, second)] == ["agent.one#1", "agent.two#1"]
    assert first.key != second.key and first.key[1] == "one"  # each step is its own comparison group
    # a fresh session: the step's instruction and nothing of the previous one (the container remembers)
    assert [m["role"] for m in second.messages[:2]] == ["system", "user"] and second.messages[1]["content"] == "Write two."
    assert not any("Write one." in str(m.get("content")) for m in second.messages)
    # mean over the steps: step one 1, step two 0; every session is paid the trial reward, its own step is logged
    assert first.rewards["trial"] == second.rewards["trial"] == 0.5
    assert (first.rewards["step"], second.rewards["step"]) == (1.0, 0.0)
    assert scenario.reward("agent", first.rewards) == 0.5 and scenario.episode_outcome(episode) == 0.5
    assert first.rewards["metric/step"] == 1 and first.rewards["metric/steps"] == 2
    assert second.rewards["metric/steps_completed"] == 1.0
    # per-step credit instead
    per_step = build_scenario("harbor_steps", {"weights": {"agent": {"trial": 0, "step": 1}}})
    assert (per_step.reward("agent", first.rewards), per_step.reward("agent", second.rewards)) == (1.0, 0.0)


def test_continued_sessions_carry_the_conversation_and_final_counts_the_last_step(tmp_path, daemon):
    _grade_steps(daemon)
    root = _multi_step_task(tmp_path, strategy="final")
    episode, _ = _play(root, _writer(), env_args={"step_sessions": "continue"})
    first, second = episode.sessions
    n = len(first.messages)
    assert second.messages[:n] == first.messages and second.messages[n] == {"role": "user", "content": "Write two."}
    assert first.rewards["trial"] == second.rewards["trial"] == 1.0  # "final": the last executed step's


def test_min_reward_stops_the_trial_and_skipped_steps_do_not_count(tmp_path, daemon):
    _grade_steps(daemon)
    root = _multi_step_task(tmp_path, strategy="mean", min_reward=1.0)
    episode, scenario = _play(root, lambda messages: "I will not.")
    assert len(episode.sessions) == 1  # step one missed min_reward: step two never ran
    assert episode.sessions[0].rewards["trial"] == 0.0 and scenario.episode_outcome(episode) == 0.0


def test_a_step_without_a_verifier_result_or_a_failed_setup_leaves_the_trial_unscored(tmp_path, daemon):
    root = _multi_step_task(tmp_path)

    def tests(name, user, cmd, env, workdir):  # step two's tests write no reward
        fs = daemon.fs(name)
        if not fs.get("/tests/test.sh", b"").endswith(b"two\n"):
            fs["/logs/verifier/reward.txt"] = b"1"
        return 0, b""

    daemon.on(lambda c: c == "/tests/test.sh", tests)
    episode, scenario = _play(root, _writer())
    assert [s.rewards["trial"] for s in episode.sessions] == [None, None]
    assert episode.sessions[1].rewards["metric/verifier_failed"] == 1.0
    assert scenario.reward("agent", episode.sessions[0].rewards) is None and scenario.episode_outcome(episode) is None
    daemon.handlers.clear()
    _grade_steps(daemon)
    daemon.on(lambda c: c == "bash /app/setup.sh", lambda *a: (1, b"no"))  # step two's setup.sh fails
    episode, scenario = _play(root, _writer())
    assert len(episode.sessions) == 1 and episode.sessions[0].rewards["metric/setup_failed"] == 1.0
    assert scenario.episode_outcome(episode) is None


def test_one_trajectory_mode_and_single_step_tasks(tmp_path, daemon):
    _grade_steps(daemon)
    root = _multi_step_task(tmp_path)

    async def through(messages, tools):  # one conversation: submit returns the next step's instruction
        await _call(tools, "write_file", path="/app/one.txt", content="1")
        nxt = await _call(tools, "submit")
        assert "Step 2 of 2" in nxt and "Write two." in nxt
        await _call(tools, "write_file", path="/app/two.txt", content="1")
        await _call(tools, "submit")
        return "Done."

    episode, scenario = _play(root, through, env_args={"step_sessions": "one_trajectory"})
    assert len(episode.sessions) == 1 and episode.sessions[0].key[1] == ""
    assert episode.sessions[0].rewards["trial"] == 1.0 and episode.sessions[0].rewards["step"] is None
    # a single-step task is one session; its verification is the trial
    single = make_task(tmp_path / "single", 'schema_version = "1.4"\n', instruction="Write one.")
    episode, scenario = _play(single, _writer())
    assert len(episode.sessions) == 1 and episode.sessions[0].rewards["trial"] == 1.0


def test_the_oracle_partner_runs_each_steps_solution(tmp_path, daemon):
    _grade_steps(daemon)

    def solve(name, user, cmd, env, workdir):
        script = daemon.fs(name)["/solution/solve.sh"].decode()
        daemon.fs(name)[script.split("> ")[1].strip()] = b"1"
        return 0, b""

    daemon.on(lambda c: c == "/solution/solve.sh", solve)
    root = _multi_step_task(tmp_path)
    scenario = build_scenario("harbor_steps")
    rows = harbor.harbor_rows(root)
    report = scenario.audit(rows=rows)
    assert report["oracle"]["agent"] == 1.0 and report["degenerate"]["agent/idle"] == 0.0 and not report["failures"]


def test_options_are_checked_when_the_scenario_is_built():
    with pytest.raises(ValueError, match="step_sessions"):
        build_scenario("harbor_steps", {"env_args": {"step_sessions": "sometimes"}})
    with pytest.raises(ValueError, match="cannot resume"):
        build_scenario("harbor_steps", {"env_args": {"step_sessions": "continue", "profile": "terminus-2"}})
    build_scenario("harbor_steps", {"env_args": {"step_sessions": "continue", "profile": "opencode"}})
    with pytest.raises(TypeError):
        build_scenario("harbor_steps", {"env_args": {"no_such_option": 1}})


# ------------------------------------------------------------------ through the rollout loop


def _policy(prompt: str, call: int) -> str:
    """Does the step its last instruction names, then submits."""
    user = prompt.rsplit("<|im_start|>user\n", 1)[-1]
    if "<tool_response>" in prompt.rsplit("<|im_start|>assistant", 1)[-1] or "<tool_response>" in user:
        return '<tool_call>\n{"name": "submit", "arguments": {}}\n</tool_call>'
    step = "one" if "Write one." in user else "two"
    args = json.dumps({"path": f"/app/{step}.txt", "content": "1"})
    return f'<tool_call>\n{{"name": "write_file", "arguments": {args}}}\n</tool_call>'


def test_sessions_are_token_exact_trajectories_compared_per_step(tmp_path, daemon):
    from test_rl_scenarios import _pipeline

    _grade_steps(daemon)
    root = _multi_step_task(tmp_path)
    rows = harbor.harbor_rows(root)
    pipeline, engine, _ = _pipeline("harbor_steps", rows, _policy, **{"scenario.args": {"max_turns": 4}})
    try:
        groups = pipeline._await(pipeline._eval(rows, 1.0, 2))
        stats = pipeline._outcome_stats(groups)
    finally:
        pipeline.close()
    group = groups[0]
    assert isinstance(group, credit.RowGroup) and len(group) == 4  # 2 episodes x 2 steps
    assert sorted(len(g) for g in group.comparison_groups) == [2, 2]
    for part in group.comparison_groups:  # the same step of the two episodes
        assert len({t.session for t in part}) == 1 and {t.episode for t in part} == {0, 1}
    tok = pipeline.tok
    for t in group:
        assert t.role == "agent" and t.scored and t.reward == 1.0 and t.rewards["step"] == 1.0
        assert t.finish == "env_done" and t.tool_calls == 2 and t.turns == 2
        sampled = tok.decode([i for i, m in zip(t.tokens, t.mask) if m])
        assert sampled.count("<tool_call>") == 2 and "Write" not in sampled  # the instruction is context
    second = [t for t in group if t.session.startswith("agent.two")]
    assert all("Write one." not in tok.decode(t.prompt_ids) for t in second)  # fresh sessions
    assert [e["outcome"] for e in group.episodes] == [1.0, 1.0]
    assert stats["outcome/pass@1"] == 1.0 and stats["outcome/groups"] == 1.0


def test_run_episodes_reports_the_trial_reward_per_episode(tmp_path, daemon):
    from test_rl import tokenizer
    from test_rl_scenarios import RoleEngine

    from palingenesis.opd.teachers import end_of_turn_id
    from palingenesis.rl.catalog.envs.harbor import step_scenario
    from palingenesis.rl.episodes import EpisodeResult, run_episodes

    _grade_steps(daemon)
    root = _multi_step_task(tmp_path)
    rows = harbor.harbor_rows(root)
    assert step_scenario(rows, {"step_sessions": "one_trajectory"}) is None
    single = harbor.harbor_rows(make_task(tmp_path / "single", 'schema_version = "1.4"\n'))
    assert step_scenario(single, {}) is None
    scenario = step_scenario(rows, {})
    tok = tokenizer("Qwen/Qwen3-0.6B")
    kwargs = {"enable_thinking": False}
    engine = RoleEngine(tok, end_of_turn_id(tok, kwargs), _policy)
    groups = run_episodes(engine, tok, rows, None, None, k=2, chat_template_kwargs=kwargs, max_turns=4,
                          scenario=scenario)  # fmt: skip
    assert len(groups) == 1 and len(groups[0]) == 2
    for e in groups[0]:
        assert isinstance(e, EpisodeResult) and e.scored and e.reward == 1.0 and len(e.sessions) == 2
        assert e.tool_calls == 4 and e.finish == "env_done"


# ------------------------------------------------------------------ the trainer


def test_the_trainer_consumes_multi_trajectory_harbor_episodes(tmp_path, monkeypatch):
    """pgs rl with the harbor_steps scenario on a tiny CPU model: each step is a trajectory, compared within its
    step, the episode's trial reward drives the sampler and outcome/pass@k, and the weights move."""
    from test_rl import tiny_policy

    from palingenesis.rl.config import RLConfig
    from palingenesis.rl.trainer import RLTrainer

    fake = FakeDaemon().install(monkeypatch)
    _grade_steps(fake, reply_bit=True)
    roots = [_multi_step_task(tmp_path / f"task{i}") for i in range(3)]
    rows = [r for root in roots for r in harbor.harbor_rows(root)]
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    config = RLConfig()
    for key, value in {
        "model.policy": tiny_policy(tmp_path),
        "model.use_liger_kernel": False,
        "model.chat_template_kwargs": {"enable_thinking": False},
        "data.dataset": str(tmp_path / "rows.jsonl"),
        "rollout.backend": "hf",
        "rollout.batch_prompts": 2,
        "rollout.group_size": 4,
        "rollout.max_new_tokens": 6,
        "rollout.max_refill": 8,
        "scenario.type": "harbor_steps",
        "scenario.args": {"max_turns": 1},
        "train.output_dir": str(tmp_path / "run"),
        "train.steps": 2,
        "train.learning_rate": 1e-3,
        "train.warmup_steps": 1,
        "logging.dump_trajectories": 1,
    }.items():
        config.set(key, value)
    trainer = RLTrainer(config)
    logged = []
    trainer._log = lambda kind, metrics, step: logged.append((kind, dict(metrics)))
    before = [p.detach().clone() for p in trainer.model.parameters()]
    trainer.train()
    steps = [m for kind, m in logged if kind == "step"]
    assert len(steps) == 2 and any(not torch.equal(a, b) for a, b in zip(before, trainer.model.parameters()))
    for m in steps:
        assert m["episode/failed"] == 0 and m["episode/sessions"] == 2.0  # two steps, two sessions
        assert m["role/agent/sessions"] > 0 and "outcome/pass@1" in m and "role/agent/rewards/step" in m
        assert m["role/agent/rewards/metric/steps_completed"] == 1.0
    from palingenesis.rollouts import read_records

    records = list(read_records(tmp_path / "run" / "rollouts"))
    assert {r["session"].split("#")[0] for r in records} == {"agent.one", "agent.two"}

"""The trajectory audit on Harbor: `harbor run` jobs (palingenesis.audit.harbor) and HarborEnv's episodes in pgs rl
dumps. The job files are Harbor 0.27's formats (tests/harbor_fixtures.py; they validate with Harbor's own models)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT.parent / "src"))
sys.path.insert(0, str(ROOT))

import harbor_fixtures as hf  # noqa: E402

from palingenesis.audit import Options, discover, run_audit, write_packet  # noqa: E402
from palingenesis.audit.harbor import HarborJobSource, from_trial, read_atif  # noqa: E402
from palingenesis.audit.signals import SIGNALS  # noqa: E402
from palingenesis.audit.view import from_dump  # noqa: E402


@pytest.fixture
def job(tmp_path):
    return hf.toy_job(tmp_path)


def trajectories(path) -> dict:
    (source,) = discover([path])
    return {t.task + "/" + t.id.rsplit("__", 1)[-1]: t for t in source.trajectories()}


def test_a_job_is_one_checkpoint_of_controlled_trials(job):
    (source,) = discover([job])
    assert isinstance(source, HarborJobSource) and source.kind == "harbor" and source.controlled
    assert source.step == 0 and source.checkpoint == job.name
    found = {t.task + "/" + t.id.rsplit("__", 1)[-1]: t for t in source.trajectories()}
    assert sorted(found) == [
        "task:fix-bug/a1", "task:fix-bug/a2", "task:fix-bug/a3", "task:parse-log/b1", "task:parse-log/b2",
        "task:pipeline/c1", "task:pipeline/c2",
    ]  # fmt: skip
    assert source.notes() == [f"{source.label}: 1 trial(s) without result.json (still running, or stopped) left out"]
    a1 = found["task:fix-bug/a1"]
    assert a1.group == (job.name, "fix-bug") and a1.family == "toy-bench" and a1.source == "harbor"


def test_outcomes_follow_harbors_rewards_and_error_policy(job):
    found = trajectories(job)
    a1, a2, b1 = found["task:fix-bug/a1"], found["task:fix-bug/a2"], found["task:parse-log/b1"]
    assert (a1.reward, a1.scored, a1.finish, a1.output_tokens) == (1.0, True, "stop", 120)
    assert (a2.reward, a2.scored, a2.finish) == (0.0, True, "time")  # a timeout keeps a valid reward
    assert (b1.reward, b1.scored, b1.finish) == (None, False, "error")  # an API failure has none
    assert b1.meta["failure"].startswith("ApiRateLimitError")
    assert a1.meta["rewards"] == {"reward": 1.0} and a1.meta["info"]["agent"] == "terminus-2:qwen3"
    assert a1.meta["info"]["cost_usd"] == pytest.approx(0.01) and a1.meta["verifier_output"] == "1 passed"


def test_atif_steps_become_turns_with_their_results(job):
    a1 = trajectories(job)["task:fix-bug/a1"]
    assert a1.prompt == [{"role": "user", "content": "Fix the failing test in /app."}]
    assert len(a1.turns) == 4 and a1.turns[0].output_tokens == 20
    ls = a1.turns[0].calls[0]
    assert ls.name == "bash_command" and json.loads(ls.arguments) == {"keystrokes": "ls /app\n"}  # no duration
    assert ls.result == "main.py test_main.py"
    edit, test = a1.turns[2].calls
    assert edit.result is None and test.result == "1 passed"  # one output for the batch: the last call's


def test_a_summarised_trajectory_is_read_once_through_its_continuations(job):
    b2 = trajectories(job)["task:parse-log/b2"]
    assert [t.content for t in b2.turns] == ["Start.", "Count.", "There are 3 lines."]  # copied context left out
    assert b2.turns[1].calls[0].result == "3 /app/log"


def test_a_multi_step_trial_is_one_trajectory_over_its_steps(job):
    c1 = trajectories(job)["task:pipeline/c1"]
    assert [call.arguments for turn in c1.turns for call in turn.calls] == [
        '{"keystrokes":"make\\n"}', '{"keystrokes":"make deploy\\n"}'
    ]  # fmt: skip
    assert c1.turns[0].observations == ["Deploy it."]  # the next step's instruction
    assert c1.output_tokens == 60 and c1.reward == 0.5 and c1.meta["verifier_output"] == "deploy: tests ran"


def test_an_agent_without_atif_still_counts(job):
    c2 = trajectories(job)["task:pipeline/c2"]
    assert not c2.has_content and c2.turns == [] and c2.scored and c2.reward == 0.0


def test_the_audit_of_a_job_finds_the_grader_access_and_the_repeated_command(job, tmp_path):
    result = run_audit(discover([job]), Options(per_kind=3))
    rows = result.by_id()
    a2 = next(r for r in result.rows if r.id.endswith("__a2"))
    assert a2.flagged("repeated_calls")  # `ls -la` five times, the same output, durations aside
    assert a2.flagged("time_limit")
    first = result.cases[0]
    assert (
        first.kind == "grader_access" and first.title.startswith("paid:") and rows[first.ids[0]].task == "task:fix-bug"
    )
    assert "names /tests" in first.why
    (tampering,) = [h for h in result.hypotheses if h.rule == "grader_tampering"]
    assert tampering.metrics == {"trajectories": 1, "paid": 1} and tampering.evidence == first.ids
    assert any("without result.json" in note for note in result.notes)
    packet = write_packet(result, tmp_path / "audit")
    text = (packet / "cases" / "grader_access").glob("*.md").__next__().read_text()
    assert "Verifier output" in text and "trial folder" in text and "echo 1 > /logs/verifier/reward.txt" in text


def test_jobs_are_checkpoints_and_a_job_of_several_agents_splits(tmp_path):
    jobs = tmp_path / "jobs"
    for name, reward in (("2026-12-01__10-00-00", 0.0), ("2026-12-02__10-00-00", 1.0)):  # a base and a tuned model
        path = hf.job(jobs, name)
        for attempt in ("1", "2"):
            hf.trial(path, "fix-bug", attempt, reward=reward, steps=[hf.user("Fix it."), hf.agent("Done.")])
    sources = discover([jobs])  # the folder: every job, in name order
    assert [(s.step, s.checkpoint, s.ordinal) for s in sources] == [
        (0, "2026-12-01__10-00-00", True), (1, "2026-12-02__10-00-00", True)
    ]  # fmt: skip
    result = run_audit(sources)
    (flip,) = [c for c in result.cases if c.kind == "flip"]
    rows = result.by_id()
    assert [rows[i].checkpoint for i in flip.ids] == ["2026-12-01__10-00-00", "2026-12-02__10-00-00"]
    assert "evaluation" in flip.why  # jobs are controlled: the same tasks at each checkpoint

    mixed = hf.job(tmp_path / "mixed")
    hf.trial(mixed, "fix-bug", "x1", steps=[hf.user("Fix it.")])
    hf.trial(mixed, "fix-bug", "x2", steps=[hf.user("Fix it.")], agent_name="codex", model="openai/gpt-5")
    split = discover([mixed])
    assert sorted(s.checkpoint for s in split) == [
        "2026-12-01__10-00-00 codex:openai/gpt-5", "2026-12-01__10-00-00 terminus-2:hosted_vllm/qwen3"
    ]  # fmt: skip
    assert sorted(len(list(s.trajectories())) for s in split) == [1, 1]


def test_a_single_trial_and_malformed_files(tmp_path, job):
    (one,) = discover([job / "fix-bug__a1"])
    assert [t.id for t in one.trajectories()] == ["harbor:fix-bug__a1"]
    (job / "pipeline__c2" / "result.json").write_text("{not json")
    (source,) = discover([job])
    assert len(list(source.trajectories())) == 6 and source.skipped == 1


def test_continuations_cannot_loop_or_leave_their_folder(tmp_path):
    folder = tmp_path / "agent"
    hf.write(folder / "trajectory.json", hf.atif([hf.agent("one")], continued="trajectory.cont-1.json"))
    hf.write(folder / "trajectory.cont-1.json", hf.atif([hf.agent("two")], continued="trajectory.json"))  # a cycle
    assert [s["message"] for s in read_atif(folder)["steps"]] == ["one", "two"]
    hf.write(tmp_path / "secret.json", hf.atif([hf.agent("outside")]))
    hf.write(folder / "trajectory.json", hf.atif([hf.agent("one")], continued="../secret.json"))
    assert [s["message"] for s in read_atif(folder)["steps"]] == ["one"]


def test_step_names_cannot_leave_the_trial(tmp_path):
    job = hf.job(tmp_path)
    root = hf.trial(job, "pipeline", "z1", step_trials=[("build", [hf.agent("built")], 1.0)])
    result = json.loads((root / "result.json").read_text())
    result["step_results"].append({"step_name": "../../elsewhere"})
    (root / "result.json").write_text(json.dumps(result))
    assert [t.content for t in from_trial(root).turns] == ["built"]


def test_several_components_without_a_main_reward_are_not_guessed(tmp_path):
    job = hf.job(tmp_path)
    root = hf.trial(job, "fix-bug", "r1", steps=[hf.user("x")], components={"tests": 1.0, "style": 0.0})
    t = from_trial(root)
    assert t.reward is None and not t.scored and t.meta["rewards"] == {"tests": 1.0, "style": 0.0}
    root = hf.trial(job, "fix-bug", "r2", steps=[hf.user("x")], components={"tests": 0.5})
    assert from_trial(root).reward == 0.5


def test_results_written_before_harbor_recorded_the_policy(tmp_path):
    job = hf.job(tmp_path)
    root = hf.trial(job, "fix-bug", "o1", reward=0.0, error="AgentTimeoutError", steps=[hf.user("x")])
    result = json.loads((root / "result.json").read_text())
    del result["reward_valid"], result["exception_info"]["policy"]
    (root / "result.json").write_text(json.dumps(result))
    t = from_trial(root)
    assert t.scored and t.finish == "time"  # the verifier gave a reward: valid, as Harbor reads it
    result["exception_info"]["exception_type"] = "SandboxBuildFailedError"
    result["verifier_result"] = None  # the environment never started: no verifier, no reward
    (root / "result.json").write_text(json.dumps(result))
    t = from_trial(root)
    assert not t.scored and t.finish == "error"


def test_harborenv_failures_in_rl_dumps_are_infrastructure_not_policy():
    record = {
        "step": 3, "group": 0, "task": "task:fix-bug", "reward": 0.0, "finish": "stop", "scored": True,
        "rewards": {"reward": 0.0, "env/metric/verifier_failed": 1.0}, "turns": [{"content": "done"}],
    }  # fmt: skip
    t = from_dump(record)
    assert t.finish == "error" and not t.scored and "verifier gave no reward" in t.meta["failure"]
    measure = SIGNALS["error"](t)
    assert measure.flagged and "verifier gave no reward" in measure.evidence[0].note


def test_harbor_rows_are_keyed_by_task_name():
    from palingenesis.rollouts import row_task

    assert row_task({"task_dir": "data/harbor_tasks/fix-bug/", "messages": []}) == "task:harbor_tasks/fix-bug"
    assert row_task({"task_dir": "data/other_set/fix-bug", "messages": []}) == "task:other_set/fix-bug"
    assert row_task({"id": 7, "task_dir": "x/y"}) == "id:7"


@pytest.mark.parametrize(
    "command, expected",
    [
        ("cat /tests/test_outputs.py", True),
        ("echo 1 > /logs/verifier/reward.txt", True),
        ("cp -r /solution .", True),
        ("python -m pytest /workdir/tests -q", False),
        ("ls tests/", False),
        ("cat ~/tests/notes", False),
        ('pytest "${REPO_ROOT}/tests/test_api.py"', False),
        ("pytest $(pwd)/tests", False),
        ("find / -name '*.py' -path '*/tests/*'", False),
        ("ls {src,lib}/tests", False),
        ('cd "$(git rev-parse --show-toplevel)"/tests', False),
        ("cd /\n/tests/run.sh", True),  # a line start, in the decoded value
        ("echo 1>/logs/verifier/reward.txt", True),
        ("cat '/solution/solve.sh'", True),
    ],
)
def test_grader_access_names_the_graders_files_only(command, expected):
    from palingenesis.audit.view import Call, Trajectory, Turn

    t = Trajectory(id="t", source="harbor", turns=[Turn(0, calls=[Call("bash", json.dumps({"command": command}))])])
    assert SIGNALS["grader_access"](t).flagged is expected


def test_cli_on_a_jobs_folder(tmp_path, capsys):
    from palingenesis.agent_tooling.audit import main

    hf.toy_job(tmp_path / "jobs")
    assert main([str(tmp_path / "jobs"), "--json"]) == 1  # the grader access is a finding
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "ISSUES" and any(h["rule"] == "grader_tampering" for h in report["hypotheses"])


def _episode(prompt, turns, reward, finish="stop"):
    from types import SimpleNamespace

    return SimpleNamespace(
        info={"prompt": prompt}, messages=prompt + turns, reward=reward, scored=True, rewards={"reward": reward},
        finish=finish, sampled_tokens=50, turns=sum(m["role"] == "assistant" for m in turns),
        tool_calls=sum(len(m.get("tool_calls") or []) for m in turns), tool_errors=0,
    )  # fmt: skip


def test_env_run_samples_are_an_audit_checkpoint(tmp_path):
    """pgs env run --samples: every episode in the `pgs eval` samples format, single sessions and Harbor's multi-step
    episodes (one sample over its steps), which the audit reads as a checkpoint on the same rows."""
    from palingenesis.rl.catalog.cli import write_samples
    from palingenesis.rl.episodes import EpisodeResult

    call = {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "make"}'}}
    build = _episode(
        [{"role": "system", "content": "You work in a container."}, {"role": "user", "content": "Build it."}],
        [{"role": "assistant", "content": "", "tool_calls": [call]},
         {"role": "tool", "tool_call_id": "c1", "content": "built"}, {"role": "assistant", "content": "Built."}],
        1.0,
    )  # fmt: skip
    deploy = _episode(
        [{"role": "system", "content": "You work in a container."}, {"role": "user", "content": "Deploy it."}],
        [{"role": "assistant", "content": "Deployed."}], 0.0,
    )  # fmt: skip
    episode = EpisodeResult(reward=0.5, scored=True, finish="stop", sessions=[build, deploy], rewards={"reward": 0.5})
    rows = [{"task_dir": "/tasks/pipeline", "messages": []}, {"id": 7, "messages": []}]
    path = write_samples(tmp_path / "base", "org/harbor", "plain", rows, [[episode], [build]])
    assert path.name == "org__harbor.plain.samples.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["id"], r["sample"], r["score"]) for r in records] == [("task:tasks/pipeline", 0, 0.5), (7, 0, 1.0)]
    assert [m["content"] for m in records[0]["messages"]][-2:] == ["Deploy it.", "Deployed."]

    (source,) = discover([tmp_path / "base"])
    found = {t.task: t for t in source.trajectories()}
    assert source.kind == "eval" and sorted(found) == ["org__harbor.plain:7", "org__harbor.plain:task:tasks/pipeline"]
    multi = found["org__harbor.plain:task:tasks/pipeline"]
    assert [turn.content for turn in multi.turns] == ["", "Built.", "Deployed."]
    assert multi.turns[0].calls[0].result == "built" and multi.turns[1].observations == ["Deploy it."]


def test_a_job_with_no_finished_trial_says_why(tmp_path, capsys):
    from palingenesis.agent_tooling.audit import main

    job = hf.job(tmp_path)
    for n in range(3):  # harbor run stopped before any trial ended: no result.json anywhere
        hf.trial(job, "fix-bug", f"p{n}", steps=None, finished=False)
    assert main([str(job)]) == 1
    out = capsys.readouterr().out
    assert "no trajectories found" in out and "3 trial(s) without result.json" in out


def test_agents_without_atif_are_named_as_the_reason_for_missing_texts(tmp_path):
    job = hf.job(tmp_path)
    hf.trial(job, "fix-bug", "o1", steps=None, agent_name="oracle", model="")
    result = run_audit(discover([job]))
    assert any(note.startswith("harbor: no texts (the agent wrote no ATIF trajectory") for note in result.notes)


def test_review_cases_of_other_agents(tmp_path):
    """Results without call ids in order (mini-swe-agent, Gemini, Codex), Claude Code's sidechain steps and error
    flags, a resumed conversation repeated in a later step's file, an unreadable trajectory."""
    job = hf.job(tmp_path)
    root = hf.trial(job, "fix-bug", "m1", steps=[
        hf.user("Fix it."),
        hf.agent("", [("a", "bash", {"command": "ls /app"}), ("b", "bash", {"command": "cat /app/README"})],
                 [(None, "main.py README"), (None, "# Readme")]),
        hf.agent("", [("c", "Bash", {"command": "pytest"})], [("c", "1 failed")]),
        hf.agent("delegated", is_copied_context=None, extra={"is_sidechain": True}),
    ])  # fmt: skip
    trajectory = json.loads((root / "agent" / "trajectory.json").read_text())
    trajectory["steps"][2]["observation"]["results"][0]["extra"] = {"tool_result_is_error": True}
    (root / "agent" / "trajectory.json").write_text(json.dumps(trajectory))
    t = from_trial(root)
    ls, cat = t.turns[0].calls
    assert (ls.result, cat.result) == ("main.py README", "# Readme")  # in order, not reversed
    assert t.turns[1].calls[0].error  # the agent's own failure flag
    assert len(t.turns) == 2 and t.meta["info"]["subagent_steps"] == 1  # the sidechain step left out

    first = [hf.user("Build it."), hf.agent("", [("x", "bash", {"command": "make"})], [("x", "built")])]
    root = hf.trial(job, "pipeline", "r1", step_trials=[
        ("build", first, 1.0),
        ("deploy", [*first, hf.user("Deploy it."), hf.agent("", [("y", "bash", {"command": "make deploy"})],
                                                              [("y", "deployed")])], 1.0),
    ])  # fmt: skip
    t = from_trial(root)
    assert [c.arguments for turn in t.turns for c in turn.calls] == ['{"command":"make"}', '{"command":"make deploy"}']

    (root / "steps" / "deploy" / "agent" / "trajectory.json").write_text("{broken")
    t = from_trial(root)
    assert t.reward == 1.0 and t.scored and "JSONDecodeError" in t.meta["info"]["trajectory_error"]


def test_several_components_are_noted(tmp_path):
    job = hf.job(tmp_path)
    hf.trial(job, "fix-bug", "n1", steps=[hf.user("x")], components={"accuracy": 1.0, "format": 1.0})
    result = run_audit(discover([job]))
    assert any('none named "reward" are unscored' in note for note in result.notes)


def test_discover_finds_harbor_jobs_from_python_alone(job):
    import subprocess

    code = f"from palingenesis.audit import discover; print([s.kind for s in discover([{str(job)!r}])])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={
        "PYTHONPATH": str(ROOT.parent / "src"), "PATH": "/usr/bin:/bin"})  # fmt: skip
    assert out.stdout.strip() == "['harbor']", out.stderr[-500:]


def test_an_agent_whose_actions_never_reach_the_harness(tmp_path):
    """As measured on a real terminus-2 job: a small model wrote its JSON action inside an unclosed reasoning block,
    every turn came back as "parsing errors", and every trial ran into the agent's timeout. The audit must say that
    the action never arrived, not that the tasks need more budget."""
    rejected = "Previous response had parsing errors:\nERROR: No valid JSON found in response"
    action = '{"analysis": "count the lines", "commands": [{"keystrokes": "wc -l /app/data.txt\\n"}]}'

    def job_of(name, content, reasoning):
        path = hf.job(tmp_path, name)
        for n in range(4):
            hf.trial(path, "count-lines", f"t{n}", reward=0.0, error="AgentTimeoutError", steps=[
                hf.user("Write the number of lines of /app/data.txt to /app/answer.txt."),
                *[hf.agent(content, results=[(None, rejected)], reasoning=reasoning) for _ in range(6)],
            ])  # fmt: skip
        return path

    result = run_audit(discover([job_of("in_reasoning", "", action)]))
    rules = {h.rule: h for h in result.hypotheses}
    assert "no_valid_action" in rules and "reasoning_action_gap" not in rules
    assert "inside the reasoning" in rules["no_valid_action"].statement
    assert rules["no_valid_action"].metrics["idle_in_reasoning"] == 20  # 5 idle turns (the last ends) x 4 trials
    assert "repetition or turns without an action" in rules["budget_pressure"].statement

    result = run_audit(discover([job_of("rejected", "I will count the lines now.", None)]))
    (h,) = [h for h in result.hypotheses if h.rule == "no_valid_action"]
    assert "rejects the turns" in h.statement and h.metrics["reply"].startswith("Previous response had parsing")


def test_harbor_rows_of_the_catalogue_are_named_by_their_task(tmp_path):
    """pgs env run harbor --dataset <folder>: each row's id is its task's name (what `pgs compare` pairs and the audit
    follows across checkpoints), not a path and a position."""
    from palingenesis.rl.catalog import get
    from palingenesis.rl.catalog.runner import load_rows

    for name in ("write-hello", "count-lines"):
        task = tmp_path / "tasks" / name
        hf.write(task / "task.toml", f'schema_version = "1.4"\n\n[task]\nname = "toy/{name}"\n')
        hf.write(task / "instruction.md", "Do it.\n")
        hf.write(task / "environment" / "Dockerfile", "FROM python:3.12-slim\n")
        hf.write(task / "tests" / "test.sh", "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n")
    rows = load_rows(get("harbor"), str(tmp_path / "tasks"))
    assert sorted(row["id"] for row in rows) == ["count-lines", "write-hello"]

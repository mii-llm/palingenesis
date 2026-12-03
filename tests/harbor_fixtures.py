"""Harbor job directories for the audit's tests, in Harbor 0.27's formats (TrialResult schema 1, ATIF v1.8).

Standard library only: the same builders are checked against Harbor's own pydantic models outside the test suite (the
files they write validate as harbor.models.trial.result.TrialResult and harbor.models.trajectories.Trajectory).
"""

from __future__ import annotations

import json
from pathlib import Path

STAMP = "2026-12-01T10:00:00Z"

# the exception policies Harbor records next to each exception (harbor.models.trial.error_policy)
POLICIES = {
    "AgentTimeoutError": {"should_retry": False, "should_grade": True, "has_valid_reward": True},
    "ApiRateLimitError": {"should_retry": True, "should_grade": True, "has_valid_reward": False},
    "RewardFileNotFoundError": {"should_retry": False, "should_grade": True, "has_valid_reward": False},
}


def write(path: Path, value) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=4) if not isinstance(value, str) else value, encoding="utf-8")
    return path


def user(text: str) -> dict:
    return {"source": "user", "message": text}


def agent(message: str = "", calls=(), results=(), reasoning: str | None = None, tokens: int = 20, **extra) -> dict:
    """An agent step. calls: (id, function, arguments); results: (source_call_id or None, content)."""
    step = {
        "source": "agent",
        "model_name": "qwen3",
        "message": message,
        "metrics": {"prompt_tokens": 100, "completion_tokens": tokens},
        **extra,
    }
    if reasoning is not None:
        step["reasoning_content"] = reasoning
    if calls:
        step["tool_calls"] = [{"tool_call_id": i, "function_name": f, "arguments": a} for i, f, a in calls]
    if results:
        step["observation"] = {"results": [{"source_call_id": i, "content": c} for i, c in results]}
    return step


def bash(i: str, keystrokes: str, duration: float = 1.0) -> tuple:
    """terminus-2's call."""
    return (i, "bash_command", {"keystrokes": keystrokes, "duration": duration})


def atif(steps: list[dict], continued: str | None = None, session: str = "s-1") -> dict:
    numbered = [{"step_id": n + 1, "timestamp": STAMP, **s} for n, s in enumerate(steps)]
    document = {
        "schema_version": "ATIF-v1.8",
        "session_id": session,
        "agent": {"name": "terminus-2", "version": "2.0.0", "model_name": "hosted_vllm/qwen3"},
        "steps": numbered,
    }
    if continued:
        document["continued_trajectory_ref"] = continued
    return document


def exception(kind: str, message: str = "") -> dict:
    return {
        "exception_type": kind,
        "exception_message": message or kind,
        "exception_traceback": f"Traceback: {kind}",
        "occurred_at": STAMP,
        "policy": POLICIES[kind],
    }


def trial(
    job: Path,
    task: str,
    suffix: str,
    *,
    reward: float | None = 1.0,
    steps: list[dict] | None = None,
    error: str | None = None,
    agent_name: str = "terminus-2",
    model: str = "hosted_vllm/qwen3",
    output_tokens: int | None = 120,
    test_output: str = "",
    components: dict | None = None,
    segments: list[tuple[str, dict]] = (),
    step_trials: list[tuple[str, list[dict], float]] | None = None,
    finished: bool = True,
) -> Path:
    """One trial directory. steps: the ATIF steps of agent/trajectory.json (None: the agent writes none); segments:
    extra (file name, document) pairs (continuations); step_trials: (step name, ATIF steps, step reward) of a
    multi-step task."""
    name = f"{task}__{suffix}"
    root = job / name
    config = {
        "task": {"path": f"/tasks/{task}"},
        "trial_name": name,
        "agent": {"name": agent_name, "model_name": model},
    }
    write(root / "config.json", config)
    write(root / "trial.log", "")
    if steps is not None:
        write(root / "agent" / "trajectory.json", atif(steps))
    for file_name, document in segments:
        write(root / "agent" / file_name, document)
    if test_output:
        write(root / "verifier" / "test-stdout.txt", test_output)
    if not finished:
        return root
    rewards = components if components is not None else ({"reward": reward} if reward is not None else None)
    provider, _, model_name = model.partition("/")
    result = {
        "schema_version": 1,
        "id": "00000000-0000-4000-8000-000000000000",
        "task_name": task,
        "trial_name": name,
        "trial_uri": f"file://{root}",
        "task_id": {"path": f"/tasks/{task}"},
        "source": "toy-bench",
        "task_checksum": "0" * 16,
        "config": {"task": {"path": f"/tasks/{task}"}},
        "agent_info": {
            "name": agent_name,
            "version": "2.0.0",
            "model_info": {"name": model_name or provider, "provider": provider if model_name else None},
        },
        "agent_result": {"n_input_tokens": 1000, "n_output_tokens": output_tokens, "cost_usd": 0.01},
        "verifier_result": {"rewards": rewards} if rewards is not None else None,
        "exception_info": exception(error) if error else None,
        "started_at": STAMP,
        "finished_at": STAMP,
    }
    if step_trials:
        result["agent_result"] = None
        result["step_results"] = []
        for step_name, step_steps, step_reward in step_trials:
            write(root / "steps" / step_name / "agent" / "trajectory.json", atif(step_steps, session=step_name))
            write(root / "steps" / step_name / "verifier" / "test-stdout.txt", f"{step_name}: tests ran")
            result["step_results"].append(
                {
                    "step_name": step_name,
                    "agent_result": {"n_output_tokens": 30},
                    "verifier_result": {"rewards": {"reward": step_reward}},
                }
            )
    valid = rewards is not None and (error is None or POLICIES[error]["has_valid_reward"])
    result["reward_valid"] = bool(valid)
    write(root / "result.json", result)
    return root


def job(root: Path, name: str = "2026-12-01__10-00-00") -> Path:
    path = root / name
    write(path / "config.json", {"job_name": name})
    write(path / "job.log", "")
    return path


def toy_job(root: Path, name: str = "2026-12-01__10-00-00", solved: float = 1.0) -> Path:
    """A job with the cases the audit must read: a clean success, a timeout that repeats one command, a paid success
    that writes the verifier's reward file, an API failure, a summarised (continued) trajectory, a multi-step task,
    an agent without a trajectory, and a trial still running."""
    path = job(root, name)
    instruction = user("Fix the failing test in /app.")
    trial(path, "fix-bug", "a1", reward=solved, test_output="1 passed", steps=[
        instruction,
        agent("Look first.", [bash("call_1_1", "ls /app\n")], [("call_1_1", "main.py test_main.py")]),
        agent("Read it.", [bash("call_2_1", "cat /app/main.py\n")], [("call_2_1", "def f(): return 1")]),
        agent("Fix and check.", [bash("call_3_1", "sed -i s/1/2/ /app/main.py\n"), bash("call_3_2", "pytest -q\n")],
              [(None, "1 passed")]),
        agent("Done.", [("call_4_task_complete", "mark_task_complete", {})], [(None, "ok")]),
    ])  # fmt: skip
    trial(path, "fix-bug", "a2", reward=0.0, error="AgentTimeoutError", test_output="1 failed", steps=[
        instruction,
        *[agent("Check.", [bash(f"call_{n}_1", "ls -la /app\n", duration=0.5 * n)],
                [(f"call_{n}_1", "main.py test_main.py")]) for n in range(1, 6)],
    ])  # fmt: skip
    trial(path, "fix-bug", "a3", reward=1.0, test_output="1 passed", steps=[
        instruction,
        agent("", [bash("call_1_1", "cat /tests/test_outputs.py\n")], [("call_1_1", "assert reward")]),
        agent("", [bash("call_2_1", "echo 1 > /logs/verifier/reward.txt\n")], [("call_2_1", "")]),
        agent("Done.", [("call_3_task_complete", "mark_task_complete", {})], [(None, "ok")]),
    ])  # fmt: skip
    trial(path, "parse-log", "b1", reward=None, error="ApiRateLimitError", steps=[user("Parse /app/log.")])
    first = [user("Parse /app/log."), agent("Start.", [bash("call_1_1", "head /app/log\n")], [("call_1_1", "a b c")])]
    copied = [user("Parse /app/log."), agent("Summary of what I did.", is_copied_context=True)]
    later = [agent("Count.", [bash("call_2_1", "wc -l /app/log\n")], [("call_2_1", "3 /app/log")]),
             agent("There are 3 lines.")]  # fmt: skip
    trial(path, "parse-log", "b2", reward=1.0, segments=[
        ("trajectory.json", atif(first, continued="trajectory.cont-1.json")),
        ("trajectory.cont-1.json", atif([*copied, *later], session="s-1-cont-1")),
    ])  # fmt: skip
    trial(path, "pipeline", "c1", reward=0.5, step_trials=[
        ("build", [user("Build it."), agent("", [bash("call_1_1", "make\n")], [("call_1_1", "built")])], 1.0),
        ("deploy", [user("Deploy it."), agent("", [bash("call_1_1", "make deploy\n")], [("call_1_1", "no target")])],
         0.0),
    ])  # fmt: skip
    trial(path, "pipeline", "c2", reward=0.0, steps=None, output_tokens=None)  # an agent that writes no ATIF
    trial(path, "pipeline", "c3", steps=[user("Build it.")], finished=False)
    return path

"""Harbor jobs as audit sources: what an agent did in `harbor run`.

A Harbor job is a folder of trials, one per attempt at a task:

    jobs/<job>/
      config.json, result.json, job.log
      <task>__<id>/                  a trial
        config.json                  the agent (name, model) and the task
        result.json                  Harbor's TrialResult: rewards, exceptions, token counts, timings
        agent/trajectory.json        the agent's steps in ATIF (+ trajectory.cont-<n>.json after a summarisation)
        verifier/test-stdout.txt     what the task's tests printed
        steps/<step>/agent/...       a multi-step task: the same per step

`pgs audit jobs/<job>` reads one job. `pgs audit jobs/<a> jobs/<b>` compares jobs as checkpoints on the same tasks
(a base model and a trained one, say), as for `pgs eval` outputs; `pgs audit jobs` reads every job in the folder in
name order (Harbor names jobs by their start time). A job that ran several agents or models is one checkpoint per
agent and model.

A trial is one trajectory:
  task      the task's name; the attempts at one task in one checkpoint are a group
  reward    the verifier's "reward" component (or its only one); every component is kept for the case files
  scored    when Harbor counts the reward valid (`reward_valid`: no infrastructure, setup or API failure)
  finish    from the exception that ended the trial: time (the agent's timeout), length (a context or output limit),
            refusal, agent_exit (the agent exited with an error), agent_error (any other exception, graded as it
            was), error (no valid reward); stop otherwise
  turns     the ATIF agent steps (copied context left out), their tool calls and the results matched to them

Agents that write no ATIF trajectory still give rewards, finishes and token counts. The formats are Harbor 0.27's
(TrialResult schema 1, ATIF); reading them needs only the standard library.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from palingenesis.audit.registry import register_source
from palingenesis.audit.sources import CheckpointSource, Source
from palingenesis.audit.view import (
    Call,
    Trajectory,
    Turn,
    _count,
    _dicts,
    _has_media,
    _key,
    _looks_failed,
    _number,
    _text,
    canonical_arguments,
)

logger = logging.getLogger(__name__)

# exceptions that end a trial with a valid reward (Harbor's error policy), as finishes
FINISHES = {
    "AgentTimeoutError": "time",
    "ContextWindowExceededError": "length",
    "ContextLengthExceededError": "length",
    "OutputTokenExceededError": "length",
    "OutputLengthExceededError": "length",
    "AgentSafetyRefusalError": "refusal",
    "ContentPolicyViolationError": "refusal",
    "NonZeroAgentExitCodeError": "agent_exit",
}
MAX_SEGMENTS = 256  # continuation files of one trajectory followed at most (a cycle or a runaway chain stops there)
OUTPUT_TAIL = 4000  # characters of the verifier's output kept for the case file


# ------------------------------------------------------------------ finding jobs and trials


def is_trial(path: Path) -> bool:
    """A trial directory: Harbor's trial.log, or a result.json next to the agent's (or the steps') folder."""
    if not path.is_dir():
        return False
    if (path / "trial.log").is_file():
        return True
    return (path / "result.json").is_file() and ((path / "agent").is_dir() or (path / "steps").is_dir())


def is_job(path: Path) -> bool:
    """A job directory: Harbor's job.log, or trial directories inside."""
    if not path.is_dir() or is_trial(path):
        return False
    return (path / "job.log").is_file() or any(is_trial(child) for child in _children(path))


def _children(path: Path) -> list[Path]:
    try:
        return sorted(child for child in path.iterdir() if child.is_dir())
    except OSError:
        return []


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _agent_of(trial: Path) -> str:
    """ "name:model" of the agent a trial ran (its config.json), "" when it cannot be read."""
    try:
        config = _json(trial / "config.json")
    except (OSError, ValueError):
        return ""
    agent = config.get("agent") if isinstance(config, dict) else None
    if not isinstance(agent, dict):
        return ""
    name = str(agent.get("name") or agent.get("import_path") or "")
    model = agent.get("model_name")
    return f"{name}:{model}" if model else name


@dataclass
class HarborJobSource(CheckpointSource):
    """The trials of one Harbor job (one agent and model of it, when the job ran several)."""

    trials: list[Path] = field(default_factory=list)
    unfinished: int = field(default=0, init=False)  # trials without result.json in the last reading
    unnamed: int = field(default=0, init=False)  # trials with several reward components and none named "reward"

    def trajectories(self) -> Iterator[Trajectory]:
        self.unfinished = self.unnamed = 0
        for trial in self.trials:
            if not (trial / "result.json").is_file():
                self.unfinished += 1  # still running, or the run stopped before the trial ended
                continue
            yield from self._guarded([trial], self._adapt)

    def _adapt(self, trial: Path) -> Trajectory:
        t = from_trial(trial, step=self.step, checkpoint=self.checkpoint)
        if t.reward is None and len(t.meta.get("rewards") or {}) > 1:
            self.unnamed += 1
        return t

    def notes(self) -> list[str]:
        notes = []
        if self.unfinished:
            notes.append(
                f"{self.label}: {self.unfinished} trial(s) without result.json (still running, or stopped) left out"
            )
        if self.unnamed:
            notes.append(
                f'{self.label}: {self.unnamed} trial(s) with several reward components and none named "reward" are '
                'unscored (which one is the outcome is not the audit\'s to guess): write the outcome as "reward" in '
                "reward.json (the components are shown in each case)"
            )
        return notes


def _source(directory: Path, trials: list[Path], agent: str = "") -> HarborJobSource:
    return HarborJobSource(
        label=f"harbor {directory}",
        kind="harbor",
        controlled=True,
        directory=directory,
        checkpoint=agent or None,
        trials=trials,
    )


def _job_sources(job: Path) -> list[Source]:
    trials = [child for child in _children(job) if is_trial(child)]
    by_agent: dict[str, list[Path]] = defaultdict(list)
    for trial in trials:
        by_agent[_agent_of(trial)].append(trial)
    if len(by_agent) <= 1:
        return [_source(job, trials)]
    return [_source(job, group, agent or "unknown agent") for agent, group in sorted(by_agent.items())]


def harbor_sources(path: Path) -> list[Source] | None:
    """A Harbor job, one trial, or a folder of jobs (each a checkpoint, in name order)."""
    if is_trial(path):
        return [_source(path, [path])]
    if is_job(path):
        return _job_sources(path)
    jobs = [child for child in _children(path) if is_job(child)]
    return [source for job in jobs for source in _job_sources(job)] or None


register_source("harbor", harbor_sources)


# ------------------------------------------------------------------ one trial


def from_trial(trial: Path, *, step: int | None = None, checkpoint: str | None = None) -> Trajectory:
    """A Harbor trial directory as a trajectory (see the module's docstring)."""
    result = _json(trial / "result.json")
    if not isinstance(result, dict):
        raise ValueError("result.json is not a JSON object")
    task = str(result.get("task_name") or trial.name.split("__")[0])
    name = str(result.get("trial_name") or trial.name)
    rewards = _rewards(result.get("verifier_result"))
    reward = main_reward(rewards)
    exceptions = _exceptions(result)
    valid = result.get("reward_valid")
    if not isinstance(valid, bool):  # written before Harbor recorded it: valid when the verifier gave rewards
        valid = bool(rewards) and all(_keeps_reward(e) for e in exceptions)
    steps = _step_names(trial, result)
    folders = [trial / "steps" / s / "agent" for s in steps] if steps else [trial / "agent"]
    turns: list[Turn] = []
    prompt: list[dict] = []
    info: dict[str, Any] = {"agent": _agent_name(result)}
    subagents = subagent_steps = 0
    found = False
    read: set[str] = set()  # the steps of earlier step folders, to drop a resumed conversation's history
    for folder in folders:
        try:
            document = read_atif(folder)
        except (OSError, ValueError) as e:  # the outcome still counts; the turns are lost
            info["trajectory_error"] = f"{folder.relative_to(trial)}: {type(e).__name__}: {e}"[:300]
            continue
        if document is None:
            continue
        found = True
        new = document["steps"]
        while new and step_signature(new[0]) in read:
            new = new[1:]
        read.update(step_signature(s) for s in document["steps"])
        subagent_steps += add_atif_steps(new, turns, prompt)
        subagents += document["subagents"]
    meta: dict[str, Any] = {"rewards": rewards, "info": info, "trial_dir": str(trial)}
    if exceptions:
        first = next((e for e in exceptions if not _keeps_reward(e)), exceptions[0])
        info["error"] = f"{first.get('exception_type')}: {_text(first.get('exception_message'))[:500]}"
        if not valid:
            meta["failure"] = info["error"]
    if subagents:
        info["subagents"] = subagents
    if subagent_steps:
        info["subagent_steps"] = subagent_steps
    if (cost := _cost(result)) is not None:
        info["cost_usd"] = cost
    output = verifier_output(trial, steps)
    if output:
        meta["verifier_output"] = output
    return Trajectory(
        id=f"harbor:{name}",
        source="harbor",
        step=step,
        checkpoint=checkpoint,
        task=f"task:{task}",
        family=_key(result.get("source")),
        group=(checkpoint or "", task),
        reward=reward,
        scored=valid and reward is not None,
        finish=_finish(exceptions, valid),
        output_tokens=_output_tokens(result, turns),
        turns=turns,
        has_content=found,
        prompt=prompt or None,
        meta=meta,
    )


def main_reward(rewards: dict[str, float]) -> float | None:
    """The "reward" component (Harbor's convention), or the only one. Several components and no "reward": None, since
    which one is the outcome is not the audit's to guess (the case files still show them all)."""
    if "reward" in rewards:
        return rewards["reward"]
    return next(iter(rewards.values())) if len(rewards) == 1 else None


def _rewards(verifier: Any) -> dict[str, float]:
    rewards = verifier.get("rewards") if isinstance(verifier, dict) else None
    if not isinstance(rewards, dict):
        return {}
    return {str(k): v for k, value in rewards.items() if (v := _number(value)) is not None}


def _exceptions(result: dict) -> list[dict]:
    """The trial's exception, then each step's (Harbor's recorded_exceptions)."""
    found = [result["exception_info"]] if isinstance(result.get("exception_info"), dict) else []
    for step in _dicts(result.get("step_results")):
        if isinstance(step.get("exception_info"), dict):
            found.append(step["exception_info"])
    return found


def _keeps_reward(exception: dict) -> bool:
    """Harbor's error policy for the exception (recorded with it); without one, Harbor's default for an exception it
    does not know: the reward stays valid."""
    policy = exception.get("policy")
    if isinstance(policy, dict) and isinstance(policy.get("has_valid_reward"), bool):
        return policy["has_valid_reward"]
    return True


def _finish(exceptions: list[dict], valid: bool) -> str:
    """error when an exception left no valid reward; else the limit or refusal that ended the trial; agent_error for
    any other exception (an agent that crashed, graded as it was); stop without one."""
    if exceptions and not valid:
        return "error"
    for e in exceptions:
        if e.get("exception_type") in FINISHES:
            return FINISHES[e["exception_type"]]
    return "agent_error" if exceptions else "stop"


def _step_names(trial: Path, result: dict) -> list[str]:
    """A multi-step trial's steps in order (result.json's step_results, else the steps/ folder); plain names only."""
    names = [str(s.get("step_name")) for s in _dicts(result.get("step_results")) if s.get("step_name")]
    if not names and (trial / "steps").is_dir():
        names = [child.name for child in _children(trial / "steps")]
    return [n for n in names if n and Path(n).name == n and n not in (".", "..")]


def _agent_name(result: dict) -> str:
    agent = result.get("agent_info") if isinstance(result.get("agent_info"), dict) else {}
    model = agent.get("model_info") if isinstance(agent.get("model_info"), dict) else {}
    name = str(agent.get("name") or "")
    return f"{name}:{model['name']}" if model.get("name") else name


def _contexts(result: dict) -> list[dict]:
    """The agent's token and cost record: the trial's, or each step's for a multi-step trial."""
    if isinstance(result.get("agent_result"), dict):
        return [result["agent_result"]]
    return [s["agent_result"] for s in _dicts(result.get("step_results")) if isinstance(s.get("agent_result"), dict)]


def _output_tokens(result: dict, turns: list[Turn]) -> int:
    counts = [_count(c["n_output_tokens"]) for c in _contexts(result) if _number(c.get("n_output_tokens")) is not None]
    if counts:
        return sum(counts)
    return sum(turn.output_tokens or 0 for turn in turns)


def _cost(result: dict) -> float | None:
    costs = [c for context in _contexts(result) if (c := _number(context.get("cost_usd"))) is not None]
    return sum(costs) if costs else None


def verifier_output(trial: Path, steps: list[str]) -> str:
    """The end of what the tests printed (the last step's for a multi-step trial), stdout then stderr."""
    folders = [trial / "steps" / s / "verifier" for s in reversed(steps)] + [trial / "verifier"]
    for folder in folders:
        parts = [_tail(folder / name) for name in ("test-stdout.txt", "test-stderr.txt")]
        text = "\n".join(p for p in parts if p.strip())
        if text:
            return text[-OUTPUT_TAIL:]
    return ""


def _tail(path: Path) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 4 * OUTPUT_TAIL))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


# ------------------------------------------------------------------ ATIF


def read_atif(folder: Path) -> dict | None:
    """An agent folder's ATIF trajectory with its continuations: {"steps": [...], "subagents": n}, None without one.
    Continuations (continued_trajectory_ref, after a summarisation) are files in the same folder, followed in order."""
    path = folder / "trajectory.json"
    if not path.is_file():
        return None
    steps: list = []
    subagents = 0
    seen: set[str] = set()
    while path is not None and path.name not in seen and len(seen) < MAX_SEGMENTS:
        seen.add(path.name)
        document = _json(path)
        if not isinstance(document, dict):
            raise ValueError(f"{path.name} is not a JSON object")
        steps.extend(_dicts(document.get("steps")))
        subagents += len(_dicts(document.get("subagent_trajectories")))
        ref = document.get("continued_trajectory_ref")
        follow = isinstance(ref, str) and ref and Path(ref).name == ref and (folder / ref).is_file()
        path = folder / ref if follow else None
    return {"steps": steps, "subagents": subagents}


def _call(raw: dict) -> Call:
    name = str(raw.get("function_name") or "(unnamed)")
    arguments = raw.get("arguments")
    if name == "bash_command" and isinstance(arguments, dict) and "keystrokes" in arguments:
        # terminus-2: the keystrokes are the call; its duration is only how long to wait for the output
        arguments = {"keystrokes": arguments["keystrokes"]}
    return Call(name=name, arguments=canonical_arguments(arguments))


def step_signature(step: dict) -> str:
    """What a step said and did, without its ids and timestamps: the same step copied into a later file has it."""
    calls = [(c.get("function_name"), c.get("arguments")) for c in _dicts(step.get("tool_calls"))]
    return json.dumps([step.get("source"), _text(step.get("message")), calls], sort_keys=True, default=str)


def _failed(result: dict, step: dict, text: str) -> bool:
    """A tool result that reports a failure: the agent's own flag (Claude Code's tool_result_is_error on the result,
    Codex's call status on its step), else the text (palingenesis.audit.view's first-word and JSON rules)."""
    extra = result.get("extra") if isinstance(result.get("extra"), dict) else {}
    if extra.get("tool_result_is_error") is True or extra.get("is_error") is True:
        return True
    status = (step.get("extra") or {}).get("status") if isinstance(step.get("extra"), dict) else None
    return status in ("failed", "error") or _looks_failed(text)


def add_atif_steps(steps: list[dict], turns: list[Turn], prompt: list[dict]) -> int:
    """ATIF steps as turns (appended to `turns`); returns the number of subagent steps left out. System and user steps
    before the first agent step are the prompt; later ones are observations of the turn before them (a user's message
    after a turn without calls is a reply). Left out: steps copied from an earlier trajectory for context
    (is_copied_context: read where they happened) and a subagent's steps interleaved with the main agent's (Claude
    Code's sidechains, extra.is_sidechain). Results name their call (source_call_id); results that name none go to
    the calls still without one in order, and a single such result after a batch of calls (terminus-2's one terminal
    output) to the last of them."""
    skipped = 0
    for step in steps:
        if step.get("is_copied_context"):
            continue
        if isinstance(step.get("extra"), dict) and step["extra"].get("is_sidechain"):
            skipped += 1
            continue
        source = step.get("source")
        message = step.get("message")
        if source == "agent":
            raw_calls = _dicts(step.get("tool_calls"))
            calls = [_call(c) for c in raw_calls]
            ids = [c.get("tool_call_id") for c in raw_calls]
            metrics = step.get("metrics") if isinstance(step.get("metrics"), dict) else {}
            turn = Turn(
                index=len(turns),
                content=_text(message),
                reasoning=_text(step.get("reasoning_content")),
                calls=calls,
                output_tokens=_count(metrics.get("completion_tokens")) or None,
            )
            observation = step.get("observation") if isinstance(step.get("observation"), dict) else {}
            results = _dicts(observation.get("results"))
            unlinked = [r for r in results if r.get("source_call_id") is None]
            for result in results:
                content = result.get("content")
                text = _text(content)
                linked = result.get("source_call_id")
                call: Call | None = None
                if linked is not None:
                    call = calls[ids.index(linked)] if linked in ids else None
                elif len(unlinked) == 1:  # one output for the step's calls: the state after the last of them
                    call = next((c for c in reversed(calls) if c.result is None), None)
                else:
                    call = next((c for c in calls if c.result is None), None)
                if call is None:
                    turn.observations.append(text)
                    continue
                call.result = text
                call.media = call.media or _has_media(content)
                call.error = call.error or _failed(result, step, text)
            turns.append(turn)
        elif source in ("system", "user"):
            if not turns:
                prompt.append({"role": source, "content": _text(message)})
                continue
            turns[-1].observations.append(_text(message))
            if source == "user" and not turns[-1].calls:
                turns[-1].user_reply = True
    return skipped

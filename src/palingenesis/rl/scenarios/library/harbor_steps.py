"""harbor_steps: Harbor tasks run as Harbor runs them, one agent session (one trajectory) per step.

A Harbor multi-step task ([[steps]]) is one trial in one container, and its steps are agent sessions run one after
another (harbor: src/harbor/trial/multi_step.py). By default every step starts a fresh session (the step's
instruction, no memory of the previous steps except what they left in the container); with Harbor's
resume_trajectory the next step continues the previous session. After each session the step's tests run; a step
whose rewards miss its min_reward, or that has no verifier result, ends the trial; the trial's reward is the task's
multi_step_reward_strategy over the executed steps ("mean" per key over the steps with a result, "final" the last
executed step's).

This scenario reproduces that with the RL pipeline's multi-session machinery: an episode is one HarborEnv (one
container, palingenesis.rl.envs.harbor), and each step is a session of the role `agent` acting in it
(runtime.SessionEnv), so each step is a token-exact trajectory of its own. Single-step tasks are one session, so a
task set may mix both.

    data:     {dataset: data/harbor_rows.jsonl}            # `pgs harbor rows`: {"task_dir", "messages"}
    scenario:
      type: harbor_steps
      timeout: 3600                                       # an episode is every step of a task
      args:
        env_args: {step_sessions: fresh, agent_network: no-network}   # HarborEnv's options
        max_turns: 40                                      # per session (a row's own max_turns wins; default
        tool_timeout: 120                                  # env.max_turns / env.tool_timeout of the run)

Sessions (env_args.step_sessions):

  fresh            (Harbor's default) each step's session starts from the row's conversation with its user turn
                   replaced by the step's instruction (under a harness profile: the profile's starting conversation)
  continue         (Harbor's resume_trajectory) each step's session continues the previous one: its prompt is the
                   previous conversation plus the step's instruction as a new user turn. Refused for harness profiles
                   whose harness Harbor cannot resume (terminus-2, mini-swe-agent, swe-agent, openhands-sdk)
  one_trajectory   every step in one conversation (the next instruction is the submit result): one session

Credit. Every session of an episode is paid with the trial reward (component `trial`, weight 1 by default), and
compared with the sessions of the same step in the row's other episodes (its comparison group: the slot is the step).
Its own step's reward is logged as component `step` (weight 0 by default). The reasons:

  - the trial reward is what Harbor reports and what the task measures; with "final" the earlier steps' rewards do
    not count at all, so paying a session its own step reward would optimise something the task does not;
  - a step's work changes what later steps start from (files, services, a gate at min_reward): the trial reward
    credits a session for setting up the steps after it, its own step reward does not;
  - the baseline of step k is taken over the sessions of step k (the row's episodes that reached it), so what all of
    them share cancels; the price is variance from earlier steps' outcomes, which a step-k session did not choose.

`weights: {agent: {trial: 0, step: 1}}` pays each session its own step's reward instead (denser and myopic). Sessions
of an episode whose trial reward is not valid (a step's verifier gave no reward, a step's setup failed) are logged
and left out of the loss, as are those of an episode that failed (scenario.timeout, an engine error). The episode's
outcome (retire / retry, outcome/pass@k) is the trial reward, counted once per episode.

Scripted partners (`pgs scenario check`, needs Docker): "oracle" runs each step's solution (solution/solve.sh of the
step, else the task's) through a tool only partners have; "idle" does nothing.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from palingenesis.rl.scenarios.base import Scenario
from palingenesis.rl.scenarios.runtime import Episode, ScenarioError, SessionEnv

logger = logging.getLogger(__name__)
MODES = ("fresh", "continue", "one_trajectory")


class HarborSteps(Scenario):
    name = "harbor_steps"
    roles = ("agent",)
    outcome = "agent"
    weights = {"agent": {"trial": 1.0, "step": 0.0}}
    episodic_outcome = True
    check_rows = 5  # every episode is a container
    fields = {
        "task_dir": "the Harbor task directory (what HarborEnv.reset takes)",
        "messages": "the conversation of a fresh session: [system,] the task's (first step's) instruction "
        "(`pgs harbor rows` writes it)",
        "max_turns": "optional: the turn limit of each session of this row",
        "max_completion_tokens": "optional: the sampled-token budget of each session of this row",
    }

    def __init__(
        self,
        weights=None,
        env: str = "palingenesis.rl.envs.harbor:HarborEnv",
        env_args: dict | None = None,
        max_turns: int | None = None,
        tool_timeout: float | None = None,
        max_concurrent: int = 8,
        prompt_field: str = "",
    ):
        super().__init__(weights)
        self.env, self.env_args = env, dict(env_args or {})
        self.mode = self.env_args.get("step_sessions", "fresh")
        if self.mode not in MODES:
            raise ValueError(f"harbor_steps: env_args.step_sessions must be one of {', '.join(MODES)}")
        if (max_turns is not None and max_turns < 1) or (tool_timeout is not None and not tool_timeout > 0):
            raise ValueError("harbor_steps: max_turns and tool_timeout must be > 0")
        if max_concurrent < 1:
            raise ValueError("harbor_steps: max_concurrent must be >= 1")
        # None: the run's env.max_turns / env.tool_timeout once bound (16 turns, 120 s without a run)
        self.max_turns, self.tool_timeout, self.max_concurrent = max_turns or 16, tool_timeout or 120.0, max_concurrent
        self._given = {"max_turns": max_turns is not None, "tool_timeout": tool_timeout is not None}
        self.prompt_field = prompt_field
        self._factory: Any = None
        self._environment()  # the arguments are checked now (a profile name, an option), not in the first episode
        self._slots: dict[Any, asyncio.Semaphore] = {}
        self._closing: set = set()

    @classmethod
    def generate(cls, n: int, seed: int = 0, **params) -> list[dict]:
        raise NotImplementedError(
            "harbor_steps runs Harbor task directories: its rows are `pgs harbor rows` output (task_dir + messages)."
        )

    def bind(self, rewards: list, sandbox: Any = None, config: Any = None) -> None:
        if config is not None:
            self.prompt_field = self.prompt_field or config.data.prompt_field
            if not self._given["max_turns"]:
                self.max_turns = config.env.max_turns
            if not self._given["tool_timeout"]:
                self.tool_timeout = float(config.env.tool_timeout)

    # ------------------------------------------------------------------ rows

    def conversation(self, row: dict) -> list[dict]:
        from palingenesis.rl.data import prompt_messages

        where = f"harbor_steps: row {str(row.get('task_dir', row.get('id', '')))[-60:]!r}"
        if not row.get("task_dir"):
            raise ScenarioError(f"{where}: no 'task_dir' (the Harbor task directory). Columns: {sorted(row)}.")
        try:
            messages = prompt_messages(row, self.prompt_field)
        except (KeyError, ValueError, TypeError) as error:
            raise ScenarioError(f"{where}: no prompt ({error}). Write the rows with `pgs harbor rows`.") from None
        if messages[-1].get("role") != "user":
            raise ScenarioError(f"{where}: the prompt must end with a user message (the task's instruction).")
        return messages

    def check_row(self, row: dict) -> list[str]:
        try:
            self.conversation(row)
        except ScenarioError as error:
            return [str(error)]
        return []

    # ------------------------------------------------------------------ partners

    def partners(self):
        async def oracle(messages, tools):
            if "harbor_oracle" in tools:
                await tools["harbor_oracle"]()
            return "Done."

        return {"agent": {"oracle": oracle, "idle": lambda messages: "Done."}}

    # ------------------------------------------------------------------ the environment

    def _environment(self) -> Any:
        if self._factory is None:
            from palingenesis.rl.rewards import load_object

            self._factory = load_object(self.env)
        env = self._factory(**self.env_args)
        env.step_driver = self.mode != "one_trajectory"
        return env

    def _slot(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if loop not in self._slots:
            self._slots = {loop: asyncio.Semaphore(self.max_concurrent)}
        return self._slots[loop]

    @staticmethod
    async def _shutdown(env: Any, pending: list, slot_lock: asyncio.Semaphore) -> None:
        from palingenesis.rl.env import call_sync_or_async

        try:
            if pending:  # a reset or a verification still running in its thread: the container closes after it
                await asyncio.gather(*pending, return_exceptions=True)
            closer = getattr(env, "aclose", None) or getattr(env, "close", None)
            if closer is not None:
                await call_sync_or_async(closer)
        except Exception:  # noqa: BLE001
            logger.exception("harbor_steps: closing the environment failed")
        finally:
            slot_lock.release()

    # ------------------------------------------------------------------ episode

    async def run(self, episode: Episode, row: dict) -> None:
        from palingenesis.rl.data import row_limit
        from palingenesis.rl.env import call_sync_or_async

        base = self.conversation(row)
        slot_lock = self._slot()
        await slot_lock.acquire()
        env, pending = None, []

        async def blocking(fn, *args, **kwargs):
            # shielded: an episode cancelled during a container operation lets it finish before the close
            future = asyncio.ensure_future(call_sync_or_async(fn, *args, **kwargs))
            pending.append(future)
            return await asyncio.shield(future)

        limits: dict[str, int] = {"max_turns": row_limit(row, "max_turns") or self.max_turns}
        if row_limit(row, "max_completion_tokens"):
            limits["max_completion_tokens"] = row_limit(row, "max_completion_tokens")
        records: list[tuple[Any, dict | None]] = []
        steps = 0
        try:
            env = self._environment()
            env.episode_group = episode.group  # a harness profile per GRPO group, as in single-agent RL
            opening = await blocking(env.reset, **row)
            if isinstance(opening, list):
                messages = [dict(m) for m in opening]
            else:
                messages = [dict(m) for m in base]
                if isinstance(opening, str) and opening:
                    messages[-1]["content"] = f"{messages[-1]['content']}\n\n{opening}"
            steps = env.step_count
            oracle = {"harbor_oracle": self._oracle_tool(env, blocking)}
            index = 0
            while True:
                slot = env.task.spec.steps[index].name if steps and self.mode != "one_trajectory" else ""
                tools = SessionEnv(env, oracle, self.tool_timeout)
                session = await episode.run("agent", messages, tools=tools, slot=slot, **limits)
                if self.mode == "one_trajectory":  # the environment ran every step itself
                    trial = await blocking(env.get_reward, session.messages)
                    records.append((session, None))
                    episode.shared["trial"] = trial
                    break
                result, stop = await blocking(env.finish_step, session.messages)
                records.append((session, result))
                if stop or not await blocking(env.next_step):
                    break
                index += 1
                previous = base if self.mode == "fresh" else session.messages
                messages = await blocking(env.begin_session, previous, self.mode == "fresh")
            if self.mode != "one_trajectory":
                episode.shared["trial"] = env.reward_components(await blocking(env.trial_rewards))
        finally:
            shutdown = asyncio.ensure_future(self._shutdown(env, pending, slot_lock))
            self._closing.add(shutdown)
            shutdown.add_done_callback(self._closing.discard)
            cancelled = None
            while not shutdown.done():
                try:
                    await asyncio.shield(shutdown)
                except asyncio.CancelledError as stop:
                    cancelled = stop
            if cancelled is not None:
                raise cancelled
        self._score(episode, records, env, steps)

    def _oracle_tool(self, env: Any, blocking):
        async def harbor_oracle() -> str:
            rt = env.rt
            r = await blocking(rt.run_oracle, rt.step if env.step_count else None)
            return f"[exit code {r.exit_code}]"

        return harbor_oracle

    def _score(self, episode: Episode, records: list, env: Any, steps: int) -> None:
        trial = dict(episode.shared.get("trial") or {})
        valid = bool(trial) and not trial.get("metric/verifier_failed") and not trial.get("metric/setup_failed")
        main = trial.get("reward") if valid else None
        episode.shared["outcome"] = main
        key = getattr(env, "reward_key", "reward")
        n = max(1, steps)  # (the environment is closed by now)
        for position, (session, result) in enumerate(records):
            session.reward("trial", main)
            own = None
            if result is not None:
                own = result.get(key, next(iter(result.values()), None))
            session.reward("step", None if own is None else float(own))
            session.reward("metric/step", position + 1)
            session.reward("metric/steps", n)
            session.reward("metric/trial_valid", float(valid))
            for name, value in trial.items():
                if name != "reward" and isinstance(value, (int, float)):
                    session.reward(name if name.startswith("metric/") else f"metric/{name}", value)

    def episode_outcome(self, episode: Episode) -> float | None:
        return episode.shared.get("outcome")

    def reward(self, role: str, components: dict[str, float | None]) -> float | None:
        """The weighted sum of the components that carry weight; None when one of them is None (a trial without a
        valid reward, a step without a result): the session cannot be judged and stays out of the loss."""
        weights = self.weights.get(role, {})
        total = 0.0
        for name, weight in weights.items():
            if not weight:
                continue
            value = components.get(name)
            if value is None:
                return None
            total += weight * value
        return total

"""Environment episodes outside training (evaluation, difficulty calibration, teacher traces) through the RL
pipeline's own rollout loop: the same prompt encoding, tool-call parsing, text protocols, harness profiles, stop
rules, truncation and environment rewards as an RL run, so an evaluation scores what training would see.

    from palingenesis.rl.episodes import run_episodes
    groups = run_episodes(engine, tok, rows, HarborEnv, {"profiles": {"opencode": 1, "pi": 1}}, k=4,
                          temperature=Sampling(0.7, 0.8, 20), chat_template_kwargs={"enable_thinking": False})
    # groups[i]: the k trajectories of rows[i] (t.reward, t.rewards, t.messages, t.finish, t.info)

max_completion_tokens: the generated tokens of a whole episode (all turns); default max_new_tokens x max_turns (the
context, max_model_len, still bounds it). engine: a rollout engine (palingenesis.opd.rollout: VLLMColocateRollout for vLLM in-process;
palingenesis.opd.sglang_rollout: SGLangRollout for SGLang in-process, SGLangServerRollout for an SGLang server; or
anything with generate(prompts, max_new_tokens, temperature)); temperature: a float or an opd.rollout.Sampling (top_p / top_k;
streaming engines only). A group's k samples share the environment's per-group choices (a harness profile).
Images: attach the policy's image processor to the tokenizer first (palingenesis.multimodal.attach(tokenizer,
VisionProcessor.from_pretrained(model, tokenizer))) and use an engine that takes images (HFRollout(..., vision=...),
VLLMColocateRollout); prompts may then carry image parts and tools may return rl.env.ToolOutput.
stop_resample: a turn that would end the episode without a tool call is sampled again up to this many times, and the
first sample that calls a tool is kept (rollout.stop_resample; the discarded samples are in t.info["stop_resamples"]).
replay_messages (a row key): the assistant turns and tool results of an earlier episode of the same task and harness
profile, after the prompt's user turn (OpenAI format, or its JSON string). Their calls run again in the environment,
in order, and the messages join the prompt (not sampled, not trained); sampling resumes after them and max_turns counts
the sampled turns only. t.info["replay"]: {messages, calls, mismatches, first_mismatch: {call, expected, got} or None},
a result compared with the recorded one as an observation is shown (sanitized, truncated), trailing whitespace aside.
A call that fails where the recording did not, or an environment that ends the episode during the replay, gives
finish "error" with no turn sampled. Not for text-protocol profiles or environments; refused in training.
scenario: a palingenesis.rl.scenarios Scenario to run instead of `env` (each row is k episodes of it); each group is
then a list of EpisodeResult: e.reward is the scenario's episode outcome (harbor_steps: Harbor's trial reward of a
multi-step task), e.sessions its trajectories. episode_timeout bounds one episode (seconds).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class EpisodeResult:
    """One episode of a scenario, for evaluation (run_episodes with a scenario): its outcome as the reward and its
    sessions' trajectories. The attributes the catalogue's summaries read are those of a Trajectory."""

    reward: float
    scored: bool
    finish: str
    sessions: list = field(default_factory=list)
    rewards: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    @property
    def tool_calls(self) -> int:
        return sum(t.tool_calls for t in self.sessions)

    @property
    def tool_errors(self) -> int:
        return sum(t.tool_errors for t in self.sessions)

    @property
    def sampled_tokens(self) -> int:
        return sum(t.sampled_tokens for t in self.sessions)

    @property
    def turns(self) -> int:
        return sum(t.turns for t in self.sessions)

    @property
    def messages(self) -> list[dict]:
        return self.sessions[-1].messages if self.sessions else []


def _episodes(group) -> list[EpisodeResult]:
    """A scenario's row group (credit.RowGroup) as one EpisodeResult per episode: the scenario's episode outcome as
    the reward (unscored when it has none), the last session's finish (or "error" for a failed episode)."""
    out = []
    for entry in group.episodes:
        sessions = [t for t in group if t.episode == entry["episode"]]
        outcome = entry["outcome"]
        finish = "error" if entry["failure"] else (sessions[-1].finish if sessions else "error")
        rewards = dict(sessions[-1].rewards) if sessions else {}
        info = {"sessions": len(sessions), **({"episode_error": entry["failure"]} if entry["failure"] else {})}
        out.append(EpisodeResult(float(outcome or 0.0), outcome is not None, finish, sessions, rewards, info))
    return out


def run_episodes(
    engine,
    tokenizer,
    rows: list[dict],
    env: Callable[..., Any],
    env_args: dict | None = None,
    *,
    k: int = 1,
    temperature=1.0,
    chat_template_kwargs: dict | None = None,
    model: str | None = None,
    max_turns: int = 16,
    max_new_tokens: int = 1024,
    max_completion_tokens: int | None = None,
    max_model_len: int = 16384,
    max_concurrent: int = 0,
    tool_timeout: float = 600.0,
    max_tool_output_tokens: int = 1536,
    tool_parser: str = "auto",
    stop_resample: int = 0,
    scenario: Any = None,
    episode_timeout: float = 86400.0,
    on_group: Callable[[list[Any]], None] | None = None,
) -> list[list[Any]]:
    import torch

    from palingenesis.opd.orchestrator import PublishedWeights
    from palingenesis.opd.teachers import end_of_turn_id
    from palingenesis.opd.trainer import student_stop_ids
    from palingenesis.rl.chat import ChatFormat
    from palingenesis.rl.config import RLConfig
    from palingenesis.rl.data import PromptSampler, check_row_limits
    from palingenesis.rl.env import EnvPool
    from palingenesis.rl.pipeline import RLPipeline

    if max_completion_tokens is None:  # the whole episode's generated tokens; the pipeline's 0 means one turn's
        max_completion_tokens = max_new_tokens * max_turns  # worth, which cuts multi-turn episodes short
    check_row_limits(rows, "run_episodes rows", max_completion_tokens)  # a row's own max_turns / budgets
    kwargs = dict(chat_template_kwargs or {})
    eot = end_of_turn_id(tokenizer, kwargs)
    stop_ids = student_stop_ids(tokenizer, model, [], kwargs) if model else (eot,)
    config = RLConfig()
    for key, value in {
        "model.policy": model or "episodes",
        "model.chat_template_kwargs": kwargs,
        "env.max_turns": max_turns,
        "env.tool_timeout": tool_timeout,
        "env.max_tool_output_tokens": max_tool_output_tokens,
        "env.tool_parser": tool_parser,
        "rollout.max_new_tokens": max_new_tokens,
        "rollout.max_completion_tokens": max_completion_tokens,
        "rollout.max_model_len": max_model_len,
        "rollout.stop_resample": stop_resample,
    }.items():
        config.set(key, value)
    try:
        from palingenesis.rl.trainer import _think_tags

        chat = ChatFormat(tokenizer, eot, kwargs, _think_tags(tokenizer, kwargs))
    except Exception:  # noqa: BLE001 — a template without think tags
        chat = ChatFormat(tokenizer, eot, kwargs)
    args = (tokenizer, chat, engine, PublishedWeights(torch.nn.Linear(1, 1)), config, PromptSampler(rows), [])
    if scenario is not None:  # episodes of several sessions (harbor_steps: a trajectory per step of a Harbor task)
        from palingenesis.rl.scenarios.pipeline import ScenarioPipeline, resolve_roles

        config.set("scenario.timeout", episode_timeout)
        scenario.bind([], None, config)
        bad = [problem for row in rows for problem in scenario.check_row(row)]
        if bad:
            raise ValueError(f"run_episodes: {len(bad)} rows do not fit scenario {scenario.name}: {bad[0]}")
        scenario.prepare(rows)
        pipeline = ScenarioPipeline(*args, None, None, stop_ids, scenario=scenario, roles=resolve_roles(config, scenario))
        try:
            return [_episodes(group) for group in pipeline._await(pipeline._eval(rows, temperature, k, on_group))]
        finally:
            pipeline.close()
    pipeline = RLPipeline(*args, EnvPool(env, env_args or {}, max_concurrent), None, stop_ids)
    try:
        return pipeline._await(pipeline._eval(rows, temperature, k, on_group))
    finally:
        pipeline.close()

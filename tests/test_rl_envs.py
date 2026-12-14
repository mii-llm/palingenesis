"""RL data formats and environment standards: Nemotron-RL (NeMo Gym) and UltraData rows,
Responses <-> chat conversion, the NeMo Gym adapter (against a local server), dynamic tools,
environment-ended episodes, and the OpenEnv adapter (when openenv is installed)."""

import asyncio
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, "src")

from palingenesis.rl.formats import convert, responses_to_chat  # noqa: E402

ROWS = Path(__file__).parent / "fixtures" / "rl_rows"


def load(name):
    return [json.loads(line) for line in (ROWS / name).read_text().splitlines()]


def test_nemotron_rows_convert_render_and_score():
    from transformers import AutoTokenizer

    from palingenesis.rl.chat import encode_prompt
    from palingenesis.rl.env import row_tools
    from palingenesis.rl.rewards import boxed_choice_reward

    workplace = convert(load("nemotron_workplace.jsonl"))
    row = workplace[0]
    assert [m["role"] for m in row["messages"]] == ["system", "user"]
    tools = row_tools(row, "tools")
    assert len(tools) == 27 and all(t["type"] == "function" and "name" in t["function"] for t in tools)
    assert "responses_create_params" in row and row["ground_truth"]  # the verifier's fields stay
    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    except Exception as e:  # noqa: BLE001 — offline
        pytest.skip(f"tokenizer unavailable: {e}")
    text = tok.decode(encode_prompt(tok, row["messages"], tools, {"enable_thinking": False}))
    assert "company_directory_find_email_address" in text and row["messages"][1]["content"][:40] in text

    mcqa = convert(load("nemotron_mcqa.jsonl"))[0]
    assert [m["role"] for m in mcqa["messages"]] == ["system", "user"]
    assert {t["function"]["name"] for t in row_tools(mcqa, "tools")} == {"search", "browse"}
    answer = mcqa["expected_answer"]
    assert boxed_choice_reward(f"I checked. \\boxed{{{answer}}}. Done", field="expected_answer", **mcqa) == 1.0
    wrong = "A" if answer != "A" else "B"
    assert boxed_choice_reward(f"The answer is {answer} ... \\boxed{{{wrong}}}", field="expected_answer", **mcqa) == 0.0


def test_ultradata_rows_work_as_is():
    from palingenesis.rl.data import prompt_messages
    from palingenesis.rl.rewards import math_reward

    row = convert(load("ultradata_math.jsonl"))[0]  # plain rows: no conversion
    assert prompt_messages(row, "query")[0]["content"] == row["query"]
    assert math_reward(f"so \\boxed{{{row['ground_truth']}}}", field="ground_truth", **row) == 1.0


def test_responses_items_round_trip():
    from palingenesis.rl.envs.nemo_gym import chat_to_responses

    items = [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "think"}]},
        {"type": "function_call", "call_id": "c1", "name": "f", "arguments": '{"x": 1}'},
        {"type": "function_call", "call_id": "c2", "name": "g", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": "one"},
        {"type": "function_call_output", "call_id": "c2", "output": "two"},
    ]
    chat = responses_to_chat(items)
    assert [m["role"] for m in chat] == ["user", "assistant", "tool", "tool"]
    assert chat[1]["reasoning_content"] == "think" and [c["function"]["name"] for c in chat[1]["tool_calls"]] == [
        "f",
        "g",
    ]
    back = chat_to_responses(chat[1:])
    assert [i["type"] for i in back] == [
        "reasoning",
        "function_call",
        "function_call",
        "function_call_output",
        "function_call_output",
    ]
    assert json.loads(back[1]["arguments"]) == {"x": 1}


class _NemoGymServer(BaseHTTPRequestHandler):
    sessions: dict = {}

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        cookie = self.headers.get("Cookie", "")
        if self.path == "/seed_session":
            sid = str(len(self.sessions))
            self.sessions[sid] = body
            return self._reply({}, {"Set-Cookie": f"session={sid}"})
        session = self.sessions[cookie.split("=")[1]]
        if self.path == "/echo":
            return self._reply(f"{session['word']}:{body['text']}")
        if self.path == "/verify":
            calls = [i for i in body["response"]["output"] if i["type"] == "function_call"]
            return self._reply({"reward": float(any(c["name"] == "echo" for c in calls)), "mask_sample": False})

    def _reply(self, payload, headers=None):
        data = (payload if isinstance(payload, str) else json.dumps(payload)).encode()
        self.send_response(200)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def test_nemo_gym_adapter_against_a_server():
    from palingenesis.rl.env import EnvPool, run_tool
    from palingenesis.rl.envs.nemo_gym import NemoGymAdapter

    server = ThreadingHTTPServer(("127.0.0.1", 0), _NemoGymServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    tools = [
        {
            "type": "function",
            "name": "echo",
            "parameters": {"type": "object", "properties": {"text": {"type": "string"}}},
        }
    ]
    row = {"word": "w", "messages": [{"role": "user", "content": "say"}], "tools": tools}

    async def episode():
        pool = EnvPool(NemoGymAdapter, {"base_url": f"http://127.0.0.1:{server.server_port}"}, max_concurrent=2)
        env = await pool.acquire()
        await env.reset(**row)
        assert [s["function"]["name"] for s in await pool.episode_schemas(env)] == ["echo"]
        output, failed = await run_tool(env, "echo", {"text": "hi"}, 10)
        transcript = row["messages"] + [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c", "function": {"name": "echo", "arguments": {"text": "hi"}}}],
            },
            {"role": "tool", "tool_call_id": "c", "content": output},
        ]
        return output, failed, await env.get_reward(transcript)

    try:
        assert asyncio.run(episode()) == ("w:hi", False, 1.0)
    finally:
        server.shutdown()


class Submission:
    """A dynamic-tool environment (tool_schemas / call_tool) that ends its episode on submit."""

    def reset(self, **row):
        self.done, self.answer = False, None

    def tool_schemas(self):
        return [
            {
                "type": "function",
                "name": "submit",
                "parameters": {"type": "object", "properties": {"answer": {"type": "string"}}},
            }
        ]

    def call_tool(self, name, arguments):
        self.answer, self.done = arguments["answer"], True
        return "submitted"

    def get_reward(self):
        return float(self.answer == "5")


def test_dynamic_tools_and_environment_ended_episode():
    import torch

    from palingenesis.opd.orchestrator import PublishedWeights
    from palingenesis.opd.teachers import end_of_turn_id
    from palingenesis.rl.chat import ChatFormat
    from palingenesis.rl.config import RLConfig
    from palingenesis.rl.data import PromptSampler
    from palingenesis.rl.env import EnvPool
    from palingenesis.rl.pipeline import RLPipeline
    from tests.test_rl import ScriptedEngine, tokenizer

    tok = tokenizer("Qwen/Qwen3-0.6B")
    kwargs = {"enable_thinking": False}
    eot = end_of_turn_id(tok, kwargs)
    engine = ScriptedEngine(
        tok, eot, ['<tool_call>\n{"name": "submit", "arguments": {"answer": "5"}}\n</tool_call>', "never"]
    )
    config = RLConfig()
    for key, value in {
        "model.policy": "x",
        "model.chat_template_kwargs": kwargs,
        "env.max_turns": 4,
        "rollout.max_new_tokens": 64,
        "rollout.max_model_len": 4096,
    }.items():
        config.set(key, value)
    rows = [{"prompt": "What is 2 + 3? Submit it."}]
    pipeline = RLPipeline(
        tok,
        ChatFormat(tok, eot, kwargs),
        engine,
        PublishedWeights(torch.nn.Linear(1, 1)),
        config,
        PromptSampler(rows),
        [],
        EnvPool(Submission),
        None,
        (eot,),
    )
    try:
        (group,) = pipeline._await(pipeline._eval(rows, 1.0))
    finally:
        pipeline.close()
    t = group[0]
    assert t.finish == "env_done" and t.turns == 1 and t.rewards == {"env": 1.0} and t.reward == 1.0
    assert "submit" in tok.decode(t.prompt_ids)  # the dynamic schema reached the prompt


class _Endless(Submission):
    """Never ends its episode: every submit is answered and the episode goes on."""

    def call_tool(self, name, arguments):
        self.answer = arguments["answer"]
        return "noted"


def test_row_max_turns_overrides_the_env_limit():
    import torch

    from palingenesis.opd.orchestrator import PublishedWeights
    from palingenesis.opd.teachers import end_of_turn_id
    from palingenesis.rl.chat import ChatFormat
    from palingenesis.rl.config import RLConfig
    from palingenesis.rl.data import PromptSampler
    from palingenesis.rl.env import EnvPool
    from palingenesis.rl.pipeline import RLPipeline
    from tests.test_rl import ScriptedEngine, tokenizer

    tok = tokenizer("Qwen/Qwen3-0.6B")
    kwargs = {"enable_thinking": False}
    eot = end_of_turn_id(tok, kwargs)
    engine = ScriptedEngine(tok, eot, ['<tool_call>\n{"name": "submit", "arguments": {"answer": "5"}}\n</tool_call>'])
    config = RLConfig()
    for key, value in {
        "model.policy": "x",
        "model.chat_template_kwargs": kwargs,
        "env.max_turns": 4,
        "rollout.max_new_tokens": 64,
        "rollout.max_model_len": 4096,
    }.items():
        config.set(key, value)
    rows = [{"prompt": "Submit 5.", "max_turns": 2}, {"prompt": "Submit 5 again."}]
    pipeline = RLPipeline(
        tok,
        ChatFormat(tok, eot, kwargs),
        engine,
        PublishedWeights(torch.nn.Linear(1, 1)),
        config,
        PromptSampler(rows),
        [],
        EnvPool(_Endless),
        None,
        (eot,),
    )
    try:
        groups = pipeline._await(pipeline._eval(rows, 1.0))
    finally:
        pipeline.close()
    turns = {g[0].row["prompt"]: (g[0].turns, g[0].finish) for g in groups}
    assert turns == {"Submit 5.": (2, "turns"), "Submit 5 again.": (4, "turns")}


def _submit_pipeline(env, rows, sampler, settings=None):
    import torch

    from palingenesis.opd.orchestrator import PublishedWeights
    from palingenesis.opd.teachers import end_of_turn_id
    from palingenesis.rl.chat import ChatFormat
    from palingenesis.rl.config import RLConfig
    from palingenesis.rl.env import EnvPool
    from palingenesis.rl.pipeline import RLPipeline
    from tests.test_rl import ScriptedEngine, tokenizer

    tok = tokenizer("Qwen/Qwen3-0.6B")
    kwargs = {"enable_thinking": False}
    eot = end_of_turn_id(tok, kwargs)
    engine = ScriptedEngine(tok, eot, ['<tool_call>\n{"name": "submit", "arguments": {"answer": "5"}}\n</tool_call>'])
    config = RLConfig()
    for key, value in {
        "model.policy": "x",
        "model.chat_template_kwargs": kwargs,
        "env.max_turns": 4,
        "rollout.max_new_tokens": 64,
        "rollout.max_model_len": 4096,
        **(settings or {}),
    }.items():
        config.set(key, value)
    return RLPipeline(
        tok,
        ChatFormat(tok, eot, kwargs),
        engine,
        PublishedWeights(torch.nn.Linear(1, 1)),
        config,
        sampler,
        [],
        EnvPool(env),
        None,
        (eot,),
    )


def test_row_max_turns_raises_the_limit_and_bad_values_fail_clearly(caplog):
    from palingenesis.rl.data import PromptSampler, check_row_limits

    rows = [{"prompt": "Submit 5.", "max_turns": 6}, {"prompt": "Submit 5 badly.", "max_turns": "abc"}]
    pipeline = _submit_pipeline(_Endless, rows, PromptSampler(rows), {"rollout.max_completion_tokens": 1024})
    try:
        good, bad = pipeline._await(pipeline._eval(rows, 1.0))
    finally:
        pipeline.close()
    assert (good[0].turns, good[0].finish) == (6, "turns")  # above env.max_turns 4
    assert bad[0].finish == "error" and "max_turns must be a positive integer" in bad[0].info["error"]

    check_row_limits([{"max_turns": 3}, {"max_turns": float("nan")}, {"max_turns": 4.0}, {}], "ok.jsonl", 6144)
    for value in (0, -2, "abc", "3", 2.5, True):
        with pytest.raises(ValueError, match=r"tasks\.jsonl, row 1 .*max_turns must be a positive integer"):
            check_row_limits([{"max_turns": 2}, {"max_turns": value}], "tasks.jsonl", 6144)
    with pytest.raises(ValueError, match="max_completion_tokens"):
        check_row_limits([{"max_completion_tokens": 0}], "tasks.jsonl")
    caplog.clear()
    with caplog.at_level("WARNING"):  # 30 turns cannot each get 256 of 6144 tokens: one warning for both rows
        check_row_limits(
            [{"max_turns": 30}, {"max_turns": 40}, {"max_turns": 30, "max_completion_tokens": 30000}], "swe", 6144
        )
    warnings = [r for r in caplog.records if "max_turns" in r.getMessage()]
    assert len(warnings) == 1 and "2 row(s)" in warnings[0].getMessage()


def _centre(trajectories, row):
    """group_shaping: zero-mean rewards (a correct group ends at 0 everywhere)."""
    mean = sum(t.reward for t in trajectories) / len(trajectories)
    for t in trajectories:
        t.reward -= mean


class _BrokenVerifier(Submission):
    def get_reward(self):
        return {"reward": 0.0, "metric/verifier_failed": 1.0}


class _Recorder:
    """Wraps a PromptSampler and records every observe() call."""

    def __init__(self, sampler):
        self.sampler, self.seen = sampler, []

    def observe(self, index, mean_reward, solved=None, version=None):
        self.seen.append((index, mean_reward, solved, version))
        self.sampler.observe(index, mean_reward, solved, version)

    def __getattr__(self, name):
        return getattr(self.sampler, name)


def test_queue_judges_the_raw_outcome_skips_broken_verifiers_and_tags_revisits():
    from palingenesis.rl.data import PromptSampler

    rows = [{"prompt": "Submit 5."}, {"prompt": "Submit 5 again."}]
    sampler = _Recorder(PromptSampler(rows, seed=0, revisit_after_steps=1))
    sampler.sampler.observe(0, 0.0, 0.0, 0)  # row 0 failed at version 0: due at version 1
    settings = {"rollout.group_size": 2, "rollout.max_refill": 1.0, "loss.group_shaping": "tests.test_rl_envs:_centre"}
    pipeline = _submit_pipeline(Submission, rows, sampler, settings)
    pipeline.weights.version = 1
    try:
        groups, stats = pipeline._await(pipeline._collect(1, 1.0))
    finally:
        pipeline.close()
    assert not groups  # every group zero-variance after shaping
    assert sampler.seen and all(solved == 1.0 and version == 1 for _, _, solved, version in sampler.seen)
    assert sampler.served_revisits == 1 and stats["sampler/revisit_share_drawn"] == 1 / stats["groups/launched"]
    # the revisit group is tagged and logged apart (pass@1 is on the shaped rewards, as outcome/pass@1)
    assert stats["outcome/pass@1_revisit"] == 0.0 and "outcome/pass@1_fresh" in stats
    assert stats["groups/verifier_failed"] == 0 and stats["sampler/rows_solved_after_fail"] == 1.0

    broken = _Recorder(PromptSampler(rows, seed=0, revisit_after_steps=1))
    pipeline = _submit_pipeline(_BrokenVerifier, rows, broken, {"rollout.group_size": 2})
    try:
        _, stats = pipeline._await(pipeline._collect(1, 1.0))
    finally:
        pipeline.close()
    assert broken.seen and all(solved is None for _, _, solved, _ in broken.seen)  # not judged: nothing queued
    assert not broken.pending and not broken.attempts and stats["groups/verifier_failed"] == len(broken.seen)


def test_trajectory_records_the_raw_reward_before_shaping_and_the_overlong_penalty():
    from palingenesis.rl.data import PromptSampler

    rows = [{"prompt": "Submit 5."}]
    sampler = _Recorder(PromptSampler(rows))
    settings = {"rollout.group_size": 2, "loss.overlong_buffer": 63, "loss.overlong_penalty": 4.0}
    pipeline = _submit_pipeline(Submission, rows, sampler, settings)  # budget 64: every rollout is in the buffer
    try:
        group = pipeline._await(pipeline._group(0, rows[0], 1.0, 2, True))
    finally:
        pipeline.close()
    assert all(t.info["raw_reward"] == 1.0 and t.reward < 0.5 for t in group)
    assert sampler.seen == [(0, group[0].reward, 1.0, 0)]  # a success for the queue, not a failure


class _Tracked(Submission):
    """Records when each instance is scored and closed relative to the others."""

    events: list = []
    made = 0

    def __init__(self):
        _Tracked.made += 1
        self.slow = _Tracked.made % 3 != 1  # two of every three instances take a while to score

    def get_reward(self):
        import time

        if self.slow:
            time.sleep(0.4)
        _Tracked.events.append(("reward", id(self)))
        return super().get_reward()

    def close(self):
        _Tracked.events.append(("close", id(self)))


def test_environments_are_scored_and_released_when_their_episode_ends():
    """A finished episode's environment is scored and released right away (not held until the slowest sibling of its
    group ends); with a reward that asks for the live env, release waits for the group as before."""
    import torch

    from palingenesis.opd.orchestrator import PublishedWeights
    from palingenesis.opd.teachers import end_of_turn_id
    from palingenesis.rl.chat import ChatFormat
    from palingenesis.rl.config import RLConfig
    from palingenesis.rl.data import PromptSampler
    from palingenesis.rl.env import EnvPool
    from palingenesis.rl.pipeline import RLPipeline
    from palingenesis.rl.rewards import Reward
    from tests.test_rl import ScriptedEngine, tokenizer

    tok = tokenizer("Qwen/Qwen3-0.6B")
    kwargs = {"enable_thinking": False}
    eot = end_of_turn_id(tok, kwargs)
    call = '<tool_call>\n{"name": "submit", "arguments": {"answer": "5"}}\n</tool_call>'
    config = RLConfig()
    for key, value in {
        "model.policy": "x",
        "model.chat_template_kwargs": kwargs,
        "env.max_turns": 4,
        "rollout.max_new_tokens": 64,
        "rollout.max_model_len": 4096,
    }.items():
        config.set(key, value)
    rows = [{"prompt": "What is 2 + 3? Submit it."}]
    for rewards, early in (([], True), ([Reward("peek", lambda env, **_: 0.0)], False)):
        _Tracked.events, _Tracked.made = [], 0
        pipeline = RLPipeline(
            tok,
            ChatFormat(tok, eot, kwargs),
            ScriptedEngine(tok, eot, [call, "never"]),
            PublishedWeights(torch.nn.Linear(1, 1)),
            config,
            PromptSampler(rows),
            rewards,
            EnvPool(_Tracked),
            None,
            (eot,),
        )
        try:
            assert pipeline._early_release is early
            (group,) = pipeline._await(pipeline._eval(rows, 1.0, 3))
        finally:
            pipeline.close()
        kinds = [k for k, _ in _Tracked.events]
        assert kinds.count("reward") == 3 and kinds.count("close") == 3
        assert all(t.rewards["env"] == 1.0 and "_env_reward" not in t.info for t in group)
        if early:  # the fast instance is released while the slow ones are still being scored
            assert kinds[:2] == ["reward", "close"] and _Tracked.events[0][1] == _Tracked.events[1][1]
        else:  # every reward first, then the releases (the reward function saw the live env)
            assert kinds == ["reward"] * 3 + ["close"] * 3


class _ScoredWithMetrics(Submission):
    def get_reward(self):
        ok = float(self.answer == "5")
        return {"correct": ok, "wrong": ok - 1.0, "metric/answered": 1.0}


def test_environment_metric_components_are_logged_not_added():
    """A get_reward component named metric/<name> is logged with the rewards but is not part of the reward."""
    import torch

    from palingenesis.opd.orchestrator import PublishedWeights
    from palingenesis.opd.teachers import end_of_turn_id
    from palingenesis.rl.chat import ChatFormat
    from palingenesis.rl.config import RLConfig
    from palingenesis.rl.data import PromptSampler
    from palingenesis.rl.env import EnvPool
    from palingenesis.rl.pipeline import RLPipeline
    from tests.test_rl import ScriptedEngine, tokenizer

    tok = tokenizer("Qwen/Qwen3-0.6B")
    kwargs = {"enable_thinking": False}
    eot = end_of_turn_id(tok, kwargs)
    engine = ScriptedEngine(tok, eot, ['<tool_call>\n{"name": "submit", "arguments": {"answer": "5"}}\n</tool_call>'])
    config = RLConfig()
    for key, value in {
        "model.policy": "x",
        "model.chat_template_kwargs": kwargs,
        "env.max_turns": 2,
        "rollout.max_new_tokens": 64,
        "rollout.max_model_len": 4096,
    }.items():
        config.set(key, value)
    rows = [{"prompt": "What is 2 + 3? Submit it."}]
    pipeline = RLPipeline(
        tok,
        ChatFormat(tok, eot, kwargs),
        engine,
        PublishedWeights(torch.nn.Linear(1, 1)),
        config,
        PromptSampler(rows),
        [],
        EnvPool(_ScoredWithMetrics),
        None,
        (eot,),
    )
    try:
        (group,) = pipeline._await(pipeline._eval(rows, 1.0))
    finally:
        pipeline.close()
    t = group[0]
    assert t.rewards == {"env/correct": 1.0, "env/wrong": 0.0, "env/metric/answered": 1.0}
    assert t.reward == 1.0  # the metric is not added


def test_openenv_adapter_in_process():
    pytest.importorskip("openenv")
    echo = pytest.importorskip("echo_env.server.echo_environment")
    from palingenesis.rl.env import EnvPool, run_tool
    from palingenesis.rl.envs.openenv import OpenEnvAdapter

    async def episode():
        pool = EnvPool(OpenEnvAdapter, {"env_class": f"{echo.__name__}:EchoEnvironment"})
        env = await pool.acquire()
        await env.reset()
        names = [s["function"]["name"] for s in await pool.episode_schemas(env)]
        return names, await run_tool(env, "echo_message", {"message": "hi"}, 30)

    names, result = asyncio.run(episode())
    assert "echo_message" in names and result == ("hi", False)


def test_verifier_column_routes_rewards():
    from palingenesis.rl.rewards import BUILTINS, Reward

    samples = [
        {"completion": "\\boxed{4}", "answer": "4", "verifier": "math"},
        {"completion": "\\boxed{B}", "answer": "B", "verifier": ["boxed_choice"]},
        {"completion": "\\boxed{4}", "answer": "4"},
    ]
    math = asyncio.run(Reward("correct", BUILTINS["math"]).score(samples))
    choice = asyncio.run(Reward("mc", BUILTINS["boxed_choice"]).score(samples))
    assert math == [1.0, None, 1.0] and choice == [None, 1.0, 0.0]


class _Leaky:
    """A public helper that must not become a tool once the class pins its tools."""

    tools = ("answer",)

    def reset(self, **row):
        self.done = False

    def answer(self, value: str) -> str:
        """Answer.

        Args:
            value: The answer.
        """
        return "ok"

    def grade(self) -> str:
        """Reveal the solution.

        Returns:
            The solution.
        """
        return "SECRET"


def test_pinned_and_allowed_tools_are_the_only_callable_ones():
    from palingenesis.rl.env import EnvPool, run_tool

    pool = EnvPool(_Leaky)
    assert [s["function"]["name"] for s in pool.schemas] == ["answer"]
    exposed = {s["function"]["name"] for s in pool.schemas}
    env = pool.free[0]
    text, failed = asyncio.run(run_tool(env, "grade", {}, 5, exposed))
    assert failed and "unknown tool" in text and "SECRET" not in text  # refused, though the method exists
    assert asyncio.run(run_tool(env, "answer", {"value": "1"}, 5, exposed)) == ("ok", False)

    class Unpinned(_Leaky):
        tools = None

    assert sorted(s["function"]["name"] for s in EnvPool(Unpinned).schemas) == ["answer", "grade"]
    assert [s["function"]["name"] for s in EnvPool(Unpinned, allowed=["ans*"]).schemas] == ["answer"]
    with pytest.raises(ValueError, match="match no tool"):
        EnvPool(Unpinned, allowed=["answr"])

    class Typo(_Leaky):
        tools = ("answr",)

    with pytest.raises(ValueError, match="not methods"):
        EnvPool(Typo)


def test_allowed_tools_filter_dynamic_environments():
    from palingenesis.rl.env import EnvPool

    class Remote:
        def tool_schemas(self):
            return [{"type": "function", "name": n, "parameters": {"type": "object"}} for n in ("a__x", "a__y", "b__x")]

        def call_tool(self, name, arguments):
            return name

    pool = EnvPool(Remote, allowed=["a__*"])
    names = [s["function"]["name"] for s in asyncio.run(pool.episode_schemas(pool.free[0]))]
    assert names == ["a__x", "a__y"]
    bad = EnvPool(Remote, allowed=["c__*"])
    with pytest.raises(ValueError, match="match no tool"):
        asyncio.run(bad.episode_schemas(bad.free[0]))


class _SlowWhenAsked:
    """A tool that is slow for rows marked slow: their groups straggle."""

    tools = ("work",)

    def reset(self, slow=False, **row):
        self.slow, self.done = slow, False

    async def work(self) -> str:
        """Do the work.

        Returns:
            Done.
        """
        await asyncio.sleep(1.5 if self.slow else 0.0)
        self.done = True
        return "done"

    def get_reward(self):
        import random

        return random.random()  # groups always disagree


def test_partial_rollouts_continue_into_the_next_batch():
    """With max_staleness >= 1 a batch ends when it is full; groups still running continue and
    join the next batch instead of holding this one."""
    import time

    import torch

    from palingenesis.opd.orchestrator import PublishedWeights
    from palingenesis.opd.teachers import end_of_turn_id
    from palingenesis.rl.chat import ChatFormat
    from palingenesis.rl.config import RLConfig
    from palingenesis.rl.data import PromptSampler
    from palingenesis.rl.env import EnvPool
    from palingenesis.rl.pipeline import RLPipeline
    from tests.test_rl import ScriptedEngine, tokenizer

    tok = tokenizer("Qwen/Qwen3-0.6B")
    kwargs = {"enable_thinking": False}
    eot = end_of_turn_id(tok, kwargs)
    engine = ScriptedEngine(tok, eot, ['<tool_call>\n{"name": "work", "arguments": {}}\n</tool_call>'])
    config = RLConfig()
    for key, value in {
        "model.policy": "x",
        "model.chat_template_kwargs": kwargs,
        "env.max_turns": 3,
        "rollout.group_size": 2,
        "rollout.max_new_tokens": 32,
        "rollout.max_model_len": 4096,
        "rollout.max_staleness": 1,
    }.items():
        config.set(key, value)
    rows = [{"prompt": f"task {i}", "slow": i % 2 == 1} for i in range(8)]
    pipeline = RLPipeline(
        tok,
        ChatFormat(tok, eot, kwargs),
        engine,
        PublishedWeights(torch.nn.Linear(1, 1)),
        config,
        PromptSampler(rows, seed=0),
        [],
        EnvPool(_SlowWhenAsked),
        None,
        (eot,),
    )
    pipeline.drop_rate = 0.5  # launch twice the groups a batch needs
    try:
        start = time.time()
        first = pipeline.run(2, 1.0)
        assert time.time() - start < 1.4, "the batch waited for its slow groups"
        assert len(first.samples) == 2 and pipeline.continuing  # the slow ones keep running
        second = pipeline.run(2, 1.0)
        assert second.stats["groups/continued"] >= 1 and len(second.samples) == 2
    finally:
        pipeline.close()
    assert not pipeline.continuing


class _TagProtocol:
    """Tools described in the prompt as tags: <lookup>key</lookup>; observations come back as <result>...</result>."""

    def reset(self, **row):
        self.seen = []

    def tool_schemas(self):
        return []

    def call_tool(self, name, arguments):
        self.seen.append(arguments["key"])
        return {"capital": "Rome"}.get(arguments["key"], "unknown")

    def text_actions(self, content):
        import re

        return [("lookup", {"key": k.strip()}) for k in re.findall(r"<lookup>(.*?)</lookup>", content, re.S)]

    def observation_text(self, results):
        return "\n".join(f"<result>{out}</result>" for _, out in results)

    def get_reward(self, messages):
        final = messages[-1]["content"] if messages[-1]["role"] == "assistant" else ""
        return float(self.seen == ["capital"] and "Rome" in final)


def test_text_protocol_environment_runs_actions_from_text():
    import torch

    from palingenesis.opd.orchestrator import PublishedWeights
    from palingenesis.opd.teachers import end_of_turn_id
    from palingenesis.rl.chat import ChatFormat
    from palingenesis.rl.config import RLConfig
    from palingenesis.rl.data import PromptSampler
    from palingenesis.rl.env import EnvPool
    from palingenesis.rl.pipeline import RLPipeline
    from tests.test_rl import ScriptedEngine, tokenizer

    tok = tokenizer("Qwen/Qwen3-0.6B")
    kwargs = {"enable_thinking": False}
    eot = end_of_turn_id(tok, kwargs)
    engine = ScriptedEngine(tok, eot, ["<lookup>capital</lookup>", "The capital is Rome.", "never"])
    config = RLConfig()
    for key, value in {
        "model.policy": "x",
        "model.chat_template_kwargs": kwargs,
        "env.max_turns": 4,
        "rollout.max_new_tokens": 64,
        "rollout.max_model_len": 4096,
    }.items():
        config.set(key, value)
    rows = [{"prompt": "Use <lookup>key</lookup> to look things up. What is the capital?"}]
    pipeline = RLPipeline(
        tok,
        ChatFormat(tok, eot, kwargs),
        engine,
        PublishedWeights(torch.nn.Linear(1, 1)),
        config,
        PromptSampler(rows),
        [],
        EnvPool(_TagProtocol),
        None,
        (eot,),
    )
    try:
        (group,) = pipeline._await(pipeline._eval(rows, 1.0))
    finally:
        pipeline.close()
    t = group[0]
    assert t.finish == "stop" and t.turns == 2 and t.reward == 1.0
    roles = [m["role"] for m in t.messages]
    assert roles[-3:] == ["assistant", "user", "assistant"] and "<result>Rome</result>" in t.messages[-2]["content"]


class _SequenceEngine:
    """Answers each generate request with the next text of a list (the last one repeats), whatever the prompt."""

    def __init__(self, tok, eot, texts):
        self.tok, self.eot, self.texts, self.version, self.n = tok, eot, texts, 0, 0

    def generate(self, prompts, max_new_tokens, temperature):
        from palingenesis.opd.rollout import Rollout

        out = []
        for _ in prompts:
            text = self.texts[min(self.n, len(self.texts) - 1)]
            self.n += 1
            ids = self.tok.encode(text, add_special_tokens=False) + [self.eot]
            out.append(Rollout(ids, [-0.25] * len(ids), "stop", self.version))
        return out

    def update_weights(self, named, version):
        self.version = version

    def sleep(self):
        pass

    def wake(self):
        pass


def test_stop_resample_keeps_the_first_sample_that_calls_a_tool():
    import torch

    from palingenesis.opd.orchestrator import PublishedWeights
    from palingenesis.opd.teachers import end_of_turn_id
    from palingenesis.rl.chat import ChatFormat
    from palingenesis.rl.config import RLConfig
    from palingenesis.rl.data import PromptSampler
    from palingenesis.rl.env import EnvPool
    from palingenesis.rl.pipeline import RLPipeline
    from tests.test_rl import tokenizer

    tok = tokenizer("Qwen/Qwen3-0.6B")
    kwargs = {"enable_thinking": False}
    eot = end_of_turn_id(tok, kwargs)
    call = '<tool_call>\n{"name": "submit", "arguments": {"answer": "5"}}\n</tool_call>'

    def run(texts, resample, training=False):
        config = RLConfig()
        for key, value in {
            "model.policy": "x",
            "model.chat_template_kwargs": kwargs,
            "env.max_turns": 4,
            "rollout.max_new_tokens": 64,
            "rollout.max_model_len": 4096,
            "rollout.stop_resample": resample,
        }.items():
            config.set(key, value)
        rows = [{"prompt": "What is 2 + 3? Submit it."}]
        engine = _SequenceEngine(tok, eot, texts)
        pipeline = RLPipeline(
            tok,
            ChatFormat(tok, eot, kwargs),
            engine,
            PublishedWeights(torch.nn.Linear(1, 1)),
            config,
            PromptSampler(rows),
            [],
            EnvPool(Submission),
            None,
            (eot,),
        )
        try:
            if training:
                t, env = pipeline._await(pipeline._trajectory(rows[0], 0, 1.0, True))
                pipeline._await(pipeline.env_pool.release(env))
            else:
                ((t,),) = pipeline._await(pipeline._eval(rows, 1.0))
        finally:
            pipeline.close()
        return t, engine.n

    # off: the first stop ends the episode
    t, n = run(["I think it is done.", call], 0)
    assert t.finish == "stop" and n == 1 and "stop_resamples" not in t.info
    # two stops, then a call: the call is kept, the stops are recorded, the episode goes on and is solved
    t, n = run(["Done.", "All done.", call], 3)
    assert t.finish == "env_done" and t.reward == 1.0 and n == 3 and t.turns == 1
    assert [r["message"]["content"] for r in t.info["stop_resamples"]] == ["Done.", "All done."]
    assert [m["role"] for m in t.messages if m["role"] == "assistant"] == ["assistant"]
    assert t.tokens[: len(tok.encode(call, add_special_tokens=False))] == tok.encode(call, add_special_tokens=False)
    # the budget runs out: the last sample's stop stands
    t, n = run(["Done."], 2)
    assert t.finish == "stop" and n == 3 and len(t.info["stop_resamples"]) == 2
    assert t.messages[-1]["content"] == "Done."
    # never in training (a sample conditioned on calling would bias the ratios)
    t, n = run(["Done.", call], 3, training=True)
    assert t.finish == "stop" and n == 1


def test_stop_resample_is_refused_in_a_training_config():
    import pytest

    from palingenesis.rl.config import RLConfig, RLConfigError

    for value, message in ((-1, "stop_resample must be >= 0"), (2, "stop_resample is for evaluation")):
        config = RLConfig()
        config.set("rollout.stop_resample", value)
        with pytest.raises(RLConfigError, match=message):
            config.validate()


def test_a_tool_argument_named_fn_is_a_tool_error_not_a_crash():
    """The policy chooses argument names: one that collides with a helper's own parameter is answered like any other
    wrong argument, and a tool that takes `fn` receives it."""
    from palingenesis.rl.env import call_sync_or_async, run_tool

    class Env:
        def search(self, query: str) -> str:
            return query

        def apply(self, fn: str) -> str:
            return f"applied {fn}"

    text, failed = asyncio.run(run_tool(Env(), "search", {"fn": "x"}, 5))
    assert failed and text.startswith("Error:") and "fn" in text
    assert asyncio.run(run_tool(Env(), "apply", {"fn": "abs"}, 5)) == ("applied abs", False)
    assert asyncio.run(call_sync_or_async(lambda **row: sorted(row), fn=1, prompt="p")) == ["fn", "prompt"]


class _Notes:
    """Tools that change the environment's state (add a note) and one that ends the episode (submit); every reset,
    call and generate request is appended to `log`, in order."""

    log: list = []

    def reset(self, **row):
        self.done, self.notes = False, []
        _Notes.log.append(("reset",))

    def tool_schemas(self):
        def schema(name, field):
            return {
                "type": "function",
                "function": {
                    "name": name,
                    "parameters": {"type": "object", "properties": {field: {"type": "string"}}},
                },
            }

        return [schema("add", "text"), schema("submit", "answer")]

    def call_tool(self, name, arguments):
        _Notes.log.append((name, dict(arguments), list(self.notes)))
        if name == "add":
            self.notes.append(arguments["text"])
            return f"{len(self.notes)} notes   \n"  # trailing whitespace: normalised away in the comparison
        self.done = True
        return "submitted"

    def get_reward(self):
        return float(self.notes == ["a", "b"])


class _LoggingEngine(_SequenceEngine):
    def generate(self, prompts, max_new_tokens, temperature):
        _Notes.log.extend(("generate", self.tok.decode(p)) for p in prompts)
        return super().generate(prompts, max_new_tokens, temperature)


def _replayed(rows, texts):
    from palingenesis.opd.teachers import end_of_turn_id
    from palingenesis.rl.episodes import run_episodes
    from tests.test_rl import tokenizer

    tok = tokenizer("Qwen/Qwen3-0.6B")
    kwargs = {"enable_thinking": False}
    _Notes.log = []
    engine = _LoggingEngine(tok, end_of_turn_id(tok, kwargs), texts)
    groups = run_episodes(engine, tok, rows, _Notes, chat_template_kwargs=kwargs, max_turns=2, max_new_tokens=64)
    return [t for (t,) in groups], engine.n


REPLAY = [
    {
        "role": "assistant",
        "content": "",
        "reasoning_content": "First note.",
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "add", "arguments": '{"text": "a"}'}}],
    },
    {"role": "tool", "tool_call_id": "c1", "name": "add", "content": "1 notes"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "add", "arguments": {"text": "b"}}}],
    },
    {"role": "tool", "tool_call_id": "c2", "name": "add", "content": "2 notes"},
]
SUBMIT = '<tool_call>\n{"name": "submit", "arguments": {"answer": "done"}}\n</tool_call>'


def test_replay_runs_the_recorded_calls_and_prefixes_the_prompt():
    [t], n = _replayed([{"prompt": "Add notes a and b, then submit.", "replay_messages": REPLAY}], [SUBMIT])
    # the recorded calls ran in order, before the first sampled turn, which saw their state
    assert [entry[:2] for entry in _Notes.log[:3]] == [("reset",), ("add", {"text": "a"}), ("add", {"text": "b"})]
    assert _Notes.log[3][0] == "generate" and _Notes.log[4] == ("submit", {"answer": "done"}, ["a", "b"])
    assert n == 1 and t.finish == "env_done" and t.reward == 1.0 and t.turns == 1
    # the prefix is part of the prompt (encoded, and in the messages), arguments as objects
    prompt = _Notes.log[3][1]
    assert prompt.index("First note.") < prompt.index('"text": "b"') < prompt.index("2 notes")
    assert [m["role"] for m in t.info["prompt"]] == ["user", "assistant", "tool", "assistant", "tool"]
    assert t.messages[: len(t.info["prompt"])] == t.info["prompt"]
    assert t.info["prompt"][3]["tool_calls"][0]["function"]["arguments"] == {"text": "b"}
    assert t.info["prompt"][3]["content"] == ""
    assert t.info["replay"] == {"messages": 4, "calls": 2, "mismatches": 0, "first_mismatch": None}
    assert [m["role"] for m in t.messages[len(t.info["prompt"]) :]] == ["assistant", "tool"]
    assert t.info["max_turns"] == 2  # max_turns counts the sampled turns only


def test_replay_counts_mismatches_by_call_id():
    # the results recorded in the other order: matched by tool_call_id, the second differs from what the env says
    recorded = [dict(m) for m in REPLAY]
    recorded[3] = {"role": "tool", "tool_call_id": "c2", "content": "two notes"}
    [t], _ = _replayed([{"prompt": "Add notes.", "replay_messages": json.dumps(recorded)}], [SUBMIT])
    assert t.finish == "env_done"
    assert t.info["replay"]["calls"] == 2 and t.info["replay"]["mismatches"] == 1
    assert t.info["replay"]["first_mismatch"] == {"call": "add", "expected": "two notes", "got": "2 notes   \n"}
    # the recorded text is what the prompt carries
    assert t.info["prompt"][4]["content"] == "two notes"


def test_rows_without_replay_are_unchanged():
    [t], n = _replayed([{"prompt": "Submit."}], [SUBMIT])
    assert [entry[0] for entry in _Notes.log] == ["reset", "generate", "submit"]
    assert "replay" not in t.info and [m["role"] for m in t.info["prompt"]] == ["user"]
    assert t.finish == "env_done" and n == 1


def test_replay_that_ends_the_episode_or_fails_is_an_error_without_generation():
    ended = REPLAY[:2] + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "s", "function": {"name": "submit", "arguments": {"answer": "x"}}}],
        },
        {"role": "tool", "tool_call_id": "s", "content": "submitted"},
    ]
    unknown = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "u", "function": {"name": "nope", "arguments": {}}}],
        },
        {"role": "tool", "tool_call_id": "u", "content": "it worked"},
    ]
    [t_ended, t_unknown], n = _replayed(
        [{"prompt": "a", "replay_messages": ended}, {"prompt": "b", "replay_messages": unknown}], [SUBMIT]
    )
    assert n == 0 and not any(entry[0] == "generate" for entry in _Notes.log)
    assert t_ended.finish == "error" and "ended the episode during the replay" in t_ended.info["error"]
    assert t_ended.info["replay"]["calls"] == 2 and [m["role"] for m in t_ended.messages] == ["user"]
    assert t_unknown.finish == "error" and "(nope) failed" in t_unknown.info["error"]
    assert t_unknown.info["replay"]["mismatches"] == 1


def test_replay_refuses_text_protocol_environments_and_malformed_prefixes():
    from palingenesis.rl.pipeline import _replay_plan

    class TextNotes(_Notes):
        def text_actions(self, text):
            return []

    from palingenesis.opd.teachers import end_of_turn_id
    from palingenesis.rl.episodes import run_episodes
    from tests.test_rl import tokenizer

    tok = tokenizer("Qwen/Qwen3-0.6B")
    engine = _SequenceEngine(tok, end_of_turn_id(tok, {}), [SUBMIT])
    [[t]] = run_episodes(engine, tok, [{"prompt": "a", "replay_messages": REPLAY}], TextNotes, max_new_tokens=64)
    assert t.finish == "error" and "text-protocol" in t.info["error"] and engine.n == 0
    with pytest.raises(ValueError, match="1 tool call"):
        _replay_plan(REPLAY[:1])
    with pytest.raises(ValueError, match="only assistant and tool"):
        _replay_plan([{"role": "user", "content": "x"}])


def test_replay_reads_the_protocol_of_a_harness_session():
    """An environment with a harness session (HarborEnv) defines text_actions for every profile: replay is refused
    only when the session's profile speaks a text protocol."""
    from types import SimpleNamespace

    from palingenesis.opd.teachers import end_of_turn_id
    from palingenesis.rl.episodes import run_episodes
    from tests.test_rl import tokenizer

    def harness(native):
        class Harness(_Notes):
            def reset(self, **row):
                super().reset(**row)
                protocol = SimpleNamespace(native=native)
                self.session = None if native is None else SimpleNamespace(profile=SimpleNamespace(protocol=protocol))

            def text_actions(self, text):
                return []

        return Harness

    tok = tokenizer("Qwen/Qwen3-0.6B")
    rows = [{"prompt": "Add notes.", "replay_messages": REPLAY}]
    for native, refused in ((True, False), (None, False), (False, True)):
        engine = _SequenceEngine(tok, end_of_turn_id(tok, {}), [SUBMIT])
        [[t]] = run_episodes(engine, tok, rows, harness(native), max_turns=2, max_new_tokens=64)
        if refused:
            assert t.finish == "error" and "text-protocol" in t.info["error"] and engine.n == 0
        else:
            assert t.finish == "env_done" and t.info["replay"]["calls"] == 2 and engine.n == 1


def test_replay_is_refused_in_training():
    import torch

    from palingenesis.opd.orchestrator import PublishedWeights
    from palingenesis.opd.teachers import end_of_turn_id
    from palingenesis.rl.chat import ChatFormat
    from palingenesis.rl.config import RLConfig
    from palingenesis.rl.data import PromptSampler
    from palingenesis.rl.env import EnvPool
    from palingenesis.rl.pipeline import RLPipeline
    from tests.test_rl import tokenizer

    tok = tokenizer("Qwen/Qwen3-0.6B")
    eot = end_of_turn_id(tok, {})
    config = RLConfig()
    for key, value in {"model.policy": "x", "rollout.max_new_tokens": 64, "rollout.max_model_len": 4096}.items():
        config.set(key, value)
    rows = [{"prompt": "Add notes.", "replay_messages": REPLAY}]
    engine = _SequenceEngine(tok, eot, [SUBMIT])
    _Notes.log = []
    pipeline = RLPipeline(
        tok, ChatFormat(tok, eot, {}), engine, PublishedWeights(torch.nn.Linear(1, 1)), config,
        PromptSampler(rows), [], EnvPool(_Notes), None, (eot,),
    )  # fmt: skip
    try:
        t, env = pipeline._await(pipeline._trajectory(rows[0], 0, 1.0, True))
        pipeline._await(pipeline.env_pool.release(env))
    finally:
        pipeline.close()
    assert t.finish == "error" and "not for training" in t.info["error"] and engine.n == 0
    assert [entry[0] for entry in _Notes.log] == ["reset"]  # no recorded call ran


def test_episode_info_can_override_generation_budgets():
    """An environment can adjust max_new_tokens / max_completion_tokens per GRPO group via episode_info."""
    from palingenesis.opd.teachers import end_of_turn_id
    from palingenesis.rl.episodes import run_episodes
    from tests.test_rl import tokenizer

    seen_budgets: list[int] = []

    class _BudgetSpyEngine(_SequenceEngine):
        def generate(self, prompts, max_new_tokens, temperature):
            seen_budgets.append(max_new_tokens)
            return super().generate(prompts, max_new_tokens, temperature)

    class _DynamicBudgetEnv:
        episode_group = None

        def tool_schemas(self):
            return []

        def reset(self, **row):
            self.episode_info = {"max_new_tokens": 256, "max_completion_tokens": 512}

        def get_reward(self, messages):
            return 1.0

    tok = tokenizer("Qwen/Qwen3-0.6B")
    kwargs = {"enable_thinking": False}
    engine = _BudgetSpyEngine(tok, end_of_turn_id(tok, kwargs), ["Done."])
    rows = [{"prompt": "Solve it.", "max_new_tokens": 64, "max_completion_tokens": 64}]
    [[t]] = run_episodes(
        engine, tok, rows, _DynamicBudgetEnv, chat_template_kwargs=kwargs, max_turns=1, max_new_tokens=64
    )
    assert seen_budgets == [[256]]
    assert t.info["budget"] == 512
    assert t.reward == 1.0

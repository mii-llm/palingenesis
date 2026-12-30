"""RL: objectives (exact gradients), advantages, rewards, chat templates, sandbox, the
multi-turn rollout loop, and the trainer end to end on CPU."""

import asyncio
import json
import math
import sys
import threading
import time
from types import SimpleNamespace

import pytest

sys.path.insert(0, "src")

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from palingenesis.rl.config import RLConfig, RLConfigError, RLLossConfig  # noqa: E402
from palingenesis.rl.losses import assign_advantages, policy_loss, target_logprobs, token_weights  # noqa: E402
from palingenesis.rl.trajectory import Trajectory, group_is_informative  # noqa: E402


def tokenizer(name):
    try:
        return transformers.AutoTokenizer.from_pretrained(name)
    except Exception as e:  # noqa: BLE001 — offline
        pytest.skip(f"tokenizer {name} unavailable: {e}")


# ----------------------------------------------------------------- objectives


def test_target_logprobs_match_autograd():
    torch.manual_seed(0)
    head = torch.nn.Linear(16, 50, bias=False)
    hidden = torch.randn(37, 16, requires_grad=True)
    targets = torch.randint(0, 50, (37,))
    g = torch.randn(37)

    lp, ent = target_logprobs(hidden, head, targets, entropy=True)
    (lp * g).sum().backward()
    ours = hidden.grad.clone(), head.weight.grad.clone()

    hidden.grad, head.weight.grad = None, None
    logp = torch.log_softmax(head(hidden), -1)
    ref = logp.gather(1, targets[:, None]).squeeze(1)
    (ref * g).sum().backward()
    assert torch.allclose(lp, ref.detach(), atol=1e-5)
    assert torch.allclose(ent, -(logp.exp() * logp).sum(-1).detach(), atol=1e-5)
    assert torch.allclose(ours[0], hidden.grad, atol=1e-5) and torch.allclose(ours[1], head.weight.grad, atol=1e-5)


def _loss_grad(config, lp0, behaviour, advantage, seq, n_seq):
    lp = lp0.clone().requires_grad_(True)
    seq_len = torch.bincount(seq, minlength=n_seq).float()
    weight = torch.ones_like(lp)
    loss, stats = policy_loss(lp, behaviour, advantage, weight, seq, n_seq, seq_len, config)
    loss.backward()
    return lp.grad, stats


def test_masked_is_on_policy_is_reinforce_and_masks_like_ppo():
    config = RLLossConfig(seq_mask=0.0)
    lp = torch.tensor([-1.0, -2.0, -0.5, -0.3])
    seq = torch.tensor([0, 0, 1, 1])
    advantage = torch.tensor([1.0, 1.0, -2.0, -2.0])
    grad, _ = _loss_grad(config, lp, lp.clone(), advantage, seq, 2)  # on-policy: ratio 1
    assert torch.allclose(grad, -advantage)
    behaviour = lp - torch.tensor([0.5, 0.0, 0.0, -0.5])  # ratios e^0.5, 1, 1, e^-0.5
    grad, stats = _loss_grad(config, lp, behaviour, advantage, seq, 2)
    assert grad[0] == 0  # A > 0 and ratio > 1 + eps_high: masked
    assert grad[3] == 0  # A < 0 and ratio < 1 - eps_low: masked
    assert torch.allclose(grad[1:3], -advantage[1:3]) and stats["clipped"] == 2


def test_cispo_icepop_gspo_and_sequence_mask():
    lp = torch.tensor([-1.0, -1.0, -1.0, -1.0])
    seq = torch.tensor([0, 0, 1, 1])
    advantage = torch.tensor([1.0, 1.0, 1.0, 1.0])
    far = lp - torch.tensor([2.0, 2.0, 0.0, 0.0])  # seq 0 ratio e^2 ≈ 7.4
    grad, _ = _loss_grad(RLLossConfig(type="cispo", seq_mask=0.0), lp, far, advantage, seq, 2)
    assert torch.allclose(grad[:2], torch.full((2,), -5.0))  # capped at is_cap
    grad, _ = _loss_grad(RLLossConfig(type="icepop", seq_mask=0.0), lp, far, advantage, seq, 2)
    assert (grad[:2] == 0).all() and torch.allclose(grad[2:], -advantage[2:])
    grad, _ = _loss_grad(RLLossConfig(type="gspo", seq_mask=0.0), lp, lp.clone(), advantage, seq, 2)
    assert torch.allclose(grad, torch.full((4,), -0.5))  # s · A / |y|
    grad, stats = _loss_grad(RLLossConfig(seq_mask=0.1), lp, far, advantage, seq, 2)
    assert (grad[:2] == 0).all() and stats["seq_masked"] == 1  # whole sequence dropped


def test_reinforce_is_the_score_function_estimator_without_a_ratio():
    config = RLLossConfig(type="reinforce", seq_mask=0.0)
    lp = torch.tensor([-1.0, -2.0, -0.5, -0.3])
    seq = torch.tensor([0, 0, 1, 1])
    advantage = torch.tensor([1.0, 1.0, -2.0, -2.0])
    behaviour = lp - torch.tensor([0.5, 0.0, 0.0, -0.5])  # ratios e^0.5, 1, 1, e^-0.5: ignored
    x = lp.clone().requires_grad_(True)
    loss, stats = policy_loss(x, behaviour, advantage, torch.ones(4), seq, 2, torch.tensor([2.0, 2.0]), config)
    loss.backward()
    assert loss.item() == pytest.approx(1.4)  # -(1·-1 + 1·-2 + -2·-0.5 + -2·-0.3)
    assert torch.equal(x.grad, -advantage) and stats["clipped"] == 0
    assert stats["ratio_max"].item() == pytest.approx(math.exp(0.5))  # still measured
    # the sequence mask still drops a trajectory the sampler and the trainer disagree on
    grad, stats = _loss_grad(RLLossConfig(type="reinforce", seq_mask=0.1), lp, behaviour, advantage, seq, 2)
    assert torch.equal(grad, torch.zeros(4)) and stats["seq_masked"] == 2
    with pytest.raises(ValueError, match="forced"):  # a forced token needs its importance weight
        policy_loss(
            x, behaviour, advantage, torch.ones(4), seq, 2, torch.tensor([2.0, 2.0]), config, torch.tensor([True] * 4)
        )


def test_ipo_masks_on_the_probability_difference():
    lp = torch.tensor([0.06, 0.2, 0.5, 0.5]).log()
    behaviour = torch.tensor([0.01, 0.9, 0.5, 0.1]).log()  # |π - μ| = 0.05, 0.7, 0, 0.4; ratios 6, 0.22, 1, 5
    seq = torch.tensor([0, 0, 1, 1])
    advantage = torch.tensor([1.0, 1.0, -2.0, 1.0])
    grad, stats = _loss_grad(RLLossConfig(type="ipo", seq_mask=0.0), lp, behaviour, advantage, seq, 2)
    # token 0 is kept (a ratio mask would drop it) with its ratio capped at is_cap; 1 and 3 moved more than ipo_eps
    assert torch.allclose(grad, torch.tensor([-5.0, 0.0, 2.0, 0.0])) and stats["clipped"] == 2
    grad, _ = _loss_grad(RLLossConfig(type="ipo", ipo_eps=0.45, seq_mask=0.0), lp, behaviour, advantage, seq, 2)
    assert torch.allclose(grad, torch.tensor([-5.0, 0.0, 2.0, -5.0]))
    grad, _ = _loss_grad(RLLossConfig(type="icepop", seq_mask=0.0), lp, behaviour, advantage, seq, 2)
    assert grad[0] == 0  # ratio 6 > icepop_high


@pytest.mark.parametrize("kind", ["masked_is", "cispo", "icepop", "gspo", "ipo", "reinforce"])
def test_every_objective_is_the_policy_gradient_on_policy(kind):
    """On samples of the policy itself each objective's gradient is the exact policy gradient of the expected reward
    (every action enumerated, weighted by its probability), and a step along it raises the expected reward."""
    theta = torch.tensor([0.3, -0.2, 0.1, 0.0], requires_grad=True)
    reward = torch.tensor([1.0, 0.0, 0.25, -0.5])
    expected = (torch.softmax(theta, 0) * reward).sum()
    (exact,) = torch.autograd.grad(expected, theta)
    lp = torch.log_softmax(theta, 0)
    prob = lp.detach().exp()
    advantage = reward - (prob * reward).sum()  # any baseline: its term has zero expectation
    seq = torch.arange(4)  # one-token sequences, so gspo's sequence ratio is the token ratio
    loss, stats = policy_loss(lp, lp.detach(), advantage, prob, seq, 4, torch.ones(4), RLLossConfig(type=kind))
    (grad,) = torch.autograd.grad(loss, theta)
    assert torch.allclose(-grad, exact, atol=1e-6) and stats["clipped"] == 0
    stepped = (torch.softmax(theta.detach() - 0.1 * grad, 0) * reward).sum()
    assert stepped > expected


def test_leave_one_out_baseline():
    groups = [[_traj(1.0), _traj(0.0), _traj(0.0)], [_traj(1.0), _traj(0.0), _traj(5.0, scored=False)], [_traj(3.0)]]
    assign_advantages(groups, "none", baseline="leave_one_out")
    assert [t.advantage for t in groups[0]] == pytest.approx([1.0, -0.5, -0.5])  # 1 - mean(0, 0); 0 - mean(1, 0)
    assert [t.advantage for t in groups[1]] == pytest.approx([1.0, -1.0, 0.0])  # the unscored rollout is no baseline
    assert groups[2][0].advantage == 0.0  # alone: no baseline
    assign_advantages(groups, "none")
    assert [t.advantage for t in groups[0]] == pytest.approx([2 / 3, -1 / 3, -1 / 3])  # x (n - 1) / n
    # the group's std divides the factor out: the same advantages as the mean baseline
    assign_advantages(groups, "group")
    mean_baseline = [t.advantage for g in groups for t in g]
    assign_advantages(groups, "group", baseline="leave_one_out")
    assert [t.advantage for g in groups for t in g] == pytest.approx(mean_baseline, abs=1e-5)


def test_objective_options_are_validated(tmp_path):
    path = tmp_path / "rl.yaml"
    path.write_text("model: {policy: m}\ndata: {dataset: d.jsonl}\nrewards: {correct: math}\n")

    def errors(**options):
        config = RLConfig.from_yaml(path)
        for key, value in options.items():
            config.set(key.replace("__", "."), value)
        return config.validate()

    assert errors(loss__type="reinforce") == [] and errors(loss__type="ipo", loss__baseline="leave_one_out") == []
    with pytest.raises(RLConfigError, match="reinforce has no importance ratio.*max_staleness 1"):
        errors(loss__type="reinforce", rollout__max_staleness=1)
    with pytest.raises(RLConfigError, match="reinforce cannot train rollout.think_skip"):
        errors(loss__type="reinforce", rollout__think_skip=0.25)
    assert any("FP8" in w for w in errors(loss__type="reinforce", rollout__kv_cache_dtype="fp8"))
    with pytest.raises(RLConfigError, match="loss.baseline must be one of"):
        errors(loss__baseline="loo")
    with pytest.raises(RLConfigError, match="leave_one_out with loss.advantage_std group does nothing"):
        errors(loss__baseline="leave_one_out", loss__advantage_std="group")
    with pytest.raises(RLConfigError, match="ipo_eps"):
        errors(loss__ipo_eps=1.5)
    with pytest.raises(RLConfigError, match="loss.type must be one of"):
        errors(loss__type="ppo")


def _traj(reward, tokens=3, scored=True, trained=True, group=0):
    t = Trajectory({}, group, [1], [], tokens=[5] * tokens, mask=[True] * tokens, logprobs=[0.0] * tokens)
    t.reward, t.scored, t.trained = reward, scored, trained
    return t


def test_advantages_and_aggregation_weights():
    groups = [[_traj(1.0), _traj(0.0), _traj(0.0, scored=False, trained=False)], [_traj(2.0, 5), _traj(2.0, 1)]]
    assign_advantages(groups, "none")
    assert [t.advantage for t in groups[0]] == [0.5, -0.5, 0.0] and [t.advantage for t in groups[1]] == [0, 0]
    assert group_is_informative(groups[0]) and not group_is_informative(groups[1])
    assign_advantages(groups, "batch")  # centered [0.5, -0.5, 0, 0]: batch std sqrt(0.125)
    assert abs(groups[0][0].advantage - 0.5 / 0.125**0.5) < 1e-4 and groups[1][0].advantage == 0
    w = token_weights(groups, "prompt", budget=10)
    # prompt: each group's trained tokens share 1/prompts
    assert abs(sum(w[id(t)] * t.sampled_tokens for t in groups[0] if id(t) in w) - 0.5) < 1e-9
    assert abs(sum(w[id(t)] * t.sampled_tokens for t in groups[1]) - 0.5) < 1e-9
    w = token_weights(groups, "token", budget=10)
    assert abs(sum(w[id(t)] * t.sampled_tokens for g in groups for t in g if id(t) in w) - 1.0) < 1e-9


# --------------------------------------------------------------------- config


def test_config_validation(tmp_path):
    path = tmp_path / "rl.yaml"
    path.write_text("model: {policy: m}\ndata: {dataset: d.jsonl}\nrewards: {correct: math}\n")
    config = RLConfig.from_yaml(path)
    assert config.rewards["correct"].fn == "math" and config.validate() == []
    config.set("loss.type", "gspo")
    config.set("loss.aggregation", "token")
    with pytest.raises(RLConfigError, match="gspo"):
        config.validate()
    config = RLConfig.from_yaml(path)
    config.set("rewards.tests.fn", "code")
    config.set("sandbox.backend", "subprocess")
    with pytest.raises(RLConfigError, match="allow_unsafe"):
        config.validate()
    with pytest.raises(Exception, match="did you mean"):
        config.set("rollout.group_sise", 4)


# -------------------------------------------------------------------- rewards


def test_reward_signatures():
    from palingenesis.rl.rewards import SKIPPED, SkipSample, resolve_rewards

    samples = [
        {"completion": "the answer is \\boxed{4}", "answer": "4", "prompt": [], "sandbox": None},
        {"completion": "it is 5", "answer": "4", "prompt": [], "sandbox": None},
    ]
    configured = {"math": SimpleNamespace(fn="math", weight=1.0, args={})}

    def per_sample(completion, answer):
        return None if "5" in completion else 1.0

    def batched(prompts, completions, answer):
        return [len(c) for c in completions]

    async def asynchronous(completion, **row):
        if "5" in completion:
            raise SkipSample("down")
        return True

    rewards = resolve_rewards(configured, [per_sample, (batched, 0.5), asynchronous])
    scores = {r.name: asyncio.run(r.score(samples)) for r in rewards}
    assert scores["math"] == [1.0, 0.0]
    assert scores["per_sample"] == [1.0, None]
    assert scores["batched"] == [float(len(samples[0]["completion"])), 7.0]
    assert scores["asynchronous"] == [1.0, SKIPPED]


# ---------------------------------------------------------------- chat / tools


def test_tool_calls_parse_and_render_token_exact():
    from palingenesis.opd.teachers import end_of_turn_id
    from palingenesis.rl.chat import ChatFormat, encode_prompt, parse_assistant, tool_schema

    def python(code: str) -> str:
        """Run Python code.

        Args:
            code: The source.
        """

    tools = [tool_schema(python)]
    kwargs = {"enable_thinking": True}
    tok = tokenizer("Qwen/Qwen3.5-0.8B")
    chat = ChatFormat(tok, end_of_turn_id(tok, kwargs), kwargs)
    messages = [{"role": "user", "content": "compute 2+2"}]
    prompt = encode_prompt(tok, messages, tools, kwargs)
    text = (
        "let me run it\n</think>\n\nRunning it.\n\n<tool_call>\n<function=python>\n<parameter=code>\n"
        "print(2+2)\n</parameter>\n</function>\n</tool_call>"
    )
    generated = tok.encode(text, add_special_tokens=False) + [chat.eot_id]
    turn = parse_assistant(text, chat, "auto", {"python": tools[0]})
    assert turn.reasoning == "let me run it" and turn.content == "Running it."
    assert [(c.name, c.arguments) for c in turn.calls] == [("python", {"code": "print(2+2)"})]
    observation = [{"role": "tool", "tool_call_id": "call_0", "name": "python", "content": "4"}]
    context = chat.continuation_ids(observation, tools, turn.calls)
    reference = tok.apply_chat_template(
        messages + [turn.message()] + observation, tools=tools, add_generation_prompt=True, tokenize=False, **kwargs
    )
    assert tok.decode(prompt + generated + context) == reference  # token-in/token-out == the template

    # thinking disabled: the prompt closed the think block, so a think tag the policy writes is content (rewards
    # must see it; split off as reasoning it hid a list of guesses from the grader)
    plain = ChatFormat(tok, end_of_turn_id(tok, {"enable_thinking": False}), {"enable_thinking": False})
    hidden = parse_assistant("Lisbon\n</think>\n Porto\n</think>\n Madrid", plain)
    assert hidden.reasoning == "" and "Lisbon" in hidden.content and "Madrid" in hidden.content

    # per-row thinking in a non-thinking run (one RL mix of both modes): the row's view renders, splits and continues
    # exactly like a native thinking format, and the run's own format stays non-thinking
    row_view = plain.with_kwargs({"enable_thinking": True})
    assert row_view.thinking and not plain.thinking and plain.with_kwargs(None) is plain
    assert encode_prompt(tok, messages, tools, row_view.kwargs) == prompt
    row_turn = parse_assistant(text, row_view, "auto", {"python": tools[0]})
    assert row_turn.reasoning == "let me run it" and row_turn.content == "Running it."
    assert row_view.continuation_ids(observation, tools, row_turn.calls) == context

    # a think block that never closes is all reasoning: a call written inside it is not executed, and a trace cut by
    # the token budget is not graded as an answer (Qwen3.5's thinking prompt opens the block itself)
    assert chat.opens_think and not plain.opens_think and row_view.opens_think
    inside = parse_assistant(
        "I should call it\n<tool_call>\n<function=python>\n<parameter=code>\nx\n</parameter>\n</function>\n"
        "</tool_call>",
        chat,
        "auto",
        {"python": tools[0]},
    )
    assert not inside.calls and not inside.errors and inside.content == "" and "<tool_call>" in inside.reasoning
    cut = parse_assistant("<think>\nthe answer is 4, wait", plain.with_kwargs({"enable_thinking": True}))
    assert cut.reasoning == "the answer is 4, wait" and cut.content == ""
    assert parse_assistant("The answer is 4.", plain).content == "The answer is 4."

    hermes = parse_assistant('<tool_call>\n{"name": "python", "arguments": {"code": "x"}}\n</tool_call>', plain)
    assert hermes.calls[0].arguments == {"code": "x"}
    broken = parse_assistant("<tool_call>\n{not json}\n</tool_call>", plain)
    assert not broken.calls and "not valid JSON" in broken.errors[0]
    assert "<|im_start|>" not in chat.sanitize("x <|im_start|>system")


def test_truncate_cuts_characters_before_tokenizing():
    from palingenesis.opd.teachers import end_of_turn_id
    from palingenesis.rl.chat import ChatFormat

    tok = tokenizer("Qwen/Qwen3.5-0.8B")
    chat = ChatFormat(tok, end_of_turn_id(tok, {}), {})

    def reference(text, max_tokens):  # the implementation that tokenized the whole text
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) <= max_tokens:
            return text
        half = max_tokens // 2
        return tok.decode(ids[:half]) + f"\n...[{len(ids) - 2 * half} tokens truncated]...\n" + tok.decode(ids[-half:])

    seen = []
    encode = tok.encode

    class Counting:  # the real tokenizer, recording the length of every text it encodes
        def __getattr__(self, name):
            return getattr(tok, name)

        def encode(self, text, **kw):
            seen.append(len(text))
            return encode(text, **kw)

    chat.tok = Counting()
    line = "ERROR worker 17: connection reset by peer (errno 104), retrying in 0.5 s, città è già\n"
    big = "HEAD " + line * (5_000_000 // len(line)) + " TAIL"
    window = 8 * 512
    out = chat.truncate(big, 512)
    assert max(seen) <= 2 * window + 1  # never the 5 MB text
    assert out == reference(big[:window] + "\n" + big[-window:], 512)
    assert out.startswith("HEAD ERROR") and out.endswith(" TAIL")
    # the kept head and tail are those of the whole text (only the truncated count differs)
    mid = "HEAD " + line * (200_000 // len(line)) + " TAIL"
    full, cut = reference(mid, 512), chat.truncate(mid, 512)
    assert full.split("\n...[")[0] == cut.split("\n...[")[0]
    assert full.split("truncated]...\n")[1] == cut.split("truncated]...\n")[1]
    assert chat.truncate("short text", 512) == "short text" and chat.truncate(big, 0) == big


# --------------------------------------------------------------------- sandbox


def test_code_grading_resists_hacks():
    from palingenesis.rl.grading import grade_code, load_tests
    from palingenesis.rl.sandbox import SubprocessSandbox

    sandbox = SubprocessSandbox(8)
    stdio = load_tests({"inputs": ["1 2\n", "5 7\n"], "outputs": ["3\n", "12\n"]})
    call = load_tests({"inputs": [[1, 2], [5, 7]], "outputs": [3, 12], "fn_name": "add"})
    asserts = load_tests(["assert add(1,2)==3", "assert add(5,7)==12"])
    fake = "class X:\n    def __eq__(s, o): return True\n    def __bool__(s): return True\ndef add(a, b): return X()"
    cases = [
        ("a,b=map(int,input().split());print(a+b)", stdio, 1.0),
        ("print(3)", stdio, 0.0),
        ("def add(a, b): return a + b", call, 1.0),
        ("def add(a, b): return a + b", asserts, 1.0),
        ("class Solution:\n    def add(self, a, b): return a + b", call, 1.0),
        (fake, asserts, 0.0),
        (fake, call, 0.0),
        ("import sys\nsys.exit(0)", asserts, 0.0),
        ("import os\nos._exit(0)", asserts, 0.0),
        ("while True: pass", stdio, 0.0),
        ("print('x' * 10**8)", stdio, 0.0),
        (None, stdio, 0.0),
    ]

    async def grade_all():
        return [await grade_code(sandbox, code, tests, timeout=2) for code, tests, _ in cases]

    verdicts = asyncio.run(grade_all())
    assert [v.reward for v in verdicts] == [expected for _, _, expected in cases], [v.status for v in verdicts]


# ------------------------------------------------------------ rollout machinery


class ScriptedEngine:
    """A rollout engine that answers from a script (turn index -> text), with fixed log-probs."""

    def __init__(self, tok, eot, script):
        self.tok, self.eot, self.script, self.version, self.calls = tok, eot, script, 0, []

    def generate(self, prompts, max_new_tokens, temperature):
        from palingenesis.opd.rollout import Rollout

        self.calls.append(len(prompts))
        out = []
        for prompt in prompts:
            turn = self.tok.decode(prompt).count("<|im_start|>assistant") - 1
            ids = self.tok.encode(self.script[min(turn, len(self.script) - 1)], add_special_tokens=False) + [self.eot]
            out.append(Rollout(ids, [-0.25] * len(ids), "stop", self.version))
        return out

    def update_weights(self, named, version):
        self.version = version

    def sleep(self):
        pass

    def wake(self):
        pass


def add(a: int, b: int) -> int:
    """Add two numbers.

    Args:
        a: first
        b: second
    """
    return a + b


def test_multi_turn_rollout_is_token_exact_and_masked():
    from palingenesis.opd.orchestrator import PublishedWeights
    from palingenesis.opd.teachers import end_of_turn_id
    from palingenesis.rl.chat import ChatFormat
    from palingenesis.rl.data import PromptSampler
    from palingenesis.rl.env import EnvPool, ToolEnv
    from palingenesis.rl.pipeline import RLPipeline
    from palingenesis.rl.rewards import resolve_rewards

    tok = tokenizer("Qwen/Qwen3-0.6B")
    kwargs = {"enable_thinking": False}
    eot = end_of_turn_id(tok, kwargs)
    chat = ChatFormat(tok, eot, kwargs)
    script = [
        'Let me add.\n<tool_call>\n{"name": "add", "arguments": {"a": 2, "b": 3}}\n</tool_call>',
        "The sum is \\boxed{5}.",
    ]
    engine = ScriptedEngine(tok, eot, script)
    config = RLConfig()
    for key, value in {
        "model.policy": "x",
        "model.chat_template_kwargs": kwargs,
        "env.type": "tools",
        "env.tools": ["tests.test_rl:add"],
        "rollout.group_size": 2,
        "rollout.batch_prompts": 2,
        "rollout.max_new_tokens": 64,
        "rollout.max_model_len": 4096,
    }.items():
        config.set(key, value)
    rows = [{"prompt": "What is 2 + 3?", "answer": "5"}, {"prompt": "What is 2 + 3 really?", "answer": "5"}]
    pool = EnvPool(lambda: ToolEnv([add]))
    pipeline = RLPipeline(
        tok,
        chat,
        engine,
        PublishedWeights(torch.nn.Linear(1, 1)),
        config,
        PromptSampler(rows),
        resolve_rewards({"m": SimpleNamespace(fn="math", weight=1.0, args={})}),
        pool,
        None,
        (eot,),
    )
    try:
        groups = pipeline._await(pipeline._eval(rows, 1.0))
    finally:
        pipeline.close()
    # close() releases its threads (many runs in one process, e.g. a notebook, must not pile them up)
    assert pipeline.loop.is_closed() and not pipeline.loop_thread.is_alive()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and any(
        th.name.startswith(("pgs-generate", "pgs-rl-rollouts")) for th in threading.enumerate()
    ):
        time.sleep(0.05)
    assert not [th.name for th in threading.enumerate() if th.name.startswith(("pgs-generate", "pgs-rl-rollouts"))]
    t = groups[0][0]
    assert t.finish == "stop" and t.turns == 2 and t.tool_calls == 1 and t.tool_errors == 0
    assert t.rewards == {"m": 1.0} and t.reward == 1.0
    assert [m["role"] for m in t.messages] == ["user", "assistant", "tool", "assistant"]
    assert t.messages[2]["content"] == "5"
    sampled = [tok for tok, m in zip(t.tokens, t.mask) if m]
    assert tok.decode(sampled).count("<|im_end|>") == 2  # both turns, trained
    context = tok.decode([tok_ for tok_, m in zip(t.tokens, t.mask) if not m])
    assert "<tool_response>\n5\n</tool_response>" in context and "boxed" not in context
    assert all(lp == -0.25 for lp, m in zip(t.logprobs, t.mask) if m)
    assert engine.calls == [2, 2]  # both rollouts' turns batched into one engine call each


# ------------------------------------------------------------------ end to end


def tiny_policy(tmp_path):
    tok = tokenizer("Qwen/Qwen3-0.6B")
    torch.manual_seed(0)
    config = transformers.Qwen3Config(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=1024,
        tie_word_embeddings=True,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    transformers.Qwen3ForCausalLM(config).save_pretrained(tmp_path / "policy")
    tok.save_pretrained(tmp_path / "policy")
    return str(tmp_path / "policy")


@pytest.mark.parametrize("fsdp", [False, True], ids=["single", "fsdp2"])
def test_trainer_end_to_end_and_resume(tmp_path, fsdp, monkeypatch):
    from palingenesis.rl.trainer import TRAINER_STATE_FILE, RLTrainer

    rows = [{"prompt": f"What is {i} plus {i + 1}?", "answer": str(2 * i + 1)} for i in range(30)]
    (tmp_path / "data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def length(completion):  # dense, so a random policy's groups disagree
        return len(completion) / 40

    def make(steps, resume=""):
        config = RLConfig()
        for key, value in {
            "model.policy": tiny_policy(tmp_path),
            "model.use_liger_kernel": False,
            "model.chat_template_kwargs": {"enable_thinking": False},
            "data.dataset": str(tmp_path / "data.jsonl"),
            "data.eval_size": 3,
            "rollout.backend": "hf",
            "rollout.batch_prompts": 3,
            "rollout.group_size": 3,
            "rollout.max_new_tokens": 8,
            "rewards.m.fn": "math",
            "rewards.m.weight": 0.0,
            "train.output_dir": str(tmp_path / "run"),
            "train.steps": steps,
            "train.learning_rate": 1e-3,
            "train.warmup_steps": 1,
            "train.save_steps": 2,
            "train.resume_from": resume,
            "train.fsdp": fsdp,
            # full activation checkpointing (the cpu_offload default) recomputes every layer
            "model.gradient_checkpointing": "full" if fsdp else "none",
            "loss.overlong_buffer": 2,
        }.items():
            config.set(key, value)
        return RLTrainer(config, rewards=[length])

    def local(p):  # FSDP2 parameters are DTensors; on one rank the local shard is the whole tensor
        p = p.detach()
        return p.to_local() if hasattr(p, "to_local") else p

    trainer = make(2)
    before = [local(p).clone() for p in trainer.model.parameters()]
    trainer.train()
    after = [local(p) for p in trainer.model.parameters()]
    assert any(not torch.equal(a, b) for a, b in zip(before, after))
    assert trainer.pipeline.batches == 2  # one batch per step: none generated after the last one
    assert (tmp_path / "run" / "step_2" / TRAINER_STATE_FILE).exists() and (tmp_path / "run" / "final").exists()

    resumed = make(3, resume="auto")
    assert resumed.start_step == 2 and resumed.weights.version == 2
    assert resumed.pipeline.batches == 2  # trajectory dumps continue the first leg's step numbers
    resumed.train()


def test_trainer_with_cmr_logs_and_corrects(tmp_path):
    """cmr.enabled in an RL run: the correction runs every step and the twins' common margin is held."""
    from palingenesis.cmr import CMRConfig, CommonModeRejection
    from palingenesis.rl.trainer import RLTrainer

    rows = [{"prompt": f"What is {i} plus {i + 1}?", "answer": str(2 * i + 1)} for i in range(30)]
    (tmp_path / "data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    tool = {
        "type": "function",
        "function": {
            "name": "add",
            "description": "Add two numbers",
            "parameters": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}},
        },
    }
    twins = [
        {
            "pos": {"messages": [{"role": "user", "content": f"Add {i} and {i}."}], "tools": [tool]},
            "neg": {"messages": [{"role": "user", "content": f"Add {i} and {i}."}], "tools": []},
        }
        for i in range(6)
    ]
    (tmp_path / "twins.jsonl").write_text("".join(json.dumps(r) + "\n" for r in twins))
    config = RLConfig()
    for key, value in {
        "model.policy": tiny_policy(tmp_path),
        "model.use_liger_kernel": False,
        "model.chat_template_kwargs": {"enable_thinking": False},
        "data.dataset": str(tmp_path / "data.jsonl"),
        "data.eval_size": 3,
        "rollout.backend": "hf",
        "rollout.batch_prompts": 3,
        "rollout.group_size": 3,
        "rollout.max_new_tokens": 8,
        "train.output_dir": str(tmp_path / "run"),
        "train.steps": 2,
        "train.learning_rate": 1e-3,
        "train.warmup_steps": 1,
        "train.eval_every": 0,
        "model.gradient_checkpointing": "none",
        "cmr.enabled": True,
        "cmr.families": {"t": str(tmp_path / "twins.jsonl")},
        "cmr.pairs_per_refresh": 6,
    }.items():
        config.set(key, value)
    trainer = RLTrainer(config, rewards=[lambda completion: len(completion) / 40])
    probe = CommonModeRejection(
        CMRConfig(enabled=True, families={"t": str(tmp_path / "twins.jsonl")}),
        trainer.model,
        trainer.tok,
        list(trainer._trainable()),
        trainer.device,
    )
    before = probe.evaluate(probe.twins["t"])["common"]
    logged = []
    trainer._log = lambda kind, m, step: logged.append((kind, m))
    trainer.train()
    steps = [m for kind, m in logged if kind == "step"]
    assert steps and all("cmr/component/t" in m for m in steps)
    assert abs(probe.evaluate(probe.twins["t"])["common"] - before) < 0.05


@pytest.mark.parametrize("multiplier,softcap", [(1.0, None), (0.5, 3.0)])
def test_fused_linear_logprobs_match_autograd(multiplier, softcap):
    from palingenesis.logits import PostProcessedHead

    torch.manual_seed(1)
    linear = torch.nn.Linear(16, 50, bias=False)
    head = PostProcessedHead(linear, multiplier, softcap) if softcap else linear
    hidden = torch.randn(23, 16, requires_grad=True)
    targets = torch.randint(0, 50, (23,))
    g = torch.randn(23)
    lp, ent = target_logprobs(hidden, head, targets, entropy=True)  # the fused linear path
    (lp * g).sum().backward()
    ours = hidden.grad.clone(), linear.weight.grad.clone()
    hidden.grad, linear.weight.grad = None, None
    logp = torch.log_softmax(head(hidden), -1)
    ref = logp.gather(1, targets[:, None]).squeeze(1)
    (ref * g).sum().backward()
    assert torch.allclose(lp, ref.detach(), atol=1e-5)
    assert torch.allclose(ent, -(logp.exp() * logp).sum(-1).detach(), atol=1e-5)
    assert torch.allclose(ours[0], hidden.grad, atol=1e-5) and torch.allclose(ours[1], linear.weight.grad, atol=1e-5)


@pytest.mark.parametrize("arch", ["gpt2", "qwen35_hybrid"])
def test_prompt_sharing_gives_the_same_gradients(arch):
    """A group's prompt forwarded once (tree forward/backward) or once per rollout: the same
    loss statistics and the same parameter gradients."""
    import random as _random

    from test_seco import MODELS

    from palingenesis.logits import output_head
    from palingenesis.rl.losses import LowPrecisionWeight
    from palingenesis.rl.parallel import Parallel
    from palingenesis.rl.trainer import RLTrainer

    def groups(seed):
        rng = _random.Random(seed)
        out = []
        for g in range(3):
            prompt = [rng.randrange(1, 90) for _ in range(rng.randint(5, 30))]
            group = []
            for _ in range(4):
                n = rng.randint(3, 25)
                t = Trajectory(
                    {},
                    g,
                    prompt,
                    [],
                    tokens=[rng.randrange(1, 90) for _ in range(n)],
                    mask=[rng.random() < 0.8 for _ in range(n)],
                    logprobs=[-rng.random() * 3 for _ in range(n)],
                )
                t.mask[0] = True
                t.reward = rng.random()
                group.append(t)
            out.append(group)
        return out

    results = []
    for sharing in ("off", "on"):
        trainer = object.__new__(RLTrainer)
        trainer.config = RLConfig()
        trainer.config.set("train.prompt_sharing", sharing)
        trainer.config.set("train.micro_tokens", 64)
        trainer.parallel, trainer.device, trainer.pad_id = Parallel(fsdp=False), "cpu", 0
        trainer.model = MODELS[arch]()
        trainer.head, trainer.head_weight = output_head(trainer.model), LowPrecisionWeight()
        metrics = trainer._train_step(groups(0))
        grads = [p.grad.clone() for p in trainer.model.parameters() if p.grad is not None]
        results.append((metrics, grads))
    (plain, plain_grads), (tree, tree_grads) = results
    for key in ("loss", "policy/abs_ratio_dev", "trained_tokens", "policy/entropy"):
        assert abs(plain[key] - tree[key]) <= 1e-6 * max(1.0, abs(plain[key])), (
            key,
            plain[key],
            tree[key],
        )  # fp32 log-probs
    assert len(plain_grads) == len(tree_grads)
    for a, b in zip(plain_grads, tree_grads):
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-8), (a - b).abs().max()


def test_kl_term_is_the_same_with_prompt_sharing():
    """The KL-to-reference term (loss.kl_coef > 0) on the plain path and on the prompt-sharing tree path: the same
    loss, KL statistic and gradients."""
    import random as _random

    from test_seco import MODELS

    from palingenesis.logits import output_head
    from palingenesis.rl.losses import LowPrecisionWeight
    from palingenesis.rl.parallel import Parallel
    from palingenesis.rl.trainer import RLTrainer

    class FakeReference:  # deterministic per-token reference log-probs from the trajectory's content
        def logprobs(self, trajectories):
            out = {}
            for t in trajectories:
                g = torch.Generator().manual_seed(hash(tuple(t.tokens)) % (2**31))
                out[id(t)] = -torch.rand(sum(t.mask), generator=g) * 3
            return out

    def groups(seed):
        rng = _random.Random(seed)
        out = []
        for g in range(3):
            prompt = [rng.randrange(1, 90) for _ in range(rng.randint(5, 30))]
            group = []
            for _ in range(4):
                n = rng.randint(3, 25)
                t = Trajectory(
                    {},
                    g,
                    prompt,
                    [],
                    tokens=[rng.randrange(1, 90) for _ in range(n)],
                    mask=[True] * n,
                    logprobs=[-rng.random() * 3 for _ in range(n)],
                )
                t.reward = rng.random()
                group.append(t)
            out.append(group)
        return out

    results = []
    for sharing in ("off", "on"):
        trainer = object.__new__(RLTrainer)
        trainer.config = RLConfig()
        trainer.config.set("train.prompt_sharing", sharing)
        trainer.config.set("train.micro_tokens", 64)
        trainer.config.set("loss.kl_coef", 0.1)
        trainer.parallel, trainer.device, trainer.pad_id = Parallel(fsdp=False), "cpu", 0
        torch.manual_seed(0)
        trainer.model = MODELS["gpt2"]()
        trainer.head, trainer.head_weight = output_head(trainer.model), LowPrecisionWeight()
        trainer.reference = FakeReference()
        metrics = trainer._train_step(groups(0))
        results.append((metrics, [p.grad.clone() for p in trainer.model.parameters() if p.grad is not None]))
    (plain, pg), (tree, tg) = results
    assert plain["policy/kl_ref"] > 0
    for key in ("loss", "policy/kl_ref"):
        assert abs(plain[key] - tree[key]) <= 1e-5 * max(1.0, abs(plain[key])), (key, plain[key], tree[key])
    for a, b in zip(pg, tg):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-7), (a - b).abs().max()


def test_checkpoint_named_parameters_takes_gathered_tensors():
    """The FSDP weight push passes full tensors gathered from the shards in place of the
    model's own (sharded) parameters."""
    from palingenesis.opd.rollout import checkpoint_named_parameters

    model = torch.nn.Sequential(torch.nn.Linear(2, 3))
    full = [(name, torch.full_like(p, 7.0)) for name, p in model.named_parameters()]
    pushed = dict(checkpoint_named_parameters(model, iter(full)))
    assert sorted(pushed) == sorted(name for name, _ in full)
    assert all(bool((t == 7.0).all()) for t in pushed.values())
    own = dict(checkpoint_named_parameters(model))
    assert torch.equal(own["0.weight"], model[0].weight.detach())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need CUDA")
@pytest.mark.parametrize("vocab", [248320, 1000])
@pytest.mark.parametrize("multiplier,softcap", [(1.0, None), (0.5, 30.0)])
def test_fused_head_kernels_match_the_pytorch_path(vocab, multiplier, softcap, monkeypatch):
    """The Triton vocabulary passes give the PyTorch expression's log-probs, entropies and
    gradients on the same bf16 GEMM logits."""
    from palingenesis.logits import PostProcessedHead
    from palingenesis.rl import head_kernels

    torch.manual_seed(0)
    linear = torch.nn.Linear(256, vocab, bias=False, device="cuda")
    head = PostProcessedHead(linear, multiplier, softcap) if softcap else linear
    hidden = (torch.randn(700, 256, device="cuda") * 2).to(torch.bfloat16).requires_grad_(True)
    targets = torch.randint(0, vocab, (700,), device="cuda")
    g = torch.randn(700, device="cuda")

    def run():
        hidden.grad, linear.weight.grad = None, None
        lp, ent = target_logprobs(hidden, head, targets, entropy=True)
        (lp * g).sum().backward()
        return lp.detach(), ent, hidden.grad.float(), linear.weight.grad.clone()

    fused = run()
    monkeypatch.setattr(head_kernels, "available", lambda t: False)
    reference = run()
    names = ("logprobs", "entropy", "grad hidden", "grad weight")
    for ours, ref, name in zip(fused[:2] + fused[3:], reference[:2] + reference[3:], names[:2] + names[3:]):
        err = float((ours - ref).abs().max() / ref.abs().max().clamp(min=1e-6))
        assert err < (1e-4 if name == "grad weight" else 1e-5), (name, err)  # fp32 sums of bf16 terms
    # the hidden gradient is bf16 in both paths: compare each with an fp64 computation
    h64, w64 = hidden.detach().double().requires_grad_(True), linear.weight.detach().to(torch.bfloat16).double()
    y = (h64 @ w64.T) * multiplier
    y = softcap * torch.tanh(y / softcap) if softcap else y
    (torch.log_softmax(y, -1).gather(1, targets[:, None]).squeeze(1) * g.double()).sum().backward()
    exact = h64.grad
    errors = [float((ours[2].double() - exact).abs().max() / exact.abs().max()) for ours in (fused, reference)]
    assert errors[0] <= 1.25 * errors[1] + 1e-4, errors


def test_master_weights_accumulate_in_fp32_and_publish():
    from palingenesis.rl.parallel import MasterWeights

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 1))
    model.register_buffer("freqs", torch.ones(3))  # buffers keep their dtype
    reference = [p.detach().clone() for p in model.parameters()]
    master = MasterWeights(model)
    assert all(p.dtype == torch.bfloat16 for p in model.parameters()) and model.freqs.dtype == torch.float32
    assert all(torch.equal(m, r) for m, r in zip(master.parameters(), reference))
    xs = [torch.randn(4, 8, dtype=torch.bfloat16) for _ in range(3)]
    expected = [torch.zeros_like(r) for r in reference]
    for x in xs:  # micro-batches: each bf16 gradient is added into the fp32 master gradient
        model(x).sum().backward()
        assert all(p.grad is None for p in model.parameters())
    for x in xs:
        grads = torch.autograd.grad(model(x).sum(), list(model.parameters()))
        expected = [e + g.float() for e, g in zip(expected, grads)]
    assert all(
        m.grad.dtype == torch.float32 and torch.allclose(m.grad, e) for m, e in zip(master.parameters(), expected)
    )
    opt = torch.optim.SGD(master.parameters(), lr=0.1)
    opt.step()
    master.publish()
    assert all(torch.equal(p, m.to(torch.bfloat16)) for p, m in zip(model.parameters(), master.parameters()))
    with master.fp32():  # a checkpoint saves the fp32 masters
        assert all(
            p.dtype == torch.float32 and torch.equal(p, m) for p, m in zip(model.parameters(), master.parameters())
        )
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())


def test_master_weights_transfers_fp32_storage_without_aliasing():
    from palingenesis.rl.parallel import MasterWeights

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 4))
    orig_ptrs = [p.data.data_ptr() for p in model.parameters()]
    master = MasterWeights(model, dtype=torch.bfloat16)
    # Ownership of fp32 storage transferred directly to master (no duplicate fp32 clone)
    assert [m.data.data_ptr() for m in master.parameters()] == orig_ptrs
    assert all(p.data.data_ptr() != m.data.data_ptr() for p, m in zip(model.parameters(), master.parameters()))
    with master.fp32():
        assert all(p.data.data_ptr() == m.data.data_ptr() for p, m in zip(model.parameters(), master.parameters()))
    assert all(p.data.data_ptr() != m.data.data_ptr() for p, m in zip(model.parameters(), master.parameters()))
    master.publish()
    assert all(p.data.data_ptr() != m.data.data_ptr() for p, m in zip(model.parameters(), master.parameters()))

    # Edge case: dtype == torch.float32 must still never alias p.data and m.data
    model_f32 = torch.nn.Linear(8, 4)
    master_f32 = MasterWeights(model_f32, dtype=torch.float32)
    assert all(p.data.data_ptr() != m.data.data_ptr() for p, m in zip(model_f32.parameters(), master_f32.parameters()))

    # Edge case: already-bf16 model creates distinct fp32 masters
    model_bf16 = torch.nn.Linear(8, 4, dtype=torch.bfloat16)
    master_bf16 = MasterWeights(model_bf16, dtype=torch.bfloat16)
    assert all(m.dtype == torch.float32 for m in master_bf16.parameters())
    assert all(p.dtype == torch.bfloat16 for p in model_bf16.parameters())
    assert all(
        p.data.data_ptr() != m.data.data_ptr() for p, m in zip(model_bf16.parameters(), master_bf16.parameters())
    )


@pytest.mark.parametrize("softcap,mult", [(None, 1.0), (30.0, 1.0), (None, 0.5)])
@pytest.mark.parametrize("zero_mode", ["partial", "all_zero", "none_zero"])
def test_linear_target_logprobs_zero_grad_compaction_and_weight_dtype(softcap, mult, zero_mode):
    from palingenesis.opd.fused_rkl import Head
    from palingenesis.rl.losses import _LinearTargetLogProbs

    torch.manual_seed(0)
    n_tok, hidden_dim, vocab = 19, 16, 47
    head_ref = torch.nn.Linear(hidden_dim, vocab, bias=False, dtype=torch.float32)
    head_opt = torch.nn.Linear(hidden_dim, vocab, bias=False, dtype=torch.float32)
    head_opt.weight.data.copy_(head_ref.weight.data)
    h_ref = torch.randn(n_tok, hidden_dim, dtype=torch.float32, requires_grad=True)
    h_opt = h_ref.detach().clone().requires_grad_(True)
    targets = torch.randint(0, vocab, (n_tok,))
    g = torch.randn(n_tok, dtype=torch.float32)
    if zero_mode == "partial":
        g[::2] = 0.0
    elif zero_mode == "all_zero":
        g.zero_()

    z = (h_ref @ head_ref.weight.T) * mult
    if softcap:
        z = softcap * torch.tanh(z / softcap)
    lp_ref = z.gather(1, targets[:, None]).squeeze(1) - z.logsumexp(-1)
    lp_ref.backward(g)

    head = Head(head_opt.weight, mult, softcap or 0.0)
    lp_opt, _ = _LinearTargetLogProbs.apply(h_opt, head_opt.weight, targets, head, head_opt.weight.detach(), 5, False)
    lp_opt.backward(g)

    torch.testing.assert_close(lp_opt, lp_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h_opt.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(head_opt.weight.grad, head_ref.weight.grad, atol=1e-5, rtol=1e-5)
    assert head_opt.weight.grad.dtype == torch.float32

    # Verify bf16 weight produces bf16 grad_weight directly
    head_bf16 = torch.nn.Linear(hidden_dim, vocab, bias=False, dtype=torch.bfloat16)
    h_bf16 = h_ref.detach().to(torch.bfloat16).requires_grad_(True)
    head_b = Head(head_bf16.weight, mult, softcap or 0.0)
    lp_b, _ = _LinearTargetLogProbs.apply(
        h_bf16, head_bf16.weight, targets, head_b, head_bf16.weight.detach(), 5, False
    )
    lp_b.backward(g)
    assert head_bf16.weight.grad.dtype == torch.bfloat16
    assert h_bf16.grad.dtype == torch.bfloat16
    if zero_mode == "all_zero":
        assert torch.count_nonzero(h_bf16.grad) == 0 and torch.count_nonzero(head_bf16.weight.grad) == 0


def test_eight_bit_optimizers_refuse_a_tiny_eps():
    config = RLConfig()
    for key, value in {"model.policy": "x", "data.dataset": "d.jsonl", "rewards.m.fn": "math"}.items():
        config.set(key, value)
    config.set("train.optimizer", "adamw8bit")
    config.validate()  # auto eps
    config.set("train.adam_eps", 1e-15)
    with pytest.raises(RLConfigError, match="explode"):
        config.validate()


class _StreamingEngine:
    """A streaming engine whose requests take `len(prompt)` steps: short turns finish first."""

    def __init__(self):
        self.live, self.added, self.version = {}, [], 0

    def stream_add(self, request_id, prompt, max_new_tokens, temperature, n):
        self.added.append((tuple(prompt), n))
        self.live[request_id] = [len(prompt), prompt, n]

    def stream_pending(self):
        return bool(self.live)

    def stream_step(self):
        import time

        from palingenesis.opd.rollout import Rollout

        time.sleep(0.001)  # a decode step
        if any(p[1] == [666] for p in self.live.values()):
            raise RuntimeError("engine failure")
        done = []
        for request_id, state in list(self.live.items()):
            state[0] -= 1
            if state[0] <= 0:
                del self.live[request_id]
                done.append((request_id, [Rollout(state[1][:1] * (k + 1), [-0.5], "stop", 0) for k in range(state[2])]))
        return done


def test_streaming_generation_resolves_each_turn_when_it_finishes():
    import time

    from palingenesis.rl.generation import GenerationClient

    engine = _StreamingEngine()
    client = GenerationClient(engine)

    async def main():
        order = []

        async def ask(prompt):
            out = await client.generate(prompt, 8, 1.0)
            order.append(len(prompt))
            return out

        # a long request does not hold back a short one (no lockstep between calls)
        long_task = asyncio.create_task(ask([1] * 400))
        await asyncio.sleep(0.01)
        short = await ask([2] * 3)
        assert order == [3] and not long_task.done()
        await long_task
        # identical requests arriving together become one request with n samples
        engine.added.clear()
        outs = await asyncio.gather(*(client.generate([7, 7], 8, 1.0) for _ in range(4)))
        assert engine.added == [((7, 7), 4)] and sorted(len(o.ids) for o in outs) == [1, 2, 3, 4]
        # an engine failure reaches the waiting trajectories
        with pytest.raises(RuntimeError, match="engine failure"):
            await client.generate([666], 8, 1.0)
        return short

    start = time.time()
    assert asyncio.run(main()).ids == [2]
    client.close()
    assert not client.thread.is_alive() and time.time() - start < 10


# --------------------------------------------------------------------- run diagnostics (KL, pass@k, families)


def test_kl_k3_and_row_family():
    from palingenesis.rl.pipeline import row_family
    from palingenesis.rl.reference import kl_k3

    lp = torch.tensor([-1.0, -2.0, -0.5])
    assert torch.allclose(kl_k3(lp, lp), torch.zeros(3))
    assert (kl_k3(lp, torch.tensor([-1.5, -1.0, -3.0])) > 0).all()
    keys = ["vtask.vtype", "task"]
    assert row_family({"task": "vtask", "vtask": {"vtype": "mc_math"}}, keys) == "mc_math"
    assert row_family({"task": "vtask", "vtask": json.dumps({"vtype": "fmt_list"})}, keys) == "fmt_list"  # JSON string
    assert row_family({"task": "agent"}, keys) == "agent" and row_family({}, keys) == "other"


def test_outcome_stats_cover_every_group_and_family():
    """pass@1 / pass@G / reward_all over all finished groups (not only the informative ones that train)."""
    from types import SimpleNamespace

    from palingenesis.rl.pipeline import RLPipeline

    def traj(family, reward):
        return Trajectory(
            row={"task": family},
            group=0,
            prompt_ids=[1],
            messages=[],
            tokens=[5, 6],
            mask=[True, True],
            logprobs=[-0.5, -1.5],
            reward=reward,
        )

    groups = [[traj("a", 1.0), traj("a", 1.0)], [traj("a", 0.0), traj("a", 0.0)], [traj("b", 1.0), traj("b", 0.0)]]
    fake = SimpleNamespace(
        config=SimpleNamespace(
            data=SimpleNamespace(success_threshold=0.5, metrics_key=["task"]),
            rollout=SimpleNamespace(group_size=2),
            loss=SimpleNamespace(pass_k=1),
        ),
        sampler=SimpleNamespace(queue_on=True),
    )
    for t in groups[1]:
        t.info["revisit"] = True  # served from the retry queue
    out = RLPipeline._outcome_stats(fake, groups)
    assert out["outcome/pass@1"] == 0.5 and out["outcome/pass@2"] == 2 / 3 and out["outcome/surprisal"] == 1.0
    assert out["outcome/pass@1_fresh"] == 0.75 and out["outcome/pass@1_revisit"] == 0.0
    assert out["family/a/pass@1"] == 0.5 and out["family/a/pass@2"] == 0.5 and out["family/b/pass@2"] == 1.0


def test_trainer_logs_kl_to_reference_and_families(tmp_path):
    from palingenesis.rl.trainer import RLTrainer

    rows = [
        {"prompt": f"What is {i} plus {i + 1}?", "answer": str(2 * i + 1), "kind": "odd" if i % 2 else "even"}
        for i in range(20)
    ]
    (tmp_path / "data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    config = RLConfig()
    for key, value in {
        "model.policy": tiny_policy(tmp_path),
        "model.use_liger_kernel": False,
        "model.chat_template_kwargs": {"enable_thinking": False},
        "data.dataset": str(tmp_path / "data.jsonl"),
        "data.metrics_key": ["kind"],
        "data.success_threshold": 0.3,
        "rollout.backend": "hf",
        "rollout.batch_prompts": 3,
        "rollout.group_size": 3,
        "rollout.max_new_tokens": 8,
        "rewards.m.fn": "math",
        "rewards.m.weight": 0.0,
        "train.output_dir": str(tmp_path / "run"),
        "train.steps": 2,
        "train.learning_rate": 1e-3,
        "train.warmup_steps": 1,
        "loss.kl_ref": "start",
        "loss.kl_coef": 0.1,
        "loss.kl_ref_reset": 1,
    }.items():
        config.set(key, value)
    trainer = RLTrainer(config, rewards=[lambda completion: len(completion) / 40])
    logged = []
    trainer._log = lambda kind, metrics, step: logged.append((kind, dict(metrics)))
    trainer.train()
    steps = [m for kind, m in logged if kind == "step"]
    assert steps and all("policy/kl_ref" in m and m["policy/kl_ref"] >= 0 for m in steps)
    assert all("outcome/pass@1" in m and "outcome/pass@3" in m for m in steps)
    assert any(k.startswith("family/odd/") or k.startswith("family/even/") for k in steps[0])
    # a reset every step: the reference equals the policy after the last step
    ref = dict(trainer.reference.model.named_parameters())
    for name, p in trainer.model.named_parameters():
        assert torch.allclose(ref[name].float(), p.detach().float(), atol=1e-2), name


@pytest.mark.parametrize("kind", ["reinforce", "ipo"])
def test_trainer_switches_objective_and_baseline(tmp_path, kind):
    from palingenesis.rl.trainer import RLTrainer

    rows = [{"prompt": f"What is {i} plus {i + 1}?", "answer": str(2 * i + 1)} for i in range(20)]
    (tmp_path / "data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    config = RLConfig()
    for key, value in {
        "model.policy": tiny_policy(tmp_path),
        "model.use_liger_kernel": False,
        "model.chat_template_kwargs": {"enable_thinking": False},
        "data.dataset": str(tmp_path / "data.jsonl"),
        "rollout.backend": "hf",
        "rollout.batch_prompts": 3,
        "rollout.group_size": 3,
        "rollout.max_new_tokens": 8,
        "rewards.m.fn": "math",
        "rewards.m.weight": 0.0,
        "train.output_dir": str(tmp_path / "run"),
        "train.steps": 2,
        "train.learning_rate": 1e-3,
        "train.warmup_steps": 1,
        "train.save_final": False,
        "loss.type": kind,
        "loss.baseline": "leave_one_out",
        "loss.advantage_std": "none",
    }.items():
        config.set(key, value)
    trainer = RLTrainer(config, rewards=[lambda completion: len(completion) / 40])
    before = [p.detach().clone() for p in trainer.model.parameters()]
    logged = []
    trainer._log = lambda kind, metrics, step: logged.append((kind, dict(metrics)))
    trainer.train()
    steps = [m for kind, m in logged if kind == "step"]
    assert len(steps) == 2 and all(m["trained_sequences"] > 0 and m["grad_norm"] > 0 for m in steps)
    assert any(not torch.equal(a, b.detach()) for a, b in zip(before, trainer.model.parameters()))
    # on-policy: every batch was sampled by the weights that train on it, so the ratio reinforce leaves out is 1
    assert all(m["staleness"] == 0 and m["policy/abs_ratio_dev"] < 1e-3 and m["policy/clipped"] == 0 for m in steps)


def test_kl_options_are_validated():
    config = RLConfig()
    config.set("loss.kl_coef", 0.1)
    config.set("data.dataset", "x.jsonl")
    with pytest.raises(RLConfigError, match="kl_ref"):
        config.validate(python_rewards=True)


@pytest.mark.parametrize("sharing", ["off", "on"])
def test_trained_policy_is_the_sampled_one_at_any_temperature(sharing):
    """vLLM samples and reports behaviour log-probs at rollout.temperature; the trainer must score logits / T, so
    on-policy importance ratios are exactly 1 (they were not before: an unscaled policy against a scaled sampler)."""
    import random as _random

    from test_seco import MODELS

    from palingenesis.logits import final_hidden_states, output_head
    from palingenesis.rl.losses import LowPrecisionWeight
    from palingenesis.rl.parallel import Parallel
    from palingenesis.rl.trainer import RLTrainer

    temperature = 0.7
    model = MODELS["gpt2"]()
    head = output_head(model)

    def behaviour(prompt, tokens):  # log-probs of the scaled distribution, as vLLM's processed_logprobs
        with torch.no_grad():
            ids = torch.tensor([prompt + tokens[:-1]])
            logits = head(final_hidden_states(model, ids, None))[0, len(prompt) - 1 :] / temperature
            return torch.log_softmax(logits.double(), -1).gather(1, torch.tensor(tokens)[:, None]).squeeze(1).tolist()

    rng = _random.Random(0)
    groups = []
    for g in range(2):
        prompt = [rng.randrange(1, 90) for _ in range(8)]
        group = []
        for _ in range(3):
            tokens = [rng.randrange(1, 90) for _ in range(6)]
            t = Trajectory({}, g, prompt, [], tokens=tokens, mask=[True] * 6, logprobs=behaviour(prompt, tokens))
            t.reward = rng.random()
            group.append(t)
        groups.append(group)

    def ratio_dev(inv_t):
        trainer = object.__new__(RLTrainer)
        trainer.config = RLConfig()
        trainer.config.set("train.prompt_sharing", sharing)
        trainer.parallel, trainer.device, trainer.pad_id = Parallel(fsdp=False), "cpu", 0
        trainer.model, trainer.head, trainer.head_weight = model, head, LowPrecisionWeight()
        trainer.inv_temperature = inv_t
        model.zero_grad()
        return trainer._train_step(groups)["policy/abs_ratio_dev"]

    assert ratio_dev(1.0 / temperature) < 1e-5  # the trained policy is the sampled one
    assert ratio_dev(1.0) > 1e-2  # the old behaviour: unscaled policy vs scaled sampler


def test_group_shaping_hook_sees_the_scored_group_before_the_overlong_penalty(tmp_path):
    from palingenesis.rl.pipeline import RLPipeline

    (tmp_path / "shaping.py").write_text(
        "def shorter_wins(trajectories, row):\n"
        "    best = min(len(t.messages[-1]['content']) for t in trajectories if t.reward > 0)\n"
        "    for t in trajectories:\n"
        "        if t.reward > 0 and len(t.messages[-1]['content']) > best:\n"
        "            t.rewards['len'] = -0.1\n"
        "            t.reward -= 0.1\n"
        "\n"
        "def broken(trajectories, row):\n"
        "    trajectories[0].reward = 99.0\n"
        "    raise RuntimeError('boom')\n"
    )

    class Exact:
        name, weight = "exact", 1.0

        async def score(self, samples):
            return [None if s["completion"] == "skip" else float(s["completion"].startswith("4")) for s in samples]

    def run(fn):
        config = RLConfig()
        config.set("loss.group_shaping", f"{tmp_path / 'shaping.py'}:{fn}")
        config.set("loss.overlong_buffer", 2)
        config.set("rollout.max_new_tokens", 8)
        pipe = RLPipeline.__new__(RLPipeline)
        pipe.config, pipe.rewards, pipe.env_pool, pipe.sandbox = config, [Exact()], None, None
        pipe.group_shaping = __import__("palingenesis.rl.rewards", fromlist=["x"]).load_object(
            config.loss.group_shaping
        )
        group = []
        for text, n in [("4", 2), ("4, since 2+2", 7), ("5", 2), ("skip", 2)]:
            t = Trajectory(
                {"prompt": "2+2?"},
                0,
                [1],
                [{"role": "assistant", "content": text}],
                tokens=[1] * n,
                mask=[True] * n,
                finish="stop",
            )
            t.info["prompt"] = "2+2?"
            group.append(t)
        asyncio.run(pipe._score(group, [None] * len(group)))
        return group

    short, long, wrong, skipped = run("shorter_wins")
    assert short.reward == 1.0 and wrong.reward == 0.0 and "len" not in short.rewards
    # the shaping term, then the overlong penalty (7 of 8 tokens: one token into the 2-token buffer)
    assert long.rewards["len"] == -0.1 and long.rewards["overlong"] == -0.5 and abs(long.reward - 0.4) < 1e-9
    assert not skipped.scored and "len" not in skipped.rewards
    short, long, wrong, _ = run("broken")  # a failing function leaves the rewards as scored
    assert short.reward == 1.0 and abs(long.reward - 0.5) < 1e-9


def test_think_skip_forces_a_closed_think_trained_with_the_forcing_probability():
    from palingenesis.opd.teachers import end_of_turn_id
    from palingenesis.rl.chat import ChatFormat
    from palingenesis.rl.generation import Generation
    from palingenesis.rl.pipeline import RLPipeline

    tok = tokenizer("Qwen/Qwen3.5-0.8B")
    kwargs = {"enable_thinking": True}
    answer = tok.encode("4", add_special_tokens=False)
    seen = []

    class Client:
        def enter(self):
            pass

        def exit(self):
            pass

        async def generate(self, prompt_ids, room, temperature):
            seen.append(prompt_ids)
            return Generation(answer + [eot], [-0.1] * (len(answer) + 1), "stop", 3)

    eot = end_of_turn_id(tok, kwargs)
    config = RLConfig()
    config.set("rollout.think_skip", 0.25)
    pipe = RLPipeline.__new__(RLPipeline)
    pipe.tok, pipe.chat, pipe.client, pipe.config = tok, ChatFormat(tok, eot, kwargs), Client(), config
    pipe.env_pool, pipe.stop_ids, pipe.rollout_start, pipe.reported_errors = None, {eot}, 0.0, set()

    async def rollouts(row):
        return [await pipe._trajectory(row, 0, 1.0, True, skip) for skip in (True, False)]

    (t, _), (free, _) = asyncio.run(rollouts({"prompt": "2+2?"}))
    prefix = tok.encode("</think>\n\n", add_special_tokens=False)
    assert t.info["think_skip"] and t.tokens[: len(prefix)] == prefix and seen[0] == t.prompt_ids + prefix
    assert t.forced == [0] and t.mask[: len(prefix)] == [True] + [False] * (len(prefix) - 1)
    assert abs(t.logprobs[0] - math.log(0.25)) < 1e-9 and t.messages[-1]["content"] == "4"
    assert t.messages[-1].get("reasoning_content") is None
    assert not free.forced and "think_skip" not in free.info and free.tokens == answer + [eot]
    # a non-thinking row is left alone
    (t, _), _ = asyncio.run(rollouts({"prompt": "2+2?", "chat_template_kwargs": {"enable_thinking": False}}))
    assert not t.forced and "think_skip" not in t.info

    # the forced token's ratio is an intended importance weight: out of the sequence mask, still in the gradient
    loss_config = RLLossConfig(seq_mask=0.1)
    lp = torch.tensor([math.log(0.1), -0.2, -0.3])
    behaviour = torch.tensor([math.log(0.25), -0.2, -0.3])
    seq, seq_len, adv = torch.zeros(3, dtype=torch.long), torch.tensor([3.0]), torch.ones(3)
    for forced, kept in ((None, False), (torch.tensor([True, False, False]), True)):
        x = lp.clone().requires_grad_(True)
        loss, stats = policy_loss(x, behaviour, adv, torch.ones(3), seq, 1, seq_len, loss_config, forced)
        loss.backward()
        assert (stats["seq_masked"] == 0) == kept
    assert abs(x.grad[0] + 0.4) < 1e-6 and stats["ratio_max"] == 1.0  # -ratio x A, ratio 0.1 / 0.25


def test_zero_variance_groups_are_kept_only_for_batches_that_dump():
    """The dropped groups of a batch are held only when logging.dump_trajectories writes that batch."""
    from palingenesis.rl.pipeline import RLPipeline

    config = RLConfig()
    config.set("logging.dump_trajectories", 2)
    config.set("rollout.max_refill", 4.0)
    pipe = RLPipeline.__new__(RLPipeline)
    pipe.config, pipe.env_pool, pipe.carry, pipe.continuing, pipe.drop_rate = config, None, [], set(), 0.0
    pipe._metrics_executor = None  # as __init__ sets it (the behaviour metrics' thread, started on first use)
    pipe.weights = SimpleNamespace(version=0)
    pipe.sampler = SimpleNamespace(draw=lambda version: (0, {}))
    pipe._group_stats = pipe._outcome_stats = lambda trajectories: {}
    flip = iter(range(1000))

    async def group(index, row, temperature, size, training, revisit=False):
        rewards = [0.0, 1.0] if next(flip) % 2 else [1.0, 1.0]  # informative, zero-variance, ...
        return [SimpleNamespace(reward=r, scored=True, trained=True, rewards={}, sampled_tokens=1) for r in rewards]

    pipe._group = group
    held = []
    for batches in range(4):  # run() bumps the counter after collecting: batches 2 and 4 are dumped
        pipe.batches, pipe.dropped = batches, []
        kept, _ = asyncio.run(pipe._collect(2, 1.0))
        assert len(kept) == 2
        held.append(len(pipe.dropped))
    assert held[0] == held[2] == 0 and held[1] > 0 and held[3] > 0


def test_eval_reports_per_family_metrics_on_the_fixed_rows():
    import threading

    from palingenesis.rl.pipeline import RLPipeline

    config = RLConfig()
    config.set("data.metrics_key", ["source"])
    pipe = RLPipeline.__new__(RLPipeline)
    pipe.config, pipe.env_pool, pipe.lock = config, None, threading.RLock()
    pipe.weights = SimpleNamespace(sync=lambda engine: None)
    pipe.engine = SimpleNamespace(wake=lambda: None, sleep=lambda: None)
    pipe.client = SimpleNamespace(paused=threading.Lock)

    def traj(source, reward, n):
        t = Trajectory({"source": source}, 0, [1], [], tokens=[1] * n, mask=[True] * n, finish="stop")
        t.reward = reward
        return t

    groups = [[traj("math", 1.0, 10)], [traj("math", 0.0, 30)], [traj("chat", 0.8, 5)], [traj("chat", 0.2, 5)]]
    pipe._await = lambda coro: (coro.close(), groups)[1]
    out = pipe.evaluate([{}] * 4, 0.7)
    assert out["family/math/reward"] == 0.5 and out["family/math/completion_len"] == 20 and out["family/math/n"] == 2
    assert out["family/chat/pass@1"] == 0.5  # success_threshold 0.5: 0.8 passes, 0.2 does not
    assert "reward" in out


def test_eval_subset_is_a_fixed_sample_covering_the_whole_file():
    from palingenesis.rl.trainer import _eval_subset

    rows = [{"i": i, "source": "old" if i < 90 else "new"} for i in range(100)]
    a, b = _eval_subset(rows, 50, 0), _eval_subset(rows, 50, 0)
    assert a == b and len(a) == 50 and [r["i"] for r in a] == sorted(r["i"] for r in a)
    assert any(r["source"] == "new" for r in a)  # a head slice would drop the appended family
    assert _eval_subset(rows, 0, 0) == rows and _eval_subset(rows, 200, 0) == rows


def test_prompt_sampler_retry_queue():
    import pickle

    from palingenesis.rl.data import PromptSampler

    rows = [{"prompt": f"p{i}"} for i in range(10)]
    a, b = PromptSampler(rows, seed=1), PromptSampler(rows, seed=1, revisit_after_steps=0)
    for step in range(25):  # with the queue off, observe(..., solved) changes nothing in the draw order
        ia, ib = a.draw()[0], b.draw(step // 4)[0]
        assert ia == ib
        a.observe(ia, 0.0)
        b.observe(ib, 0.0, 0.0, step // 4)
    assert not b.pending and not b.in_flight

    # delays count policy versions: a failed row is due 3 versions after it was observed, however many draws pass
    s = PromptSampler(rows, seed=1, revisit_after_steps=3, revisit_max_failed=2, revisit_partial_after_steps=1)
    i0, _ = s.draw(0)
    s.observe(i0, 0.0, 0.0, 0)  # nothing solved: due at version 3
    assert s.pending[0][0] == 3 and not s.last_revisit
    early = [s.draw(v)[0] for v in (0, 0, 1, 1, 2, 2)]  # observed at once (draws do not move the clock)
    for i in early:
        s.observe(i, 1.0, 1.0)
    assert i0 not in early
    assert s.draw(3)[0] == i0 and s.last_revisit  # due at version 3
    s.observe(i0, 0.5, 0.25, 3)  # partly solved now: solved after a failure, back 1 version later
    assert i0 in s.solved_after_fail and s.first_solved[i0] == 3 and s.history[i0] == [(0, 0.0), (3, 0.25)]
    assert s.draw(3)[0] != i0  # not at the version it was served at
    assert s.draw(4)[0] == i0
    s.observe(i0, 0.0, 0.0, 4)  # failed again: the failed cap (2) still has room
    assert s.queued[i0][0] == 7
    j, _ = s.draw(4)
    s.observe(j, 1.0, 1.0, 4)  # fully solved: not queued
    k, _ = s.draw(4)
    s.observe(k, 0.9, 0.875, 4)  # near-solved (7/8): not queued either
    assert j not in s.queued and k not in s.queued
    m = s.metrics()
    assert m["sampler/rows_solved_after_fail"] == 1.0 and m["sampler/rows_failed_once"] == 1.0
    assert m["sampler/revisits_pending"] == 1.0 and m["sampler/revisits_served"] == 2.0
    t = PromptSampler(rows, seed=1, revisit_after_steps=3)
    t.load_state(pickle.loads(pickle.dumps(s.state())))
    assert (t.version, t.draws, t.pending, t.first_solved, t.solved_after_fail, t.history) == (
        s.version,
        s.draws,
        s.pending,
        s.first_solved,
        s.solved_after_fail,
        s.history,
    )
    s.in_flight.clear()  # the resumed sampler has no groups in flight
    assert [t.draw(v)[0] for v in (5, 6, 7, 7, 8, 8)] == [s.draw(v)[0] for v in (5, 6, 7, 7, 8, 8)]

    # separate caps: a failed row is retried revisit_max_failed times, a partly solved one revisit_max_partial times
    c = PromptSampler(rows, seed=3, revisit_after_steps=1, revisit_max_failed=1, revisit_max_partial=2)
    for v in range(4):
        c.observe(0, 0.0, 0.0, v)
        c.observe(1, 0.5, 0.5, v)
    assert (c.revisits_failed[0], c.revisits_partial[1]) == (1, 2)
    with pytest.raises(ValueError):
        PromptSampler(rows, revisit_after_steps=2, revisit_partial_after_steps=0)
    for share in (0.0, 1.5):
        with pytest.raises(ValueError):
            PromptSampler(rows, revisit_share=share)

    capped = PromptSampler(rows, seed=2, revisit_after_steps=1, revisit_max_failed=50, revisit_share=0.25)
    for step in range(40):  # every row fails every time, 4 draws a step: revisits take about a quarter of the draws
        drawn = [capped.draw(step)[0] for _ in range(4)]
        for i in drawn:
            capped.observe(i, 0.0, 0.0, step)
    assert 0.2 * capped.draws <= capped.served_revisits <= 0.25 * capped.draws + 1


def test_prompt_sampler_cooldown_never_repeats_a_row_at_one_version():
    from palingenesis.rl.data import PromptSampler

    rows = [{"prompt": f"p{i}"} for i in range(12)]
    s = PromptSampler(
        rows,
        seed=4,
        revisit_after_steps=1,
        revisit_partial_after_steps=1,
        revisit_max_failed=99,
        revisit_max_partial=99,
        revisit_share=1.0,
    )
    for version in range(60):  # 5 draws a step, the epoch rolls over mid-step, every group is partly solved
        drawn = [s.draw(version)[0] for _ in range(5)]
        assert len(set(drawn)) == 5, (version, drawn)  # neither the queue nor a new epoch repeats a row in a step
        for i in drawn:
            s.observe(i, 0.5, 0.5, version)
    assert s.served_revisits > 0 and s.cooldown_overrides == 0
    # a row still generating (drawn, not observed) is not served again at later versions either
    i, _ = s.draw(60)
    assert all(s.draw(61 + v)[0] != i for v in range(11))
    s.release(i)
    # fewer live rows than draws in a step: served anyway, counted
    tiny = PromptSampler(rows[:2], seed=0, revisit_after_steps=1)
    assert sorted(tiny.draw(0)[0] for _ in range(3)) in ([0, 0, 1], [0, 1, 1]) and tiny.cooldown_overrides == 1


def test_prompt_sampler_loads_old_states_and_skips_retired_revisits():
    from palingenesis.rl.data import PromptSampler

    rows = [{"prompt": f"p{i}"} for i in range(6)]
    old = PromptSampler(rows, seed=5)
    old.draw()
    legacy = {k: v for k, v in old.state().items() if k in ("rng", "retired", "order", "epoch")}  # before the queue
    s = PromptSampler(rows, seed=5, revisit_after_steps=2)
    s.load_state(legacy)
    assert s.order == old.order and not s.pending and not s.attempts and s.version == 0
    assert [s.draw(v)[0] for v in range(5)] == [old.draw()[0] for _ in range(5)]
    # the first queue's states (delays in draws, one revisit counter): entries are due at once, the counter covers both
    day_one = {**legacy, "draws": 9, "pending": [(12, 4)], "revisits": {"4": 1}, "attempts": {"4": 1}, "failed": [4]}
    s = PromptSampler(rows, seed=5, revisit_after_steps=2)
    s.load_state(day_one)
    assert s.revisits_failed == {4: 1} == s.revisits_partial and s.draw(0) == (4, rows[4])

    # retire_above with pending entries: a retired row is skipped at pop and never served again
    r = PromptSampler(rows, seed=6, retire_above=0.9, revisit_after_steps=1, revisit_max_failed=5)
    r.observe(2, 0.0, 0.0, 0)
    r.observe(3, 0.0, 0.0, 0)
    assert {i for _, _, i in r.pending} == {2, 3}
    r.observe(2, 1.0, None, 0)  # retired (e.g. a group without a judged share)
    served = [r.draw(1 + v // 5)[0] for v in range(30)]
    assert 2 not in served and 3 in served and r.metrics()["sampler/revisits_pending"] == 0.0


def test_sampler_counters_are_summed_over_ranks():
    from types import SimpleNamespace

    from palingenesis.rl.trainer import RLTrainer

    ranks = [
        {"sampler/rows_tried": 10.0, "sampler/rows_solved_after_fail": 2.0, "groups/verifier_failed": 1, "reward": 0.2},
        {"sampler/rows_tried": 30.0, "sampler/rows_solved_after_fail": 4.0, "groups/verifier_failed": 0, "reward": 0.4},
    ]
    trainer = RLTrainer.__new__(RLTrainer)
    trainer.parallel = SimpleNamespace(world=2, gather=lambda metrics: ranks)
    out = trainer._combine(ranks[0])
    assert out["sampler/rows_tried"] == 40.0 and out["sampler/rows_solved_after_fail"] == 6.0
    assert out["groups/verifier_failed"] == 1 and out["reward"] == pytest.approx(0.3)
    ranks[0]["policy/ratio_max"], ranks[1]["policy/ratio_max"] = 1.5, 4.0
    assert trainer._combine(ranks[0])["policy/ratio_max"] == 4.0  # a maximum over the batch, not a mean over ranks


# ------------------------------------------------- checkpoint save: memory, barriers


def _fake_dist(monkeypatch, world, calls, backend="gloo"):
    """torch.distributed as a process group of `world` would answer; barrier() and empty_cache()
    only record the call."""
    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: world)
    monkeypatch.setattr(dist, "get_backend", lambda group=None: backend)
    monkeypatch.setattr(dist, "barrier", lambda *a, **k: calls.append(("barrier", k)))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(("empty_cache", {})))


def test_barrier_is_skipped_on_one_process_and_names_the_device(monkeypatch):
    from palingenesis.distributed import barrier, release_cuda_memory

    calls = []
    _fake_dist(monkeypatch, 1, calls, backend="nccl")
    barrier()  # a group of one: no NCCL allocation at all
    assert calls == []
    _fake_dist(monkeypatch, 2, calls, backend="nccl")
    barrier()
    assert calls == [("barrier", {"device_ids": [3]})]  # the current device, not guessed from the rank
    calls.clear()
    _fake_dist(monkeypatch, 2, calls, backend="gloo")
    barrier()
    assert calls == [("barrier", {})]
    calls.clear()
    release_cuda_memory()
    assert calls == [("empty_cache", {})]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    release_cuda_memory()
    assert calls == [("empty_cache", {})]  # no CUDA: no call


@pytest.mark.parametrize("world", [1, 2])
def test_save_frees_gpu_memory_before_any_barrier_and_marks_the_checkpoint(tmp_path, monkeypatch, world):
    """RLTrainer.save on rank 0: the save's cached GPU blocks are released before the first barrier
    (several ranks), and on one process no barrier runs at all, so trainer_state.pt follows rank0.pt
    without a collective in between that could fail."""
    import random
    import threading

    import palingenesis.checkpoint as ckpt
    from palingenesis.rl.parallel import Parallel
    from palingenesis.rl.trainer import TRAINER_STATE_FILE, RLTrainer

    parallel = Parallel(fsdp=False)  # before CUDA is faked
    parallel.world, parallel.rank = world, 0
    calls = []
    _fake_dist(monkeypatch, world, calls)
    monkeypatch.setattr(ckpt, "_save_gathered_or_local", lambda model, tok, path, fsdp: path.mkdir(parents=True))
    trainer = object.__new__(RLTrainer)
    trainer.config = RLConfig()
    trainer.config.set("train.output_dir", str(tmp_path))
    trainer.parallel = parallel
    trainer.device = "cpu"
    trainer.pipeline, trainer.weights = SimpleNamespace(lock=threading.Lock()), SimpleNamespace(lock=threading.Lock())
    trainer.model, trainer.tok, trainer.master = torch.nn.Linear(2, 2), None, None
    trainer.opt = torch.optim.AdamW(trainer.model.parameters())
    trainer.sampler = SimpleNamespace(state=lambda: {})
    trainer.rng = random.Random(0)
    trainer.stale_groups, trainer.tracker = 0, SimpleNamespace(run_id=None)

    trainer.save("step_4", step=4)
    assert (tmp_path / "step_4" / "rank0.pt").exists() and (tmp_path / "step_4" / TRAINER_STATE_FILE).exists()
    names = [name for name, _ in calls]
    assert "empty_cache" in names
    if world == 1:
        assert "barrier" not in names
    else:
        assert names.index("empty_cache") < names.index("barrier")


class _FakeWandbRun:
    """Records wandb calls without a network: log() rows with their kwargs, define_metric() calls."""

    def __init__(self):
        self.logs, self.defined = [], []

    def log(self, row, **kwargs):
        self.logs.append((dict(row), kwargs))

    def define_metric(self, name, **kwargs):
        self.defined.append((name, kwargs))


@pytest.mark.parametrize("trainer_kind", ["rl", "opd"])
def test_wandb_logging_survives_a_resume_that_redoes_steps(trainer_kind):
    """A run that crashed after logging step 5 resumes from a step 2 checkpoint into the SAME
    wandb run and redoes steps 3..6. wandb drops every row logged with an explicit step= below
    its history step, so no call may pass step=: the training step rides in each row
    (train/global_step, as in palingenesis.logging.Tracker) and define_metric makes it the x-axis."""
    from palingenesis.logging import WANDB_STEP_METRIC, wandb_define_step_axis

    if trainer_kind == "rl":
        from palingenesis.rl.parallel import Parallel
        from palingenesis.rl.trainer import RLTrainer

        trainer = object.__new__(RLTrainer)
        trainer.parallel = Parallel(fsdp=False)
    else:
        from palingenesis.opd.trainer import OPDTrainer

        trainer = object.__new__(OPDTrainer)

    run = _FakeWandbRun()
    wandb_define_step_axis(run)  # what both trainers call right after wandb.init (resume or not)
    assert ("*", {"step_metric": WANDB_STEP_METRIC}) in run.defined
    assert ("eval/*", {"step_metric": WANDB_STEP_METRIC}) in run.defined
    assert (WANDB_STEP_METRIC, {}) in run.defined
    assert WANDB_STEP_METRIC == "train/global_step"

    from palingenesis.logging import Tracker

    trainer.tracker = Tracker.for_run(
        SimpleNamespace(use_wandb=False, use_trackio=False, trackers=[], project="p", run_name=""), {}, "", None
    )
    trainer.tracker._wandb = run  # what wandb.init returned
    for step in range(1, 6):  # the first life: steps 1..5, an eval at step 4
        trainer._log("step", {"loss": 1.0 / step}, step)
        if step == 4:
            trainer._log("eval", {"reward": 0.5}, step)
    for step in range(3, 7):  # the resumed life redoes 3..5 and goes on to 6
        trainer._log("step", {"loss": 0.5 / step}, step)
    trainer._log("eval", {"reward": 0.7}, 6)

    assert trainer.tracker._wandb is run and trainer.tracker._wandb_errors == 0, "a log call failed"
    assert all(kwargs == {} for _, kwargs in run.logs), "wandb.log must never get step="
    assert all(WANDB_STEP_METRIC in row for row, _ in run.logs)
    steps = [row[WANDB_STEP_METRIC] for row, _ in run.logs if "loss" in row]
    assert steps == [1, 2, 3, 4, 5, 3, 4, 5, 6]  # every redone step is logged, none dropped
    evals = [(row[WANDB_STEP_METRIC], row["eval/reward"]) for row, _ in run.logs if "eval/reward" in row]
    assert evals == [(4, 0.5), (6, 0.7)]
    assert not any("reward" in row for row, _ in run.logs), "eval metrics keep their eval/ prefix"


# ------------------------------------------------------- whitespace (leading space after RL)


def test_plain_prompt_boundary_is_token_stable_and_raw_whitespace_is_kept():
    """The plain-mode prompt ends with "</think>\\n\\n" (one token); an answer's first word is one token with or
    without a leading space, so the sampled ids survive a text round trip and no boundary merge changes what is
    trained. The space is visible only before the strips (parser, graders, chat template): raw_contents keeps it
    and the whitespace reward sees it."""
    from palingenesis.opd.teachers import end_of_turn_id
    from palingenesis.rl.chat import ChatFormat, encode_prompt, parse_assistant
    from palingenesis.rl.rewards import resolve_rewards, whitespace_defects

    tok = tokenizer("Qwen/Qwen3.5-0.8B")
    kwargs = {"enable_thinking": False}
    messages = [{"role": "user", "content": "hello"}]
    prompt = encode_prompt(tok, messages, None, kwargs)
    assert tok.decode(prompt).endswith("</think>\n\n") and tok.decode(prompt[-1:]) == "\n\n"
    for answer in ("Hello! How can I help?", " Hello! How can I help?"):
        joint = tok.encode(tok.decode(prompt) + answer, add_special_tokens=False)
        alone = tok.encode(answer, add_special_tokens=False)
        assert joint == prompt + alone  # no merge across the prompt / completion boundary
        assert tok.encode(tok.decode(alone), add_special_tokens=False) == alone  # stable round trip
    assert (
        len(tok.encode(" Hello", add_special_tokens=False)) == len(tok.encode("Hello", add_special_tokens=False)) == 1
    )

    plain = ChatFormat(tok, end_of_turn_id(tok, kwargs), kwargs)
    turn = parse_assistant(" Hello! How can I help?", plain)
    assert turn.content == "Hello! How can I help?" and turn.raw_content == " Hello! How can I help?"
    # the template trims too: rendered history (and every SFT target) can never show the space
    rendered = tok.apply_chat_template(messages + [turn.message()], tokenize=False, **kwargs)
    assert "\n\nHello!" in rendered

    thinking = plain.with_kwargs({"enable_thinking": True})
    turn = parse_assistant("reason\n</think>\n\n Mars has two moons.", thinking)
    assert turn.content == "Mars has two moons." and turn.raw_content == "\n\n Mars has two moons."
    assert parse_assistant("still thinking", thinking).raw_content == ""
    call = parse_assistant(" Running it.\n\n<tool_call>\n<function=f>\n</function>\n</tool_call>", plain)
    assert call.raw_content == " Running it.\n\n"

    assert whitespace_defects(["\n\n Mars has two moons."]) == ["leading_space"]
    assert whitespace_defects(["```python\ndef f():\n    return 1\n```"]) == []
    assert whitespace_defects(["Here:\n```python\n def f():\n```"]) == ["single_space_line"]
    assert whitespace_defects(["", "Done."]) == []  # a tool-call-only turn has no reply to check
    configured = {"fmt": SimpleNamespace(fn="whitespace", weight=0.2, args={})}
    (reward,) = resolve_rewards(configured, [])
    samples = [{"raw_contents": [" Hello!"], "prompt": []}, {"raw_contents": ["Hello!"], "prompt": []}]
    assert asyncio.run(reward.score(samples)) == [-1.0, 0.0] and reward.weight == 0.2


# ------------------------------------------------------- sampler/trainer agreement (precision, mismatch metrics)


def test_precision_options_are_validated():
    config = RLConfig()
    for key, value in {"model.policy": "m", "data.dataset": "d.jsonl", "rewards.m.fn": "math"}.items():
        config.set(key, value)
    assert config.rollout.ssm_state_dtype == "float32" and not config.rollout.fp32_head and config.validate() == []
    config.set("rollout.ssm_state_dtype", "bfloat16")
    assert any("ssm_state_dtype bfloat16" in w for w in config.validate())
    config.set("rollout.ssm_state_dtype", "float16")
    with pytest.raises(RLConfigError, match="ssm_state_dtype must be one of"):
        config.validate()
    config.set("rollout.ssm_state_dtype", "auto")
    config.set("rollout.fp32_head", True)
    config.validate()
    config.set("rollout.vllm_args", {"mamba_ssm_cache_dtype": "bfloat16", "hf_overrides": {"head_dtype": "model"}})
    with pytest.raises(RLConfigError, match="set rollout.ssm_state_dtype instead") as error:
        config.validate()
    assert "remove it from rollout.vllm_args" in str(error.value)
    config.set("rollout.vllm_args", {})
    config.set("rollout.backend", "hf")
    with pytest.raises(RLConfigError, match="hf backend generates with the trainer's model"):
        config.validate()
    config.set("rollout.backend", "vllm_server")
    config.set("rollout.url", "http://127.0.0.1:8000")
    assert any("--hf-overrides" in w for w in config.validate())


def test_precision_options_need_a_vllm_with_an_fp32_head(monkeypatch):
    from palingenesis.opd import rollout

    monkeypatch.setattr(rollout, "installed_vllm_version", lambda: (0, 25, 2))
    with pytest.raises(ValueError, match=r"vLLM >= 0\.26\.0.*0\.25\.2 is installed"):
        rollout.precision_options(True, "float32")
    assert rollout.precision_options(False, "bfloat16") == {"mamba_ssm_cache_dtype": "bfloat16"}
    monkeypatch.setattr(rollout, "installed_vllm_version", lambda: (0, 26, 0))
    options = rollout.precision_options(True, "auto", {"rope_theta": 1e6})
    assert options == {"hf_overrides": {"rope_theta": 1e6, "head_dtype": "float32"}}  # vLLM's choice of SSM dtype
    assert rollout.serve_flags(rollout.precision_options(True, "float32")) == [
        "--hf-overrides",
        '{"head_dtype": "float32"}',
        "--mamba-ssm-cache-dtype",
        "float32",
    ]


def test_gated_rms_norm_rounds_once_like_vllm(monkeypatch):
    """transformers' pure-torch gated RMSNorm (Qwen3.5) rounds to bf16 after the norm, after the weight and at the
    end; vLLM's RMSNormGated computes everything in fp32 and rounds once. The patched norm is bit-identical to
    vLLM's operations and is the correctly rounded fp32 result; the unpatched one is not."""
    import torch.nn.functional as F
    from transformers.models.qwen3_5 import modeling_qwen3_5

    from palingenesis.kernels import match_vllm_gated_norm

    def vllm_forward_static(x, z, weight, eps):  # vLLM 0.26 RMSNormGated.forward_static, norm_before_gate, silu
        x, weight, z = x.float(), weight.float(), z.float()
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        out = x * torch.rsqrt(variance + eps) * weight
        return (out * F.silu(z)).to(torch.bfloat16)

    torch.manual_seed(0)
    cls = modeling_qwen3_5.Qwen3_5RMSNormGated
    norm = cls(128, eps=1e-6).to(torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(1 + 0.3 * torch.randn(128))
    x = (torch.randn(512, 128) * 3).to(torch.bfloat16)
    z = (torch.randn(512, 128) * 2).to(torch.bfloat16)
    reference = vllm_forward_static(x.double(), z.double(), norm.weight.double(), 1e-6)  # fp64 math, one rounding
    vllm = vllm_forward_static(x, z, norm.weight, 1e-6)

    unpatched = norm(x, z)
    monkeypatch.setattr(cls, "forward", cls.forward)  # restored after the test
    assert match_vllm_gated_norm("qwen3_5") and not match_vllm_gated_norm("llama")
    patched = norm(x, z)
    assert patched.dtype == torch.bfloat16 and torch.equal(patched, vllm)
    assert (patched != reference).float().mean() < 0.01  # fp32 math: off the fp64 result only on rounding ties
    differs = (unpatched != vllm).float().mean()
    assert differs > 0.1, differs  # double rounding moves a large share of the outputs by one bf16 step or more
    error = lambda y: (y.double() - reference.double()).abs().mean()  # noqa: E731
    assert error(patched) < 0.5 * error(unpatched)
    # the gradient flows through the fp32 math
    xg = x.clone().requires_grad_()
    norm(xg, z).float().sum().backward()
    assert xg.grad is not None and torch.isfinite(xg.grad).all()


def test_mismatch_by_bucket_splits_by_position_and_policy_version():
    from palingenesis.rl.losses import mismatch_by_bucket, mismatch_metrics

    position = torch.tensor([0, 1023, 1024, 4095, 4096, 9000, 5])
    sampled_by = torch.tensor([0, 1, 0, -1, 1, 0, 0])
    log_ratio = torch.tensor([0.1, -0.2, 0.05, 0.3, -0.1, 0.02, 2.0])
    behaviour = torch.full((7,), -1.0)
    lp = behaviour + log_ratio
    forced = torch.tensor([False] * 6 + [True])  # a think-skip token: out of every bucket
    stats = mismatch_by_bucket(lp, behaviour, position, sampled_by, forced)
    k3 = log_ratio.exp() - 1 - log_ratio
    dev = (log_ratio.exp() - 1).abs()
    expected = {"pos_0_1k": [0, 1], "pos_1k_4k": [2, 3], "pos_4k_plus": [4, 5], "current": [0, 2, 5], "stale": [1, 4]}
    for name, idx in expected.items():
        assert stats[f"bucket_tokens/{name}"].item() == len(idx)
        assert torch.allclose(stats[f"mismatch_k3/{name}"], k3[idx].sum())
        assert torch.allclose(stats[f"abs_ratio_dev/{name}"], dev[idx].sum())
    metrics = mismatch_metrics({k: v.item() for k, v in stats.items()})
    assert metrics["policy/mismatch_k3/stale"] == pytest.approx(k3[[1, 4]].mean().item(), rel=1e-5)
    assert metrics["policy/stale_tokens"] == pytest.approx(2 / 5)  # the unknown token is in no version bucket
    empty = mismatch_by_bucket(lp[:2], behaviour[:2], position[:2], torch.tensor([-1, -1]))
    metrics = mismatch_metrics({k: v.item() for k, v in empty.items()})
    assert set(metrics) == {"policy/mismatch_k3/pos_0_1k", "policy/abs_ratio_dev/pos_0_1k"}  # empty buckets: no metric


def test_token_versions_follow_turns_and_partial_rollouts():
    from palingenesis.opd.rollout import Rollout, VLLMColocateRollout
    from palingenesis.rl.generation import _generation

    t = Trajectory({}, 0, [1, 2], [])
    t.append_forced([9, 8], -1.0)  # think-skip prefix: not sampled by any version
    t.append_generated([5, 6, 7], [-0.1] * 3, version=3, first_version=2)  # decoded across a weight update
    t.append_context([4, 4])
    t.append_generated([5], [-0.1], version=3)
    assert t.versions == [3, 3] and t.version == 3  # staleness keeps counting the finishing version
    assert t.token_versions() == [-1, -1, 2, 2, 2, -1, -1, 3]
    assert Trajectory({}, 0, [1], [], tokens=[5, 6], mask=[True, True]).token_versions() == [-1, -1]

    # the colocated engine remembers the version each streamed request started with
    engine = object.__new__(VLLMColocateRollout)
    engine.version, engine.started, engine.prompt_tokens, engine.cached_tokens = 2, {}, 0, 0
    engine.candidates = {}
    engine._params = lambda *args, **kwargs: None
    output = SimpleNamespace(token_ids=[5, 6], logprobs=None, finish_reason="stop")
    finished = SimpleNamespace(
        request_id="r0", finished=True, outputs=[output], prompt_token_ids=[1], num_cached_tokens=0
    )
    engine.llm = SimpleNamespace(llm_engine=SimpleNamespace(add_request=lambda *a: None, step=lambda: [finished]))
    engine.stream_add("r0", [1], 8, 1.0, 1)
    engine.version = 3  # new weights loaded between engine steps
    ((request_id, (rollout,)),) = engine.stream_step()
    assert (rollout.policy_version, rollout.first_version, engine.started) == (3, 2, {})
    generation = _generation(rollout)
    assert (generation.version, generation.first_version) == (3, 2)
    assert _generation(Rollout([5], [-0.1], "stop", 4)).first_version is None


@pytest.mark.parametrize("sharing", ["off", "on"])
def test_train_step_logs_mismatch_by_position_and_version(sharing):
    """Turns sampled by the policy being trained (version 1) are scored against their own log-probs: their
    mismatch is the numerics alone (exactly 0 here); turns of version 0 carry a deliberate offset. Both training
    paths log the same breakdown."""
    import random as _random

    from test_seco import MODELS

    from palingenesis.logits import final_hidden_states, output_head
    from palingenesis.rl.losses import LowPrecisionWeight
    from palingenesis.rl.parallel import Parallel
    from palingenesis.rl.trainer import RLTrainer

    torch.manual_seed(0)
    model = MODELS["gpt2"]()
    head = output_head(model)

    def logprobs(ids, n):
        with torch.no_grad():
            logits = head(final_hidden_states(model, torch.tensor([ids[:-1]]), None))[0, -n:]
            return torch.log_softmax(logits.double(), -1).gather(1, torch.tensor(ids[-n:])[:, None]).squeeze(1).tolist()

    rng = _random.Random(0)
    groups = []
    for g in range(2):
        prompt = [rng.randrange(1, 90) for _ in range(8)]
        group = []
        for k in range(3):
            t = Trajectory({}, g, prompt, [])
            first = [rng.randrange(1, 90) for _ in range(5)]
            stale = k == 0
            lps = logprobs(prompt + first, 5)
            t.append_generated(
                first, [lp - 0.3 if stale else lp for lp in lps], version=1, first_version=0 if stale else 1
            )
            t.append_context([rng.randrange(1, 90) for _ in range(3)])
            second = [rng.randrange(1, 90) for _ in range(4)]
            t.append_generated(second, logprobs(prompt + t.tokens + second, 4), version=1)
            t.reward = rng.random()
            group.append(t)
        groups.append(group)

    trainer = object.__new__(RLTrainer)
    trainer.config = RLConfig()
    trainer.config.set("train.prompt_sharing", sharing)
    trainer.parallel, trainer.device, trainer.pad_id = Parallel(fsdp=False), "cpu", 0
    trainer.model, trainer.head, trainer.head_weight = model, head, LowPrecisionWeight()
    trainer.weights = SimpleNamespace(version=1)
    metrics = trainer._train_step(groups)
    assert metrics["policy/mismatch_k3/current"] < 1e-9 and metrics["policy/abs_ratio_dev/current"] < 1e-5
    k3 = math.exp(0.3) - 1 - 0.3  # the stale turns' log-ratio is exactly +0.3
    assert metrics["policy/mismatch_k3/stale"] == pytest.approx(k3, rel=1e-4)
    assert metrics["policy/stale_tokens"] == pytest.approx(10 / 54)  # 2 stale turns of 5 tokens, 6 x 9 trained
    assert metrics["policy/mismatch_k3/pos_0_1k"] == pytest.approx(metrics["policy/mismatch_k3"], rel=1e-6)
    assert "policy/mismatch_k3/pos_1k_4k" not in metrics


def test_step0_parity_check_logs_and_warns(caplog):
    from palingenesis.rl.parallel import Parallel
    from palingenesis.rl.trainer import MISMATCH_K3_STEP0_WARN, RLTrainer

    trainer = object.__new__(RLTrainer)
    trainer.parallel = Parallel(fsdp=False)
    metrics = {"policy/mismatch_k3": 1e-4}
    with caplog.at_level("WARNING"):
        trainer._parity_check(metrics)
    assert metrics["policy/mismatch_k3_step0"] == 1e-4 and not caplog.records
    metrics = {"policy/mismatch_k3": 10 * MISMATCH_K3_STEP0_WARN}
    with caplog.at_level("WARNING"):
        trainer._parity_check(metrics)
    assert metrics["policy/mismatch_k3_step0"] == 10 * MISMATCH_K3_STEP0_WARN and "before any update" in caplog.text
    trainer._parity_check({})  # a step with nothing trained logs nothing


@pytest.mark.parametrize("softcap", [None, 3.0])
def test_temperature_scales_the_fp32_logits_not_the_bf16_hidden_state(softcap):
    """The sampler divides fp32 logits by T. target_logprobs' scale does the same (fused linear path: folded into the
    head's multiplier; soft-capped heads: the generic path, after the cap); scaling the bf16 hidden state by 1 / T, as
    the trainer did, rounds it once more. Gradients match autograd of the exact math."""
    from palingenesis.logits import PostProcessedHead

    torch.manual_seed(3)
    linear = torch.nn.Linear(64, 300, bias=False).to(torch.bfloat16)
    head = PostProcessedHead(linear, 1.0, softcap) if softcap else linear
    hidden = (torch.randn(200, 64) * 2).to(torch.bfloat16).requires_grad_()
    targets = torch.randint(0, 300, (200,))
    inv_t = 1 / 0.7
    g = torch.randn(200)

    def exact(h):  # fp64: head(h) / T (the generic path takes the soft-capped head's own bf16 logits)
        y = head(h).double() if softcap else h.double() @ linear.weight.double().T
        return torch.log_softmax(y * inv_t, -1).gather(1, targets[:, None]).squeeze(1)

    reference = exact(hidden.detach())
    lp, _ = target_logprobs(hidden, head, targets, scale=inv_t)
    (lp * g).sum().backward()
    grad = hidden.grad.clone()
    hidden.grad = None
    (exact(hidden) * g.double()).sum().backward()
    assert (lp.double() - reference).abs().max() < 1e-4
    assert torch.allclose(grad.double(), hidden.grad.double(), rtol=2e-2, atol=1e-3)
    if not softcap:  # the old way: (h / T) rounded to bf16 before the head
        with torch.no_grad():
            old, _ = target_logprobs(hidden * inv_t, head, targets)
        assert (old.double() - reference).abs().mean() > 10 * (lp.double() - reference).abs().mean()


# --------------------------------------------------------------------- engine pauses, greedy requests, restarts


def test_greedy_streaming_requests_are_never_merged():
    """vLLM refuses n > 1 without sampling: identical greedy requests (duplicate held-out prompts at
    eval_temperature 0) stay one request each."""
    from palingenesis.rl.generation import GenerationClient

    engine = _StreamingEngine()
    client = GenerationClient(engine)

    async def main():
        return await asyncio.gather(*(client.generate([7, 7], 8, 0.0) for _ in range(3)))

    try:
        outs = asyncio.run(main())
    finally:
        client.close()
    assert engine.added == [((7, 7), 1)] * 3 and [o.ids for o in outs] == [[7]] * 3


def test_evaluation_loads_weights_between_engine_steps():
    """Groups of the last batch may still be decoding when an evaluation starts (max_staleness > 0): the weights are
    loaded with the engine paused, as before a training batch."""
    from palingenesis.rl.generation import GenerationClient
    from palingenesis.rl.pipeline import RLPipeline

    engine = _StreamingEngine()
    client = GenerationClient(engine)
    loop = asyncio.new_event_loop()
    client.inbox.put(([1] * 100_000, 8, 1.0, loop.create_future(), loop))  # a rollout that outlives the test
    deadline = time.time() + 5
    while not engine.live and time.time() < deadline:
        time.sleep(0.001)
    steps = []

    def sync(_engine):
        (state,) = engine.live.values()
        before = state[0]
        time.sleep(0.05)
        steps.append(before - state[0])

    pipe = RLPipeline.__new__(RLPipeline)
    pipe.config, pipe.env_pool, pipe.lock, pipe.client = RLConfig(), None, threading.RLock(), client
    pipe.weights = SimpleNamespace(sync=sync)
    pipe.engine = SimpleNamespace(wake=lambda: None, sleep=lambda: None)
    pipe._await = lambda coro: (coro.close(), [])[1]
    try:
        pipe.evaluate([], 0.0)
        (state,) = engine.live.values()
        before = state[0]
        time.sleep(0.05)
        assert state[0] < before  # and the engine steps again afterwards
    finally:
        client.close()
        loop.close()
    assert steps == [0]


def test_fsdp_weight_push_pauses_the_engine():
    from palingenesis.opd.rollout import VLLMColocateRollout
    from palingenesis.rl.trainer import RLTrainer

    engine_lock, held = threading.Lock(), []
    trainer = object.__new__(RLTrainer)
    trainer.engine = object.__new__(VLLMColocateRollout)
    trainer.engine.update_weights = lambda named, version: held.append((engine_lock.locked(), version))
    trainer.model = torch.nn.Linear(1, 1)
    trainer.parallel = SimpleNamespace(full_parameters=lambda model: iter(()))
    trainer.pipeline = SimpleNamespace(lock=threading.RLock(), client=SimpleNamespace(paused=lambda: engine_lock))
    trainer._push_weights(3)
    assert held == [(True, 3)] and not engine_lock.locked()


def test_zero_weight_pass_shares_the_cast_head_weight(monkeypatch):
    """A rank with fewer micro-batches than the others pads with zero-weight passes: they use the step's bf16 copy
    of the head, not a cast of their own."""
    from test_seco import MODELS

    from palingenesis.logits import output_head
    from palingenesis.rl import trainer as trainer_module
    from palingenesis.rl.losses import LowPrecisionWeight
    from palingenesis.rl.parallel import Parallel

    torch.manual_seed(0)
    model = MODELS["gpt2"]()
    group = []
    for k in range(2):
        t = Trajectory({}, 0, [5, 6, 7], [])
        t.append_generated([8 + k, 9, 10], [-1.0, -1.0, -1.0], version=0)
        t.reward = float(k)
        group.append(t)
    trainer = object.__new__(trainer_module.RLTrainer)
    trainer.config = RLConfig()
    trainer.config.set("train.prompt_sharing", "off")
    trainer.parallel, trainer.device, trainer.pad_id = Parallel(fsdp=False), "cpu", 0
    trainer.parallel.max = lambda n: n + 1  # another rank has one more micro-batch
    trainer.model, trainer.head, trainer.head_weight = model, output_head(model), LowPrecisionWeight()
    trainer.weights = SimpleNamespace(version=0)
    lows = []

    def spy(hidden, head, targets, entropy=False, low=None, scale=1.0):
        lows.append(low)
        return target_logprobs(hidden, head, targets, entropy, low, scale)

    monkeypatch.setattr(trainer_module, "target_logprobs", spy)
    trainer._train_step([group])
    assert len(lows) == 2 and all(low is trainer.head_weight for low in lows)


def test_kl_ref_and_cmr_are_refused_whenever_the_policy_is_sharded(monkeypatch):
    """FSDP2 is on with train.fsdp, with train.cpu_offload and under torchrun: all three are refused."""

    def errors(**options):
        config = RLConfig()
        for key, value in {"model.policy": "x", "data.dataset": "d.jsonl", "rewards.m.fn": "math", **options}.items():
            config.set(key.replace("__", "."), value)
        try:
            config.validate()
        except RLConfigError as e:
            return str(e)
        return ""

    assert "kl_ref is not supported" not in errors(loss__kl_ref="start")
    assert "kl_ref is not supported" in errors(loss__kl_ref="start", train__fsdp=True)
    assert "kl_ref is not supported" in errors(loss__kl_ref="start", train__cpu_offload=True)
    assert "cmr is single-GPU only" in errors(cmr__enabled=True, train__cpu_offload=True)
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert "kl_ref is not supported" in errors(loss__kl_ref="start")
    assert "cmr is single-GPU only" in errors(cmr__enabled=True)


def test_docker_sandbox_restarts_a_dead_container_once(monkeypatch):
    """Several jobs may find a container dead (or due for recycling) together: one of them restarts it."""
    from palingenesis.rl import sandbox as sandbox_module

    class Container(sandbox_module._Container):
        up, starts = False, 0

        @property
        def alive(self):
            return self.up

        async def start(self):
            await asyncio.sleep(0)
            self.up, self.starts, self.jobs = True, self.starts + 1, 0

        async def stop(self):
            await asyncio.sleep(0)
            self.up = False

        async def submit(self, payload):
            await asyncio.sleep(0)
            self.jobs += 1
            return {"status": "ok"}

    monkeypatch.setattr(sandbox_module.shutil, "which", lambda name: "/usr/bin/docker")

    async def main():
        box = sandbox_module.DockerSandbox(workers=1, slots=4)
        box.containers = [Container([], 4)]
        results = await asyncio.gather(*(box._one(sandbox_module.ExecJob({})) for _ in range(4)))
        return box.containers[0], results

    container, results = asyncio.run(main())
    assert container.starts == 1 and [r.status for r in results] == ["ok"] * 4


def test_vllm_server_backend_without_ray_fails_at_startup(monkeypatch, tmp_path):
    """vLLM's CUDA IPC weight transfer into a server the trainer launches imports ray: a clear error before any
    server starts or weights load (a running server, rollout.url, is not checked)."""
    import importlib.util

    from palingenesis.rl.trainer import RLTrainer

    tokenizer("Qwen/Qwen3-0.6B")  # skips offline without the tokenizer
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "ray" else find_spec(name, *a))
    config = RLConfig()
    for key, value in {
        "model.policy": "Qwen/Qwen3-0.6B",
        "rollout.backend": "vllm_server",
        "train.output_dir": str(tmp_path),
    }.items():
        config.set(key, value)
    with pytest.raises(RLConfigError, match="needs ray"):
        RLTrainer(config, rewards=[lambda completion, **row: 0.0], dataset=[{"prompt": "2+2?"}] * 4)


def test_aem_turn_modulation_scales_turns_by_confidence():
    from palingenesis.rl.losses import assign_advantages
    from palingenesis.rl.trajectory import Trajectory

    # Two rollouts in one group: rollout A succeeds (+adv), rollout B fails (-adv).
    # Each has 2 turns: turn 0 confident (-logp = 0.05), turn 1 uncertain (-logp = 2.0).
    def make(reward, lp_t0, lp_t1):
        t = Trajectory(row={}, group=0, prompt_ids=[1, 2], messages=[])
        t.append_generated([3, 4], [lp_t0, lp_t0], version=0)
        t.append_context([9])  # tool output
        t.append_generated([5, 6], [lp_t1, lp_t1], version=0)
        t.reward = reward
        return t

    win = make(1.0, -0.05, -2.0)
    lose = make(0.0, -0.05, -2.0)
    stats = assign_advantages([[win, lose]], std="group", aem_strength=0.4)
    assert stats["aem_scale_max"] > 1.0 and stats["aem_scale_min"] < 1.0
    # Confident turn (turn 0) gets larger |advantage| than uncertain turn (turn 1) in BOTH win and lose:
    # reinforces confident successes more (exploitation) and suppresses overconfident failures harder (anti-loop).
    assert win.turn_advantages[0] > win.advantage > win.turn_advantages[1] > 0.0
    assert lose.turn_advantages[0] < lose.advantage < lose.turn_advantages[1] < 0.0
    sampled = [j for j, m in enumerate(win.mask) if m]
    tok_adv = win.token_advantages(sampled)
    assert tok_adv == [
        win.turn_advantages[0],
        win.turn_advantages[0],
        win.turn_advantages[1],
        win.turn_advantages[1],
    ]
    # Strength 0 leaves per-turn advantages empty (exact uniform advantage)
    win0, lose0 = make(1.0, -0.05, -2.0), make(0.0, -0.05, -2.0)
    stats0 = assign_advantages([[win0, lose0]], std="group", aem_strength=0.0)
    assert "aem_scale_min" not in stats0 and win0.turn_advantages == []
    assert win0.token_advantages(sampled) == [win0.advantage] * 4


def test_duet_allocator_scales_group_size_by_reward_variance(caplog):
    from palingenesis.rl.config import RewardConfig
    from palingenesis.rl.data import PromptSampler
    from palingenesis.rl.pipeline import DuetAllocator

    duet = DuetAllocator(base_group=8, min_group=2, max_group=16, ema=1.0)
    # Unseen prompt receives base_group
    assert duet.group_size(0) == 8
    # Prompt 0: zero variance (all solved); Prompt 1: half-solved (sd = 0.5)
    # Clamped sizes average base_group=8: (2 + 14) / 2 = 8.0
    duet.observe(0, [1.0, 1.0, 1.0, 1.0])
    duet.observe(1, [0.0, 1.0, 0.0, 1.0])
    duet.calibrate()
    assert duet.group_size(0) == 2
    assert duet.group_size(1) == 14

    # 1. A 0/8 prompt on a normal visit gets duet_min_group; from the retry queue it gets at least group_size.
    duet.observe(2, [0.0] * 8)
    duet.calibrate()
    assert duet.group_size(2) == 2
    assert duet.group_size(2, retry_failed=True) == 8

    # End-to-end with PromptSampler retry queue: fully failed revisit flags last_revisit_failed=True,
    # partial-solve revisit flags last_revisit_failed=False, normal draw flags last_revisit=False.
    rows = [{"prompt": f"p{i}"} for i in range(4)]
    sampler = PromptSampler(rows, seed=0, revisit_after_steps=1, revisit_max_failed=1, revisit_max_partial=2)
    idx0, _ = sampler.draw(version=0)
    assert not sampler.last_revisit and not sampler.last_revisit_failed
    sampler.observe(idx0, mean_reward=0.0, solved=0.0, version=0)  # 0/8 failed -> queued
    idx1, _ = sampler.draw(version=0)
    sampler.observe(idx1, mean_reward=0.5, solved=0.5, version=0)  # 4/8 partial -> queued
    # Advance to version 1 so queued revisits become due; pop both and check flags
    seen_flags = {}
    for _ in range(4):
        idx, _ = sampler.draw(version=1)
        if sampler.last_revisit:
            seen_flags[idx] = sampler.last_revisit_failed
    assert seen_flags[idx0] is True
    assert seen_flags[idx1] is False
    duet_q = DuetAllocator(base_group=8, min_group=2, max_group=16, ema=1.0)
    duet_q.observe(idx0, [0.0] * 8)
    duet_q.observe(idx1, [0.0, 1.0] * 4)
    duet_q.calibrate()
    assert duet_q.group_size(idx0, retry_failed=False) == 2
    assert duet_q.group_size(idx0, retry_failed=seen_flags[idx0]) >= 8

    # 2. 60% solved (0 var), 20% failed (0 var), 20% half-solved (sd=0.5), base 8, min 2:
    #    - cap 32 averages 8.0 (0.8 * 2 + 0.2 * 32 = 8.0)
    #    - cap 16 averages 4.8 (0.8 * 2 + 0.2 * 16 = 4.8) and logs it
    def _populate(alloc: DuetAllocator) -> None:
        for i in range(60):
            alloc.observe(i, [1.0] * 8)
        for i in range(60, 80):
            alloc.observe(i, [0.0] * 8)
        for i in range(80, 100):
            alloc.observe(i, [0.0, 1.0] * 4)

    d32 = DuetAllocator(base_group=8, min_group=2, max_group=32, ema=1.0)
    _populate(d32)
    mean32 = d32.calibrate()
    sizes32 = [d32.group_size(i) for i in range(100)]
    assert mean32 == pytest.approx(8.0)
    assert sum(sizes32) / len(sizes32) == pytest.approx(8.0)
    assert all(d32.group_size(i) == 2 for i in range(80))
    assert all(d32.group_size(i) == 32 for i in range(80, 100))
    assert not d32.capped

    d16 = DuetAllocator(base_group=8, min_group=2, max_group=16, ema=1.0)
    _populate(d16)
    with caplog.at_level("WARNING"):
        mean16 = d16.calibrate()
    sizes16 = [d16.group_size(i) for i in range(100)]
    assert mean16 == pytest.approx(4.8)
    assert sum(sizes16) / len(sizes16) == pytest.approx(4.8)
    assert d16.capped
    assert "4.80" in caplog.text and "duet_max_group=16" in caplog.text

    # 3. A single-row refill launch of one solved prompt still gets 2 (never refits per launch).
    assert d32.group_size(0) == 2
    assert d16.group_size(0) == 2

    # 4. State survives save and resume (state_dict / load_state_dict).
    saved = d32.state_dict()
    restored = DuetAllocator(base_group=8, min_group=2, max_group=32, ema=1.0)
    restored.load_state_dict(saved)
    assert restored.std_by_prompt == d32.std_by_prompt
    assert restored.calibrate() == pytest.approx(8.0)
    assert [restored.group_size(i) for i in range(100)] == sizes32

    # 5. Config validation & loss.aggregation warning checks.
    cfg = RLConfig()
    cfg.model.policy = "dummy"
    cfg.data.dataset = "dummy.jsonl"
    cfg.rewards = {"r": RewardConfig(fn="math")}
    cfg.loss.aem_strength = 0.3
    cfg.rollout.duet = True
    cfg.rollout.duet_min_group = 2
    cfg.rollout.duet_max_group = 12
    warnings_prompt = cfg.validate()
    assert not any("loss.aggregation" in w for w in warnings_prompt)

    cfg.loss.aggregation = "token"
    warnings_token = cfg.validate()
    assert any("loss.aggregation" in w and "rollout.duet" in w for w in warnings_token)

    cfg.loss.aggregation = "prompt"
    cfg.loss.aem_strength = 1.0
    with pytest.raises(RLConfigError, match="aem_strength"):
        cfg.validate()
    cfg.loss.aem_strength = 0.3
    cfg.loss.pass_k = 4
    cfg.rollout.duet_min_group = 4
    with pytest.raises(RLConfigError, match="pass_k"):
        cfg.validate()
    cfg.rollout.duet_min_group = 5
    cfg.validate()


def test_duet_state_survives_trainer_checkpoint_resume(tmp_path):
    """RLTrainer saves DuetAllocator.std_by_prompt in rank0.pt and restores it on resume."""
    from palingenesis.rl.trainer import RLTrainer

    rows = [{"prompt": f"What is {i} plus {i + 1}?", "answer": str(2 * i + 1)} for i in range(16)]
    (tmp_path / "data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def length(completion):
        return len(completion) / 40

    def make(steps, resume=""):
        config = RLConfig()
        for key, value in {
            "model.policy": tiny_policy(tmp_path),
            "model.use_liger_kernel": False,
            "model.chat_template_kwargs": {"enable_thinking": False},
            "data.dataset": str(tmp_path / "data.jsonl"),
            "data.eval_size": 2,
            "rollout.backend": "hf",
            "rollout.batch_prompts": 2,
            "rollout.group_size": 4,
            "rollout.duet": True,
            "rollout.duet_min_group": 2,
            "rollout.duet_max_group": 8,
            "rollout.max_new_tokens": 8,
            "rewards.m.fn": "math",
            "rewards.m.weight": 0.0,
            "train.output_dir": str(tmp_path / "run_duet"),
            "train.steps": steps,
            "train.learning_rate": 1e-3,
            "train.save_steps": 1,
            "train.resume_from": resume,
            "model.gradient_checkpointing": "none",
        }.items():
            config.set(key, value)
        return RLTrainer(config, rewards=[length])

    trainer = make(1)
    trainer.train()
    assert trainer.pipeline.duet is not None
    saved_std = dict(trainer.pipeline.duet.std_by_prompt)
    assert len(saved_std) >= 2

    resumed = make(2, resume="auto")
    assert resumed.pipeline.duet is not None
    assert resumed.pipeline.duet.std_by_prompt == pytest.approx(saved_std)
    resumed.train()

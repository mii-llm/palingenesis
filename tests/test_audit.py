"""Trajectory audit (palingenesis.audit, pgs audit): the adapters read every source into one model, each signal flags
what it describes and nothing else, trends need several steps and a real change, selectors pick flips across steps
and suspicious successes, hypotheses cite their evidence, and the packet and the CLI work end to end."""

import json
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from palingenesis.audit import (  # noqa: E402
    Options,
    discover,
    from_dump,
    from_eval_sample,
    from_messages,
    registry,  # noqa: E402
    run_audit,
)
from palingenesis.audit.core import AuditResult, row_of  # noqa: E402
from palingenesis.audit.signals import SIGNALS, repeated_span  # noqa: E402
from palingenesis.audit.sources import EvalSource  # noqa: E402
from palingenesis.audit.trends import follow, two_proportion_p, welch_p  # noqa: E402
from palingenesis.audit.view import Call, Trajectory, Turn, canonical_arguments, loose_words  # noqa: E402
from palingenesis.rollouts import RolloutSink  # noqa: E402

registry.load_builtins()


def call(name, args, result=None, error=False):
    return Call(name, canonical_arguments(args), result, error)


def traj(turns, **fields):
    defaults = dict(id="t", source="rl", step=0, reward=1.0, finish="stop", output_tokens=100)
    defaults.update(fields)
    return Trajectory(turns=[Turn(i, *parts) for i, parts in enumerate(turns)], **defaults)


def measure(name, t):
    return SIGNALS[name](t)


# ------------------------------------------------------------------ the model and its adapters


def test_arguments_compare_by_content_and_loosely_by_words():
    assert canonical_arguments('{"b": 1, "a": "x"}') == canonical_arguments({"a": "x", "b": 1}) == '{"a":"x","b":1}'
    assert canonical_arguments("grep  -r   foo") == "grep -r foo"  # text protocol: whitespace only
    words = {"grep", "parse_config", "src"}  # flags (-r, -rn) and punctuation do not count
    assert loose_words('grep -r "Parse_Config" src/') == loose_words("grep -rn parse_config src") == words


def test_from_dump_reads_turns_calls_results_and_identity():
    record = {
        "trainer": "rl", "step": 40, "rank": 0, "trajectory_id": "40-0-3", "group": 2, "kept": False,
        "task": "id:7", "family": "sql", "reward": 0.0, "scored": True, "finish": "turns", "advantage": 0.0,
        "gen_ai.usage.output_tokens": 812, "prompt": [{"role": "user", "content": "q"}],
        "turns": [
            {"content": "let me look", "reasoning_content": "think", "gen_ai.usage.output_tokens": 30,
             "tool_calls": [{"gen_ai.tool.name": "grep", "gen_ai.tool.call.arguments": '{"q": "x"}',
                             "gen_ai.tool.call.result": "no match", "error": False, "duration_s": 0.1}]},
            {"content": "", "observations": [{"role": "user", "content": "malformed call"}]},
        ],
    }  # fmt: skip
    t = from_dump(record)
    assert (t.id, t.source, t.step, t.task, t.family) == ("rl:40-0-3", "rl", 40, "id:7", "sql")
    assert t.group == (40, "0", "2", "")  # step, rank, group, role: one prompt's rollouts at one step
    assert t.kept is False and t.reward == 0.0 and t.finish == "turns" and t.output_tokens == 812 and t.has_content
    first, second = t.turns
    assert (
        first.reasoning == "think" and first.calls[0].key == 'grep({"q":"x"})' and first.calls[0].result == "no match"
    )
    assert second.observations == ["malformed call"]
    bare = from_dump({"step": 1, "turns": [{"tool_calls": [{"gen_ai.tool.name": "grep", "error": True}]}]})
    assert not bare.has_content and bare.calls[0][2].error and bare.task is None  # dump_content false


def test_old_dumps_without_a_task_get_one_from_their_prompt():
    a = from_dump({"step": 1, "prompt": [{"role": "user", "content": "same"}], "turns": []})
    b = from_dump({"step": 9, "prompt": [{"role": "user", "content": "same"}], "turns": []})
    c = from_dump({"step": 9, "prompt": [{"role": "user", "content": "other"}], "turns": []})
    assert a.task == b.task != c.task and a.task.startswith("prompt:")


def test_from_messages_matches_results_by_id_then_in_order():
    messages = [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "function": {"name": "f", "arguments": "{}"}},
            {"id": "b", "function": {"name": "g", "arguments": '{"x": 1}'}}]},
        {"role": "tool", "tool_call_id": "b", "content": "B"},
        {"role": "tool", "content": "Error: bad input"},  # no id: the first call still without a result
        {"role": "user", "content": "keep going"},
        {"role": "assistant", "content": "done"},
    ]  # fmt: skip
    t = from_messages(messages, id="m")
    f, g = t.turns[0].calls
    assert g.result == "B" and not g.error and f.result == "Error: bad input" and f.error
    assert t.turns[0].observations == ["keep going"] and t.turns[1].content == "done"


def test_from_eval_sample_single_and_multi_turn():
    single = from_eval_sample(
        {"id": "q1", "sample": 2, "score": 1.0, "finish": "stop", "tokens": 50, "completion": "42", "reasoning": "r"},
        task="gsm8k", mode="think", step=100, checkpoint=None,
    )  # fmt: skip
    assert single.task == "gsm8k.think:q1" and single.family == "gsm8k.think" and single.step == 100
    assert single.turns[0].content == "42" and single.turns[0].reasoning == "r" and single.reward == 1.0
    multi = from_eval_sample(
        {"id": "q2", "score": None, "finish": "error", "messages": [
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "ok"}, {"role": "assistant", "content": "end"}]},
        task="env", mode="plain", step=0, checkpoint="ckpt",
    )  # fmt: skip
    assert not multi.scored and len(multi.turns) == 2 and multi.turns[0].calls[0].result == "ok"
    assert multi.id.startswith("eval:ckpt:env.plain:q2")


# ------------------------------------------------------------------ signals


def test_repeated_span_is_the_dump_flags_detector():
    text = "intro. " + "The bug must be in the parser. " * 12
    count, span = repeated_span(text)
    assert count >= 4 and span in text
    assert repeated_span("a normal answer with no repetition at all, " + "x" * 10)[0] < 4


def test_text_and_reasoning_loops_and_repeated_turns():
    looping = traj([("The bug must be in the parser. " * 10, "")])
    assert measure("text_loop", looping).flagged and measure("text_loop", looping).evidence[0].turn == 0
    assert measure("reasoning_loop", looping) is None  # no reasoning: does not apply
    thinking = traj([("ok", "Wait, let me check again. " * 12)])
    assert measure("reasoning_loop", thinking).flagged and not measure("text_loop", thinking).flagged
    same = traj([("I will look at the parser module now.", "")] * 3)
    m = measure("text_loop", same)
    assert m.flagged and m.detail["same_turns"] == 3
    assert not measure("text_loop", traj([("a fine answer", "")])).flagged


def test_repeated_and_near_duplicate_calls():
    same = traj([("", "", [call("grep", {"q": "parse"})]) for _ in range(3)])
    assert measure("repeated_calls", same).flagged and len(measure("repeated_calls", same).evidence) == 3
    spelled = traj([
        ("", "", [call("bash", {"cmd": 'grep -r "parse_config" src/'})]),
        ("", "", [call("bash", {"cmd": "grep -ri Parse_Config src"})]),
        ("", "", [call("bash", {"cmd": "grep -rn parse_config src/"})]),
    ])  # fmt: skip
    near = measure("near_duplicate_calls", spelled)
    assert near.flagged and near.detail["variants"] == 3 and not measure("repeated_calls", spelled).flagged
    varied = traj([("", "", [call("read", {"path": p})]) for p in ("a.py", "b.py", "c.py")])
    assert not measure("near_duplicate_calls", varied).flagged and not measure("repeated_calls", varied).flagged
    assert measure("repeated_calls", traj([("answer", "")])) is None


def test_no_new_information_counts_repeated_results_and_the_longest_streak():
    spellings = ("parse_config", "Parse_Config", "PARSE_CONFIG", "parse_config ", "parse_Config")  # one lookup
    calls = [call("grep", {"q": q}, "no match") for q in spellings]
    t = traj([("", "", [c]) for c in calls])
    m = measure("no_new_info", t)
    assert m.flagged and m.value == pytest.approx(0.8) and m.detail["longest_streak"] == 4
    listing = "src/\n" + "\n".join(f"module_{i}.py" for i in range(20))  # long: a copy carries nothing new
    copies = traj(
        [("", "", [call("bash", {"cmd": c}, listing)]) for c in ("ls src", "ls -1 src", "find src", "ls src/")]
    )
    assert measure("no_new_info", copies).flagged
    different = traj([("", "", [call("grep", {"q": q}, "no match")]) for q in ("alpha", "beta", "gamma", "delta")])
    assert not measure("no_new_info", different).flagged  # four questions, four (short) answers
    fresh = traj([("", "", [call("read", {"p": i}, f"content {i}")]) for i in range(5)])
    assert not measure("no_new_info", fresh).flagged and measure("no_new_info", fresh).value == 0
    few = traj([("", "", [call("grep", {"q": q}, "same")]) for q in ("a", "b")])
    assert not measure("no_new_info", few).flagged  # 2 calls: too few to judge


def test_ignored_failures_and_idle_turns():
    retry = traj([("", "", [call("edit", {"f": "x"}, "Error: no such line", True)]) for _ in range(3)])
    assert measure("ignored_failures", retry).flagged and measure("ignored_failures", retry).value == 2
    changed = traj([
        ("", "", [call("edit", {"f": "x"}, "Error", True)]), ("", "", [call("edit", {"f": "y"}, "ok")])
    ])  # fmt: skip
    assert not measure("ignored_failures", changed).flagged
    idle = traj([("", "", [call("ls", {})]), ("thinking aloud", ""), ("more talk", ""), ("final answer", "")])
    assert measure("idle_turns", idle).flagged and measure("idle_turns", idle).value == 2
    assert measure("idle_turns", traj([("a", ""), ("b", "")])) is None  # no tool at all: not agentic


def test_finish_signals_and_think_share_and_missing_content():
    cut = traj([("rambling " * 20, "")], finish="length", output_tokens=4096)
    assert measure("budget", cut).flagged and "finish length" in measure("budget", cut).evidence[0].note
    failed = traj([], finish="error", meta={"info": {"error": "SandboxTimeout: 30 s"}})
    assert "SandboxTimeout" in measure("error", failed).evidence[0].note
    share = measure("think_share", traj([("ab", "abcdef")]))
    assert share.value == pytest.approx(0.75) and not share.flagged
    bare = traj([("", "", [call("f", {})])], has_content=False)
    assert measure("text_loop", bare) is None and measure("idle_turns", bare) is None


def test_settings_are_typed():
    signal = SIGNALS["no_new_info"]
    old = signal.streak
    try:
        signal.configure("streak", "6")
        assert signal.streak == 6
        with pytest.raises(ValueError, match="no setting"):
            signal.configure("nope", "1")
    finally:
        signal.streak = old


# ------------------------------------------------------------------ trends


def _rows(per_step, steps, **fields):
    source = SimpleNamespace(label="s", kind=fields.pop("kind", "rl"), controlled=False)
    rows = []
    for step in steps:
        for i, t in enumerate(per_step(step)):
            t.id, t.step = f"{step}-{i}", step
            rows.append(row_of(t, source))
    return rows


def test_tests_need_a_real_change_and_several_steps():
    assert two_proportion_p(5, 100, 30, 100) < 0.001 and two_proportion_p(5, 100, 6, 100) > 0.5
    assert welch_p([1, 2, 3, 4], [10, 11, 12, 13]) < 0.001 and welch_p([1, 2], [1, 2]) == 1.0

    def batch(step):  # the loop share rises from 0 to a half
        looping = step >= 60
        return [
            traj([("The bug must be in the parser. " * 10 if looping and i % 2 else "fine", "")]) for i in range(40)
        ]

    _, trends = follow(_rows(batch, range(0, 100, 10)))
    rising = [t for t in trends if t.metric == "flagged/text_loop"]
    assert rising and rising[0].flagged and rising[0].direction == "rising" and rising[0].late == pytest.approx(0.5)
    _, few = follow(_rows(batch, (0, 90)))
    assert few == []  # two steps are not a trend


def test_budget_without_gain():
    def batch(step):
        return [traj([("x", "")], reward=float(i % 2), output_tokens=100 + 20 * step + i) for i in range(30)]

    _, trends = follow(_rows(batch, range(0, 90, 10)))
    names = {t.metric: t for t in trends}
    assert names["tokens_mean"].flagged and names["budget_without_gain"].flagged
    assert names["reward_mean"].direction == "flat"


# ------------------------------------------------------------------ selectors, hypotheses, the packet


def _eval_dir(path, step, outcomes):
    path.mkdir(parents=True)
    with open(path / "toy.plain.samples.jsonl", "w") as f:
        for item, (score, text) in outcomes.items():
            f.write(json.dumps({"id": item, "sample": 0, "score": score, "finish": "stop", "tokens": len(text),
                                "completion": text}) + "\n")  # fmt: skip


def _run_dir(tmp_path):
    """A run with dumps at 6 steps and eval_tasks at 2: a flip, a success far shorter than its task's others (step
    50), wasteful successes, a looping group from step 30."""
    run = tmp_path / "run"
    sink = RolloutSink(run / "rollouts", "rl", queue_size=16)  # the default 4 drops batches submitted at once
    for step in range(0, 60, 10):
        records = []
        for g in range(4):
            for k in range(4):
                loop = step >= 30 and g == 0
                text = "The bug must be in the parser. " * 10 if loop else f"answer {g}{k}"
                records.append(
                    {
                        "step": step,
                        "group": g,
                        "kept": not loop,
                        "task": f"id:{g}",
                        "family": "toy",
                        "reward": 0.0 if loop else float(k % 2),
                        "scored": True,
                        "finish": "stop",
                        "gen_ai.usage.output_tokens": 400 if loop else (3 if (step, g, k) == (50, 1, 1) else 120),
                        "prompt": [{"role": "user", "content": "q"}],
                        "turns": [{"content": text}],
                    }  # fmt: skip
                )
        records.append(  # a success that makes one call 3 times with the same result: a wasteful success
            {
                "step": step,
                "group": 9,
                "task": "id:9",
                "family": "toy",
                "reward": 1.0,
                "finish": "stop",
                "gen_ai.usage.output_tokens": 5,
                "turns": [
                    {
                        "content": "ok",
                        "tool_calls": [
                            {
                                "gen_ai.tool.name": "submit",
                                "gen_ai.tool.call.arguments": "{}",
                                "gen_ai.tool.call.result": "accepted",
                            }
                        ]
                        * 3,
                    }
                ],
            }  # fmt: skip
        )
        assert sink.submit(step, records)
    sink.close()
    _eval_dir(run / "eval_tasks" / "step_0", 0, {"a": (0.0, "wrong"), "b": (1.0, "right")})
    _eval_dir(run / "eval_tasks" / "step_50", 50, {"a": (1.0, "right now"), "b": (1.0, "right")})
    return run


def test_audit_of_a_run_finds_the_flip_the_suspicious_success_and_the_looping_groups(tmp_path):
    result = run_audit(discover([_run_dir(tmp_path)]), Options(per_kind=3))
    kinds = {c.kind for c in result.cases}
    assert {"flip", "suspicious_success", "wasteful_success", "zero_signal_loops", "loop", "control"} <= kinds
    suspicious = next(c for c in result.cases if c.kind == "suspicious_success")
    assert suspicious.ids == ["rl:50-0-5"] and "3 tokens against a median of 120" in suspicious.why
    flip = next(c for c in result.cases if c.kind == "flip" and "evaluation" in c.why)
    assert flip.ids == ["eval:step 0:toy.plain:a:0", "eval:step 50:toy.plain:a:0"]
    shown = [i for c in result.cases for i in c.ids]
    assert len(shown) == len(set(shown))  # each trajectory once
    rules = {h.rule for h in result.hypotheses}
    assert {"verifier_gap", "zero_signal_loops"} <= rules
    assert "unpenalized_waste" not in rules  # its wasteful successes have no clean group-mates to compare with
    assert "rising_loops" not in rules  # one looping group of five per step: too few groups to call it a trend
    gap = next(h for h in result.hypotheses if h.rule == "verifier_gap")
    assert gap.evidence and all(i in result.by_id() for i in gap.evidence)
    sources = result.sources
    assert (
        [s.kind for s in sources] == ["rl", "eval_tasks", "eval_tasks"]
        and sources[1].controlled
        and not sources[0].controlled
    )


def test_packet_and_cli(tmp_path, capsys):
    from palingenesis.agent_tooling.audit import main

    run = _run_dir(tmp_path)
    out = tmp_path / "audit"
    assert main([str(run), "--out", str(out), "--per-kind", "2"]) == 1  # findings: exit 1
    for name in ("index.md", "report.json", "cases.jsonl", "series.csv", "AGENT_AUDIT.md"):
        assert (out / name).is_file(), name
    cases = [json.loads(line) for line in (out / "cases.jsonl").read_text().splitlines()]
    assert all((out / c["file"]).is_file() for c in cases)
    flip = next(c for c in cases if c["kind"] == "flip")
    text = (out / flip["file"]).read_text()
    assert "| reward | 0 | 1 |" in text and "## Before" in text and "## After" in text
    loop = next(c for c in cases if c["kind"] in ("loop", "zero_signal_loops"))
    assert "⚑ **text_loop**" in (out / loop["file"]).read_text()
    index = (out / "index.md").read_text()
    assert "## Hypotheses" in index and "verifier_gap" in index and "](cases/" in index
    report = json.loads((out / "report.json").read_text())
    assert report["status"] == "ISSUES" and report["overview"]["rl"]["tasks_seen_at_several_steps"] >= 4
    header = (out / "series.csv").read_text().splitlines()[0].split(",")
    assert {"kind", "step", "reward_mean", "flagged/text_loop", "finish/stop"} <= set(header)
    capsys.readouterr()
    assert main([str(run), "--json", "--since", "30"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["overview"]["rl"]["steps"] == [30, 50]
    assert main([str(tmp_path / "missing")]) == 2


def test_cli_settings_list_and_a_plugin(tmp_path, capsys):
    from palingenesis.agent_tooling.audit import main

    plugin = tmp_path / "my_checks.py"
    plugin.write_text(textwrap.dedent('''
        from dataclasses import dataclass
        from typing import ClassVar
        from palingenesis.audit.registry import register_signal
        from palingenesis.audit.signals import Measure, Signal

        @dataclass
        class SaysSorry(Signal):
            name: ClassVar[str] = "says_sorry"
            description: ClassVar[str] = "an apology in the answer"

            def measure(self, t):
                hit = any("sorry" in turn.content.lower() for turn in t.turns)
                return Measure(float(hit), hit)

        register_signal(SaysSorry())
    '''))  # fmt: skip
    try:
        assert main(["--list", "--plugin", str(plugin), "x"]) == 0
        assert "says_sorry" in capsys.readouterr().out
        run = tmp_path / "eval"
        _eval_dir(run, 0, {"a": (0.0, "Sorry, I cannot"), "b": (1.0, "fine")})
        main([str(run), "--json", "--plugin", str(plugin), "--set", "no_new_info.streak=9"])
        data = json.loads(capsys.readouterr().out)
        assert data["overview"]["eval"]["flagged"]["says_sorry"] == 0.5
        assert registry.SIGNALS["no_new_info"].streak == 9
        assert main([str(run), "--set", "nothing.x=1"]) == 2
    finally:
        registry.SIGNALS.pop("says_sorry", None)
        registry.SIGNALS["no_new_info"].streak = 4


def test_eval_directories_given_in_order_are_checkpoints(tmp_path):
    first, second = tmp_path / "ckpt_a", tmp_path / "ckpt_b"
    _eval_dir(first, 0, {"x": (1.0, "right"), "y": (1.0, "right")})
    _eval_dir(second, 0, {"x": (0.0, "wrong"), "y": (1.0, "right")})
    sources = discover([first, second])
    assert [(s.step, s.checkpoint) for s in sources if isinstance(s, EvalSource)] == [(0, "ckpt_a"), (1, "ckpt_b")]
    result = run_audit(sources)
    regression = next(c for c in result.cases if c.kind == "regression")
    assert regression.ids == ["eval:ckpt_a:toy.plain:x:0", "eval:ckpt_b:toy.plain:x:0"]  # a case to read
    assert not any(h.rule == "regressions" for h in result.hypotheses)  # one item of two: no evidence of a loss


def test_a_broken_plugin_part_is_skipped(caplog):
    from palingenesis.audit.selectors import select

    class Broken:
        kind, order = "broken", 0

        def select(self, result):
            raise RuntimeError("bug")

    registry.SELECTORS["broken"] = Broken()
    try:
        result = AuditResult(sources=[], rows=[], options=Options())
        assert select(result) == []
        assert "selector broken failed" in caplog.text
    finally:
        registry.SELECTORS.pop("broken")


# ------------------------------------------------------------------ the trainer's per-step metrics


def test_step_metrics_of_rl_trajectories():
    from palingenesis.audit.live import step_metrics

    def rl(messages, finish="stop"):
        prompt = [{"role": "user", "content": "q"}]
        return SimpleNamespace(info={"prompt": prompt}, messages=prompt + messages, finish=finish, sampled_tokens=10)

    looping = rl([{"role": "assistant", "content": "again and again and again. " * 20}])
    calls = rl(
        [m for _ in range(4) for m in (
            {"role": "assistant", "content": "", "reasoning_content": "hm",
             "tool_calls": [{"id": "1", "function": {"name": "grep", "arguments": '{"q": "x"}'}}]},
            {"role": "tool", "tool_call_id": "1", "content": "no match"})]
    )  # fmt: skip
    plain = rl([{"role": "assistant", "content": "fine"}])
    metrics = step_metrics([looping, calls, plain])
    assert metrics["behavior/text_loop"] == pytest.approx(1 / 2)  # of those with answer text (not `calls`)
    assert metrics["behavior/repeated_calls"] == 1.0 and metrics["behavior/no_new_info"] == 1.0  # of those with calls
    assert 0 < metrics["behavior/think_share"] < 1
    assert step_metrics([]) == {}


# ------------------------------------------------------------------ cases found on real dumps


def test_numbers_make_calls_different():
    dates = traj([("", "", [call("search_todos", {"query": f"2026-09-0{d}"})]) for d in (5, 6, 7)])
    assert not measure("near_duplicate_calls", dates).flagged  # three dates, three calls
    assert loose_words('{"query": "2026-09-05"}') != loose_words('{"query": "2026-09-06"}')


def test_legacy_dump_records_are_read(tmp_path):
    rollouts = tmp_path / "rollouts"
    rollouts.mkdir()
    record = {
        "group": 3, "kept": True, "finish": "stop", "reward": 1.0, "turns": 1, "sampled_tokens": 17,
        "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
        "info": {"prompt": [{"role": "user", "content": "q"}]},
    }  # fmt: skip
    (rollouts / "step_100.jsonl").write_text(json.dumps(record) + "\n" + json.dumps(record) + "\n")
    result = run_audit(discover([tmp_path]))
    assert [(r.id, r.step, r.tokens, r.turns) for r in result.rows] == [
        ("rl:100-0-0", 100, 17, 1),
        ("rl:100-0-1", 100, 17, 1),
    ]
    assert result.rows[0].task == result.rows[1].task and result.rows[0].task.startswith("prompt:")


def _result(trajectories, kind="rl"):
    source = SimpleNamespace(label="s", kind=kind, controlled=False)
    return AuditResult(sources=[], rows=[row_of(t, source) for t in trajectories], options=Options())


def test_suspicious_success_compares_with_the_same_task_not_with_other_families():
    from palingenesis.audit.selectors import SuspiciousSuccess

    filler = " ".join(f"done_{k}" for k in range(40))
    tool_task = [traj([("", "", [call("f", {"x": i})]), (filler, "")], id=f"tool{i}", task="T", output_tokens=200)
                 for i in range(3)]  # fmt: skip
    ask = traj([("Which priority?", "")], id="ask", task="ASK", output_tokens=8)  # a clarifying question, rewarded
    asks = [traj([("Which one do you mean?", "")], id=f"ask{i}", task="ASK", output_tokens=9) for i in range(2)]
    result = _result(tool_task + [ask, *asks, traj([("no", "")], id="failed", task="T", reward=0.0)])
    result.shown = set()
    assert SuspiciousSuccess().select(result) == []  # no family recorded: tasks are not pooled
    short = traj([("", "", [call("f", {"x": 9})]), ("ok", "")], id="short", task="T", output_tokens=20)
    lazy = traj([("done", "")], id="lazy", task="T", output_tokens=150)
    failed = traj([("no", "")], id="failed", task="T", reward=0.0)  # a reward range: what "success" means
    result = _result(tool_task + [short, lazy, failed])
    result.shown = set()
    picked = {c.ids[0]: c.why for c in SuspiciousSuccess().select(result)}
    assert set(picked) == {"short", "lazy"}
    assert "for the task's other clean successes" in picked["short"] and "no tool call" in picked["lazy"]


def test_flips_on_shaped_rewards():
    from palingenesis.audit.selectors import Flips

    rows = [traj([("x", "")], id=f"{s}-{i}", task="T", step=s, reward=r)
            for s, r in ((0, -1.2), (5, 0.1), (9, 1.0)) for i in range(2)]  # fmt: skip
    rows += [traj([("x", "")], id=f"o{i}", task="O", step=i, reward=0.5) for i in range(3)]
    result = _result(rows)
    result.shown = set()
    (case,) = Flips().select(result)
    # 0.1 is the median of the rewards below the top: a failure on this family's scale, so the change is 5 -> 9
    assert case.ids == ["5-0", "9-0"] and "0.10 at step 5 -> 1.00 at step 9" in case.title


def test_rerunning_a_check_after_an_edit_is_not_a_loop():
    run = lambda out, err: call("terminal", {"command": "python3 tools/prezzi.py"}, out, err)  # noqa: E731
    edit = lambda text: call("terminal", {"command": f"cat > tools/prezzi.py << 'EOF'\n{text}\nEOF"}, "")  # noqa: E731
    t = traj([
        ("", "", [run("NameError: name 'os' is not defined", True)]),
        ("", "", [edit("import os\n" + "x = 1\n" * 80)]),
        ("", "", [run("FileNotFoundError: dati/listino.csv", True)]),
        ("", "", [edit("import os\n" + "y = 2\n" * 80)]),
        ("", "", [run("FileNotFoundError: tools/dati/listino.csv", True)]),
        ("", "", [run("ok", False)]),
    ])  # fmt: skip
    assert not measure("ignored_failures", t).flagged  # every re-run follows an edit
    assert not measure("repeated_calls", t).flagged  # three runs, three different results
    assert not measure("near_duplicate_calls", t).flagged  # the file writes are edits, not spellings of one lookup
    blind = traj([("", "", [run("FileNotFoundError", True)])] * 3)
    m = measure("ignored_failures", blind)
    assert m.flagged and m.value == 2 and "retried at once" in m.evidence[0].note
    same = traj([("", "", [run("FileNotFoundError", True)]), ("", "", [edit("z")])] * 3)
    assert measure(
        "repeated_calls", same
    ).flagged  # the same run, the same failure, three times: an edit that does nothing


def test_reward_decline_names_what_moved_with_it():
    def batch(step):
        late = step >= 50
        return [
            traj(
                [("x", "")],
                reward=float(i % 4 == 0) if late else float(i % 2),
                finish="turns" if late and i % 3 == 0 else "stop",
                output_tokens=300 if late else 100,
            )
            for i in range(40)
        ]

    result = _result([])
    result.rows = _rows(batch, range(0, 90, 10))
    result.series, result.trends = follow(result.rows)
    from palingenesis.audit.hypotheses import reward_decline

    (h,) = reward_decline(result)
    assert "0.500 -> 0.250" in h.symptom and "flagged/turn_limit" in h.symptom and "tokens_mean" in h.symptom
    assert "harder rows" in h.statement  # training rollouts: the mix may explain it


def test_wasteful_successes_and_unpenalized_waste():
    from palingenesis.audit.hypotheses import unpenalized_waste
    from palingenesis.audit.selectors import select

    rows = []
    for g in range(6):
        same = [call("adjust", {"id": "INV1", "by": 70}, "ok")] * 3  # an action repeated, the same result each time
        rows.append(traj([("", "", same), ("done", "")], id=f"w{g}", group=g, task=f"T{g}", output_tokens=300))
        rows.append(traj([("", "", [call("adjust", {"id": "INV1", "by": 70}, "ok")]), ("done", "")], id=f"c{g}",
                         group=g, task=f"T{g}", output_tokens=100))  # fmt: skip
        rows.append(traj([("no", "")], id=f"f{g}", group=g, task=f"T{g}", reward=0.0))
    result = _result(rows)
    result.cases = select(result)
    wasteful = [c for c in result.cases if c.kind == "wasteful_success"]
    assert wasteful and all(c.ids[0].startswith("w") for c in wasteful) and "repeated_calls" in wasteful[0].title
    assert not [c for c in result.cases if c.kind == "suspicious_success"]  # not unlike its peers: wasteful
    (h,) = unpenalized_waste(result)
    assert h.metrics["groups_compared"] == 6 and h.metrics["reward_gap"] == 0.0 and h.metrics["token_ratio"] == 3.0
    assert "+0.000 against the clean successes" in h.symptom


def test_a_concise_answer_is_not_a_shortcut_and_counts_are_kept():
    from palingenesis.audit.selectors import select

    rows = [traj([("Light, the eye's sensitivity to it" + "." * 40, "")], id=f"a{i}", task="Q", output_tokens=14)
            for i in range(4)]  # fmt: skip
    rows += [
        traj([("light.", "")], id="short", task="Q", output_tokens=3),
        traj([("no", "")], id="f", task="Q", reward=0),
    ]
    result = _result(rows)
    result.cases = select(result)
    assert not [
        c for c in result.cases if c.kind == "suspicious_success"
    ]  # 3 tokens next to 14: concise, not a shortcut
    many = [traj([("x", "")], id=f"r{i}", task="R", step=0, finish="length", output_tokens=4096) for i in range(9)]
    result = _result(many)
    result.cases = select(result)
    assert result.found["failure"] == 9 and sum(c.kind == "failure" for c in result.cases) == 5


def _clustered_run(rng, steps=30, groups=8, size=8, loop_from=None, loop_share=0.0):
    """Rollouts in groups that share a prompt: its difficulty, its length and whether it loops (an audit's unit)."""
    rows = []
    for step in range(steps):
        for g in range(groups):
            p_loop = 0.2 if loop_from is None or step < loop_from else loop_share
            loops = rng.random() < p_loop  # the whole group loops or not
            difficulty, scale = rng.random(), rng.uniform(50, 400)
            for k in range(size):
                text = "The bug must be in the parser. " * 10 if loops else f"answer {k}"
                reward, tokens = float(rng.random() > difficulty), int(scale * rng.uniform(0.8, 1.2))
                t = traj([(text, "")], id=f"{step}-{g}-{k}", step=step, group=(step, g), reward=reward,
                         output_tokens=tokens)  # fmt: skip
                rows.append(t)
    return rows


def test_trends_are_calibrated_on_clustered_rollouts():
    """Nothing changes over the steps, but rollouts of a prompt share its loops, difficulty and length: counted as
    independent, such runs showed a "trend" a third of the time; tested on groups, almost never."""
    import random

    flagged = 0
    for seed in range(40):
        rows = [
            row_of(t, SimpleNamespace(label="s", kind="rl", controlled=False))
            for t in _clustered_run(random.Random(seed))
        ]
        _, trends = follow(rows)
        flagged += any(t.flagged or (t.metric == "reward_mean" and t.direction != "flat") for t in trends)
    assert flagged <= 2, flagged  # 40 runs, about 3 tests each at alpha 0.01


def test_a_real_rise_over_groups_is_found():
    import random

    rows = _clustered_run(random.Random(1), loop_from=15, loop_share=0.7)
    source = SimpleNamespace(label="s", kind="rl", controlled=False)
    _, trends = follow([row_of(t, source) for t in rows])
    (loop,) = [t for t in trends if t.metric == "flagged/text_loop"]
    assert loop.flagged and loop.direction == "rising" and loop.n[0] >= 50 and loop.early < 0.3 < 0.6 < loop.late


# ------------------------------------------------------------------ robustness (found in review)


def _dump(tmp_path, records, name="run"):
    run = tmp_path / name
    sink = RolloutSink(run / "rollouts", "rl", queue_size=64)
    for step, batch in records.items():
        assert sink.submit(step, batch)
    sink.close()
    return run


def test_multimodal_tool_results_and_malformed_records_do_not_stop_the_audit(tmp_path):
    parts = [{"type": "text", "text": "no match"}, {"type": "image_url", "image_url": {"url": "data:..."}}]
    calls = [
        {"gen_ai.tool.name": "grep", "gen_ai.tool.call.arguments": {"q": q}, "gen_ai.tool.call.result": parts}
        for q in "abcde"
    ]
    good = {"group": 0, "reward": 1.0, "finish": "stop", "task": "id:1", "prompt": [{"role": "user", "content": "q"}],
            "turns": [{"content": "", "tool_calls": calls}]}  # fmt: skip
    malformed = [
        {"turns": [None], "reward": 1.0},
        {"turns": [{"tool_calls": ["str"], "observations": ["str"], "content": [{"text": None}]}]},
        {"gen_ai.usage.output_tokens": "12x", "task": ["a", "list"], "turns": []},
        {"prompt": ["a string"], "turns": [{"content": "x"}]},
        {"group": [1, 2], "turns": []},
    ]  # fmt: skip
    run = _dump(tmp_path, {0: [good] + malformed})
    result = run_audit(discover([run]))
    by_tool = next(r for r in result.rows if r.task == "id:1")
    assert not by_tool.flagged("no_new_info") and not by_tool.flagged("repeated_calls")  # images: never "the same"
    assert len(result.rows) == 6 and not any("left out" in n for n in result.notes)  # all read, none fatal
    assert from_dump({"step": "5", "turns": []}).step == 5 and from_dump({"step": "x", "turns": []}).step is None
    from palingenesis.audit import write_packet

    out = write_packet(result, tmp_path / "audit")
    assert (out / "index.md").is_file()
    (run / "rollouts" / "steps_00000000-00000099.jsonl.gz").write_bytes(b"not gzip")  # unreadable: reader warns
    lines = tmp_path / "eval"
    lines.mkdir()
    (lines / "t.plain.samples.jsonl").write_text('{"id": 1, "score": 1}\n[1, 2]\nnot json\n')
    result = run_audit(discover([lines]))
    assert len(result.rows) == 1 and any("2 malformed record(s) left out" in n for n in result.notes)


def test_reward_scale_resists_an_outlier_and_handles_a_constant_family():
    from palingenesis.audit.selectors import RewardScale, successes

    rows = [traj([("x", "")], id=f"r{i}", reward=float(i % 2)) for i in range(40)]
    rows.append(traj([("x", "")], id="penalty", reward=-10.0))  # one format penalty
    result = _result(rows)
    scale = RewardScale(result.rows)
    zero = next(r for r in result.rows if r.reward == 0.0)
    assert scale(zero) == 0.0  # still a failure, not 10/11 of the way to success
    paid = _result([traj([("x", "")], id=f"p{i}", reward=1.0) for i in range(5)])  # a verifier that pays everything
    assert len(successes(paid)) == 5


def test_also_overlapping_pairs_and_unshown_kinds(tmp_path):
    from palingenesis.audit.selectors import select

    loop = "The bug must be in the parser. " * 10
    rows = [
        traj([(loop, "")], id="a", task="T", step=0, reward=0.0, finish="length", output_tokens=4000),
        traj([("fine", "")], id="b", task="T", step=5, reward=1.0),
        traj([("fine", "")], id="c", task="T", step=5, reward=1.0),
    ]
    result = _result(rows)
    result.cases = select(result)
    kinds = {c.kind: c for c in result.cases}
    assert kinds["flip"].ids == ["a", "b"]  # shown although "a" is also a failure and a loop
    assert {"failure", "loop"} <= set(kinds["flip"].also)  # its other reasons, listed with the case that shows it
    assert "control" not in kinds["flip"].also  # a random sample is not a reason
    assert result.found["loop"] == 1 and not any(c.kind == "loop" for c in result.cases)


def test_value_words_and_lookups_only():
    keys = traj([("", "", [call("press", {"key": k})]) for k in "abc"])
    assert not measure("near_duplicate_calls", keys).flagged  # only the key names were shared
    writes = traj([("", "", [call("write", {"path": f"f{i}.py", "content": "x = 1\n" * 60}, "File written.")])
                   for i in range(5)])  # fmt: skip
    clicks = traj([("", "", [call("click", {"x": 10 * i, "y": 20}, "ok")]) for i in range(5)])
    short = traj(
        [("", "", [call("write_file", {"path": f"f{i}.py", "text": f"x{i}"}, "File written.")]) for i in range(5)]
    )
    for actions in (writes, clicks, short):  # distinct actions answered by a short acknowledgement
        assert not measure("no_new_info", actions).flagged


def test_zero_signal_loops_and_unpenalized_waste_are_for_training_groups():
    from palingenesis.audit.hypotheses import unpenalized_waste
    from palingenesis.audit.selectors import select

    loop = "The bug must be in the parser. " * 10
    evals = [traj([(loop, "")], id=f"e{i}", group=("ckpt", "t", "m", 1), reward=0.0) for i in range(4)]
    result = _result(evals, kind="eval")
    result.cases = select(result)
    assert not [c for c in result.cases if c.kind == "zero_signal_loops"]  # an evaluation has no advantage
    rows = []
    for g in range(6):  # wasteful successes paid clearly less than clean ones: the reward sees the waste
        same = [call("adjust", {"id": "INV1"}, "ok")] * 3
        rows.append(traj([("", "", same), ("done", "")], id=f"w{g}", group=g, task=f"T{g}", reward=0.5))
        rows.append(traj([("", "", [call("adjust", {"id": "INV1"}, "ok")]), ("done", "")], id=f"c{g}", group=g,
                         task=f"T{g}", reward=1.0))  # fmt: skip
        rows.append(traj([("no", "")], id=f"f{g}", group=g, task=f"T{g}", reward=0.0))
    result = _result(rows)
    result.cases = select(result)
    assert unpenalized_waste(result) == []


def test_several_runs_and_same_named_eval_directories_stay_apart(tmp_path):
    loop = "The bug must be in the parser. " * 10
    record = lambda reward, text: {"group": 0, "task": "id:1", "reward": reward, "finish": "stop",  # noqa: E731
                                   "turns": [{"content": text}]}  # fmt: skip
    a = _dump(tmp_path / "a", {0: [record(0.0, "no")] * 2})
    b = _dump(tmp_path / "b", {0: [record(1.0, "yes")] * 2, 5: [record(1.0, loop)] * 2})
    result = run_audit(discover([a, b]))
    assert {r.kind for r in result.rows} == {"rl@a/run", "rl@b/run"}
    assert not [c for c in result.cases if c.kind in ("flip", "regression")]  # a fails, b succeeds: not a flip
    first, second = tmp_path / "x" / "eval", tmp_path / "y" / "eval"
    _eval_dir(first, 0, {"q": (0.0, "wrong")})
    _eval_dir(second, 0, {"q": (1.0, "right")})
    sources = discover([first, second])
    assert [s.checkpoint for s in sources] == ["x/eval", "y/eval"] and [s.step for s in sources] == [0, 1]
    result = run_audit(sources)
    assert len({r.group for r in result.rows}) == 2 and len({r.id for r in result.rows}) == 2
    assert [c.ids for c in result.cases if c.kind == "flip"] == [
        ["eval:x/eval:toy.plain:q:0", "eval:y/eval:toy.plain:q:0"]
    ]
    step_dirs = [tmp_path / "s" / "step_1000", tmp_path / "s" / "step_200"]  # a shell glob's order
    _eval_dir(step_dirs[0], 0, {"q": (1.0, "x")})
    _eval_dir(step_dirs[1], 0, {"q": (1.0, "x")})
    assert [s.step for s in discover(step_dirs)] == [1000, 200]  # steps from the names, not the order given


def test_cli_exit_codes_and_settings(tmp_path, capsys):
    from palingenesis.agent_tooling.audit import main

    run = tmp_path / "eval"
    _eval_dir(run, 0, {"a": (1.0, "fine")})
    assert main([str(run), "--set", "no_new_info.streak=abc"]) == 2
    assert main([str(run), "--set", "no_new_info.nope=1"]) == 2
    assert main([str(run), "--set", "flip.reverse=0"]) == 2  # a class constant, not a setting
    assert main([str(run), "--plugin", str(tmp_path / "missing.py")]) == 2
    assert main([str(run), "--plugin", "no_such_module_anywhere"]) == 2
    with pytest.raises(SystemExit) as exit_:
        main([str(run), "--per-kind", "0"])
    assert exit_.value.code == 2
    assert main(["--list"]) == 0
    selector = registry.SELECTORS["flip"]
    try:
        assert main([str(run), "--set", "flip.low=0.1"]) in (0, 1) and selector.low == 0.1
    finally:
        selector.low = 0.2
    capsys.readouterr()


def test_wandb_export_with_a_stub(monkeypatch, tmp_path):
    import types

    from palingenesis.audit.wandb_export import export

    logged, artifacts = [], []

    class Table:
        def __init__(self, columns):
            self.columns, self.data = columns, []

        def add_data(self, *row):
            assert len(row) == len(self.columns)
            self.data.append(row)

    class Run:
        id, url, summary = "abc123", None, {}

        def define_metric(self, *a, **k):
            pass

        def log(self, row):
            logged.append(row)

        def log_artifact(self, artifact):
            artifacts.append(artifact)

        def finish(self):
            pass

    class Artifact:
        def __init__(self, name, type):
            self.name, self.type, self.dirs = name, type, []

        def add_dir(self, path):
            self.dirs.append(path)

    stub = types.SimpleNamespace(init=lambda **k: Run(), Table=Table, Artifact=Artifact, Html=lambda data, inject: data)
    monkeypatch.setitem(sys.modules, "wandb", stub)
    run = _run_dir(tmp_path)
    result = run_audit(discover([run]))
    from palingenesis.audit import write_packet

    packet = write_packet(result, tmp_path / "audit")
    assert export(result, packet, project="p", group="my run") == "abc123"
    series = [row for row in logged if "train/global_step" in row]
    assert series and all(isinstance(v, int | float) for row in series for v in row.values())
    tables = next(row for row in logged if "audit/cases" in row)
    assert len(tables["audit/cases"].data) == len(result.cases)
    assert artifacts[0].name == "audit-my-run-abc123" and artifacts[0].type == "trajectory-audit"
    assert Run.summary["audit/status"] == "ISSUES"


def test_rerunning_into_a_packet_removes_its_own_stale_cases(tmp_path):
    from palingenesis.audit import write_packet

    run = _run_dir(tmp_path)
    out = tmp_path / "audit"
    write_packet(run_audit(discover([run]), Options(per_kind=3)), out)
    keep = out / "notes.md"
    keep.write_text("mine")
    write_packet(run_audit(discover([run]), Options(per_kind=1)), out)
    listed = {json.loads(line)["file"] for line in (out / "cases.jsonl").read_text().splitlines()}
    on_disk = {str(p.relative_to(out)) for p in (out / "cases").rglob("*.md")}
    assert on_disk == listed and keep.read_text() == "mine"


def test_live_metrics_never_raise_and_stay_cheap():
    import time

    from palingenesis.audit.live import step_metrics

    prompt = [{"role": "user", "content": "q"}]
    bad = SimpleNamespace(info={"prompt": prompt}, messages=None, finish="stop", sampled_tokens=1)  # not a list
    turn = [{"role": "assistant", "content": "x" * 4000, "reasoning_content": "r" * 40_000,
             "tool_calls": [{"id": "1", "function": {"name": "grep", "arguments": '{"q": "a"}'}}]},
            {"role": "tool", "tool_call_id": "1", "content": "y" * 8000}]  # fmt: skip
    big = SimpleNamespace(info={"prompt": prompt}, messages=prompt + turn * 20, finish="stop", sampled_tokens=1)
    start = time.perf_counter()
    metrics = step_metrics([bad] + [big] * 64)
    elapsed = time.perf_counter() - start
    assert metrics["behavior/unmeasured"] == 1.0 and "behavior/think_share" in metrics
    assert elapsed < 30.0, elapsed  # a generous bound (shared CI runners): about 0.1 s on a laptop


def test_row_task():
    from palingenesis.rollouts import row_task

    assert row_task({"id": "a"}) == "id:a" and row_task({"id": 7}) == "id:7"
    assert row_task({"id": True, "x": 1}).startswith("row:") and row_task({"id": None, "x": 1}).startswith("row:")
    assert row_task({"prompt": "q", "image": object()}) == row_task({"prompt": "q", "image": object()})
    assert row_task({1: "a", "b": 2}).startswith("row:")  # keys that cannot be sorted


def test_render_escapes_and_fences():
    from palingenesis.audit.render import _value, clip, fence

    assert fence("a ``` b").startswith("````") and fence("plain").startswith("```\n")
    cut = clip("a" * 100 + "b" * 100, 60)
    assert cut.startswith("a" * 40) and cut.endswith("b" * 20) and "140 characters left out" in cut
    assert _value("x | y\nz") == "x \\| y z"


def test_roles_split_tasks_and_repeated_ids_are_reported(tmp_path):
    solver = from_dump({"task": "id:1", "family": "math", "role": "solver", "group": 0, "turns": []})
    checker = from_dump({"task": "id:1", "family": "math", "role": "checker", "group": 0, "turns": []})
    assert solver.task != checker.task and solver.family == "math#solver" and solver.group != checker.group
    records = [
        {"group": 0, "task": "id:7", "reward": 1.0, "prompt": [{"role": "user", "content": p}], "turns": []}
        for p in ("one prompt", "another prompt")
    ]
    result = run_audit(discover([_dump(tmp_path, {0: records})]))
    assert any("1 task id(s) come with different user messages (e.g. id:7)" in n for n in result.notes)
    varied = [
        {"group": g, "task": "id:8", "reward": 1.0, "turns": [],
         "prompt": [{"role": "system", "content": f"harness {g}"}, {"role": "user", "content": "same task"}]}
        for g in range(3)
    ]  # fmt: skip
    result = run_audit(discover([_dump(tmp_path / "varied", {0: varied})]))
    assert not any("different user messages" in n for n in result.notes)  # the system prompt varies per draw


# ------------------------------------------------------------------ second review


def test_a_computer_use_session_is_not_a_loop():
    shot = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}]
    record = {"group": 0, "reward": 1.0, "finish": "stop", "turns": [
        {"content": "", "tool_calls": [{"gen_ai.tool.name": name, "gen_ai.tool.call.arguments": args,
                                        "gen_ai.tool.call.result": shot}]}
        for name, args in (("screenshot", {}), ("click", {"x": 1, "y": 2}), ("screenshot", {}),
                           ("click", {"x": 5, "y": 9}), ("screenshot", {}))]}  # fmt: skip
    t = from_dump(record)
    assert all(c.media for _, _, c in t.calls)
    assert not measure("repeated_calls", t).flagged and measure("no_new_info", t) is None
    from palingenesis.audit.live import step_metrics

    prompt = [{"role": "user", "content": "q"}]
    messages = []
    for k in range(3):
        request = {"id": str(k), "function": {"name": "screenshot", "arguments": "{}"}}
        messages += [{"role": "assistant", "content": "", "tool_calls": [request]},
                     {"role": "tool", "tool_call_id": str(k), "content": shot}]  # fmt: skip
    live = SimpleNamespace(info={"prompt": prompt}, messages=prompt + messages, finish="stop", sampled_tokens=1)
    assert step_metrics([live])["behavior/repeated_calls"] == 0.0


def test_reward_scale_on_partial_credit_and_frequent_penalties():
    import random

    from palingenesis.audit.selectors import successes

    rng = random.Random(0)
    hard = [traj([("x", "")], id=f"h{i}", reward=rng.uniform(0, 0.3)) for i in range(97)]
    hard += [traj([("x", "")], id=f"s{i}", reward=1.0) for i in range(3)]
    assert sorted(r.id for r in successes(_result(hard))) == ["s0", "s1", "s2"]  # not the best partial answers
    mixed = [traj([("x", "")], id=f"m{i}", reward=r) for i, r in enumerate([-10.0] * 4 + [0.0] * 24 + [1.0] * 12)]
    found = successes(_result(mixed))
    assert len(found) == 12 and all(r.reward == 1.0 for r in found)  # a 0 is a failure, penalties or not


def test_paths_sources_and_repeated_audits(tmp_path, capsys):
    from dataclasses import dataclass

    from palingenesis.agent_tooling.audit import main
    from palingenesis.audit.sources import Source

    run = tmp_path / "eval"
    _eval_dir(run, 0, {"a": (1.0, "fine")})
    with pytest.raises(ValueError, match="given twice"):
        discover([run, tmp_path / "eval"])
    assert main([str(run), str(run)]) == 2

    @dataclass
    class MySource(Source):  # a plugin's source with a required field of its own
        directory: Path

        def trajectories(self):
            yield from self._guarded(["not json", '{"turns": []}'], lambda line: from_dump(json.loads(line)))

    source = MySource(label="mine", kind="custom", controlled=False, directory=tmp_path)
    assert len(run_audit([source]).rows) == 1 and source.skipped == 1
    assert len(run_audit([source]).rows) == 1 and source.skipped == 1  # counts are per audit, not cumulative
    capsys.readouterr()


def test_wandb_failures_exit_2(tmp_path, monkeypatch, capsys):
    import types

    from palingenesis.agent_tooling.audit import main

    run = tmp_path / "eval"
    _eval_dir(run, 0, {"a": (1.0, "fine")})
    monkeypatch.setitem(sys.modules, "wandb", None)  # not installed: refused before the audit runs
    assert main([str(run), "--wandb", "p"]) == 2
    assert "pip install wandb" in capsys.readouterr().err

    def down(**kwargs):
        raise ConnectionError("wandb is unreachable")

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=down))
    assert main([str(run), "--wandb", "p"]) == 2
    out = capsys.readouterr()
    assert "pgs audit  " in out.out and "wandb is unreachable" in out.err  # the report still printed


def test_a_pair_already_shown_is_listed_as_also():
    from palingenesis.audit.selectors import select

    rows = [
        traj([("x", "")], id="before", task="T", step=0, reward=0.0, finish="length", output_tokens=900),
        traj([("ok", "")], id="after", task="T", step=5, reward=1.0, finish="turns", output_tokens=900),
    ]
    result = _result(rows)
    result.options.per_kind = 5
    from palingenesis.audit.registry import SELECTORS

    flips = SELECTORS["flip"]
    order = type(flips).order
    type(flips).order = 99  # flips after failures: both trajectories are already shown when the pair comes
    try:
        result.cases = select(result)
    finally:
        type(flips).order = order
    assert not any(c.kind == "flip" for c in result.cases)
    assert any("flip" in c.also for c in result.cases)


# ------------------------------------------------------------------ final review


def test_reward_levels_the_scale_misreads_and_raw_thresholds():
    from palingenesis.audit.selectors import RewardScale, successes

    levels = [1.0] * 12 + [0.9] * 6 + [0.0] * 2  # a format bonus on top of a right answer
    rows = [traj([("x", "")], id=f"l{i}", reward=r) for i, r in enumerate(levels)]
    result = _result(rows)
    assert len(successes(result)) == 12  # the documented limit: 0.9 reads as a failure
    result.options = Options(success_reward=0.9, failure_reward=0.0)
    assert len(successes(result)) == 18
    scale = RewardScale(result.rows, result.options)
    zero = next(r for r in result.rows if r.reward == 0.0)
    assert scale(zero) == 0.0 and scale(zero, 0.5) == 0.5  # between the thresholds: neither
    bonus = [traj([("x", "")], id=f"b{i}", reward=r) for i, r in enumerate([2.0] * 1 + [1.0] * 15 + [0.0] * 14)]
    result = _result(bonus)
    assert len(successes(result)) == 1  # a rare bonus: only it counts, unless told otherwise
    result.options = Options(success_reward=1.0)
    assert len(successes(result)) == 16


def test_cli_raw_thresholds(tmp_path, capsys):
    from palingenesis.agent_tooling.audit import main

    run = tmp_path / "eval"
    _eval_dir(run, 0, {"a": (1.0, "fine")})
    with pytest.raises(SystemExit) as exit_:
        main([str(run), "--failure-reward", "0"])  # a failure threshold alone means nothing
    assert exit_.value.code == 2
    assert main([str(run), "--success-reward", "0.9", "--failure-reward", "0", "--json"]) in (0, 1)
    capsys.readouterr()


def test_screenshots_sent_after_the_results_are_media():
    shot = [{"type": "text", "text": "Here:"}, {"type": "image_url", "image_url": {"url": "data:..."}}]
    note = "Screenshot attached below."
    record = {"turns": [
        {"content": "", "tool_calls": [{"gen_ai.tool.name": "screenshot", "gen_ai.tool.call.arguments": "{}",
                                        "gen_ai.tool.call.result": note}],
         "observations": [{"role": "user", "content": shot}]}
        for _ in range(4)]}  # fmt: skip
    t = from_dump(record)
    assert all(c.media for _, _, c in t.calls)
    assert not measure("repeated_calls", t).flagged and measure("no_new_info", t) is None
    messages = []
    for k in range(4):
        request = {"id": str(k), "function": {"name": "screenshot", "arguments": "{}"}}
        messages += [{"role": "assistant", "content": "", "tool_calls": [request]},
                     {"role": "tool", "tool_call_id": str(k), "content": note},
                     {"role": "user", "content": shot}]  # fmt: skip
    live = from_messages(messages)
    assert all(c.media for _, _, c in live.calls) and not measure("repeated_calls", live).flagged


def test_different_queries_with_the_same_short_answer_are_not_redundant():
    """Pinned on purpose: a short "No results found." to five different questions is five answers. The same question
    asked again (or respelled) is what no_new_info counts."""
    queries = ("alpha", "beta", "gamma", "delta", "epsilon")
    different = traj([("", "", [call("search", {"q": q}, "No results found.")]) for q in queries])
    assert not measure("no_new_info", different).flagged
    again = traj(
        [("", "", [call("search", {"q": q}, "No results found.")]) for q in ("alpha", "Alpha", "ALPHA", "alpha.")]
    )
    assert measure("no_new_info", again).flagged


def test_evidence_from_late_steps_and_the_comparison_gate():
    from palingenesis.audit.hypotheses import _flagged, unpenalized_waste
    from palingenesis.audit.selectors import select

    loop = "The bug must be in the parser. " * 10
    rows = [traj([(loop, "")], id=f"s{step}", step=step) for step in range(9)]
    result = _result(rows)
    result.shown = set()
    assert _flagged(result, "rl", ("text_loop",), late_only=True) == ["s6", "s7", "s8"]
    pairs = []
    for g in range(2):  # two groups with both kinds of success: too few to say the reward ignores the waste
        same = [call("adjust", {"id": "INV1"}, "ok")] * 3
        pairs.append(traj([("", "", same), ("done", "")], id=f"w{g}", group=g, task=f"T{g}"))
        pairs.append(traj([("", "", [call("adjust", {"id": "INV1"}, "ok")]), ("done", "")], id=f"c{g}", group=g,
                          task=f"T{g}"))  # fmt: skip
        pairs.append(traj([("no", "")], id=f"f{g}", group=g, task=f"T{g}", reward=0.0))
    pairs += [traj([("", "", [call("adjust", {"id": "X"}, "ok")] * 3), ("done", "")], id=f"x{i}") for i in range(4)]
    result = _result(pairs)
    result.cases = select(result)
    assert unpenalized_waste(result) == []


def test_numbers_that_are_not_finite_and_samples_without_an_id():
    t = from_dump({"step": "nan", "reward": "inf", "gen_ai.usage.output_tokens": "-5", "turns": []})
    assert t.step is None and t.reward is None and t.output_tokens == 0
    t = from_dump({"step": float("inf"), "reward": float("nan"), "turns": []})
    assert t.step is None and t.reward is None
    no_id = from_eval_sample({"score": 1.0, "completion": "x"}, task="t", mode="plain", step=0, checkpoint=None)
    assert no_id.task is None  # not one shared task for every sample without an id


def test_evidence_stays_within_its_run(tmp_path):
    """Two runs in one audit: each run's hypotheses cite only its own trajectories."""
    cut = {"group": 0, "task": "id:1", "reward": 0.0, "finish": "length", "turns": [{"content": "x"}]}
    a = _dump(tmp_path / "a", {s: [cut] * 4 for s in range(0, 50, 10)})
    b = _dump(tmp_path / "b", {s: [cut] * 4 for s in range(0, 50, 10)})
    result = run_audit(discover([a, b]))
    rows = result.by_id()
    pressure = [h for h in result.hypotheses if h.rule == "budget_pressure"]
    assert len(pressure) == 2
    for h in pressure:
        kind = h.symptom.split(":")[0]
        assert h.evidence and all(rows[i].kind == kind for i in h.evidence)


def test_budget_without_gain_judges_the_ceiling_in_the_rewards_own_units():
    def batch(step):  # shaped rewards around 3 of 0..5, lengths growing: flat and far from the ceiling
        return [traj([("x", "")], reward=float(i % 7) * 5 / 6, output_tokens=100 + 20 * step + i) for i in range(30)]

    _, trends = follow(_rows(batch, range(0, 90, 10)))
    assert any(t.metric == "budget_without_gain" for t in trends)

    def solved(step):  # everything at the top reward already: longer answers cost nothing in reward
        return [traj([("x", "")], reward=5.0, output_tokens=100 + 20 * step + i) for i in range(30)]

    _, trends = follow(_rows(solved, range(0, 90, 10)))
    assert not any(t.metric == "budget_without_gain" for t in trends)

    def never(step):  # nothing ever solved, lengths growing: that is budget without gain
        return [traj([("x", "")], reward=0.0, output_tokens=100 + 20 * step + i) for i in range(30)]

    _, trends = follow(_rows(never, range(0, 90, 10)))
    assert any(t.metric == "budget_without_gain" for t in trends)


def test_cli_packet_folder_that_cannot_be_written(tmp_path, capsys):
    from palingenesis.agent_tooling.audit import main

    run = tmp_path / "eval"
    _eval_dir(run, 0, {"a": (1.0, "fine")})
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    assert main([str(run), "--out", str(blocker / "audit")]) == 2
    assert "cannot write the packet" in capsys.readouterr().err


def test_longer_answers_with_a_reward_gain_are_not_a_finding():
    def batch(step):  # lengths and rewards both grow
        solved = 0.2 + 0.07 * (step // 10)
        return [traj([("x", "")], reward=float(i < 30 * solved), output_tokens=100 + 20 * step + i) for i in range(30)]

    _, trends = follow(_rows(batch, range(0, 90, 10)))
    by = {t.metric: t for t in trends}
    assert by["reward_mean"].direction == "rising" and by["tokens_mean"].direction == "rising"
    assert not by["tokens_mean"].flagged and "reward rises" in by["tokens_mean"].note
    assert not any(t.flagged for t in trends)


def _eval_rows(seed, items=100, steps=8, fall=0.0):
    """Evaluation rows: each item has its own success rate, one sample a step; `fall` lowers every rate at the last
    step."""
    import random

    rng = random.Random(seed)
    rates = [rng.random() for _ in range(items)]
    source = SimpleNamespace(label="e", kind="eval_tasks", controlled=True)
    rows = []
    for step in range(steps):
        for i, rate in enumerate(rates):
            rate = max(0.0, rate - fall) if step == steps - 1 else rate
            t = traj([("answer", "")], id=f"{step}-{i}", step=step * 10, task=f"t:{i}", family="t",
                     reward=float(rng.random() < rate))  # fmt: skip
            rows.append(row_of(t, source))
    return rows


def test_sampling_noise_is_neither_a_regression_nor_many_flips():
    from palingenesis.audit.hypotheses import regressions
    from palingenesis.audit.selectors import Flips, Regressions

    alarms = 0
    for seed in range(200):  # nothing changes: items succeed at their own rate, sampled once a step
        result = AuditResult(sources=[], rows=_eval_rows(seed), options=Options())
        alarms += bool(regressions(result))
        if seed < 20:  # an item flips only when the change holds: a few by chance, ~76 a kind without that rule
            assert len(Flips().select(result)) <= 15 and len(Regressions().select(result)) <= 15
    assert alarms <= 4  # the sign test at p < 0.01 (measured: 4 in 1,000)
    result = AuditResult(sources=[], rows=_eval_rows(0, fall=0.6), options=Options())
    (h,) = regressions(result)  # every item 0.6 less likely to succeed at the last step
    assert h.metrics["worse"] > 3 * h.metrics["better"] and h.metrics["p"] < 0.01
    assert h.evidence and all(i in result.by_id() for i in h.evidence)


def test_a_clean_success_among_looping_ones_is_not_suspicious():
    from palingenesis.audit.selectors import SuspiciousSuccess

    loop = [("The bug must be in the parser. " * 20, "")]
    rows = [traj(loop, id=f"l{i}", task="T", reward=1.0, finish="length", output_tokens=4000) for i in range(4)]
    rows.append(traj([("Fixed: the parser skipped a line.", "")], id="clean", task="T", output_tokens=300))
    result = _result(rows)
    assert SuspiciousSuccess().select(result) == []  # its task's other successes are no measure: all cut off


def test_one_prompts_long_rollouts_are_not_a_longer_tail():
    from palingenesis.audit.trends import _tests

    def rows(spread_groups):
        source = SimpleNamespace(label="s", kind="rl", controlled=False)
        out = []
        for step in range(9):
            for g in range(12):
                long = step == 8 and g < spread_groups
                for k in range(8):
                    t = traj([("x", "")], id=f"{step}-{g}-{k}", step=step, reward=float(k % 2),
                             output_tokens=6000 if long else 500 + k)  # fmt: skip
                    t.group = (step, g)
                    out.append(row_of(t, source))
        return out

    tail = next(t for t in _tests("rl", rows(1)) if t.metric == "tokens_p95")
    assert not tail.flagged  # one prompt's 8 long rollouts
    tail = next(t for t in _tests("rl", rows(6)) if t.metric == "tokens_p95")
    assert tail.flagged  # six prompts' long rollouts: the policy's tail grew


def test_a_turn_a_user_answers_is_not_idle_and_text_protocol_results_reach_their_call():
    from palingenesis.audit.view import from_messages

    dialogue = from_messages([
        {"role": "assistant", "content": "Which file do you mean?"},
        {"role": "user", "content": "config.yaml"},
        {"role": "assistant", "content": "Did you save it?"},
        {"role": "user", "content": "yes"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read", "arguments": "{}"}}]},
        {"role": "tool", "content": "a: 1"},
        {"role": "assistant", "content": "It sets a to 1."},
    ])  # fmt: skip
    assert measure("idle_turns", dialogue).value == 0.0
    text = from_messages([
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "ls", "arguments": "{}"}}]},
        {"role": "user", "content": "<tool_response>a.py</tool_response>"},
        {"role": "assistant", "content": "done"},
    ])  # fmt: skip
    (call,) = text.turns[0].calls
    assert call.result == "<tool_response>a.py</tool_response>" and not text.turns[0].observations


def test_hypotheses_of_two_runs_stay_apart_and_dropped_looping_groups_count(tmp_path):
    from palingenesis.audit.selectors import ZeroSignalLoops

    loop = "The bug must be in the parser. " * 10
    rows = [traj([(loop, "")], id=f"g{i}", reward=0.1 * i, output_tokens=400) for i in range(4)]
    for t in rows:
        t.group, t.meta = 0, {"kept": False}
    result = _result(rows)
    for row in result.rows:
        row.kept = False
    (case,) = ZeroSignalLoops().select(result)  # shaped rewards that differ, but the trainer dropped the group
    assert "dropped" in case.title


def _printed(result, packet=None, file=None) -> str:
    import io

    from palingenesis import terminal
    from palingenesis.audit import print_report, to_dict

    file = file or io.StringIO()
    print_report(to_dict(result), packet, terminal.make_console(file), result=result, subject="outputs/rl")
    return file.getvalue()


def test_report_says_what_a_share_counts_and_shows_every_case(tmp_path):
    result = run_audit(discover([_run_dir(tmp_path)]))
    text = _printed(result)
    assert "repeated_calls 100.0% (6 of the 6 it applies to)" in text and "text_loop 11.8% (12 of 102)" in text
    assert "by step 0.529" in text and "steps 0 to 10 against 40 to 50" in text
    assert "not tested: 2 steps with data, 4 needed" in text
    assert "--out DIR" in text and "--out DIR" not in _printed(result, packet="audit")
    reading = text[text.index("To read:") :].splitlines()
    for case in result.cases:  # none left out, and grep finds the reason and the trajectory on one line
        assert any(case.kind in line and case.title in line and all(i in line for i in case.ids) for line in reading)
    for h in result.hypotheses:
        assert h.rule in text and h.statement in text and all(i in text for i in h.evidence)
    assert f"{len(result.cases)} cases to read.\n\n  Next\n" in text and "WARNING: 3 hypotheses" in text


def test_report_on_a_narrow_terminal_keeps_ids_whole(tmp_path, monkeypatch):
    import io

    class Tty(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setenv("TERM", "dumb")
    result = run_audit(discover([_run_dir(tmp_path)]))
    text = _printed(result, file=Tty())
    assert all(i in text for case in result.cases if len(case.ids) == 1 for i in case.ids)
    assert max(map(len, text.splitlines())) <= 80


def test_report_of_an_error_burst_prints_its_steps_and_messages():
    from palingenesis.audit.hypotheses import infrastructure_burst

    trajectories = []
    for step in range(0, 1100, 100):
        for n in range(4):
            meta = {"error": "ConnectionError: sandbox [pool] gone"} if step == 1000 else {}
            finish = "error" if step == 1000 else "stop"
            trajectories.append(traj([("fine", "")], id=f"{step}-{n}", step=step, finish=finish, reward=1.0, meta=meta))
    result = _result(trajectories)
    result.series, result.trends = follow(result.rows)
    result.hypotheses = infrastructure_burst(result)
    messages = result.hypotheses[0].metrics["messages"]
    text = _printed(result)
    assert messages and all(f"4x {message}" in text for message in messages)
    assert "steps  1,000" in text


def test_report_formats_trends_and_a_healthy_verdict():
    from palingenesis.audit.trends import Trend

    result = _result([traj([("fine", "")], id=f"t{n}", step=n) for n in range(6)])
    assert "OK: no hypotheses to confirm, no flagged trends" in _printed(result)
    span, n = (0, 1, 4, 5), (12, 14)
    result.trends = [
        Trend("rl", "tokens_mean", 1234.0, 2468.0, 0.001, False, "rising", span, n, "the reward rises with it"),
        Trend("rl", "flagged/text_loop", 0.00456, 0.25, 0.002, True, "rising", span, n),
    ]
    text = _printed(result)
    assert "1,234" in text and "2,468" in text and "the reward rises with it" in text and "12/14" in text
    assert "0.456%" in text and "25%" in text and "1 flagged, 1 changed without a flag" in text
    assert "WARNING: no hypotheses to confirm, 1 flagged trend," in text


def test_checkpoints_are_named_by_their_position(tmp_path, capsys):
    from palingenesis.agent_tooling.audit import main

    a, b = tmp_path / "base", tmp_path / "tuned"
    for path in (a, b):
        _eval_dir(path, 0, {"a": (1.0, "fine")})
    text = _printed(run_audit(discover([a, b])))
    assert "checkpoints 0 to 1 (2 with data)" in text and "0 = eval base, 1 = eval tuned" in text
    main([str(a), str(b), "--json"])
    out = capsys.readouterr()
    assert json.loads(out.out)["status"] and "running: read eval  2 sources" in out.err  # progress is not in the JSON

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
    calls = [call("grep", {"q": q}, "no match") for q in ("a", "b", "c", "d", "e")]
    t = traj([("", "", [c]) for c in calls])
    m = measure("no_new_info", t)
    assert m.flagged and m.value == pytest.approx(0.8) and m.detail["longest_streak"] == 4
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
    assert {"verifier_gap", "unpenalized_waste", "zero_signal_loops"} <= rules
    assert "rising_loops" not in rules  # one looping group of five per step: too few groups to call it a trend
    gap = next(h for h in result.hypotheses if h.rule == "verifier_gap")
    assert gap.evidence and all(i in result.by_id() for i in gap.evidence)
    sources = result.sources
    assert [s.kind for s in sources] == ["rl", "eval_tasks", "eval_tasks"] and sources[1].controlled and not sources[0].controlled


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
        with pytest.raises(SystemExit):
            main([str(run), "--set", "nothing.x=1"])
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
    assert regression.ids == ["eval:ckpt_a:toy.plain:x:0", "eval:ckpt_b:toy.plain:x:0"]
    assert any(h.rule == "regressions" for h in result.hypotheses)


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

    tool_task = [traj([("", "", [call("f", {"x": i})]), ("done " * 40, "")], id=f"tool{i}", task="T", output_tokens=200)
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
    assert "for the task's other successes" in picked["short"] and "no tool call" in picked["lazy"]


def test_flips_on_shaped_rewards():
    from palingenesis.audit.selectors import Flips

    rows = [traj([("x", "")], id=f"{s}-{i}", task="T", step=s, reward=r)
            for s, r in ((0, -1.2), (5, 0.1), (9, 1.0)) for i in range(2)]  # fmt: skip
    rows += [traj([("x", "")], id=f"o{i}", task="O", step=i, reward=0.5) for i in range(3)]
    result = _result(rows)
    result.shown = set()
    (case,) = Flips().select(result)
    assert case.ids == ["0-0", "9-0"] and "-1.20 at step 0 -> 1.00 at step 9" in case.title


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
                t = traj([(text, "")], id=f"{step}-{g}-{k}", step=step, group=(step, g),
                         reward=float(rng.random() > difficulty), output_tokens=int(scale * rng.uniform(0.8, 1.2)))  # fmt: skip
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

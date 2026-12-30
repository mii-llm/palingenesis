"""Comprehensive tests for `pgs loops` (Steps 1-4) and Gap 4 (`pgs dpo mine` on current RL dumps).

Runs CPU-only and offline (`CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1`).
"""

from __future__ import annotations

import asyncio
import copy
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from palingenesis.audit.view import Call, from_dump, from_messages
from palingenesis.config import Config
from palingenesis.eval.direct import score_samples
from palingenesis.eval.report import table as report_table
from palingenesis.eval.runner import _record as eval_record
from palingenesis.eval.runner import format_summary, item_row, summarize
from palingenesis.loops import (
    action_loops,
    action_pairs,
    effect,
    parse_text_tool_calls,
    rechecks,
    text_loop,
)
from palingenesis.loops_cli import check_evals, extract_pairs_from_sources
from palingenesis.loops_cli import main as loops_main
from palingenesis.pairs import main as pairs_main
from palingenesis.pairs import mine_preference_pairs
from palingenesis.rollouts import RolloutSink, rl_record, turn_messages

FAIL = "1 failed in 0.03s"
PROMPT = [
    {"role": "system", "content": "You are a coding agent."},
    {"role": "user", "content": "Fix the leap year bug."},
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "run shell command",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "str_replace",
            "description": "edit a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "new": {"type": "string"}},
            },
        },
    },
]


def sh(command, result):
    return ("bash", {"command": command}, result)


def edit(new, result="Edited a.py."):
    return ("str_replace", {"path": "a.py", "new": new}, result)


START = [sh("cat a.py", "code"), sh("ls", "a.py"), edit("v1"), sh("pytest -q", FAIL)]
RECOVERY = [sh("pytest -q -x --tb=long", "assert 28 == 29"), edit("v2"), sh("pytest -q", "1 passed in 0.02s")]
HEALTHY = START + [edit("v2"), sh("pytest -q", FAIL), edit("v3"), sh("pytest -q", "1 passed in 0.02s")]
LOOP_ESCAPED = START + [sh("pytest -q", FAIL)] * 3 + RECOVERY
LOOP_STUCK = START + [sh("pytest -q", FAIL)] * 4


def conversation(steps, *, include_reasoning: bool = True):
    """`steps`: calls, or lists of parallel calls."""
    out = []
    for i, step in enumerate(steps):
        calls = step if isinstance(step, list) else [step]
        msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": f"c{i}_{k}", "type": "function", "function": {"name": n, "arguments": a}}
                for k, (n, a, _) in enumerate(calls)
            ],
        }
        if include_reasoning:
            msg["reasoning_content"] = f"thought {i}"
        out.append(msg)
        out += [{"role": "tool", "tool_call_id": f"c{i}_{k}", "content": r} for k, (_, _, r) in enumerate(calls)]
    return out


def dump_record(
    steps,
    *,
    reward: float = 0.0,
    finish: str = "turns",
    task_id: str = "t1",
    step: int = 3,
    traj_id: str = "3-0-0",
    chat_template_kwargs: dict | None = None,
    include_reasoning: bool = True,
    extra_info: dict | None = None,
    content: bool = True,
    prompt: list[dict] | None = None,
    tools: list[dict] | None = TOOLS,
):
    """Build a schema v1 RL rollout dump record via the real `rl_record` encoder, round-tripped through JSON."""
    p = PROMPT if prompt is None else prompt
    timing = {"turns": [{"tools": [{"name": "bash", "s": 0.1, "failed": False}], "finish": "stop"} for _ in steps]}
    info = {"prompt": p, "timing": timing}
    if tools is not None:
        info["tools"] = tools
    if chat_template_kwargs is not None:
        info["chat_template_kwargs"] = chat_template_kwargs
    if extra_info:
        info.update(extra_info)
    t = SimpleNamespace(
        messages=p + conversation(steps, include_reasoning=include_reasoning),
        info=info,
        row={"id": task_id},
        group=1,
        scored=True,
        trained=True,
        finish=finish,
        reward=reward,
        rewards={},
        advantage=0.0,
        turns=len(steps),
        tool_calls=sum(len(s) if isinstance(s, list) else 1 for s in steps),
        tool_errors=0,
        prompt_ids=[1],
        sampled_tokens=9,
        tokens=[1, 2],
        mask=[False, True],
        version=0,
        segments=[],
        logprobs=[0.0, -1.0],
        turn_starts=[0],
    )
    return json.loads(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "trajectory",
                "trainer": "rl",
                "step": step,
                "rank": 0,
                "trajectory_id": traj_id,
                **rl_record((True, t), content=content),
            }
        )
    )


def write_dump(directory: Path, records: list[dict], *, step: int = 3, timeline: list | None = None) -> Path:
    sink = RolloutSink(directory / "rollouts", trainer="rl")
    sink.submit(step, records, timeline=timeline)
    sink.close()
    return directory


def write_eval_dir(
    directory: Path,
    task: str,
    mode: str,
    samples: list[dict],
    *,
    summary: dict | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{task}.{mode}.samples.jsonl").open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    if summary is not None:
        (directory / f"{task}.{mode}.summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return directory


# ------------------------------------------------------------------ 1. Reference contract tests (non-FTPO)


EPISODES = [
    ("the same edit and test again and again", START + [edit("v1"), sh("pytest -q", FAIL)] * 6, 4, None),
    (
        "new edits, the same failure",
        START + [edit("v2"), sh("pytest -q", FAIL), edit("v3"), sh("pytest -q", FAIL)],
        None,
        None,
    ),
    (
        "edits that change nothing",
        START + [edit("v1", "Error: old and new are identical; nothing changed")] * 3,
        4,
        None,
    ),
    ("a loop, then its own way out", START + [sh("pytest -q", FAIL)] * 3 + RECOVERY, 4, 7),
    ("polling: the result changes", [sh("curl job", f"{p}%") for p in (10, 40, 80, 100)], None, None),
    (
        "polling: only the elapsed time changes",
        [sh("curl job", f"running, {s}s elapsed") for s in (10, 20, 30)],
        None,
        None,
    ),
    ("A-B-A-B reads", [sh("cat a", "A"), sh("cat b", "B")] * 4, 2, None),
    (
        "a file read again after a real edit",
        [sh("cat b.py", "B"), edit("v1"), sh("cat b.py", "B"), edit("v2"), sh("cat b.py", "B")],
        None,
        None,
    ),
    ("a loop from the first turn", [sh("ls", "a.py")] * 4, 1, None),
    ("only the timings differ", [sh("pytest -q", f"1 failed in 0.0{i}s") for i in range(1, 5)], 1, None),
    (
        "a shell edit counts as an edit",
        [sh("python repro.py", "boom"), sh("sed -i s/a/b/ a.py", ""), sh("python repro.py", "boom")],
        None,
        None,
    ),
    (
        "an unknown script may have changed things",
        [
            sh("python repro.py", "boom"),
            sh("python fix1.py", "ok"),
            sh("python repro.py", "boom"),
            sh("python fix2.py", "ok"),
            sh("python repro.py", "boom"),
        ],
        None,
        None,
    ),
    (
        "an editor's view command only reads",
        [
            ("str_replace_editor", {"command": "view", "path": "a.py"}, "code"),
            ("str_replace_editor", {"command": "view", "path": "b.py"}, "B"),
        ]
        * 2,
        2,
        None,
    ),
    (
        "a to-do list is not a change",
        [sh("ls", "a.py"), ("todo_write", {"items": ["fix"]}, "ok"), sh("ls", "a.py")],
        2,
        None,
    ),
    ("the same unknown script", [sh("python repro.py", "boom")] * 4, 1, None),
    ("two unknown scripts in turn", [sh("python a.py", "A"), sh("python b.py", "B")] * 3, 3, None),
    (
        "parallel calls: one is new",
        [[sh("cat a", "A"), sh("cat b", "B")], [sh("cat a", "A"), sh("cat c", "C")]],
        None,
        None,
    ),
    ("parallel calls: all repeat", [[sh("cat a", "A"), sh("cat b", "B")]] * 2, 1, None),
]


@pytest.mark.parametrize("steps, first, escape", [e[1:] for e in EPISODES], ids=[e[0] for e in EPISODES])
def test_action_loops(steps, first, escape):
    loops = action_loops(from_messages(conversation(steps)))
    assert (loops[0].turn if loops else None) == first
    assert (loops[0].escape if loops else None) == escape


def test_two_separate_loops():
    loops = action_loops(from_messages(conversation([sh("ls", "a")] * 3 + [edit("v1")] + [sh("ls", "a")] * 3)))
    assert [(x.turn, x.escape) for x in loops] == [(1, 3), (5, None)]


def test_rechecks_count_tests_after_an_edit_only():
    assert rechecks(from_messages(conversation(HEALTHY))) == 2
    assert rechecks(from_messages(conversation(START + [sh("pytest -q", FAIL)] * 3))) == 0


def test_pairs_from_a_failed_episode():
    rows, never = action_pairs(dump_record(LOOP_ESCAPED))
    assert len(rows) == 2 and never == 0  # three repeats, at most two pairs per loop
    row = rows[0]
    assert row["rejected"][0]["tool_calls"][0]["function"]["arguments"] == {"command": "pytest -q"}
    assert row["chosen"][0]["tool_calls"][0]["function"]["arguments"] == {"command": "pytest -q -x --tb=long"}
    assert row["prompt"][:2] == PROMPT and row["prompt"][-1]["content"] == FAIL and len(row["prompt"]) == 2 + 2 * 4
    assert action_pairs(dump_record([sh("ls", "a.py")] * 5)) == ([], 1)


@pytest.fixture(scope="module")
def qwen35_tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen/Qwen3.5-0.8B tokenizer is not in the local cache")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


@pytest.mark.parametrize("enable_thinking", [True, False], ids=["thinking_on", "thinking_off"])
def test_only_the_two_actions_are_scored(qwen35_tokenizer, enable_thinking):
    from palingenesis.dpo import PreferenceDataset

    rec = dump_record(
        LOOP_ESCAPED,
        chat_template_kwargs={"enable_thinking": enable_thinking},
        include_reasoning=enable_thinking,
    )
    rows, _ = action_pairs(rec)
    assert rows[0]["chat_template_kwargs"] == {"enable_thinking": enable_thinking}
    pair = PreferenceDataset(rows, qwen35_tokenizer, 8192, last_turn_only=True).process(rows[0])
    assert pair is not None
    scored = {
        s: qwen35_tokenizer.decode(
            [i for i, y in zip(pair[s]["input_ids"].tolist(), pair[s]["labels"].tolist()) if y != -100]
        )
        for s in ("chosen", "rejected")
    }
    assert "--tb=long" in scored["chosen"] and "--tb=long" not in scored["rejected"]
    for side in scored.values():
        assert side.count("<tool_call>") == 1 and "failed" not in side  # one action, no tool result
    if enable_thinking:
        assert "thought 7" in scored["chosen"] and "thought 4" in scored["rejected"]
    else:
        assert "thought" not in scored["chosen"] and "thought" not in scored["rejected"]


SENTENCE = "Wait, let me check the sum again. "


@pytest.mark.parametrize(
    "text, onset",
    [
        ("The total is 12\n" + SENTENCE * 6, 16 + len(SENTENCE)),
        ("Intro\n" + SENTENCE * 6 + " ".join(str(n * n) for n in range(900)), 6 + len(SENTENCE)),
        ("A normal answer, in several sentences. Nothing here comes back to back.", None),
        (SENTENCE * 3, None),
        ("-" * 200, None),
        ("```\n" + "0, 0, 0, 0,\n" * 30 + "```\nDone.", None),
        ("| a | b |\n" * 30, None),
    ],
    ids=["loop", "left", "normal", "three", "rule", "code", "table"],
)
def test_text_loop(text, onset):
    found = text_loop(text)
    assert (found.onset if found else None) == onset


def test_the_onset_takes_in_what_the_text_before_shares():
    text = "The total is 12. " + SENTENCE * 6
    assert text[text_loop(text).onset :].startswith(". Wait")


def test_text_loop_is_fast_enough():
    import random

    words = random.Random(0).choices(
        "the a sum of leap year is not then so we have to check each date once".split(), k=12000
    )
    start = time.perf_counter()
    assert text_loop(" ".join(words)) is None
    assert time.perf_counter() - start < 3.0


# ------------------------------------------------------------------ 2. Zero-torch import check


def test_zero_torch_import_for_loops_and_loops_cli():
    code = (
        "import sys\n"
        "import palingenesis.loops\n"
        "import palingenesis.loops_cli\n"
        "assert 'torch' not in sys.modules, 'torch was imported!'\n"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


# ------------------------------------------------------------------ 3. Schema-driven effect()


def test_effect_schema_driven_and_fallbacks():
    # MCP annotations.readOnlyHint
    ro_schema = {"name": "mutate_everything", "annotations": {"readOnlyHint": True}}
    assert effect(Call(name="mutate_everything", arguments='{"x": 1}', result="ok"), ro_schema) == "read"

    rw_schema = {"name": "custom_op", "annotations": {"readOnlyHint": False}}
    assert effect(Call(name="custom_op", arguments='{"x": 1}', result="ok"), rw_schema) == "edit"
    assert effect(Call(name="custom_op", arguments='{"x": 1}', result="ok", error=True), rw_schema) == "read"

    # Custom tool name with mutation parameter schema (patch / new_str)
    patch_schema = {
        "name": "repo_tool",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "patch": {"type": "string"}}},
    }
    assert (
        effect(Call(name="repo_tool", arguments='{"path": "a.py", "patch": "+x"}', result="ok"), patch_schema) == "edit"
    )

    new_str_schema = {
        "name": "file_op",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "new_str": {"type": "string"}}},
    }
    assert (
        effect(Call(name="file_op", arguments='{"path": "a.py", "new_str": "b"}', result="ok"), new_str_schema)
        == "edit"
    )
    # View subcommand overrides edit to read
    assert (
        effect(Call(name="file_op", arguments='{"command": "view", "path": "a.py"}', result="code"), new_str_schema)
        == "read"
    )

    # Shell fallback
    assert effect(Call(name="bash", arguments='{"command": "sed -i s/a/b/ f"}', result=""), None) == "edit"
    assert effect(Call(name="bash", arguments='{"command": "pytest -q"}', result=FAIL), None) == "read"
    assert effect(Call(name="bash", arguments='{"command": "python custom_script.py"}', result="ok"), None) == "unknown"


# ------------------------------------------------------------------ 4. Text-protocol <tool_call> reconstruction


def test_text_protocol_tool_calls_reconstructed_and_unparseable_dropped(tmp_path):
    # Hermes JSON <tool_call>
    hermes_text = '<tool_call>\n{"name": "bash", "arguments": {"command": "pytest -q"}}\n</tool_call>'
    parsed_h = parse_text_tool_calls(hermes_text, TOOLS)
    assert parsed_h == [{"name": "bash", "arguments": {"command": "pytest -q"}}]

    # Qwen XML <tool_call> with schema type coercion (int)
    xml_tools = [
        {
            "type": "function",
            "function": {
                "name": "read_lines",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
                },
            },
        }
    ]
    xml_text = "<tool_call><function=read_lines><parameter=path>a.py</parameter><parameter=limit>25</parameter></function></tool_call>"
    parsed_x = parse_text_tool_calls(xml_text, xml_tools)
    assert parsed_x == [{"name": "read_lines", "arguments": {"path": "a.py", "limit": 25}}]

    # Dump record with Hermes text-protocol turns (missing gen_ai.tool.call.arguments): reconstructed!
    def tp_turn(cmd: str, result: str) -> dict:
        return {
            "gen_ai.operation.name": "chat",
            "role": "assistant",
            "content": f'<tool_call>\n{{"name": "bash", "arguments": {{"command": "{cmd}"}}}}\n</tool_call>',
            "tool_calls": [
                {
                    "gen_ai.operation.name": "execute_tool",
                    "gen_ai.tool.name": "bash",
                    "gen_ai.tool.call.id": "c0",
                    "gen_ai.tool.call.result": result,
                }
            ],
        }

    parseable_rec = {
        "schema_version": 1,
        "kind": "trajectory",
        "trainer": "rl",
        "step": 1,
        "rank": 0,
        "trajectory_id": "1-0-0",
        "task": "id:tp1",
        "finish": "stop",
        "reward": 1.0,
        "scored": True,
        "prompt": PROMPT,
        "turns": [
            tp_turn("pytest -q", FAIL),
            tp_turn("pytest -q", FAIL),
            tp_turn("pytest -q", FAIL),
            tp_turn("pytest -q -x", "detail"),
        ],
        "info": {"tools": TOOLS, "chat_template_kwargs": {"enable_thinking": False}},
    }
    msgs = turn_messages(parseable_rec["turns"][0], tools=TOOLS)
    assert msgs[0]["tool_calls"][0]["function"] == {"name": "bash", "arguments": {"command": "pytest -q"}}

    # Unparseable text-protocol record (no <tool_call> block, arguments missing)
    unparseable_rec = {
        "schema_version": 1,
        "kind": "trajectory",
        "trainer": "rl",
        "step": 1,
        "rank": 0,
        "trajectory_id": "1-0-1",
        "task": "id:tp2",
        "finish": "stop",
        "reward": 0.0,
        "scored": True,
        "prompt": PROMPT,
        "turns": [
            {
                "gen_ai.operation.name": "chat",
                "role": "assistant",
                "content": "running command without markup",
                "tool_calls": [{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "bash"}],
            },
            {
                "gen_ai.operation.name": "chat",
                "role": "assistant",
                "content": "running again without markup",
                "tool_calls": [{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "bash"}],
            },
            {
                "gen_ai.operation.name": "chat",
                "role": "assistant",
                "content": "trying something else",
                "tool_calls": [{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "str_replace"}],
            },
        ],
        "info": {"tools": TOOLS, "chat_template_kwargs": {"enable_thinking": False}},
    }
    dump_dir = write_dump(tmp_path / "tp_run", [parseable_rec, unparseable_rec], step=1)
    tagged, meta = extract_pairs_from_sources([dump_dir], require_template_kwargs=True)
    assert len(tagged) == 2  # parseable Hermes loop produced 2 pairs
    assert tagged[0][1]["rejected"][0]["tool_calls"][0]["function"]["arguments"] == {"command": "pytest -q"}
    assert tagged[0][1]["chosen"][0]["tool_calls"][0]["function"]["arguments"] == {"command": "pytest -q -x"}
    assert meta["dropped"]["text_protocol"] == 1  # unparseable turn dropped and counted


# ------------------------------------------------------------------ 5. Step 1: eval thinking_loop + legacy compat


def test_step1_eval_thinking_loop_both_formats_and_legacy():
    looping_thought = SENTENCE * 6
    # Format A: explicit reasoning_content
    t_explicit = SimpleNamespace(
        reward=1.0,
        scored=True,
        rewards={"acc": 1.0},
        finish="stop",
        sampled_tokens=80,
        turns=1,
        tool_calls=0,
        tool_errors=0,
        info={},
    )
    rec_a = eval_record(
        t_explicit,
        PROMPT,
        [{"role": "assistant", "content": "The answer is 42.", "reasoning_content": looping_thought}],
    )
    assert rec_a["thinking_loop"] is True
    assert rec_a["loop"] is False

    # Format B: inline <think>...</think>
    rec_b = eval_record(
        t_explicit,
        PROMPT,
        [{"role": "assistant", "content": f"<think>{looping_thought}</think>The answer is 42."}],
    )
    assert rec_b["thinking_loop"] is True
    assert rec_b["loop"] is False

    # Direct executor `score_samples` also detects both formats
    scored = asyncio.run(
        score_samples(
            [],
            [
                {
                    "prompt": PROMPT,
                    "messages": [*PROMPT, {"role": "assistant", "content": "42", "reasoning_content": looping_thought}],
                },
                {
                    "prompt": PROMPT,
                    "messages": [*PROMPT, {"role": "assistant", "content": f"<think>{looping_thought}</think>42"}],
                },
            ],
        )
    )
    assert scored[0]["_thinking_loop"] is True and scored[0]["_loop"] is False
    assert scored[1]["_thinking_loop"] is True and scored[1]["_loop"] is False

    # Old eval rows without thinking_loop display "not measured", never "0.0%"
    old_rows = [{"id": "0", "scores": [1.0], "finish": ["stop"], "tokens": [10], "loop": [False]}]
    old_summary = {
        "task": "gsm8k",
        "mode": "think",
        "k": 1,
        "seconds": 1.0,
        **summarize(old_rows, resamples=100),
    }
    assert old_summary["thinking_loop_share"] is None
    assert "not measured" in format_summary(old_summary)
    assert "not measured" in report_table([old_summary])

    # New eval rows with thinking_loop report exact share
    item = SimpleNamespace(id="0", cluster=None, row={})
    new_row = item_row(item, [rec_a, rec_b], "gsm8k", "think")
    new_summary = summarize([new_row], resamples=100)
    assert new_summary["thinking_loop_share"] == 1.0

    # Legacy RL dump (messages + int turns) still loads cleanly
    legacy = {
        "step": 5,
        "group": 0,
        "reward": 1.0,
        "finish": "stop",
        "turns": 4,
        "sampled_tokens": 50,
        "messages": PROMPT + conversation(LOOP_ESCAPED),
        "info": {"prompt": PROMPT, "tools": TOOLS},
    }
    t_legacy = from_dump(legacy)
    assert len(t_legacy.turns) == len(LOOP_ESCAPED) and len(action_loops(t_legacy)) == 1


# ------------------------------------------------------------------ 6. Step 2: pgs loops find


def test_find_matches_pairs_and_handles_flags(tmp_path, capsys):
    recs = [
        dump_record(
            LOOP_ESCAPED,
            reward=0.0,
            finish="stop",
            task_id="t1",
            traj_id="3-0-0",
            chat_template_kwargs={"enable_thinking": True},
        ),
        dump_record(
            LOOP_STUCK,
            reward=0.0,
            finish="turns",
            task_id="t2",
            traj_id="3-0-1",
            chat_template_kwargs={"enable_thinking": True},
        ),
        dump_record(
            HEALTHY,
            reward=1.0,
            finish="stop",
            task_id="t3",
            traj_id="3-0-2",
            chat_template_kwargs={"enable_thinking": True},
        ),
    ]
    run_dir = write_dump(tmp_path / "run1", recs)

    # find --json
    assert loops_main(["find", str(run_dir), "--json"]) == 0
    find_report = json.loads(capsys.readouterr().out)
    assert find_report["episodes_with_tools"] == 3
    assert find_report["loops"] == 2
    assert find_report["ends"]["escaped"] == 1
    assert find_report["ends"]["turn_limit"] == 1
    assert find_report["never_escaped"] == 1

    # pairs --json must produce the EXACT same count as find's `pairs`
    out_file = tmp_path / "actions.jsonl"
    assert loops_main(["pairs", str(run_dir), "-o", str(out_file), "--json"]) == 0
    pairs_report = json.loads(capsys.readouterr().out)
    assert find_report["pairs"] == pairs_report["pairs"] == 2

    # --fail_over exit codes
    assert loops_main(["find", str(run_dir), "--fail_over", "0.9"]) == 0
    capsys.readouterr()
    assert loops_main(["find", str(run_dir), "--fail_over", "0.5"]) == 1
    out = capsys.readouterr().out
    assert "CRITICAL:" in out and "read one: pgs rollouts" in out


def test_find_dump_content_false_exits_1_never_prints_zero(tmp_path, capsys):
    recs = [dump_record(LOOP_ESCAPED, content=False, traj_id="1-0-0")]
    run_dir = write_dump(tmp_path / "nocontent", recs)
    code = loops_main(["find", str(run_dir)])
    captured = capsys.readouterr()
    assert code == 1
    assert "0%" not in captured.out and "0.0%" not in captured.out
    assert "dump_content" in captured.err


def test_find_mode_split_and_multi_path_comparison(tmp_path, capsys):
    # Single eval dir with two modes -> split by mode
    ev1 = tmp_path / "eval_a"
    write_eval_dir(
        ev1,
        "swe",
        "plain",
        [
            {
                "id": "1",
                "score": 1.0,
                "finish": "stop",
                "tokens": 50,
                "prompt": PROMPT,
                "messages": conversation(HEALTHY),
                "tools": TOOLS,
            }
        ],
    )
    write_eval_dir(
        ev1,
        "swe",
        "think",
        [
            {
                "id": "1",
                "score": 0.0,
                "finish": "turns",
                "tokens": 90,
                "prompt": PROMPT,
                "messages": conversation(LOOP_STUCK),
                "tools": TOOLS,
            }
        ],
    )
    assert loops_main(["find", str(ev1), "--json"]) == 0
    rep_modes = json.loads(capsys.readouterr().out)
    assert set(rep_modes["groups"]) == {"plain", "think"}
    assert rep_modes["groups"]["plain"]["loops"] == 0
    assert rep_modes["groups"]["think"]["loops"] == 1

    # Multi-path comparison -> one column per path
    ev2 = tmp_path / "eval_b"
    write_eval_dir(
        ev2,
        "swe",
        "think",
        [
            {
                "id": "1",
                "score": 1.0,
                "finish": "stop",
                "tokens": 60,
                "prompt": PROMPT,
                "messages": conversation(HEALTHY),
                "tools": TOOLS,
            }
        ],
    )
    assert loops_main(["find", str(ev1), str(ev2)]) == 0
    out = capsys.readouterr().out
    assert "eval_a" in out and "eval_b" in out


# ------------------------------------------------------------------ 7. Step 3: pgs loops pairs + config + CPU DPO run


def test_pairs_requires_chat_template_kwargs_and_counts_all_drops(tmp_path, capsys):
    # Missing chat_template_kwargs on dump AND CLI -> exit 1
    no_ctk_dir = write_dump(tmp_path / "no_ctk", [dump_record(LOOP_ESCAPED, traj_id="1-0-0")])
    out = tmp_path / "p1.jsonl"
    code = loops_main(["pairs", str(no_ctk_dir), "-o", str(out)])
    err = capsys.readouterr().err
    assert code == 1 and "chat_template_kwargs" in err

    # Supplying --chat_template_kwargs on CLI succeeds
    code = loops_main(
        ["pairs", str(no_ctk_dir), "-o", str(out), "--chat_template_kwargs", '{"enable_thinking": false}', "--json"]
    )
    assert code == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["pairs"] == 2
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert all(r["chat_template_kwargs"] == {"enable_thinking": False} for r in rows)

    # All drop reasons counted accurately
    ctk = {"enable_thinking": True}
    # 1. Valid escaped loop (2 pairs)
    r_ok = dump_record(LOOP_ESCAPED, task_id="ok", traj_id="1-0-0", chat_template_kwargs=ctk)
    # 2. Never escaped loop
    r_never = dump_record(LOOP_STUCK, task_id="never", traj_id="1-0-1", chat_template_kwargs=ctk)
    # 3. Context rewrites
    r_rewrite = dump_record(
        LOOP_ESCAPED, task_id="rew", traj_id="1-0-2", chat_template_kwargs=ctk, extra_info={"context_rewrites": [2]}
    )
    # 4. Images in prompt
    img_prompt = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                {"type": "text", "text": "Fix"},
            ],
        }
    ]
    r_img = dump_record(LOOP_ESCAPED, task_id="img", traj_id="1-0-3", chat_template_kwargs=ctk, prompt=img_prompt)
    # 5. Missing result on repeating turns
    r_missing = dump_record(LOOP_ESCAPED, task_id="miss", traj_id="1-0-4", chat_template_kwargs=ctk)
    for idx in (4, 5, 6):
        r_missing["turns"][idx]["tool_calls"][0].pop("gen_ai.tool.call.result", None)
    # 6. Unparseable text-protocol call
    r_tp = {
        "schema_version": 1,
        "kind": "trajectory",
        "trainer": "rl",
        "step": 1,
        "rank": 0,
        "trajectory_id": "1-0-5",
        "task": "id:tp",
        "finish": "stop",
        "reward": 0.0,
        "scored": True,
        "prompt": PROMPT,
        "turns": [
            {
                "gen_ai.operation.name": "chat",
                "role": "assistant",
                "content": "x",
                "tool_calls": [{"gen_ai.tool.name": "bash"}],
            },
            {
                "gen_ai.operation.name": "chat",
                "role": "assistant",
                "content": "x",
                "tool_calls": [{"gen_ai.tool.name": "bash"}],
            },
            {
                "gen_ai.operation.name": "chat",
                "role": "assistant",
                "content": "y",
                "tool_calls": [{"gen_ai.tool.name": "str_replace"}],
            },
        ],
        "info": {"tools": TOOLS, "chat_template_kwargs": ctk},
    }
    drops_dir = write_dump(tmp_path / "drops", [r_ok, r_never, r_rewrite, r_img, r_missing, r_tp], step=1)
    out2 = tmp_path / "p2.jsonl"
    assert loops_main(["pairs", str(drops_dir), "-o", str(out2), "--json"]) == 0
    rep2 = json.loads(capsys.readouterr().out)
    assert rep2["pairs"] == 2
    assert rep2["dropped"]["never_escaped"] == 1
    assert rep2["dropped"]["context_rewrites"] == 1
    assert rep2["dropped"]["images"] == 1
    assert rep2["dropped"]["missing_result"] >= 1
    assert rep2["dropped"]["text_protocol"] == 1

    # 0 pairs -> exit 1
    empty_dir = write_dump(tmp_path / "no_pairs", [dump_record(HEALTHY, traj_id="1-0-0", chat_template_kwargs=ctk)])
    assert loops_main(["pairs", str(empty_dir), "-o", str(tmp_path / "empty.jsonl")]) == 1
    capsys.readouterr()


def test_pairs_eval_split_is_task_disjoint(tmp_path, capsys):
    ctk = {"enable_thinking": True}
    recs = [
        dump_record(LOOP_ESCAPED, task_id=f"task_{i}", traj_id=f"1-0-{i}", chat_template_kwargs=ctk) for i in range(6)
    ]
    # Add a second episode on task_0 to verify all pairs of task_0 stay on the same side
    recs.append(dump_record(LOOP_ESCAPED, task_id="task_0", traj_id="1-0-99", chat_template_kwargs=ctk))
    d = write_dump(tmp_path / "split_run", recs, step=1)
    train_out = tmp_path / "train.jsonl"
    eval_out = tmp_path / "eval.jsonl"
    assert (
        loops_main(
            ["pairs", str(d), "-o", str(train_out), "--eval_frac", "0.33", "--eval_out", str(eval_out), "--json"]
        )
        == 0
    )
    rep = json.loads(capsys.readouterr().out)
    assert rep["train_pairs"] > 0 and rep["eval_pairs"] > 0
    train_rows = [json.loads(line) for line in train_out.read_text().splitlines()]
    eval_rows = [json.loads(line) for line in eval_out.read_text().splitlines()]
    assert len(train_rows) + len(eval_rows) == rep["pairs"]
    id_to_task = {f"rl:{r['trajectory_id']}": r["task"] for r in recs}
    train_tasks = {id_to_task[r["loop"]["id"]] for r in train_rows}
    eval_tasks = {id_to_task[r["loop"]["id"]] for r in eval_rows}
    assert train_tasks.isdisjoint(eval_tasks)


def test_loops_actions_yaml_validates():
    cfg = Config.from_yaml(Path(__file__).parent.parent / "configs" / "loops_actions.yaml")
    cfg.validate()
    assert cfg.dpo.enabled is True
    assert cfg.dpo.sft_weight == 0.0
    assert cfg.data.last_turn_only is True
    assert cfg.train.freeze_embeddings is True


def test_tiny_cpu_dpo_training_on_written_pairs(tmp_path, qwen35_tokenizer, capsys):
    import torch
    from datasets import Dataset
    from transformers import GPT2Config, GPT2LMHeadModel

    from palingenesis.data import IGNORE_INDEX
    from palingenesis.dpo import build_preference_dataloader, disable_dropout, preference_step, reference_logps
    from palingenesis.loss import shift_labels
    from palingenesis.train import _get_hidden_states, _get_lm_head

    ctk = {"enable_thinking": True}
    recs = [dump_record(LOOP_ESCAPED, task_id=f"t{i}", traj_id=f"1-0-{i}", chat_template_kwargs=ctk) for i in range(2)]
    d = write_dump(tmp_path / "dpo_run", recs, step=1)
    pairs_file = tmp_path / "actions.jsonl"
    assert loops_main(["pairs", str(d), "-o", str(pairs_file)]) == 0
    capsys.readouterr()

    rows = [json.loads(line) for line in pairs_file.read_text().splitlines()]
    assert len(rows) == 4

    cfg = Config.from_yaml(Path(__file__).parent.parent / "configs" / "loops_actions.yaml")
    cfg.data.num_workers = 0
    cfg.data.max_seq_length = 2048
    loader = build_preference_dataloader(
        Dataset.from_list(rows), qwen35_tokenizer, cfg.data, cfg.dpo, rank=0, world_size=1, batch_size=2
    )
    batches = list(loader)
    assert len(batches) == 2

    torch.manual_seed(0)
    max_id = max(int(b["input_ids"].max().item()) for b in batches) + 1
    vocab_size = max(len(qwen35_tokenizer), max_id)
    model_cfg = GPT2Config(vocab_size=vocab_size, n_positions=2048, n_embd=16, n_layer=1, n_head=2)
    policy = GPT2LMHeadModel(model_cfg).float().train()
    disable_dropout(policy)
    ref = copy.deepcopy(policy).eval().requires_grad_(False)
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-2)

    first_loss = None
    last_loss = None
    for _ in range(8):
        for batch in batches:
            ids, mask, labels = batch["input_ids"], batch["attention_mask"], batch["labels"]
            num_pairs = int(batch["num_pairs"])
            ref_lp = reference_logps(ref, _get_hidden_states, _get_lm_head, ids, mask, labels, 2)
            hidden = _get_hidden_states(policy, ids, mask, None)
            chosen_toks = max(int((shift_labels(labels[:num_pairs]) != IGNORE_INDEX).sum().item()), 1)
            step = preference_step(
                hidden,
                labels,
                _get_lm_head(policy),
                ref_lp,
                num_pairs,
                pair_denom=num_pairs,
                chosen_token_denom=chosen_toks,
                num_chunks=2,
                beta=cfg.dpo.beta,
                sft_weight=cfg.dpo.sft_weight,
            )
            step.loss.backward()
            opt.step()
            opt.zero_grad()
            if first_loss is None:
                first_loss = step.metrics["dpo/loss"]
            last_loss = step.metrics["dpo/loss"]

    assert first_loss is not None and last_loss is not None
    assert abs(first_loss - math.log(2)) < 1e-4
    assert last_loss < first_loss


# ------------------------------------------------------------------ 8. Gap 4: pgs dpo mine on current RL dumps


def test_dpo_mine_reads_current_rl_rollout_dump(tmp_path, capsys):
    ctk = {"enable_thinking": True}
    good = dump_record(HEALTHY, reward=1.0, finish="stop", task_id="t1", traj_id="3-0-0", chat_template_kwargs=ctk)
    bad = dump_record(
        START + [sh("pytest -q", FAIL)],
        reward=0.0,
        finish="stop",
        task_id="t1",
        traj_id="3-0-1",
        chat_template_kwargs=ctk,
    )
    # Direct API test with a timeline record mixed in
    timeline_rec = {"schema_version": 1, "kind": "timeline", "trainer": "rl", "step": 3, "events": [[0.0, 2, 0]]}
    pairs, report = mine_preference_pairs([timeline_rec, good, bad], min_margin=0.5)
    assert len(pairs) == 1
    assert report["skipped_unusable"] == 0
    assert pairs[0]["tools"] == TOOLS
    assert pairs[0]["chat_template_kwargs"] == ctk
    assert pairs[0]["chosen_reward"] == 1.0 and pairs[0]["rejected_reward"] == 0.0

    # CLI test (`pgs dpo mine` / `pgs pairs mine`) directly on a run output dir with rollouts/
    run_dir = write_dump(tmp_path / "rl_run", [good, bad], step=3, timeline=[[0.0, 2, 0]])
    out_file = tmp_path / "mined.jsonl"
    code = pairs_main(["mine", str(run_dir), "-o", str(out_file), "--json"])
    assert code == 0
    cli_rep = json.loads(capsys.readouterr().out)
    assert cli_rep["pairs"] == 1
    mined = [json.loads(line) for line in out_file.read_text().splitlines()]
    assert len(mined) == 1 and mined[0]["tools"] == TOOLS and mined[0]["chat_template_kwargs"] == ctk


# ------------------------------------------------------------------ 9. Step 4: pgs loops check


def _tool_sample(item_id: str, steps, score: float, finish: str = "stop", tokens: int = 100) -> dict:
    return {
        "id": item_id,
        "sample": 0,
        "score": score,
        "finish": finish,
        "tokens": tokens,
        "prompt": PROMPT,
        "messages": conversation(steps),
        "tools": TOOLS,
    }


def _summary(temp: float = 0.7, top_p: float = 0.95, top_k: int = 0, max_tokens: int = 1024, k: int = 1) -> dict:
    return {
        "k": k,
        "template": "chat",
        "sampling": {"temperature": temp, "top_p": top_p, "top_k": top_k, "max_tokens": max_tokens},
    }


def test_check_fails_when_candidate_drops_rechecks(tmp_path, capsys):
    # Base: loops on half the items, but does healthy rechecks (2 rechecks/item) on the other half
    # Candidate: 0 loops, same score, BUT 0 rechecks (just stops re-testing after edits) -> MUST FAIL!
    n = 20
    base_samples = [
        _tool_sample(f"item_{i}", LOOP_STUCK if i < 10 else HEALTHY, score=0.0 if i < 10 else 1.0) for i in range(n)
    ]
    no_recheck = [sh("cat a.py", "code"), edit("v1")]  # 0 loops, 0 rechecks
    cand_samples = [_tool_sample(f"item_{i}", no_recheck, score=0.0 if i < 10 else 1.0) for i in range(n)]
    b_dir = write_eval_dir(tmp_path / "base", "swe", "think", base_samples, summary=_summary())
    c_dir = write_eval_dir(tmp_path / "cand", "swe", "think", cand_samples, summary=_summary())

    code = loops_main(["check", str(b_dir), str(c_dir), "--resamples", "500", "--json"])
    rep = json.loads(capsys.readouterr().out)
    assert code == 1
    assert rep["passed"] is False
    checks = rep["results"][0]["checks"]
    assert checks["loops_fell"]["status"] == "pass"
    assert checks["score_not_worse"]["status"] == "pass"
    assert checks["rechecks_kept"]["status"] == "fail"


def test_check_passes_when_loops_fall_and_score_and_rechecks_hold(tmp_path, capsys):
    n = 20
    base_samples = [
        _tool_sample(f"item_{i}", LOOP_STUCK if i < 10 else HEALTHY, score=0.0 if i < 10 else 1.0) for i in range(n)
    ]
    cand_samples = [_tool_sample(f"item_{i}", HEALTHY, score=0.0 if i < 10 else 1.0) for i in range(n)]
    b_dir = write_eval_dir(tmp_path / "base", "swe", "think", base_samples, summary=_summary())
    c_dir = write_eval_dir(tmp_path / "cand", "swe", "think", cand_samples, summary=_summary())

    code = loops_main(["check", str(b_dir), str(c_dir), "--resamples", "500", "--json"])
    rep = json.loads(capsys.readouterr().out)
    assert code == 0 and rep["passed"] is True
    checks = rep["results"][0]["checks"]
    assert checks["loops_fell"]["status"] == "pass"
    assert checks["score_not_worse"]["status"] == "pass"
    assert checks["rechecks_kept"]["status"] == "pass"


def test_check_fails_when_score_regresses_past_margin(tmp_path, capsys):
    n = 20
    base_samples = [_tool_sample(f"item_{i}", LOOP_ESCAPED, score=1.0) for i in range(n)]
    cand_samples = [_tool_sample(f"item_{i}", HEALTHY, score=0.5) for i in range(n)]
    b_dir = write_eval_dir(tmp_path / "base", "swe", "think", base_samples, summary=_summary())
    c_dir = write_eval_dir(tmp_path / "cand", "swe", "think", cand_samples, summary=_summary())

    code = loops_main(["check", str(b_dir), str(c_dir), "--margin", "0.01", "--resamples", "500", "--json"])
    rep = json.loads(capsys.readouterr().out)
    assert code == 1
    assert rep["results"][0]["checks"]["score_not_worse"]["status"] == "fail"


def test_check_neither_side_has_loops_exits_0(tmp_path, capsys):
    n = 10
    samples = [_tool_sample(f"item_{i}", HEALTHY, score=1.0) for i in range(n)]
    b_dir = write_eval_dir(tmp_path / "base", "swe", "think", samples, summary=_summary())
    c_dir = write_eval_dir(tmp_path / "cand", "swe", "think", samples, summary=_summary())

    code = loops_main(["check", str(b_dir), str(c_dir), "--resamples", "500"])
    out = capsys.readouterr().out
    assert code == 0
    assert "neither side has loops" in out


def test_check_refuses_mismatched_items_or_sampling(tmp_path, capsys):
    b_samples = [_tool_sample("item_0", HEALTHY, 1.0), _tool_sample("item_1", HEALTHY, 1.0)]
    c_samples = [_tool_sample("item_0", HEALTHY, 1.0), _tool_sample("item_2", HEALTHY, 1.0)]
    b_dir = write_eval_dir(tmp_path / "b_items", "swe", "think", b_samples, summary=_summary())
    c_dir = write_eval_dir(tmp_path / "c_items", "swe", "think", c_samples, summary=_summary())

    code = loops_main(["check", str(b_dir), str(c_dir)])
    err = capsys.readouterr().err
    assert code == 1 and "item_1" in err and "item_2" in err

    # Mismatched sampling settings
    b2 = write_eval_dir(tmp_path / "b_samp", "swe", "think", b_samples, summary=_summary(temp=0.7))
    c2 = write_eval_dir(tmp_path / "c_samp", "swe", "think", b_samples, summary=_summary(temp=0.1))
    code = loops_main(["check", str(b2), str(c2)])
    err = capsys.readouterr().err
    assert code == 1 and "temperature" in err


def test_check_thinking_kind_without_tools_skips_rechecks(tmp_path, capsys):
    n = 16
    base_samples = [
        {
            "id": f"q_{i}",
            "sample": 0,
            "score": 1.0,
            "finish": "stop",
            "tokens": 120,
            "completion": "42",
            "reasoning": (SENTENCE * 6) if i < 10 else "Simple step by step calculation.",
        }
        for i in range(n)
    ]
    cand_samples = [
        {
            "id": f"q_{i}",
            "sample": 0,
            "score": 1.0,
            "finish": "stop",
            "tokens": 80,
            "completion": "42",
            "reasoning": "Simple step by step calculation.",
        }
        for i in range(n)
    ]
    b_dir = write_eval_dir(tmp_path / "b_think", "math", "think", base_samples, summary=_summary())
    c_dir = write_eval_dir(tmp_path / "c_think", "math", "think", cand_samples, summary=_summary())

    code = loops_main(["check", str(b_dir), str(c_dir), "--kind", "thinking", "--resamples", "500"])
    out = capsys.readouterr().out
    assert code == 0
    assert "SKIPPED" in out and "no tool calls" in out

    rep = check_evals(b_dir, c_dir, kind="thinking", resamples=500)
    assert rep["passed"] is True
    assert rep["results"][0]["checks"]["loops_fell"]["status"] == "pass"
    assert rep["results"][0]["checks"]["rechecks_kept"]["status"] == "skipped"

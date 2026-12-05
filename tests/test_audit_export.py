"""The audit's tracker exports: the cases with their trajectories as a wandb table to read in place and as trackio
traces (palingenesis.audit.export, .messages, .html, .wandb_export, .trackio_export). Stubs stand in for the
services; one test drives the real trackio into a local folder when it is installed."""

import importlib.util
import json
import os
import subprocess
import sys
import types
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT.parent / "src"))
sys.path.insert(0, str(ROOT))

import harbor_fixtures as hf  # noqa: E402

from palingenesis.agent_tooling.audit import main  # noqa: E402
from palingenesis.audit import discover, run_audit, write_packet  # noqa: E402
from palingenesis.audit import export as shared  # noqa: E402
from palingenesis.audit.html import markdown_to_html, page  # noqa: E402
from palingenesis.audit.messages import to_messages  # noqa: E402
from palingenesis.audit.render import LIMITS, abridge, render_trajectory  # noqa: E402
from palingenesis.audit.view import Call, Trajectory, Turn, from_messages  # noqa: E402
from palingenesis.rollouts import RolloutSink  # noqa: E402


def _session() -> Trajectory:
    """Two turns: reasoning with two calls (one failed, one never answered) and a stray observation, then an answer."""
    return Trajectory(
        id="rl:1",
        source="rl",
        prompt=[{"role": "system", "content": "Be brief."}, {"role": "user", "content": "How many rows?"}],
        turns=[
            Turn(
                index=0,
                content="Let me look.",
                reasoning="I should query the table.",
                calls=[
                    Call(name="sql", arguments='{"query":"select count(*) from t"}', result="Error: no table t", error=True),
                    Call(name="sql", arguments='{"query":"select 1"}'),
                ],
                observations=["one call was malformed"],
            ),
            Turn(index=1, content="There is no such table."),
        ],
    )  # fmt: skip


def test_to_messages_is_the_reverse_of_from_messages():
    t = _session()
    messages = to_messages(t)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "user", "assistant"]
    assistant, result = messages[2], messages[3]
    assert assistant["content"] == "Let me look." and assistant["reasoning_content"] == "I should query the table."
    assert [c["id"] for c in assistant["tool_calls"]] == ["call_0_0", "call_0_1"]
    assert assistant["tool_calls"][0] == {
        "id": "call_0_0",
        "type": "function",
        "function": {"name": "sql", "arguments": '{"query":"select count(*) from t"}'},
    }
    assert result == {
        "role": "tool",
        "tool_call_id": "call_0_0",
        "name": "sql",
        "content": "Error: no table t",
        "is_error": True,
    }
    assert "tool_calls" not in messages[5] and "reasoning_content" not in messages[5]
    json.dumps(messages)  # plain JSON types only

    back = from_messages(messages[len(t.prompt) :])
    assert [(turn.content, turn.reasoning) for turn in back.turns] == [(u.content, u.reasoning) for u in t.turns]
    first = back.turns[0]
    assert [(c.name, c.arguments, c.result, c.error) for c in first.calls] == [
        (c.name, c.arguments, c.result, c.error) for c in t.turns[0].calls
    ]
    assert first.observations == ["one call was malformed"]


def test_to_messages_clips_long_texts_only_when_asked_and_survives_a_malformed_prompt():
    long = "x" * 10_000
    t = Trajectory(
        id="a",
        source="rl",
        prompt=[{"role": "user", "content": long}, "not a message", {"role": "user", "content": [{"type": "text"}]}],
        turns=[Turn(index=0, content=long, reasoning=long, calls=[Call(name="read", arguments="{}", result=long)])],
    )
    whole = to_messages(t)
    assert whole[0]["content"] == long and whole[3]["content"] == long and whole[4]["content"] == long
    assert whole[1] == {"role": "user", "content": "not a message"} and whole[2]["content"] == [{"type": "text"}]
    clipped = to_messages(t, LIMITS)
    assert len(clipped[0]["content"]) < LIMITS["prompt"] + 100 and "characters left out" in clipped[0]["content"]
    assert len(clipped[3]["reasoning_content"]) < LIMITS["reasoning"] + 100
    assert len(clipped[4]["content"]) < LIMITS["result"] + 100
    assert to_messages(Trajectory(id="b", source="eval", turns=[Turn(index=0, content="42")])) == [
        {"role": "assistant", "content": "42"}
    ]


def test_abridge_keeps_the_ends_and_the_turns_with_evidence():
    turns = [Turn(index=i, content=f"turn {i} " + "y" * 1000) for i in range(100)]
    t = Trajectory(id="long", source="rl", turns=turns, meta={"rewards": {"r": 1.0}})
    assert abridge(t, 1_000_000) is t  # within the budget: untouched
    short = abridge(t, 10_000, keep={50})
    kept = [turn.index for turn in short.turns if "left out here" not in turn.content]
    assert kept[0] == 0 and kept[-1] == 99 and 50 in kept and len(kept) < 12
    assert kept.index(50) > 3  # more of the start than of the end, and the flagged turn between them
    gaps = [turn for turn in short.turns if "left out here" in turn.content]
    assert 2 <= len(gaps) <= 3 and gaps[0].content.startswith(f"[... turns {gaps[0].index} to ")
    assert sum(len(turn.content) for turn in short.turns) < 12_000
    assert short.meta["whole"] == {"turns": 100, "tool_calls": 0} and short.meta["rewards"] == {"r": 1.0}
    assert len(t.turns) == 100 and "whole" not in t.meta  # the original is not changed
    text = render_trajectory(short)
    assert "| turns | 100 |" in text and "| abridged |" in text and "## Turn 50" in text


def test_html_translates_what_the_cases_use_and_escapes_everything():
    t = _session()
    t.turns[0].calls[0].result = "<script>alert(1)</script> ```` and | pipes"
    t.task = "a|b <b>task</b>"
    body = markdown_to_html(render_trajectory(t))
    assert "<script>" not in body and "&lt;script&gt;alert(1)&lt;/script&gt; ```` and | pipes" in body
    assert "<td>a|b &lt;b&gt;task&lt;/b&gt;</td>" in body  # an escaped pipe stays in its cell
    assert "<h1>rl:1</h1>" in body and "<h2>Turn 0</h2>" in body and "<table>" in body
    assert "<p><strong>Call 0</strong> <code>sql</code> <strong>failed</strong></p>" in body
    # 2 prompt messages, the reasoning, 2 answers, 2 calls' arguments, 1 result, 1 observation
    assert body.count("<pre>") == body.count("</pre>") == 9
    assert markdown_to_html("- `a` (1): x\n- b\n\n> ⚑ **loop**: again\n\n_no texts_") == (
        "<ul><li><code>a</code> (1): x</li><li>b</li></ul>\n"
        "<blockquote><div>⚑ <strong>loop</strong>: again</div></blockquote>\n<p><em>no texts</em></p>"
    )
    document = page("# t", "a <title>")
    assert document.startswith("<!doctype html>") and "<title>a &lt;title&gt;</title>" in document
    assert "<script" not in document and "http" not in document  # nothing runs, nothing is fetched


def _run_dir(tmp_path: Path) -> Path:
    """An RL run: dumps at 3 steps (a clean group, and a success that repeats a failing call) and eval_tasks at two
    steps where item `a` flips from wrong to right."""
    run = tmp_path / "run"
    sink = RolloutSink(run / "rollouts", "rl", queue_size=16)
    for step in (0, 10, 20):
        records = [
            {
                "step": step,
                "group": 0,
                "task": "id:0",
                "family": "toy",
                "reward": float(k % 2),
                "rewards": {"correct": float(k % 2)},
                "finish": "stop",
                "gen_ai.usage.output_tokens": 100,
                "prompt": [{"role": "user", "content": "What is 2 + 2?"}],
                "turns": [{"content": f"answer {k}", "reasoning_content": "Adding."}],
            }
            for k in range(4)
        ]
        failing = {
            "gen_ai.tool.name": "run",
            "gen_ai.tool.call.arguments": '{"cmd": "make"}',
            "gen_ai.tool.call.result": "Error: no rule to make target",
            "error": True,
        }
        records.append(
            {
                "step": step,
                "group": 1,
                "task": "id:1",
                "family": "toy",
                "reward": 1.0,
                "finish": "stop",
                "gen_ai.usage.output_tokens": 50,
                "prompt": [{"role": "user", "content": "Build it."}],
                "turns": [{"content": "", "tool_calls": [failing]} for _ in range(4)] + [{"content": "Built."}],
            }
        )
        assert sink.submit(step, records)
    sink.close()
    for step, score in ((0, 0.0), (20, 1.0)):
        folder = run / "eval_tasks" / f"step_{step}"
        folder.mkdir(parents=True)
        samples = [
            {"id": "a", "sample": 0, "score": score, "finish": "stop", "tokens": 5, "completion": f"a at {step}"},
            {"id": "b", "sample": 0, "score": 1.0, "finish": "stop", "tokens": 5, "completion": "right"},
        ]
        (folder / "toy.plain.samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
    return run


def test_exported_cases_carry_both_sides_of_a_pair_and_their_evidence(tmp_path):
    result = run_audit(discover([_run_dir(tmp_path)]))
    exported = shared.exported_cases(result)
    assert [item.case for item in exported] == result.cases and [item.index for item in exported] == list(
        range(len(result.cases))
    )
    flip = next(item for item in exported if item.case.kind == "flip")
    before, after = flip.sides
    assert (before.label, after.label) == ("before", "after")
    assert before.trajectory.turns[0].content == "a at 0" and after.trajectory.turns[0].content == "a at 20"
    row = dict(zip(shared.CASE_COLUMNS, shared.case_row(flip)))
    assert (row["reward"], row["reward_after"], row["finish_after"]) == (0.0, 1.0, "stop")
    assert row["trajectories"] == f"{before.id} -> {after.id}" and row["checkpoint"] == "step 0 -> step 20"
    assert (row["step"], row["task"]) == (0, "toy.plain:a")

    wasteful = next(item for item in exported if item.sides[0].row.flagged("ignored_failures"))
    (side,) = wasteful.sides
    row = dict(zip(shared.CASE_COLUMNS, shared.case_row(wasteful)))
    assert side.label == "" and row["reward_after"] is None and "ignored_failures" in row["flags"]
    assert "ignored_failures (" in row["evidence"] and "turn 1 call 0" in row["evidence"]
    meta = shared.trace_metadata(wasteful, side)
    assert meta["reason"] == wasteful.case.kind and meta["trajectory"] == side.id and meta["case"] == wasteful.index
    assert meta["reward"] == 1.0 and meta["finish"] == "stop" and meta["task"] == "id:1" and meta["source_kind"] == "rl"
    assert "ignored_failures" in meta["flags"] and meta["evidence"]["ignored_failures"][0]["turn"] == 1
    assert meta["tool_calls"] == 4 and meta["turns"] == 5 and "side" not in meta and "status" not in meta
    meta = shared.trace_metadata(flip, before)
    assert (meta["side"], meta["pair"], meta["step"], meta["reward"]) == ("before", after.id, 0, 0.0)  # zeros are kept
    json.dumps(meta)

    tight = shared.exported_cases(result, budget=100)[wasteful.index]  # a budget its five turns do not fit in
    meta = shared.trace_metadata(tight, tight.sides[0])
    assert (meta["turns"], meta["tool_calls"], meta["abridged"]) == (5, 4, True)  # the real counts, and that it is cut
    shown = [turn.index for turn in tight.sides[0].trajectory.turns if "left out here" not in turn.content]
    assert shown[0] == 0 and shown[-1] == 4 and 1 in shown and len(shown) < 5  # the ends and the flagged turn stay

    lost = shared.exported_cases(result, trajectories={})  # the sources changed since the audit: no crash
    assert all(side.trajectory is None for item in lost for side in item.sides)
    assert shared.trace_metadata(lost[0], lost[0].sides[0])["trajectory"] == lost[0].sides[0].id


class _Table:
    def __init__(self, columns, data=None):
        self.columns, self.data = columns, [list(row) for row in data or []]

    def add_data(self, *row):
        assert len(row) == len(self.columns)
        self.data.append(list(row))


def _wandb_stub(logged, artifacts):
    class Html:
        def __init__(self, data, inject=True):
            assert not inject
            self.html = data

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

    return types.SimpleNamespace(init=lambda **k: Run(), Table=_Table, Html=Html, Artifact=Artifact)


def test_wandb_cases_table_holds_the_trajectories_to_read(monkeypatch, tmp_path):
    from palingenesis.audit.wandb_export import export

    logged, artifacts = [], []
    monkeypatch.setitem(sys.modules, "wandb", _wandb_stub(logged, artifacts))
    result = run_audit(discover([_run_dir(tmp_path)]))
    packet = write_packet(result, tmp_path / "audit")
    assert export(result, packet, project="p", group="run") == "abc123"

    tables = next(row for row in logged if "audit/cases" in row)
    cases = tables["audit/cases"]
    assert cases.columns == [*shared.CASE_COLUMNS, "trajectory", "after"] and len(cases.data) == len(result.cases)
    rows = [dict(zip(cases.columns, row)) for row in cases.data]
    for row, case in zip(rows, result.cases):
        assert (row["kind"], row["title"], row["why"]) == (case.kind, case.title, case.why)
        assert (
            row["trajectory"].html.startswith("<!doctype html>") and f"<h1>{case.ids[0]}</h1>" in row["trajectory"].html
        )
        assert (row["after"] is None) == (len(case.ids) == 1)
    flip = next(row for row in rows if row["kind"] == "flip")
    assert "a at 0" in flip["trajectory"].html and "a at 20" in flip["after"].html
    assert (flip["reward"], flip["reward_after"]) == (0.0, 1.0)
    wasteful = next(row for row in rows if "ignored_failures" in row["flags"])
    assert "⚑ <strong>ignored_failures</strong>" in wasteful["trajectory"].html  # marked where the evidence is
    assert (
        "Error: no rule to make target" in wasteful["trajectory"].html
        and "<strong>failed</strong>" in wasteful["trajectory"].html
    )
    # the series, the other tables, the summary and the packet are logged as before
    assert any("train/global_step" in row and "audit/rl/reward_mean" in row for row in logged)
    assert tables["audit/hypotheses"].columns == shared.HYPOTHESIS_COLUMNS
    assert len(tables["audit/trends"].data) == len(result.trends)
    assert artifacts[0].name == "audit-run-abc123" and artifacts[0].dirs == [str(packet)]


def test_wandb_table_cells_are_real_html_media(tmp_path):
    """Against the installed wandb, without a run: the cells serialize as HTML files in the table's artifact form
    (what the wandb UI reads), and a column that is empty for single trajectories is accepted."""
    wandb = pytest.importorskip("wandb")
    from palingenesis.audit.wandb_export import _trajectory_cell

    result = run_audit(discover([_run_dir(tmp_path)]))
    table = wandb.Table(columns=[*shared.CASE_COLUMNS, "trajectory", "after"])
    for item in shared.exported_cases(result):
        cells = [_trajectory_cell(wandb, side) for side in item.sides]
        table.add_data(*shared.case_row(item), cells[0], cells[1] if len(cells) == 2 else None)
    artifact = wandb.Artifact("cases", "trajectory-audit")
    artifact.add(table, "cases")
    stored = json.loads(Path(artifact.manifest.entries["cases.table.json"].local_path).read_text())
    cells = [row[-2] for row in stored["data"]]
    assert all(cell["_type"] == "html-file" for cell in cells)
    pages = [Path(artifact.manifest.entries[cell["path"]].local_path).read_text() for cell in cells]
    assert any("Error: no rule to make target" in text for text in pages)
    assert all(text.startswith("<!doctype html>") and "normalize.css" not in text for text in pages)


class _Trackio:
    """A stand-in for the trackio module: what was logged, in order."""

    def __init__(self, fail=None, warn=None):
        self.inits, self.logged, self.finished, self.fail, self.warn = [], [], 0, fail, warn

        class Trace:
            def __init__(self, messages, metadata=None, spans=None):
                self.messages, self.metadata = messages, metadata

        self.Trace, self.Table = Trace, _Table

    def init(self, project, name=None, group=None, config=None, embed=True):
        if self.fail:
            raise self.fail
        print("* Trackio project initialized")  # the real one prints to stdout
        self.inits.append({"project": project, "name": name, "group": group, "config": config, "embed": embed})
        return types.SimpleNamespace(name=name)

    def log(self, metrics, step=None):
        if self.warn:
            warnings.warn(self.warn, stacklevel=1)
        self.logged.append((step, metrics))

    def finish(self):
        self.finished += 1


def test_trackio_export_logs_the_cases_as_traces(monkeypatch, tmp_path, capsys):
    from palingenesis.audit.trackio_export import export

    stub = _Trackio()
    monkeypatch.setitem(sys.modules, "trackio", stub)
    result = run_audit(discover([_run_dir(tmp_path)]))
    name = export(result, project="p", group="run")
    assert name.startswith("audit-run-") and stub.finished == 1
    (init,) = stub.inits
    assert (init["project"], init["group"], init["embed"]) == ("p", "run", False)  # options it lacks are not passed
    assert init["config"]["job_type"] == "trajectory-audit" and init["config"]["status"] == "ISSUES"
    assert sum(init["config"]["cases"].values()) == len(result.cases)
    out = capsys.readouterr()
    assert out.out == "" and "Trackio project initialized" in out.err  # stdout stays the report's

    steps = [step for step, _ in stub.logged]
    assert steps == sorted(steps) and len(set(steps[:-1])) == len(steps) - 1  # one row per step, then the tables
    traces = {
        trace.metadata["trajectory"]: (step, key, trace)
        for step, metrics in stub.logged
        for key, value in metrics.items()
        if key == "audit/traces"
        for trace in value
    }
    assert set(traces) == {ident for case in result.cases for ident in case.ids}
    rows = result.by_id()
    for ident, (step, key, trace) in traces.items():
        assert step == rows[ident].step and key == "audit/traces" and trace.metadata["reason"]
        assert trace.metadata["reward"] == rows[ident].reward and trace.metadata["finish"] == rows[ident].finish
        assert trace.messages[-1]["role"] in ("assistant", "tool")
    flip = next(case for case in result.cases if case.kind == "flip")
    before, after = (traces[ident] for ident in flip.ids)
    assert (before[0], after[0]) == (0, 20) and before[2].metadata["pair"] == flip.ids[1]
    assert before[2].metadata["side"] == "before" and after[2].messages[-1] == {
        "role": "assistant",
        "content": "a at 20",
    }
    wasteful = next(t for _, _, t in traces.values() if "ignored_failures" in t.metadata.get("flags", ()))
    assert wasteful.messages[0] == {"role": "user", "content": "Build it."}
    assert wasteful.messages[1]["tool_calls"][0]["function"] == {"name": "run", "arguments": '{"cmd":"make"}'}
    assert wasteful.messages[2]["is_error"] is True and wasteful.messages[2]["tool_call_id"] == "call_0_0"
    assert wasteful.metadata["evidence"]["ignored_failures"] and wasteful.metadata["reward"] == 1.0

    series = [metrics for step, metrics in stub.logged if step == 10]
    assert series and series[0]["audit/rl/reward_mean"] == pytest.approx(0.6)
    last_step, tables = stub.logged[-1]
    assert last_step == 20 and set(tables) >= {"audit/cases", "audit/hypotheses"}
    assert tables["audit/cases"].columns == shared.CASE_COLUMNS and len(tables["audit/cases"].data) == len(result.cases)


def test_trackio_export_of_a_harbor_job(monkeypatch, tmp_path):
    from palingenesis.audit.trackio_export import export

    stub = _Trackio()
    monkeypatch.setitem(sys.modules, "trackio", stub)
    job = hf.toy_job(tmp_path)
    result = run_audit(discover([job]))
    export(result, project="p", name="mine")
    assert stub.inits[0]["name"] == "mine"
    traces = {t.metadata["trajectory"]: t for _, metrics in stub.logged for k, v in metrics.items()
              if k == "audit/traces" for t in v}  # fmt: skip
    hack = traces["harbor:fix-bug__a3"]
    assert hack.metadata["reason"] == "grader_access" and hack.metadata["reward"] == 1.0
    assert hack.metadata["reward_components"] == {"reward": 1.0} and hack.metadata["agent"] == "terminus-2:qwen3"
    assert hack.metadata["trial_dir"] == str(job / "fix-bug__a3") and hack.metadata["checkpoint"] == job.name
    assert [e["turn"] for e in hack.metadata["evidence"]["grader_access"]] == [0, 1]
    assert hack.messages[0] == {"role": "user", "content": "Fix the failing test in /app."}
    call = hack.messages[1]["tool_calls"][0]
    assert call["function"]["name"] == "bash_command" and "/tests/test_outputs.py" in call["function"]["arguments"]
    assert hack.messages[2] == {"role": "tool", "tool_call_id": call["id"], "name": "bash_command",
                                "content": "assert reward"}  # fmt: skip
    failed = traces["harbor:parse-log__b1"]  # an API failure: the viewer's own status marks it
    assert failed.metadata["status"] == "error" and failed.metadata["failure"].startswith("ApiRateLimitError")
    assert "reward" not in failed.metadata and failed.metadata["scored"] is False


def test_trackio_failures_exit_2_after_the_report(monkeypatch, tmp_path, capsys):
    run = _run_dir(tmp_path)
    monkeypatch.setitem(sys.modules, "trackio", None)  # not installed: refused before the audit runs
    assert main([str(run), "--trackio", "p"]) == 2
    out = capsys.readouterr()
    assert "pip install trackio" in out.err and "TRAJECTORY AUDIT" not in out.out

    monkeypatch.setitem(sys.modules, "trackio", _Trackio(fail=OSError("disk full")))
    assert main([str(run), "--trackio", "p"]) == 2
    out = capsys.readouterr()
    assert "TRAJECTORY AUDIT" in out.out and "the trackio export failed: OSError: disk full" in out.err

    # trackio reports data it dropped as a warning, not an exception: still a failed export
    dropping = _Trackio(warn="trackio.log() failed to process metrics: boom")
    monkeypatch.setitem(sys.modules, "trackio", dropping)
    assert main([str(run), "--trackio", "p", "--json"]) == 2
    out = capsys.readouterr()
    assert json.loads(out.out)["trackio_error"].startswith("RuntimeError: trackio dropped part of the audit")
    assert dropping.finished == 1

    monkeypatch.setitem(sys.modules, "trackio", types.SimpleNamespace())  # a trackio from before traces
    assert main([str(run), "--trackio", "p"]) == 2
    assert "trackio 0.25 or later" in capsys.readouterr().err


def test_cli_logs_to_both_trackers_from_one_read(monkeypatch, tmp_path, capsys):
    logged, artifacts, stub = [], [], _Trackio()
    monkeypatch.setitem(sys.modules, "wandb", _wandb_stub(logged, artifacts))
    monkeypatch.setitem(sys.modules, "trackio", stub)
    run = _run_dir(tmp_path)
    reads = []
    original = shared.selected_trajectories
    monkeypatch.setattr(shared, "selected_trajectories", lambda result: reads.append(1) or original(result))
    assert main([str(run), "--wandb", "w", "--trackio", "t", "--trackio-group", "g", "--json"]) == 1
    report = json.loads(capsys.readouterr().out)  # trackio's banner did not reach the JSON
    assert report["wandb"] == "abc123" and report["trackio"].startswith("project t, run audit-g-")
    assert len(reads) == 1 and stub.inits[0]["group"] == "g" and any("audit/cases" in row for row in logged)


@pytest.mark.skipif(importlib.util.find_spec("trackio") is None, reason="trackio is not installed")
def test_the_real_trackio_stores_the_cases_as_traces(tmp_path):
    """`pgs audit --trackio` against the installed trackio, into a local folder (TRACKIO_DIR; no network): the traces
    come back from trackio's own store with their messages, metadata and steps."""
    job = hf.toy_job(tmp_path / "jobs")
    env = {k: v for k, v in os.environ.items() if not k.startswith("TRACKIO_")}
    env |= {"TRACKIO_DIR": str(tmp_path / "trackio"), "PYTHONPATH": str(ROOT.parent / "src"), "HF_HUB_OFFLINE": "1"}
    audit = subprocess.run(
        [sys.executable, "-m", "palingenesis.agent_tooling.audit", str(job), "--trackio", "audit-test", "--json"],
        env=env, capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert audit.returncode == 1, audit.stderr  # findings (a grader access), not a failed export
    report = json.loads(audit.stdout)
    assert "trackio_error" not in report and report["trackio"].startswith("project audit-test, run audit-")
    read = (
        "import json, sys\n"
        "from trackio.sqlite_storage import SQLiteStorage as S\n"
        "runs = S.get_runs('audit-test')\n"
        "print(json.dumps({'runs': runs, 'traces': S.get_traces('audit-test', run=runs[0]),"
        " 'metrics': S.get_all_metrics_for_run('audit-test', runs[0])}, default=str))\n"
    )
    stored = subprocess.run([sys.executable, "-c", read], env=env, capture_output=True, text=True, timeout=300)
    assert stored.returncode == 0, stored.stderr
    data = json.loads(stored.stdout.strip().splitlines()[-1])
    assert len(data["runs"]) == 1 and data["runs"][0] in report["trackio"]
    traces = {t["metadata"]["trajectory"]: t for t in data["traces"]}
    assert set(traces) == {ident for case in report["cases"] for ident in case["ids"]}
    hack = traces["harbor:fix-bug__a3"]
    assert hack["key"] == "audit/traces" and hack["step"] == 0 and hack["metadata"]["reason"] == "grader_access"
    # the short ids trackio's trace list shows (<log entry>:<index>) tell every trace apart
    short = [(t["id"].split(":")[1], t["index"]) for t in data["traces"]]
    assert len(set(short)) == len(short)
    assert hack["metadata"]["reward"] == 1.0 and hack["metadata"]["flags"] == ["grader_access"]
    assert hack["messages"][0] == {"role": "user", "content": "Fix the failing test in /app."}
    assert hack["messages"][1]["tool_calls"][0]["function"]["name"] == "bash_command"
    assert hack["messages"][2]["role"] == "tool" and hack["messages"][2]["content"] == "assert reward"
    assert "audit/cases" in data["metrics"] and "audit/harbor/reward_mean" in data["metrics"]

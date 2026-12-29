"""What pgs rollouts prints: the verdict and its limits, the course over the steps, why rollouts failed, each text
once, one trajectory with --show, and what is missing when there is nothing to read."""

import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from palingenesis import terminal  # noqa: E402
from palingenesis.agent_tooling import rollouts  # noqa: E402
from palingenesis.rollouts import RolloutSink, dump_files, read_records  # noqa: E402

LONG = "the same long answer, repeated by the policy " * 3


def record(finish="stop", reward=1.0, **fields):
    turn = {"duration_s": 1.0, "gen_ai.usage.output_tokens": 10, "content": "an answer"}
    return {"finish": finish, "reward": reward, "gen_ai.usage.output_tokens": 10, "turns": [turn], **fields}


def dump(directory: Path, steps: dict[int, list[dict]], shard_steps: int = 100) -> Path:
    sink = RolloutSink(directory, "rl", queue_size=len(steps) + 1, shard_steps=shard_steps)
    for step, records in steps.items():
        sink.submit(step, records)
    sink.close()
    return directory


def run(capsys, *argv) -> tuple[int, str, str]:
    with pytest.raises(SystemExit) as stop:
        rollouts.main([str(a) for a in argv])
    out = capsys.readouterr()
    return stop.value.code, out.out, out.err


def shown(records, top: int = 5) -> str:
    details = rollouts.Details()
    report = rollouts.analyze(records, top, details=details)
    return terminal.rendered(lambda console: rollouts.print_report(report, console, details))


def test_the_verdict_is_first_and_names_the_alarms_which_end_the_report(tmp_path, capsys):
    dump(tmp_path / "rollouts", {5: [record("length", loop=True), record()]})
    code, out, _ = run(capsys, "--dir", tmp_path)
    assert code == 1
    verdict = next(line for line in out.splitlines() if "Verdict" in line)
    assert "ISSUES, 2 alarms: length_share, loop_share" in verdict and "length 50.0% (limit 20%)" in out
    assert out.index("Verdict") < out.index("Finish") < out.index("WARNING: length_share 0.500 > 0.2: ")
    assert "--show 5-0-0" in out and "pgs audit" in out and "data.loop_recovery" in out
    code, out, _ = run(capsys, "--dir", tmp_path, "--threshold", "length_share=1", "--threshold", "loop_share=1")
    assert code == 0 and "HEALTHY, no alarms" in out and "OK: No alarms in 2 trajectories." in out
    assert "Lowest reward: none below the maximum, 1; some of them" in out


def test_the_json_report_has_nothing_of_the_details(tmp_path, capsys):
    dump(tmp_path, {5: [record("error", info={"error": "Boom"})], 6: [record()]})
    _, out, err = run(capsys, "--dir", tmp_path, "--json")
    report = json.loads(out)
    assert report == {**rollouts.analyze(read_records(tmp_path)), "directory": str(tmp_path)}
    assert "Boom" not in out and "running: reading the dumps" in err


def test_many_steps_become_ranges_that_hold_every_episode():
    records = [record(reward=float(step >= 100), step=step, trajectory_id=f"{step}-0-0") for step in range(0, 200, 10)]
    out = shown(records)
    table = out.split("By step")[1].split("\n\n")[0].splitlines()[2:]
    assert len(table) == rollouts.STEP_ROWS and sum(int(row.split()[1]) for row in table) == 20
    assert table[0].split()[0].startswith("0-") and table[-1].split()[0].endswith("-190")
    assert table[0].split()[2] == "0.000" and table[-1].split()[2] == "1.000"
    assert "By step" not in shown(records[:1])


def test_failed_rollouts_say_why():
    failed = [
        record("error", 0.0, info={"error": f"Timeout: {i % 6}\nline"}, trajectory_id=f"1-0-{i}") for i in range(8)
    ]
    out = shown([*failed, record("error", 0.0, trajectory_id="1-0-8")])
    assert "Failed rollouts: 9" in out and "Timeout: 0\\nline" in out and "1-0-6" in out
    assert "... 2 more errors" in out
    assert "(no reason in the dump)" in shown([record("error", 0.0, trajectory_id="1-0-8")])


def test_a_long_text_is_printed_once_and_named_after_that():
    turn = {"gen_ai.usage.output_tokens": 10, "content": LONG}
    out = shown([record(turns=[turn], trajectory_id="1-0-0"), record(turns=[turn], trajectory_id="1-0-1")])
    assert out.count(LONG.strip()) == 1 and out.count("all 2: same text as 1-0-1 above") == 1
    assert "same text" not in shown([record(trajectory_id="1-0-0")])  # a short text is shorter than the note


def test_an_episode_cut_while_reasoning_shows_the_reasoning_and_the_earlier_answer():
    turns = [{"content": "first answer"}, {"content": None, "reasoning_content": "so let me think"}]
    out = shown([record("length", turns=turns, trajectory_id="1-0-0")])
    assert "first answer" in out and "last turn, reasoning without an answer: so let me think" in out


def test_a_turn_without_a_token_count_and_text_with_control_characters_print():
    turn = {"duration_s": 2.0, "content": "\x1b[31mred\nline"}
    out = shown([record(turns=[turn], trajectory_id="1-0-0")])
    assert "2.00s" in out and "\x1b" not in out and "\\x1b[31mred\\nline" in out


def test_roles_have_their_own_example():
    records = [record("length", role="solver", trajectory_id="1-0-0")]
    records += [record(role="checker", trajectory_id=f"1-0-{i}") for i in range(1, 10)]
    details = rollouts.Details()
    alarms = rollouts.analyze(records, details=details)["alarms"]
    assert [rollouts._alarm_name(alarm) for alarm in alarms] == ["role solver: length_share"]
    assert details.example(alarms) == ("role solver: length_share", "1-0-0")


def test_nothing_to_read_says_what_is_missing(tmp_path, capsys):
    code, out, _ = run(capsys, "--dir", tmp_path / "typo")
    assert code == 1 and "no trajectory records found" in out and "no such directory" in out
    code, out, _ = run(capsys, "--dir", tmp_path)
    assert code == 1 and "logging.dump_trajectories" in out
    dump(tmp_path, {5: [record()]})
    code, out, _ = run(capsys, "--dir", tmp_path, "--since", 50)
    assert code == 1 and "steps 0 to 99, no trajectory with --since 50" in out


def test_show_prints_one_trajectory(tmp_path, capsys):
    call = {"gen_ai.tool.name": "bash", "gen_ai.tool.call.arguments": '{"cmd": "ls"}', "error": True}
    call["gen_ai.tool.call.result"] = "\x1b[2Jno such file"
    turns = [{"content": "look\there", "tool_calls": [call]}]
    dump(
        tmp_path / "rollouts", {5: [record(), record("turns", turns=turns, prompt=[{"role": "user", "content": "Q"}])]}
    )
    for ident in ("5-0-1", "rl:5-0-1"):
        code, out, _ = run(capsys, "--dir", tmp_path, "--show", ident)
        assert code == 0 and '"cmd": "ls"' in out and "**failed**" in out and "| finish | turns |" in out
        assert "\x1b" not in out and "\\x1b[2Jno such file" in out
    code, out, _ = run(capsys, "--dir", tmp_path, "--show", "5-0-1", "--json")
    assert code == 0 and json.loads(out)["trajectory_id"] == "5-0-1"
    code, out, err = run(capsys, "--dir", tmp_path, "--show", "5-0-7")
    assert code == 1 and not out and "it has 2, 5-0-0 to 5-0-1" in err
    assert run(capsys, "--dir", tmp_path, "--show", "nonsense")[0] == 2


def test_reading_skips_files_before_since_and_counts_the_others(tmp_path):
    dump(tmp_path, {step: [record()] for step in (5, 15, 25, 27)}, shard_steps=10)
    assert [f[:2] for f in dump_files(tmp_path, since=15)] == [(10, 19), (20, 29)]
    assert [f[:2] for f in dump_files(tmp_path, steps=[5, 27])] == [(0, 9), (20, 29)]
    done = []
    records = list(read_records(tmp_path, since=26, on_file=done.append))
    assert [r["step"] for r in records] == [27] and done == [1]


def test_every_line_is_one_line_in_a_log(tmp_path, capsys):
    name = "mcp__a_server_with_a_very_long_name__" + "tool" * 30
    call = {"gen_ai.tool.name": name, "error": False, "duration_s": 1.0}
    turn = {"duration_s": 1.0, "gen_ai.usage.output_tokens": 10, "content": "word " * 50, "tool_calls": [call]}
    dump(tmp_path, {5: [record(turns=[turn], tool_calls=1)]})
    _, out, _ = run(capsys, "--dir", tmp_path)
    assert any(name in line and "100" not in line and line.rstrip().endswith("1s") for line in out.splitlines())
    assert any(("word " * 50).strip() in line for line in out.splitlines())


def test_terminal_and_log_say_the_same(monkeypatch):
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setenv("TERM", "dumb")
    records = [record("length", loop=True, step=s, trajectory_id=f"{s}-0-0", rewards={"a": 1.0}) for s in range(3)]
    details = rollouts.Details()
    report = rollouts.analyze(records, details=details)
    out = Terminal()
    rollouts.print_report(report, terminal.make_console(out), details)
    log = terminal.rendered(lambda console: rollouts.print_report(report, console, details))
    assert out.getvalue().split() == log.split()

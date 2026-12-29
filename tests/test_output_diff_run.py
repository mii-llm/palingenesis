"""What pgs diff-run prints: which items flipped, where they diverge, and what was left out."""

import io
import json
import sys

import pytest

from palingenesis.diff_run import main


class Tty(io.StringIO):
    def isatty(self):
        return True


@pytest.fixture(autouse=True)
def _environment(monkeypatch):
    for name in ("FORCE_COLOR", "NO_COLOR", "TTY_COMPATIBLE", "TTY_INTERACTIVE", "SLURM_JOB_ID", "PGS_PLAIN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLUMNS", "80")


@pytest.fixture
def run(tmp_path, capsys):
    def _run(before, after, *flags):
        paths = []
        for name, rows in (("before", before), ("after", after)):
            path = tmp_path / f"{name}.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            paths.append(str(path))
        assert main([*paths, *flags]) == 0
        return capsys.readouterr()

    return _run


def _turn(text, *tools):
    return {"role": "assistant", "content": text, "tool_calls": [{"function": {"name": t}} for t in tools]}


def _episode(item, score, *turns):
    return {"id": item, "score": score, "messages": [{"role": "user", "content": "Fix it"}, *turns]}


def _line(out, start):
    return next(line for line in out.splitlines() if line.strip().startswith(start))


def test_the_largest_changes_come_first_and_the_count_says_how_many_there_are(run):
    before = [{"id": f"q{i}", "score": 0.6} for i in range(7)] + [
        {"id": "worst", "score": 1.0},
        {"id": "up", "score": 0},
    ]
    after = [{"id": f"q{i}", "score": 0.4} for i in range(7)] + [
        {"id": "worst", "score": 0.0},
        {"id": "up", "score": 1},
    ]
    out = run(before, after).out
    lines = out.splitlines()
    at = lines.index("  Regressions, 5 of 8, largest drop first")
    assert lines[at + 2].split() == ["worst", "1.0000", "0.0000", "-1.0000"]
    assert "Improvements, all 1, largest gain first" in out and _line(out, "up ").split()[-1] == "+1.0000"
    assert "--show 0" in out and "INFO: the flipped items have scores but no text" in out
    out = run(before, after, "--show", "0").out
    assert "Regressions, all 8" in out and "q6" in out and "--show" not in out


def test_the_turn_is_counted_from_one_and_shows_the_tools_and_texts(run):
    shared = "The same long beginning of both of the answers, word for word, then "
    before = [
        _episode("a", 1.0, _turn("look", "read"), _turn(shared + "patched\nit", "edit")),
        _episode("b", 1.0, _turn("x")),
    ]
    after = [
        _episode("a", 0.0, _turn("look", "read"), _turn(shared + "removed it", "rm")),
        _episode("b", 0.2, _turn("x")),
    ]
    out = run(before, after).out
    assert _line(out, "a ").split() == ["a", "1.0000", "0.0000", "-1.0000", "2", "edit", "->", "rm"]
    assert _line(out, "b ").endswith("-  same text")
    assert "a, turn 2" in out and "patched\\nit" in out and "removed it" in out and "The same long" not in out


def test_every_item_is_accounted_for(run):
    before = [{"id": "a", "score": 1}, {"id": "b", "score": None}, {"id": "c", "score": 1}]
    after = [{"id": "a", "score": 1}, {"id": "b", "score": 1}, {"id": "d", "score": 1}, {"id": "e", "score": 1}]
    out = run(before, after).out
    assert "3 rows, 3 items, 1 without a score" in _line(out, "Before")
    assert "1 items; left out: 1 only in before, 2 only in after, 1 without a score" in _line(out, "Matched")


@pytest.mark.parametrize(
    ("after", "reason"),
    [([{"id": "z", "score": 1}], "no item is in both runs"), ([{"id": "a"}], "none of the 1 shared items has a score")],
)
def test_nothing_to_compare_is_a_warning_not_none(run, after, reason):
    out = run([{"id": "a", "score": 1}], after).out
    assert f"WARNING: {reason}" in out and "None" not in out


def test_mining_says_what_was_left_out_and_which_pairs_have_no_prompt(run, tmp_path):
    before = [
        {"id": "ok", "score": 1, "prompt": "Q", "response": "right"},
        {"id": "bare", "score": 1, "response": "right"},
        {"id": "long", "score": 1, "prompt": "Q", "response": "right" * 50},
        {"id": "same", "score": 1, "prompt": "Q", "response": "same"},
    ]
    after = [{**r, "score": 0, "response": "same" if r["id"] == "same" else "wrong"} for r in before]
    mined = tmp_path / "pairs.jsonl"
    flags = ("--mine-out", str(mined), "--max-len-ratio", "3")
    out = run(before, after, *flags).out
    assert f"2 regression-repair DPO pairs -> {mined}" in out
    assert "2 of 4 regressions left out: 1 over --max-len-ratio 3, 1 without text in both runs or with" in out
    assert "WARNING: 1 of the 2 mined pairs have an empty prompt" in out
    assert len(mined.read_text().splitlines()) == 2  # reported, still written

    captured = run(before, after, *flags, "--json")
    report = json.loads(captured.out)
    assert [e["id"] for e in report["regression_examples"]] == ["ok", "bare", "long", "same"]
    assert "have an empty prompt" in captured.err and "running: comparing" in captured.err


def test_a_score_field_that_no_row_has_is_a_warning(run):
    rows = [{"id": "a", "score": 1}]
    assert "WARNING: no row has the field strictt" in run(rows, rows, "--score-field", "strictt").out


def test_a_terminal_gets_the_same_facts_without_log_lines(run, monkeypatch):
    item = "a-very-long-item-name/" * 6
    out = Tty()
    monkeypatch.setattr(sys, "stdout", out)
    run([{"id": item, "score": 1}], [{"id": item, "score": 0}])
    assert item in out.getvalue() and "Started" not in out.getvalue() and "running:" not in out.getvalue()

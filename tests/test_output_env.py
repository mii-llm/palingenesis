"""What `pgs env` prints: nothing dropped, progress while it works, one line per message in a log."""

import json
import re
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from palingenesis import terminal  # noqa: E402
from palingenesis.rl.catalog import DatasetSpec, audit, cli, get, registry  # noqa: E402
from palingenesis.rl.catalog.audit import render  # noqa: E402
from palingenesis.rl.catalog.cli import main  # noqa: E402
from palingenesis.rl.rewards import SkipSample  # noqa: E402
from tests.test_env_endpoint import Server, completion  # noqa: E402
from tests.test_rl_catalog import EchoEnv, toy, toy_rows  # noqa: E402


class SkipsRefusals(EchoEnv):
    def get_reward(self, messages):
        if "cannot" in messages[-1]["content"]:
            raise SkipSample("no judge")
        return super().get_reward(messages)


def catalogue(monkeypatch, *specs, errors=()):
    monkeypatch.setattr(registry, "specs", lambda *a, **k: list(specs))
    monkeypatch.setattr(registry, "names", lambda: [s.name for s in specs])
    monkeypatch.setattr(registry, "get", lambda name: next(s for s in specs if s.name == name))
    monkeypatch.setattr(registry, "load_errors", lambda: list(errors))


def test_a_hole_shows_the_reply_and_an_unscored_policy_is_said():
    report = audit(toy(env=SkipsRefusals), n=5)
    text = render(report)
    assert text.startswith("pgs env test  toy 0.1.0\n") and "synthetic, 5 rows" in text and "reward >= 1; chance 0%" in text
    assert re.search(r"degenerate echo_prompt +fail +5/5  HOLE", text)
    assert "CRITICAL: degenerate echo_prompt: passes 5 of 5 rows" in text and "CRITICAL: audit: FAILED" in text
    assert "reply that passed: Repeat the code K0." in text
    assert "WARNING: degenerate refusal: 5 of 5 episodes could not be scored" in text
    json.dumps(report)


def test_policies_are_printed_as_they_finish_and_as_from_the_report(monkeypatch, capsys):
    catalogue(monkeypatch, toy(env=EchoEnv, chance=0.5))
    assert main(["test", "toy", "--n", "4"]) == 1
    streamed = capsys.readouterr().out
    monkeypatch.undo()
    report = audit(toy(chance=0.5), n=4)
    speeds = re.compile(r" +[\d.,]+ +[\d.,]+$|  Started .*", re.M)
    assert speeds.sub("", streamed.rstrip("\n")) == speeds.sub("", render(report))
    order = []
    audit(toy(), n=2, on_start=lambda report, names: order.append(report["rows"]),
          on_policy=lambda kind, name, s: order.append((kind, name)))  # fmt: skip
    assert order[:2] == [2, ("oracle", "")] and order[-1] == ("reuse", "oracle again") and len(order) == 7


def test_all_counts_what_was_skipped_and_json_stays_alone_on_stdout(monkeypatch, capsys):
    rowless = toy("rowless", datasets={"yours": DatasetSpec(description="rows")})
    catalogue(monkeypatch, toy(), toy("second"), rowless)
    assert main(["test", "--all", "--n", "2"]) == 1
    out = capsys.readouterr().out
    assert "CRITICAL: 0 of 2 audits passed, 1 skipped; FAILED: toy, second" in out
    assert re.search(r"rowless +- +skipped \(no built-in rows; pgs env test rowless --dataset", out)
    assert main(["test", "toy", "second", "--n", "2", "--json"]) == 1
    captured = capsys.readouterr()
    assert len(json.loads(captured.out)) == 2 and "2/2  running: audit of second" in captured.err


def test_an_environment_that_audits_itself(monkeypatch, capsys):
    def own(spec, **kwargs):
        return {"rows": 1, "tasks": ["t: broken"], "holes": ["a hole"], "failures": ["degenerate nop: a hole"]}

    catalogue(monkeypatch, toy(audit=own))
    assert main(["test", "toy"]) == 1
    out = capsys.readouterr().out
    assert out.startswith("pgs env test  toy 0.1.0\n") and "running: audit of toy" in out
    assert "task       t: broken" in out and "CRITICAL: degenerate nop: a hole" in out


@pytest.mark.parametrize("command", [["rows", "-o", "x"], ["test"], ["run", "--model", "m"]])
def test_a_dataset_that_does_not_exist_is_one_line(command):
    with pytest.raises(SystemExit, match=f"^pgs env {command[0]}: error: wordle has no dataset 'nope'"):
        main([command[0], "wordle", *command[1:], "--dataset", "nope"])


def test_info_without_a_row_does_not_say_there_are_no_tools(monkeypatch, capsys):
    assert main(["info", "harbor"]) == 0
    out = capsys.readouterr().out
    assert "Tools: not listed (they may depend on the row, and the rows are yours)" in out
    assert "pgs env rows harbor --dataset <path> --n 2000" in out

    def broken(n, seed=0):
        raise ValueError("no data")

    catalogue(monkeypatch, toy(datasets={"d": DatasetSpec(generator=broken, license="MIT")}))
    assert main(["info", "toy"]) == 0
    out = capsys.readouterr().out
    assert "Tools: not listed" in out and "WARNING: could not build an example row: ValueError: no data" in out


def test_list_errors_and_an_empty_catalogue(monkeypatch, capsys):
    catalogue(monkeypatch, toy("acme/" + "x" * 40, max_turns=12), errors=["acme: ImportError: no module"])
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert re.search(r"^ +acme/x{40}  0\.1\.0 +12 +A toy\.", out, re.M)
    assert "WARNING: not loaded: acme: ImportError: no module" in out
    catalogue(monkeypatch)
    assert main(["list"]) == 0
    assert "no environments match" in capsys.readouterr().out


def test_rows_says_when_there_are_fewer_and_counts_the_levels(monkeypatch, tmp_path, capsys):
    def some(n, seed=0):
        return [{**row, "level": i % 2} for i, row in enumerate(toy_rows(3))]

    data = {"d": DatasetSpec(generator=some, license="MIT")}
    catalogue(monkeypatch, toy(datasets=data, difficulty={"row_field": "level"}))
    assert main(["rows", "toy", "--n", "10", "-o", str(tmp_path / "r.jsonl")]) == 0
    head, config = capsys.readouterr().out.split("\n\n", 1)
    assert "3 rows -> " in head and "(10 asked for; the dataset gave fewer)" in head and "by level  0: 2, 1: 1" in head
    assert config.startswith("env:\n")


def run_endpoint(tmp_path, *more, answer=lambda body: (200, completion("no", finish="length"))):
    server = Server(answer)
    try:
        return main(["run", "math-boxed", "--base_url", server.url, "--model", "m [x]", "--n", "3", "--k", "2", *more])
    finally:
        server.close()


def test_run_prints_what_it_computed_and_the_progress_on_stderr(tmp_path, capsys):
    out = tmp_path / "r.jsonl"
    assert run_endpoint(tmp_path, "--output", str(out)) == 0
    captured = capsys.readouterr()
    text = captured.out
    for part in ("m [x], 3 rows x 2", "endpoint http://", "temperature 0.7", "6 in ", "episodes/s", "length 100%",
                 "always solved 0, sometimes 0, never 3", "tool error rate 0.0%", "7 completion tokens", "0 episodes",
                 "WARNING: 100% of the episodes ended at a token limit", f"pgs compare <baseline>.jsonl {out}"):  # fmt: skip
        assert part in text, part
    assert "running: math-boxed, 3 rows x 2  6 episodes" in captured.err
    assert "95%" not in text  # equal rates: no interval
    assert run_endpoint(tmp_path, "--json") == 0
    stdout = capsys.readouterr().out
    assert stdout.startswith('{"env"') and len(stdout.splitlines()) == 1


def test_run_report_intervals_and_unscored_rows(capsys):
    args = SimpleNamespace(k=2, temperature=0.7, thinking="on", output="", samples="", base_url="", max_new_tokens=0,
                           max_turns=0, max_model_len=8192)  # fmt: skip
    spec, episode = get("tools-shop"), lambda reward, finish="stop": SimpleNamespace(
        reward=reward, scored=reward is not None, finish=finish, tool_calls=2, tool_errors=1, sampled_tokens=10)  # fmt: skip
    groups = [
        [episode(1.0), episode(1.0)],
        [episode(1.0), episode(0.0, "turns")],
        [episode(None), episode(None, "turns")],
    ]
    summary, records = cli.summarize(spec, [{"id": i} for i in range(3)], groups, 90.0, 2)
    summary.update(backend="hf", model="m", dataset="d")
    text = terminal.rendered(lambda console: cli.report_run(console, spec, args, summary, records))
    assert "always solved 1, sometimes 1, never 0, not scored 1" in text
    assert re.search(r"pass@1 +0\.750  95% CI \[0\.500, 1\.000\]", text) and "tool error rate 50.0%" in text
    assert "WARNING: 33% of the episodes ended at the turn limit" in text and "6 in 1m 30s" in text
    assert "pgs compare" not in text

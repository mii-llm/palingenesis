"""What `pgs harbor` and `pgs harness` print: every failure with its reason, rows as tasks finish, silent work named."""

import json
import subprocess
import urllib.request

import pytest

from palingenesis.rl.envs import harbor, harbor_fetch
from palingenesis.rl.envs.harness import available, capture, get_profile


@pytest.fixture
def tasks(tmp_path, monkeypatch):
    """A folder of tasks whose check results are given: {folder name: (result, uncut errors)}."""

    def make(results: dict[str, tuple[dict, dict]]) -> str:
        for name in results:
            (tmp_path / "tasks" / name).mkdir(parents=True)
            (tmp_path / "tasks" / name / "instruction.md").write_text("x")

        def check(d, *args, errors=None):
            result, found = results[d.name]
            errors.update(found)
            return {"task": d.name, **result}

        monkeypatch.setattr(harbor, "check_task", check)
        return str(tmp_path / "tasks")

    return make


def _line(out: str, *words: str) -> str:
    found = [line for line in out.splitlines() if all(w in line for w in words)]
    assert len(found) == 1, (words, out)
    return found[0]


def test_check_says_why_each_task_is_not_valid(tasks, capsys):
    built = "RuntimeError: docker build failed for broken: " + "step\n" * 100 + "E: no package foo"
    root = tasks({
        "good": ({"oracle": 1.0, "nop": 0.0, "valid": True}, {}),
        "low": ({"oracle": 0.5, "nop": 0.0, "oracle_exit": 3, "valid": False}, {}),
        "free": ({"oracle": 1.0, "nop": 1.0, "valid": False}, {}),
        "alone": ({"oracle": None, "nop": 0.0, "valid": False}, {}),
        "broken": ({"oracle": None, "nop": None, "oracle_error": built[:300], "nop_error": built[:300],
                    "valid": False}, {"nop": built, "oracle": built}),
        "large": ({"valid": None, "skipped": "image X is 14.2 GiB to download"}, {}),
    })  # fmt: skip
    assert harbor.main(["check", root]) == 1
    out = capsys.readouterr().out
    assert "BAD" not in _line(out, "oracle=1.0  nop=0.0", "good")
    low = _line(out, "BAD", "low")
    assert "oracle=0.5" in low and "earns 0.5" in low and "exited with 3" in low
    assert "doing nothing earns 1.0" in _line(out, "BAD", "free")
    assert "no oracle to run" in _line(out, "BAD", "alone", "oracle=- ")
    broken = _line(out, "BAD", "broken")  # one line, with the end of docker's message, once
    assert broken.endswith("E: no package foo") and "nop, oracle: RuntimeError" in broken
    assert "14.2 GiB" in _line(out, "skip", "large")
    assert "1/5 valid, 4 BAD, 1 skipped, in " in out


def test_check_json_is_the_results_in_order_and_nothing_else(tasks, capsys):
    result = {"oracle": 1.0, "nop": 0.0, "valid": True}
    root = tasks({name: (result, {}) for name in "abcdefgh"})
    assert harbor.main(["check", root, "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == [{"task": name, **result} for name in "abcdefgh"]
    assert "running: a" in captured.err


def test_check_that_checked_nothing_says_so(tasks, tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    assert harbor.main(["check", str(tmp_path / "empty")]) == 0
    assert "Nothing was checked: no folder" in capsys.readouterr().out
    assert harbor.main(["check", tasks({"a": ({"valid": None, "skipped": "too large"}, {})})]) == 0
    assert "every task was skipped" in capsys.readouterr().out


def test_check_task_gives_the_uncut_error_apart_from_its_result(tmp_path, monkeypatch):
    class Runtime:
        def __init__(self, *args):
            pass

        def start(self):
            raise RuntimeError("x" * 500 + "the cause")

        def stop(self):
            pass

    monkeypatch.setattr(harbor, "DockerRuntime", Runtime)
    (tmp_path / "instruction.md").write_text("x")
    (tmp_path / "task.toml").write_text("")
    errors = {}
    result = harbor.check_task(tmp_path, errors=errors)
    assert errors["nop"].endswith("the cause") and result["nop_error"] == errors["nop"][:300]


def test_fetch_prints_failures_once_and_names_its_record(tmp_path, capsys):
    inventory = tmp_path / "inventory.jsonl"
    inventory.write_text(json.dumps({"task_id": "t1"}) + "\n")
    assert harbor.main(["fetch", str(inventory), "--out", str(tmp_path / "out")]) == 1
    captured = capsys.readouterr()
    failed, _, summary = captured.out.partition("\n")
    assert failed.startswith("FAILED t1: ValueError: the row has neither") and json.loads(summary)["failed"] == 1
    assert "running: fetching" in captured.err and "fetch.json" in captured.err
    assert harbor.main(["fetch", str(inventory), "--out", str(tmp_path / "out"), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["failed"] == 1
    assert harbor_fetch.fetch([], tmp_path / "none", None, "r") == []


def test_profiles_are_listed_with_what_they_emulate(capsys):
    assert capture.main(["profiles"]) == 0
    out = capsys.readouterr().out
    for key in available():
        assert _line(out, f"  {key} ", get_profile(key).emulates)
    assert f"palingenesis-default without a version is {get_profile('palingenesis-default').id}" in out


@pytest.mark.parametrize("requests, code", [(0, 2), (1, 0)])
def test_capture_shows_requests_and_a_failed_harbor(tmp_path, monkeypatch, capsys, requests, code):
    def run(cmd, env, **kwargs):
        for _ in range(requests):
            body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
            url = env["OPENAI_BASE_URL"] + "/chat/completions"
            urllib.request.urlopen(urllib.request.Request(url, body), timeout=10).read()
        return subprocess.CompletedProcess(cmd, code)

    monkeypatch.setattr(capture.subprocess, "run", run)
    script = tmp_path / "turns.json"
    script.write_text("[]")
    args = ["capture", "opencode", "--task", "t", "--script", str(script), "--out", str(tmp_path / "out")]
    assert capture.main([*args, "--host-ip", "127.0.0.1"]) == (0 if requests else 1)
    out = capsys.readouterr().out
    assert "running: harbor run with opencode" in out and f"{requests} requests recorded -> " in out
    assert ("harbor exited with 2" in out) == (code == 2)
    assert ("1 messages, 0 tools" in out) == (requests == 1)

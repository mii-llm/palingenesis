"""The sandbox's program runner (palingenesis.rl.sandbox_worker.run_job): every limit still applies when a fresh
launcher sets it, a program that cannot start is the sandbox's failure (not the policy's), and programs started from
many threads of a process with torch loaded run cleanly (Python code between fork and exec used to crash there)."""

import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from palingenesis.rl.sandbox_worker import run_job  # noqa: E402

LINUX = sys.platform.startswith("linux")


def job(code: str, **fields) -> dict:
    return {"id": 1, "files": {"main.py": code}, "timeout": fields.pop("timeout", 5.0), **fields}


def test_a_program_runs_with_its_files_stdin_and_result_file():
    code = (
        "import os, sys\ndata = sys.stdin.read()\nopen(os.environ['PGS_RESULT'], 'w').write(data.upper())\nprint('ok')"
    )
    r = run_job(job(code, stdin="hello"))
    assert r["status"] == "ok" and r["stdout"] == "ok\n" and r["result"] == "HELLO" and r["exit_code"] == 0


def test_failures_are_the_programs():
    r = run_job(job("raise ValueError('boom')"))
    assert r["status"] == "runtime_error" and "ValueError: boom" in r["stderr"] and r["exit_code"] == 1


def test_cpu_and_wall_time_limits():
    busy = run_job(job("while True: pass", timeout=1.0))
    assert busy["status"] == "timeout" and busy["wall"] < 5
    sleeping = run_job(job("import time\ntime.sleep(30)", timeout=1.0))
    assert sleeping["status"] == "timeout" and sleeping["wall"] < 5


def test_output_limit():
    r = run_job(job("print('x' * 10**6)", max_output=1000))
    assert r["status"] == "output_limit" and len(r["stdout"]) == 1000


@pytest.mark.skipif(not LINUX, reason="RLIMIT_AS is not enforced on macOS")
def test_memory_limit():
    r = run_job(job("x = bytearray(512 * 2**20)", memory_mb=128))
    assert r["status"] == "memory", r


@pytest.mark.skipif(not LINUX, reason="file-descriptor accounting differs off Linux")
def test_open_files_limit():
    r = run_job(job("fs = [open(__file__) for _ in range(200)]"))
    assert r["status"] == "runtime_error" and "Too many open files" in r["stderr"]


def test_the_program_runs_in_its_own_session_and_its_children_die_with_it(tmp_path):
    marker = tmp_path / "child.pid"
    code = (
        "import os, subprocess, sys\n"
        f"child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(marker)!r}, 'w').write(str(child.pid))\n"
        "print(os.getsid(0) == os.getpid())\n"
    )
    r = run_job(job(code))
    assert r["status"] == "ok" and r["stdout"] == "True\n"  # the program leads its own session
    pid = int(marker.read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail("the program's child outlived it")


@pytest.mark.skipif(os.geteuid() == 0, reason="a root caller may switch users")
def test_a_launcher_failure_is_reported_on_its_own_pipe():
    """A failure before the program exists (here: dropping privileges without root) is written on the launcher's
    report pipe, not on the program's stderr, and the launcher exits with its own code."""
    import json
    import subprocess

    from palingenesis.rl.sandbox_worker import _LAUNCH_FAILED, _LAUNCHER, _read_report

    read, write = os.pipe()
    spec = json.dumps({"limits": [], "nproc": 0, "uid": 12345})
    done = subprocess.run(
        [sys.executable, "-I", "-S", "-c", _LAUNCHER, str(write), spec, "true"],
        capture_output=True,
        text=True,
        pass_fds=(write,),
    )
    os.close(write)
    report = _read_report(read)
    os.close(read)
    assert done.returncode == _LAUNCH_FAILED and "PermissionError" in report and done.stderr == ""


def test_a_program_that_cannot_start_is_a_sandbox_error():
    r = run_job(job("print(1)", argv=["/nonexistent/interpreter", "main.py"]))
    assert r["status"] == "sandbox_error" and "cannot start the program" in r["stderr"]
    assert "FileNotFoundError" in r["stderr"]


def test_a_program_cannot_pass_its_failure_off_as_the_sandboxs():
    """A program that prints what a launcher failure looks like and exits with the launcher's code is still scored as
    its own failure: the report pipe was closed when it started, so it cannot write the real report."""
    from palingenesis.rl.sandbox_worker import _LAUNCH_FAILED

    fake = f"import sys\nsys.stderr.write('cannot start the program: FileNotFoundError')\nsys.exit({_LAUNCH_FAILED})"
    r = run_job(job(fake))
    assert r["status"] == "runtime_error" and r["exit_code"] == _LAUNCH_FAILED
    probe = (  # every descriptor a program could hold beyond stdin, stdout and stderr
        "import os\nfor fd in range(3, 64):\n    try:\n        os.write(fd, b'x')\n        print(fd)\n"
        "    except OSError:\n        pass"
    )
    r = run_job(job(probe))
    assert r["status"] == "ok" and r["stdout"] == ""  # no inherited descriptor to write to at all
    assert run_job(job("import sys\nsys.exit(126)"))["status"] == "runtime_error"  # the code alone proves nothing


def test_many_threads_of_a_torch_process_start_programs_cleanly():
    """The conditions of the crash: torch loaded, threads busy in it, programs started from a thread pool."""
    torch = pytest.importorskip("torch")
    stop = threading.Event()

    def busy():
        a = torch.randn(256, 256)
        while not stop.is_set():
            a = (a @ a).tanh()

    workers = [threading.Thread(target=busy, daemon=True) for _ in range(4)]
    for w in workers:
        w.start()
    try:
        code = "a, b = map(int, input().split())\nprint(a + b)"
        jobs = [job(code, stdin=f"{i} {i}\n", timeout=10.0) for i in range(96)]
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(run_job, jobs))
    finally:
        stop.set()
        for w in workers:
            w.join()
    statuses = [r["status"] for r in results]
    assert statuses == ["ok"] * len(jobs), [r["stderr"][-300:] for r in results if r["status"] != "ok"][:3]
    assert [r["stdout"] for r in results] == [f"{2 * i}\n" for i in range(len(jobs))]

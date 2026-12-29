"""Multi-GPU background job launcher surviving notebook kernel restarts (`pgs.launch`, `pgs.attach`, `Job`).

Usage:
    job = pgs.launch(pgs.SFT(cfg, data=rows), gpus=4)
    job.tail(20)
    job.history
    job.stop()

    # After a Jupyter kernel restart:
    job = pgs.attach("runs/sft")
    job.status
    job.result

Design (Section 5.7):
  - Refuses functions/objects defined only in the notebook (`__main__` or `<locals>`), naming them.
  - Warns when the current Python kernel holds GPU memory before spawning workers.
  - Materializes the config and any in-memory `data=` / `eval_data=` into the run folder.
  - Starts `torchrun` (when `gpus > 1`) or `sys.executable -m ...` in its own POSIX session
    (`start_new_session=True`), redirecting stdout/stderr to `<output_dir>/train.log` so the
    process survives a kernel restart.
  - Shares the run-folder reader (`open_run`) with `pgs.open()`.
"""

from __future__ import annotations

import copy
import html
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

from palingenesis.errors import PalingenesisError
from palingenesis.sdk.result import Result, open_run

JOB_META_FILE = "job.json"
JOB_LOG_FILE = "train.log"


def _find_notebook_only_objects(recipe: Any) -> list[str]:
    """Return human-readable descriptions of any callables/objects that cannot be imported by a subprocess."""
    bad: list[str] = []

    def _check(obj: Any, where: str) -> None:
        if obj is None or isinstance(obj, (bool, int, float, str, Path)):
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                _check(v, f"{where}.{k}")
            return
        if isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                _check(v, f"{where}[{i}]")
            return
        if callable(obj) or not isinstance(obj, (bytes, bytearray)):
            cls = obj if isinstance(obj, type) else type(obj)
            mod = getattr(obj, "__module__", None) or getattr(cls, "__module__", "")
            qual = getattr(obj, "__qualname__", None) or getattr(cls, "__qualname__", cls.__name__)
            if mod == "__main__" or "<locals>" in str(qual):
                bad.append(f"{where} ({qual} defined in {mod or '<locals>'})")

    for attr in ("plugins", "rewards", "env"):
        val = getattr(recipe, attr, None)
        if val:
            _check(val, attr)
    return bad


def _write_jsonl(rows: Any, path: Path) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # Check for Linux zombie state so finished-but-unreaped children report as not running
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.is_file():
        try:
            fields = stat_path.read_text().rsplit(")", 1)[-1].split()
            if fields and fields[0] == "Z":
                return False
        except OSError:
            pass
    return True


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Start child jobs with a clean environment free of stale torchrun / distributed variables."""
    env = dict(os.environ)
    for key in (
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "GROUP_RANK",
        "ROLE_RANK",
        "MASTER_ADDR",
        "MASTER_PORT",
        "TORCHELASTIC_RUN_ID",
    ):
        env.pop(key, None)
    env.setdefault("PGS_PLAIN", "1")
    if extra:
        env.update({str(k): str(v) for k, v in extra.items()})
    return env


class Job:
    """Handle to a background training job (created by `pgs.launch` or re-attached via `pgs.attach`)."""

    def __init__(self, output_dir: str | Path, *, proc: subprocess.Popen | None = None):
        self.output_dir = Path(output_dir)
        self._proc = proc
        self._meta = self._read_meta()

    def _read_meta(self) -> dict[str, Any]:
        meta_file = self.output_dir / JOB_META_FILE
        if meta_file.is_file():
            try:
                return json.loads(meta_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return {}
        return {}

    @property
    def pid(self) -> int:
        if self._proc is not None:
            return self._proc.pid
        return int(self._meta.get("pid", 0))

    @property
    def pgid(self) -> int:
        return int(self._meta.get("pgid", self.pid))

    @property
    def log_path(self) -> Path:
        return Path(self._meta.get("log_path") or (self.output_dir / JOB_LOG_FILE))

    @property
    def command(self) -> list[str]:
        return list(self._meta.get("command") or [])

    @property
    def running(self) -> bool:
        if self._proc is not None:
            return self._proc.poll() is None
        return _pid_alive(self.pid)

    @property
    def returncode(self) -> int | None:
        if self._proc is not None:
            return self._proc.poll()
        return self._meta.get("returncode")

    @property
    def status(self) -> str:
        if self.running:
            return "running"
        rc = self.returncode
        if rc is not None:
            return "finished" if rc == 0 else f"failed (exit {rc})"
        # Detached after kernel restart: inspect log tail for end line
        lines = self.tail(30)
        for line in reversed(lines):
            if "end: finished" in line:
                return "finished"
            if "end: stopped" in line:
                return "stopped"
            if "end: failed" in line:
                return "failed"
        return "exited"

    @property
    def history(self) -> list[dict[str, Any]]:
        return open_run(self.output_dir).history if self.output_dir.is_dir() else []

    @property
    def result(self) -> Result:
        return open_run(self.output_dir)

    def tail(self, n: int = 20) -> list[str]:
        """Return the last `n` lines of the job's log file."""
        path = self.log_path
        if not path.is_file():
            return []
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-n:] if n > 0 else lines

    def stop(self, timeout: float = 30.0) -> None:
        """Send SIGTERM to the job's process group and wait up to `timeout` seconds before SIGKILL."""
        if not self.running:
            return
        pgid = self.pgid
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except PermissionError:
            if self._proc is not None:
                self._proc.terminate()
        deadline = time.monotonic() + max(0.0, timeout)
        while self.running and time.monotonic() < deadline:
            time.sleep(0.05)
        if self.running:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if self._proc is not None:
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass

    def wait(self, timeout: float | None = None) -> int | None:
        """Wait for the job to exit and return its exit code (or None if detached)."""
        if self._proc is not None:
            return self._proc.wait(timeout=timeout)
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.running:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"Job in {self.output_dir} did not finish within {timeout}s")
            time.sleep(0.1)
        return self.returncode

    def __repr__(self) -> str:
        return f"Job(output_dir={str(self.output_dir)!r}, pid={self.pid}, status={self.status!r})"

    def _repr_html_(self) -> str:
        res = open_run(self.output_dir) if self.output_dir.is_dir() else None
        step = res.global_step if res is not None else 0
        return (
            f"<div><strong>Job</strong> (<code>{html.escape(self.status)}</code>, "
            f"pid={self.pid}, step={step}, dir=<code>{html.escape(str(self.output_dir))}</code>)</div>"
        )


def launch(
    recipe: Any,
    *,
    gpus: int = 1,
    output_dir: str | Path | None = None,
    env: dict[str, str] | None = None,
    command: list[str] | None = None,
) -> Job:
    """Launch a recipe as an independent background job that survives notebook kernel restarts.

    Writes the resolved config and any in-memory `data=` / `eval_data=` into `output_dir`, then
    starts `torchrun` (when `gpus > 1`) or `python -m palingenesis.<trainer>` in its own session.
    """
    if gpus < 1:
        raise PalingenesisError(f"launch(gpus=...): gpus must be >= 1, got {gpus!r}")

    bad = _find_notebook_only_objects(recipe)
    if bad:
        raise PalingenesisError(
            "pgs.launch() cannot serialize objects defined in the notebook/local scope: " + ", ".join(bad),
            hint="Move custom functions/classes into a .py file and reference them as 'path/to/file.py:name' or 'module:name'.",
        )

    # Warn if this kernel currently holds GPU allocations (could cause OOM in child workers)
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_available() and torch_mod.cuda.is_initialized():
                alloc_mb = torch_mod.cuda.memory_allocated() / (1024 * 1024)
                if alloc_mb > 1.0:
                    warnings.warn(
                        f"pgs.launch(): current kernel holds {alloc_mb:.0f} MiB of GPU memory; "
                        "free it before launching multi-GPU workers to avoid OOM.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        except Exception:
            pass

    cfg = copy.deepcopy(recipe.config)
    out = Path(output_dir or getattr(cfg.train, "output_dir", "./output"))
    out.mkdir(parents=True, exist_ok=True)
    if hasattr(cfg, "train") and hasattr(cfg.train, "output_dir"):
        cfg.train.output_dir = str(out)

    # Materialize in-memory data / eval_data into the run directory
    data = getattr(recipe, "data", None)
    if data is not None:
        data_file = out / "launch_data.jsonl"
        _write_jsonl(data, data_file)
        cfg.data.dataset = str(data_file)
    eval_data = getattr(recipe, "eval_data", None)
    if eval_data is not None:
        eval_file = out / "launch_eval.jsonl"
        _write_jsonl(eval_data, eval_file)
        if hasattr(cfg.data, "eval_dataset"):
            cfg.data.eval_dataset = str(eval_file)

    cfg_path = out / "launch_config.yaml"
    cfg_path.write_text(cfg.to_yaml(), encoding="utf-8")

    recipe_name = type(recipe).__name__
    if command is None:
        module = {
            "SFT": "palingenesis.train",
            "DPO": "palingenesis.train",
            "KD": "palingenesis.train",
            "RL": "palingenesis.rl.trainer",
            "OPD": "palingenesis.opd.trainer",
        }.get(recipe_name)
        if module is None:
            raise PalingenesisError(f"pgs.launch() does not support recipe type {recipe_name!r}.")
        if gpus > 1:
            torchrun = shutil.which("torchrun") or str(Path(sys.executable).parent / "torchrun")
            cmd = [torchrun, f"--nproc_per_node={gpus}", "-m", module, "--config", str(cfg_path)]
        else:
            cmd = [sys.executable, "-m", module, "--config", str(cfg_path)]
    else:
        cmd = list(command)

    log_path = out / JOB_LOG_FILE
    log_fh = log_path.open("a", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            env=_clean_env(env),
            start_new_session=True,
        )
    finally:
        log_fh.close()

    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        pgid = proc.pid

    meta = {
        "pid": proc.pid,
        "pgid": pgid,
        "recipe": recipe_name,
        "gpus": gpus,
        "command": cmd,
        "config_path": str(cfg_path),
        "log_path": str(log_path),
        "started_at": time.time(),
    }
    (out / JOB_META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return Job(out, proc=proc)


def attach(output_dir: str | Path) -> Job:
    """Re-attach to an existing job folder (e.g. after a Jupyter kernel restart)."""
    out = Path(output_dir)
    if not out.exists():
        raise FileNotFoundError(f"Job directory not found: {out}")
    if not out.is_dir():
        raise NotADirectoryError(f"Job path is not a directory: {out}")
    return Job(out)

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
  - Refuses functions/objects defined only in the notebook (`__main__` or `<locals>`), AND refuses
    live Python `plugins` / `rewards` / `env` / `tokenizer` instances that cannot be faithfully
    represented in `launch_config.yaml` (never silently dropping user arguments).
  - Warns when the current Python kernel holds GPU memory before spawning workers.
  - Materializes the config and any in-memory `data=` / `eval_data=` into the run folder.
  - Starts `torchrun` (when `gpus > 1`) or `sys.executable -m ...` in its own POSIX session
    (`start_new_session=True`), redirecting stdout/stderr to `<output_dir>/train.log` so the
    process survives a kernel restart.
  - O(tail) reverse-seek log reading (`Job.tail`) and mtime/size-cached run reading (`open_run`).
"""

from __future__ import annotations

import copy
import html
import inspect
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
_TAIL_CHUNK_BYTES = 65536


def _describe_obj(obj: Any) -> str:
    cls = obj if isinstance(obj, type) else type(obj)
    mod = getattr(obj, "__module__", None) or getattr(cls, "__module__", "")
    qual = getattr(obj, "__qualname__", None) or getattr(cls, "__qualname__", cls.__name__)
    return f"{qual} (defined in {mod or '<locals>'})"


def _is_notebook_or_local(obj: Any) -> bool:
    cls = obj if isinstance(obj, type) else type(obj)
    mod = getattr(obj, "__module__", None) or getattr(cls, "__module__", "")
    qual = getattr(obj, "__qualname__", None) or getattr(cls, "__qualname__", cls.__name__)
    return mod == "__main__" or "<locals>" in str(qual)


def _prepare_launch_extras(recipe: Any, cfg: Any) -> None:
    """Validate and serialize Python-only recipe extras so nothing is silently dropped in the subprocess."""
    notebook_bad: list[str] = []
    unserializable: list[str] = []

    # 1. Plugins: string specs and importable plugin *classes* can be serialized into cfg.plugins.custom;
    #    notebook/local objects and live instances (which may hold custom __init__ state) are refused loudly.
    plugins = getattr(recipe, "plugins", None)
    if plugins:
        serialized_specs: list[str] = []
        for i, p in enumerate(plugins):
            if isinstance(p, str):
                serialized_specs.append(p)
            elif _is_notebook_or_local(p):
                notebook_bad.append(f"plugins[{i}] ({_describe_obj(p)})")
            elif isinstance(p, type):
                serialized_specs.append(f"{p.__module__}:{p.__qualname__}")
            else:
                unserializable.append(
                    f"plugins[{i}] ({_describe_obj(p)} instance — pass a 'module:Class' string in "
                    "config.plugins.custom or pass the uninstantiated class)"
                )
        if serialized_specs and hasattr(cfg, "plugins") and hasattr(cfg.plugins, "custom"):
            cfg.plugins.custom = [*list(cfg.plugins.custom), *serialized_specs]

    # 2. Rewards (RL): top-level importable functions/callables serialize into cfg.rewards as
    #    'module:qualname'; notebook/local closures and stateful instances are refused loudly.
    rewards = getattr(recipe, "rewards", None)
    if rewards:
        from palingenesis.rl.config import RewardConfig

        items = list(rewards.items()) if isinstance(rewards, dict) else [(f"reward_{i}", v) for i, v in enumerate(rewards)]
        for name_key, val in items:
            where = f"rewards.{name_key}" if isinstance(rewards, dict) else f"rewards[{name_key}]"
            weight = 1.0
            fn_obj = val
            if isinstance(val, tuple) and len(val) == 2 and isinstance(val[1], (int, float)):
                fn_obj, weight = val[0], float(val[1])
            if isinstance(fn_obj, str):
                cfg.rewards[str(name_key)] = RewardConfig(fn=fn_obj, weight=weight)
            elif isinstance(fn_obj, (bool, int, float, Path)):
                continue
            elif _is_notebook_or_local(fn_obj):
                notebook_bad.append(f"{where} ({_describe_obj(fn_obj)})")
            elif inspect.isfunction(fn_obj) or isinstance(fn_obj, type):
                rname = str(name_key) if isinstance(rewards, dict) else getattr(fn_obj, "__name__", str(name_key))
                cfg.rewards[rname] = RewardConfig(fn=f"{fn_obj.__module__}:{fn_obj.__qualname__}", weight=weight)
            else:
                unserializable.append(
                    f"{where} ({_describe_obj(fn_obj)} instance — configure it via config.rewards with 'module:fn' instead)"
                )

    # 3. Env (RL): top-level importable env classes/functions serialize into cfg.env.type
    env_obj = getattr(recipe, "env", None)
    if env_obj is not None:
        if isinstance(env_obj, str):
            cfg.env.type = env_obj
        elif _is_notebook_or_local(env_obj):
            notebook_bad.append(f"env ({_describe_obj(env_obj)})")
        elif inspect.isfunction(env_obj) or isinstance(env_obj, type):
            cfg.env.type = f"{env_obj.__module__}:{env_obj.__qualname__}"
        else:
            unserializable.append(
                f"env ({_describe_obj(env_obj)} instance — configure it via config.env.type with 'module:EnvClass' instead)"
            )

    # 4. In-memory tokenizer override (SFT/DPO/KD)
    tok = getattr(recipe, "tokenizer", None)
    if tok is not None:
        unserializable.append(
            "tokenizer (in-memory tokenizer object — save it to disk or reference it via config.model.name_or_path)"
        )

    if notebook_bad:
        raise PalingenesisError(
            "pgs.launch() cannot serialize objects defined in the notebook/local scope: " + ", ".join(notebook_bad),
            hint="Move custom functions/classes into a .py file and reference them as 'path/to/file.py:name' or 'module:name'.",
        )
    if unserializable:
        raise PalingenesisError(
            "pgs.launch() cannot faithfully serialize live Python objects across subprocesses: "
            + "; ".join(unserializable),
            hint="Move these into the config file (plugins.custom / rewards / env.type) or run in-process with .fit() / .start().",
        )


def _write_jsonl(rows: Any, path: Path) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _tail_lines(path: Path, n: int) -> list[str]:
    """Read the last `n` lines of `path` in O(tail bytes) time and memory via reverse chunked seeks."""
    if not path.is_file():
        return []
    if n <= 0:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    with path.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        file_size = fh.tell()
        if file_size == 0:
            return []
        buf = bytearray()
        pos = file_size
        newlines = 0
        # Need n + 1 newlines to be sure we have the complete first line of the last n lines
        while pos > 0 and newlines <= n:
            step = min(_TAIL_CHUNK_BYTES, pos)
            pos -= step
            fh.seek(pos)
            chunk = fh.read(step)
            newlines += chunk.count(b"\n")
            buf[0:0] = chunk
    lines = buf.decode("utf-8", errors="replace").splitlines()
    return lines[-n:]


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
        self._cached_sig: tuple[int, int] | None = None
        self._cached_result: Result | None = None

    def _read_meta(self) -> dict[str, Any]:
        meta_file = self.output_dir / JOB_META_FILE
        if meta_file.is_file():
            try:
                return json.loads(meta_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return {}
        return {}

    def _load_result(self) -> Result:
        metrics_file = self.output_dir / "metrics.jsonl"
        try:
            st = metrics_file.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            sig = (-1, -1)
        if self._cached_result is not None and self._cached_sig == sig:
            return self._cached_result
        res = open_run(self.output_dir)
        self._cached_sig = sig
        self._cached_result = res
        return res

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
        # Detached after kernel restart: inspect log tail for palingenesis end lines
        for line in reversed(self.tail(30)):
            for state in ("finished", "stopped", "failed", "interrupted", "terminated"):
                if f"end: {state}" in line:
                    return state
        return "exited"

    @property
    def history(self) -> list[dict[str, Any]]:
        return self._load_result().history if self.output_dir.is_dir() else []

    @property
    def result(self) -> Result:
        return self._load_result()

    def tail(self, n: int = 20) -> list[str]:
        """Return the last `n` lines of the job's log file in O(tail bytes)."""
        return _tail_lines(self.log_path, n)

    def follow(self, *, poll_s: float = 0.25, tail: int = 20, stream: Any = None) -> None:
        """Stream live log lines until the job exits or `KeyboardInterrupt` (never stops the detached job)."""
        out = stream if stream is not None else sys.stdout
        path = self.log_path
        pos = 0
        if path.is_file():
            if tail > 0:
                for line in _tail_lines(path, tail):
                    out.write(line + "\n")
                out.flush()
            pos = path.stat().st_size
        try:
            while True:
                if path.is_file():
                    size = path.stat().st_size
                    if size > pos:
                        with path.open("rb") as fh:
                            fh.seek(pos)
                            chunk = fh.read(size - pos)
                        pos = size
                        out.write(chunk.decode("utf-8", errors="replace"))
                        out.flush()
                if not self.running:
                    # Final drain in case trailing lines flushed just as the process exited
                    if path.is_file() and path.stat().st_size > pos:
                        with path.open("rb") as fh:
                            fh.seek(pos)
                            out.write(fh.read().decode("utf-8", errors="replace"))
                        out.flush()
                    break
                time.sleep(poll_s)
        except KeyboardInterrupt:
            pass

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
        res = self._load_result() if self.output_dir.is_dir() else None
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

    cfg = copy.deepcopy(recipe.config)
    _prepare_launch_extras(recipe, cfg)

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
    _write_json_atomic(out / JOB_META_FILE, meta)
    return Job(out, proc=proc)


def attach(output_dir: str | Path) -> Job:
    """Re-attach to an existing job folder (e.g. after a Jupyter kernel restart)."""
    out = Path(output_dir)
    if not out.exists():
        raise FileNotFoundError(f"Job directory not found: {out}")
    if not out.is_dir():
        raise NotADirectoryError(f"Job path is not a directory: {out}")
    return Job(out)

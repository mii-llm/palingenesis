"""Harbor task environments: one directory per task, run in local Docker containers, rewarded by the task's tests.

A task directory follows the Harbor task format (harborframework.com, "Tasks"; read by harbor_spec):

    task.toml            [task] name, [environment] image / resources / network / env / healthcheck / workdir,
                         [agent] timeout / user / network, [verifier] timeout / env / user / network / environment_mode
                         / [verifier.environment] / [[verifier.collect]], [solution] env, artifacts, [[steps]]
    instruction.md       what the agent is asked to do (the prompt; leading canary comments are removed)
    environment/         Docker build context (Dockerfile, or docker-compose.yaml with sidecar services), or files
                         uploaded into the working directory of a prebuilt [environment] docker_image
    tests/test.sh        the verifier: writes /logs/verifier/reward.txt (a number) or reward.json ({"name": value});
                         tests/Dockerfile (or docker-compose.yaml) builds a dedicated verifier image with the tests inside
    solution/solve.sh    optional oracle solution (check_task: the oracle must pass, doing nothing must not)
    steps/<name>/        multi-step tasks: instruction.md, tests/, solution/, workdir/ (+ setup.sh) per step

palingenesis runs tasks itself (no Harbor dependency), with Harbor's semantics for tasks written for Harbor and the
library's historical semantics for its own earlier format (harbor_spec.TaskSpec.semantics):

- Harbor tasks (a schema_version, or any field only Harbor defines): network per Harbor (baseline "public" unless
  [environment] network_mode says otherwise, [agent] / [verifier] phase overrides, allowlists enforced by an
  egress-control sidecar, harbor_egress), the agent and the verifier as their configured users, the verifier in the
  agent's container ("shared", the default) or in a separate container whose image follows Harbor's precedence, with
  the declared artifacts copied in (sanitised: setuid bits cleared, special files and escaping links dropped), ${VAR}
  templates resolved from the host, healthchecks with Docker's semantics, [[steps]] as one agent session per step in
  one container (the harbor_steps scenario; or one conversation, step_sessions="one_trajectory"), MCP servers bridged
  as tools from inside the sandbox's network (harbor_mcp), skills listed in the instruction.
- palingenesis tasks (no schema version, only shared fields): no network unless allow_internet, the working directory
  /workdir (or [environment] workdir), environment/workdir/ copied into it and environment/setup.sh run once, the
  tests in a clean container from the same image holding only a copy of the working directory.

Both read [verifier] capture (a command run as root in the agent's container right before the tests, whose stdout
reaches them as /logs/agent/capture.json) and give the tests the agent's final message as /logs/agent/final_message.md
when the trainer passes the conversation. Images are built once per build-context hash and cached; each episode gets
fresh containers with the task's CPU / memory limits. The agent is the policy being trained, through the ordinary
environment protocol:

    env:
      type: palingenesis.rl.envs.harbor:HarborEnv
      max_concurrent: 32                  # containers alive at once
      args: {tools: [bash, read_file, write_file, str_replace, submit]}
    data:
      dataset: tasks.jsonl                # rows {"task_dir": ".../task", "messages": [...]} (see harbor_rows)

Tools (native function calling; text protocols work through palingenesis.rl.env text_actions): bash(command,
timeout), read_file(path), write_file(path, content), str_replace(path, old, new) (exact text, must occur once),
submit() (ends the episode, or the current step of a multi-step task); files the tools write belong to the agent's
user. The reward is the verifier's number, or its components (a reward.json dict: every key is logged as env/<key>,
"reward" or the first key is the reward unless the caller maps them).

    pgs harbor check <tasks_dir> [--workers 8]      oracle / nop check of every task (exit 1 if any is invalid)
    pgs harbor rows <tasks_dir> <out.jsonl>          training rows for the env above
    pgs harbor inspect <task_dir>                    how a task is read: semantics, network per phase, users, images
    pgs harbor fetch <source> --out DIR              task directories from Harbor Hub, a registry, a dataset.toml,
                                                     a Git repository or a Hub inventory (harbor_fetch)
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import functools
import hashlib
import io
import json
import logging
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.text import Text

from palingenesis import terminal
from palingenesis._help import Parser
from palingenesis.rl.envs.harbor_spec import (
    ALLOWLIST,
    ARTIFACTS_DIR,
    NO_NETWORK,
    PUBLIC,
    SEPARATE,
    SHARED,
    Artifact,
    EnvConfig,
    NetworkPlan,
    NetworkPolicy,
    StepSpec,
    TaskFormatError,
    TaskSpec,
    aggregate_steps,
    content_restriction,
    ignored_files,
    load_toml,
    min_reward_failure,
    network_plan,
    parse_network_override,
    parse_task,
    resolve_env,
    restriction,
    step_timeout,
    step_user,
    strip_canary,
    verifier_definition,
    verifier_mode,
    warn_once,
)

logger = logging.getLogger(__name__)

IMAGE_PREFIX = "pgs-harbor"
FETCH_RECORD = ".pgs-fetch.json"  # written by `pgs harbor fetch`: the inventory row's image override and provenance


# ------------------------------------------------------------------ task


@dataclass
class RuntimeOptions:
    """How HarborEnv / check_task run tasks (not part of the task format).

    agent_network / verifier_network: replace the task's agent / verifier phase policy (NetworkPolicy, or None for the
    task's own). shared_verifier: "task" (Harbor's shared verifier grades in the agent's container) or "isolated"
    (grade a shared-mode task in a fresh container holding a copy of the working directory and the artifacts, so a
    process the agent left running cannot reach the verifier). allow_gpus: give containers the GPUs a task requests
    (refused by default: a training host's GPUs are not the task's). default_cpus / default_memory_mb: limits for a task
    that sets none (None: no limit, Harbor's behaviour). timeout_cap: the longest an oracle or a verifier may run
    when the task sets no timeout (seconds)."""

    agent_network: NetworkPolicy | None = None
    verifier_network: NetworkPolicy | None = None
    shared_verifier: str = "task"
    allow_gpus: bool = False
    default_cpus: float | None = 1.0
    default_memory_mb: int | None = 2048
    timeout_cap: float = 3600.0


@dataclass
class HarborTask:
    root: Path
    name: str
    instruction: str
    config: dict = field(default_factory=dict)
    spec: TaskSpec | None = None
    options: RuntimeOptions = field(default_factory=RuntimeOptions)
    fetched: dict = field(default_factory=dict)

    @classmethod
    def load(cls, root: str | Path, semantics: str = "auto") -> "HarborTask":
        """Read a task directory. semantics: "auto" (harbor_spec.detect_semantics), "harbor" or "palingenesis". A
        FETCH_RECORD's docker_image replaces [environment] docker_image (an inventory's runnable image)."""
        root = Path(root)
        if not root.exists():
            raise FileNotFoundError(f"Harbor task directory not found: {root}")
        if not root.is_dir():
            raise NotADirectoryError(f"Harbor task path is not a directory: {root}")
        config = load_toml(root)
        fetched = {}
        record = root / FETCH_RECORD
        if record.is_file():
            fetched = json.loads(record.read_text(encoding="utf-8"))
            if fetched.get("docker_image"):
                config.setdefault("environment", {})["docker_image"] = fetched["docker_image"]
        spec = parse_task(config, root, semantics)
        for note in spec.warnings:
            warn_once(f"Harbor task format: {note}")
        if spec.steps:
            instruction = strip_canary((root / "steps" / spec.steps[0].name / "instruction.md").read_text("utf-8"))
        elif (root / "instruction.md").exists():
            instruction = (root / "instruction.md").read_text(encoding="utf-8")
            instruction = strip_canary(instruction) if spec.harbor else instruction
        else:
            instruction = config.get("task", {}).get("description", "")
        name = config.get("task", {}).get("name") or root.name
        return cls(root, name, instruction.strip(), config, spec, RuntimeOptions(), fetched)

    # sections with defaults
    @property
    def environment(self) -> dict:
        return self.config.get("environment", {})

    @property
    def verifier(self) -> dict:
        return self.config.get("verifier", {})

    @property
    def harbor(self) -> bool:
        return self.spec is not None and self.spec.harbor

    @property
    def workdir(self) -> str | None:
        """[environment] workdir: the task's working directory, when it is not the default (/workdir for
        palingenesis tasks, the image's WORKDIR for Harbor tasks)."""
        return self.environment.get("workdir")

    @property
    def agent_timeout(self) -> float | None:
        """[agent] timeout_sec: None means no limit for a Harbor task, 900 s for a palingenesis task."""
        value = self.config.get("agent", {}).get("timeout_sec")
        if value is None:
            return None if self.harbor else 900.0
        return float(value)

    def training_restriction(self) -> str | None:
        """Why this task is not for training (None: nothing says so): its fetch record (the reason `pgs harbor fetch
        --for eval` kept it, the row's training_admissible / usage), else its own files (task.toml [metadata], a
        benchmark canary in any file). A record's training_admissible = true admits it (its publisher decided)."""
        if self.fetched.get("restricted"):
            return str(self.fetched["restricted"])
        return restriction(self.fetched) or _content_restriction(str(self.root.resolve()), self.fetched.get(
            "training_admissible") is True)  # fmt: skip

    def step_instruction(self, index: int) -> str:
        step = self.spec.steps[index]
        return strip_canary((self.root / "steps" / step.name / "instruction.md").read_text("utf-8")).strip()

    @property
    def build_context(self) -> Path:
        return self.root / "environment"

    def context_hash(self, directory: Path | None = None) -> str:
        """Hash of a build context (file paths + bytes): tasks sharing an environment share an image."""
        return _dir_hash(directory or self.build_context)

    def image(self) -> str:
        explicit = self.environment.get("docker_image")
        return explicit or f"{IMAGE_PREFIX}:{self.context_hash()}"


def _dir_hash(ctx: Path) -> str:
    h = hashlib.sha256()
    if not ctx.exists():
        return "noctx"
    for p in sorted(ctx.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(ctx)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


SYSTEM = (
    "You work in a Linux container through tools; the working directory is /workdir and there is no internet. "
    "Inspect before you change things, check your result, then call submit and tell the user briefly what you did."
)


def system_prompt(task: HarborTask, agent_network: NetworkPolicy | None = None) -> str:
    """The default system prompt of a task's rows: SYSTEM for palingenesis tasks; for a Harbor task, what holds for
    it (its declared working directory, its agent-phase network)."""
    if not task.harbor:
        return SYSTEM
    facts = []
    if task.workdir:
        facts.append(f"the working directory is {task.workdir}")
    policy = network_plan(task.spec, task.spec.steps[0] if task.spec.steps else None, agent_network).agent_phase
    if policy.mode == NO_NETWORK:
        facts.append("there is no internet")
    elif policy.mode == ALLOWLIST:
        facts.append("network access is limited to " + (", ".join(policy.hosts) or "nothing"))
    end = "call submit and tell the user briefly what you did."
    return (
        "You work in a Linux container through tools" + "".join(f"; {f}" for f in facts) + ". "
        f"Inspect before you change things, check your result, then {end}"
    )


_FRONT_MATTER = re.compile(r"^---\n(.*?)\n---", re.DOTALL)
SKILLS_LEAD = (
    "\n\nSkills (folders of instructions and files for particular kinds of work; read a skill's SKILL.md before you "
    "use it):"
)


def skill_front_matter(text: str) -> dict[str, str] | None:
    """name and description of a SKILL.md's YAML front matter (None without both), as terminus-2 reads them."""
    import yaml

    m = _FRONT_MATTER.match(text)
    if not m:
        return None
    try:
        data = yaml.safe_load(m.group(1))
    except yaml.YAMLError:
        return None
    if not isinstance(data, dict) or "name" not in data or "description" not in data:
        return None
    return {"name": str(data["name"]), "description": str(data["description"])}


def skills_block(entries: list[tuple[str, str, str]]) -> str:
    """terminus-2's <available_skills> block (harbor: src/harbor/agents/terminus_2/terminus_2.py,
    _build_skills_section): name, description and the SKILL.md location of each skill."""
    from xml.etree.ElementTree import Element, SubElement, indent, tostring

    if not entries:
        return ""
    root = Element("available_skills")
    for name, description, location in entries:
        skill = SubElement(root, "skill")
        SubElement(skill, "name").text = name
        SubElement(skill, "description").text = description
        SubElement(skill, "location").text = location
    indent(root, space="  ")
    return "\n" + tostring(root, encoding="unicode")


def task_dirs(tasks_dir: str | Path) -> list[Path]:
    """One task directory, or the task directories directly under a folder."""
    root = Path(tasks_dir)
    if (root / "task.toml").exists() or (root / "instruction.md").exists():
        return [root]
    return sorted(d for d in root.iterdir() if (d / "instruction.md").exists() or (d / "task.toml").exists())


@functools.lru_cache(maxsize=65536)
def _content_restriction(root: str, admitted: bool) -> str | None:
    return content_restriction(Path(root), {"training_admissible": True} if admitted else {})


def harbor_rows(
    tasks_dir: str | Path,
    system: str | None = SYSTEM,
    semantics: str = "auto",
    agent_network: str | None = None,
    include_restricted: bool = False,
) -> list[dict]:
    """Training rows for a directory of task directories: {"task_dir", "messages": [system, instruction as the user
    turn]}; system=None leaves the system prompt out. The default SYSTEM is replaced per task by system_prompt (it
    states only what holds for the task); another string is used as it is. A multi-step task's user turn is its first
    step's instruction (the next ones arrive when the agent submits a step). Tasks that are not for training
    (HarborTask.training_restriction: kept by `pgs harbor fetch --for eval`, a benchmark canary, eval_only metadata)
    are left out with a warning; include_restricted keeps them, for evaluation."""
    rows = []
    override = parse_network_override(agent_network)
    left_out: dict[str, int] = {}
    for d in task_dirs(tasks_dir):
        t = HarborTask.load(d, semantics)
        why = None if include_restricted else t.training_restriction()
        if why:
            left_out[why] = left_out.get(why, 0) + 1
            continue
        text = system_prompt(t, override) if system == SYSTEM else system
        head = [{"role": "system", "content": text}] if text else []
        rows.append({"task_dir": str(d), "messages": head + [{"role": "user", "content": t.instruction}]})
    if left_out:
        logger.warning("%d Harbor task(s) left out as not for training (%s); to evaluate on them: `pgs harbor rows "
                       "--for eval` and HarborEnv(allow_restricted=True)", sum(left_out.values()),
                       ", ".join(f"{k}: {v}" for k, v in sorted(left_out.items())))  # fmt: skip
    return rows

# ------------------------------------------------------------------ docker


def _docker(
    *args: str, input: bytes | None = None, timeout: float | None = None, check: bool = True, limit: int | None = None
) -> subprocess.CompletedProcess:
    """limit: keep at most about this many bytes of each stream (see _run_capped); None buffers everything."""
    if limit is None:
        return subprocess.run(["docker", *args], input=input, capture_output=True, timeout=timeout, check=check)
    return _run_capped(["docker", *args], input, timeout, check, limit)


def _drain(stream, limit: int, out: list) -> None:
    """Read a pipe to the end keeping its first and last limit // 2 bytes; out = [head, tail, bytes dropped]."""
    half = max(limit // 2, 1)
    head, tail, dropped = bytearray(), bytearray(), 0
    for chunk in iter(lambda: stream.read(65536), b""):
        if len(head) < half:
            take = half - len(head)
            head += chunk[:take]
            chunk = chunk[take:]
        tail += chunk
        if len(tail) > 2 * half:
            dropped += len(tail) - half
            del tail[:-half]
    if len(tail) > half:
        dropped += len(tail) - half
        del tail[:-half]
    out[:] = [bytes(head), bytes(tail), dropped]


def _run_capped(
    cmd: list[str], input: bytes | None, timeout: float | None, check: bool, limit: int
) -> subprocess.CompletedProcess:
    """subprocess.run(capture_output=True) with bounded memory. A command the agent runs can print without end for the
    whole tool timeout (`yes`, a print loop under a test that never finishes); subprocess.run buffers all of it before
    the output is cut, and 128 such episodes at once took the trainer to 89 GB of host RAM and the kernel OOM killer.
    Here each stream keeps its head and tail (limit // 2 bytes each) while it is read, with the dropped byte count
    marked in the middle; the timeout and check behave as in subprocess.run."""
    p = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    res: list[list] = [[], []]
    readers = [
        threading.Thread(target=_drain, args=(s, limit, r), daemon=True) for s, r in zip((p.stdout, p.stderr), res)
    ]
    for t in readers:
        t.start()
    if input is not None:

        def feed() -> None:
            try:
                p.stdin.write(input)
                p.stdin.close()
            except (BrokenPipeError, OSError):
                pass

        threading.Thread(target=feed, daemon=True).start()
    try:
        p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        for t in readers:
            t.join(5)
        raise
    for t in readers:
        t.join()

    def joined(r: list) -> bytes:
        head, tail, dropped = r or (b"", b"", 0)
        return head + (f"\n... [{dropped} bytes cut] ...\n".encode() if dropped else b"") + tail

    out, err = joined(res[0]), joined(res[1])
    if check and p.returncode:
        raise subprocess.CalledProcessError(p.returncode, cmd, out, err)
    done = subprocess.CompletedProcess(cmd, p.returncode, out, err)
    done.stdout_parts = tuple(res[0]) or (b"", b"", 0)  # (head, tail, bytes dropped) of stdout
    return done


def _pipe_capped(src: list[str], dst: list[str], limit: int, timeout: float | None, what: str = "the stream") -> int:
    """`src | dst` through a 64 KiB buffer, counting the bytes: a working directory goes from one container to another
    without being held in memory (buffered, a tar of up to GET_DIR_LIMIT was held 3 times per verifying episode).
    Returns the bytes copied; raises RuntimeError above limit bytes (dst is killed mid-stream and must not be used),
    subprocess.TimeoutExpired after timeout seconds and CalledProcessError when either command fails."""
    a = subprocess.Popen(src, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    b = subprocess.Popen(dst, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    errs: list[list] = [[], []]
    readers = [threading.Thread(target=_drain, args=(p.stderr, 8192, r), daemon=True) for p, r in zip((a, b), errs)]
    for t in readers:
        t.start()
    expired = threading.Event()

    def kill() -> None:
        expired.set()
        a.kill()
        b.kill()

    timer = threading.Timer(timeout, kill) if timeout is not None else None
    if timer:
        timer.start()
    total, over, broken = 0, False, False
    try:
        for chunk in iter(lambda: a.stdout.read(65536), b""):
            total += len(chunk)
            if total > limit:
                over = True
                break
            b.stdin.write(chunk)
    except (BrokenPipeError, OSError):  # dst exited early: its exit code says why; src must not block on a full pipe
        broken = True
        a.kill()
    finally:
        if timer:
            timer.cancel()
        if over:
            b.kill()  # before its stdin closes: a cut tar is never extracted to the end
            a.kill()
        try:
            b.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        a.wait()
        b.wait()
        a.stdout.close()
        for t in readers:
            t.join(5)
    if expired.is_set():
        raise subprocess.TimeoutExpired(src, timeout)
    if over:
        raise RuntimeError(f"{what} is over {limit >> 20} MiB")
    order = ((b, dst, errs[1]), (a, src, errs[0])) if broken else ((a, src, errs[0]), (b, dst, errs[1]))
    for p, cmd, r in order:  # the first failure is the cause (dst fails on the empty stream of a failed src)
        if p.returncode:
            raise subprocess.CalledProcessError(p.returncode, cmd, b"", r[0] + r[1] if r else b"")
    return total


# Episode containers carry the owning process in a label, so containers a dead run left behind (killed by a signal,
# OOM, a timed-out `docker rm`) are removed by the next run on the host instead of piling up: 513 leaked
# `sleep infinity` containers were found after a week of runs and evals.
_LABEL = "palingenesis.harbor.owner"
_HOST = os.uname().nodename
_live: set[str] = set()
CAPTURE_LIMIT = 16 << 20  # [verifier] capture stdout kept (bytes)
EXEC_LIMIT = 4 << 20  # tool command output read per stream (bytes), whatever the runtime's max_output: harness
# profiles allow 8M characters (32 MB at 4 bytes each), and 128 episodes holding such buffers at once grow the
# trainer's heap for good (glibc keeps what it allocated)
FILE_LIMIT_KB = 2 << 20  # largest file a command may write (ulimit -f, KiB): an agent's `yes > out` under a 300 s tool
# timeout wrote tens of GB per container, and 128 containers filled the host disk mid-run
_TOOL_CALL = threading.local()  # .deadline: time.monotonic() by which this thread's tool call must end (HarborEnv)
EXEC_TAG = "PGS_EXEC"  # environment variable naming one tool command (see DockerRuntime._kill_tagged)
GET_DIR_LIMIT = 2 << 30  # working directory tar stream copied to the verifier container (bytes; verify streams it)
_live_lock = threading.Lock()
_swept = False


def _remove(names: list[str], timeout: float = 60) -> bool:
    if not names:
        return True
    try:
        r = _docker("rm", "-f", *names, check=False, timeout=timeout)
        return r.returncode == 0 or b"No such container" in r.stderr
    except (subprocess.TimeoutExpired, OSError):
        return False


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _owner_label() -> str:
    return f"{_HOST}:{os.getpid()}"


def sweep_orphans() -> int:
    """Remove episode containers (and the Compose networks of episodes) whose owning process on this host has exited;
    returns how many containers."""
    try:
        r = _docker(
            "ps",
            "-a",
            "--filter",
            f"label={_LABEL}",
            "--format",
            f'{{{{.Names}}}} {{{{.Label "{_LABEL}"}}}}',
            check=False,
            timeout=60,
        )
    except (subprocess.TimeoutExpired, OSError):
        return 0
    dead = []
    for line in r.stdout.decode(errors="replace").splitlines():
        name, _, owner = line.strip().partition(" ")
        host, _, pid = owner.rpartition(":")
        if host == _HOST and pid.isdigit() and not _pid_alive(int(pid)):
            dead.append(name)
    for i in range(0, len(dead), 100):
        _remove(dead[i : i + 100], timeout=300)
    if dead:
        logger.warning("removed %d Harbor containers left behind by exited runs", len(dead))
    try:
        r = _docker(
            "network",
            "ls",
            "--filter",
            f"label={_LABEL}",
            "--format",
            f'{{{{.Name}}}} {{{{.Label "{_LABEL}"}}}}',
            check=False,
            timeout=60,
        )
        for line in r.stdout.decode(errors="replace").splitlines():
            name, _, owner = line.strip().partition(" ")
            host, _, pid = owner.rpartition(":")
            if host == _HOST and pid.isdigit() and not _pid_alive(int(pid)):
                _docker("network", "rm", name, check=False, timeout=60)
    except (subprocess.TimeoutExpired, OSError):
        pass
    return len(dead)


def _sweep_once() -> None:
    global _swept
    with _live_lock:
        if _swept:
            return
        _swept = True
    sweep_orphans()


_live_projects: dict[str, list[str]] = {}  # Compose projects of live episodes: name -> `docker compose` arguments


@atexit.register
def _remove_live() -> None:
    with _live_lock:
        names = sorted(_live)
        _live.clear()
        projects = dict(_live_projects)
        _live_projects.clear()
    for args in projects.values():
        _compose(*args, "down", "-v", "--remove-orphans", "-t", "2", timeout=300, check=False)
    for i in range(0, len(names), 100):
        _remove(names[i : i + 100], timeout=300)


created_images: set[str] = set()  # images this process pulled or built (pgs harbor check --cleanup-images)


def ensure_image(image: str | None, build_dir: Path | None, timeout: float | None = None, what: str = "") -> str:
    """A prebuilt image (pulled when missing), or the image of a build context (built once, tagged with the hash of the
    context's files so tasks that share an environment share the image); returns its tag."""
    tag = image or f"{IMAGE_PREFIX}:{_dir_hash(build_dir)}"
    if _docker("image", "inspect", tag, check=False).returncode == 0:
        return tag
    if image:
        r = _docker("pull", tag, timeout=timeout or 1800, check=False)
        if r.returncode != 0:
            raise RuntimeError(f"docker pull {tag} failed for {what}: {r.stderr.decode(errors='replace')[-600:]}")
        created_images.add(tag)
        return tag
    if build_dir is None or not (build_dir / "Dockerfile").is_file():
        raise TaskFormatError(f"{what}: no Dockerfile in {build_dir} and no docker_image to use instead")
    r = _docker("build", "-q", "-t", tag, str(build_dir), timeout=timeout or 600, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"docker build failed for {what}: {r.stderr.decode(errors='replace')[-800:]}")
    created_images.add(tag)
    return tag


def build_image(task: HarborTask, timeout: float | None = None) -> str:
    """Build (once) the image of a task's environment; returns its tag. An explicit [environment].docker_image is
    pulled instead."""
    explicit = task.environment.get("docker_image")
    return ensure_image(
        explicit,
        None if explicit else task.build_context,
        timeout or (None if explicit else float(task.environment.get("build_timeout_sec", 600))),
        task.name,
    )


def _compose(*args: str, env: dict | None = None, timeout: float | None = None, check: bool = True):
    """`docker compose ...` with an environment for interpolation."""
    return subprocess.run(
        ["docker", "compose", *args],
        capture_output=True,
        timeout=timeout,
        check=check,
        env={**os.environ, **(env or {})},
    )


@dataclass
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False


class VerifierError(RuntimeError):
    """The verifier ran but its reward cannot be used (no reward file, an unparsable or non-finite value, a timeout)."""


def parse_rewards(reward_json: str | None, reward_txt: str | None) -> dict[str, float]:
    """Harbor's reward files: reward.json (preferred) is an object of finite numbers, reward.txt one finite number."""
    if reward_json is not None:
        if not reward_json.strip():
            raise VerifierError("reward.json is empty")
        try:
            data = json.loads(reward_json)
        except ValueError:
            raise VerifierError("reward.json is not valid JSON") from None
        if not isinstance(data, dict):
            raise VerifierError("reward.json must hold an object of named numbers")
        out = {}
        for key, value in data.items():
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise VerifierError(f"reward.json: {key!r} is not a finite number ({value!r})")
            out[str(key)] = float(value)
        return out
    if reward_txt is not None:
        if not reward_txt.strip():
            raise VerifierError("reward.txt is empty")
        try:
            value = float(reward_txt)
        except ValueError:
            raise VerifierError(f"reward.txt is not a number: {reward_txt[:80]!r}") from None
        if not math.isfinite(value):
            raise VerifierError(f"reward.txt is not finite: {value}")
        return {"reward": value}
    raise VerifierError("the verifier wrote no /logs/verifier/reward.txt or reward.json")


FAILED = {"reward": 0.0, "metric/verifier_failed": 1.0}
_CURRENT = object()  # exec(user=...): the runtime's current user (self.user)


def _sanitised_extract(archive: Path, dest: Path) -> list[str]:
    """Extract a tar archive with Python's "data" filter (setuid / setgid bits cleared, permissions normalised, special
    files and links that leave the archive skipped, as Harbor sanitises artifacts); returns the skipped entries."""
    refused: list[str] = []
    data_filter = getattr(tarfile, "data_filter", None)
    if data_filter is None:  # Python < 3.11.4
        raise RuntimeError("sanitising artifacts needs Python 3.11.4 or newer (tarfile.data_filter)")

    def keep(member, path):
        try:
            return data_filter(member, path)
        except tarfile.FilterError:
            refused.append(member.name)
            return None

    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(dest, filter=keep)
    return refused


def _stream_to_file(cmd: list[str], path: Path, limit: int, timeout: float, what: str = "the stream") -> int:
    """Run cmd with its stdout written to path; returns the bytes written. Raises RuntimeError over limit bytes or when
    the command fails (its stderr in the message), subprocess.TimeoutExpired after timeout seconds."""
    expired = threading.Event()
    with open(path, "wb") as f:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        err: list = []
        reader = threading.Thread(target=_drain, args=(p.stderr, 8192, err), daemon=True)
        reader.start()

        def kill() -> None:
            expired.set()
            p.kill()

        timer = threading.Timer(timeout, kill)
        timer.start()
        total = 0
        try:
            for chunk in iter(lambda: p.stdout.read(65536), b""):
                total += len(chunk)
                if total > limit:
                    p.kill()
                    raise RuntimeError(f"{what} is over {limit >> 20} MiB")
                f.write(chunk)
        finally:
            timer.cancel()
            p.wait()
            p.stdout.close()
            reader.join(5)
    if expired.is_set():
        raise subprocess.TimeoutExpired(cmd, timeout)
    if p.returncode:
        raise RuntimeError((err[0] + err[1]).decode(errors="replace")[-400:] if err else f"exit {p.returncode}")
    return total


class DockerRuntime:
    """One sandbox of a task episode: the agent's container (role "agent") or a separate verifier's ("verifier").
    start (image, limits, network, env, users, healthcheck, setup), exec, files, verify, stop."""

    def __init__(
        self,
        task: HarborTask,
        workdir: str | None = None,
        max_output: int = 16000,
        role: str = "agent",
        definition: Any = None,
        plan: NetworkPlan | None = None,
    ):
        self.task = task
        self.harbor = bool(getattr(task, "harbor", False))
        self.role = role
        self.definition = definition  # harbor_spec.VerifierDefinition of a separate verifier
        self.explicit_workdir = workdir
        if self.harbor:  # resolved at start: [environment] workdir, else the image's WORKDIR
            self.workdir = workdir or (definition.config.workdir if definition is not None else task.workdir) or "/"
        else:
            self.workdir = workdir or task.workdir or "/workdir"  # explicit > task.toml [environment] workdir > /workdir
        self.max_output = max_output
        self.name = f"pgs-{uuid.uuid4().hex[:12]}"
        self.started = False
        self._owners: dict[str | None, tuple[int, int]] = {}
        self.user: str | None = None  # the user commands run as (the agent's, during the agent phase)
        self.sidecar: str | None = None  # egress-control container (allowlists, per-phase policies)
        self.project: list[str] | None = None  # `docker compose` arguments of a Compose sandbox
        self.services: set[str] = set()
        self.network: NetworkPolicy | None = None
        self._plan = plan
        self.step_index = 0
        self.step_results: list[dict | None] = []
        self.step_verified = False
        self.stopped_early = False
        self.verifier_failed = False  # a step's verification gave no reward (Harbor: no verifier result)
        self.setup_failed = False  # a later step's files, setup.sh or healthcheck failed
        self.helpers: list[str] = []  # helper containers in this sandbox's network namespace (the MCP bridge)
        self._shared_dirty = False

    # ---------------------------------------------------------------- planning

    @property
    def options(self) -> RuntimeOptions:
        return getattr(self.task, "options", None) or RuntimeOptions()

    @property
    def spec(self) -> TaskSpec:
        return self.task.spec

    @property
    def step(self) -> StepSpec | None:
        steps = self.spec.steps if self.spec is not None else []
        return steps[self.step_index] if steps and self.step_index < len(steps) else None

    def plan(self, step: StepSpec | None = None) -> NetworkPlan:
        o = self.options
        return network_plan(self.spec, step, o.agent_network, o.verifier_network)

    def _mode(self, step: StepSpec | None) -> str:
        mode = verifier_mode(self.spec, step)
        if mode == SHARED and self.options.shared_verifier == "isolated":
            return "isolated"
        return mode

    def _phases(self) -> tuple[NetworkPolicy, list[NetworkPolicy]]:
        """This sandbox's baseline and every policy it must switch to."""
        if self.role != "agent":
            return self._plan.verifier_baseline, [self._plan.verifier_phase]
        steps = self.spec.steps or [None]
        plans = [self.plan(s) for s in steps]
        phases = []
        for s, p in zip(steps, plans):
            phases.append(p.agent_phase)
            if self._mode(s) == SHARED:
                phases.append(p.verifier_phase)
        return plans[0].agent_baseline, phases

    # ---------------------------------------------------------------- start

    def start(self, provision: bool = True, allow_internet: bool | None = None) -> None:
        """Start the sandbox. palingenesis tasks: provision copies environment/workdir/ and runs environment/setup.sh
        (off for the verifier's clean container); allow_internet overrides the task's [environment] allow_internet.
        Harbor tasks: the agent's sandbox is set up as Harbor does (baseline network, environment upload for a
        prebuilt image, healthcheck, the first step's files) and left in the agent phase (its user and network)."""
        _sweep_once()
        with _live_lock:
            _live.add(self.name)
        self.started = True  # before `docker run`: a run that times out or fails may still have created the container
        try:
            if self.harbor:
                self._start_harbor()
            else:
                self._start_legacy(provision, allow_internet)
        except BaseException:
            self.stop()
            raise

    def _start_legacy(self, provision: bool, allow_internet: bool | None) -> None:
        env = self.task.environment
        override = self.options.agent_network if provision else None  # the agent's container (HarborEnv / CLI option)
        if override is not None:
            if override.mode == ALLOWLIST:
                raise TaskFormatError(
                    f"{self.task.name}: an allowlist needs the Harbor reading of task.toml (declare schema_version)"
                )
            allow_internet = override.mode == PUBLIC
        image = build_image(self.task)
        args = [
            "run",
            "-d",
            "--name",
            self.name,
            "--init",
            "--label",
            f"{_LABEL}={_owner_label()}",
            "--cpus",
            str(env.get("cpus", 1)),
            "--memory",
            f"{int(env.get('memory_mb', 2048))}m",
            "--pids-limit",
            str(env.get("pids_limit", 512)),
        ]
        if not (env.get("allow_internet", False) if allow_internet is None else allow_internet):
            args += ["--network", "none"]
        for k, v in (env.get("env") or {}).items():
            args += ["-e", f"{k}={os.path.expandvars(str(v))}"]
        args += [image, "sleep", "infinity"]
        _docker(*args, timeout=120)
        self._provision(provision)

    def _provision(self, provision: bool) -> None:
        self.exec(f"mkdir -p {shlex.quote(self.workdir)} /logs/verifier", timeout=30, workdir="/")  # may not exist yet
        seed = self.task.build_context / "workdir"  # starting files copied in (many tasks can share one image)
        if provision and seed.exists():
            self.put_dir(seed, self.workdir)
        setup = self.task.build_context / "setup.sh"  # one-time setup after the files (a database, a git repo)
        if provision and setup.exists():
            self.put_files({"/tmp/pgs_setup.sh": setup.read_bytes()}, "/")
            r = self.exec("bash /tmp/pgs_setup.sh && rm -f /tmp/pgs_setup.sh", timeout=300)
            if r.exit_code != 0:
                raise RuntimeError(f"setup failed for {self.task.name}: {r.stderr[-400:]}")
        hc = self.spec.environment.healthcheck if self.spec is not None else None
        if hc is not None:
            self.run_healthcheck(hc)

    def _start_harbor(self) -> None:
        spec, root = self.spec, self.task.root
        baseline, phases = self._phases()
        dynamic = any(p != baseline for p in phases)
        if self.role == "agent":
            config = spec.environment
            image = config.docker_image
            build_dir = None if image else root / "environment"
            compose_dir = root / "environment" if (root / "environment" / "docker-compose.yaml").is_file() else None
            upload = root / "environment" if self._uploads_environment(image, root / "environment") else None
            what = self.task.name
        else:
            d = self.definition
            config, image, build_dir = d.config, d.image, d.build_dir
            compose_dir = build_dir if build_dir is not None and (build_dir / "docker-compose.yaml").is_file() else None
            upload = None
            if not d.bundled_tests and self._uploads_environment(image, root / "environment"):
                upload = root / "environment"
            what = f"{self.task.name} (verifier)"
        if build_dir is not None and not (build_dir / "Dockerfile").is_file() and compose_dir is None:
            raise TaskFormatError(f"{what}: {build_dir.name}/ has no Dockerfile or docker-compose.yaml and no image")
        main_image = (
            ensure_image(image, build_dir, config.build_timeout_sec, what)
            if image or (build_dir is not None and (build_dir / "Dockerfile").is_file())
            else None
        )
        env = resolve_env(config.env, strict=True, where=f"{what}: environment.env")
        o = self.options
        cpus = config.cpus if config.cpus is not None else o.default_cpus
        memory = config.memory_mb if config.memory_mb is not None else o.default_memory_mb
        if config.storage_mb:
            warn_once(
                "Harbor task format: storage_mb is not enforced by local Docker (it needs a storage driver with "
                "quotas); each file a command writes is capped at 2 GiB instead"
            )
        if config.gpus and not o.allow_gpus:
            raise TaskFormatError(
                f"{what} requests {config.gpus} GPU(s): pass allow_gpus=True (pgs harbor check --allow-gpus) to give "
                "task containers GPUs; they are not given by default because a training host's GPUs are in use"
            )
        egress = dynamic or baseline.mode == ALLOWLIST or (compose_dir is not None and baseline.mode != PUBLIC)
        if compose_dir is not None:
            self._launch_compose(compose_dir, main_image, env, cpus, memory, config, egress, baseline, what)
        else:
            self._launch(main_image, env, cpus, memory, config, egress, baseline)
        self.network = baseline
        self._root("mkdir -p /logs/agent /logs/verifier /logs/artifacts && chmod 777 /logs/agent /logs/verifier "
                   "/logs/artifacts")  # fmt: skip
        self._resolve_workdir(config)
        if self.role == "agent":
            for user in sorted({u for s in (spec.steps or [None]) if (u := step_user(spec, s, "agent")) is not None}):
                self._check_user(user, what)
        if upload is not None:  # Harbor: a prebuilt image's environment/ files go into the working directory
            self._copy_in(upload, self.workdir)
        if self.role != "agent":
            return
        if config.healthcheck is not None:
            self.run_healthcheck(config.healthcheck)
        if spec.steps:
            self._prepare_step(0)
        else:
            self._enter_agent(None)

    def _check_user(self, user: str, what: str) -> None:
        r = _docker("exec", "-u", user, self.name, "true", check=False, timeout=30)
        if r.returncode != 0:
            raise TaskFormatError(f"{what}: the image has no user {user!r} ({r.stderr.decode(errors='replace')[-200:]})")

    @staticmethod
    def _uploads_environment(image: str | None, env_dir: Path) -> bool:
        """Harbor uploads environment/ into the working directory when a prebuilt image replaces its build spec."""
        if not image or not env_dir.is_dir():
            return False
        if (env_dir / "Dockerfile").exists() or (env_dir / "docker-compose.yaml").exists():
            return False
        return any(env_dir.iterdir())

    def _run_args(self, cpus, memory, config: EnvConfig) -> list[str]:
        args = ["--init", "--label", f"{_LABEL}={_owner_label()}"]
        if cpus:
            args += ["--cpus", f"{float(cpus):g}"]
        if memory:
            args += ["--memory", f"{int(memory)}m"]
        args += ["--pids-limit", str(config.pids_limit or 512)]
        if config.gpus and self.options.allow_gpus:
            args += ["--gpus", str(config.gpus)]
        return args

    def _launch(self, image, env, cpus, memory, config: EnvConfig, egress: bool, baseline: NetworkPolicy) -> None:
        args = ["run", "-d", "--name", self.name, *self._run_args(cpus, memory, config)]
        if egress:
            from palingenesis.rl.envs import harbor_egress

            sidecar_image = harbor_egress.ensure_image(_docker)
            self.sidecar = f"{self.name}-net"
            with _live_lock:
                _live.add(self.sidecar)
            _docker(*harbor_egress.run_args(self.sidecar, f"{_LABEL}={_owner_label()}", baseline, sidecar_image),
                    timeout=120)  # fmt: skip
            harbor_egress.wait_ready(_docker, self.sidecar)
            args += ["--network", f"container:{self.sidecar}"]
        elif baseline.mode == NO_NETWORK:
            args += ["--network", "none"]
        for k, v in env.items():
            args += ["-e", f"{k}={v}"]
        args += [image, "sleep", "infinity"]
        _docker(*args, timeout=120)

    def _launch_compose(self, compose_dir: Path, main_image, env, cpus, memory, config, egress, baseline, what) -> None:
        """A multi-container sandbox: environment/docker-compose.yaml (or tests/ for a verifier) merged over a base
        that defines the "main" service (this sandbox's container), as Harbor does. Every service joins the egress
        sidecar's network namespace when the policy is not public (service names then resolve to localhost)."""
        import yaml

        task_file = compose_dir / "docker-compose.yaml"
        data = yaml.safe_load(task_file.read_text(encoding="utf-8")) or {}
        services = dict(data.get("services") or {})
        if main_image is None and "image" not in (services.get("main") or {}):
            raise TaskFormatError(f"{what}: the main service needs a Dockerfile or a docker_image")
        owner = _owner_label()
        main: dict[str, Any] = {
            "command": ["sh", "-c", "sleep infinity"],
            "init": True,
            "container_name": self.name,
            "labels": {_LABEL: owner},
            "environment": env,
            "pids_limit": config.pids_limit or 512,
        }
        if main_image:
            main["image"] = main_image
        if cpus:
            main["cpus"] = float(cpus)
        if memory:
            main["mem_limit"] = f"{int(memory)}m"
        overlay: dict[str, Any] = {
            "services": {name: {"labels": {_LABEL: owner}} for name in services if name != "main"},
            "networks": {"default": {"labels": {_LABEL: owner}}},
        }
        tag = _dir_hash(compose_dir)
        for name, svc in services.items():  # stable image names: episodes share the built sidecar images
            if name != "main" and isinstance(svc, dict) and svc.get("build") and not svc.get("image"):
                overlay["services"][name]["image"] = f"{IMAGE_PREFIX}-svc:{tag}-{name}"
        if egress:
            from palingenesis.rl.envs import harbor_egress

            sidecar_image = harbor_egress.ensure_image(_docker)
            self.sidecar = f"{self.name}-net"
            overlay["services"]["pgs-egress"] = {
                "image": sidecar_image,
                "container_name": self.sidecar,
                "entrypoint": ["/opt/egress/entrypoint.sh"],
                "init": True,
                "cap_add": ["NET_ADMIN", "NET_RAW"],
                "environment": {"EGRESS_INITIAL_MODE": baseline.mode, "EGRESS_INITIAL_HOSTS": " ".join(baseline.hosts)},
                "labels": {_LABEL: owner},
                "extra_hosts": [f"{n}:127.0.0.1" for n in sorted({"main", *services})],
                "healthcheck": {"test": ["CMD", "test", "-f", harbor_egress.READY_FILE], "interval": "1s",
                                "retries": 60},
            }  # fmt: skip
            for name in {"main", *services}:
                svc = services.get(name) or {}
                if name == "main" or not ({"network_mode", "networks"} & set(svc)):
                    overlay["services"].setdefault(name, {})["network_mode"] = "service:pgs-egress"
        files = Path(tempfile.mkdtemp(prefix="pgs-compose-"))
        (files / "base.json").write_text(json.dumps({"services": {"main": main}}))
        (files / "overlay.json").write_text(json.dumps(overlay))
        self.project = [
            "-p",
            self.name,
            "--project-directory",
            str(compose_dir),
            "-f",
            str(files / "base.json"),
            "-f",
            str(task_file),
            "-f",
            str(files / "overlay.json"),
        ]
        self._compose_files = files
        self.services = set(services) - {"main"}
        with _live_lock:
            _live_projects[self.name] = list(self.project)
        compose_env = {**env, "CONTEXT_DIR": str(compose_dir), "MAIN_IMAGE_NAME": main_image or "",
                       "PREBUILT_IMAGE_NAME": main_image or ""}  # fmt: skip
        r = _compose(*self.project, "up", "-d", "--wait", env=compose_env,
                     timeout=max(300.0, config.build_timeout_sec), check=False)  # fmt: skip
        if r.returncode != 0:
            raise RuntimeError(f"docker compose up failed for {what}: {r.stderr.decode(errors='replace')[-800:]}")

    def _resolve_workdir(self, config: EnvConfig) -> None:
        if self.explicit_workdir or config.workdir:
            self.workdir = self.explicit_workdir or config.workdir
            self._root(f"mkdir -p {shlex.quote(self.workdir)}")
            return
        r = _docker("exec", self.name, "pwd", check=False, timeout=30)  # the image's WORKDIR
        self.workdir = (r.stdout.decode(errors="replace").strip() or "/") if r.returncode == 0 else "/"

    def _enter_agent(self, step: StepSpec | None) -> None:
        self.set_network(self.plan(step).agent_phase)
        self.user = step_user(self.spec, step, "agent")

    def set_network(self, policy: NetworkPolicy) -> None:
        """Switch this sandbox's network policy (only a sandbox started with egress control can)."""
        if policy == self.network:
            return
        if self.sidecar is None:
            raise RuntimeError(f"cannot switch the network to {policy.describe()}: no egress control on {self.name}")
        from palingenesis.rl.envs import harbor_egress

        harbor_egress.apply(_docker, self.sidecar, policy)
        self.network = policy

    def run_healthcheck(self, hc) -> None:
        """Docker HEALTHCHECK semantics: failures in the start period do not count, then retries consecutive failures
        fail the start (as the container's default user, in the working directory)."""
        start_end = time.monotonic() + hc.start_period_sec
        failures = 0
        while True:
            in_start = time.monotonic() < start_end
            r = self.exec(hc.command, timeout=hc.timeout_sec, user=None)
            if r.exit_code == 0:
                return
            if in_start:
                time.sleep(hc.start_interval_sec)
                continue
            failures += 1
            if failures >= max(1, hc.retries):
                raise RuntimeError(f"healthcheck failed for {self.task.name}: {hc.command}")
            time.sleep(hc.interval_sec)

    # ---------------------------------------------------------------- multi-step

    def _prepare_step(self, index: int) -> None:
        """A step's start: the previous shared verifier's files removed, steps/<name>/workdir/ copied into the working
        directory (as Harbor's upload does: owned by root), its setup.sh run with bash as the step's agent user, its
        healthcheck, the agent phase."""
        self.step_index = index
        self.step_verified = False
        step = self.spec.steps[index]
        if self._shared_dirty:
            self._root("rm -rf /tests /logs/verifier && mkdir -p /tests /logs/verifier && chmod 777 /logs/verifier")
            self._shared_dirty = False
        user = step_user(self.spec, step, "agent")
        seed = self.task.root / "steps" / step.name / "workdir"
        if seed.is_dir():
            self._copy_in(seed, self.workdir)
            if (seed / "setup.sh").is_file():
                timeout = self.options.timeout_cap
                r = self.exec(f"bash {shlex.quote(self.workdir.rstrip('/') + '/setup.sh')}", timeout, user=user)
                if r.exit_code != 0:
                    raise RuntimeError(f"step {step.name!r} setup.sh failed (exit {r.exit_code}): {r.stderr[-400:]}")
        if step.healthcheck is not None:
            self.run_healthcheck(step.healthcheck)
        self._enter_agent(step)

    def finish_step(self, final_message: str | None = None) -> tuple[dict[str, float] | None, bool]:
        """Verify the current step of a multi-step task; returns (its rewards, whether the task stops here: the last
        step, its min_reward not met, or no verifier result). A verifier that fails (no reward file, an unparsable
        one, a timeout) leaves the step without a result, as Harbor's error policy does: the task stops there and
        the trial's reward is not valid (verifier_failed)."""
        step = self.step
        try:
            rewards = self._verify_step(final_message, None, step)
        except Exception as e:  # noqa: BLE001 — a broken verifier: no result for the step, the task stops
            logger.warning("%s: step %r failed to verify: %s", self.task.name, step.name, e)
            rewards = None
        if rewards is not None and rewards.get("metric/verifier_failed"):
            rewards = None
        if rewards is None:
            self.verifier_failed = True
        self.step_results.append(rewards)
        self.step_verified = True
        last = self.step_index == len(self.spec.steps) - 1
        failure = min_reward_failure(rewards, step.min_reward) if step.min_reward is not None else None
        if rewards is None or failure is not None:
            self.stopped_early = not last
        return rewards, last or rewards is None or failure is not None

    def next_step(self) -> str | None:
        """Start the next step; returns its instruction, or None when its setup failed: the task stops there, and the
        step counts as executed without a verifier result (Harbor's StepResult with an exception), so a "final" trial
        reward has no valid value."""
        try:
            self._prepare_step(self.step_index + 1)
        except Exception as e:  # noqa: BLE001
            logger.warning("%s: step %d failed to start: %s", self.task.name, self.step_index + 1, e)
            self.stopped_early = True
            self.setup_failed = True
            self.step_results.append(None)
            return None
        return self.task.step_instruction(self.step_index)

    # ---------------------------------------------------------------- exec and files

    def exec(
        self, command: str, timeout: float = 60, env: dict | None = None, workdir: str | None = None, user=_CURRENT
    ) -> ExecResult:
        deadline = getattr(_TOOL_CALL, "deadline", None)
        if deadline is not None:  # inside a tool call: done by the trainer's deadline, whatever timeout was asked
            timeout = max(1.0, min(timeout, deadline - time.monotonic()))
        tag = uuid.uuid4().hex[:16]  # inherited by every process the command starts: what a timeout kills
        user = self.user if user is _CURRENT else user
        args = ["exec", "-e", f"{EXEC_TAG}={tag}"]
        if user is not None:
            args += ["-u", str(user)]
        for k, v in (env or {}).items():
            args += ["-e", f"{k}={v}"]
        # Harbor runs `bash -c` (a login shell would reset a PATH set in [environment.env]); palingenesis tasks keep -lc
        args += ["-w", workdir or self.workdir, self.name, "bash", "-c" if self.harbor else "-lc",
                 f"ulimit -f {FILE_LIMIT_KB} 2>/dev/null; {command}"]  # fmt: skip
        try:
            limit = min(4 * self.max_output + 4096, EXEC_LIMIT)  # chars <= 4 bytes
            r = _docker(*args, timeout=timeout, check=False, limit=limit)
        except subprocess.TimeoutExpired:
            self._kill_tagged(tag, user)
            return ExecResult(124, "", f"timed out after {timeout:g} s", True)
        cut = self.max_output
        out, err = r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace")
        head, tail, dropped = getattr(r, "stdout_parts", (b"", b"", 0))
        if dropped:  # over EXEC_LIMIT: only its head and tail were read; cut as below, with the same marker
            h, t = head.decode(errors="replace"), tail.decode(errors="replace")
            kept_h, kept_t = h[: cut // 2], t[-(cut // 2) :] if cut // 2 else ""
            n = dropped + len(h) - len(kept_h) + len(t) - len(kept_t)  # dropped bytes counted as characters
            out = kept_h + f"\n... [{n} characters cut] ...\n" + kept_t
        elif len(out) > cut:
            out = out[: cut // 2] + f"\n... [{len(out) - cut} characters cut] ...\n" + out[-cut // 2 :]
        return ExecResult(r.returncode, out, err[-cut:])

    def _root(self, command: str, timeout: float = 60, check: bool = True, container: str | None = None):
        """A shell command as root in / (the runtime's own housekeeping, never the agent's)."""
        r = _docker("exec", "-u", "0", "-w", "/", container or self.name, "sh", "-c", command, check=False,
                    timeout=timeout, limit=CAPTURE_LIMIT)  # fmt: skip
        if check and r.returncode != 0:
            raise RuntimeError(f"{self.task.name}: `{command[:120]}` failed: {r.stderr.decode(errors='replace')[-300:]}")
        return r

    def _kill_tagged(self, tag: str, user: str | None = None) -> None:
        """Kill the processes of a timed-out command, children included, and nothing else. Killing the docker client
        leaves the command running in the container, and `pkill -f 'bash -lc'` stopped only its shell: an agent's
        `grep -r x /` kept a core busy for the rest of the episode, a new one started at every turn, and the training
        step waited on episodes slowed by their own leftovers.

        Each command carries its own EXEC_TAG in its environment, which children inherit, so the processes of other
        commands and the task's own services are left alone. Reading /proc/<pid>/environ needs the same uid (or
        CAP_SYS_PTRACE, which containers lack: root is refused on another user's processes), so the script runs as the
        command's user, then as root for root images. Passes repeat until none finds a tagged process, so a parent
        forking new children between reads is caught too. Processes that clear their environment (env -i, sudo's
        env_reset, a hand-built env) escape. POSIX sh and /proc only."""
        script = (
            f"t={EXEC_TAG}={tag}; n=0; while [ $n -lt 5 ]; do found=0; for d in /proc/[0-9]*; do "
            "tr '\\000' '\\n' 2>/dev/null < \"$d/environ\" | grep -qxF \"$t\" "
            '&& { kill -9 "${d#/proc/}" 2>/dev/null; found=1; }; done; '
            "[ $found = 0 ] && exit 0; n=$((n + 1)); done; exit 1"
        )
        for who in (("-u", str(user)) if user is not None else (), ("-u", "0")):
            try:
                r = _docker("exec", *who, self.name, "sh", "-c", script, check=False, timeout=30)
            except subprocess.TimeoutExpired:
                r = None
            if r is None or r.returncode != 0:
                name = "root" if who == ("-u", "0") else (user or "the default user")
                logger.warning("processes of a timed-out command in %s may survive (killer as %s)", self.name, name)

    def owner(self, user=_CURRENT) -> tuple[int, int]:
        """uid / gid of a user (default: the runtime's current user, else the image's default user)."""
        user = self.user if user is _CURRENT else user
        if user not in self._owners:
            r = self.exec("id -u; id -g", timeout=30, workdir="/", user=user)
            ids = r.stdout.split()
            self._owners[user] = (int(ids[0]), int(ids[1])) if r.exit_code == 0 and len(ids) >= 2 else (0, 0)
        return self._owners[user]

    def put_files(self, files: dict[str, bytes | str], dest: str = "/", as_user: bool = False) -> None:
        """Copy files in. as_user: owned by the current user (the agent's; docker cp otherwise creates them as root,
        which an unprivileged user cannot change afterwards)."""
        uid, gid = self.owner() if as_user else (0, 0)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for path, data in files.items():
                data = data.encode() if isinstance(data, str) else data
                info = tarfile.TarInfo(path.lstrip("/"))
                info.size, info.mode = len(data), 0o755 if path.endswith(".sh") else 0o644
                info.uid, info.gid = uid, gid
                tar.addfile(info, io.BytesIO(data))
        cp = ["cp", "-a"] if as_user and (uid, gid) != (0, 0) else ["cp"]  # -a keeps the tar's ownership
        _docker(*cp, "-", f"{self.name}:{dest}", input=buf.getvalue(), timeout=60)

    def put_dir(self, local: Path, dest: str) -> None:
        files = {
            str(Path(dest.lstrip("/")) / p.relative_to(local)): p.read_bytes() for p in local.rglob("*") if p.is_file()
        }
        if files:
            self.put_files(files, "/")

    def _copy_in(self, local: Path, dest: str, skip: set[Path] = frozenset()) -> None:
        """Copy a host directory's contents into dest (created), file modes kept, owned by root (as `docker cp`
        does); files in skip are left out (.harborignore)."""
        buf = io.BytesIO()
        base = dest.strip("/")
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for p in sorted(local.rglob("*")):
                if p in skip or p.is_symlink() and not p.exists():
                    continue
                arc = str(Path(base) / p.relative_to(local)) if base else str(p.relative_to(local))
                info = tar.gettarinfo(str(p), arc)
                info.uid, info.gid, info.uname, info.gname = 0, 0, "", ""
                if p.is_file() and not p.is_symlink():
                    with open(p, "rb") as f:
                        tar.addfile(info, f)
                else:
                    tar.addfile(info)
        self._root(f"mkdir -p {shlex.quote(dest)}")
        _docker("cp", "-", f"{self.name}:/", input=buf.getvalue(), timeout=300)

    def read_file(self, path: str, limit: int = 200_000) -> str | None:
        r = self.exec(f"head -c {limit} {shlex.quote(path)}", timeout=30)
        return r.stdout if r.exit_code == 0 else None

    def discover_skills(self, skills_dir: str, user=_CURRENT) -> list[tuple[str, str, str]]:
        """The skills under skills_dir as terminus-2 finds them: <dir>/<skill>/SKILL.md with name and description in
        its front matter; (name, description, SKILL.md path), sorted by path. Read as the agent's user."""
        user = self.user if user is _CURRENT else user
        script = (
            f'd={shlex.quote(skills_dir)}; [ -d "$d" ] || exit 0; '
            'find "$d" -mindepth 2 -maxdepth 2 -name SKILL.md -type f | sort | '
            "while IFS= read -r f; do printf '\\036%s\\037' \"$f\"; head -c 16384 \"$f\"; done"
        )
        args = ["exec", *(["-u", str(user)] if user is not None else []), "-w", "/", self.name, "sh", "-c", script]
        r = _docker(*args, check=False, timeout=60, limit=CAPTURE_LIMIT)
        if r.returncode != 0:
            logger.warning("%s: cannot list the skills in %s: %s", self.task.name, skills_dir,
                           r.stderr.decode(errors="replace")[-200:])  # fmt: skip
            return []
        entries = []
        for chunk in r.stdout.decode(errors="replace").split("\x1e")[1:]:
            path, _, text = chunk.partition("\x1f")
            meta = skill_front_matter(text)
            if meta is not None:
                entries.append((meta["name"], meta["description"], path))
        return entries

    def get_dir(self, path: str) -> bytes:
        """The tar stream of a directory in the container."""
        out = _docker("cp", f"{self.name}:{path}", "-", timeout=120, limit=GET_DIR_LIMIT).stdout
        if len(out) > GET_DIR_LIMIT:  # cut in the middle: not a valid tar; the episode fails to verify and scores 0
            raise RuntimeError(f"{self.task.name}: {path} is over {GET_DIR_LIMIT >> 20} MiB")
        return out

    def copy_dir(self, path: str, dest: "DockerRuntime", dest_dir: str, timeout: float = 240) -> int:
        """Copy a directory of this container into dest_dir of another, streamed (`docker cp a:path - | docker cp -
        b:dest_dir`, never in memory); returns the tar's size. Over GET_DIR_LIMIT raises RuntimeError: the episode
        fails to verify and scores 0."""
        return _pipe_capped(
            ["docker", "cp", f"{self.name}:{path}", "-"],
            ["docker", "cp", "-", f"{dest.name}:{dest_dir}"],
            GET_DIR_LIMIT,
            timeout,
            f"{self.task.name}: {path}",
        )

    def capture(self) -> bytes:
        """[verifier] capture: the command's stdout, run as root in this container (not cut like tool output). A
        container the agent stopped (kill -9 -1) cannot be captured and raises, which scores 0. The command runs in the
        agent's container, so a policy that can rewrite its tools (ps, python) could bias the capture: use absolute paths
        to binaries the task does not let the agent modify, and treat captured state as evidence, not ground truth."""
        cmd = self.task.verifier["capture"]
        r = _docker(
            "exec",
            "-u",
            "0",
            "-w",
            "/",
            self.name,
            "bash",
            "-c",
            cmd,
            check=False,
            timeout=float(self.task.verifier.get("capture_timeout_sec", 60)),
            limit=CAPTURE_LIMIT,
        )
        if r.returncode != 0:
            raise RuntimeError(f"capture failed for {self.task.name} (exit {r.returncode}): {r.stderr.decode()[-300:]}")
        return r.stdout

    # ---------------------------------------------------------------- oracle

    def run_oracle(self, step: StepSpec | None = None) -> ExecResult:
        """Harbor's oracle agent: solution/ (or the step's) copied to /solution without .harborignore'd files, then
        /solution/solve.sh run as the agent's user in the working directory with [solution] env."""
        root = self.task.root
        sol = root / "steps" / step.name / "solution" if step is not None else root / "solution"
        if step is not None and not (sol / "solve.sh").is_file():
            sol = root / "solution"
        if not (sol / "solve.sh").is_file():
            raise FileNotFoundError(f"{self.task.name}: no {sol.relative_to(root)}/solve.sh")
        self._root("rm -rf /solution && mkdir -p /solution")
        self._copy_in(sol, "/solution", skip=ignored_files(sol))
        self._root("chmod +x /solution/solve.sh")
        env = {**resolve_env(self.spec.solution_env, True, "solution.env"), "DEBIAN_FRONTEND": "noninteractive"}
        timeout = step_timeout(self.spec, step, "agent") or self.options.timeout_cap
        return self.exec("/solution/solve.sh", timeout=min(timeout, self.options.timeout_cap), env=env)

    # ---------------------------------------------------------------- verification

    def verify(
        self, isolated: bool = True, final_message: str | None = None, capture: bytes | None = None
    ) -> dict[str, float]:
        """Run the task's tests and read the reward. palingenesis tasks: isolated (default) copies the working
        directory into a fresh container from the pristine image and tests there, so nothing the agent left behind (a
        background process rewriting the reward, a patched package, a pytest.py shadowing pytest) can reach the
        verifier; that container has network only if [verifier] allow_internet (default: the environment's) allows it.
        Harbor tasks: the verifier runs as the task says (shared, or a separate container with the artifacts); a
        multi-step task returns its trial reward (verifying the current step if the episode ended inside it; steps it
        never reached count 0). final_message: the agent's last reply, given to the tests as
        /logs/agent/final_message.md. capture: [verifier] capture output (taken here from the live container when the
        task sets one)."""
        if not self.harbor:
            return self._verify_legacy(isolated, final_message, capture)
        if not self.spec.steps:
            return self._verify_step(final_message, capture, None)
        if not self.step_verified and not self.stopped_early:
            self.finish_step(final_message)
        results = list(self.step_results)
        n = len(self.spec.steps)
        if not self.stopped_early:
            results += [{}] * (n - len(results))  # never reached: zero, so ending an episode early does not pay
        return self._trial_out(results)

    def trial_rewards(self) -> dict[str, float]:
        """Harbor's trial reward of a multi-step task run one session per step (src/harbor/trial/trial.py,
        _select_multi_step_reward): "final" is the last executed step's result, "mean" the per-key mean over the
        executed steps that have one; steps that never ran do not count."""
        return self._trial_out(list(self.step_results))

    def _trial_out(self, results: list[dict | None]) -> dict[str, float]:
        rewards = aggregate_steps(results, self.spec.reward_strategy)
        out = dict(rewards) if rewards else dict(FAILED)
        out.setdefault("reward", 0.0)
        if self.verifier_failed:
            out["metric/verifier_failed"] = 1.0
        if self.setup_failed:
            out["metric/setup_failed"] = 1.0
        out["metric/steps_completed"] = sum(r is not None for r in self.step_results) / len(self.spec.steps)
        return out

    def _verify_legacy(self, isolated: bool, final_message: str | None, capture: bytes | None) -> dict[str, float]:
        tests = self.task.root / "tests"
        if not tests.exists():
            raise FileNotFoundError(f"{self.task.name}: no tests/ directory")
        if capture is None and self.task.verifier.get("capture"):
            capture = self.capture()  # in the agent's container, before anything is copied or removed
        if isolated:
            clean = DockerRuntime(self.task, self.workdir, self.max_output)
            try:
                override = self.options.verifier_network
                if override is not None and override.mode == ALLOWLIST:
                    raise TaskFormatError(f"{self.task.name}: an allowlist needs the Harbor reading of task.toml")
                allow = self.task.verifier.get("allow_internet") if override is None else override.mode == PUBLIC
                clean.start(provision=False, allow_internet=allow)
                clean.exec(f"rm -rf {shlex.quote(self.workdir)}", timeout=30, workdir="/")
                self.copy_dir(self.workdir, clean, str(Path(self.workdir).parent))
                return clean._verify_legacy(False, final_message, capture)
            finally:
                clean.stop()
        self.exec(
            "rm -rf /tests /logs/verifier /logs/agent && mkdir -p /tests /logs/verifier /logs/agent",
            timeout=30,
            workdir="/",
        )
        if final_message is not None:
            self.put_files({"/logs/agent/final_message.md": final_message}, "/")
        if capture is not None:
            self.put_files({"/logs/agent/capture.json": capture}, "/")
        self.put_dir(tests, "/tests")
        venv = {k: os.path.expandvars(str(v)) for k, v in (self.task.verifier.get("env") or {}).items()}
        r = self.exec(
            "bash /tests/test.sh", timeout=float(self.task.verifier.get("timeout_sec", 120)), env=venv, workdir="/"
        )
        raw_json = self.read_file("/logs/verifier/reward.json")
        if raw_json:
            try:
                d = json.loads(raw_json)
                return {k: float(v) for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            except ValueError:
                pass
        raw = (self.read_file("/logs/verifier/reward.txt") or "").strip().splitlines()
        try:
            if raw:
                return {"reward": float(raw[0])}
        except ValueError:
            pass
        logger.warning("%s: the verifier wrote no reward (exit %s): %s", self.task.name, r.exit_code, r.stderr[-300:])
        return dict(FAILED)

    def _verify_step(self, final_message: str | None, capture: bytes | None, step: StepSpec | None) -> dict[str, float]:
        """One Harbor verification pass (a single-step task, or one step): collect hooks and capture in the agent's
        container, then the tests in the agent's container (shared) or in a separate one holding the artifacts."""
        spec = self.spec
        self._run_collect_hooks(step)
        if capture is None and spec.verifier.capture:
            capture = self.capture()
        mode = self._mode(step)
        plan = self.plan(step)
        if mode == SHARED:
            self.set_network(plan.verifier_phase)
            if step is not None:  # Harbor resets the shared verifier's directories before each step's tests
                self._root("rm -rf /tests /logs/verifier && mkdir -p /tests /logs/verifier")
            self._shared_dirty = True
            return self._grade(self, final_message, capture, step, bundled=False)
        if mode == "isolated":  # a fresh copy of the agent's environment, with the working directory as an artifact
            from palingenesis.rl.envs.harbor_spec import VerifierDefinition

            definition = VerifierDefinition(spec.environment, spec.environment.docker_image,
                                            None if spec.environment.docker_image else self.task.root / "environment",
                                            False)  # fmt: skip
            plan = NetworkPlan(plan.agent_baseline, plan.agent_phase, spec.environment.network, plan.verifier_phase)
            extra = (Artifact(self.workdir),)
        else:
            definition = verifier_definition(spec, self.task.root, step)
            extra = ()
        staging = Path(tempfile.mkdtemp(prefix="pgs-artifacts-"))
        verifier = None
        try:
            staged = self._collect_artifacts(step, staging, extra)
            verifier = DockerRuntime(self.task, None, self.max_output, role="verifier", definition=definition, plan=plan)
            verifier.start()
            for artifact, path in staged:
                verifier._restore_artifact(artifact, path)
            verifier.set_network(plan.verifier_phase)
            return self._grade(verifier, final_message, capture, step, bundled=definition.bundled_tests)
        finally:
            if verifier is not None:
                verifier.stop()
            shutil.rmtree(staging, ignore_errors=True)

    def _grade(self, sb: "DockerRuntime", final_message, capture, step: StepSpec | None, bundled: bool) -> dict:
        """Run the tests in sandbox sb and read its reward (Harbor's Verifier.verify)."""
        spec, root = self.spec, self.task.root
        sb._root("rm -f /logs/verifier/reward.txt /logs/verifier/reward.json; mkdir -p /logs/verifier /logs/agent "
                 "/tests && chmod 777 /logs/verifier /logs/agent")  # fmt: skip
        if final_message is not None:
            sb.put_files({"/logs/agent/final_message.md": final_message}, "/")
        if capture is not None:
            sb.put_files({"/logs/agent/capture.json": capture}, "/")
        script = "/tests/test.sh"
        if not bundled:
            base = root / "tests"
            step_tests = root / "steps" / step.name / "tests" if step is not None else None
            sources = [d for d in (base, step_tests) if d is not None and d.is_dir()]
            if not sources:
                raise FileNotFoundError(f"{self.task.name}: no tests/ directory")
            for d in sources:  # the base tests, then the step's overlaid on them
                sb._copy_in(d, "/tests", skip=ignored_files(d))
            if not any((d / "test.sh").is_file() and (d / "test.sh") not in ignored_files(d) for d in sources):
                raise FileNotFoundError(f"{self.task.name}: no test.sh in {', '.join(str(d) for d in sources)}")
        sb._root(f"chmod +x {script}", check=False)
        user = step_user(spec, step, "verifier")
        if user is not None:
            sb._check_user(user, f"{self.task.name} (verifier)")
        env = {**spec.verifier.env, **(step.verifier.env if step is not None else {})}
        env = resolve_env(env, True, "verifier.env")
        timeout = step_timeout(spec, step, "verifier") or self.options.timeout_cap
        r = sb.exec(script, timeout=timeout, env=env, user=user, workdir=sb.workdir)
        if r.timed_out:
            logger.warning("%s: the verifier timed out after %g s", self.task.name, timeout)
            return {**FAILED, "metric/verifier_timeout": 1.0}
        read = {}
        for name in ("reward.json", "reward.txt"):
            out = sb._root(f"cat /logs/verifier/{name}", check=False)
            read[name] = out.stdout.decode(errors="replace") if out.returncode == 0 else None
        try:
            return parse_rewards(read["reward.json"], read["reward.txt"])
        except VerifierError as e:
            logger.warning("%s: %s (test.sh exit %s): %s", self.task.name, e, r.exit_code, r.stderr[-300:])
            return dict(FAILED)

    def _run_collect_hooks(self, step: StepSpec | None) -> None:
        hooks = list(self.spec.verifier.collect) + (list(step.verifier.collect) if step is not None else [])
        for hook in hooks:
            if hook.service == "main":
                r = self.exec(hook.command, timeout=hook.timeout_sec, user=hook.user)
                code, err = r.exit_code, r.stderr
            else:
                container = self._service_container(hook.service)
                args = ["exec", *(["-u", hook.user] if hook.user else []), container, "sh", "-c", hook.command]
                try:
                    out = _docker(*args, check=False, timeout=hook.timeout_sec, limit=CAPTURE_LIMIT)
                    code, err = out.returncode, out.stderr.decode(errors="replace")
                except subprocess.TimeoutExpired:
                    code, err = 124, "timed out"
            if code != 0:
                logger.warning("%s: collect hook in %s failed (exit %s): %s", self.task.name, hook.service, code, err[-200:])

    def _service_container(self, service: str) -> str:
        if service == "main":
            return self.name
        if self.project is None or service not in self.services:
            raise TaskFormatError(f"{self.task.name}: no Compose service {service!r} (artifacts / collect hooks)")
        return f"{self.name}-{service}-1"

    def _collect_artifacts(self, step: StepSpec | None, staging: Path, extra=()) -> list[tuple[Artifact, Path]]:
        """Copy the declared artifacts (and /logs/artifacts) out of the agent's containers into staging, sanitised;
        a missing artifact is skipped (Harbor's collection is best effort)."""
        entries = [*self.spec.artifacts, *(step.artifacts if step is not None else []), *extra]
        if not any(a.main and a.source.rstrip("/") == ARTIFACTS_DIR for a in entries):
            entries.insert(0, Artifact(ARTIFACTS_DIR))
        out = []
        for i, a in enumerate(entries):
            container = self._service_container(a.service or "main")
            source = a.source if a.source.startswith("/") else "/" + a.source
            parent, base = os.path.split(source.rstrip("/") or "/")
            archive = staging / f"{i}.tar"
            try:
                is_dir = self._root(f"test -d {shlex.quote(source)}", check=False, container=container).returncode == 0
                if a.exclude and is_dir:
                    excludes = [f"--exclude={p}" for p in a.exclude]
                    cmd = ["docker", "exec", "-u", "0", container, "tar", "-C", parent or "/", "-cf", "-", *excludes, base]
                else:
                    cmd = ["docker", "cp", f"{container}:{source}", "-"]
                _stream_to_file(cmd, archive, GET_DIR_LIMIT, 300, f"artifact {a.source}")
                refused = _sanitised_extract(archive, staging / str(i))
            except (RuntimeError, subprocess.TimeoutExpired, tarfile.TarError) as e:
                log = logger.debug if a.source == ARTIFACTS_DIR else logger.warning
                log("%s: artifact %s not collected: %s", self.task.name, a.source, e)
                continue
            finally:
                archive.unlink(missing_ok=True)
            if refused:
                logger.warning("%s: skipped %d unsafe entries in artifact %s, e.g. %s", self.task.name, len(refused),
                               a.source, refused[0])  # fmt: skip
            path = staging / str(i) / base
            if path.exists() or path.is_symlink():
                out.append((a, path))
        return out

    def _restore_artifact(self, artifact: Artifact, path: Path) -> None:
        """Put an artifact back at its source path (Harbor: destinations only name host copies)."""
        target = artifact.source if artifact.source.startswith("/") else "/" + artifact.source
        if path.is_dir():
            self._root(f"rm -rf {shlex.quote(target)} && mkdir -p {shlex.quote(target)}")
            self._copy_in(path, target)
        elif path.is_file() and not path.is_symlink():
            self._root(f"mkdir -p {shlex.quote(os.path.dirname(target) or '/')}")
            data = path.read_bytes()
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w") as tar:
                info = tarfile.TarInfo(target.lstrip("/"))
                info.size, info.mode = len(data), path.stat().st_mode & 0o755
                tar.addfile(info, io.BytesIO(data))
            _docker("cp", "-", f"{self.name}:/", input=buf.getvalue(), timeout=300)

    # ---------------------------------------------------------------- stop

    def stop(self) -> None:
        """Remove the container(s); one that cannot be removed now (a busy daemon) stays in the process's list and is
        removed at exit, or by the next run's sweep."""
        if not self.started:
            return
        self.started = False
        for name in self.helpers:  # first: they live in this sandbox's network namespace
            if _remove([name]):
                with _live_lock:
                    _live.discard(name)
        self.helpers = []
        if self.project is not None:
            r = _compose(*self.project, "down", "-v", "--remove-orphans", "-t", "2", timeout=300, check=False)
            if r.returncode == 0:
                with _live_lock:
                    _live_projects.pop(self.name, None)
                    _live.discard(self.name)
                    if self.sidecar:
                        _live.discard(self.sidecar)
            shutil.rmtree(getattr(self, "_compose_files", ""), ignore_errors=True)
            return
        names = [self.name] + ([self.sidecar] if self.sidecar else [])
        for name in names:  # the task container first: it lives in the sidecar's network namespace
            if _remove([name]):
                with _live_lock:
                    _live.discard(name)
            else:
                logger.warning("could not remove container %s now; it is retried at exit", name)


# ------------------------------------------------------------------ environment


def _fn(name, desc, props, req):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req},
        },
    }


TOOL_SCHEMAS = {
    "bash": _fn(
        "bash",
        "Run a shell command in the task's container (working directory /workdir) and return its output.",
        {"command": {"type": "string"}, "timeout": {"type": "integer", "description": "Seconds (default 60)."}},
        ["command"],
    ),
    "read_file": _fn("read_file", "Read a text file.", {"path": {"type": "string"}}, ["path"]),
    "write_file": _fn(
        "write_file",
        "Create or overwrite a text file.",
        {"path": {"type": "string"}, "content": {"type": "string"}},
        ["path", "content"],
    ),
    "str_replace": _fn(
        "str_replace",
        "Replace an exact piece of text in a file (it must occur exactly once).",
        {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
        ["path", "old", "new"],
    ),
    "submit": _fn("submit", "Finish the task (call it when the work is done).", {}, []),
}


STEP_SESSIONS = ("fresh", "continue", "one_trajectory")
MCP_MODES = ("auto", "tools", "prompt", "off")


class HarborEnv:
    """palingenesis environment over Harbor task directories: a fresh container per episode, coding-agent tools,
    the task's tests as the reward. Rows carry "task_dir". Synchronous (the pipeline runs sync methods in worker threads),
    so other environments can compose it; the container stops when the episode is released (close).

    profile / profiles={name: weight}: harness profiles (palingenesis.rl.envs.harness, mkdocs_docs/guides/harness-profiles.md), the
    prompt, tools, protocol, stop and answer rules of a real agent harness, one per GRPO group; without them the
    behaviour is HarborEnv's own (the palingenesis-default@1 profile).

    Task format options (harbor_spec): semantics ("auto", "harbor", "palingenesis"); agent_network / verifier_network
    ("public", "no-network", "allowlist:host,host"; None: the task's policy) replace the task's agent / verifier phase
    policy, e.g. agent_network="no-network" trains Harbor tasks offline whatever they allow; shared_verifier="isolated"
    grades Harbor shared-verifier tasks in a fresh container (working directory and artifacts copied) instead of the
    agent's; allow_gpus gives containers the GPUs a task requests; default_cpus / default_memory_mb bound a task that
    sets no limits (None: unbounded, as Harbor); enforce_agent_timeout ends the episode (or the step's session) once
    [agent] timeout_sec of wall-clock time has passed (off by default: in training that time includes waiting for the
    sampler).

    Multi-step tasks ([[steps]]), step_sessions: "fresh" (Harbor's default: every step is a new agent session in the
    same container) and "continue" (Harbor's resume_trajectory: each step's session continues the previous one's
    conversation) give one trajectory per step and are run by the harbor_steps scenario
    (palingenesis.rl.scenarios.library.harbor_steps), which drives this environment through begin_session /
    finish_step / next_step / trial_rewards. "one_trajectory" keeps every step in one conversation: submit ends a
    step, its tests run (min_reward may stop the task), the next step's files and setup are applied and its
    instruction comes back as the submit result; the reward is the task's multi_step_reward_strategy over the steps,
    unreached steps counting 0. Used directly as an environment (one trajectory per episode), a multi-step task needs
    "one_trajectory" (check_row and reset say so).

    MCP servers ([[environment.mcp_servers]], palingenesis.rl.envs.harbor_mcp): mcp "auto" presents them as the
    harness profile's Harbor integration does (function tools for HarborEnv's own dialect and native harnesses, a
    listing in the instruction for terminus-2 / mini-swe-agent / swe-agent); "tools", "prompt" or "off" force one.
    mcp_env: the agent environment header templates read first (Harbor's --ae); mcp_host_variables: host variables
    they may read (names, or True for any; none by default: Harbor asks before a task reads host variables);
    mcp_startup_timeout: seconds to connect every server at the start of an episode (a server that cannot be used
    fails the episode start); mcp_call_timeout: the longest one call may take; mcp_images: image content reaches a
    multimodal policy as images (else a placeholder). skills: list the skills of [environment] skills_dir in the
    instruction, as Harbor's skill-capable harnesses do (the directory stays in the sandbox).

    Tasks that are not for training (HarborTask.training_restriction: a benchmark canary in their files, eval_only or
    training_admissible = false metadata, kept by `pgs harbor fetch --for eval`) are refused at reset unless
    allow_restricted: set it to evaluate on them, never to train."""

    episode_group = None  # the trainer sets the GRPO group id here before reset (harness profiles: one per group)
    tool_deadline = None  # time.monotonic() at which the trainer stops waiting for the tool call it is issuing

    def __init__(
        self,
        tools: list[str] | None = None,
        reward_key: str = "reward",
        workdir: str | None = None,
        max_output: int = 16000,
        profile: str | None = None,
        profiles: dict[str, float] | None = None,
        profile_seed: int = 0,
        profile_chat_kwargs: dict[str, dict] | None = None,
        images: dict[str, str] | None = None,
        semantics: str = "auto",
        agent_network: str | None = None,
        verifier_network: str | None = None,
        shared_verifier: str = "task",
        allow_gpus: bool = False,
        default_cpus: float | None = 1.0,
        default_memory_mb: int | None = 2048,
        enforce_agent_timeout: bool = False,
        step_sessions: str = "fresh",
        mcp: str = "auto",
        mcp_env: dict[str, str] | None = None,
        mcp_host_variables: list[str] | bool = (),
        mcp_startup_timeout: float = 30.0,
        mcp_call_timeout: float = 120.0,
        mcp_images: bool = False,
        skills: bool = True,
        allow_restricted: bool = False,
    ):
        if shared_verifier not in ("task", "isolated"):
            raise ValueError(f"shared_verifier must be 'task' or 'isolated', not {shared_verifier!r}")
        if step_sessions not in STEP_SESSIONS:
            raise ValueError(f"step_sessions must be one of {', '.join(STEP_SESSIONS)}, not {step_sessions!r}")
        if mcp not in MCP_MODES:
            raise ValueError(f"mcp must be one of {', '.join(MCP_MODES)}, not {mcp!r}")
        if not mcp_startup_timeout > 0 or not mcp_call_timeout > 0:
            raise ValueError("mcp_startup_timeout and mcp_call_timeout must be > 0")
        self.semantics = semantics
        self.options = RuntimeOptions(
            agent_network=parse_network_override(agent_network),
            verifier_network=parse_network_override(verifier_network),
            shared_verifier=shared_verifier,
            allow_gpus=allow_gpus,
            default_cpus=default_cpus,
            default_memory_mb=default_memory_mb,
        )
        self.enforce_agent_timeout = enforce_agent_timeout
        self.step_sessions = step_sessions
        self.step_driver = False  # True when a scenario runs the steps as sessions (harbor_steps sets it)
        self.mcp_mode = mcp
        self.mcp_env = {str(k): str(v) for k, v in (mcp_env or {}).items()}
        self.mcp_host_variables = True if mcp_host_variables is True else tuple(mcp_host_variables or ())
        self.mcp_startup_timeout = float(mcp_startup_timeout)
        self.mcp_call_timeout = float(mcp_call_timeout)
        self.mcp_images = mcp_images
        self.skills = skills
        self.allow_restricted = allow_restricted
        self._deadline: float | None = None
        self.tool_names = list(tools or TOOL_SCHEMAS)
        self.reward_key = reward_key
        self.workdir = workdir
        self.max_output = max_output
        self.rt: DockerRuntime | None = None
        self.done = False
        self.bridge = None  # harbor_mcp.MCPBridge of the episode (MCP servers as tools)
        self.extra = ""  # text added to every session's instruction (MCP listing, skills)
        # ---- harness profiles hook (palingenesis.rl.envs.harness); None: HarborEnv's own behaviour
        self.harness = None
        self.session = None
        self.drawn = None
        self.episode_info: dict = {}
        self.profile_chat_kwargs = dict(profile_chat_kwargs or {})  # {profile name: chat_template_kwargs} overrides
        self.images = dict(images or {})  # {task docker_image: image to use}, e.g. -> its tmux variant
        if profile or profiles:
            from palingenesis.rl.envs.harness import HarnessMix

            self.harness = HarnessMix(profile, profiles, profile_seed)
            if step_sessions == "continue":
                refused = sorted(p.name for p in self.harness.profiles.values() if not p.resume)
                if refused:
                    raise ValueError(
                        f"step_sessions='continue' with profile(s) {', '.join(refused)}: Harbor cannot resume their "
                        "harnesses' sessions between steps (it refuses resume_trajectory for them); use 'fresh'"
                    )

    # ---------------------------------------------------------------- rows

    def check_row(self, row: dict) -> list[str]:
        """What keeps a row from running in this environment (the trainer checks its first rows before a run)."""
        task_dir = row.get("task_dir")
        if not task_dir:
            return [f"no 'task_dir' (the Harbor task directory) in the row; columns: {sorted(row)}"]
        try:
            raw = load_toml(Path(task_dir))
        except (TaskFormatError, OSError) as e:
            return [f"{task_dir}: {e}"]
        if raw.get("steps") and not self.step_driver and self.step_sessions != "one_trajectory":
            return [self._sessions_message(Path(task_dir).name)]
        return []

    def _sessions_message(self, name: str) -> str:
        return (
            f"task {name} has [[steps]]: Harbor runs each step as a new agent session (step_sessions="
            f"{self.step_sessions!r}), which one trajectory cannot hold. Train it with the harbor_steps scenario "
            "(scenario: {type: harbor_steps, args: {env_args: {...}}}: one trajectory per step), or set "
            "env.args.step_sessions: one_trajectory to run every step in one conversation"
        )

    # ---------------------------------------------------------------- episode

    def reset(self, task_dir: str, **row) -> list[dict] | str | None:
        self.close()
        self.task = HarborTask.load(task_dir, self.semantics)
        self.task.options = self.options
        why = None if self.allow_restricted else self.task.training_restriction()
        if why:
            raise TaskFormatError(
                f"{self.task.name}: not for training ({why}); to evaluate on it, set allow_restricted: true in the "
                "environment's arguments"
            )
        if self.task.spec.steps and not self.step_driver and self.step_sessions != "one_trajectory":
            raise TaskFormatError(self._sessions_message(self.task.name))
        drawn = self.harness.draw({**row, "task_dir": task_dir}, self.episode_group) if self.harness else None
        self.drawn = drawn
        image = self.task.environment.get("docker_image")
        if image in self.images:  # another image for the same task (one with tmux for terminus-2)
            self.task.config.setdefault("environment", {})["docker_image"] = self.images[image]
            self.task.spec.environment.docker_image = self.images[image]
        cap = self.max_output if drawn is None or drawn.legacy else max(self.max_output, drawn.runtime_max_output)
        self.rt = DockerRuntime(self.task, self.workdir, cap)  # workdir None: the task's (or /workdir)
        self.done = False
        self.rt.start()
        self._start_clock()
        if drawn is not None:  # ---- harness profiles hook: the profile's session on this container
            from palingenesis.rl.envs.harness import Session

            self.session = Session(drawn, self.rt)
            kwargs = self.profile_chat_kwargs.get(
                drawn.name, self.profile_chat_kwargs.get(drawn.id, drawn.chat_template_kwargs)
            )
            self.episode_info = {"harness_profile": drawn.id,
                                 **({"chat_template_kwargs": dict(kwargs)} if kwargs else {})}  # fmt: skip
            if drawn.image_results:  # where this harness puts a tool's images (multimodal policies)
                self.episode_info["image_results"] = drawn.image_results
        try:
            self._agent_integrations()
        except BaseException:
            self.close()
            raise
        user = next((m.get("content") for m in reversed(row.get("messages") or []) if m.get("role") == "user"), None)
        instruction = user if isinstance(user, str) and user else self.task.instruction
        # the profile's conversation; None (no profile, palingenesis-default@1): the row's own, to which the MCP
        # listing and the skills are appended after a blank line (the pipeline's join)
        conversation = self.session.conversation(instruction + self.extra) if self.session is not None else None
        return (self.extra.lstrip("\n") or None) if conversation is None else conversation

    def _start_clock(self) -> None:
        if not (self.enforce_agent_timeout and self.task.harbor):
            self._deadline = None
            return
        step = self.rt.step if self.rt is not None else None
        timeout = step_timeout(self.task.spec, step, "agent") if self.task.spec.steps else self.task.agent_timeout
        self._deadline = time.monotonic() + timeout if timeout else None

    @property
    def _mcp_presentation(self) -> str:
        """How this episode presents the task's MCP servers: tools, prompt, prompt-shlex or none."""
        if self.mcp_mode == "off":
            return "none"
        profile = self.drawn
        native = profile is None or profile.legacy or profile.protocol.native
        if self.mcp_mode == "tools":
            if not native:
                raise TaskFormatError(f"mcp='tools' needs function calling; profile {profile.id} uses a text protocol")
            return "tools"
        if self.mcp_mode == "prompt":
            return "prompt"
        return "tools" if profile is None or profile.legacy else profile.mcp

    def _agent_integrations(self) -> None:
        """MCP servers and skills, as the harness's Harbor integration presents them (connected after the sandbox
        is up, before the agent's first turn)."""
        from palingenesis.rl.envs import harbor_mcp

        env = self.task.spec.environment
        self.extra = ""
        servers = list(env.mcp_servers) if self.task.harbor else []
        presentation = self._mcp_presentation if servers else "none"
        if presentation == "tools":
            user = step_user(self.task.spec, self.rt.step, "agent")
            launcher = harbor_mcp.DockerLauncher(self.rt, user, self.mcp_env, self.mcp_host_variables, _docker,
                                                 self.mcp_startup_timeout)  # fmt: skip
            naming = harbor_mcp.NAMING["claude-code" if self.drawn is None else self.drawn.mcp_naming]
            self.bridge = harbor_mcp.MCPBridge(servers, launcher, naming, self.mcp_startup_timeout,
                                               self.mcp_call_timeout, self.mcp_images)  # fmt: skip
            try:
                self.bridge.connect()
            except harbor_mcp.MCPError as e:
                raise RuntimeError(f"{self.task.name}: {e}") from None
            clash = set(self.bridge.routes) & {s["function"]["name"] for s in self._own_schemas()}
            if clash:
                raise TaskFormatError(f"{self.task.name}: MCP tool names clash with the agent's tools: {sorted(clash)}")
        elif presentation in ("prompt", "prompt-shlex"):
            self.extra += harbor_mcp.prompt_listing(servers, quoted=presentation == "prompt-shlex")
        elif servers and self.drawn is not None:
            warn_once(f"Harbor task format: harness profile {self.drawn.name} does not expose MCP servers (as in Harbor)")
        skills_on = self.skills and self.task.harbor and env.skills_dir
        if skills_on and (self.drawn is None or self.drawn.legacy or self.drawn.skills == "prompt"):
            entries = self.rt.discover_skills(env.skills_dir, step_user(self.task.spec, self.rt.step, "agent"))
            block = skills_block(entries)
            if block and self.drawn is not None and self.drawn.name == "terminus-2":
                self.extra += block  # exactly terminus-2's
            elif block:
                self.extra += SKILLS_LEAD + block

    # ---------------------------------------------------------------- sessions (harbor_steps)

    @property
    def step_count(self) -> int:
        """The task's steps (0: a single-step task)."""
        return len(self.task.spec.steps) if self.rt is not None and self.task.harbor else 0

    def step_instruction(self) -> str:
        """The current step's instruction (the task's for a single-step task)."""
        if not self.step_count:
            return self.task.instruction
        return self.task.step_instruction(self.rt.step_index)

    def begin_session(self, messages: list[dict], fresh: bool = True) -> list[dict]:
        """Start the agent session of the current step (after next_step). fresh: a new session (Harbor's default) on
        `messages` (the row's conversation): the harness's starting conversation for the step's instruction, or the
        row's messages with their last user turn replaced by it; else (continue) `messages` is the previous session's
        conversation and the instruction is appended as a new user turn. Stdio MCP servers restart (a new harness
        process spawns them anew); the agent's time limit restarts."""
        self.done = False
        self._start_clock()
        self._restart_stdio()
        instruction = self.step_instruction()
        if not fresh:
            if self.session is not None:
                self.session.done, self.session.answer = False, None
            return [*[dict(m) for m in messages], {"role": "user", "content": instruction}]
        if self.drawn is not None and not self.drawn.legacy:
            from palingenesis.rl.envs.harness import Session

            self.session = Session(self.drawn, self.rt)
            return self.session.conversation(instruction + self.extra)
        if self.drawn is not None:
            from palingenesis.rl.envs.harness import Session

            self.session = Session(self.drawn, self.rt)
        out = [dict(m) for m in messages]
        last = next((i for i in range(len(out) - 1, -1, -1) if out[i].get("role") == "user"), None)
        if last is None:
            out.append({"role": "user", "content": instruction + self.extra})
        else:
            out[last] = {**out[last], "content": instruction + self.extra}
        return out

    def _restart_stdio(self) -> None:
        """A new agent session: its stdio MCP servers start anew, as the step's agent user."""
        if self.bridge is None:
            return
        from palingenesis.rl.envs.harbor_mcp import MCPError

        launcher = getattr(self.bridge, "launcher", None)
        if hasattr(launcher, "user"):
            launcher.user = step_user(self.task.spec, self.rt.step, "agent")
        try:
            self.bridge.restart_stdio()
        except MCPError as e:
            raise RuntimeError(f"{self.task.name}: {e}") from None

    def finish_step(self, messages: list[dict] | None = None) -> tuple[dict[str, float] | None, bool]:
        """Verify the current step with the session's final message; (the step's rewards or None, whether the task
        stops: the last step, a min_reward not met, or no verifier result). A single-step task: its verification,
        and the task stops."""
        final = self._final_message(messages)
        if not self.step_count:
            try:
                rewards = self.rt.verify(final_message=final)
            except Exception as e:  # noqa: BLE001 — a broken verifier scores nothing
                logger.warning("verifier failed for %s: %s", self.task.name, e)
                rewards = None
            if rewards is not None and rewards.get("metric/verifier_failed"):
                rewards = None
            self.rt.step_results.append(rewards)
            self.rt.verifier_failed = rewards is None
            return rewards, True
        return self.rt.finish_step(final)

    def next_step(self) -> bool:
        """Prepare the next step in the same container (its files, setup.sh, healthcheck); False when it failed."""
        return self.rt.next_step() is not None

    def trial_rewards(self) -> dict[str, float]:
        """Harbor's trial reward over the steps run so far (DockerRuntime.trial_rewards; a single-step task: its
        verification), with metric/verifier_failed and metric/setup_failed when the reward is not valid."""
        if not self.step_count:
            result = self.rt.step_results[-1] if self.rt.step_results else None
            return dict(result) if result is not None else dict(FAILED)
        return self.rt.trial_rewards()

    # ---------------------------------------------------------------- tools

    def _own_schemas(self) -> list[dict]:
        if self.session is not None and not self.session.profile.legacy:  # harness profiles hook
            return self.session.tool_schemas()
        return [TOOL_SCHEMAS[n] for n in self.tool_names]

    def tool_schemas(self) -> list[dict]:
        own = self._own_schemas()
        if self.bridge is not None:
            return own + self.bridge.schemas()
        return own

    def text_actions(self, content: str) -> list[tuple[str, dict]] | None:
        """Harness profiles hook: a text protocol's actions, or a format error the harness answers (None: no action,
        the episode ends — always so without profiles)."""
        return self.session.text_actions(content) if self.session is not None else None

    def observation_text(self, results: list[tuple[str, str]]) -> str:
        if self.session is not None:  # harness profiles hook
            return self.session.observation_text(results)
        return "\n\n".join(out for _, out in results)

    @property
    def observation_notes(self) -> tuple[str, ...]:
        """The harness profile's own text in observations (regular expressions; palingenesis.rl.env)."""
        return self.session.profile.observation_notes if self.session is not None else ()

    def unknown_tool(self, name: str, arguments: dict[str, Any]) -> str | None:
        """A call of a tool the episode does not expose: the harness's own answer (or alias) under a profile; None
        (the trainer's own message) otherwise."""
        if self.session is None or self.session.profile.legacy:
            return None
        with self._tool_call():
            out = self.session.unknown_tool(name, arguments)  # harness profiles hook
        self.done = self.session.done
        return out

    @contextlib.contextmanager
    def _tool_call(self):
        """The commands of a tool call end just before the trainer stops waiting for it (tool_deadline), whatever
        timeout the policy or the harness asked for: a command still running after that would only be killed at its
        own, possibly much longer, timeout, holding a worker thread and the CPU. The deadline counts from when the
        trainer issued the call (time queued for a worker thread included) and holds for every command of the call;
        it is per thread, so parallel calls and a call the trainer gave up on keep their own. A harness's timeout
        message still quotes the timeout that was asked for, as the real harness would."""
        d = self.tool_deadline
        _TOOL_CALL.deadline = None if d is None else d - min(5.0, 0.1 * max(0.0, d - time.monotonic()))
        try:
            yield
        finally:
            _TOOL_CALL.deadline = None

    def call_tool(self, name: str, arguments: dict[str, Any]):
        with self._tool_call():
            return self._call_tool(name, arguments)

    def _call_mcp(self, name: str, arguments: dict[str, Any]):
        from palingenesis.rl.env import ToolFailed, ToolOutput
        from palingenesis.rl.envs.harbor_mcp import MCPError

        deadline = getattr(_TOOL_CALL, "deadline", None)
        timeout = None if deadline is None else max(1.0, deadline - time.monotonic())
        try:
            text, pictures, failed = self.bridge.call(name, arguments, timeout)
        except MCPError as e:
            raise ToolFailed(str(e)) from None
        if failed:
            raise ToolFailed(text or "the tool reported an error")
        return ToolOutput(text, pictures) if pictures else text

    def _call_tool(self, name: str, arguments: dict[str, Any]):
        if self._deadline is not None and time.monotonic() > self._deadline:
            self.done = True
            return "Error: the task's time limit has passed; the episode is over."
        if self.bridge is not None and name in self.bridge.routes:
            return self._call_mcp(name, arguments)
        if self.session is not None and not self.session.profile.legacy:  # harness profiles hook
            out = self.session.call_tool(name, arguments)
            self.done = self.session.done
            if self.done and self._more_steps():
                nxt = self._advance()
                if nxt is not None:
                    self.session.done = self.done = False
                    out = f"{out}\n\n{nxt}".strip()
            return out
        rt = self.rt
        if name == "submit":
            self.done = True
            if self._more_steps():
                nxt = self._advance()
                if nxt is not None:
                    self.done = False
                    return f"Submitted. {nxt}"
            return "Submitted."
        if name == "bash":
            r = rt.exec(str(arguments.get("command", "")), float(arguments.get("timeout") or 60))
            body = r.stdout + (f"\n[stderr]\n{r.stderr}" if r.stderr.strip() else "")
            return f"[exit code {r.exit_code}]\n{body}".strip()
        if name == "read_file":
            text = rt.read_file(str(arguments.get("path", "")))
            return text if text is not None else f"Error: cannot read {arguments.get('path')!r}"
        if name == "write_file":
            path = str(arguments.get("path", ""))
            p = path if path.startswith("/") else f"{rt.workdir}/{path}"
            rt.exec(f"mkdir -p {shlex.quote(str(Path(p).parent))}", 30)
            rt.put_files({p: str(arguments.get("content", ""))}, "/", as_user=True)
            return f"Wrote {p}."
        if name == "str_replace":
            path = str(arguments.get("path", ""))
            p = path if path.startswith("/") else f"{rt.workdir}/{path}"
            text = rt.read_file(p)
            if text is None:
                return f"Error: cannot read {p}"
            old = str(arguments.get("old", ""))
            n = text.count(old)
            if n != 1:
                return f"Error: the text occurs {n} times in {p}; it must occur exactly once"
            new_text = text.replace(old, str(arguments.get("new", "")))
            if new_text == text:  # a no-op edit answered "Edited" feeds edit loops
                return f"Error: old and new are identical; nothing changed in {p}"
            rt.put_files({p: new_text}, "/", as_user=True)
            return f"Edited {p}."
        return f"Error: unknown tool {name!r}"

    def _more_steps(self) -> bool:
        """One-conversation mode only: submit advances to the next step (sessions are the scenario's)."""
        rt = self.rt
        return (
            rt is not None
            and self.step_sessions == "one_trajectory"
            and not self.step_driver
            and self.task.harbor
            and bool(self.task.spec.steps)
            and not rt.step_verified
        )

    def _advance(self) -> str | None:
        """A multi-step task's submit: the current step is verified; the next one's instruction (None: the task
        stops: last step, a min_reward not met, or a setup that failed)."""
        rt = self.rt
        n = len(self.task.spec.steps)
        _, stop = rt.finish_step()
        if stop:
            return None
        instruction = rt.next_step()
        if instruction is None:
            return None
        self._restart_stdio()
        return f"Step {rt.step_index} of {n} is complete. Step {rt.step_index + 1} of {n}:\n\n{instruction}"

    # ---------------------------------------------------------------- reward

    def _final_message(self, messages: list[dict] | None) -> str | None:
        final = next((m.get("content") or "" for m in reversed(messages or []) if m.get("role") == "assistant"), None)
        if self.session is not None:  # harness profiles hook: the profile's answer rule
            final = self.session.final_message(messages)
        return final

    def get_reward(self, messages: list[dict] | None = None):
        """The verifier's reward; with the conversation (the RL pipeline passes it), the last assistant reply is given
        to the tests as /logs/agent/final_message.md."""
        rt = self.rt
        if rt is None:
            return None
        final = self._final_message(messages)
        try:
            comps = rt.verify(final_message=final)
        except Exception as e:  # noqa: BLE001 — a broken verifier scores 0 and is flagged
            logger.warning("verifier failed for %s: %s", self.task.name, e)
            comps = {"reward": 0.0, "metric/verifier_failed": 1.0}
        return self.reward_components(comps)

    def reward_components(self, comps: dict[str, float]) -> dict[str, float]:
        """A verifier result as the environment reward: the reward_key component as "reward", the others as
        metrics, and the harness profile's share and reward."""
        main = comps.get(self.reward_key, next(iter(comps.values()), 0.0))
        out = {
            "reward": float(main),
            **{(k if k.startswith("metric/") else f"metric/{k}"): v for k, v in comps.items() if k != self.reward_key},
        }
        if self.session is not None:  # harness profiles hook: the mix's share and reward per profile
            name = self.session.profile.name
            out.update({f"metric/profile/{n}": float(n == name) for n in set(self.harness.names) | {name}})
            out[f"metric/profile/{name}/reward"] = float(main)
        return out

    def close(self) -> None:
        self.session = None
        if self.bridge is not None:
            bridge, self.bridge = self.bridge, None
            try:
                bridge.close()
            except Exception:  # noqa: BLE001 — the containers go with the runtime anyway
                logger.debug("closing the MCP bridge failed", exc_info=True)
        if self.rt is not None:
            rt, self.rt = self.rt, None
            rt.stop()

    aclose = close


# ------------------------------------------------------------------ validation and external harnesses


def _oracle_harbor(rt: DockerRuntime, task: HarborTask, out: dict) -> dict[str, float]:
    """Harbor's oracle agent through every step: solve.sh, the step's tests, min_reward, the next step; the trial
    reward."""
    if not task.spec.steps:
        r = rt.run_oracle(None)
        out["oracle_exit"] = r.exit_code
        return rt.verify()
    exits = []
    while True:
        r = rt.run_oracle(rt.step)
        exits.append(r.exit_code)
        _, stop = rt.finish_step()
        if stop or rt.next_step() is None:
            break
    out["oracle_exit"] = max(exits, key=abs)
    return rt.trial_rewards()


def _nop_steps(rt: DockerRuntime, final_message: str | None) -> dict[str, float]:
    """Harbor's nop agent on a multi-step task: every step's session does nothing and is verified, until min_reward
    stops the task; the trial reward."""
    while True:
        _, stop = rt.finish_step(final_message)
        if stop or rt.next_step() is None:
            break
    return rt.trial_rewards()


def _has_oracle(task: HarborTask) -> bool:
    if (task.root / "solution" / "solve.sh").exists():
        return True
    return task.harbor and bool(task.spec.steps) and all(
        (task.root / "steps" / s.name / "solution" / "solve.sh").exists() for s in task.spec.steps
    )


def check_task(
    task_dir: str | Path,
    workdir: str | None = None,
    semantics: str = "auto",
    options: RuntimeOptions | None = None,
    max_image_bytes: int | None = None,
    errors: dict[str, str] | None = None,
) -> dict:
    """Harbor's oracle / nop check: the oracle solution (solution/solve.sh, or each step's) must pass, doing nothing
    must not. A reply-graded task's oracle reply is solution/final_message.md (given to the tests as
    /logs/agent/final_message.md, read as UTF-8, surrounding whitespace stripped like a model's reply); such a task may
    ship no solve.sh at all (the oracle is then the reply alone). A reply-graded task also runs nop with an empty final
    message ("nop_reply"), since training always writes the file: tests that pass on an empty reply must score 0 there.
    workdir: overrides the task's working directory. options: RuntimeOptions (network overrides, GPUs, ...).
    max_image_bytes: skip the task (valid None, "skipped" says why) when an image it would download is larger.
    errors: receives what went wrong per mode ("load": the task could not be read), uncut: the result keeps the first
    300 characters, and the cause of a failed docker build is at the end."""
    errors = {} if errors is None else errors
    try:
        task = HarborTask.load(task_dir, semantics)
    except (TaskFormatError, OSError, ValueError) as e:
        errors["load"] = f"{type(e).__name__}: {e}"
        return {"task": Path(task_dir).name, "valid": False, "oracle": None, "nop": None,
                "oracle_error": errors["load"][:300]}  # fmt: skip
    if options is not None:
        task.options = options
    out: dict[str, Any] = {"task": task.name}
    if task.harbor:
        out["semantics"] = "harbor"
    if max_image_bytes is not None:
        for ref in task_images(task):
            size = image_download_bytes(ref)
            if size is not None and size > max_image_bytes:
                out.update(valid=None, skipped=f"image {ref} is {size / 2**30:.1f} GiB to download")
                return out
    sol = task.root / "solution"
    reply = sol / "final_message.md"
    graded_reply = reply.exists()
    modes = ("nop", "nop_reply", "oracle") if graded_reply else ("nop", "oracle")
    for mode in modes:
        if mode == "oracle" and not _has_oracle(task) and not graded_reply:
            out["oracle"] = None  # nothing to check the tests against
            continue
        rt = DockerRuntime(task, workdir)
        try:
            rt.start()
            final = "" if mode == "nop_reply" else None
            if mode == "oracle" and graded_reply:  # reply-graded tasks: the oracle's reply
                final = reply.read_text(encoding="utf-8").strip()
            if mode == "oracle" and task.harbor:
                if graded_reply:
                    if (sol / "solve.sh").exists():
                        out["oracle_exit"] = rt.run_oracle(None).exit_code
                    rewards = rt.verify(final_message=final)
                else:
                    rewards = _oracle_harbor(rt, task, out)
                out[mode] = rewards.get("reward", 0.0)
                continue
            if mode == "oracle" and (sol / "solve.sh").exists():
                rt.put_dir(sol, "/solution")
                r = rt.exec("bash /solution/solve.sh", timeout=task.agent_timeout)
                out["oracle_exit"] = r.exit_code
            if mode != "oracle" and task.harbor and task.spec.steps:
                out[mode] = _nop_steps(rt, final).get("reward", 0.0)
                continue
            out[mode] = rt.verify(final_message=final).get("reward", 0.0)
        except Exception as e:  # noqa: BLE001
            out[mode] = None
            errors[mode] = f"{type(e).__name__}: {e}"
            out[f"{mode}_error"] = errors[mode][:300]
        finally:
            rt.stop()
    out["valid"] = (
        out.get("oracle") == 1.0
        and out.get("nop") is not None
        and out["nop"] < 1.0
        and (not graded_reply or out.get("nop_reply") == 0.0)
    )
    return out


def task_images(task: HarborTask) -> list[str]:
    """The prebuilt images a task's check would pull (agent and separate verifiers)."""
    refs = [task.spec.environment.docker_image] if task.spec.environment.docker_image else []
    for env in [task.spec.verifier.environment] + [s.verifier.environment for s in task.spec.steps]:
        if env is not None and env.docker_image:
            refs.append(env.docker_image)
    return list(dict.fromkeys(refs))


_ARCH: list[str] = []


def image_download_bytes(ref: str) -> int | None:
    """The compressed size of an image's layers for this Docker host's platform (0 when it is already present; None
    when the registry cannot say, e.g. `docker manifest` is unavailable)."""
    if _docker("image", "inspect", ref, check=False, timeout=60).returncode == 0:
        return 0
    if not _ARCH:
        r = _docker("version", "-f", "{{.Server.Arch}}", check=False, timeout=60)
        _ARCH.append(r.stdout.decode().strip() or "amd64")
    try:
        r = _docker("manifest", "inspect", "-v", ref, check=False, timeout=120)
        data = json.loads(r.stdout) if r.returncode == 0 else None
    except (ValueError, subprocess.TimeoutExpired):
        return None
    if data is None:
        return None
    entries = data if isinstance(data, list) else [data]

    def platform(e: dict) -> dict:
        return (e.get("Descriptor") or {}).get("platform") or {}

    chosen = next((e for e in entries if platform(e).get("architecture") == _ARCH[0]), entries[0] if entries else {})
    manifest = chosen.get("SchemaV2Manifest") or chosen.get("OCIManifest") or {}
    layers = manifest.get("layers") or []
    return sum(int(layer.get("size", 0)) for layer in layers) or None


def remove_images(tags: set[str]) -> list[str]:
    """Remove images (never forced: an image a container still uses stays); returns those removed."""
    removed = []
    for tag in sorted(tags):
        if _docker("image", "rm", tag, check=False, timeout=300).returncode == 0:
            removed.append(tag)
    return removed


def describe_task(task_dir: str | Path, semantics: str = "auto", options: RuntimeOptions | None = None) -> dict:
    """How a task is read and would run (pgs harbor inspect): no Docker needed."""
    task = HarborTask.load(task_dir, semantics)
    if options is not None:
        task.options = options
    spec, o = task.spec, task.options
    out: dict[str, Any] = {
        "task": task.name,
        "semantics": spec.semantics,
        "schema_version": spec.schema_version,
        "image": spec.environment.docker_image or f"build {task.build_context}",
        "workdir": task.workdir or ("/workdir" if not spec.harbor else "the image's WORKDIR"),
        "compose": (task.root / "environment" / "docker-compose.yaml").is_file(),
        "warnings": list(spec.warnings),
    }
    if task.fetched:
        out["fetched"] = {k: v for k, v in task.fetched.items() if k != "row"}
    if spec.environment.mcp_servers:
        out["mcp_servers"] = [
            {"name": s.name, "transport": s.transport,
             **({"command": shlex.join([s.command, *s.args])} if s.transport == "stdio" else {"url": s.url}),
             **({"headers": sorted(k for k, _ in s.headers)} if s.headers else {})}
            for s in spec.environment.mcp_servers
        ]  # fmt: skip
    if spec.environment.skills_dir:
        out["skills_dir"] = spec.environment.skills_dir
    phases = []
    for step in spec.steps or [None]:
        plan = network_plan(spec, step, o.agent_network, o.verifier_network)
        mode = verifier_mode(spec, step) if spec.harbor else "isolated (palingenesis: a copy of the working directory)"
        if spec.harbor and mode == SHARED and o.shared_verifier == "isolated":
            mode = "isolated (shared_verifier=isolated)"
        entry = {
            "step": step.name if step else None,
            "network": {
                "setup": plan.agent_baseline.describe(),
                "agent": plan.agent_phase.describe(),
                "verifier": plan.verifier_phase.describe(),
            },
            "agent_user": step_user(spec, step, "agent") or "image default",
            "verifier_user": step_user(spec, step, "verifier") or "image default",
            "agent_timeout_sec": step_timeout(spec, step, "agent") if spec.harbor else task.agent_timeout,
            "verifier_timeout_sec": step_timeout(spec, step, "verifier"),
            "verifier": mode,
        }
        if spec.harbor and mode == SEPARATE:
            d = verifier_definition(spec, task.root, step)
            entry["verifier_image"] = d.image or f"build {d.build_dir}"
            entry["tests"] = "baked into the image" if d.bundled_tests else "uploaded to /tests"
            entry["artifacts"] = [a.source for a in [*spec.artifacts, *(step.artifacts if step else [])]]
        phases.append(entry)
    out["phases"] = phases
    if spec.steps:
        out["reward_strategy"] = spec.reward_strategy
    return out


def _options(a) -> RuntimeOptions:
    return RuntimeOptions(
        agent_network=parse_network_override(a.agent_network),
        verifier_network=parse_network_override(a.verifier_network),
        shared_verifier=a.shared_verifier,
        allow_gpus=a.allow_gpus,
        timeout_cap=a.timeout_cap,
    )


def _reason(res: dict, errors: dict[str, str]) -> str:
    """Why a checked task is not valid, or was skipped: everything that failed, on one line."""
    if res.get("skipped"):
        return str(res["skipped"])
    modes: dict[str, list[str]] = {}  # an image that does not build fails every mode with the same error
    for mode, error in errors.items():
        modes.setdefault(error, []).append(mode)
    why = [f"{', '.join(names)}: {terminal.shorten(error, 1000)}" for error, names in modes.items()]
    if "load" not in errors:
        oracle, nop, empty = (res.get(k) for k in ("oracle", "nop", "nop_reply"))
        if oracle is None and "oracle" not in errors:
            why.append("no oracle to run (solution/solve.sh, or one in every step)")
        elif oracle is not None and oracle != 1.0:
            why.append(f"the oracle earns {oracle}, not 1.0")
        if nop is not None and nop >= 1.0:
            why.append(f"doing nothing earns {nop}")
        if empty:
            why.append(f"an empty reply earns {empty}")
    if res.get("oracle_exit"):
        why.append(f"the oracle's solve.sh exited with {res['oracle_exit']}")
    return terminal.visible("; ".join(why))


def _check_all(console: Console, dirs: list[Path], a: argparse.Namespace, options: RuntimeOptions,
               max_image_bytes: int | None) -> list[dict]:  # fmt: skip
    """check_task on every directory, results in their order. The report gets a row as soon as a task is done; with
    --json the console shows the progress only."""
    log = not terminal.is_live(console)
    replies = any((d / "solution" / "final_message.md").exists() for d in dirs)
    modes = ("oracle", "nop", "nop_reply") if replies else ("oracle", "nop")
    columns = [("", 8, "left")] if log else []
    columns += [("", 4, "left"), *(("", len(m) + 4, "left") for m in modes), ("", 7, "right"), ("", None, "left")]
    out = terminal.Rows(console, columns)

    def one(d: Path) -> tuple[dict, dict[str, str], float]:
        if log:
            terminal.timed(console, f"running: {d.name}")
        start, errors = time.monotonic(), {}
        res = check_task(d, a.workdir, a.semantics, options, max_image_bytes, errors=errors)
        return res, errors, time.monotonic() - start

    def show(d: Path, res: dict, errors: dict[str, str], seconds: float) -> None:
        word, style = ("BAD", terminal.BAD) if res["valid"] is False else ("ok", terminal.GOOD)
        word, style = ("skip", terminal.QUIET) if res.get("skipped") else (word, style)
        rewards = [f"{m}={'-' if res.get(m) is None else res[m]}" for m in modes]
        name = str(res["task"]) + ("" if res["task"] == d.name else f" ({d.name})")
        why = _reason(res, errors)
        out.row(*([f"{datetime.now():%H:%M:%S}"] if log else []), Text(word, style), *rewards,
                terminal.duration(seconds), name + (f"  {why}" if why else ""))  # fmt: skip

    if not a.json:
        terminal.title(console, "pgs harbor check", str(a.tasks_dir))
        facts = [*terminal.log_facts(console), ("Tasks", f"{len(dirs)}, {max(1, a.workers)} at a time")]
        terminal.facts(console, facts)
        console.print()
    if not dirs:
        return []
    results: dict[Path, dict] = {}
    with ThreadPoolExecutor(max(1, a.workers)) as ex, terminal.progress(
        console, "checking tasks", len(dirs), "tasks"
    ) as update:
        update(0)
        jobs = {ex.submit(one, d): d for d in dirs}
        try:
            for job in as_completed(jobs):
                res, errors, seconds = job.result()
                results[jobs[job]] = res
                if not a.json:
                    show(jobs[job], res, errors, seconds)
                update(len(results))
        except BaseException:  # Ctrl-C: do not start the tasks still waiting
            ex.shutdown(wait=False, cancel_futures=True)
            raise
    return [results[d] for d in dirs]


def _print_counts(console: Console, results: list[dict], tasks_dir: str, seconds: float) -> None:
    skipped = sum(bool(x.get("skipped")) for x in results)
    valid, bad = (sum(x["valid"] is v for x in results) for v in (True, False))
    counts = [f"{valid}/{len(results) - skipped} valid", f"{bad} BAD" if bad else "",
              f"{skipped} skipped" if skipped else "", f"in {terminal.duration(seconds)}"]  # fmt: skip
    text = ", ".join(c for c in counts if c)
    if not results:
        found = f"WARNING: Nothing was checked: no folder with a task.toml or instruction.md in {tasks_dir}"
    elif skipped == len(results):
        found = f"WARNING: Nothing was checked: every task was skipped ({text})"
    else:
        found = f"{'CRITICAL' if bad else 'OK'}: {text}"
    terminal.result(console, [found])


def main(argv: list[str] | None = None) -> int:
    ap = Parser(prog="pgs harbor", description="Harbor task directories for palingenesis RL")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def task_options(p, docker: bool = True) -> None:
        p.add_argument("--semantics", choices=("auto", "harbor", "palingenesis"), default="auto",
                       help="how task.toml is read (default: harbor when it declares a schema version or "
                            "Harbor-only fields)")  # fmt: skip
        p.add_argument("--agent-network", default=None,
                       help="replace the agent phase's network: public, no-network or allowlist:host,host")  # fmt: skip
        if docker:
            p.add_argument("--verifier-network", default=None, help="replace the verifier phase's network")
            p.add_argument("--shared-verifier", choices=("task", "isolated"), default="task",
                           help="isolated: grade shared-verifier Harbor tasks in a fresh container")  # fmt: skip
            p.add_argument("--allow-gpus", action="store_true", help="give containers the GPUs tasks request")
            p.add_argument("--timeout-cap", type=float, default=3600.0,
                           help="longest oracle / verifier run when a task sets no timeout (s)")  # fmt: skip

    c = sub.add_parser("check", help="oracle / nop check of every task directory under a folder (or one task)")
    c.add_argument("tasks_dir")
    c.add_argument("--workers", type=int, default=8, help="tasks at the same time")
    c.add_argument("--json", action="store_true")
    c.add_argument("--workdir", default=None, help="working directory when the tasks do not set [environment] workdir")
    c.add_argument("--max-image-gb", type=float, default=None,
                   help="skip tasks whose prebuilt image is larger than this to download (compressed GiB)")  # fmt: skip
    c.add_argument("--cleanup-images", action="store_true",
                   help="remove the images this run pulled or built when it ends (images in use stay)")  # fmt: skip
    task_options(c)
    r = sub.add_parser("rows", help="write training rows (task_dir + prompt) for HarborEnv")
    r.add_argument("tasks_dir")
    r.add_argument("out")
    r.add_argument("--no-system", action="store_true", help="leave the default system prompt out")
    r.add_argument("--for", dest="purpose", choices=("train", "eval"), default="train",
                   help="train (default): leave out tasks that are not for training (a benchmark canary, eval_only "
                        "metadata, fetched with --for eval); eval: keep them")  # fmt: skip
    task_options(r, docker=False)
    i = sub.add_parser("inspect", help="how a task is read: semantics, network per phase, users, verifier, images")
    i.add_argument("task_dir")
    task_options(i)
    f = sub.add_parser("fetch", help="materialise task directories from a Hub dataset inventory")
    from palingenesis.rl.envs.harbor_fetch import add_arguments

    add_arguments(f)
    a = ap.parse_args(argv if argv is not None else sys.argv[1:])
    if a.cmd == "fetch":
        from palingenesis.rl.envs.harbor_fetch import run

        return run(a)
    if a.cmd == "rows":
        rows = harbor_rows(a.tasks_dir, None if a.no_system else SYSTEM, a.semantics, a.agent_network,
                           include_restricted=a.purpose == "eval")  # fmt: skip
        with open(a.out, "w") as fh:
            fh.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        print(f"{terminal.count(len(rows), 'row')} -> {a.out}")
        return 0
    if a.cmd == "inspect":
        try:
            info = describe_task(a.task_dir, a.semantics, _options(a))
        except (FileNotFoundError, NotADirectoryError) as error:
            print(f"harbor inspect: {error}", file=sys.stderr)
            return 2
        print(json.dumps(info, indent=1, ensure_ascii=False))
        return 0
    limit = None if a.max_image_gb is None else int(a.max_image_gb * 2**30)
    dirs = task_dirs(a.tasks_dir)
    console = terminal.make_console(sys.stderr if a.json else sys.stdout)
    start = time.monotonic()
    try:
        results = _check_all(console, dirs, a, _options(a), limit)
    finally:
        if a.cleanup_images:
            removed = remove_images(set(created_images))
            print(f"removed {terminal.count(len(removed), 'image')} this run pulled or built", file=sys.stderr)
    if a.json:
        print(json.dumps(results, indent=1))
    else:
        _print_counts(console, results, a.tasks_dir, time.monotonic() - start)
    return 0 if all(x["valid"] is not False for x in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

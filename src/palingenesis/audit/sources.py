"""Where trajectories come from.

  DumpSource       an RL or on-policy distillation run's dumps (<output_dir>/rollouts, logging.dump_trajectories): what
                   the policy did while it trained. The task mix differs from step to step.
  EvalSource       `pgs eval` samples (<dir>/<task>.<mode>.samples.jsonl). With eval_tasks during training every
                   <output_dir>/eval_tasks/step_<n> is one, at step n; directories of `pgs eval` runs given in order
                   are checkpoints 0, 1, 2, ... The same items at every step: a controlled comparison, which is what
                   a 0 -> 1 flip needs to mean a learned strategy and not an easier draw.
  HarborJobSource  a Harbor job (`harbor run`): its trials, their ATIF trajectories and verifier results
                   (palingenesis.audit.harbor). Jobs given in order are checkpoints, like `pgs eval` directories.

A CheckpointSource stands for one checkpoint evaluated on a fixed set of tasks; discover numbers the ones given on the
command line.

`discover(paths)` turns the paths given to `pgs audit` into sources; registered factories
(palingenesis.audit.registry.register_source) are asked first, so a plugin can read another format.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from palingenesis.audit.registry import SOURCES, register_source
from palingenesis.audit.view import Trajectory, from_dump, from_eval_sample

logger = logging.getLogger(__name__)

_STEP_DIR = re.compile(r"step_(\d+)$")
_SAMPLES = ".samples.jsonl"


@dataclass
class Source:
    label: str
    kind: str  # rl | opd | eval_tasks | eval | ... (qualified with the run's name when an audit reads several runs)
    controlled: bool  # the same tasks at every step (evaluations), so changes across steps are the policy's
    # keyword-only, so a plugin's Source subclass can add fields without defaults
    ordinal: bool = field(default=False, kw_only=True)  # the step is a checkpoint's position, not a training step
    skipped: int = field(default=0, init=False)  # records whose adapter failed (malformed), left out (per run_audit)
    first_error: str = field(default="", init=False)

    def trajectories(self) -> Iterator[Trajectory]:
        raise NotImplementedError

    def notes(self) -> list[str]:
        """What the last reading left out or could not tell, for the report (unfinished trials, say)."""
        return []

    def _guarded(self, records: Iterable, adapt: Callable[[Any], Trajectory]) -> Iterator[Trajectory]:
        """Adapt each record; one that fails is skipped and counted (the audit says how many), never fatal."""
        for record in records:
            try:
                yield adapt(record)
            except Exception as e:  # noqa: BLE001 — a malformed record must not stop the audit
                self.skipped += 1
                if not self.first_error:
                    self.first_error = f"{type(e).__name__}: {e}"


@dataclass
class DumpSource(Source):
    directory: Path = Path()

    def trajectories(self) -> Iterator[Trajectory]:
        from palingenesis.rollouts import read_records

        index: dict[tuple, int] = {}  # records without a trajectory_id (the unversioned format) get <step>-<rank>-<n>

        def numbered() -> Iterator[dict]:
            for record in read_records(self.directory):
                if not record.get("trajectory_id"):
                    key = (record.get("step"), record.get("rank", 0))
                    n = index[key] = index.get(key, -1) + 1
                    record["trajectory_id"] = f"{key[0]}-{key[1]}-{n}"
                yield record

        yield from self._guarded(numbered(), from_dump)


@dataclass
class CheckpointSource(Source):
    """One checkpoint on a fixed task set (a `pgs eval` output, a Harbor job). `step` and `checkpoint` are set by the
    factory when the data says them (eval_tasks/step_<n>); else by discover, from the order of the paths."""

    directory: Path = Path()
    step: int | None = None
    checkpoint: str | None = None


@dataclass
class EvalSource(CheckpointSource):
    def files(self) -> list[tuple[str, str, Path]]:
        """(task, mode, file) of every samples file."""
        out = []
        for path in sorted(self.directory.glob(f"*{_SAMPLES}")):
            task, _, mode = path.name[: -len(_SAMPLES)].rpartition(".")
            if task and mode:
                out.append((task, mode, path))
        return out

    def trajectories(self) -> Iterator[Trajectory]:
        for task, mode, path in self.files():
            with open(path, encoding="utf-8") as f:
                yield from self._guarded(
                    (line for line in f if line.strip()), lambda line, t=task, m=mode: self._adapt(line, t, m)
                )

    def _adapt(self, line: str, task: str, mode: str) -> Trajectory:
        sample = json.loads(line)
        if not isinstance(sample, dict):
            raise ValueError(f"a sample is a JSON object, got {type(sample).__name__}")
        return from_eval_sample(sample, task=task, mode=mode, step=self.step, checkpoint=self.checkpoint)


def _dump_dir(path: Path) -> Path | None:
    for candidate in (path / "rollouts", path):
        if candidate.is_dir() and any(candidate.glob("step*.jsonl*")):
            return candidate
    return None


def _trainer_of(directory: Path) -> str:
    from palingenesis.rollouts import read_records

    for record in read_records(directory):
        return str(record.get("trainer") or "rl")
    return "rl"


def run_sources(path: Path) -> list[Source] | None:
    """A training run's output_dir (its dumps and its eval_tasks), or a dump directory."""
    found: list[Source] = []
    dumps = _dump_dir(path)
    if dumps is not None:
        kind = _trainer_of(dumps)
        found.append(DumpSource(label=f"{kind} dumps ({dumps})", kind=kind, controlled=False, directory=dumps))
    tasks = path / "eval_tasks"
    if tasks.is_dir():
        for step_dir in sorted(tasks.iterdir(), key=lambda p: _step_of(p) if _step_of(p) is not None else -1):
            step = _step_of(step_dir)
            if step is not None and step_dir.is_dir() and any(step_dir.glob(f"*{_SAMPLES}")):
                found.append(
                    EvalSource(
                        label=f"eval_tasks step {step} ({path})",
                        kind="eval_tasks",
                        controlled=True,
                        directory=step_dir,
                        step=step,
                        checkpoint=f"step {step}",
                    )
                )
    return found or None


def _step_of(path: Path) -> int | None:
    m = _STEP_DIR.search(path.name)
    return int(m.group(1)) if m else None


def eval_dir_source(path: Path) -> list[Source] | None:
    """The output directory of one `pgs eval` run (a checkpoint: its step is set by discover)."""
    if path.is_dir() and any(path.glob(f"*{_SAMPLES}")):
        return [EvalSource(label=f"eval {path}", kind="eval", controlled=True, directory=path)]
    return None


register_source("run", run_sources)
register_source("eval", eval_dir_source)


def _names(paths: list[Path]) -> list[str]:
    """Short names that tell the paths apart: the last part, with as many parents as needed."""
    parts = [p.resolve().parts for p in paths]
    depth = 1
    while depth < max((len(x) for x in parts), default=1):
        names = ["/".join(x[-depth:]) for x in parts]
        if len(set(names)) == len(names):
            return names
        depth += 1
    return [str(Path(*x)) for x in parts]  # full paths (distinct paths always differ somewhere)


def discover(paths: list[str | Path]) -> list[Source]:
    """The sources of the paths given to `pgs audit`, in order.

    - Standalone checkpoints (`pgs eval` directories, kind "eval"; Harbor jobs, kind "harbor") are compared on one
      axis: a directory named step_<n> (or ending so) is at step n when all of them are; otherwise they are 0, 1,
      2, ... in the order given (ordinal: --since / --until do not apply to them). Each is labelled by a name that
      tells it apart from the others (two directories named "eval" stay two checkpoints).
    - A training run's dumps and eval_tasks keep their kinds (rl, opd, eval_tasks); with several runs in one audit,
      each run's kinds are qualified with its name (rl@run_a, rl@run_b), so their steps, trends and tasks never mix.
    """
    from palingenesis.audit.registry import load_builtins

    load_builtins()  # the built-in factories (Harbor jobs among them) register themselves on import
    per_path: list[tuple[Path, list[Source]]] = []
    resolved = [Path(raw).resolve() for raw in paths]
    if len(set(resolved)) < len(resolved):
        raise ValueError("audit: a path is given twice (it would be compared with itself)")
    for raw in paths:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"audit: {path} does not exist")
        for _, factory in reversed(list(SOURCES.items())):  # plugins (registered last) are asked first
            found = factory(path)
            if found:
                per_path.append((path, found))
                break
        else:
            raise ValueError(
                f"audit: nothing to read in {path} (expected a run's output_dir with rollouts/ or eval_tasks/, a "
                f"rollouts/ directory, a `pgs eval` output with *{_SAMPLES} files, or a Harbor job: a folder of "
                "trials with result.json)"
            )
    names = dict(zip([p for p, _ in per_path], _names([p for p, _ in per_path])))
    checkpoints = [s for _, found in per_path for s in found if isinstance(s, CheckpointSource) and s.step is None]
    directories = list(dict.fromkeys(s.directory for s in checkpoints))  # a job split by agent: one directory
    short = dict(zip(directories, _names(directories)))
    for source in checkpoints:
        label = short[source.directory]
        if source.checkpoint:  # the factory's own part of the name (a Harbor job's agent and model)
            label = f"{label} {source.checkpoint}"
        source.checkpoint = label
        source.label = f"{source.kind} {label}"
    steps = [_step_of(source.directory) for source in checkpoints]
    if all(step is not None for step in steps) and len(set(steps)) == len(steps):
        for source, step in zip(checkpoints, steps):
            source.step = step
    else:
        for n, source in enumerate(checkpoints):
            source.step, source.ordinal = n, True
    standalone = {id(s) for s in checkpoints}
    runs = [path for path, found in per_path if any(id(s) not in standalone for s in found)]
    if len(runs) > 1:
        for path, found in per_path:
            for source in found:
                if path in runs and id(source) not in standalone:
                    source.kind = f"{source.kind}@{names[path]}"
    return [source for _, found in per_path for source in found]

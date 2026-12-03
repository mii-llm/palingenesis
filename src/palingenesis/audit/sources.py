"""Where trajectories come from.

  DumpSource       an RL or on-policy distillation run's dumps (<output_dir>/rollouts, logging.dump_trajectories): what
                   the policy did while it trained. The task mix differs from step to step.
  EvalSource       `pgs eval` samples (<dir>/<task>.<mode>.samples.jsonl). With eval_tasks during training every
                   <output_dir>/eval_tasks/step_<n> is one, at step n; directories of `pgs eval` runs given in order
                   are checkpoints 0, 1, 2, ... The same items at every step: a controlled comparison, which is what
                   a 0 -> 1 flip needs to mean a learned strategy and not an easier draw.

`discover(paths)` turns the paths given to `pgs audit` into sources; registered factories
(palingenesis.audit.registry.register_source) are asked first, so a plugin can read another format.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from palingenesis.audit.registry import SOURCES, register_source
from palingenesis.audit.view import Trajectory, from_dump, from_eval_sample

logger = logging.getLogger(__name__)

_STEP_DIR = re.compile(r"step_(\d+)$")
_SAMPLES = ".samples.jsonl"


@dataclass
class Source:
    label: str
    kind: str  # rl | opd | eval | ...
    controlled: bool  # the same tasks at every step (evaluations), so changes across steps are the policy's

    def trajectories(self) -> Iterator[Trajectory]:
        raise NotImplementedError


@dataclass
class DumpSource(Source):
    directory: Path = Path()

    def trajectories(self) -> Iterator[Trajectory]:
        from palingenesis.rollouts import read_records

        index: dict[tuple, int] = {}  # records without a trajectory_id (the unversioned format) get <step>-<rank>-<n>
        for record in read_records(self.directory):
            if not record.get("trajectory_id"):
                key = (record.get("step"), record.get("rank", 0))
                n = index[key] = index.get(key, -1) + 1
                record["trajectory_id"] = f"{key[0]}-{key[1]}-{n}"
            yield from_dump(record)


@dataclass
class EvalSource(Source):
    directory: Path = Path()
    step: int | None = None
    checkpoint: str | None = None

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
                for line in f:
                    try:
                        sample = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(sample, dict):
                        yield from_eval_sample(sample, task=task, mode=mode, step=self.step, checkpoint=self.checkpoint)


def _dump_dir(path: Path) -> Path | None:
    for candidate in (path / "rollouts", path):
        if candidate.is_dir() and any(candidate.glob("step*.jsonl*")):
            return candidate
    return None


def _trainer_of(directory: Path) -> str:
    from palingenesis.rollouts import read_records

    for record in read_records(directory):
        return record.get("trainer", "rl")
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
        for step_dir in sorted(
            tasks.iterdir(), key=lambda p: int(m.group(1)) if (m := _STEP_DIR.match(p.name)) else -1
        ):
            m = _STEP_DIR.match(step_dir.name)
            if m and step_dir.is_dir() and any(step_dir.glob(f"*{_SAMPLES}")):
                step = int(m.group(1))
                found.append(
                    EvalSource(
                        label=f"eval_tasks step {step}", kind="eval", controlled=True, directory=step_dir, step=step
                    )
                )
    return found or None


def eval_dir_source(path: Path) -> list[Source] | None:
    """The output directory of one `pgs eval` run."""
    if path.is_dir() and any(path.glob(f"*{_SAMPLES}")):
        return [EvalSource(label=f"eval {path}", kind="eval", controlled=True, directory=path, checkpoint=path.name)]
    return None


register_source("run", run_sources)
register_source("eval", eval_dir_source)


def discover(paths: list[str | Path]) -> list[Source]:
    """The sources of the paths given to `pgs audit`, in order. Standalone `pgs eval` directories without a step are
    checkpoints: the n-th such directory gets step n, so flips compare them in the order given."""
    sources: list[Source] = []
    for raw in paths:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"audit: {path} does not exist")
        for name, factory in reversed(list(SOURCES.items())):  # plugins (registered last) are asked first
            found = factory(path)
            if found:
                sources.extend(found)
                break
        else:
            raise ValueError(
                f"audit: nothing to read in {path} (expected a run's output_dir with rollouts/ or eval_tasks/, a "
                f"rollouts/ directory, or a `pgs eval` output with *{_SAMPLES} files)"
            )
    ordinal = 0
    for source in sources:
        if isinstance(source, EvalSource) and source.step is None:
            source.step = ordinal
            ordinal += 1
    return sources

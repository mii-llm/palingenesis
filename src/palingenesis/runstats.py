"""What a trainer's numbers are worth: the error of an evaluation and of its change, averages over an interval, how many
updates were clipped, where the time went, and what is needed to reproduce the run.

Nothing here touches the model or adds a synchronisation: it keeps sums that the trainers already have."""

import dataclasses
import hashlib
import json
import math
import platform
import shlex
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

Units = Sequence[tuple[float, float]]  # (sum of the loss, tokens) of each batch, or (loss, 1) of each pair or prompt


def _ratio_error(residuals: Sequence[float], total: float) -> float | None:
    """The standard error of a ratio of sums over independent units (linearised)."""
    n = len(residuals)
    if n < 2 or total <= 0:
        return None
    error = math.sqrt(n / (n - 1) * sum(r * r for r in residuals)) / total
    return error if error > 1e-12 else 0.0  # units all alike, up to rounding


def mean_error(units: Units) -> tuple[float, float | None]:
    """The mean per token over all units, and its standard error with the unit as what was sampled."""
    total = sum(n for _, n in units)
    if total <= 0:
        return math.nan, None
    mean = sum(loss for loss, _ in units) / total
    return mean, _ratio_error([loss - mean * n for loss, n in units], total)


def share_error(share: float, n: int) -> float:
    """The standard error of a share of n independent items."""
    return math.sqrt(share * (1 - share) / (n - 1)) if n > 1 else math.nan


def change_error(new: Units, old: Units) -> tuple[float, float | None] | None:
    """new - old on the same units, and its standard error: far smaller than that of either mean, because what makes a
    row hard is the same both times. None when the units are not the same ones."""
    if len(new) != len(old) or not new or any(a[1] != b[1] for a, b in zip(new, old)):
        return None
    return mean_error([(a[0] - b[0], a[1]) for a, b in zip(new, old)])


class Evaluations:
    """The evaluations of a run on fixed rows: `add` returns what the last one adds to its mean. Several sources: the
    score is their weighted sum, and so is its error."""

    def __init__(self):
        self._kept: dict[str, tuple[int, list[tuple[float, Units]]]] = {}  # "last", "best": step, (weight, units)
        self._best = math.inf

    def add(self, step: int, sources: list[tuple[float, Units]]) -> dict[str, float]:
        if not sources or any(not units for _, units in sources):
            return {}
        found: dict[str, float] = {}
        errors = [mean_error(units)[1] for _, units in sources]
        if None not in errors:
            found["se"] = math.sqrt(sum((w * e) ** 2 for (w, _), e in zip(sources, errors)))
        if "last" in self._kept and (change := self._change(sources, self._kept["last"][1])):
            found["change"], found["change_se"] = change
        score = sum(w * mean_error(units)[0] for w, units in sources)
        self._kept["last"] = step, sources
        if score < self._best:
            self._best, self._kept["best"] = score, (step, sources)
        return found

    @staticmethod
    def _change(new, old) -> tuple[float, float] | None:
        parts = [change_error(a, b) for (_, a), (_, b) in zip(new, old)] if len(new) == len(old) else []
        if not parts or any(p is None or p[1] is None for p in parts):
            return None
        weights = [w for w, _ in new]
        return (sum(w * p[0] for w, p in zip(weights, parts)),
                math.sqrt(sum((w * p[1]) ** 2 for w, p in zip(weights, parts))))  # fmt: skip

    def last_against_best(self) -> str:
        """`+0.0027 ± 0.0031 against the best (step 300): no clear difference`; empty when the last is the best."""
        if "best" not in self._kept or self._kept["best"][0] == self._kept["last"][0]:
            return ""
        step, best = self._kept["best"]
        change = self._change(self._kept["last"][1], best)
        if change is None:
            return ""
        return f"{describe_change(*change)} against the best (step {step:,}), same rows"


class HeldOut:
    """The held-out evaluations of an RL run, on the same prompts each time: every one is written to
    <folder>/step_<n>.jsonl (`pgs compare` reads two of them), and is compared with the first and the best prompt by
    prompt. `resumed`: the first is read back from the folder, so that the change is since the start of the run."""

    def __init__(self, folder: Path | None, resumed: bool = False):
        self.folder = folder
        self._runs: dict[int, dict[str, float]] = {}  # step -> prompt id -> its mean score: the first, best and last
        self.first = self.best = self.last = -1
        if resumed and folder is not None:
            found = sorted((int(p.stem[5:]), p) for p in folder.glob("step_*.jsonl") if p.stem[5:].isdigit())
            for step, path in found[:1]:
                try:
                    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
                    scores = {row["id"]: sum(row["scores"]) / len(row["scores"]) for row in rows if row.get("scores")}
                    if scores:
                        self._keep(step, scores)
                except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
                    pass  # the change is then since the first evaluation of this process

    def _keep(self, step: int, scores: dict[str, float]) -> None:
        self._runs[step], self.last = scores, step
        self.first = step if self.first < 0 else self.first
        if self.best < 0 or self.mean(step) > self.mean(self.best):
            self.best = step
        self._runs = {s: self._runs[s] for s in {self.first, self.best, self.last}}

    def mean(self, step: int) -> float:
        return sum(self._runs[step].values()) / len(self._runs[step])

    def change(self, since: int) -> tuple[float, float, int] | None:
        """(mean difference, its standard error, prompts) of the last evaluation against the one of step `since`."""
        old, new = self._runs[since], self._runs[self.last]
        both = [name for name in new if name in old]
        mean, error = mean_error([(new[name] - old[name], 1) for name in both])
        return None if error is None else (mean, error, len(both))

    def add(self, step: int, results: list[dict], threshold: float) -> dict[str, float]:
        """results: {"id", "scores", ...} per prompt. The metrics that say what the mean reward is worth."""
        rows, seen = [], {}
        for row in results:
            seen[row["id"]] = n = seen.get(row["id"], 0) + 1
            if row.get("scores"):
                rows.append({**row, "id": row["id"] if n == 1 else f"{row['id']}-{n}"})
        if not rows:
            return {}
        self._keep(step, {row["id"]: sum(row["scores"]) / len(row["scores"]) for row in rows})
        if self.folder is not None:
            try:
                self.folder.mkdir(parents=True, exist_ok=True)
                text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
                (self.folder / f"step_{step}.jsonl").write_text(text, encoding="utf-8")
            except OSError:
                pass  # the numbers are in the log; a full disk must not end the training
        passed = [sum(s >= threshold for s in row["scores"]) / len(row["scores"]) for row in rows]
        out = {"n": float(len(rows)), "pass@1": sum(passed) / len(passed)}
        if (error := mean_error([(score, 1) for score in self._runs[step].values()])[1]) is not None:
            out["reward_se"] = error
        if self.first != step and (change := self.change(self.first)):
            out["reward_change"], out["reward_change_se"], _ = change
        return out

    def describe(self) -> list[tuple[str, str]]:
        """The rows of the end summary; none before the second evaluation."""
        if self.first == self.last or not (change := self.change(self.first)):
            return []
        text = f"{describe_change(*change[:2], digits=3)}, {change[2]:,} prompts, step {self.last:,} against {self.first:,}"
        rows = [("change", text)]
        if self.best != self.last and (against := self.change(self.best)):
            what = describe_change(*against[:2], digits=3)
            rows.append(("best", f"{self.mean(self.best):.3g} at step {self.best:,}; the last against it: {what}"))
        return rows

    def compare(self) -> str:
        """The command that compares the last evaluation with the first in full; empty when there is one only."""
        if self.folder is None or self.first == self.last:
            return ""
        files = [str(self.folder / f"step_{step}.jsonl") for step in (self.first, self.last)]
        return shlex.join(["pgs", "compare", *files])


def describe_change(change: float, error: float, digits: int = 4) -> str:
    """The change with its 95% margin and what it supports."""
    margin = 1.96 * error
    clear = "a clear change" if abs(change) > margin else "no clear change"
    return f"{change:+.{digits}f} ± {margin:.{digits}f} (95%): {clear}"


class Window:
    """Values of single steps since the last look. Tensors are read together, so there is one wait for the GPU."""

    def __init__(self, limit: int = 64):
        self.sum, self.steps, self._waiting, self._limit = 0.0, 0, [], limit

    def add(self, value: float, tensors: Iterable = ()) -> None:
        """One step: its value, and the parts of it that are still on the GPU."""
        self.sum += value
        self.steps += 1
        self._waiting += tensors
        if len(self._waiting) >= self._limit:
            self.flush()

    def flush(self) -> None:
        if self._waiting:
            import torch

            self.sum += float(torch.stack([t.detach().float() for t in self._waiting]).sum())
            self._waiting = []

    def take(self) -> tuple[float, int]:
        """(sum over the steps, how many), and start again."""
        self.flush()
        taken, self.sum, self.steps = (self.sum, self.steps), 0.0, 0
        return taken


class Ends:
    """A value at the two ends of a run: means of the first and last logged steps, which single steps cannot replace."""

    def __init__(self, share: float = 0.1, least: int = 5, most: int = 50):
        self._values: list[tuple[int, float]] = []
        self._share, self._least, self._most = share, least, most

    def add(self, step: int, value: float) -> None:
        if math.isfinite(value):
            self._values.append((step, value))

    def describe(self) -> str:
        """`2.3312 ± 0.0410 (20 logged steps, 1 to 20) -> 1.6950 ± 0.0270 (20, 481 to 500)`; empty when too short."""
        n = min(self._most, max(self._least, int(len(self._values) * self._share)))
        if len(self._values) < 2 * n:
            return ""

        def end(rows, noun: str) -> str:
            values = [v for _, v in rows]
            mean = sum(values) / n
            margin = 1.96 * math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n)
            return f"{mean:.4f} ± {margin:.4f} ({noun}, {rows[0][0]:,} to {rows[-1][0]:,})"

        return f"{end(self._values[:n], f'{n} logged steps')} -> {end(self._values[-n:], str(n))}"


class Updates:
    """The gradient norms before clipping: how often the limit cut an update, over the run and since the last look."""

    def __init__(self, limit: float):
        self.limit = limit
        self._recent: deque[float] = deque(maxlen=5000)
        self.seen = self.clipped = self.skipped = 0
        self._before = (0, 0, 0)

    def add(self, norm: float | None, skipped: bool = False) -> None:
        """norm: None when it was not read from the GPU at this step."""
        self.skipped += skipped
        if norm is None:
            return
        self.seen += 1
        self.clipped += bool(self.limit > 0 and norm > self.limit)
        if math.isfinite(norm):
            self._recent.append(norm)

    def _text(self, seen: int, clipped: int, skipped: int) -> str:
        said = [f"{clipped:,} of {seen:,} updates clipped at {self.limit:g}"] if self.limit > 0 and seen else []
        return ", ".join([*said, *([f"{skipped:,} skipped as spikes"] if skipped else [])])

    def since(self) -> str:
        """What happened since the last call, with the median norm: `63 of 100 updates clipped at 1, median norm 1.21`."""
        now = self.seen, self.clipped, self.skipped
        new = [a - b for a, b in zip(now, self._before)]
        self._before = now
        recent = sorted(self._recent)
        self._recent.clear()
        norm = (
            f"norm median {recent[len(recent) // 2]:.3g}, 95% under {recent[int(0.95 * (len(recent) - 1))]:.3g}"
            if recent
            else ""
        )
        return ", ".join(filter(None, [self._text(*new), norm]))

    def total(self) -> str:
        return self._text(self.seen, self.clipped, self.skipped)


class Spent:
    """Where the time of a run goes: `add("evaluation", seconds)`."""

    def __init__(self):
        self.seconds: dict[str, float] = {}

    def add(self, what: str, seconds: float) -> None:
        self.seconds[what] = self.seconds.get(what, 0.0) + seconds

    def waits(self, stream: Iterable, what: str) -> Iterator:
        """The items of `stream`; the time spent waiting for each is `what`."""
        import time

        items = iter(stream)
        while True:
            start = time.perf_counter()
            try:
                item = next(items)
            except StopIteration:
                return
            finally:
                self.add(what, time.perf_counter() - start)
            yield item

    def describe(self, total: float, rest: str) -> str:
        """`94% steps, 3% evaluation, 2% checkpoints, 1% waiting for data` of `total` seconds."""
        if total <= 0:
            return ""
        known = {k: v / total for k, v in self.seconds.items()}
        parts = {rest: max(0.0, 1.0 - sum(known.values())), **known}
        return ", ".join(f"{share:.0%} {k}" if share >= 0.01 or not share else f"under 1% {k}"
                         for k, share in sorted(parts.items(), key=lambda kv: -kv[1]))  # fmt: skip


# ── what it takes to run it again ─────────────────────────────────────────────


def _flat(value: Any, name: str = "") -> dict[str, Any]:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            k: v
            for f in dataclasses.fields(value)
            for k, v in _flat(getattr(value, f.name), f"{name}.{f.name}" if name else f.name).items()
        }
    return {name: value}


def _plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): "(hidden)" if _secret(str(k)) and v else _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set):
        return [_plain(v) for v in value]
    return value if isinstance(value, str | int | float | bool | None) else str(value)


def _secret(name: str) -> bool:
    last = name.lower().rpartition(".")[2]
    return last.endswith(("api_key", "password", "secret", "access_token", "hf_token")) or last in ("key", "token")


def changed_options(config: Any) -> list[str]:
    """`section.option=value` of every option that is not the default: what two logs are compared by."""
    default = _flat(type(config)())
    found = []
    for name, value in _flat(config).items():
        if value != default.get(name):
            if _secret(name):
                shown = "(hidden)"
            else:
                shown = json.dumps(_plain(value), ensure_ascii=False, sort_keys=True)
                if isinstance(value, str):
                    shown = shown.strip('"')
                if len(shown) > 200:
                    shown = f"{shown[:90]} ... {shown[-40:]} ({len(shown):,} chars)"
            found.append(f"{name}={shown}")
    return found


def save_config(config: Any, path: Path) -> str:
    """The config as it was resolved (file, overrides, defaults) in `path`; a short hash of its content."""
    text = json.dumps(_plain(config), indent=2, ensure_ascii=False, sort_keys=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def config_facts(config: Any, path: Path | None) -> list[tuple[str, str]]:
    """The `run:` rows that name the config. A folder that cannot be written is said, not raised."""
    changed = changed_options(config)
    if path is None:
        where = "not written (no output directory)"
    else:
        try:
            where = f"{path} (sha {save_config(config, path)})"
        except OSError as error:
            where = f"not written: {error}"
    return [("config", where), ("options", f"{len(changed)} not the default: {', '.join(changed) or '-'}")]


def file_fact(path: str) -> str:
    """` (2.1 MB, sha 9b1f0a77)` of a local file, to tell two data files with one name apart; empty for another name.
    Above 256 MB only the size: hashing it would hold the start back."""
    file = Path(path)
    if not path or not file.is_file():
        return ""
    size = file.stat().st_size
    shown = f"{size / 1e6:,.1f} MB" if size >= 1e5 else f"{size:,} bytes"
    if size > 256e6:
        return f" ({shown})"
    return f" ({shown}, sha {hashlib.sha256(file.read_bytes()).hexdigest()[:8]})"


def versions_fact() -> str:
    """The versions a result depends on, and the GPUs."""
    from importlib import metadata

    import torch

    said = [f"torch {torch.__version__}"]
    for name in ("transformers", "vllm", "sglang"):
        try:
            said.append(f"{name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            pass
    said.append(f"Python {platform.python_version()}")
    if torch.cuda.is_available():
        try:
            gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
            said.append(f"{gpu.name} {gpu.total_memory / 2**30:.0f} GiB")
        except (RuntimeError, AssertionError) as error:  # a line of the log: the run says itself what is wrong
            said.append(f"GPU not readable ({str(error).splitlines()[0]})")
    from palingenesis.cli import _commit

    commit = _commit(Path(__file__).resolve().parent)
    return ", ".join([*said, *([f"commit {commit}"] if commit != "unknown" else [])])

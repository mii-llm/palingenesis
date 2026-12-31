#!/usr/bin/env python3
"""The fastest memory settings of a training config that fit a GPU memory budget, measured.

Usage:
    pgs fit configs/long_context.yaml                 # budget: this GPU
    pgs fit configs/long_context.yaml --gpu 40        # budget: 40 GiB
    pgs fit my.yaml --first-fit                       # stop at the first setting that fits

Long sequences are bounded by activation memory, and the settings that lower it cost
speed: activation checkpointing (none -> selective -> full) recomputes part or all of
every layer in the backward, activation offload (memory.activation_offload) moves what
the layers save to host memory over PCIe, and SeCO (memory.seco) runs the sequence
chunk by chunk.
Which one is the fastest that still fits depends on the model, the sequence length and
the GPU, so this tool measures: for each setting, the real trainer runs a few optimizer
steps on worst-case rows (every row at data.max_seq_length, as `pgs profile --measure`
does) in its own process, and reports the peak allocated memory and the throughput. The
recommendation is the fastest setting whose peak stays under the budget; the summary also names the settings
that give up speed for memory.

Exit code 0 when a setting fits, 1 when none does, 2 for a mistake in the command or the config, 130 when interrupted.
"""

import copy
import json
import re
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field

import yaml
from rich.console import Console
from rich.text import Text

from palingenesis import terminal
from palingenesis.agent_tooling import _args
from palingenesis.config import Config, ConfigError

RESULT_PREFIX = "FIT_RESULT "
SECO_CHUNKS = (8192, 4096, 2048, 1024)
SAME_SPEED = 0.95  # one step is timed: speeds this close are not in order
# "Balanced" in the summary: at least this share of the fastest setting's speed, at most this share of its peak
BALANCED_SPEED, BALANCED_PEAK = 0.9, 0.9


@dataclass
class Candidate:
    """One memory setting: its overrides of the config as `section.option` -> value."""

    name: str
    overrides: dict[str, object] = field(default_factory=dict)
    skipped: str = ""  # why it is not measured (a combination the config refuses)
    result: dict | None = None
    label: str = ""  # what the report calls it

    def flags(self) -> list[str]:
        """The overrides as command-line options of `pgs train`."""
        out: list[str] = []
        for key, value in self.overrides.items():
            out += [f"--{key}", str(value).lower() if isinstance(value, bool) else str(value)]
        return out

    @property
    def peak_gb(self) -> float | None:
        return self.result.get("measured_peak_gb") if self.result else None

    @property
    def tokens_per_sec(self) -> float | None:
        return self.result.get("tokens_per_sec") if self.result else None

    def fits(self, limit_gb: float) -> bool:
        return self.peak_gb is not None and self.peak_gb <= limit_gb


def apply_overrides(config: Config, overrides: dict[str, object]) -> Config:
    """A copy of `config` with the overrides set."""
    out = copy.deepcopy(config)
    for key, value in overrides.items():
        section, option = key.split(".", 1)
        setattr(getattr(out, section), option, value)
    return out


def describe(config: Config) -> str:
    """The memory settings of a config in words."""
    memory = config.memory
    if memory.seco:
        text = f"SeCO, {memory.seco_chunk_size}-token chunks" + (" + K/V offload" if memory.seco_kv_offload else "")
    else:
        mode = config.train.gradient_checkpointing
        text = f"{'no' if mode == 'none' else mode} checkpointing"
    if memory.activation_offload:
        text += " + activation offload"
    return text + (" + CPU offload" if config.parallel.cpu_offload else "")


def candidates(config: Config, *, unified_memory: bool = False) -> list[Candidate]:
    """The settings to measure, from the one expected to be fastest to the most frugal: the config as it is,
    the three activation-checkpointing modes, the same with activation offload, then SeCO at decreasing chunk
    sizes and with its K/V cache offloaded, then full checkpointing with parameters, gradients and optimizer state
    offloaded to the CPU. Settings the config cannot take (SeCO with DPO, ...) are listed as skipped.

    On unified-memory GPUs (e.g. DGX Spark / GB10), host-RAM offload draws from the same physical RAM pool
    while hiding memory from CUDA's peak counter: those candidates are marked skipped so `pgs fit` never
    recommends a setting that wastes bandwidth or triggers an OS OOM kill."""
    out = [Candidate("as configured")]
    seco_on = config.memory.seco
    offload_on = config.memory.activation_offload
    for mode in ("none", "selective", "full"):
        if seco_on or offload_on or mode != config.train.gradient_checkpointing:
            overrides: dict[str, object] = {"train.gradient_checkpointing": mode}
            if seco_on:
                overrides["memory.seco"] = False
            if offload_on:
                overrides["memory.activation_offload"] = False
            out.append(Candidate(f"{mode} checkpointing", overrides))
    for mode in ("none", "selective", "full"):
        if offload_on and not seco_on and mode == config.train.gradient_checkpointing:
            continue  # the config as it is
        overrides = {"train.gradient_checkpointing": mode, "memory.activation_offload": True}
        if seco_on:
            overrides["memory.seco"] = False
        out.append(Candidate(f"{mode} checkpointing, activations offloaded", overrides))
    chunks = [c for c in SECO_CHUNKS if c < config.data.max_seq_length]
    for chunk in chunks:
        if seco_on and chunk == config.memory.seco_chunk_size and not config.memory.seco_kv_offload:
            continue  # the config as it is
        out.append(
            Candidate(
                f"SeCO, {chunk}-token chunks",
                {
                    "memory.seco": True,
                    "memory.seco_chunk_size": chunk,
                    "memory.seco_kv_offload": False,
                    "memory.activation_offload": False,
                    "parallel.cpu_offload": False,
                },
            )
        )
    if chunks:
        out.append(
            Candidate(
                f"SeCO, {chunks[-1]}-token chunks, K/V offloaded",
                {
                    "memory.seco": True,
                    "memory.seco_chunk_size": chunks[-1],
                    "memory.seco_kv_offload": True,
                    "memory.activation_offload": False,
                    "parallel.cpu_offload": False,
                },
            )
        )
    if not config.parallel.cpu_offload:
        # the most frugal: parameters, gradients and optimizer state in host memory (FSDP2's offload, one GPU too)
        out.append(
            Candidate(
                "full checkpointing, CPU offload",
                {
                    "train.gradient_checkpointing": "full",
                    "memory.seco": False,
                    "memory.activation_offload": False,
                    "parallel.cpu_offload": True,
                },
            )
        )
    for c in out:
        try:
            merged = apply_overrides(config, c.overrides)
            c.label = describe(merged) if c.overrides else f"as configured ({describe(merged)})"
            merged.validate()
            if unified_memory and (
                merged.memory.activation_offload is True
                or (merged.memory.seco and merged.memory.seco_kv_offload)
                or merged.parallel.cpu_offload
            ):
                c.skipped = "unified memory: host-RAM offload draws from the same memory pool"
        except ConfigError as e:
            lines = [line.strip(" ✗") for line in str(e).splitlines()[1:]]
            c.skipped = lines[0] if lines else str(e)
    return out


def recommend(measured: list[Candidate], limit_gb: float) -> Candidate | None:
    """The fastest candidate whose peak is within the limit (None when none fits)."""
    fitting = [c for c in measured if c.fits(limit_gb) and c.tokens_per_sec]
    return max(fitting, key=lambda c: c.tokens_per_sec) if fitting else None


def balanced(measured: list[Candidate], limit_gb: float, best: Candidate) -> Candidate | None:
    """The setting with the lowest peak among those nearly as fast as `best`, when it saves enough to matter."""
    near = [
        c
        for c in measured
        if c.fits(limit_gb)
        and (c.tokens_per_sec or 0) >= BALANCED_SPEED * best.tokens_per_sec
        and c.peak_gb <= BALANCED_PEAK * best.peak_gb
    ]
    return min(near, key=lambda c: (c.peak_gb, -c.tokens_per_sec)) if near else None


def smallest(measured: list[Candidate], limit_gb: float, than: Candidate) -> Candidate | None:
    """The setting with the lowest peak, when it is clearly below that of `than`."""
    fitting = [c for c in measured if c.fits(limit_gb) and c.tokens_per_sec]
    least = min(fitting, key=lambda c: (c.peak_gb, -c.tokens_per_sec))
    return least if least.peak_gb <= BALANCED_PEAK * than.peak_gb else None


def measure_command(config_path: str, extra_args: list[str], candidate: Candidate, steps: int) -> list[str]:
    """The command that measures one candidate."""
    return [
        sys.executable,
        "-m",
        "palingenesis.agent_tooling.fit_memory",
        "--config",
        config_path,
        "--measure-one",
        "--steps",
        str(steps),
        *extra_args,
        *candidate.flags(),
    ]


def measure_in_subprocess(config_path: str, extra_args: list[str], candidate: Candidate, steps: int) -> dict:
    """Measure one candidate in its own process: an out-of-memory error ends that process only, and every
    candidate starts from an empty allocator."""
    proc = subprocess.run(measure_command(config_path, extra_args, candidate, steps), capture_output=True, text=True)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX) :])
    tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["no output"]
    return {"error": f"exit code {proc.returncode}: {tail[0][:200]}"}


def _measure_one(config: Config, steps: int) -> dict:
    """In the child process: the peak and throughput of this config, or why it did not run."""
    import torch

    from palingenesis.agent_tooling.profile_memory import measure_memory

    try:
        return measure_memory(config, steps=steps)
    except torch.OutOfMemoryError:
        return {"oom": True, "gpu_total_gb": torch.cuda.get_device_properties(0).total_memory / 2**30}
    except Exception as e:  # noqa: BLE001 - reported per candidate; the others still run
        return {"error": f"{type(e).__name__}: {str(e)[:200]}"}


def explain(error: str) -> str:
    """An error for the report: names the signal that killed the process, whose last line of output need not be the
    cause. The JSON keeps the error as it is."""
    match = re.match(r"exit code -(\d+): (.*)", error, re.DOTALL)
    if not match:
        return error
    number, tail = int(match[1]), match[2]
    try:
        name = signal.Signals(number).name
    except ValueError:
        name = f"signal {number}"
    hint = " (sent by the system when the host runs out of memory)" if name == "SIGKILL" else ""
    return f"exit code -{number}: killed by {name}{hint}; its last output: {tail}"


class TimeLeft(str):
    """What activity() shows beside its clock: in a log the estimate when the setting starts, on a terminal, which
    formats it at every redraw, what is left of it by then."""

    def __new__(cls, seconds: float, after: float):
        """seconds: for this setting and the rest; after: for the rest only, which is left however long this one runs."""
        self = super().__new__(cls, f"about {terminal.duration(seconds)} left")
        self.end, self.after = time.perf_counter() + seconds, after
        return self

    def __format__(self, spec: str) -> str:
        left = max(self.end - time.perf_counter(), self.after)
        return f"about {terminal.duration(left)} left" if left > 0 else ""


class Report:
    """The report of a run, printed while it is measured."""

    def __init__(self, console: Console, cands: list[Candidate], limit_gb: float):
        self.console, self.cands, self.limit_gb = console, cands, limit_gb
        self.last_reason = ""
        self.seconds: dict[str, float] = {}  # what each setting took
        self.log = not terminal.is_live(console)  # a line in words per setting, then all of them in one table
        label = max(len(c.label or c.name) for c in cands)
        # In a log and on a wide terminal also the position, the time and the speed against the config's
        self.wide = not terminal.is_terminal(console) or console.width >= label + 65
        if not self.wide:
            label = max(16, min(label, console.width - 35))  # what the other columns leave
        columns = [("setting", label, "left"), ("peak GiB", 8, "right"), ("tok/s", 7, "right")]
        if self.wide:
            columns = [("", 5, "right"), *columns, ("vs config", 9, "right"), ("time", 6, "right")]
        self.rows = terminal.Rows(console, [*columns, ("result", None, "left")])

    def numbers(self, c: Candidate) -> list[str]:
        """Peak, speed, and speed against the config as it is."""
        own = self.cands[0].tokens_per_sec
        against = f"{c.tokens_per_sec / own - 1:+.0%}" if own and c.tokens_per_sec and c is not self.cands[0] else "-"
        peak = f"{c.peak_gb:.1f}" if c.peak_gb is not None else "-"
        return [peak, f"{c.tokens_per_sec:,.0f}" if c.tokens_per_sec else "-", against]

    def state(self, c: Candidate) -> Text:
        result = c.result or {}
        if c.skipped:
            return Text("skipped", terminal.QUIET)
        if c.result is None:
            return Text("not measured", terminal.QUIET)
        if result.get("oom"):
            return Text("GPU out of memory" if self.wide else "out of memory", terminal.BAD)
        if result.get("error"):
            return Text("failed", terminal.BAD)
        if c.fits(self.limit_gb):
            return Text("fits", terminal.GOOD)
        over = f"{c.peak_gb - self.limit_gb:.1f} GiB " if self.wide else ""
        return Text(f"{over}over limit", terminal.WARN)

    def add(self, position: str, c: Candidate, seconds: float | None = None) -> None:
        """One setting's row, and why it was not measured when it was not."""
        state = self.state(c)
        reason = c.skipped or explain((c.result or {}).get("error") or "")
        if seconds is not None:
            self.seconds[c.name] = seconds
        if self.log:
            peak, speed, against = self.numbers(c)
            repeated = reason and reason == self.last_reason  # often the same for several settings in a row
            said = f"{state.plain} (same reason)" if repeated else f"{state.plain}: {reason}" if reason else state.plain
            self.last_reason = reason
            if c.peak_gb is not None:
                said += f": {peak} GiB, {speed} tok/s" + (f" ({against} vs config)" if against != "-" else "")
            after = f", after {terminal.took(seconds)}" if seconds is not None else ""
            terminal.timed(self.console, position, f"{c.label or c.name}: {said}{after}")
            return
        repeated = reason and reason == self.last_reason  # often the same for several settings in a row
        if repeated and self.wide:
            state.append(" (same reason)")
        peak, speed, against = self.numbers(c)
        cells = [Text(c.label or c.name, terminal.QUIET if c.skipped else ""), peak, speed]
        if self.wide:
            took = terminal.duration(seconds) if seconds is not None else "-"
            cells = [Text(position, terminal.QUIET), *cells, against, Text(took, terminal.QUIET)]
        self.rows.row(*cells, state)
        if reason and not repeated:
            self.note(reason)
        self.last_reason = reason

    def note(self, text: str) -> None:
        """A line that belongs to the row above it."""
        terminal.paragraph(self.console, text, indent=9 if self.wide else 4, style=terminal.QUIET)

    def comparison(self, best: Candidate | None) -> None:
        """All settings in one table; a terminal has it already, filled row by row."""
        if not self.log:
            return

        def order(c: Candidate) -> tuple[int, float]:
            if c.peak_gb is None:
                return 2 if c.result is not None else 3, 0.0
            return (0, -(c.tokens_per_sec or 0)) if c.fits(self.limit_gb) else (1, c.peak_gb)

        marks = {c.name: f"  <- {role.lower()}" for role, c in self.choices(best)} if best else {}
        rows = [
            (c.label or c.name, *self.numbers(c),
             terminal.took(self.seconds[c.name]) if c.name in self.seconds else "-",
             Text.assemble(self.state(c), marks.get(c.name, "")))
            for c in sorted(self.cands, key=order)
        ]  # fmt: skip
        columns = [("setting", "left"), *((name, "right") for name in ("peak GiB", "tok/s", "vs config", "time"))]
        terminal.heading(self.console, "Settings, fastest first" if best else "Settings, closest to the limit first")
        terminal.table(self.console, [*columns, ("result", "left")], rows)

    def choices(self, best: Candidate) -> list[tuple[str, Candidate]]:
        """The settings the summary names."""
        trade = balanced(self.cands, self.limit_gb, best)
        least = smallest(self.cands, self.limit_gb, trade or best)
        named = [("Fastest", best), ("Balanced", trade), ("Smallest", least)]
        return [(role, c) for role, c in named if c is not None]

    def answer(self, best: Candidate, first_fit: bool) -> str:
        """Whether the config as it is fits, and what the fastest setting changes."""
        own = self.cands[0]
        if own.result is None:
            return f"OK: {best.label or best.name} fits: {best.peak_gb:.1f} of {self.limit_gb:.1f} GiB."
        if own.result.get("oom"):
            text = "Your config does not fit: it ran out of memory on this GPU."
        elif own.peak_gb is None:
            text = "Your config could not be measured: the reason is above."
        elif not own.fits(self.limit_gb):
            over = own.peak_gb - self.limit_gb
            text = f"Your config does not fit: {own.peak_gb:.1f} GiB, {over:.1f} GiB over the limit."
        else:
            text = f"Your config fits: {own.peak_gb:.1f} of {self.limit_gb:.1f} GiB."
            if best is own and not first_fit:
                text += " No other setting measured here is faster and fits."
            elif best is not own and own.tokens_per_sec:
                more = best.peak_gb - own.peak_gb
                text += (
                    f" The fastest setting is {best.tokens_per_sec / own.tokens_per_sec - 1:.0%} faster and takes "
                    f"{abs(more):.1f} GiB {'more' if more >= 0 else 'less'}."
                )
        if not own.fits(self.limit_gb):
            text += f" {'The first' if first_fit else 'The fastest'} setting that fits: {best.label or best.name}."
        return f"{'OK' if own.fits(self.limit_gb) else 'WARNING'}: {text}"

    def summary(self, best: Candidate, first_fit: bool) -> None:
        """What the numbers say: the fastest setting, and what giving up speed buys."""
        self.console.print()
        for name, c in [("First fit", best)] if first_fit else self.choices(best):
            numbers = f"{c.peak_gb:.1f} GiB, {c.tokens_per_sec:,.0f} tok/s"
            if c is not best:
                less, slower = 1 - c.peak_gb / best.peak_gb, 1 - c.tokens_per_sec / best.tokens_per_sec
                numbers += f": {less:.0%} less memory, {slower:.0%} slower"
            terminal.facts(self.console, [(f"{name:<9}", Text(c.label or c.name, terminal.NAME)), ("", numbers)])
        near = [
            c for c in self.cands
            if c is not best and c.fits(self.limit_gb) and (c.tokens_per_sec or 0) >= SAME_SPEED * best.tokens_per_sec
        ]  # fmt: skip
        if near:
            named = ", ".join(f"{c.label or c.name} ({c.peak_gb:.1f} GiB)" for c in near)
            note = f"within {1 - SAME_SPEED:.0%} of its speed, which one timed step does not tell apart: {named}"
            terminal.note(self.console, note)

    def next_steps(self, best: Candidate, first_fit: bool, config_path: str, overrides: list[str]) -> None:
        """The command to train with, the same as config lines, and the options of the balanced setting."""
        command = shlex.join(["pgs", "train", "--config", config_path, *overrides, *best.flags()])
        steps: list[tuple[str, str | list[str]]] = []
        if best.overrides:
            steps.append((f"train with the {'first' if first_fit else 'fastest'} setting that fits:", command))
            lines = yaml.safe_dump(_sections(best.overrides), sort_keys=False).splitlines()
            steps.append(("or put it in the config:", lines))
        else:
            steps.append(("keep the config as it is, and train:", command))
        trade = None if first_fit else balanced(self.cands, self.limit_gb, best)
        if trade is not None:
            why = "for longer sequences or larger batches, the balanced setting"
            flags = " ".join(trade.flags()) if trade.overrides else []
            steps.append((f"{why}:" if flags else f"{why} is the config as it is", flags))
        terminal.next_steps(self.console, steps)

    def nothing_fits(self, gpu_gb: float) -> None:
        """Why no setting can be recommended, and what to change."""
        measured = [c for c in self.cands if c.peak_gb is not None]
        if not measured and not any((c.result or {}).get("oom") for c in self.cands):
            text = "No setting could be measured: the reasons are above. This is not about memory."
            terminal.result(self.console, [f"CRITICAL: {text}"])
            return
        if any(c.fits(self.limit_gb) for c in measured):
            text = "No setting can be recommended: the speed of those that fit is not known."
            terminal.result(self.console, [f"CRITICAL: {text}"])
            return
        text = "No setting fits."
        if self.limit_gb > gpu_gb and any((c.result or {}).get("oom") for c in self.cands):
            text = (
                f"No setting is known to fit: this GPU ran out of memory at {gpu_gb:.1f} GiB, below the limit of "
                f"{self.limit_gb:.1f} GiB."
            )
        if measured:
            c = min(measured, key=lambda c: c.peak_gb)
            over = c.peak_gb - self.limit_gb
            if over > 0:
                text += f" Closest: {c.label or c.name}, {c.peak_gb:.1f} GiB: {over:.1f} GiB over the limit."
        found = [f"CRITICAL: {text}"]
        if failed := sum(bool((c.result or {}).get("error")) for c in self.cands):
            found.append(f"INFO: {failed} failed for another reason, given above: not known to fit or not.")
        terminal.result(self.console, found)
        terminal.heading(self.console, "What to change, one of")
        for text in (
            "- lower data.max_seq_length",
            "- lower train.per_device_batch_size, and raise train.gradient_accumulation_steps to keep the effective batch",
            "- freeze part of the model (train.freeze_non_attention on hybrids)",
            "- split sequences over GPUs (parallel.context_parallel)",
        ):
            terminal.paragraph(self.console, text)


def _sections(overrides: dict[str, object]) -> dict[str, dict[str, object]]:
    """The overrides as the config file nests them."""
    out: dict[str, dict[str, object]] = {}
    for key, value in overrides.items():
        section, option = key.split(".", 1)
        out.setdefault(section, {})[option] = value
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = _args.config_parser("fit", __doc__.split("\n")[0], overrides=True)
    parser.add_argument(
        "--gpu_memory_gb",
        "--gpu",
        type=float,
        default=0.0,
        dest="gpu_memory_gb",
        metavar="GIB",
        help="budget in GiB (default: this GPU; on a GPU that shares the host's RAM, the host memory available now)",
    )
    parser.add_argument(
        "--headroom",
        type=float,
        default=0.92,
        metavar="SHARE",
        help="share of the budget the measured peak may use (default 0.92: allocator fragmentation and "
        "everything else on the GPU take the rest)",
    )
    parser.add_argument(
        "--steps", type=int, default=3, metavar="N", help="optimizer steps per setting (default 3; the last is timed)"
    )
    parser.add_argument("--first-fit", action="store_true", help="stop at the first setting that fits")
    parser.add_argument("--json", action="store_true", help="print the report as JSON on stdout (progress: stderr)")
    parser.add_argument("--measure-one", action="store_true", help=argparse.SUPPRESS)
    args, rest = _args.parse(parser, argv)
    config = _args.load(parser, lambda: Config.from_cli(["--config", args.config, *rest]))

    if args.measure_one:
        print(RESULT_PREFIX + json.dumps(_measure_one(config, args.steps)))
        return 0

    import torch

    if not torch.cuda.is_available():
        estimate = shlex.join(["pgs", "profile", args.config])
        sys.exit(f"pgs fit: error: no GPU available, and it measures on one. An estimate without a GPU: {estimate}")
    from palingenesis.accelerator import is_unified_memory, memory_budget_bytes

    unified = is_unified_memory()
    budget_gb = args.gpu_memory_gb or memory_budget_bytes() / 2**30
    limit_gb = budget_gb * args.headroom
    console = terminal.make_console(sys.stderr if args.json else sys.stdout)
    terminal.title(console, "pgs fit", config.model.name_or_path)
    device = torch.cuda.get_device_properties(0)
    gpu_gb = device.total_memory / 2**30
    pairs = config.train.per_device_batch_size
    batch = f"{pairs * (2 if config.dpo.enabled else 1)} x {config.data.max_seq_length:,} tokens per micro-batch"
    timed = f"{args.steps} optimizer steps in a new process, the last one timed"
    facts = [
        ("Rows", batch + (f" ({pairs} DPO pairs)" if config.dpo.enabled else "")),
        ("Each", timed if args.steps > 1 else "1 optimizer step in a new process, timed"),
        ("GPU", f"{getattr(device, 'name', 'GPU 0')}, {gpu_gb:.1f} GiB"),
        ("Limit", f"{limit_gb:.1f} GiB ({args.headroom:.0%} of {budget_gb:.1f} GiB)"),
    ]
    terminal.facts(console, [*terminal.log_facts(console), *facts])
    if unified and not args.gpu_memory_gb:
        terminal.paragraph(
            console,
            "Unified memory: the GPU allocates from the host's RAM, so the budget is the host memory available "
            "now (--gpu overrides it). The training process's own host memory is not in the measured peaks.",
        )
    if limit_gb > gpu_gb:
        larger = (
            f"WARNING: the limit is above the {gpu_gb:.1f} GiB of this GPU: a setting that runs out of memory here may "
            "still fit the budget."
        )
        terminal.issues(console, [larger])
    console.print()

    cands = candidates(config, unified_memory=unified)
    report = Report(console, cands, limit_gb)
    interrupted = _measure_all(report, args, rest)
    best = recommend(cands, limit_gb)
    if not args.json and not args.first_fit:
        report.comparison(best)

    if args.json and not interrupted:
        out = {
            "budget_gb": budget_gb,
            "limit_gb": limit_gb,
            "candidates": [
                {"name": c.name, "overrides": c.overrides, "skipped": c.skipped, "result": c.result} for c in cands
            ],
            "recommended": best.name if best else None,
            "recommended_overrides": best.overrides if best else None,
        }
        print(terminal.strict_json_dumps(out, indent=2))
    elif best is not None:
        report.summary(best, args.first_fit)
        terminal.note(
            console,
            "Every row was at data.max_seq_length: shorter rows train faster in every setting. The speed is that of "
            "one optimizer step, so read differences of a few percent as noise.",
        )
        found = [report.answer(best, args.first_fit)]
        if interrupted:  # part of the settings is no ground for a recommendation
            found.append("WARNING: interrupted: the settings that were not measured may be faster.")
        terminal.result(console, found)
        if not interrupted:
            report.next_steps(best, args.first_fit, args.config, rest)
    elif not interrupted:
        report.nothing_fits(gpu_gb)
    if interrupted:
        return 130
    return 0 if best else 1


def _measure_all(report: Report, args, overrides: list[str]) -> bool:
    """Measure the settings one by one, printing each row as it is known. Returns whether Ctrl-C ended it."""
    cands, console = report.cands, report.console
    todo = sum(not c.skipped for c in cands)
    times: list[float] = []
    start = time.perf_counter()
    if not report.log:
        report.rows.header()
    interrupted = stopped = explained = False
    left_out: list[Candidate] = []
    for i, c in enumerate(cands, 1):
        position = f"{i}/{len(cands)}"
        if c.skipped:
            report.add(position, c)
            continue
        note = ""
        if times and not args.first_fit:
            mean, rest = sum(times) / len(times), todo - len(times)
            note = TimeLeft(mean * rest, mean * (rest - 1))
        began = time.perf_counter()
        try:
            with terminal.activity(console, position, c.label, note):
                c.result = measure_in_subprocess(args.config, overrides, c, args.steps)
        except KeyboardInterrupt:
            interrupted = True
            left_out = cands[i - 1 :]
            break
        times.append(time.perf_counter() - began)
        report.add(position, c, times[-1])
        if (c.result or {}).get("error") and not explained:
            explained = True
            report.note("all of its output:")
            command = shlex.join(measure_command(args.config, overrides, c, args.steps))
            terminal.command_line(console, command, indent=11 if report.wide else 6)
        if args.first_fit and c.fits(report.limit_gb):
            stopped = True
            left_out = cands[i:]
            break
    for i, c in enumerate(cands, 1):
        if any(c is other for other in left_out):
            report.add(f"{i}/{len(cands)}", c)
    done = f"{len(times)} of {todo} settings run in {terminal.took(time.perf_counter() - start)}"
    ending = ": interrupted" if interrupted else " (--first-fit)" if stopped else ""
    console.print()
    terminal.paragraph(console, done + ending, style=terminal.WARN if interrupted else terminal.QUIET)
    return interrupted


if __name__ == "__main__":
    sys.exit(main())

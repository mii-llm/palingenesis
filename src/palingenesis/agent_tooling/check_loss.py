#!/usr/bin/env python3
"""Analyze loss curves from training logs or wandb/trackio exports.

Detects common training pathologies:
    - NaN/Inf losses (catastrophic failure)
    - Loss spikes (>3x rolling average — possible data corruption)
    - Loss plateaus (no improvement for N steps — lr may be too low)
    - Loss divergence (monotonically increasing — lr too high or bug)
    - Unexpectedly high initial loss (wrong model/data pairing)
    - Gradient accumulation artifacts (periodic loss patterns)

Usage:
    # From a log file (one loss value per line, or "step=X loss=Y" format)
    python -m palingenesis.agent_tooling.check_loss --log_file training.log

    # From wandb (requires wandb to be installed + authenticated)
    python -m palingenesis.agent_tooling.check_loss --wandb_run user/project/run_id

    # Pipe from training output
    grep "loss=" train_output.log | python -m palingenesis.agent_tooling.check_loss --stdin
"""

import math
import re
import shlex
import statistics
import sys
from dataclasses import dataclass, field

from rich.console import Console
from rich.text import Text

from palingenesis import terminal
from palingenesis._help import Parser
from palingenesis.agent_tooling import _args, _verdict


@dataclass
class LossAnalysis:
    """Results of loss curve analysis."""

    total_steps: int = 0
    losses: list[float] = field(default_factory=list)
    steps: list[int] = field(default_factory=list)  # of each loss
    nan_steps: list[int] = field(default_factory=list)
    inf_steps: list[int] = field(default_factory=list)
    spike_steps: list[int] = field(default_factory=list)  # >3x rolling avg
    plateau_ranges: list[tuple[int, int]] = field(default_factory=list)
    is_diverging: bool = False
    initial_loss: float = 0.0
    final_loss: float = 0.0
    min_loss: float = float("inf")
    max_loss: float = 0.0
    issues: list[str] = field(default_factory=list)
    healthy: bool = True
    kind: str = "train"  # rl, distill: the loss is a surrogate


def judge(analysis: LossAnalysis, text: str) -> LossAnalysis:
    """Adds what the rest of the log says to the analysis of the loss: whether the evaluations got worse, and in RL and
    distillation how the reward, or the distance to the teacher, went."""
    from palingenesis.agent_tooling._logparse import parse_evals, parse_steps

    steps = parse_steps(text)
    found = _verdict.judge_evals(parse_evals(text), steps)
    course = _verdict.judge_course(steps)
    if analysis.kind == "train":  # analyze_losses has said the rest of the loss
        course = [] if analysis.is_diverging else [i for i in course if i.startswith("WARNING")]
    found += course
    if any(i.startswith("WARNING") for i in found):
        analysis.healthy = False
    fine = [i for i in analysis.issues if i.startswith("OK")]
    if found and fine:
        analysis.issues = [i for i in analysis.issues if i not in fine]
    analysis.issues += found
    return analysis


def analyze_log(text: str) -> LossAnalysis:
    """The losses of a log, and everything `judge` adds."""
    from palingenesis.agent_tooling._logparse import parse_steps

    pairs = sorted(parse_losses_from_text(text))
    steps = [step for step, _ in pairs]
    return judge(
        analyze_losses([value for _, value in pairs], steps=steps, kind=_verdict.kind(parse_steps(text))), text
    )


def parse_losses_from_text(text: str) -> list[tuple[int, float]]:
    """Extract (step, loss) pairs from training log text.

    Supports formats:
        step=123 loss=2.3456
        step=123 | loss=2.3456
        {"train/loss": 2.3456, "train/global_step": 123}
        2.3456  (one value per line, step = line number)
    """
    # The trainer's own step lines (training loss only, never eval_loss)
    from palingenesis.agent_tooling._logparse import parse_steps

    pairs = [(s["step"], s["loss"]) for s in parse_steps(text)]
    if pairs:
        return pairs

    # Try JSON-ish format
    pattern2 = re.compile(
        r'"(?:train/)?loss":\s*(NaN|[+\-]?Infinity|[0-9.eE+\-]+).*?"(?:train/)?(?:global_)?step":\s*(\d+)'
    )
    for match in pattern2.finditer(text):
        loss = float(match.group(1))
        step = int(match.group(2))
        pairs.append((step, loss))

    if pairs:
        return pairs

    # Fallback: one number per line
    for i, line in enumerate(text.strip().split("\n"), 1):
        line = line.strip()
        try:
            loss = float(line)
            pairs.append((i, loss))
        except ValueError:
            continue

    return pairs


def analyze_losses(
    losses: list[float], window: int = 20, steps: list[int] | None = None, kind: str = "train"
) -> LossAnalysis:
    """Analyze a loss curve for common training pathologies. kind: rl or distill for a surrogate loss, of which only
    NaN and Inf say something: its level, sign and spikes do not.

    steps: the logged step of each loss. With it, the steps reported (NaN / Inf, spikes, plateau ranges) are the
    trainer's step numbers; without it they are positions in `losses`, which differ as soon as logging_steps > 1,
    the run was resumed, or the log starts at step 1."""
    if steps is not None and len(steps) != len(losses):
        raise ValueError(f"analyze_losses: {len(steps)} steps for {len(losses)} losses")
    result = LossAnalysis(kind=kind)
    result.total_steps = len(losses)
    result.losses = losses
    result.steps = list(steps) if steps is not None else list(range(len(losses)))

    if not losses:
        result.issues.append("CRITICAL: No loss values found.")
        result.healthy = False
        return result

    result.initial_loss = losses[0]
    result.final_loss = losses[-1]
    result.min_loss = (
        min(value for value in losses if math.isfinite(value)) if any(math.isfinite(value) for value in losses) else 0
    )
    result.max_loss = (
        max(value for value in losses if math.isfinite(value)) if any(math.isfinite(value) for value in losses) else 0
    )

    def step_of(i: int) -> int:
        return steps[i] if steps is not None else i

    # Check NaN/Inf
    for i, value in enumerate(losses):
        if math.isnan(value):
            result.nan_steps.append(step_of(i))
        elif math.isinf(value):
            result.inf_steps.append(step_of(i))

    if result.nan_steps:
        result.issues.append(
            f"CRITICAL: NaN loss at steps: {result.nan_steps[:10]}{'...' if len(result.nan_steps) > 10 else ''}"
        )
        result.healthy = False

    if result.inf_steps:
        result.issues.append(
            f"CRITICAL: Inf loss at steps: {result.inf_steps[:10]}{'...' if len(result.inf_steps) > 10 else ''}"
        )
        result.healthy = False

    # Filter finite losses for remaining analysis
    finite = [(step_of(i), value) for i, value in enumerate(losses) if math.isfinite(value)]
    if len(finite) < 5:
        return result
    if kind != "train":
        if not result.issues:
            result.issues.append(
                "OK: no NaN or Inf in the loss, which is a surrogate: its level and trend are not judged."
            )
        return result

    # Spike detection (>3x rolling average)
    for i in range(window, len(finite)):
        idx, val = finite[i]
        rolling_avg = sum(finite[j][1] for j in range(i - window, i)) / window
        if rolling_avg > 0 and val > 3 * rolling_avg:
            result.spike_steps.append(idx)

    if len(result.spike_steps) > 3:
        result.issues.append(
            f"WARNING: {len(result.spike_steps)} loss spikes detected (>3x rolling avg). "
            "Possible data corruption or learning rate too high."
        )

    # Plateau detection (the SMOOTHED loss doesn't improve for >50 consecutive
    # steps). Per-step SFT losses vary a lot from batch to batch; against the best
    # raw value (an unusually easy batch) almost every healthy run would "plateau".
    plateau_threshold = max(50, len(finite) // 10)
    window = 20
    smoothed = [
        (idx, sum(v for _, v in finite[max(0, i - window + 1) : i + 1]) / (i + 1 - max(0, i - window + 1)))
        for i, (idx, _) in enumerate(finite)
    ]
    best_so_far = smoothed[0][1]
    plateau_start = 0
    for i, (idx, val) in enumerate(smoothed):
        if val < best_so_far * 0.99:  # 1% improvement of the smoothed loss
            if i - plateau_start > plateau_threshold:
                result.plateau_ranges.append((finite[plateau_start][0], finite[i - 1][0]))
            best_so_far = val
            plateau_start = i

    if len(finite) - plateau_start > plateau_threshold:
        result.plateau_ranges.append((finite[plateau_start][0], finite[-1][0]))

    if result.plateau_ranges:
        longest = max(e - s for s, e in result.plateau_ranges)
        result.issues.append(
            f"INFO: the smoothed loss did not improve by 1% for {longest} steps. Normal once the initial drop is "
            "over; early in training it can mean the learning rate is too low."
        )

    # Divergence detection (monotonically increasing over last 20% of training)
    tail_start = int(len(finite) * 0.8)
    if tail_start > 0:
        tail = [v for _, v in finite[tail_start:]]
        if len(tail) > 10:
            increasing_count = sum(1 for i in range(1, len(tail)) if tail[i] > tail[i - 1])
            if increasing_count > len(tail) * 0.7:
                result.is_diverging = True
                result.issues.append(
                    "CRITICAL: Loss is diverging (increasing in last 20% of training). "
                    "Learning rate is likely too high."
                )
                result.healthy = False

    # Initial loss sanity check: ln(vocab_size) is what an untrained model starts at
    if result.initial_loss > 20:
        result.issues.append(
            f"WARNING: Initial loss is very high ({result.initial_loss:.2f}). Expected ~10-12 for untrained weights "
            "and a 32k-128k vocab, 1-3 for a pretrained model. Check model-data alignment."
        )

    # Check overall improvement, on the medians of both ends: single steps say little
    if len(finite) > 10:
        edge = min(EDGE, len(finite) // 2)
        first = statistics.median(v for _, v in finite[:edge])
        last = statistics.median(v for _, v in finite[-edge:])
        improvement = (first - last) / max(first, 1e-8)
        if improvement < 0:
            result.issues.append(
                f"WARNING: Loss increased overall ({first:.4f} → {last:.4f}, medians of the first and last {edge} "
                "steps). Training may not be working."
            )
        elif improvement < 0.01 and len(finite) > 100:
            result.issues.append(
                f"WARNING: Very little improvement ({improvement:.2%} over {len(finite)} steps). "
                "Check if loss is already at minimum or lr is too low."
            )

    if not result.issues:
        result.issues.append("OK: Loss curve looks healthy.")

    return result


WHERE = 10  # rows of the table of NaN, infinite and spiking steps
EDGE = 20  # losses whose median is the start, and the end, of the curve
JUDGED = 5  # finite losses analyze_losses needs to look for spikes, plateaus and divergence


def print_report(analysis: LossAnalysis, console: Console | None = None, text: str = "", verdict=terminal.result):
    """text: the log the losses come from, for the evaluations and the other metrics of a step. verdict: what prints
    the issues at the end."""
    console = console or terminal.make_console()
    healthy = Text("HEALTHY", terminal.GOOD) if analysis.healthy else Text("UNHEALTHY", terminal.BAD)
    if analysis.total_steps:
        terminal.facts(console, [("Status", healthy), *_score_facts(text), *_curve_facts(analysis), *_eval_facts(text)])
        _print_where(console, analysis, text)
    else:
        terminal.facts(console, [("Status", healthy)])
    found = list(analysis.issues)
    finite = sum(math.isfinite(value) for value in analysis.losses)
    if analysis.kind != "train":
        pass  # no trend of the loss is looked for
    elif analysis.total_steps and finite < JUDGED:
        found.append(f"INFO: too few finite losses to look for trends ({finite}, it takes {JUDGED}).")
    verdict(console, found)


def _score_facts(text: str) -> list[tuple[str, str]]:
    """In RL and distillation: the reward, or the distance to the teacher, which the loss does not show."""
    from palingenesis.agent_tooling._logparse import parse_steps

    steps = parse_steps(text)
    if _verdict.kind(steps) == "train":
        return []
    name, _ = _verdict.score(steps)
    values = [s[name] for s in steps if math.isfinite(s.get(name, math.nan))]
    said = "Reward" if "reward" in name else "KL"
    if not values:
        return [(said, f"all non-finite [{name}]")]
    course = _verdict.describe_course(steps) or f"{values[0]:.4g} -> {values[-1]:.4g}, single steps"
    return [(said, f"{course} [{name}]"), *([(f"{said} curve", terminal.sparkline(values))] if len(values) > 1 else [])]


def _curve_facts(analysis: LossAnalysis) -> list[tuple[str, str | Text]]:
    first, last = analysis.initial_loss, analysis.final_loss
    curve = [value for value in analysis.losses if math.isfinite(value)]
    rows: list[tuple[str, str | Text]] = [
        ("Steps", f"{analysis.total_steps:,} logged, {analysis.steps[0]:,} to {analysis.steps[-1]:,}")
    ]
    if len(curve) >= 2:
        edge = min(EDGE, len(curve) // 2)
        start, end = statistics.median(curve[:edge]), statistics.median(curve[-edge:])
        change = f"{(end - start) / start:+.1%}" if start > 0 else f"{end - start:+.4f}"
        rows.append(
            ("Loss", f"{start:.4f} -> {end:.4f} ({change}), medians of the first and last {edge} finite losses")
        )
    improvement = (first - last) / max(first, 1e-8)
    better = f"improvement {improvement:.2%}" if first > 0 else f"difference {last - first:+.4f}"  # RL losses: any sign
    rows.append(("First, last", f"{first:.4f} -> {last:.4f} ({better}), single steps"))
    if curve:
        at = {name: analysis.steps[analysis.losses.index(pick(curve))] for name, pick in (("min", min), ("max", max))}
        rows.append(
            (
                "Range",
                f"min {analysis.min_loss:.4f} (step {at['min']:,}), max {analysis.max_loss:.4f} (step {at['max']:,})",
            )
        )
    if len(curve) >= 2:
        spikes = {i for i, step in enumerate(analysis.steps) if step in set(analysis.spike_steps)}
        marks = [
            m for m, shown in (("! a spike", spikes), ("x NaN or Inf", len(curve) < analysis.total_steps)) if shown
        ]
        rows.append(("Curve", terminal.sparkline(analysis.losses, spikes=spikes) + "".join(f"  {m}" for m in marks)))
    ranges = ", ".join(f"steps {a:,} to {b:,}" for a, b in analysis.plateau_ranges)
    if analysis.kind != "train" and not (analysis.nan_steps or analysis.inf_steps):
        return [
            *rows,
            ("Anomalies", "none: 0 NaN, 0 Inf (spikes, plateaus and trend: not looked for in a surrogate loss)"),
        ]
    if analysis.healthy and not (analysis.spike_steps or ranges or analysis.is_diverging):
        return [*rows, ("Anomalies", "none: 0 NaN, 0 Inf, 0 spikes, 0 plateaus, not diverging")]
    return [
        *rows,
        ("NaN", _count(len(analysis.nan_steps), terminal.BAD)),
        ("Inf", _count(len(analysis.inf_steps), terminal.BAD)),
        ("Spikes", _count(len(analysis.spike_steps), terminal.WARN)),
        ("Plateaus", f"{len(analysis.plateau_ranges)}" + (f" ({ranges})" if ranges else "")),
        ("Diverging", Text("yes", terminal.BAD) if analysis.is_diverging else "no"),
    ]


def _eval_facts(text: str) -> list[tuple[str, str]]:
    """The first, last and best evaluation in the log: the loss of `pgs train`, the reward of `pgs rl`."""
    from palingenesis.agent_tooling._logparse import parse_evals

    evals = parse_evals(text)
    rows = []
    for key, label, pick in (("loss", "Eval loss", min), ("reward", "Eval reward", max)):
        found = [(e[key], e["step"]) for e in evals if key in e and math.isfinite(e[key])]
        if not found:
            continue
        first, last = found[0], found[-1]
        best = pick(found, key=lambda f: f[0])
        course = f"{first[0]:.4f} (step {first[1]:,}) -> {last[0]:.4f} (step {last[1]:,})" if len(found) > 1 else ""
        rows.append((label, f"{course}, best " * bool(course) + f"{best[0]:.4f} (step {best[1]:,})"))
    return rows


def _print_where(console: Console, analysis: LossAnalysis, text: str) -> None:
    """The steps behind the counts of NaN, Inf and spikes, with what else the trainer logged there."""
    from palingenesis.agent_tooling._logparse import parse_steps

    wanted = {*analysis.nan_steps, *analysis.inf_steps, *analysis.spike_steps}
    if not wanted:
        return
    logged = {fields["step"]: fields for fields in parse_steps(text)}
    rows, before = [], []
    for step, loss in zip(analysis.steps, analysis.losses):
        if step in wanted:
            mean = sum(before[-EDGE:]) / len(before[-EDGE:]) if before else 0
            ratio = f"{loss / mean:.1f}x" if mean > 0 and math.isfinite(loss) else "-"
            fields = logged.get(step, {})
            others = [
                f"{fields[key]:{spec}}" if key in fields else "-" for key, spec in (("grad_norm", ".4g"), ("lr", ".2e"))
            ]
            rows.append((f"{step:,}", f"{loss:.4f}", ratio, *others))
        if math.isfinite(loss):
            before.append(loss)
    terminal.heading(console, "NaN, Inf and spikes")
    columns = ["step", "loss", f"to the mean of {EDGE} before", "grad norm", "lr"]
    terminal.table(console, [(name, "right") for name in columns], rows[:WHERE])
    if len(rows) > WHERE:
        terminal.note(console, f"{len(rows) - WHERE:,} more of {len(rows):,} not shown")


def _count(n: int, style: str) -> Text:
    """A count that should be 0."""
    return Text(str(n), style if n else "")


def main(argv: list[str] | None = None):

    parser = Parser(prog="pgs loss", description=__doc__.split("\n")[0])
    parser.add_argument("--log_file", help="Path to training log file (`pgs loss train.log` is the same)")
    parser.add_argument("--stdin", action="store_true", help="Read from stdin")
    parser.add_argument("--wandb_run", help="wandb run path (user/project/run_id)")
    args = parser.parse_args(argv)
    console = terminal.make_console()

    text = ""
    if args.stdin:
        text = sys.stdin.read()
    elif args.log_file:
        text = _args.read_text(parser, args.log_file)
    elif args.wandb_run:
        try:
            import wandb

            api = wandb.Api()
            with terminal.activity(terminal.make_console(sys.stderr), "", f"reading {args.wandb_run} from wandb"):
                # every logged step (history() samples 500), NaN included: wandb gives it as a float or as text
                rows = list(api.run(args.wandb_run).scan_history(keys=["train/loss", "_step"]))
            rows = [row for row in rows if row.get("train/loss") is not None]
            losses = [float(row["train/loss"]) for row in rows]
            analysis = analyze_losses(losses, steps=[int(row["_step"]) for row in rows])
            terminal.title(console, "pgs loss", args.wandb_run)
            print_report(analysis, console)
            sys.exit(0 if analysis.healthy else 1)
        except Exception as e:
            sys.exit(f"pgs loss: error: cannot read the wandb run {args.wandb_run}: {e}")
    else:
        parser.print_help()
        sys.exit(1)

    pairs = parse_losses_from_text(text)
    if not pairs:
        sys.exit(
            f"pgs loss: error: no loss values in the input ({args.log_file or 'stdin'}). It takes the step lines of "
            'pgs train / rl / distill, {"train/loss": ..., "train/global_step": ...} records, or one number per line.'
        )

    analysis = analyze_log(text)
    terminal.title(console, "pgs loss", args.log_file or "stdin")
    print_report(analysis, console, text)
    terminal.next_steps(console, _next_steps(analysis, text, args.log_file))
    sys.exit(0 if analysis.healthy else 1)


def _next_steps(analysis: LossAnalysis, text: str, path: str | None) -> list[tuple[str, str]]:
    """What to look at when something is wrong; the config is the one the log names."""
    if analysis.healthy:
        return []
    command = re.findall(r"\| run: command +pgs train (?:--config )?(\S+\.ya?ml)", text)
    config = command[-1] if command else "CONFIG.yaml"
    if analysis.nan_steps or analysis.inf_steps:
        if analysis.kind == "train":
            return [("the gradients of one step (it needs a GPU):", f"pgs gradients {config}")]
        steps = []
        if path:
            steps.append(("full run state and log warnings:", shlex.join(["pgs", "monitor", path])))
        return steps
    if analysis.kind == "train":
        steps = [("what the loss is computed on:", f"pgs validate {config}")]
    else:
        output = re.findall(r"\| run: output +(\S.*)", text)
        folder = shlex.quote(output[-1].strip()) if output else "OUTPUT_DIR"
        steps = [("what the rollouts do (logging.dump_trajectories writes them):", f"pgs rollouts --dir {folder}")]
    if path:
        steps.append(("speed, learning rate and evaluations of the run:", shlex.join(["pgs", "monitor", path])))
    return steps


if __name__ == "__main__":
    main()

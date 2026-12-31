#!/usr/bin/env python3
"""Monitor an active or completed training run.

Tails a training log file and reports real-time statistics:
    - Current loss and trend
    - Throughput (tokens/sec)
    - ETA to completion
    - Whether training appears stuck or healthy

Usage:
    # Monitor from log file (can be running or completed)
    python -m palingenesis.agent_tooling.monitor_run --log_file outputs/train.log

    # Monitor last N steps only
    python -m palingenesis.agent_tooling.monitor_run --log_file outputs/train.log --last 50

    # Get quick status (for agent use)
    python -m palingenesis.agent_tooling.monitor_run --log_file outputs/train.log --brief
"""

import math
import os
import re
import shlex
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime

from rich.console import Console
from rich.text import Text

from palingenesis import terminal
from palingenesis._help import Parser
from palingenesis.agent_tooling import _args, _verdict


@dataclass
class StepInfo:
    step: int = 0
    loss: float = 0.0
    lr: float = 0.0
    tokens_per_sec: float = 0.0
    grad_norm: float = 0.0
    step_time: float = 0.0
    fields: dict = field(default_factory=dict)  # every metric of the line


def parse_training_log(text: str) -> list[StepInfo]:
    """The trainer's step lines (SFT, DEFT, DPO, RL and on-policy distillation formats alike), one
    StepInfo per step. RL / OPD log no tok/s or dt: their rollout throughput and step time stand in."""
    from palingenesis.agent_tooling._logparse import parse_steps

    return [
        StepInfo(
            step=f["step"],
            loss=f["loss"],
            lr=f.get("lr", 0.0),
            tokens_per_sec=f.get("tok/s", f.get("rollout_tok_s", 0.0)),
            grad_norm=f.get("grad_norm", 0.0),
            step_time=f.get("dt", f.get("time/step", 0.0)),
            fields=f,
        )
        for f in parse_steps(text)
    ]


def analyze_run(
    steps: list[StepInfo],
    max_steps: int | None = None,
    ended: tuple[str, str] | None = None,
    evals: list[dict] | None = None,
) -> dict:
    """Analyze training run health from step data. ended: how the run ended, from log_state: good steps do not make a
    run healthy that failed after them. evals: the evaluations of the log: a falling training loss does not either
    when they get worse. The loss of `pgs rl` and `pgs distill` is a surrogate: their reward, and their distance to the
    teacher, are judged instead."""
    if not steps:
        if ended and ended[0] == "failed":
            return {
                "status": "CRASHED",
                "issues": ["CRITICAL: The run failed before logging any step."],
            }
        return {
            "status": "NO_DATA",
            "issues": ["No training step lines (step=N loss=X ... or step N | loss=X ...) found in the log."],
        }

    latest = steps[-1]
    first = steps[0]
    n = len(steps)

    # Trends (last 10 steps vs previous 10), relative to the size of the loss: an RL loss has any sign
    recent = steps[-10:] if n >= 10 else steps
    earlier = steps[-20:-10] if n >= 20 else steps[: max(n // 2, 1)]

    avg_recent_loss = sum(s.loss for s in recent) / len(recent)
    avg_earlier_loss = sum(s.loss for s in earlier) / len(earlier) if earlier else avg_recent_loss
    loss_trend = (avg_recent_loss - avg_earlier_loss) / max(abs(avg_earlier_loss), 1e-8)
    records = [s.fields or {"step": s.step, "loss": s.loss} for s in steps]
    kind = _verdict.kind(records)

    avg_tok_s = sum(s.tokens_per_sec for s in recent) / len(recent)
    timed_steps = [s.step_time for s in recent if s.step_time > 0]
    avg_step_time = sum(timed_steps) / len(timed_steps) if timed_steps else 0.0

    # ETA
    eta_steps = (max_steps - latest.step) if max_steps and max_steps > latest.step else None
    eta_seconds = eta_steps * avg_step_time if eta_steps and avg_step_time > 0 else None

    # Health checks
    issues = []
    if ended and ended[0] == "failed":
        issues.append("CRITICAL: The run failed before its end; the numbers are of the steps it did.")
    course, held_out = _verdict.judge_course(records), _verdict.judge_evals(evals or [], records)
    if math.isnan(latest.loss) or math.isinf(latest.loss):
        issues.append("CRITICAL: Latest loss is NaN/Inf — training has crashed.")
    elif kind != "train" or any(i.startswith("WARNING") for i in course):
        pass  # `course` says it: with the reward, or with means and their noise
    elif loss_trend > 0.1 and n > 20 and _rises([s.loss for s in recent], [s.loss for s in earlier]):
        issues.append(f"WARNING: Loss trending UP ({loss_trend:+.1%} over last 20 steps). May be diverging.")
    elif n >= 100:
        # Plateau: judged on 50-step means (single steps are too noisy)
        last50 = sum(s.loss for s in steps[-50:]) / 50
        prev50 = sum(s.loss for s in steps[-100:-50]) / 50
        if abs(last50 - prev50) / max(abs(prev50), 1e-8) < 0.005:
            issues.append("INFO: Loss has plateaued (mean of the last 50 steps within 0.5% of the 50 before).")
    issues += [*held_out, *course]

    # Gradient norms are logged before clipping and their scale depends on the model,
    # vocabulary and objective, so judge the latest one against the run's own history.
    norms = sorted(s.grad_norm for s in steps[-50:-1] if s.grad_norm > 0)
    if len(norms) >= 10 and latest.grad_norm > 5 * norms[len(norms) // 2]:
        issues.append(
            f"WARNING: Gradient norm spiked to {latest.grad_norm:.1f} "
            f"(5x the recent median {norms[len(norms) // 2]:.1f})."
        )
    if 0 < latest.grad_norm < 1e-6:
        issues.append("WARNING: Gradient norm near zero — possible vanishing gradient or dead training.")

    # Throughput: per-step tok/s varies by design with variable-length batches, so
    # look for a sustained slowdown (recent median well below the earlier median).
    if n >= 20:

        def median(xs):
            xs = sorted(xs)
            return xs[len(xs) // 2]

        now, before = median([s.tokens_per_sec for s in recent]), median([s.tokens_per_sec for s in earlier])
        if before > 0 and now < 0.5 * before:
            issues.append(f"WARNING: Throughput dropped from ~{before:.0f} to ~{now:.0f} tok/s (median of 10 steps).")

    status = "HEALTHY"
    if any("CRITICAL" in i for i in issues):
        status = "CRASHED"
    elif any("WARNING" in i for i in issues):
        status = "WARNING"

    if status == "HEALTHY" and not any("plateau" in i for i in issues):
        issues.insert(0, "Training is progressing normally.")

    return {
        "status": status,
        "kind": kind,
        "course": _verdict.describe_course(records),
        "score": {k: records[-1][k] for k in [_verdict.score(records)[0]] if kind != "train"},
        "current_step": latest.step,
        "current_loss": round(latest.loss, 4),
        "current_lr": latest.lr,
        "current_grad_norm": round(latest.grad_norm, 4),
        "tokens_per_sec": round(avg_tok_s, 0),
        "step_time_s": round(avg_step_time, 2),
        "loss_trend_pct": round(loss_trend * 100, 2),
        "total_steps_logged": n,
        "initial_loss": round(first.loss, 4),
        "improvement_pct": round((first.loss - latest.loss) / max(abs(first.loss), 1e-8) * 100, 1),
        "eta_steps": eta_steps,
        "eta_seconds": round(eta_seconds, 0) if eta_seconds else None,
        "eta_human": _format_time(eta_seconds) if eta_seconds else "unknown",
        "issues": issues,
    }


def _rises(recent: list[float], earlier: list[float]) -> bool:
    """Whether the mean rose by more than the noise of the steps explains."""
    from palingenesis.audit.trends import welch_p

    return welch_p(earlier, recent) < 0.01


def _format_time(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{seconds / 60:.1f}m"
    else:
        return f"{seconds / 3600:.1f}h"


def print_brief(result: dict):
    """One-line status for agent consumption."""
    if result["status"] == "NO_DATA" or not result.get("total_steps_logged"):
        print(f"[{result['status']}] {result['issues'][0]}")
        return
    print(
        f"[{result['status']}] step={result['current_step']} "
        f"loss={result['current_loss']} "
        f"trend={result['loss_trend_pct']:+.1f}% "
        f"tok/s={result['tokens_per_sec']:.0f} "
        f"eta={result['eta_human']}"
        + "".join(f" {name.rpartition('/')[2] if '/reward' in name else name}={value:.4g}"
                  for name, value in result["score"].items())
    )  # fmt: skip


STATUS_STYLES = {"HEALTHY": terminal.GOOD, "WARNING": terminal.WARN, "CRASHED": terminal.BAD, "NO_DATA": terminal.WARN}


# Metrics of the last step that say how it goes, per part of the run; a trainer logs some of them
MORE = {
    "Objective": ("ce", "kd", "gold_ce", "acc", "margin", "k1", "completion_len"),
    "Reward": ("outcome/reward_all", "outcome/pass@1", "reward"),
    "Rollouts": (
        "outcome/truncated",
        "outcome/turn_limit",
        "outcome/tool_errors",
        "outcome/rollout_errors",
        "outcome/all_fail",
        "outcome/all_pass",
        "truncated",
        "rollout_errors",
        "groups/zero_variance",
    ),
    "Length": ("outcome/completion_len", "outcome/len_pass", "outcome/len_fail", "outcome/len_corr"),
    "Policy": ("policy/mismatch_k3", "policy/kl_ref", "policy/clipped", "policy/entropy"),
}
PARTS = {"rollout": "time/rollout", "train": "time/train", "waiting": "time/wait_batch"}  # of an RL / distillation step
_TOTAL = re.compile(r"total_steps=(\d+)")
_END = re.compile(r"\| end: (finished|stopped|failed|interrupted|terminated) +(.*)$")
_RUNNING = re.compile(r"\| run: |(?:^|[\s|])step(?:=| )\d+ (?:loss=|\| )")  # a run starts, or a step is logged
# `end: failed  <when>, <where>: <cause> (<the last checkpoint>)`, see palingenesis.runlog
_FAILURE = re.compile(r"(\d{4}-\d\d-\d\d [\d:]+, .*?): (.*) \((last complete checkpoint: (.*)|no checkpoint .*)\)$")
_COMMAND = re.compile(r"\| run: command +(pgs .*)$", re.MULTILINE)
_NEXT = re.compile(r"\| end: next +(pgs .*)$", re.MULTILINE)
_PROBLEM = re.compile(r"\| (?:WARNING|ERROR|CRITICAL) \| ?(.*)$|\bstep=\d+ (SPIKE SKIPPED.*)$")


def log_state(path: str, text: str) -> dict:
    """What the log says besides its steps: when it was last written, its last line, its warnings, the last step the
    trainer announced, whether the run ended and how."""
    from palingenesis.agent_tooling._logparse import strip_ansi

    text = strip_ansi(text)
    lines = text.rstrip().splitlines()
    problems = [next(filter(None, m.groups()), "") for line in lines if (m := _PROBLEM.search(line))]
    totals = _TOTAL.findall(text)
    ended = None
    for line in lines:  # a log may hold several runs, one resumed from the other
        if m := _END.search(line):
            # when a rank fails, torchrun terminates the others, and rank 0 logs that after the failure
            if not (ended and ended[0] == "failed" and m[1] in ("terminated", "interrupted")):
                ended = (m[1], m[2])
        elif _RUNNING.search(line):
            ended = None
    # The trainers write "Done." before they save the final model; logs without `run:` lines have nothing later
    old = not any("| run: " in line for line in lines)
    since_run = text[max(text.rfind("| run: "), 0) :]
    return {
        "written": os.path.getmtime(path),
        "last_line": lines[-1].strip() if lines else "",
        "problems": problems,
        "total_steps": int(totals[-1]) if totals else None,
        "done": bool(ended) or old and any(re.search(r"\bDone\. \d+ steps in ", line) for line in lines[-20:]),
        "ended": ended,
        "command": commands[-1].strip() if (commands := _COMMAND.findall(text)) else "",
        "next": [command.strip() for command in _NEXT.findall(since_run)],
    }


def _log_rows(state: dict | None) -> list[tuple[str, str | Text]]:
    if not state:
        return []
    age = max(time.time() - state["written"], 0)
    written = f"{datetime.fromtimestamp(state['written']):%Y-%m-%d %H:%M:%S}, {terminal.duration(age)} ago"
    rows = []
    if state.get("ended"):
        how, what = state["ended"][0], terminal.visible(state["ended"][1])
        if parts := _FAILURE.match(what):
            rows = [("Run ended", f"{how}, {parts[1]}"), ("Cause", parts[2])]
            rows.append(("Checkpoint", f"{parts[4]} (the last complete one)" if parts[4] else parts[3]))
        else:
            rows = [("Run ended", f"{how}, {what}")]
    return [*rows, ("Last write", written)]


def _status(result: dict, state: dict, last_step: int | None) -> Text:
    """The answer in one line: the word, and where the run is."""
    step = f"step {result['current_step']:,}" + (f" of {last_step:,}" if last_step else "")
    ended = (state.get("ended") or [""])[0]
    where = f"{ended} at {step}" if ended else f"done at {step}" if state.get("done") else step
    return Text.assemble((result["status"], STATUS_STYLES[result["status"]]), f", {where}")


def _next_steps(result: dict, state: dict, path: str) -> list[tuple[str, str | list[str]]]:
    """What to run after reading the report."""
    steps: list[tuple[str, str | list[str]]] = []
    how, what = state.get("ended") or ("", "")
    bad = result["status"] in ("CRASHED", "WARNING")
    if bad:
        steps.append(("the whole loss curve, with the steps that stand out:", shlex.join(["pgs", "loss", path])))
    kept = _FAILURE.match(what)
    if how in ("failed", "interrupted", "terminated") and state["command"] and kept and kept[4]:
        again = "" if "--train.resume_from" in state["command"] else f" --train.resume_from {shlex.quote(kept[4])}"
        steps.append(("go on from the last complete checkpoint:", state["command"] + again))
    if not bad and state.get("next"):
        steps.append(("what the run suggests:", state["next"]))
    return steps


def _time_left(result: dict, last_step: int | None, done: bool, said: float | None = None) -> str:
    """said: what the trainer wrote on its last line, which counts evaluations and checkpoints."""
    if done:
        return "none: the run ended"
    if last_step is None:
        return "unknown (--max_steps N or --config gives the last step)"
    if result["current_step"] >= last_step:
        return "none: the last step is reached"
    if said is not None:
        return f"{terminal.duration(said)}, as the run said at its last step, evaluations and checkpoints counted in"
    if not result["step_time_s"]:
        return "unknown: the log has no step times"
    seconds = (last_step - result["current_step"]) * result["step_time_s"]
    return f"{terminal.duration(seconds)}, without evaluations and checkpoints"


def print_full(
    result: dict,
    console: Console | None = None,
    records: list[dict] | None = None,
    evals: list[dict] | None = None,
    state: dict | None = None,
    max_steps: int | None = None,
    path: str = "",
):
    """records: the logged metrics of the steps in `result`; evals: of the evaluations; state: see log_state; path: of
    the log, for the commands to run next."""
    console = console or terminal.make_console()
    state = state or {}
    if result["status"] == "NO_DATA" or not result.get("total_steps_logged"):
        last = [("Last line", terminal.visible(state["last_line"]) or "(the log is empty)")] if state else []
        status = Text(result["status"], STATUS_STYLES[result["status"]])
        terminal.facts(console, [("Status", status), *_log_rows(state), *last])
        issue = result["issues"][0]
        verdict = issue if issue.partition(": ")[0] in terminal.LEVELS else f"WARNING: {issue}"
        terminal.result(console, [verdict])
        if path and result["status"] == "CRASHED":
            terminal.next_steps(console, _next_steps(result, state, path))
        return
    records, evals = records or [], evals or []
    latest = records[-1] if records else {}
    n, step = result["total_steps_logged"], result["current_step"]
    last_step = max_steps or state.get("total_steps") or int(latest.get("total", 0)) or None
    of = f" of {last_step:,} ({step / last_step:.0%})" if last_step else ""
    if last_step and not (state.get("done") and step >= last_step):
        of += f", {max(last_step - step, 0):,} {'not run' if state.get('done') else 'remaining'}"
    earlier = "the 10 before" if n >= 20 else "the first half of them"
    trend = f"last {min(n, 10)} logged steps against {earlier}" if n > 1 else "one logged step"
    norms = [r["grad_norm"] for r in records[-50:] if math.isfinite(r.get("grad_norm", math.nan))]
    usual = f" (median of the last {len(norms)}: {statistics.median(norms):.4g})" if len(norms) > 1 else ""
    parts = ", ".join(f"{name} {latest[key]:.1f}s" for name, key in PARTS.items() if key in latest)
    sampled = "rollout_tok_s" in latest and "tok/s" not in latest
    ranks = ""
    if "tok/s_all" in latest:
        ranks = f" on rank 0 (all {latest.get('ranks', 0):.0f} ranks: {latest['tok/s_all']:,.0f} at the last step)"
    rows = [
        ("Status", _status(result, state, last_step)),
        *_log_rows(state),
        ("Step", f"{step:,}{of}"),
        (
            "Time left",
            _time_left(result, last_step, state.get("done", False), None if max_steps else latest.get("left")),
        ),
        *_loss_rows(result, trend),
        *_curves(records),
        *_more(latest),
        ("Learning rate", f"{result['current_lr']:.2e}"),
        ("Gradient norm", f"{result['current_grad_norm']}{usual}"),
        (
            "Speed",
            f"{result['tokens_per_sec']:,.0f} {'sampled ' * sampled}tok/s{ranks}, {result['step_time_s']:.2f}s per step"
            + (f" ({parts})" if parts else ""),
        ),
    ]
    if "latest_eval" in result:
        shown = ", ".join(f"{k} {v:.4g}" for k, v in sorted(result["latest_eval"].items()) if k != "step")
        rows.append(("Latest eval", f"step {result['latest_eval']['step']:,}: {shown}{_best(evals)}"))
    problems = [p for p in state.get("problems", []) if not p.startswith("end: ")]  # that one is above
    if problems:
        rows.append(("Log warnings", f"{len(problems):,}, last: {terminal.visible(problems[-1])}"))
    if (
        state
        and not (state["problems"] and state["last_line"].endswith(state["problems"][-1]))
        and not re.search(r"\bstep[= ]\d+|\| end: ", state["last_line"])
    ):
        rows.append(("Last line", terminal.visible(state["last_line"])))
    terminal.facts(console, rows)
    fine = "OK: Training is progressing normally."
    if state.get("done"):
        fine = f"OK: The run is over, and its steps look normal: {step:,}{f' of {last_step:,}' if last_step else ''}."
    found = [fine if "normally" in i else i for i in result["issues"]]
    if state.get("ended") and state["ended"][0] in ("interrupted", "terminated"):
        found.append(f"WARNING: the run was {state['ended'][0]} before its end; the lines above judge its steps.")
    quiet = max(300, 10 * result["step_time_s"])
    if state and not state["done"] and (last_step is None or step < last_step):
        age = time.time() - state["written"]
        if age > quiet:
            found.append(
                f"INFO: nothing was written to the log for {terminal.duration(age)}: the run may be over or stuck."
            )
    terminal.result(console, found)
    if path:
        terminal.next_steps(console, _next_steps(result, state, path))


def _loss_rows(result: dict, trend: str) -> list[tuple[str, str]]:
    loss, first = result["current_loss"], result["initial_loss"]
    moved = f"{result['loss_trend_pct']:+.2f}%"
    if result["kind"] == "train":
        return [
            ("Loss", f"{loss} (first {first}, improvement {result['improvement_pct']:.1f}%)"),
            ("Loss trend", f"{moved} ({trend})"),
            *([("Loss, start", result["course"])] if result["course"] else []),
        ]
    what = "Reward, start" if result["kind"] == "rl" else "KL, start"
    return [
        *([(what, result["course"])] if result["course"] else []),
        ("Loss", f"{loss} (first {first}; {trend}: {moved}): a surrogate, its level is not judged"),
    ]


def _curves(records: list[dict]) -> list[tuple[str, str]]:
    rows = []
    reward = "outcome/reward_all" if any("outcome/reward_all" in r for r in records) else "reward"
    for name, key in (("Loss", "loss"), ("Reward", reward)):
        values = [r[key] for r in records if key in r]
        if len(values) >= 2:
            rows.append((f"{name} curve", terminal.sparkline(values)))
    return rows


def _more(latest: dict) -> list[tuple[str, str]]:
    keys = {**MORE, "Distillation": tuple(k for k in latest if k.startswith(("kl/", "k1/")))}
    rows = [(part, ", ".join(f"{k} {latest[k]:.4g}" for k in names if k in latest)) for part, names in keys.items()]
    return [(part, shown) for part, shown in rows if shown]


def _best(evals: list[dict]) -> str:
    """The best evaluation so far, when it is not the latest: by reward where there is one, else by loss."""
    key, pick = ("reward", max) if evals and "reward" in evals[-1] else ("loss", min)
    found = [e for e in evals if math.isfinite(e.get(key, math.nan))]
    if len(found) < 2:
        return ""
    best = pick(found, key=lambda e: e[key])
    return "" if best is evals[-1] else f" (best {key} {best[key]:.4g}, step {best['step']:,})"


def _last_step(parser, path: str) -> int | None:
    """The number of steps a config asks for: train.max_steps, or train.steps of `pgs rl` and `pgs distill`."""
    import yaml

    from palingenesis.config import Config

    def read():
        with open(path, encoding="utf-8") as f:
            train = (yaml.safe_load(f) or {}).get("train") or {}
        return train["steps"] if "steps" in train else Config.from_yaml(path).train.max_steps

    steps = _args.load(parser, read)
    return steps if isinstance(steps, int) and steps > 0 else None


def main(argv: list[str] | None = None):

    parser = Parser(prog="pgs monitor", description=__doc__.split("\n")[0])
    parser.add_argument("--log_file", required=True, help="the run's log (`pgs monitor train.log` is the same)")
    parser.add_argument("--last", type=int, help="Only analyze last N steps")
    parser.add_argument("--brief", action="store_true", help="One-line output")
    parser.add_argument("--max_steps", type=int, help="Total expected training steps")
    parser.add_argument(
        "--config", help="Training config: takes max_steps from train.max_steps (rl, distill: train.steps)"
    )
    args = parser.parse_args(argv)
    if args.max_steps is None and args.config:
        args.max_steps = _last_step(parser, args.config)

    text = _args.read_text(parser, args.log_file)

    steps = parse_training_log(text)
    if args.last and len(steps) > args.last:
        steps = steps[-args.last :]

    state = log_state(args.log_file, text)
    from palingenesis.agent_tooling._logparse import parse_evals, parse_steps

    evals = parse_evals(text)
    result = analyze_run(steps, max_steps=args.max_steps, ended=state["ended"], evals=evals)
    if evals and result.get("total_steps_logged"):
        result["latest_eval"] = evals[-1]

    if args.brief:
        print_brief(result)
    else:
        console = terminal.make_console()
        terminal.title(console, "pgs monitor", args.log_file)
        shown = parse_steps(text)[-len(steps) :] if steps else []
        print_full(result, console, shown, evals, state, args.max_steps, args.log_file)

    sys.exit(0 if result["status"] == "HEALTHY" else 1)


if __name__ == "__main__":
    main()

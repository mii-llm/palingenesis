#!/usr/bin/env python3
"""All-in-one training health diagnostic.

Runs all available checks in sequence and produces a unified report.
Designed to be called by an AI agent to quickly determine if training
is healthy or what's wrong.

Usage:
    # Pre-training check (no GPU needed for masking + memory)
    python -m palingenesis.agent_tooling.diagnose --config configs/llama3_8b.yaml --mode pre

    # Post-training check (analyzes loss log)
    python -m palingenesis.agent_tooling.diagnose --config configs/llama3_8b.yaml --mode post --log_file train.log

    # Full check (requires GPU — runs gradient check too)
    python -m palingenesis.agent_tooling.diagnose --config configs/llama3_8b.yaml --mode full

Output: Structured JSON-compatible report suitable for agent consumption. Progress lines go to stderr, so with
--json stdout holds the report and nothing else. Without it, each check is printed when it finishes.
"""

import json
import re
import shlex
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack

from rich.console import Console
from rich.text import Text

from palingenesis import terminal
from palingenesis.agent_tooling import _args
from palingenesis.config import Config

ASSUMED_GPU_GB = 80.0  # on a machine without a GPU
MASKING_SAMPLES = 50

# Called when a check has finished: its name, its entry in the report, and the full result of the tool behind it (None:
# there is none), which holds more than the entry
OnCheck = Callable[[str, dict, dict | None], None]


def _add_check(report: dict, on_check: OnCheck | None, name: str, check: dict, raw: dict | None = None) -> None:
    report["checks"][name] = check
    if on_check is not None:
        on_check(name, check, raw)


def _validate_masking(config: Config, console: Console) -> dict:
    from palingenesis.agent_tooling.validate_masking import validate

    with terminal.stages(console, "2/3") as stage, ExitStack() as work:
        bar: list[Callable[[int], None]] = []

        def on_sample(done: int) -> None:
            if not bar:  # only now: the tokenizer and the data are read before
                stage("")
                bar.append(
                    work.enter_context(
                        terminal.progress(console, "masking validation", MASKING_SAMPLES, "samples at most", position="2/3")
                    )
                )
            bar[0](done)

        def on_stage(what: str) -> None:
            stage(f"masking validation, {what}")

        return validate(config, MASKING_SAMPLES, on_sample, on_stage)


def diagnose_pre(
    config: Config,
    gpu_memory_gb: float | None = None,
    on_check: OnCheck | None = None,
    console: Console | None = None,
) -> dict:
    """Pre-training diagnostics — no GPU needed. gpu_memory_gb: what the estimate must fit in (default: this machine's
    GPU, ASSUMED_GPU_GB without one). `console` gets the progress lines (default: stderr)."""
    if gpu_memory_gb is None:
        this_gpu = _this_gpu()
        gpu_memory_gb = this_gpu[0] if this_gpu else ASSUMED_GPU_GB
    console = console or terminal.make_console(sys.stderr)
    report = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": "pre", "checks": {}}

    # 1. Memory estimate
    console.print()
    with terminal.activity(console, "1/3", "memory estimate (model config, parameter count)"):
        from palingenesis.agent_tooling.profile_memory import estimate_memory

        mem = estimate_memory(config, gpu_memory_gb)
    check = {
        "status": "pass" if mem["fits"] else "fail",
        "estimated_gb": round(mem["total_estimated_gb"], 1),
        "available_gb": round(mem["gpu_memory_gb"], 2),
        "headroom_gb": round(mem["headroom_gb"], 1),
    }
    _add_check(report, on_check, "memory", check, mem)

    # 2. Masking validation
    console.print()
    masking = _validate_masking(config, console)
    has_critical = any("CRITICAL" in i or "BUG" in i for i in masking["issues"])
    check = {
        "status": "fail" if has_critical else "pass",
        "train_ratio": round(masking["total_trained"] / max(masking["total_tokens"], 1), 3),
        "samples_checked": masking["total_samples"],
        "issues": masking["issues"],
    }
    _add_check(report, on_check, "masking", check, masking)

    # 3. The trainer's own validation (hard errors fail, warnings warn)
    from palingenesis.config import ConfigError

    try:
        validation = [f"WARNING: {w}" for w in config.validate()]
        error = None
    except ConfigError as exc:
        error = str(exc)
        validation = [error]
    issues = validation + _check_config_sanity(config)
    check = {
        "status": "fail" if error is not None else ("pass" if not issues else "warn"),
        "issues": issues,
    }
    _add_check(report, on_check, "config", check, {"error": error})

    # Overall
    report["overall"] = "ISSUES_FOUND" if any(c["status"] == "fail" for c in report["checks"].values()) else "HEALTHY"
    return report


def diagnose_post(
    config: Config, log_file: str, on_check: OnCheck | None = None, console: Console | None = None
) -> dict:
    """Post-training diagnostics — analyzes loss logs. `console` gets the progress lines (default: stderr)."""
    console = console or terminal.make_console(sys.stderr)
    report = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": "post", "checks": {}}

    # 1. Loss analysis
    console.print()
    terminal.timed(console, f"running: analysis of the loss in {log_file}")
    from palingenesis.agent_tooling.check_loss import analyze_losses, parse_losses_from_text

    with open(log_file, encoding="utf-8", errors="replace") as f:  # it can hold the output of any program
        text = f.read()
    pairs = sorted(parse_losses_from_text(text))
    analysis = analyze_losses([value for _, value in pairs], steps=[step for step, _ in pairs])
    if pairs:
        check = {
            "status": "pass" if analysis.healthy else "fail",
            "steps": analysis.total_steps,
            "initial": round(analysis.initial_loss, 4),
            "final": round(analysis.final_loss, 4),
            "nan_count": len(analysis.nan_steps),
            "spike_count": len(analysis.spike_steps),
            "diverging": analysis.is_diverging,
            "issues": analysis.issues,
        }
        _add_check(report, on_check, "loss", check, {"analysis": analysis, "text": text})
    else:
        check = {"status": "fail", "issues": ["Could not parse loss values from log."]}
        _add_check(report, on_check, "loss", check)

    report["overall"] = "HEALTHY" if all(c["status"] == "pass" for c in report["checks"].values()) else "ISSUES_FOUND"
    return report


def diagnose_full(
    config: Config,
    gpu_memory_gb: float | None = None,
    on_check: OnCheck | None = None,
    console: Console | None = None,
) -> dict:
    """Full diagnostics — requires GPU. The arguments are those of diagnose_pre."""
    console = console or terminal.make_console(sys.stderr)
    report = diagnose_pre(config, gpu_memory_gb, on_check, console)
    report["mode"] = "full"

    # Add gradient check
    import torch

    if torch.cuda.is_available():
        console.print()
        terminal.timed(console, "running: gradient health check (1 forward-backward pass)")
        from palingenesis.agent_tooling.check_gradients import check_gradients

        grad_result = check_gradients(config, console)
        has_critical = any("CRITICAL" in i for i in grad_result["issues"])
        check = {
            "status": "fail" if has_critical else "pass",
            "total_grad_norm": round(grad_result["total_grad_norm"], 4),
            "loss": round(grad_result["loss"], 4),
            "dead_layers": len(grad_result.get("dead_layers", [])),
            "issues": grad_result["issues"],
        }
        _add_check(report, on_check, "gradients", check, grad_result)
    else:
        _add_check(report, on_check, "gradients", {"status": "skip", "reason": "No GPU available"})

    report["overall"] = "ISSUES_FOUND" if any(c["status"] == "fail" for c in report["checks"].values()) else "HEALTHY"
    return report


def _check_config_sanity(config: Config) -> list[str]:
    """Static config checks for common mistakes."""
    issues = []

    # LR sanity
    if config.train.learning_rate > 1e-3:
        issues.append(f"Learning rate {config.train.learning_rate} is very high for SFT. Consider 1e-5 to 5e-5.")
    if config.train.learning_rate < 1e-7:
        issues.append(f"Learning rate {config.train.learning_rate} is very low. Training may not converge.")

    # Batch size * grad accum
    effective_batch = config.train.per_device_batch_size * config.train.gradient_accumulation_steps
    if effective_batch < 4:
        issues.append(f"Effective batch size is {effective_batch} — very small. May be noisy.")
    if effective_batch > 512:
        issues.append(f"Effective batch size is {effective_batch} — very large. May need higher LR.")

    # Very long sequences: SeCO (one GPU) or Context Parallel (several)
    if config.data.max_seq_length > 32768 and not (config.parallel.context_parallel or config.memory.seco):
        issues.append(
            f"Sequence length is {config.data.max_seq_length}: run `pgs fit` to measure the options. Full "
            "activation checkpointing is cheaper than memory.seco until it stops fitting; memory.seco (single "
            "GPU, exact) is for longer rows and hybrid models; parallel.context_parallel splits rows across GPUs."
        )

    # Chunked loss for long sequences
    if config.data.max_seq_length > 4096 and not config.memory.chunked_loss and not config.memory.seco:
        issues.append(
            "Long sequences without chunked loss — CE will materialize huge logit tensor. "
            "Enable memory.chunked_loss=true."
        )

    # Gradient checkpointing
    if config.train.gradient_checkpointing == "none" and config.data.max_seq_length > 2048:
        issues.append("No activation checkpointing with long sequences — may OOM. Enable selective or full.")

    # Warmup
    if config.train.warmup_ratio == 0:
        issues.append("No warmup — first steps may have unstable gradients.")

    return issues


STATUS = {  # of a check: the word printed for it
    "pass": "OK",
    "warn": "WARNING",
    "fail": "CRITICAL",
    "skip": "SKIPPED",
}


def _gpu_text(asked: float | None, this_gpu: tuple[float, str] | None) -> str:
    """The memory the estimate is compared with, where the number comes from, and what this machine has."""
    here = f"this GPU has {this_gpu[0]:.1f} GiB ({this_gpu[1]})" if this_gpu else "no GPU here"
    if asked is not None:
        return f"{asked:g} GiB (--gpu)" + (f"; {here}" if this_gpu else "")
    if this_gpu:
        return f"{this_gpu[0]:.1f} GiB ({this_gpu[1]}); --gpu checks another size"
    return f"{ASSUMED_GPU_GB:g} GiB (assumed: {here}, --gpu sets it)"


def _this_gpu() -> tuple[float, str] | None:
    """The memory a job can plan with on this machine's GPU, in GiB, and the GPU's name."""
    import torch

    from palingenesis.accelerator import is_unified_memory, memory_budget_bytes

    if not torch.cuda.is_available():
        return None
    name = torch.cuda.get_device_name(0) + (", the host memory available now" if is_unified_memory() else "")
    return memory_budget_bytes(0) / 2**30, name


def _print_memory(console: Console, mem: dict, asked: float | None, this_gpu: tuple[float, str] | None) -> None:
    from palingenesis.agent_tooling.profile_memory import _verdict

    parts = [
        ("weights", mem["params_memory_gb"], ""),
        ("optimizer", mem["optimizer_memory_gb"], f" ({mem['optimizer_label']})"),
        ("gradients", mem["grad_memory_gb"], ""),
        ("DPO reference model", mem["reference_memory_gb"], ""),
        ("teachers", mem["teacher_memory_gb"], ""),
        ("teacher targets", mem["teacher_buffers_gb"], ""),
        ("vision tower", mem["vision_memory_gb"], ""),
        ("SeCO K/V cache", mem["kv_memory_gb"], ""),
        ("logits", mem["ce_peak_gb"], ""),
        ("activations", mem["activation_memory_gb"], f" (rough; gradient checkpointing: {mem['ac_mode']})"),
    ]
    need, have, rank = mem["total_estimated_gb"], mem["gpu_memory_gb"], mem["per_rank"]
    facts = [
        ("GPU", _gpu_text(asked, this_gpu)),
        ("Estimate", f"{need:.1f} GiB on one GPU, 10% overhead included"),
        ("Parts", ", ".join(f"{name} {gb:.1f}{note}" for name, gb, note in parts if gb)),
    ]
    if host := mem["activation_offload_host_gb"]:
        facts.append(("Host memory", f"{host:.1f} GiB, pinned (memory.activation_offload)"))
    terminal.facts(console, facts)
    issues = [_verdict("One GPU", need, have, mem["fits"])]
    if rank and "error" in rank:
        issues.append(f"WARNING: No estimate per rank: {rank['error']}")
    elif rank:
        each = _verdict("Each rank", rank["total_gb"], have, rank["fits"])
        level, message = each.split(": ", 1)
        note = "The status of this check is for one GPU without sharding."
        issues.append(f"{'INFO' if level == 'OK' else 'WARNING'}: {message[:-1]}, {rank['dims']}. {note}")
    terminal.issues(console, issues)


def _config_issues(issues: list[str], error: str | None) -> list[str]:
    """The issues with a level each, and one per setting that the trainer refuses."""
    found = []
    for issue in issues:
        if issue == error:
            head, *entries = issue.split("\n  ✗ ")
            found += [f"CRITICAL: {head} {' '.join(entry.split())}" for entry in entries or [""]]
        else:
            found.append(issue if issue.startswith("WARNING: ") else f"WARNING: {issue}")
    return found or ["OK: No error or warning."]


def _print_entry(console: Console, check: dict) -> None:
    """A check as the report holds it."""
    numbers = [
        ((k[0].upper() + k[1:]).replace("_gb", "_GiB").replace("_", " "), str(v))
        for k, v in check.items()
        if k not in ("status", "issues")
    ]
    if numbers:
        terminal.facts(console, numbers)
    unlabelled = "CRITICAL" if check["status"] == "fail" else "WARNING"
    issues = check.get("issues", ())
    terminal.issues(console, [i if i.split(": ")[0] in terminal.LEVELS else f"{unlabelled}: {i}" for i in issues])


def _print_body(
    console: Console, name: str, check: dict, raw: dict | None, asked: float | None, this_gpu: tuple[float, str] | None
) -> None:
    """What a check found, in the words of the command that does this check alone."""
    if raw is None:
        _print_entry(console, check)
    elif name == "memory":
        _print_memory(console, raw, asked, this_gpu)
    elif name == "masking":
        from palingenesis.agent_tooling import validate_masking

        validate_masking.print_report(raw, console, MASKING_SAMPLES, terminal.issues)
    elif name == "config":
        terminal.issues(console, _config_issues(check["issues"], raw["error"]))
    elif name == "loss":
        from palingenesis.agent_tooling import check_loss

        check_loss.print_report(raw["analysis"], console, raw["text"], terminal.issues)
    else:
        from palingenesis.agent_tooling import check_gradients

        check_gradients.print_report(raw, console, terminal.issues)


def _print_check(
    console: Console,
    name: str,
    check: dict,
    raw: dict | None = None,
    asked: float | None = None,
    this_gpu: tuple[float, str] | None = None,
) -> str:
    """One check: its name and its word, then what it found. Returns the word: the status, or the worst level among
    the printed issues when that is worse (a check passes with warnings)."""

    def body(to: Console) -> None:
        _print_body(to, name, check, raw, asked, this_gpu)

    word = STATUS[check["status"]]
    if word == "OK" and re.search(r"^  WARNING: ", terminal.rendered(body), re.MULTILINE):
        word = "WARNING"
    terminal.heading(console, name.capitalize())
    body(console)
    return word


def _in_short(name: str, check: dict, raw: dict | None) -> str:
    """What the table of the checks says beside the word."""
    if raw is None:
        issues = check.get("issues") or (check.get("reason", "no error or warning"),)
        return issues[0].partition(": ")[2] or issues[0]
    if name == "memory":
        return f"{raw['total_estimated_gb']:.1f} of {raw['gpu_memory_gb']:.0f} GiB on one GPU"
    if name == "masking":
        trained = terminal.share(raw["total_trained"], raw["total_tokens"])
        return f"{trained} of {raw['total_tokens']:,} tokens trained, {terminal.count(raw['total_samples'], 'sample')}"
    if name == "config":
        return terminal.count(len(check["issues"]), "issue") if check["issues"] else "no error or warning"
    if name == "loss":
        found = raw["analysis"]
        return f"{found.initial_loss:.4f} -> {found.final_loss:.4f}, {found.total_steps:,} logged steps"
    return f"total norm {raw['total_grad_norm']:.2e}, {len(raw['zero_tensors']):,} of {raw['num_layers']:,} tensors zero"


def _print_checks(console: Console, report: dict, words: dict[str, str], raws: dict[str, dict | None]) -> None:
    """Every check on one line, for the eye that starts at the end."""
    terminal.heading(console, "Checks")
    rows = [
        (name, Text(word, terminal.LEVELS.get(word, terminal.QUIET)),
         _in_short(name, report["checks"][name], raws.get(name)))
        for name, word in words.items()
    ]  # fmt: skip
    terminal.table(console, [("check", "left"), ("result", "left"), ("in short", "left")], rows)


def _print_verdict(console: Console, report: dict, words: dict[str, str]) -> None:
    failed, warned, skipped = (
        [name for name, word in words.items() if word == wanted] for wanted in ("CRITICAL", "WARNING", "SKIPPED")
    )
    if report["overall"] == "HEALTHY":
        verdict = "OK: overall HEALTHY, no check failed"
    else:
        verdict = f"CRITICAL: overall ISSUES_FOUND, {len(failed)} of {len(words)} checks failed: {', '.join(failed)}"
    if warned:
        verdict += f"; warnings in: {', '.join(warned)}"
    if skipped:
        verdict += f"; not run: {', '.join(skipped)}"
    terminal.result(console, [verdict + "."])


def print_report(report: dict, console: Console | None = None):
    """A finished report: one section per check, then the overall verdict."""
    console = console or terminal.make_console()
    words = {name: _print_check(console, name, check) for name, check in report["checks"].items()}
    _print_checks(console, report, words, {})
    _print_verdict(console, report, words)


def _next_step(name: str, word: str, raw: dict | None, config: Config, args) -> tuple[str, list[str]]:
    """What to do about a check that found something: a sentence, and a command (or none)."""
    path = args.config
    gpu = ["--gpu", f"{args.gpu_memory_gb:g}"] if args.gpu_memory_gb is not None else []
    if name == "memory":
        if raw["per_rank"]:
            return "the parts of each rank's memory:", ["pgs", "profile", path, *gpu]
        return "measure which memory settings fit:", ["pgs", "fit", path, *gpu]
    if name == "masking":
        if not raw["total_samples"]:
            from palingenesis.agent_tooling.validate_masking import _no_samples_hint

            return _no_samples_hint(config, raw), []
        return "which tokens are trained, sample by sample:", ["pgs", "inspect", path]
    if name == "config":
        return "after changing the config:", ["pgs", "diagnose", path, "--mode", args.mode, *gpu]
    if name == "loss":
        if raw is None:
            return "the log must hold the step lines of pgs train / rl / distill (step=... loss=...).", []
        if raw["analysis"].nan_steps or raw["analysis"].inf_steps:
            return "the gradients of one step (it needs a GPU):", ["pgs", "gradients", path]
        return "what the loss is computed on:", ["pgs", "validate", path]
    if word == "SKIPPED":
        return "the gradients, on a machine with a GPU:", ["pgs", "gradients", path]
    return "the rows the gradients were computed on:", ["pgs", "inspect", path, "--num_samples", "2"]


def main(argv: list[str] | None = None):
    parser = _args.config_parser("diagnose", "All-in-one training diagnostic")
    parser.add_argument("--mode", choices=["pre", "post", "full"], default="pre", help="before a run (memory, masking, config), after it (its log), or both")
    parser.add_argument("--log_file", help="Training log file (for post mode)")
    parser.add_argument(
        "--gpu_memory_gb",
        "--gpu",
        type=float,
        default=None,
        dest="gpu_memory_gb",
        help=f"GPU memory in GiB (default: this GPU's, {ASSUMED_GPU_GB:g} without one)",
    )
    parser.add_argument("--json", action="store_true", help="Output as JSON (for agent consumption)")
    args, config = _args.config_command(parser, argv)
    if args.mode == "post":
        if not args.log_file:
            print("pgs diagnose: error: --log_file required for post mode", file=sys.stderr)
            sys.exit(1)
        _args.read_text(parser, args.log_file)  # a path that cannot be read is a usage error, not a finding

    asked, words, raws = args.gpu_memory_gb, {}, {}
    this_gpu = _this_gpu() if args.mode != "post" else None
    if args.json:
        console, on_check = terminal.make_console(sys.stderr), None
    else:
        console = terminal.make_console()
        terminal.title(console, "pgs diagnose", config.model.name_or_path)
        subject = ("Log", args.log_file) if args.mode == "post" else ("Data", _args.data_name(config))
        terminal.facts(console, [terminal.job_fact(), ("Mode", args.mode), subject])

        def on_check(name: str, check: dict, raw: dict | None) -> None:
            words[name], raws[name] = _print_check(console, name, check, raw, asked, this_gpu), raw

    gpu_gb = asked if asked is not None else this_gpu[0] if this_gpu else ASSUMED_GPU_GB
    if args.mode == "pre":
        report = diagnose_pre(config, gpu_gb, on_check, console)
    elif args.mode == "post":
        report = diagnose_post(config, args.log_file, on_check, console)
    else:  # full
        report = diagnose_full(config, gpu_gb, on_check, console)

    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        _print_checks(console, report, words, raws)
        _print_verdict(console, report, words)
        steps = []
        for name, word in words.items():
            if word != "OK":
                text, command = _next_step(name, word, raws[name], config, args)
                steps.append((text, shlex.join(command) if command else []))
        if not steps and args.mode != "post":
            steps.append(("the fastest memory settings for this GPU:", shlex.join(["pgs", "fit", args.config])))
        terminal.next_steps(console, steps)

    sys.exit(0 if report["overall"] == "HEALTHY" else 1)


if __name__ == "__main__":
    main()

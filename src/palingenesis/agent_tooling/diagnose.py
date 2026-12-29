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
--json stdout holds the report and nothing else.
"""

import json
import sys
import time

from rich.console import Console
from rich.text import Text

from palingenesis import terminal
from palingenesis.agent_tooling import _args
from palingenesis.config import Config


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def diagnose_pre(config: Config, gpu_memory_gb: float = 80.0) -> dict:
    """Pre-training diagnostics — no GPU needed."""
    report = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": "pre", "checks": {}}

    # 1. Memory estimate
    _progress("Running memory estimate...")
    from palingenesis.agent_tooling.profile_memory import estimate_memory

    mem = estimate_memory(config, gpu_memory_gb)
    report["checks"]["memory"] = {
        "status": "pass" if mem["fits"] else "fail",
        "estimated_gb": round(mem["total_estimated_gb"], 1),
        "available_gb": mem["gpu_memory_gb"],
        "headroom_gb": round(mem["headroom_gb"], 1),
    }

    # 2. Masking validation
    _progress("Running masking validation (50 samples)...")
    from palingenesis.agent_tooling.validate_masking import validate

    masking = validate(config, num_samples=50)
    has_critical = any("CRITICAL" in i or "BUG" in i for i in masking["issues"])
    report["checks"]["masking"] = {
        "status": "fail" if has_critical else "pass",
        "train_ratio": round(masking["total_trained"] / max(masking["total_tokens"], 1), 3),
        "samples_checked": masking["total_samples"],
        "issues": masking["issues"],
    }

    # 3. The trainer's own validation (hard errors fail, warnings warn)
    from palingenesis.config import ConfigError

    try:
        validation = [f"WARNING: {w}" for w in config.validate()]
        errored = False
    except ConfigError as exc:
        validation, errored = [str(exc)], True
    issues = validation + _check_config_sanity(config)
    report["checks"]["config"] = {
        "status": "fail" if errored else ("pass" if not issues else "warn"),
        "issues": issues,
    }

    # Overall
    report["overall"] = "ISSUES_FOUND" if any(c["status"] == "fail" for c in report["checks"].values()) else "HEALTHY"
    return report


def diagnose_post(config: Config, log_file: str) -> dict:
    """Post-training diagnostics — analyzes loss logs."""
    report = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": "post", "checks": {}}

    # 1. Loss analysis
    _progress(f"Analyzing loss from: {log_file}")
    from palingenesis.agent_tooling.check_loss import analyze_losses, parse_losses_from_text

    with open(log_file) as f:
        text = f.read()
    pairs = parse_losses_from_text(text)
    if pairs:
        pairs = sorted(pairs)
        analysis = analyze_losses([value for _, value in pairs], steps=[step for step, _ in pairs])
        report["checks"]["loss"] = {
            "status": "pass" if analysis.healthy else "fail",
            "steps": analysis.total_steps,
            "initial": round(analysis.initial_loss, 4),
            "final": round(analysis.final_loss, 4),
            "nan_count": len(analysis.nan_steps),
            "spike_count": len(analysis.spike_steps),
            "diverging": analysis.is_diverging,
            "issues": analysis.issues,
        }
    else:
        report["checks"]["loss"] = {"status": "fail", "issues": ["Could not parse loss values from log."]}

    report["overall"] = "HEALTHY" if all(c["status"] == "pass" for c in report["checks"].values()) else "ISSUES_FOUND"
    return report


def diagnose_full(config: Config, gpu_memory_gb: float = 80.0) -> dict:
    """Full diagnostics — requires GPU."""
    report = diagnose_pre(config, gpu_memory_gb)
    report["mode"] = "full"

    # Add gradient check
    import torch

    if torch.cuda.is_available():
        _progress("Running gradient health check (1 forward-backward pass)...")
        from palingenesis.agent_tooling.check_gradients import check_gradients

        grad_result = check_gradients(config)
        has_critical = any("CRITICAL" in i for i in grad_result["issues"])
        report["checks"]["gradients"] = {
            "status": "fail" if has_critical else "pass",
            "total_grad_norm": round(grad_result["total_grad_norm"], 4),
            "loss": round(grad_result["loss"], 4),
            "dead_layers": len(grad_result.get("dead_layers", [])),
            "issues": grad_result["issues"],
        }
    else:
        report["checks"]["gradients"] = {"status": "skip", "reason": "No GPU available"}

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


STATUS = {  # of a check: the word printed for it, and its colour
    "pass": ("OK", terminal.GOOD),
    "warn": ("WARNING", terminal.WARN),
    "fail": ("ERROR", terminal.BAD),
    "skip": ("SKIPPED", terminal.QUIET),
}


def print_report(report: dict, console: Console | None = None):
    """One section per check: its status, its numbers, its issues; then the overall verdict."""
    console = console or terminal.make_console()
    for name, check in report["checks"].items():
        word, style = STATUS[check["status"]]
        console.print()
        terminal.paragraph(console, Text.assemble((name.capitalize(), terminal.NAME), "  ", (word, style)))
        numbers = [(k.replace("_", " "), str(v)) for k, v in check.items() if k not in ("status", "issues")]
        if numbers:
            terminal.facts(console, numbers)
        terminal.issues(console, check.get("issues", ()))
    failed = [name for name, check in report["checks"].items() if check["status"] == "fail"]
    console.print()
    if report["overall"] == "HEALTHY":
        warned = any(check["status"] == "warn" for check in report["checks"].values())
        verdict = "OK: overall HEALTHY, no check failed" + (" (see the warnings above)." if warned else ".")
    else:
        verdict = f"CRITICAL: overall ISSUES_FOUND in {', '.join(failed)}."
    terminal.issues(console, [verdict])


def main(argv: list[str] | None = None):
    parser = _args.config_parser("diagnose", "All-in-one training diagnostic")
    parser.add_argument("--mode", choices=["pre", "post", "full"], default="pre")
    parser.add_argument("--log_file", help="Training log file (for post mode)")
    parser.add_argument("--gpu_memory_gb", "--gpu", type=float, default=80.0, dest="gpu_memory_gb")
    parser.add_argument("--json", action="store_true", help="Output as JSON (for agent consumption)")
    args, config = _args.config_command(parser, argv)
    if args.mode == "post" and not args.log_file:
        parser.error("--mode post needs --log_file")
    if args.mode == "post":
        _args.read_text(parser, args.log_file)  # a path that cannot be read is a usage error, not a finding

    console = terminal.make_console(sys.stderr if args.json else sys.stdout)
    if not args.json:
        terminal.title(console, "pgs diagnose", config.model.name_or_path)
        subject = ("Log", args.log_file) if args.mode == "post" else ("Data", _args.data_name(config))
        terminal.facts(console, [terminal.job_fact(), ("Mode", args.mode), subject])
    if args.mode == "pre":
        report = diagnose_pre(config, args.gpu_memory_gb)
    elif args.mode == "post":
        report = diagnose_post(config, args.log_file)
    else:  # full
        report = diagnose_full(config, args.gpu_memory_gb)

    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print_report(report, console)

    sys.exit(0 if report["overall"] == "HEALTHY" else 1)


if __name__ == "__main__":
    main()

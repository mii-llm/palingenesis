#!/usr/bin/env python3
"""Audit the trajectories of an RL or distillation run: signals over steps, what to read, where to look.

Usage:
    pgs audit outputs/rl                               # the run's dumps and eval_tasks: report, exit 1 on findings
    pgs audit outputs/rl --out outputs/rl/audit        # + the audit packet (index.md, cases/, AGENT_AUDIT.md)
    pgs audit eval/ckpt_a eval/ckpt_b --out audit/     # `pgs eval` outputs as checkpoints, in this order
    pgs audit outputs/rl --since 200 --per-kind 8 --json
    pgs audit outputs/rl --set no_new_info.streak=6 --plugin my_checks.py
    pgs audit outputs/rl --out outputs/rl/audit --wandb my-project

Needs logging.dump_trajectories (RL, pgs distill) or eval_tasks / pgs eval samples. See palingenesis.audit.

Exit codes: 0 no findings, 1 findings (hypotheses or flagged trends), 2 a usage error (a path, a setting, a plugin).
"""

import argparse
import json
import sys
from pathlib import Path


def _settings(items: list[str]) -> list[tuple[str, str, str]]:
    out = []
    for item in items:
        target, _, value = item.partition("=")
        part, _, key = target.partition(".")
        if not (part and key and value):
            raise ValueError(f"--set {item!r}: expected <signal or selector>.<setting>=<value>")
        out.append((part, key, value))
    return out


def configure(settings: list[tuple[str, str, str]]) -> None:
    from palingenesis.audit.registry import SELECTORS, SIGNALS

    for part, key, value in settings:
        target = SIGNALS.get(part) or SELECTORS.get(part)
        if target is None:
            raise ValueError(
                f"--set {part}.{key}: no signal or selector named {part!r} ({', '.join([*SIGNALS, *SELECTORS])})"
            )
        from palingenesis.audit.registry import set_setting

        try:
            set_setting(target, key, value)
        except ValueError as e:
            raise ValueError(f"--set {part}.{key}={value}: {e}") from None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Audit RL / distillation trajectories", prog="pgs audit")
    parser.add_argument("paths", nargs="*", help="run output_dirs, rollouts/ directories or `pgs eval` outputs")
    parser.add_argument("--out", help="write the audit packet here (Markdown cases, report.json, AGENT_AUDIT.md)")
    parser.add_argument("--since", type=int, help="only steps >= this one")
    parser.add_argument("--until", type=int, help="only steps <= this one")
    parser.add_argument("--per-kind", type=int, default=5, help="cases per reason (default 5)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the control sample")
    parser.add_argument("--success-reward", type=float, help="a success in the reward's units (default: automatic)")
    parser.add_argument("--failure-reward", type=float, help="a failure in the reward's units (default: below success)")
    parser.add_argument(
        "--set", action="append", default=[], metavar="PART.KEY=VALUE", help="a signal's or selector's setting"
    )
    parser.add_argument("--plugin", action="append", default=[], help="a module or .py file registering more parts")
    parser.add_argument("--json", action="store_true", help="the report as JSON")
    parser.add_argument("--wandb", metavar="PROJECT", help="log the audit to a wandb run in this project")
    parser.add_argument("--wandb-group", help="wandb group (default: the first path's directory name)")
    parser.add_argument("--wandb-entity", help="wandb entity")
    parser.add_argument("--list", action="store_true", help="list the signals, selectors, rules and sources, then exit")
    args = parser.parse_args(argv)

    from palingenesis.audit import Options, discover, print_report, registry, run_audit, to_dict, write_packet

    registry.load_builtins()
    registry.load_entry_points()
    for plugin in args.plugin:
        try:
            registry.load_plugin(plugin)
        except Exception as e:  # noqa: BLE001 — a plugin that cannot load is a usage error (exit 2), not a finding
            print(f"pgs audit: plugin {plugin}: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
    if args.list:
        for title, table in (("signals", registry.SIGNALS), ("selectors", registry.SELECTORS)):
            print(f"{title}:")
            for name, part in table.items():
                print(f"  {name:<22} {getattr(part, 'description', '')}")
        print("hypothesis rules: " + ", ".join(registry.HYPOTHESES))
        print("sources: " + ", ".join(registry.SOURCES))
        return 0
    if not args.paths:
        parser.error("give a run's output_dir, a rollouts/ directory or a `pgs eval` output (or --list)")
    if args.per_kind < 1:
        parser.error(f"--per-kind must be 1 or more, got {args.per_kind}")
    if args.failure_reward is not None and (args.success_reward is None or args.failure_reward >= args.success_reward):
        parser.error("--failure-reward needs --success-reward, and must be below it")
    try:
        configure(_settings(args.set))
    except ValueError as e:
        print(f"pgs audit: {e}", file=sys.stderr)
        return 2

    if args.wandb:
        try:
            import wandb  # noqa: F401  (checked before the audit runs: a missing wandb is a usage error)
        except ImportError:
            print("pgs audit: --wandb needs wandb: pip install wandb", file=sys.stderr)
            return 2
    try:
        sources = discover(args.paths)
    except (OSError, ValueError) as e:
        print(f"pgs audit: {e}", file=sys.stderr)
        return 2
    options = Options(seed=args.seed, per_kind=args.per_kind, since=args.since, until=args.until,
                      success_reward=args.success_reward, failure_reward=args.failure_reward)  # fmt: skip
    result = run_audit(sources, options)
    try:
        packet = write_packet(result, args.out) if args.out else None
    except OSError as e:  # a folder that cannot be written is a usage error, not a finding
        print(f"pgs audit: cannot write the packet to {args.out}: {e}", file=sys.stderr)
        return 2
    report = to_dict(result)
    if packet is not None:
        report["packet"] = str(packet)
    if args.wandb:
        from palingenesis.audit.wandb_export import export

        group = args.wandb_group or Path(args.paths[0]).resolve().name
        try:
            report["wandb"] = export(result, packet, project=args.wandb, group=group, entity=args.wandb_entity)
        except Exception as e:  # noqa: BLE001 — auth, network: the report still prints, then exit 2
            report["wandb_error"] = f"{type(e).__name__}: {e}"
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print_report(report, str(packet) if packet else None)
        if report.get("wandb"):
            print(f"  wandb: {report['wandb']}\n")
    if report.get("wandb_error"):
        print(f"pgs audit: the wandb export failed: {report['wandb_error']}", file=sys.stderr)
        return 2
    return 0 if report["status"] == "HEALTHY" else 1


if __name__ == "__main__":
    sys.exit(main())

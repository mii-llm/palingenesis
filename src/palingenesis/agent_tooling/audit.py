#!/usr/bin/env python3
"""Audit the trajectories of an RL or distillation run: signals over steps, what to read, where to look.

Usage:
    pgs audit outputs/rl                               # the run's dumps and eval_tasks: report, exit 1 on findings
    pgs audit outputs/rl --out outputs/rl/audit        # + the audit packet (index.md, cases/, AGENT_AUDIT.md)
    pgs audit eval/ckpt_a eval/ckpt_b --out audit/     # `pgs eval` outputs as checkpoints, in this order
    pgs audit outputs/rl --since 200 --per-kind 8 --json
    pgs audit outputs/rl --set no_new_info.streak=6 --plugin my_checks.py
    pgs audit outputs/rl --out outputs/rl/audit --wandb my-project   # the cases as a wandb table, the packet
    pgs audit outputs/rl --trackio my-project                        # the cases as trackio traces (local)

Needs logging.dump_trajectories (RL, pgs distill) or eval_tasks / pgs eval samples. See palingenesis.audit.

Exit codes: 0 no findings, 1 findings (hypotheses or flagged trends), 2 a usage error (a path, a setting, a plugin,
a tracker that is not installed) or a failed wandb / trackio export (the report prints first).
"""

import shlex
import sys
from itertools import groupby
from pathlib import Path

from palingenesis import terminal
from palingenesis._help import Parser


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


def _installed(module: str) -> bool:
    try:
        __import__(module)
    except ImportError:
        return False
    return True


def _reading(console):
    """run_audit's `reading`: says which source is read; the sources of one kind (evaluations at many steps) are one
    count."""

    def follow(sources):
        for kind, same in groupby(sources, key=lambda source: source.kind):
            group = list(same)
            if len(group) == 1:
                with terminal.activity(console, "", f"read {group[0].label}"):
                    yield group[0]
                continue
            with terminal.progress(console, f"read {kind}", len(group), "sources") as done:
                for n, source in enumerate(group):
                    done(n)
                    yield source

    return follow


def main(argv=None):
    parser = Parser(description="Audit RL / distillation trajectories", prog="pgs audit")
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
    parser.add_argument("--trackio", metavar="PROJECT", help="log the audit to a trackio run: the cases as traces")
    parser.add_argument("--trackio-group", help="trackio group (default: the first path's directory name)")
    parser.add_argument("--list", action="store_true", help="list the signals, selectors, rules and sources, then exit")
    args = parser.parse_args(argv)

    from palingenesis.audit import Options, discover, print_report, registry, run_audit, to_dict, write_packet

    registry.load_builtins()
    registry.load_entry_points()
    for plugin in args.plugin:
        try:
            registry.load_plugin(plugin)
        except Exception as e:  # noqa: BLE001 — a plugin that cannot load is a usage error (exit 2), not a finding
            print(f"pgs audit: error: plugin {plugin}: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
    if args.list:
        console = terminal.make_console()
        terminal.title(console, "pgs audit --list")
        for title, table in (("Signals", registry.SIGNALS), ("Selectors", registry.SELECTORS)):
            terminal.heading(console, title)
            terminal.facts(console, [(name, getattr(part, "description", "")) for name, part in table.items()])
        console.print()
        rules, readers = ", ".join(registry.HYPOTHESES), ", ".join(registry.SOURCES)
        terminal.facts(console, [("Hypothesis rules", rules), ("Sources", readers)])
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
        print(f"pgs audit: error: {e}", file=sys.stderr)
        return 2

    for tracker in ("wandb", "trackio"):  # checked before the audit runs: a missing tracker is a usage error
        if getattr(args, tracker) and not _installed(tracker):
            print(f"pgs audit: error: --{tracker} needs {tracker}: pip install {tracker}", file=sys.stderr)
            return 2
    try:
        sources = discover(args.paths)
    except (OSError, ValueError) as e:
        print(f"pgs audit: error: {e}", file=sys.stderr)
        return 2
    options = Options(seed=args.seed, per_kind=args.per_kind, since=args.since, until=args.until,
                      success_reward=args.success_reward, failure_reward=args.failure_reward)  # fmt: skip
    console = terminal.make_console(sys.stderr if args.json else None)
    if not args.json:
        terminal.title(console, "pgs audit", ", ".join(args.paths))
        if started := terminal.log_facts(console):
            terminal.facts(console, started)
        console.print()
    result = run_audit(sources, options, _reading(console))
    packet = None
    try:
        if args.out:
            with terminal.activity(console, "", f"write the packet, {len(result.cases)} cases"):
                packet = write_packet(result, args.out)
    except OSError as e:  # a folder that cannot be written is a usage error, not a finding
        print(f"pgs audit: error: cannot write the packet to {args.out}: {e}", file=sys.stderr)
        return 2
    report = to_dict(result)
    if packet is not None:
        report["packet"] = str(packet)
    default_group = Path(args.paths[0]).resolve().name
    exports = {}  # tracker -> what logs the audit there (given the cases' trajectories) and says where it went
    if args.wandb:
        from palingenesis.audit import wandb_export

        exports["wandb"] = lambda trajectories: wandb_export.export(
            result,
            packet,
            project=args.wandb,
            group=args.wandb_group or default_group,
            entity=args.wandb_entity,
            trajectories=trajectories,
        )
    if args.trackio:
        from palingenesis.audit import trackio_export

        def to_trackio(trajectories):
            group = args.trackio_group or default_group
            name = trackio_export.export(result, project=args.trackio, group=group, trajectories=trajectories)
            return f"project {args.trackio}, run {name} (trackio show --project {args.trackio})"

        exports["trackio"] = to_trackio
    trajectories = None
    for tracker, export in exports.items():
        try:
            if trajectories is None:  # read back once for both trackers
                from palingenesis.audit.export import selected_trajectories

                with terminal.activity(console, "", f"read the {len(result.cases)} cases again"):
                    trajectories = selected_trajectories(result)
            with terminal.activity(console, "", f"log the audit to {tracker}"):
                report[tracker] = export(trajectories)
        except Exception as e:  # noqa: BLE001 — auth, network, a full disk: the report still prints, then exit 2
            report[f"{tracker}_error"] = f"{type(e).__name__}: {e}"
    if args.json:
        print(terminal.strict_json_dumps(report, indent=2, default=str))
    else:
        print_report(report, str(packet) if packet else None, console, result=result,
                     subject=shlex.join(args.paths), titled=True)  # fmt: skip
    failed = [tracker for tracker in exports if report.get(f"{tracker}_error")]
    for tracker in failed:
        print(f"pgs audit: error: the {tracker} export failed: {report[f'{tracker}_error']}", file=sys.stderr)
    if failed:
        return 2
    return 0 if report["status"] == "HEALTHY" else 1


if __name__ == "__main__":
    sys.exit(main())

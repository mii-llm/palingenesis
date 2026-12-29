"""`pgs scenario`: data, audits, exports and layouts for multi-role RL (palingenesis.rl.scenarios).

    pgs scenario patterns                             # patterns over your own RL dataset: roles, row fields, options
    pgs scenario check --config rl.yaml [--n N]       # your rows against the config's pattern, then the audit on them
    pgs scenario list
    pgs scenario generate take_away --n 2000 --seed 0 --out data/take_away.jsonl
    pgs scenario audit take_away [--n 500]            # oracle partners must earn the reward, degenerate ones must not
    pgs scenario export runs/x/rollouts --format sft --out sft.jsonl [--roles lead --min-reward 1]
    pgs scenario export runs/x/rollouts --format dpo --out pairs.jsonl [--margin 0.5]
    pgs scenario plan --config rl.yaml --params-b 0.8 --nodes 2 --gpus-per-node 8 --gpu-memory-gb 80
    pgs scenario plan --config rl.yaml --params-b 4 --nodes 2 --gpus-per-node 8 --engine-gpus 8 --hosts n1,n2

Training itself is `pgs rl --config <a config with a scenario: section>`.
"""

from __future__ import annotations

import contextlib
import json
import math
import shlex
import sys
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from rich.text import Text

from palingenesis import terminal
from palingenesis._help import Parser


def describe_patterns() -> list[dict]:
    """The patterns (scenarios over a dataset you bring): roles, row fields, options and scripted partners."""
    import inspect

    from palingenesis.rl.scenarios.base import PATTERNS, Scenario, build_scenario, scenario_class

    out = []
    for name in PATTERNS:
        cls = scenario_class(name)
        options: dict[str, object] = {}
        for klass in cls.__mro__:
            if klass in (Scenario, object):
                break
            for key, parameter in inspect.signature(klass.__init__).parameters.items():
                hidden = ("weights", *getattr(cls, "hidden_options", ()))
                if parameter.default is not inspect.Parameter.empty and key not in hidden:
                    options.setdefault(key, parameter.default)
        scenario = build_scenario(name)
        out.append(
            {
                "pattern": name,
                "summary": (inspect.getdoc(inspect.getmodule(cls)) or "").split("\n")[0].split(": ", 1)[-1],
                "roles": list(scenario.roles),
                "outcome": scenario.outcome,
                "scored_by": "the rewards: section" if scenario.uses_rewards else "the environment's tests",
                "fields": dict(scenario.fields),
                "options": options,
                "weights": scenario.weights,
                "partners": {role: list(table) for role, table in scenario.partners().items()},
            }
        )
    return out


def opening(session) -> list[dict]:
    """The messages a session started from (everything before its first assistant message)."""
    out = []
    for message in session.messages:
        if message.get("role") == "assistant":
            break
        out.append(message)
    return out


def run_audit(console, live, scenario, rows: list[dict], seed: int, loop=None, show: bool = True) -> tuple:
    """Audit `scenario` on `rows`, each result printed as soon as it is known (`show`), the progress on `live`.
    Returns the report, the oracles below their floor ({role: (floor, reward per row)}) and the work done, as text."""
    partners = [(role, name) for role, table in scenario.partners().items() for name in table if role in scenario.roles]
    degenerate = [f"{role}/{name}" for role, name in partners if name != "oracle"]
    width = 11 + max(8, *map(len, [*scenario.roles, *degenerate]))
    columns = [("partner", width, "left"), ("must", 7, "left"), ("mean reward", 11, "right"), ("result", None, "left")]
    table = terminal.Rows(console, columns)
    total = len(rows) * (1 + len(degenerate))
    unpaid: dict[str, tuple[float, list]] = {}

    def on_result(kind: str, name: str, value: float, bound: float, per_row: list) -> None:
        oracle = kind == "oracle"
        failed = not value >= bound if oracle else value > 1e-9
        if oracle and failed:
            unpaid[name] = bound, per_row
        if not show:
            return
        state = [("FAIL", terminal.BAD)] if failed else []
        if math.isnan(value):
            state += [", " if failed else "", ("not scored", terminal.WARN)]
        shown = "-" if math.isnan(value) else f"{value:+.3f}"
        needs = f">= {bound:.2f}" if oracle else "<= 0"
        table.row(f"{kind:<10} {name}", needs, shown, Text.assemble(*(state or [("ok", terminal.GOOD)])))

    start = time.monotonic()
    if show and not terminal.is_live(live):
        terminal.timed(live, "running: audit with the scripted partners", f"{total:,} episodes")
        console.print()
    if show:
        table.header()
    with terminal.progress(live, "audit", total, "episodes", logged=show) as update:
        report = scenario.audit(seed=seed, rows=rows, loop=loop, on_episode=update, on_result=on_result)
    seconds = time.monotonic() - start
    if show:
        terminal.note(console, "mean reward per session")
    return report, unpaid, f"{total:,} episodes, {terminal.took(seconds)}"


def untested(audit: dict) -> list[str]:
    """The partners of an audit that say nothing."""
    names = [name for name, value in audit["degenerate"].items() if math.isnan(value)]
    if not names:
        return []
    these = "these partners are" if len(names) > 1 else "this partner is"
    return [f"WARNING: degenerate {', '.join(names)}: no session was scored, so {these} not tested"]


def unpaid_rows(scenario, floor: float, per_row: list, rows: list[dict], numbers: list[int]) -> str:
    """On which rows an oracle earned less than its floor, and the reference answer of the first."""
    low = [i for i, value in enumerate(per_row) if value is None or value < floor]
    if not low:  # a mean below the floor by a rounding error
        return "no single row is below the floor"
    unscored = sum(value is None for value in per_row)
    gold = scenario.gold(rows[low[0]])
    return (
        f"below {floor:.2f} on {len(low)} of {len(rows)} rows"
        + (f" ({unscored} not scored)" if unscored else "")
        + f"; first: row {numbers[low[0]]}, {scenario.gold_field} = "
        + ("(none)" if gold is None else repr(terminal.shorten(gold, 100)))
    )


def check(path: str, n: int | None = None, seed: int = 0, as_json: bool = False) -> int:
    """Validate the dataset of an RL config against its scenario: the fields each row needs, the rewards, one
    rendered prompt per role (and per language), then the audit on the rows themselves. 1 on any failure."""
    import asyncio
    import random

    from palingenesis.rl.config import RLConfig, RLConfigError
    from palingenesis.rl.scenarios.base import build_scenario
    from palingenesis.rl.scenarios.runtime import play

    console = terminal.make_console()
    live = terminal.make_console(sys.stderr) if as_json else console
    details: dict[str, str] = {}  # {start of a failure: more about it}; not in the JSON
    work = ""
    report: dict = {"config": path, "failures": [], "warnings": [], "prompts": [], "audit": None}
    failures, say = report["failures"], (lambda text: None) if as_json else (lambda text: terminal.echo(console, text))

    def fact(label: str, value: str) -> None:
        if not as_json:
            terminal.facts(console, [(f"{label:<8}", value)])

    def done() -> int:
        if as_json:
            print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
        else:
            found = [f"{'CRITICAL' if failures else 'OK'}: scenario check: {'FAILED' if failures else 'passed'}{work}"]
            for failure in failures:
                more = "".join(f"; {detail}" for start, detail in details.items() if failure.startswith(start))
                found.append(f"CRITICAL: {failure}{more}")
            found += [f"WARNING: {warning}" for warning in report["warnings"]]
            terminal.result(console, found + (untested(report["audit"]) if report["audit"] else []))
            if not failures:
                terminal.next_steps(console, [("train on it:", f"pgs rl --config {shlex.quote(path)}")])
        return 1 if failures else 0

    if not as_json:
        terminal.title(console, "pgs scenario check", path)
        for label, value in [*terminal.log_facts(console), ("Seed", str(seed))]:
            fact(label, value)
    config = RLConfig.from_yaml(path)
    if not config.scenario.type:
        failures.append("the config has no scenario.type (see `pgs scenario patterns`)")
        return done()
    try:
        config.validate()
    except RLConfigError as error:
        failures.append(f"config: {error}")
        return done()
    scenario = build_scenario(config.scenario.type, config.scenario.args)
    sandbox = None
    try:
        from palingenesis.rl.rewards import code_reward, resolve_rewards

        rewards = resolve_rewards(config.rewards)
        if any(r.fn is code_reward or "sandbox" in r.accepts for r in rewards):
            from palingenesis.rl.sandbox import make_sandbox

            sandbox = make_sandbox(config.sandbox)
    except Exception as error:  # noqa: BLE001 — an unknown built-in, a module that does not import
        failures.append(f"rewards: {type(error).__name__}: {error}")
        return done()
    scenario.bind(rewards, sandbox, config)
    report.update(scenario=scenario.name, roles=list(scenario.roles), rewards=[r.name for r in rewards])
    fact("Scenario", f"{scenario.name}: roles {', '.join(scenario.roles)}; outcome {scenario.outcome}")
    if scenario.uses_rewards:
        fact("Rewards", ", ".join(f"{r.name} ({r.kind or 'custom'}, x{r.weight:g})" for r in rewards))

    from palingenesis.rl.data import load_rows
    from palingenesis.rl.formats import convert

    loading: Any = contextlib.nullcontext()
    if not Path(config.data.dataset).exists():  # a dataset of the Hub
        loading = terminal.activity(live, "", f"load {config.data.dataset}")
    try:
        with loading:
            rows = convert(load_rows(config.data.dataset, config.data.split), config.data.format)
    except Exception as error:  # noqa: BLE001 — a missing file, an unreadable dataset
        failures.append(f"data.dataset {config.data.dataset!r}: {type(error).__name__}: {error}")
        return done()
    n = scenario.check_rows if n is None else n
    picked = sorted(random.Random(seed).sample(range(len(rows)), max(0, min(n, len(rows)))))
    sample = [rows[i] for i in picked]
    problems = {i: scenario.check_row(rows[i]) for i in picked}
    numbers = [i for i in picked if not problems[i]]
    valid = [rows[i] for i in numbers]
    bad = [(i, p[0]) for i, p in problems.items() if p]
    report.update(rows=len(rows), checked=len(sample), valid=len(valid))
    fact("Rows", f"{len(rows)} in {config.data.dataset}; {len(sample)} checked, {len(valid)} fit the scenario")
    if bad:
        failures.append(f"{len(bad)} of {len(sample)} rows do not fit; row {bad[0][0]}: {bad[0][1]}")
    report["warnings"] += scenario.advice(valid)
    if not valid:
        if not bad:
            failures.append("no rows to check (an empty dataset, or --n 0)")
        return done()

    table = scenario.partners()
    oracles = {role: table.get(role, {}).get("oracle") for role in scenario.roles}
    if not all(oracles.values()):
        failures.append(f"no oracle partner for {[r for r, p in oracles.items() if p is None]}")
        return done()
    loop = asyncio.new_event_loop()  # one loop for every episode: a code sandbox belongs to the loop it starts on
    try:
        scenario.prepare(valid)
        shown: dict[str, tuple[int, dict]] = {}
        for number, row in zip(numbers, valid):  # one row per language the prompts are written in
            shown.setdefault(getattr(scenario, "language", lambda r: "")(row), (number, row))
        for language, (number, row) in shown.items():
            with terminal.activity(live, "", f"one episode on row {number} with the oracle partners, for the prompts"):
                episode = play(scenario, [row], oracles, seed, loop=loop)[0][0]
            first: dict[str, list] = {}
            for session in episode.sessions:
                first.setdefault(session.role, opening(session))
            for role in scenario.roles:
                report["prompts"].append({"role": role, "language": language, "messages": first.get(role)})
                if not as_json:
                    of = f" ({language})" if language else ""
                    terminal.heading(console, f"Prompt of {role}{of}, row {number}")
                for message in first.get(role) or [
                    {"role": "-", "content": "(no session of this role in the episode)"}
                ]:
                    if not as_json:
                        # indented, and not through echo: a line of a prompt that starts with FAIL is not a finding
                        for line in f"[{message['role']}] {message.get('content')}".split("\n"):
                            console.print(Text(f"    {line}" if line else ""), soft_wrap=True)
        say("")
        audit, unpaid, done_work = run_audit(console, live, scenario, valid, seed, loop, show=not as_json)
        work = f" ({done_work})"
    except Exception as error:  # noqa: BLE001 — a reward reading a missing column, an environment that fails
        failures.append(
            f"the episodes could not be played: {type(error).__name__}: {error} (a reward or the scenario read "
            "something the rows do not have: check rewards.<name>.args and scenario.args)"
        )
        return done()
    finally:
        if sandbox is not None:
            try:
                loop.run_until_complete(sandbox.close())
            except Exception:  # noqa: BLE001 — nothing depends on it
                pass
        loop.close()
    report["audit"] = audit
    failures += audit["failures"]
    if scenario.uses_rewards:
        for role, (floor, per_row) in unpaid.items():
            details[f"oracle {role}:"] = unpaid_rows(scenario, floor, per_row, valid, numbers)
    if any(f.startswith("oracle") for f in audit["failures"]) and scenario.uses_rewards:
        report["warnings"].append(
            "an oracle answers with the gold column: when it is not paid, the gold text does not pass your rewards "
            "as a final answer (a worked solution in the column, a reward that wants another format), a channel "
            "limit cuts it, or the rewards also pay wrong answers. Check scenario.args.gold_field, answer_tag and "
            "rewards.<name>.args."
        )
    return done()


def show_list(console) -> None:
    import inspect

    from palingenesis.rl.scenarios.base import BUILTIN, GENERATED, build_scenario

    terminal.title(console, "pgs scenario list", terminal.count(len(BUILTIN), "scenario"))
    last = ""
    for name in sorted(BUILTIN, key=lambda name: name not in GENERATED):
        scenario = build_scenario(name)
        kind = "generator" if name in GENERATED else "pattern over your dataset"
        if kind != last:
            terminal.heading(console, "With their own data (generator)" if name in GENERATED else "Patterns over your dataset")
            last = kind
        else:
            console.print()
        head = f"roles {', '.join(scenario.roles)}; outcome {scenario.outcome}"
        terminal.paragraph(console, Text.assemble((name, terminal.NAME), f"  {head}"))
        doc = (inspect.getdoc(inspect.getmodule(type(scenario))) or "").split("\n\n")[0].replace("\n", " ")
        terminal.paragraph(console, doc.removeprefix(f"{name}: "), indent=4)
        roles: dict[tuple, list[str]] = {}  # roles with the same partners share a line
        for role, table in scenario.partners().items():
            roles.setdefault(tuple(table), []).append(role)
        for names, same in roles.items():
            text = f"partners of {', '.join(same)}: {', '.join(names)}"
            terminal.paragraph(console, text, indent=4, style=terminal.QUIET)
    steps = [
        ("rows of a generator, and its audit:", ["pgs scenario generate <name> --out rows.jsonl", "pgs scenario audit <name>"]),
        ("the fields and options of the patterns:", "pgs scenario patterns"),
    ]  # fmt: skip
    terminal.next_steps(console, steps)


def show_patterns(console, patterns: list[dict]) -> None:
    terminal.title(console, "pgs scenario patterns", terminal.count(len(patterns), "pattern"))
    for p in patterns:
        terminal.heading(console, p["pattern"])
        terminal.paragraph(console, p["summary"])
        weights = "; ".join(
            f"{role}: {', '.join(f'{name} x{weight:g}' for name, weight in components.items())}"
            for role, components in p["weights"].items()
            if components
        )
        terminal.facts(
            console,
            [
                ("roles", f"{', '.join(p['roles'])} (outcome: {p['outcome']}); scored by {p['scored_by']}"),
                *([("weights", weights)] if weights else []),
                ("options", ", ".join(f"{k}: {json.dumps(v)}" for k, v in p["options"].items())),
                *(("partners", f"{role}: {', '.join(names)}") for role, names in p["partners"].items()),
            ],
        )
        console.print()
        terminal.table(console, [("row fields", "left"), ("what they hold", "left")], list(p["fields"].items()))
    why = "use one with scenario: {type: <pattern>, args: {...}} in an RL config, then check your rows:"
    terminal.next_steps(console, [(why, "pgs scenario check --config rl.yaml")])


def export(console, args) -> int:
    from palingenesis.rl.scenarios.export import dpo_rows, sft_rows
    from palingenesis.rollouts import read_records

    sessions: Counter[str] = Counter()

    def counted(records: Iterable[dict]) -> Iterator[dict]:
        for record in records:
            sessions[record.get("role") or "(no role)"] += 1
            yield record

    records = counted(read_records(args.directory))
    if args.format == "dpo":
        rows, kept = dpo_rows(records, args.roles, args.margin), f"reward margin >= {args.margin:g}"
    elif args.format == "traces":
        rows, kept = sft_rows(records, args.roles, None), "any reward"
    else:
        rows, kept = sft_rows(records, args.roles, args.min_reward), f"reward >= {args.min_reward:g}"
    count = 0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    terminal.title(console, "pgs scenario export", str(args.directory))
    if started := terminal.log_facts(console):
        terminal.facts(console, started)
    with terminal.activity(console, "", f"read {args.directory}"), open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    roles = ", ".join(f"{role} {n}" for role, n in sorted(sessions.items()))
    read = f"{sessions.total()} sessions read" + (f" ({roles})" if roles else "")
    asked = f"roles {', '.join(args.roles)}" if args.roles else "all roles"
    terminal.facts(console, [("Read", read), ("Asked for", f"{asked}, {kept}")])
    terminal.result(console, [f"{'OK' if count else 'WARNING'}: {count} {args.format} rows -> {args.out}"])
    return 0 if count else 1


def show_plan(layout, args) -> None:
    """A plan for a reader, on stderr: stdout is its JSON."""
    console, plan = terminal.make_console(sys.stderr), layout.to_dict()
    terminal.title(console, "pgs scenario plan", args.config)
    cluster = f"{args.nodes} x {args.gpus_per_node} GPUs of {args.gpu_memory_gb:g} GB, a policy of {args.params_b:g}B"
    names = {
        "trainer_gb": "trainer",
        "engine_weights_gb": "engine weights",
        "engine_gb": "weights per engine GPU",
        "kv_gb_per_engine": "KV cache per engine",
        "free_gb": "free",
    }
    memory = ", ".join(f"{name} {plan[key]:.1f}" for key, name in names.items() if key in plan)
    ranks = len(plan["trainers"]) if "trainers" in plan else plan["ranks"]
    facts = [
        *terminal.log_facts(console),
        ("Cluster", cluster),
        ("Trainers", f"{terminal.count(ranks, 'rank')}, {plan['mode']}"),
        ("GB per GPU", memory),
    ]
    if "engines" in plan:
        push = f"{plan['push']}, {plan['push_mb']:,.0f} MB in {terminal.took(plan['push_seconds'])} per update"
        facts += [("Engines", ", ".join(engine["address"] for engine in plan["engines"])), ("Push", push)]
    if plan["overrides"]:
        facts.append(("Settings", ", ".join(f"{k}: {json.dumps(v)}" for k, v in plan["overrides"].items())))
    terminal.facts(console, facts)
    for text in plan["notes"]:
        terminal.note(console, text)
    fits = "OK: the layout fits"
    terminal.result(console, [f"CRITICAL: {error}" for error in plan["errors"]] or [fits])
    if plan["command"] and not plan["errors"]:
        steps = [("start each engine:", [engine["command"] for engine in plan.get("engines", ())])]
        steps = steps if plan.get("engines") else []
        terminal.next_steps(console, [*steps, ("train:", plan["command"].splitlines())])


def main(argv: list[str] | None = None) -> int:
    from palingenesis.rl.scenarios.base import PATTERNS, build_scenario

    parser = Parser(prog="pgs scenario", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="the built-in scenarios and their roles")
    pt = sub.add_parser("patterns", help="the patterns over your own RL dataset: roles, row fields, options")
    pt.add_argument("--json", action="store_true")
    c = sub.add_parser("check", help="validate a config's dataset against its scenario, then audit it on those rows")
    c.add_argument("--config", required=True, help="the RL config (data, rewards, scenario)")
    c.add_argument(
        "--n", type=int, default=None, help="rows to check and to audit on (default 200; 5 for plan_execute)"
    )
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--json", action="store_true")
    g = sub.add_parser("generate", help="write a scenario's rows (seeded)")
    g.add_argument("scenario")
    g.add_argument("--n", type=int, default=1000, help="rows")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", required=True, help="the JSONL file to write")
    g.add_argument("--params", default="{}", help="JSON: the generator's own options")
    a = sub.add_parser("audit", help="play the scripted partners through the verifier")
    a.add_argument("scenario")
    a.add_argument("--n", type=int, default=500, help="rows")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--args", default="{}", help="JSON: the scenario's options (scenario.args)")
    a.add_argument("--json", action="store_true")
    e = sub.add_parser("export", help="rollout dumps of a scenario run as SFT / DPO / distillation rows")
    e.add_argument("directory", help="<output_dir>/rollouts")
    e.add_argument("--format", choices=("sft", "dpo", "traces"), default="sft", help="rows for SFT, preference pairs, or whole traces")
    e.add_argument("--out", required=True, help="the JSONL file to write")
    e.add_argument("--roles", nargs="*", default=None, help="only these roles (default: all)")
    e.add_argument("--min-reward", type=float, default=1.0, help="sft, traces: only sessions with at least this reward")
    e.add_argument("--margin", type=float, default=0.5, help="dpo: the least reward gap between chosen and rejected")
    p = sub.add_parser("plan", help="a cluster and a config turned into a layout")
    p.add_argument("--config", required=True, help="the RL config with the scenario")
    p.add_argument("--params-b", type=float, required=True, help="the policy's parameters, in billions")
    p.add_argument("--nodes", type=int, default=1, help="machines")
    p.add_argument("--gpus-per-node", type=int, default=1, help="GPUs in each")
    p.add_argument("--gpu-memory-gb", type=float, default=80.0, help="GiB of one GPU")
    p.add_argument(
        "--engine-gpus", type=int, default=0, help="GPUs given to engine workers (0: engines share the trainers' GPUs)"
    )
    p.add_argument("--engine-tp", type=int, default=1, help="GPUs per engine (tensor parallelism)")
    p.add_argument("--hosts", default="", help="comma-separated node names, in order")
    p.add_argument("--link-gbps", type=float, default=25.0, help="the network between nodes")
    args = parser.parse_args(argv)
    console = terminal.make_console()

    if args.command == "list":
        show_list(console)
        return 0
    if args.command == "patterns":
        patterns = describe_patterns()
        if args.json:
            print(json.dumps(patterns, indent=2))
            return 0
        show_patterns(console, patterns)
        return 0
    if args.command == "check":
        return check(args.config, args.n, args.seed, args.json)
    if args.command in ("audit", "generate") and args.scenario in PATTERNS:
        terminal.echo(
            console,
            f"{args.scenario} is a pattern over your own dataset: it has no generator, and it is audited on your "
            "rows with `pgs scenario check --config <rl.yaml>`.",
        )
        return 1
    if args.command == "generate":
        rows = build_scenario(args.scenario).generate(args.n, args.seed, **json.loads(args.params))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        terminal.title(console, "pgs scenario generate", args.scenario)
        text = f"OK: {terminal.count(len(rows), 'row')} of {args.scenario} (seed {args.seed}) -> {args.out}"
        terminal.result(console, [text])
        return 0
    if args.command == "audit":
        scenario = build_scenario(args.scenario, json.loads(args.args))
        if not args.json:
            terminal.title(console, "pgs scenario audit", args.scenario)
            options = [("Options", args.args)] if json.loads(args.args) else []
            rows_fact = ("Rows", f"{args.n} asked for, seed {args.seed}")
            terminal.facts(console, [*terminal.log_facts(console), rows_fact, *options])
        rows = scenario.generate(args.n, args.seed)
        live = terminal.make_console(sys.stderr) if args.json else console
        report, _, work = run_audit(console, live, scenario, rows, args.seed, show=not args.json)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            word = "CRITICAL: verifier audit: FAILED" if report["failures"] else "OK: verifier audit: passed"
            found = [f"{word} ({work})", *(f"CRITICAL: {failure}" for failure in report["failures"])]
            terminal.result(console, [*found, *untested(report)])
        return 1 if report["failures"] else 0
    if args.command == "export":
        return export(console, args)
    from palingenesis.rl.config import RLConfig
    from palingenesis.rl.scenarios.placement import Cluster, plan, workload_of

    config = RLConfig.from_yaml(args.config)
    if args.engine_gpus:
        from palingenesis.rl.scenarios.config import BASE, adapter_names
        from palingenesis.rl.scenarios.placement import plan_pool, worker_flags

        pool = plan_pool(
            Cluster(args.nodes, args.gpus_per_node, args.gpu_memory_gb),
            workload_of(config, args.params_b),
            args.engine_gpus,
            args.config,
            hosts=args.hosts.split(",") if args.hosts else None,
            model=config.model.policy,
            engine_tp=args.engine_tp,
            link_gbps=args.link_gbps,
            adapters=len(adapter_names(config)),
            flags=worker_flags(config),
            base_partner=any(role.partner == BASE for role in config.roles.values()),
        )
        print(json.dumps(pool.to_dict(), indent=2))
        show_plan(pool, args)
        return 1 if pool.errors else 0
    layout = plan(
        Cluster(args.nodes, args.gpus_per_node, args.gpu_memory_gb), workload_of(config, args.params_b), args.config
    )
    print(json.dumps(layout.to_dict(), indent=2))
    show_plan(layout, args)
    return 1 if layout.errors else 0


if __name__ == "__main__":
    sys.exit(main())

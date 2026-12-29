"""pgs env: the environment catalogue from the command line.

    pgs env list [--family F] [--trainable | --eval-only] [--permissive] [--json]
    pgs env info <name> [--json]
    pgs env test <name>... | --all [--n 32] [--seed 0] [--dataset D] [--json]
    pgs env run  <name> --model M [--k 4] [--n 64] [--dataset D] [--output results.jsonl] [--json]
    pgs env rows <name> --output rows.jsonl [--n 1000] [--seed 0] [--dataset D] [--option key=value]
    pgs env new  <name> [--dir .] [--family other]

<name> is a registered environment, or "module:SPEC" / "path/to/file.py:SPEC" for one under development.

test    the audit (palingenesis.rl.catalog.audit): the oracle must be paid on every row, the degenerate policies
        on none (beyond the entry's chance level), and the oracle again on reused instances. Exit 1 on a failure;
        reward-hacking holes are listed with the policy and the first row it passes.
run     k episodes per row with a model, through the RL rollout loop (palingenesis.rl.episodes.run_episodes: the
        same prompt rendering, tool-call parsing, limits and environment rewards as training). Reports pass@1 (mean
        over rows of the share of passing samples), pass@k (rows with at least one passing sample), the mean
        reward, how episodes ended, tool errors and episodes/s; --output writes one line per row
        ({"id", "scores": [0 / 1 per sample], "rewards", "finishes"}), which `pgs compare` reads.
        Environments that execute model-written code need --sandbox docker (the default for them) or an explicit
        --sandbox process (resource limits, no isolation).
rows    rows of the environment for `pgs rl`: data.dataset: <output>, env.type: the entry's class (`pgs env info`
        prints the config lines). Evaluation-only entries are refused unless --allow-eval-only.
"""

from __future__ import annotations

import contextlib
import json
import shlex
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from rich.text import Text

from palingenesis import terminal
from palingenesis._help import Parser

CUT_OFF = 0.2  # the share of episodes ended by a limit worth a warning (pgs rollouts' alarm)


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False, default=str))


def _options(pairs: list[str]) -> dict[str, Any]:
    out = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"pgs env: error: --option {pair!r}: expected key=value")
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def _spec(name: str):
    from palingenesis.rl.catalog import registry
    from palingenesis.rl.catalog.spec import SpecError

    try:
        return registry.get(name)
    except (registry.UnknownEnvironment, SpecError, ImportError, AttributeError, ValueError) as error:
        raise SystemExit(f"pgs env: error: {error}") from None


def _say_downloading(spec, dataset: str) -> None:
    """On stderr: which Hub dataset is about to be read (`datasets` draws its own bars, so no live line)."""
    source = spec.datasets.get(dataset or spec.default_dataset)
    if source is not None and source.kind == "hub":
        where = f"{source.hub_id} ({source.split})"
        terminal.timed(terminal.make_console(sys.stderr), f"running: reading rows from the Hub dataset {where}")


def _rows(command: str, spec, args) -> list[dict]:
    from palingenesis.rl.catalog.runner import DatasetError, load_rows

    _say_downloading(spec, args.dataset)
    try:
        return load_rows(spec, args.dataset, args.n, args.seed, **_options(args.option))
    except DatasetError as error:
        raise SystemExit(f"pgs env {command}: error: {error}") from None


# ----------------------------------------------------------------------- list


def cmd_list(args) -> int:
    from palingenesis.rl.catalog import registry

    trainable = True if args.trainable else False if args.eval_only else None
    found = registry.specs(args.family, trainable, True if args.permissive else None)
    errors = registry.load_errors()
    if args.json:
        _print_json({"environments": [spec.describe() for spec in found], "errors": errors})
        return 0
    console = terminal.make_console()
    terminal.title(console, "pgs env list", terminal.count(len(found), "environment"))

    def needs(spec) -> str:
        return ", ".join(
            [*([spec.sandbox] if spec.sandbox != "none" else []), *(["eval-only"] if spec.eval_only else [])]
        )

    if not found:
        terminal.paragraph(console, "no environments match")
    else:
        name, version = (max(len(getattr(s, field)) for s in found) for field in ("name", "version"))
        columns = [("  environment", max(name + 2, 13), "left"), ("version", max(version, 7), "left")]
        columns += [("turns", 5, "right"), ("needs", max(5, *(len(needs(s)) for s in found)), "left")]
        table = terminal.Rows(console, [*columns, ("summary", None, "left")])
        console.print()
        table.header()
    for family in dict.fromkeys(spec.family for spec in found):
        terminal.heading(console, family)
        for spec in (s for s in found if s.family == family):
            flags = ["" if spec.permissive else f"licence {spec.license}", spec.source if spec.source != "builtin" else ""]
            tail = f"  [{', '.join(f for f in flags if f)}]" if any(flags) else ""
            summary = Text.assemble(spec.summary, (tail, terminal.QUIET))
            table.row(f"  {spec.name}", spec.version, str(spec.max_turns), needs(spec), summary)
    if found:
        console.print()
        terminal.note(console, "needs: the sandbox its tools or its verifier run in; eval-only: not safe to train on")
    if errors:
        terminal.result(console, [f"WARNING: not loaded: {error}" for error in errors])
    if found:
        commands = ["pgs env info <name>", "pgs env test <name>"]
        terminal.next_steps(console, [("one entry with its tools and an example, and its audit:", commands)])
    return 0


# ----------------------------------------------------------------------- info


def rl_config(spec, dataset: str = "rows.jsonl") -> str:
    """The lines of an RL config that train on the environment."""
    lines = ["env:", f"  type: {spec.env_ref()}", f"  max_turns: {spec.max_turns}"]
    plain = {k: v for k, v in spec.env_args.items() if isinstance(v, (str, int, float, bool, list, dict))}
    if plain:
        lines.append(f"  args: {json.dumps(plain)}")
    lines += ["data:", f"  dataset: {dataset}", f"  success_threshold: {spec.success_threshold:g}"]
    lines += ["rollout:", f"  max_new_tokens: {spec.max_new_tokens}"]
    if spec.max_turns > 1:
        lines.append(f"  max_completion_tokens: {spec.max_new_tokens * min(spec.max_turns, 8)}")
    if spec.sandbox == "process":
        lines += ["sandbox:", "  backend: docker        # model-written code runs here"]
    return "\n".join(lines)


def cmd_info(args) -> int:
    spec = _spec(args.name)
    entry = spec.describe()
    row, tools, problem, kind = None, [], "", spec.datasets[spec.default_dataset].kind
    try:
        from palingenesis.rl.catalog.runner import load_rows

        if kind == "generator" and not spec.missing_requirements():
            row = load_rows(spec, n=1)[0]
            tools = spec.tool_schemas(row)
    except Exception as error:  # noqa: BLE001 — the entry is still worth showing
        problem = f"{type(error).__name__}: {error}"
    if args.json:
        _print_json({**entry, "tools": tools, "example_row": row, "rl_config": rl_config(spec), "problem": problem})
        return 0
    console = terminal.make_console()
    terminal.title(console, "pgs env info", f"{spec.name} {spec.version}  ({spec.family})")
    terminal.paragraph(console, spec.summary)
    console.print()
    missing = spec.missing_requirements() if spec.requires else []
    policies = entry["policies"]
    limits = f"max_turns {spec.max_turns}, max_new_tokens {spec.max_new_tokens}, pass at reward >= {spec.success_threshold:g}"
    facts = [
        ("environment", entry["env"]),
        ("verifier", spec.verifier),
        ("sandbox", spec.sandbox),
        ("use", "evaluation only" if spec.eval_only else "training and evaluation"),
        ("licence", spec.license + ("" if spec.permissive else "  (not permissive, or a dataset is not)")),
        ("limits", limits),
        ("difficulty", "; ".join(f"{k}: {_plain(v)}" for k, v in spec.difficulty.items()) if spec.difficulty else ""),
        ("citation", spec.citation or ""),
        ("requires", ", ".join(spec.requires or ()) + (f"  (missing: {', '.join(missing)})" if missing else "")),
        ("audit", f"oracle: {'yes' if policies['oracle'] else 'none'}; degenerate: {', '.join(policies['degenerate']) or '-'} "
                  f"(+ empty, refusal, echo_prompt, tool_spam); chance {spec.chance:g}"
                  + ("; the environment brings its own audit" if spec.audit is not None else "")),
        ("notes", spec.notes or ""),
    ]  # fmt: skip
    terminal.facts(console, [(name.capitalize(), value) for name, value in facts if value])
    terminal.heading(console, "Datasets")
    rows = []
    for key, dataset in spec.datasets.items():
        where = (
            dataset.hub_id
            and f"hub {dataset.hub_id}" + (f" [{dataset.config}]" if dataset.config else "") + f" ({dataset.split})"
        )
        where = where or (
            "generated" if dataset.kind == "generator" else dataset.path or "your rows (--dataset <path>)"
        )
        rows.append([key, f"{where}; licence {dataset.license or '-'}"])
        rows += [["", Text(line, terminal.QUIET)] for line in (dataset.description, dataset.citation) if line]
    terminal.table(console, [("", "left")] * 2, rows)
    if tools:
        terminal.heading(console, "Tools")
        rows = []
        for tool in tools:
            function = tool["function"]
            parameters = ", ".join((function.get("parameters") or {}).get("properties") or {})
            what = (function.get("description") or "").splitlines()
            rows.append([f"{function['name']}({parameters})", what[0] if what else ""])
        terminal.table(console, [("", "left")] * 2, rows)
    elif row is None:  # they may depend on the row, which was not made
        if missing:
            why = f"Python modules are missing: {', '.join(missing)}"
        else:
            why = {
                "file": "they may depend on the row, and the rows are yours",
                "hub": "they may depend on the row, and the rows are on the Hub",
            }.get(kind, "no example row, see below")
        terminal.heading(console, f"Tools: not listed ({why})")
    else:
        terminal.heading(console, "Tools: none (the reply is the answer)")
    if spec.reference:
        terminal.heading(console, "Reference results")
        rows = [(model, ", ".join(f"{k} {v:g}" for k, v in m.items())) for model, m in spec.reference.items()]
        terminal.facts(console, rows)
    else:
        terminal.heading(console, "Reference results: none recorded (scripts/gpu_checks/envs.sh measures them)")
    if row is not None:
        from palingenesis.rl.data import prompt_messages

        terminal.heading(console, "Example prompt")
        for message in prompt_messages(row):
            text = str(message.get("content"))
            for line in (text if len(text) <= 900 else text[:900] + " ...").splitlines():
                terminal.paragraph(console, terminal.visible(line), indent=4)
    if problem:
        terminal.result(console, [f"WARNING: could not build an example row: {problem}"])
    dataset = " --dataset <path>" if kind == "file" else ""
    steps: list[tuple[str, str | list[str]]] = [("its audit:", f"pgs env test {spec.name}{dataset}")]
    if spec.trainable:
        steps.append(("train on it:", f"pgs env rows {spec.name}{dataset} --n 2000 --output rows.jsonl"))
        steps.append(("and in the RL config:", rl_config(spec).splitlines()))
    terminal.next_steps(console, steps)
    return 0


def _plain(value: Any) -> str:
    """A value of the entry in words: a list as its items, anything else as it is."""
    if isinstance(value, dict):
        return ", ".join(f"{k} {_plain(v)}" for k, v in value.items())
    return ", ".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)


# ----------------------------------------------------------------------- test


def _audit(spec, args, console, position: str) -> dict:
    """The audit of one environment; its report printed as it is made, or nothing but what runs with --json."""
    from palingenesis.rl.catalog.audit import Table, audit

    options = dict(n=args.n, seed=args.seed, dataset=args.dataset, concurrency=args.concurrency)
    what = f"audit of {spec.name}"
    if args.json:
        _say_downloading(spec, args.dataset)
        with terminal.activity(terminal.make_console(sys.stderr), position, what):
            return audit(spec, **options)
    table = Table(console)
    running: Any = contextlib.nullcontext()
    if spec.audit is not None:  # the environment's own: no callbacks, and a container per task for Harbor
        table.title(f"{spec.name} {spec.version}")
        running = terminal.activity(console, position, what)
    else:
        _say_downloading(spec, args.dataset)
        total, done = 0, 0

        def on_start(report: dict, names: list[str]) -> None:
            nonlocal total
            total = len(names) + 2 * (spec.oracle is not None)
            table.start(report, names)

        def on_policy(*result) -> None:
            nonlocal done
            done += 1
            table.policy(*result)

        options.update(on_start=on_start, on_policy=on_policy)
        running = terminal.status(
            console, lambda: [(position, terminal.QUIET, 1), (what, "", 0), (f"{done}/{total} policies", "", 2)]
        )
    with running:
        report = audit(spec, **options)
    table.finish(report)
    return report


def cmd_test(args) -> int:
    from palingenesis.rl.catalog import registry
    from palingenesis.rl.catalog.runner import DatasetError

    names = registry.names() if args.all else args.names
    if not names:
        raise SystemExit("pgs env test: error: name an environment or pass --all")
    console = terminal.make_console()
    reports, skipped = [], []
    for i, name in enumerate(names):
        spec = _spec(name)
        if args.all and spec.datasets[spec.default_dataset].kind == "file" and not args.dataset:
            skipped.append(name)  # no built-in rows (harbor): audited with --dataset
            continue
        if reports and not args.json:
            console.print()
        try:
            reports.append(_audit(spec, args, console, f"{i + 1}/{len(names)}" if len(names) > 1 else ""))
        except DatasetError as error:
            raise SystemExit(f"pgs env test: error: {error}") from None
    if args.json:
        _print_json(reports if len(reports) != 1 else reports[0])
    else:
        failed = [r["env"] for r in reports if not r["ok"]]
        if len(reports) > 1 or skipped:
            terminal.heading(console, "Audits")
            rows = [
                (r["env"], Text("FAILED", terminal.BAD) if not r["ok"] else Text("passed", terminal.GOOD),
                 (r.get("failures") or [""])[0])
                for r in reports
            ]  # fmt: skip
            why = "skipped (no built-in rows; pgs env test {} --dataset <path>)"
            rows += [(name, Text("-", terminal.QUIET), why.format(name)) for name in skipped]
            terminal.table(console, [("environment", "left"), ("audit", "left"), ("", "left")], rows)
            text = f"{len(reports) - len(failed)} of {len(reports)} audits passed"
            text += f", {len(skipped)} skipped" if skipped else ""
            text += f"; FAILED: {', '.join(failed)}" if failed else ""
            terminal.result(console, [f"{'CRITICAL' if failed else 'OK'}: {text}"])
        elif not failed and _spec(names[0]).trainable:
            rows_command = f"pgs env rows {names[0]}" + (f" --dataset {args.dataset}" if args.dataset else "")
            terminal.next_steps(console, [("rows to train on:", f"{rows_command} --n 2000 --output rows.jsonl")])
    return 0 if all(r["ok"] for r in reports) else 1


# ----------------------------------------------------------------------- rows


def _level_counts(spec, rows: list[dict]) -> str:
    """How many rows there are of each difficulty level or task type, when the rows say."""
    field = spec.difficulty.get("row_field")
    counts = Counter(str(row[field]) for row in rows if field in row)
    shown = [f"{level}: {count}" for level, count in sorted(counts.items())[:12]]
    more = [f"{len(counts) - 12} more"] if len(counts) > 12 else []
    return f"  by {field}  {', '.join(shown + more)}" if counts else ""


def cmd_rows(args) -> int:
    spec = _spec(args.name)
    if spec.eval_only and not args.allow_eval_only:
        raise SystemExit(
            f"pgs env rows: error: {spec.name} is evaluation-only ({spec.notes or 'its verifier is not safe to optimize'}); "
            "--allow-eval-only writes the rows anyway"
        )
    rows = _rows("rows", spec, args)
    with open(args.output, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    console = terminal.make_console()
    fewer = f"  ({args.n} asked for; the dataset gave fewer)" if len(rows) < args.n else ""
    terminal.echo(console, f"{terminal.count(len(rows), 'row')} -> {args.output}{fewer}")
    if levels := _level_counts(spec, rows):
        terminal.echo(console, levels)
    console.print()  # what follows the first empty line is YAML
    terminal.echo(console, rl_config(spec, args.output))
    return 0


# ------------------------------------------------------------------------ run


def summarize(spec, rows: list[dict], groups: list[list], seconds: float, k: int) -> tuple[dict, list[dict]]:
    """(summary, per-row records) of k trajectories per row (t.reward, t.scored, t.finish, t.tool_calls, ...)."""
    threshold = spec.success_threshold
    records, rates, any_pass, rewards = [], [], [], []
    finishes: Counter = Counter()
    tool_calls = tool_errors = tokens = episodes = unscored = 0
    for row, group in zip(rows, groups):
        scored = [t for t in group if t.scored]
        scores = [int(t.reward >= threshold) for t in scored]
        episodes += len(group)
        unscored += len(group) - len(scored)
        finishes.update(t.finish or "unknown" for t in group)
        tool_calls += sum(t.tool_calls for t in group)
        tool_errors += sum(t.tool_errors for t in group)
        tokens += sum(getattr(t, "sampled_tokens", 0) for t in group)
        records.append(
            {
                "id": row.get("id"),
                "scores": scores,
                "rewards": [t.reward for t in scored],
                "finishes": [t.finish for t in group],
            }
        )
        if scored:
            rates.append(sum(scores) / len(scores))
            any_pass.append(int(any(scores)))
            rewards.append(sum(t.reward for t in scored) / len(scored))
    summary = {
        "env": spec.name,
        "version": spec.version,
        "rows": len(rows),
        "k": k,
        "episodes": episodes,
        "unscored": unscored,
        "pass@1": sum(rates) / len(rates) if rates else None,
        f"pass@{k}": sum(any_pass) / len(any_pass) if any_pass else None,
        "mean_reward": sum(rewards) / len(rewards) if rewards else None,
        "finishes": {name: count / episodes for name, count in sorted(finishes.items())} if episodes else {},
        "tool_calls_per_episode": tool_calls / episodes if episodes else 0.0,
        "tool_error_rate": tool_errors / tool_calls if tool_calls else 0.0,
        "completion_tokens": tokens / episodes if episodes else 0.0,
        "seconds": seconds,
        "episodes_per_s": episodes / seconds if seconds > 0 else 0.0,
    }
    return summary, records


def write_samples(directory, name: str, mode: str, rows: list[dict], groups: list[list]) -> Path:
    """Every episode as a `pgs eval` sample (<directory>/<name>.<mode>.samples.jsonl: id, sample index, score,
    finish, tokens, prompt, messages), which `pgs audit` reads as a checkpoint on these rows. The id is the row's "id",
    else its stable key (a Harbor task's name)."""
    from palingenesis.eval.runner import episode_sample_record, sample_record
    from palingenesis.rollouts import row_task

    path = Path(directory) / f"{name.replace('/', '__')}.{mode}.samples.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row, group in zip(rows, groups):
            ident = row.get("id")
            item = ident if isinstance(ident, str | int) and not isinstance(ident, bool) else row_task(row)
            for index, t in enumerate(group):
                record = episode_sample_record(t) if hasattr(t, "sessions") else sample_record(t)
                f.write(json.dumps({"id": item, "sample": index, **record}, ensure_ascii=False, default=str) + "\n")
    return path


def evaluate(
    spec,
    engine,
    tokenizer,
    rows: list[dict],
    k: int = 4,
    env_args: dict | None = None,
    samples: str | Path | None = None,
    mode: str = "default",
    **episode_args,
):
    """k episodes per row with a rollout engine: (summary, per-row records). episode_args go to run_episodes
    (temperature, chat_template_kwargs, model, max_turns, max_new_tokens, max_model_len, max_concurrent, ...).
    samples: a directory for every episode as a `pgs eval` sample (write_samples; `mode` names the file)."""
    from palingenesis.rl.episodes import run_episodes

    episode_args.setdefault("max_turns", spec.max_turns)
    episode_args.setdefault("max_new_tokens", spec.max_new_tokens)
    args = {**spec.env_args, **(env_args or {})}
    scenario = spec.scenario(rows, args) if spec.scenario is not None else None
    start = time.perf_counter()
    if scenario is not None:  # episodes of several sessions (Harbor's multi-step tasks): one result per episode
        groups = run_episodes(engine, tokenizer, rows, None, None, k=k, scenario=scenario, **episode_args)
    else:
        groups = run_episodes(engine, tokenizer, rows, spec.env_class(), args, k=k, **episode_args)
    seconds = time.perf_counter() - start
    if samples:
        write_samples(samples, spec.name, mode, rows, groups)
    return summarize(spec, rows, groups, seconds, k)


def _sandbox(spec, choice: str):
    """The sandbox for environments that run model-written code (None for the others)."""
    if spec.sandbox != "process":
        return None
    choice = choice or "docker"
    if choice == "process":
        from palingenesis.rl.catalog.envs.code import process_sandbox

        text = "WARNING: --sandbox process: model-written code runs on this machine with resource limits and no isolation"
        terminal.issues(terminal.make_console(sys.stderr), [text])
        return process_sandbox()
    from palingenesis.rl.config import SandboxConfig
    from palingenesis.rl.sandbox import make_sandbox

    config = SandboxConfig()
    config.backend = choice
    return make_sandbox(config)


@contextlib.contextmanager
def _episode_progress(spec, rows: int, k: int):
    """The episodes finished so far, on stderr (stdout ends with the summary); yields the function that adds some."""
    done = 0
    console = terminal.make_console(sys.stderr)
    with terminal.progress(console, f"{spec.name}, {rows} rows x {k}", rows * k, "episodes") as update:

        def add(count: int) -> None:
            nonlocal done
            done += count
            update(done)

        yield add


def _run_engine(args, spec, rows: list[dict], env_args: dict) -> tuple[dict, list[dict]]:
    """k episodes per row with a model loaded here (vLLM, SGLang or Hugging Face): (summary, per-row records)."""
    from transformers import AutoTokenizer

    from palingenesis.opd.trainer import student_stop_ids
    from palingenesis.rl.config import RLConfig
    from palingenesis.rl.screen import _engine

    kwargs = {} if args.thinking == "default" else {"enable_thinking": args.thinking == "on"}
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    stop_ids = student_stop_ids(tokenizer, args.model, [], kwargs)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stop_ids[0]
    config = RLConfig()
    max_turns = args.max_turns or spec.max_turns
    max_new_tokens = args.max_new_tokens or spec.max_new_tokens
    for key, value in {
        "model.policy": args.model,
        "rollout.backend": args.backend,
        "rollout.max_model_len": args.max_model_len,
        "rollout.gpu_memory_utilization": args.gpu_memory_utilization,
        "rollout.max_num_seqs": max(256, min(2048, len(rows) * args.k)),
        "train.seed": args.seed,
    }.items():
        config.set(key, value)
    temperature: Any = args.temperature
    if args.top_p < 1 or args.top_k > 0:
        from palingenesis.opd.rollout import Sampling

        temperature = Sampling(args.temperature, args.top_p, args.top_k)
    with terminal.activity(terminal.make_console(sys.stderr), "", f"loading {args.model} ({args.backend})"):
        engine = _engine(config, args.model, stop_ids, pad_id)
    with _episode_progress(spec, len(rows), args.k) as on_done:
        summary, records = evaluate(
            spec,
            engine,
            tokenizer,
            rows,
            args.k,
            env_args,
            samples=args.samples or None,
            mode={"on": "think", "off": "plain"}.get(args.thinking, "default"),
            temperature=temperature,
            chat_template_kwargs=kwargs,
            model=args.model,
            max_turns=max_turns,
            max_new_tokens=max_new_tokens,
            max_model_len=args.max_model_len,
            max_concurrent=args.max_concurrent,
            tool_timeout=args.tool_timeout,
            on_group=lambda group: on_done(args.k),
        )
    summary["backend"] = args.backend
    return summary, records


def _run_endpoint(args, spec, rows: list[dict], env_args: dict) -> tuple[dict, list[dict]]:
    """k episodes per row with a model behind an OpenAI-compatible endpoint (EndpointPolicy through runner.play):
    (summary, per-row records); with --sft_out, the episodes that pass written as `pgs train` rows."""

    from palingenesis.rl.catalog.endpoint import EndpointPolicy, keep_for_sft, sft_row
    from palingenesis.rl.catalog.runner import make_pool, play_many

    if spec.scenario is not None:
        raise SystemExit(
            f"pgs env run --base_url: {spec.name}'s episodes are several sessions (a scenario), which an endpoint "
            "policy does not play; run its tasks with the Harbor CLI pointed at the endpoint"
        )
    if args.samples:
        raise SystemExit("pgs env run: error: --samples needs a model loaded here; with --base_url use --output and --sft_out")
    thinking = {"on": True, "off": False}.get(args.thinking)
    if args.reasoning_effort and args.reasoning_effort != "none" and thinking is False:
        raise SystemExit("pgs env run: error: --reasoning_effort asks for thinking, which --thinking off turns off")
    extra = json.loads(args.extra_body) if args.extra_body else {}
    if args.top_k > 0:
        extra.setdefault("top_k", args.top_k)
    policy = EndpointPolicy(
        args.base_url,
        args.model,
        api_key=args.api_key or None,
        temperature=args.temperature,
        top_p=args.top_p if args.top_p < 1 else None,
        max_tokens=args.max_new_tokens or spec.max_new_tokens,
        thinking=thinking,
        reasoning_effort=args.reasoning_effort or None,
        send_reasoning=args.send_reasoning,
        extra_body=extra,
        timeout=args.request_timeout,
        api_key_env=args.api_key_env,
    )
    episodes_in = [row for row in rows for _ in range(args.k)]
    pool = make_pool(spec, args.max_concurrent, env_args)

    max_turns = args.max_turns or spec.max_turns

    async def play_all(on_episode):
        try:
            return await play_many(
                pool, episodes_in, policy, max_turns, args.concurrency, args.tool_timeout, on_episode=on_episode
            )
        finally:
            await pool.shutdown()

    start = time.perf_counter()
    from palingenesis._async import run_sync

    with _episode_progress(spec, len(rows), args.k) as on_done:
        episodes = run_sync(play_all(lambda episode: on_done(1)))
    seconds = time.perf_counter() - start
    groups = [episodes[i * args.k : (i + 1) * args.k] for i in range(len(rows))]
    summary, records = summarize(spec, rows, groups, seconds, args.k)
    failed = [ep for ep in episodes if ep.finish == "error"]
    if failed:
        summary["errors"] = dict(Counter(ep.error.split(":", 1)[0] for ep in failed))
        text = f"WARNING: {len(failed)} of {len(episodes)} episodes failed; the first: {failed[0].error}"
        terminal.issues(terminal.make_console(sys.stderr), [text])
        if len(failed) == len(episodes):
            raise SystemExit(f"pgs env run: error: every episode failed; the first: {failed[0].error}")
    if args.sft_out:
        written = 0
        with open(args.sft_out, "w", encoding="utf-8") as f:
            for group in groups:
                kept = [ep for ep in group if keep_for_sft(ep, spec.success_threshold, args.sft_max_tool_errors)]
                for ep in kept[: args.sft_per_row or None]:
                    source = {"env": spec.name, "version": spec.version, "model": args.model}
                    if args.reasoning_effort:
                        source["reasoning_effort"] = args.reasoning_effort
                    f.write(json.dumps(sft_row(ep, thinking, source), ensure_ascii=False, default=str) + "\n")
                    written += 1
        summary.update(sft_out=args.sft_out, sft_rows=written)
    summary.update(backend="endpoint", base_url=args.base_url)
    return summary, records


def _interval(records: list[dict], k: int) -> str:
    """The 95% interval of pass@1 over rows (the samples of one row are not independent)."""
    from palingenesis.evalstats import bootstrap_ci, wilson_interval

    rates = [sum(r["scores"]) / len(r["scores"]) for r in records if r["scores"]]
    if k == 1 and rates:
        low, high = wilson_interval(int(sum(rates)), len(rates))
    elif len(set(rates)) > 1:
        ci = bootstrap_ci(rates, resamples=2000)
        low, high = ci["lo"], ci["hi"]
    else:  # resampling equal values says nothing
        return ""
    return f"  95% CI [{low:.3f}, {high:.3f}] over rows"


def report_run(console, spec, args, summary: dict, records: list[dict]) -> None:
    """The summary of `pgs env run` as text."""

    def rate(value) -> str:
        return "-" if value is None else f"{value:.3f}"

    k, finishes = args.k, summary["finishes"]
    passed = [(sum(r["scores"]), len(r["scores"])) for r in records if r["scores"]]
    always, never = sum(p == n for p, n in passed), sum(p == 0 for p, _ in passed)
    solved = f"always solved {always}, sometimes {len(passed) - always - never}, never {never}"
    if len(passed) < len(records):
        solved += f", not scored {len(records) - len(passed)}"
    where = summary["backend"] + (f" {summary['base_url']}" if summary.get("base_url") else "")
    speed = f"{terminal.rate(summary['episodes_per_s'])} episodes/s"
    facts = [
        ("setup", f"{where}, dataset {summary['dataset']}, temperature {args.temperature:g}, thinking {args.thinking}"),
        ("episodes", f"{summary['episodes']} in {terminal.took(summary['seconds'])}, {speed}"),
        ("pass@1", rate(summary["pass@1"]) + _interval(records, k)),
        (f"pass@{k}", rate(summary[f"pass@{k}"]) if k > 1 else ""),
        ("mean reward", rate(summary["mean_reward"])),
        ("rows", solved),
        ("finishes", ", ".join(f"{name} {share:.0%}" for name, share in finishes.items())),
        ("tools", f"{summary['tool_calls_per_episode']:.1f} calls per episode, tool error rate {summary['tool_error_rate']:.1%}"),
        ("tokens", f"{summary['completion_tokens']:,.0f} completion tokens per episode"),
        ("unscored", f"{summary['unscored']} episodes"),
        ("errors", ", ".join(f"{name} {count}" for name, count in summary.get("errors", {}).items())),
        ("results", args.output),
        ("samples", args.samples),
        ("SFT rows", f"{summary['sft_rows']} written to {summary['sft_out']}" if "sft_out" in summary else ""),
    ]  # fmt: skip
    what = f"{spec.name} {spec.version}, {summary['model']}, {summary['rows']} rows x {k}"
    terminal.title(console, "pgs env run", what)
    facts = [(name if name[0].isupper() or "@" in name else name.capitalize(), value) for name, value in facts if value]
    terminal.facts(console, [*terminal.log_facts(console), *facts])
    context = "" if args.base_url else f", --max_model_len {args.max_model_len}"
    limits = {
        "length": f"a token limit (--max_new_tokens {args.max_new_tokens or spec.max_new_tokens} per turn{context})",
        "turns": f"the turn limit (--max_turns {args.max_turns or spec.max_turns})",
    }
    found = [
        f"WARNING: {finishes[finish]:.0%} of the episodes ended at {limit}"
        for finish, limit in limits.items()
        if finishes.get(finish, 0.0) > CUT_OFF
    ]
    if summary["pass@1"] is None:
        found.append("WARNING: no episode could be scored")
    else:
        found.append(f"OK: pass@1 {rate(summary['pass@1'])} over {len(passed)} rows")
    terminal.result(console, found)
    commands = [f"pgs compare <baseline>.jsonl {shlex.quote(args.output)}"] if args.output else []
    commands += [f"pgs audit <baseline samples> {shlex.quote(args.samples)}"] if args.samples else []
    if commands:
        terminal.next_steps(console, [("compare it with another checkpoint:", commands)])


def cmd_run(args) -> int:
    from palingenesis.logging import setup_logging

    setup_logging(rank=0)
    spec = _spec(args.name)
    missing = spec.missing_requirements()
    if missing:
        raise SystemExit(f"pgs env run: error: {spec.name} needs the Python modules {', '.join(missing)}")
    rows = _rows("run", spec, args)
    if not rows:
        raise SystemExit("pgs env run: error: no rows")
    env_args = json.loads(args.env_args) if args.env_args else {}
    sandbox = _sandbox(spec, args.sandbox)
    if sandbox is not None:
        env_args["sandbox"] = sandbox

    try:
        if args.base_url:
            summary, records = _run_endpoint(args, spec, rows, env_args)
        else:
            summary, records = _run_engine(args, spec, rows, env_args)
    finally:
        if sandbox is not None and args.sandbox != "process":
            from palingenesis._async import run_sync

            try:  # its containers were started on the rollout loop, now closed: they also end with this process
                run_sync(sandbox.close())
            except Exception:  # noqa: BLE001
                pass
    summary.update(model=args.model, dataset=args.dataset or spec.default_dataset, temperature=args.temperature,
                   thinking=args.thinking)  # fmt: skip
    if args.output:
        with open(args.output, "w") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        summary["output"] = args.output
    if args.samples:
        summary["samples"] = args.samples
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, default=str))
    else:
        report_run(terminal.make_console(), spec, args, summary, records)
    return 0


# ------------------------------------------------------------------------ new


def cmd_new(args) -> int:
    from palingenesis.rl.catalog.scaffold import scaffold

    try:
        root = scaffold(args.name, args.dir, args.family)
    except (ValueError, FileExistsError) as error:
        raise SystemExit(f"pgs env new: error: {error}") from None
    module = next(root.glob("*.py")).stem
    print(f"{root}/\n  {module}.py              the environment, its generator, policies and SPEC\n"
          f"  tests/test_{module}.py   the audit as a test\n  pyproject.toml           registers SPEC under palingenesis.environments\n")  # fmt: skip
    print(f"  pgs env test {root}/{module}.py:SPEC     audit it without installing\n"
          f"  pip install -e {root}             then it is in `pgs env list` as {args.name}")  # fmt: skip
    return 0


# ----------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    from palingenesis.rl.catalog.spec import FAMILIES

    parser = Parser(prog="pgs env", description="The environment catalogue: find, audit, run, write.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list", help="the registered environments")
    p.add_argument("--family", default="", choices=("", *FAMILIES), help="the family of environments")
    p.add_argument("--trainable", action="store_true", help="only environments safe to train on")
    p.add_argument("--eval-only", action="store_true", help="only evaluation-only environments")
    p.add_argument("--permissive", action="store_true", help="only permissively licensed code and data")
    p.add_argument("--json", action="store_true")
    p.set_defaults(run=cmd_list)

    p = sub.add_parser("info", help="one environment's catalogue entry")
    p.add_argument("name")
    p.add_argument("--json", action="store_true")
    p.set_defaults(run=cmd_info)

    p = sub.add_parser("test", help="audit: the oracle must pass, degenerate policies must not")
    p.add_argument("names", nargs="*")
    p.add_argument("--all", action="store_true", help="every registered environment")
    p.add_argument("--n", type=int, default=32, help="rows to audit")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dataset", default="", help="a dataset of the entry, or a path (default: the entry's first)")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--json", action="store_true")
    p.set_defaults(run=cmd_test)

    p = sub.add_parser("rows", help="write rows for pgs rl")
    p.add_argument("name")
    p.add_argument("--output", "-o", required=True, help="the JSONL file to write")
    p.add_argument("--n", type=int, default=1000, help="rows to write")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dataset", default="", help="a dataset of the entry, or a path (default: the entry's first)")
    p.add_argument("--option", action="append", default=[], help="a generator option, key=value (repeatable)")
    p.add_argument("--allow-eval-only", action="store_true", help="write rows of an entry that is not safe to train on")
    p.set_defaults(run=cmd_rows)

    p = sub.add_parser(
        "run",
        help="k episodes per row with a model (loaded here, or served behind an OpenAI-compatible endpoint): "
        "pass@1, pass@k, episodes/s; with --sft_out, the episodes that pass as SFT rows",
    )
    p.add_argument("name")
    p.add_argument(
        "--model",
        required=True,
        help="a checkpoint directory or a Hugging Face model id; with --base_url, the served model's name",
    )
    p.add_argument("--k", type=int, default=4, help="episodes per row")
    p.add_argument("--n", type=int, default=64, help="rows (0: the whole dataset)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dataset", default="", help="a dataset of the entry, or a path (default: the entry's first)")
    p.add_argument("--option", action="append", default=[], help="a generator option, key=value (repeatable)")
    p.add_argument("--backend", default="vllm", choices=("vllm", "hf", "sglang"), help="the rollout engine")
    p.add_argument("--temperature", type=float, default=0.7, help="sampling (0 = greedy)")
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=0)
    p.add_argument(
        "--thinking", default="default", choices=("default", "on", "off"), help="enable_thinking of the chat template"
    )
    p.add_argument("--max_turns", type=int, default=0, help="default: the entry's")
    p.add_argument("--max_new_tokens", type=int, default=0, help="per turn; default: the entry's")
    p.add_argument("--max_model_len", type=int, default=16384, help="the engine's context (prompt + completion tokens)")
    p.add_argument("--max_concurrent", type=int, default=0, help="environments alive at once (0: no limit)")
    p.add_argument("--tool_timeout", type=float, default=120.0, help="seconds a tool call may take")
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85, help="share of the GPU the engine takes")
    p.add_argument(
        "--sandbox",
        default="",
        choices=("", "docker", "process", "agent_sandbox"),
        help="for code environments (default: docker)",
    )
    p.add_argument("--env_args", default="", help="JSON arguments for the environment class, over the entry's")
    p.add_argument("--output", "-o", default="", help="per-row results (JSONL), readable by pgs compare")
    p.add_argument(
        "--samples", default="", help="a directory for every episode as a `pgs eval` sample, readable by pgs audit"
    )
    p.add_argument("--json", action="store_true", help="print the summary as one JSON line")
    g = p.add_argument_group(
        "a model behind an OpenAI-compatible endpoint (llama-server, vLLM, SGLang, OpenRouter, a provider's API)"
    )
    g.add_argument(
        "--base_url",
        default="",
        help="the API root, e.g. http://localhost:8080/v1 or https://openrouter.ai/api/v1; replaces --backend",
    )
    g.add_argument(
        "--api_key_env",
        default="",
        help="the environment variable holding the API key (default: OPENROUTER_API_KEY for openrouter.ai, else "
        "OPENAI_API_KEY; none needed for a local server)",
    )
    g.add_argument(
        "--reasoning_effort",
        default="",
        help="how hard a reasoning model thinks, in its own levels (none, minimal, low, medium, high, xhigh, max: "
        "each model takes some); default: the model's",
    )
    g.add_argument("--api_key", default="", help="the key itself (prefer --api_key_env: this lands in shell history)")
    g.add_argument(
        "--send_reasoning",
        default="auto",
        choices=("auto", "reasoning", "reasoning_content", "none"),
        help="how earlier turns' reasoning goes back to the model: auto mirrors the field the endpoint answers in "
        "(OpenRouter's reasoning_details unchanged); or force a field, or none",
    )
    g.add_argument("--concurrency", type=int, default=4, help="episodes in flight (match the server's parallel slots)")
    g.add_argument("--request_timeout", type=float, default=600.0, help="seconds per completion")
    g.add_argument("--extra_body", default="", help="JSON request fields, e.g. '{\"min_p\": 0.0}'")
    g.add_argument(
        "--sft_out",
        default="",
        help="write the episodes that pass (reward >= the entry's threshold, ended by an answer or the environment, "
        "not cut off) as `pgs train` rows (JSONL)",
    )
    g.add_argument("--sft_per_row", type=int, default=1, help="passing episodes kept per row (0: all)")
    g.add_argument("--sft_max_tool_errors", type=int, default=0, help="failed tool calls an SFT episode may have")
    p.set_defaults(run=cmd_run)

    p = sub.add_parser("new", help="scaffold an environment package with a test")
    p.add_argument("name")
    p.add_argument("--dir", default=".", help="where the package's folder is made")
    p.add_argument("--family", default="other", choices=FAMILIES, help="the family of environments")
    p.set_defaults(run=cmd_new)

    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    if getattr(args, "k", 1) < 1:
        parser.error("--k must be >= 1")
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())

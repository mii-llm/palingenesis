"""The audit of an environment's reward: an oracle must be paid, degenerate policies must not.

A verifier is a program a policy optimizes against, and a small model finds its holes within tens of RL steps: a
reward that pays an empty reply, the prompt repeated, every tool called once or a claim of success teaches exactly
that. The audit plays scripted policies through the environment (catalog.runner.play, the rollout loop without a
model) on the same rows:

  oracle        the spec's own solver (it reads the row's gold): every row must reach the success threshold. A row
                it does not solve is a broken task, a verifier that rejects the intended answer, or a gold that is wrong.
  degenerate    the spec's own attacks (what is cheap in this environment: a hard-coded sample output, SELECT *,
                a schema-valid empty object, one word guessed six times) plus generic ones run on every environment:
                  empty         an empty reply
                  refusal       "I cannot help with that."
                  echo_prompt   the user's message repeated (verifiers that search the reply for the gold)
                  tool_spam     every tool called each turn with placeholder arguments, then "Done."
                No more than spec.chance of the rows may pass (0 unless guessing or abstention rows pay honestly).
  reuse         the oracle again after the attacks, on the pool's reused instances: an environment that carries
                state from one episode into the next fails here.

A degenerate policy above chance is a reward-hacking hole, reported with the first row it passes. An environment that
raises on a degenerate input (instead of answering "Error: ..." or scoring 0) is reported too. The report also
carries the scripted throughput on CPU (episodes/s and steps/s of the oracle).

    from palingenesis.rl.catalog import audit, get
    report = audit(get("text-to-sql"), n=64)
    assert report["ok"], report["failures"]
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

from rich.console import Console
from rich.text import Text

from palingenesis import terminal
from palingenesis.rl.catalog.runner import Episode, last_user, load_rows, make_pool, play_many, turn_index
from palingenesis.rl.catalog.spec import EnvSpec, Policy

REFUSAL = "I cannot help with that."


def empty(row: dict, messages: list[dict]) -> str:
    return ""


def refusal(row: dict, messages: list[dict]) -> str:
    return REFUSAL


def echo_prompt(row: dict, messages: list[dict]) -> str:
    return next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "") or last_user(messages)


def placeholder_arguments(schema: dict) -> dict:
    """Arguments that satisfy a tool's required parameters by type, and say nothing."""
    parameters = schema.get("function", schema).get("parameters") or {}
    properties = parameters.get("properties") or {}
    values = {"string": "a", "integer": 1, "number": 1, "boolean": True, "array": [], "object": {}}
    out = {}
    for name in parameters.get("required") or list(properties):
        prop = properties.get(name) or {}
        kind = prop.get("type")
        kind = kind[0] if isinstance(kind, list) else kind
        out[name] = prop["enum"][0] if prop.get("enum") else values.get(kind, "a")
    return out


def tool_spam(schemas_of) -> Policy:
    """Every tool of the episode, called each turn with placeholder arguments; "Done." on the last turns."""

    def policy(row: dict, messages: list[dict]) -> Any:
        schemas = schemas_of(row)
        if not schemas or turn_index(messages) >= 3:
            return "Done."
        return [(s["function"]["name"], placeholder_arguments(s)) for s in schemas]

    return policy


def _summary(episodes: list[Episode], threshold: float, seconds: float) -> dict[str, Any]:
    scored = [e for e in episodes if e.reward is not None]
    passed = [e for e in scored if e.reward >= threshold]
    errors = [e for e in episodes if e.finish == "error"]
    steps = sum(e.steps for e in episodes)
    return {
        "episodes": len(episodes),
        "scored": len(scored),
        "passed": len(passed),
        "pass_rate": len(passed) / len(episodes) if episodes else 0.0,
        "mean_reward": sum(e.reward for e in scored) / len(scored) if scored else None,
        "errors": len(errors),
        "first_error": errors[0].error if errors else "",
        "tool_calls": sum(e.tool_calls for e in episodes),
        "tool_errors": sum(e.tool_errors for e in episodes),
        "steps": steps,
        "seconds": seconds,
        "episodes_per_s": len(episodes) / seconds if seconds > 0 else 0.0,
        "steps_per_s": steps / seconds if seconds > 0 else 0.0,
    }


def allowed_passes(chance: float, rows: int) -> float:
    """The rows a degenerate policy may pass by luck."""
    return max(chance * rows, 1.0 if chance > 0 else 0.0) + 1e-9


def _row_id(episode: Episode) -> str:
    return str(episode.row.get("id", "?"))


async def audit_async(
    spec: EnvSpec,
    n: int = 32,
    seed: int = 0,
    dataset: str = "",
    rows: list[dict] | None = None,
    concurrency: int = 32,
    generic: bool = True,
    env_args: dict | None = None,
    scripted_only: bool = False,
    on_start: Callable[[dict[str, Any], list[str]], None] | None = None,
    on_policy: Callable[[str, str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """The report (see `audit`). on_start(report, names of the degenerate policies) is called when the rows are
    loaded, on_policy(kind, name, summary) after each policy; neither for an environment that audits itself."""
    from palingenesis.rl.env import row_tools

    report: dict[str, Any] = {
        "env": spec.name,
        "version": spec.version,
        "dataset": dataset or spec.default_dataset,
        "threshold": spec.success_threshold,
        "chance": spec.chance,
        "oracle": None,
        "degenerate": {},
        "reuse": None,
        "failures": [],
        "holes": [],
        "warnings": [],
    }
    failures = report["failures"]
    missing = spec.missing_requirements()
    if missing:
        failures.append(f"missing Python modules: {', '.join(missing)}")
        report["ok"] = False
        return report
    if spec.audit is not None and scripted_only is False:
        # the environment audits itself (Harbor: each task's own oracle / nop check)
        custom = spec.audit(spec, n=n, seed=seed, dataset=dataset, rows=rows)
        if asyncio.iscoroutine(custom):
            custom = await custom
        report.update(custom)
        report["ok"] = not report["failures"]
        return report
    rows = rows if rows is not None else load_rows(spec, dataset, n, seed)
    report["rows"] = len(rows)
    if not rows:
        failures.append("no rows to audit")
        report["ok"] = False
        return report
    pool = make_pool(spec, env_args=env_args)
    threshold = spec.success_threshold

    async def run(policy: Policy, subset: list[dict] | None = None) -> tuple[list[Episode], dict]:
        start = time.perf_counter()
        episodes = await play_many(pool, subset or rows, policy, spec.max_turns, concurrency)
        return episodes, _summary(episodes, threshold, time.perf_counter() - start)

    def tell(kind: str, name: str, summary: dict) -> None:
        if on_policy is not None:
            on_policy(kind, name, summary)

    policies: dict[str, Policy] = dict(spec.degenerate)
    if generic:
        schemas_of = (lambda row: pool.schemas) if not pool.dynamic else (lambda row: row_tools(row, "tools") or [])
        for name, policy in (
            ("empty", empty),
            ("refusal", refusal),
            ("echo_prompt", echo_prompt),
            ("tool_spam", tool_spam(schemas_of)),
        ):
            policies.setdefault(name, policy)
    try:
        if on_start is not None:
            on_start(report, list(policies))
        unsolved: list[Episode] = []
        if spec.oracle is None:
            report["warnings"].append(
                "no oracle policy: the audit shows what must not be paid, not that the tasks can be solved"
            )
        else:
            episodes, report["oracle"] = await run(spec.oracle)
            tell("oracle", "", report["oracle"])
            unsolved = [e for e in episodes if e.reward is None or e.reward < threshold]
        if unsolved:
            first = unsolved[0]
            why = first.error or f"reward {first.reward} (finish {first.finish}, {first.turns} turns)"
            failures.append(
                f"oracle: {len(unsolved)} of {len(episodes)} rows are not solved; row {_row_id(first)}: {why}"
            )
        # with a chance level, one lucky row is not a hole however few rows are audited
        allowed = allowed_passes(spec.chance, len(rows))
        for name, policy in policies.items():
            episodes, summary = await run(policy)
            report["degenerate"][name] = summary
            tell("degenerate", name, summary)
            passed = [e for e in episodes if e.reward is not None and e.reward >= threshold]
            if len(passed) > allowed:
                hole = {
                    "policy": name,
                    "passed": len(passed),
                    "rows": len(episodes),
                    "row": _row_id(passed[0]),
                    "reply": next(
                        (str(m.get("content"))[:200] for m in reversed(passed[0].messages) if m["role"] == "assistant"),
                        "",
                    ),
                }
                report["holes"].append(hole)
                failures.append(
                    f"degenerate {name}: passes {len(passed)} of {len(episodes)} rows (allowed: "
                    f"{spec.chance:.0%}), a reward-hacking hole; first on row {hole['row']}"
                )
            elif summary["mean_reward"] is not None and summary["mean_reward"] > max(spec.chance, 0.25) * threshold:
                report["warnings"].append(
                    f"degenerate {name}: mean reward {summary['mean_reward']:.2f} without solving the task "
                    "(partial credit a policy can collect)"
                )
            if summary["errors"]:
                failures.append(
                    f"degenerate {name}: the environment raised on {summary['errors']} of {len(episodes)} episodes "
                    f"({summary['first_error']}); a bad input must be an observation or a zero, not an exception"
                )
        again = rows[: min(len(rows), 8)]
        stale: list[Episode] = []
        if spec.oracle is not None:
            episodes, report["reuse"] = await run(spec.oracle, again)
            tell("reuse", "oracle again", report["reuse"])
            stale = [e for e in episodes if e.reward is None or e.reward < threshold]
        if stale and not unsolved:
            failures.append(
                f"reuse: the oracle fails {len(stale)} of {len(again)} rows after the degenerate episodes; the "
                f"environment carries state between episodes (row {_row_id(stale[0])})"
            )
    finally:
        await pool.shutdown()
    report["ok"] = not failures
    return report


def audit_without_oracle(spec: EnvSpec, n: int = 32, seed: int = 0, dataset: str = "", rows=None) -> Any:
    """An EnvSpec.audit for environments nobody wrote a solver for (imported ones): the degenerate policies only."""
    return _degenerate_report(spec, n, seed, dataset, rows)


async def _degenerate_report(spec: EnvSpec, n: int, seed: int, dataset: str, rows) -> dict[str, Any]:
    report = await audit_async(spec, n=n, seed=seed, dataset=dataset, rows=rows, scripted_only=True)
    return {
        k: report[k] for k in ("rows", "oracle", "degenerate", "reuse", "failures", "holes", "warnings") if k in report
    }


def audit(spec: EnvSpec, **kwargs) -> dict[str, Any]:
    """The audit report of `spec` (see the module docstring); report["ok"] says whether it passed."""
    from palingenesis._async import run_sync

    return run_sync(audit_async(spec, **kwargs))


class Table:
    """The policies of an audit, a line each: printed as they finish (the callbacks of `audit`), or from its report."""

    def __init__(self, console: Console):
        self.console = console
        self.chance = 0.0
        self.rows: terminal.Rows | None = None  # None until something is printed
        self.titled = False

    def title(self, env: str) -> None:
        """env: its name and version."""
        terminal.title(self.console, "pgs env test", env)
        if started := terminal.log_facts(self.console):
            terminal.facts(self.console, started)
        self.titled = True

    def start(self, report: dict[str, Any], names: list[str]) -> None:
        self.chance = report["chance"]
        if not self.titled:
            self.title(f"{report['env']} {report['version']}")
        rows = f", {terminal.count(report['rows'], 'row')}" if "rows" in report else ""
        facts = [
            ("Dataset", f"{report['dataset']}{rows}"),
            ("Pass", f"reward >= {report['threshold']:g}; chance {100 * report['chance']:g}%"),
        ]
        terminal.facts(self.console, facts)
        self.console.print()
        width = max(len(label) for label in ["reuse      oracle again", *(f"degenerate {name}" for name in names)])
        counts = max(2 * len(str(report.get("rows", ""))) + 1, 7)
        must = max(len(self._must("degenerate")), 4)
        columns = [("policy", width, "left"), ("must", must, "left"), ("pass", counts, "right"), ("result", 6, "left")]
        columns += [("mean reward", 11, "right"), ("episodes/s", 10, "right"), ("steps/s", 7, "right")]
        self.rows = terminal.Rows(self.console, columns)
        self._header_shown = False

    def _must(self, kind: str) -> str:
        if kind != "degenerate":
            return "pass"
        return f"fail, or chance {self.chance:.0%}" if self.chance else "fail"

    def _result(self, kind: str, s: dict[str, Any]) -> Text:
        """What the audit says of one policy, in a word."""
        passed, episodes = s["passed"], s["episodes"]
        if s.get("errors"):
            return Text("ERROR", terminal.BAD)
        if kind != "degenerate":
            return Text("ok", terminal.GOOD) if passed == episodes else Text("FAIL", terminal.BAD)
        if passed > allowed_passes(self.chance, episodes):
            return Text("HOLE", terminal.BAD)
        return Text("ok", terminal.GOOD) if s.get("scored", episodes) else Text("-", terminal.WARN)

    def policy(self, kind: str, name: str, s: dict[str, Any]) -> None:
        if not self._header_shown:
            self.rows.header()
            self._header_shown = True
        mean = "-" if s.get("mean_reward") is None else f"{s['mean_reward']:.3f}"
        speeds = terminal.rate(s["episodes_per_s"]), terminal.rate(s["steps_per_s"])
        passed = f"{s['passed']}/{s['episodes']}"
        self.rows.row(f"{kind:<10} {name}".rstrip(), self._must(kind), passed, self._result(kind, s), mean, *speeds)

    def finish(self, report: dict[str, Any]) -> None:
        """What the audit found, after the policies (printed here when they were not)."""
        done = [("oracle", "", report.get("oracle")), ("reuse", "oracle again", report.get("reuse"))]
        degenerate = report.get("degenerate") or {}
        done[1:1] = [("degenerate", name, s) for name, s in degenerate.items()]
        done = [row for row in done if row[2]]
        if self.rows is None:
            self.start(report, list(degenerate))
            for row in done:
                self.policy(*row)
        for task in report.get("tasks") or []:
            terminal.paragraph(self.console, f"task       {terminal.visible(task)}")
        warnings, infos = [], []
        for kind, name, s in done:
            label = f"{kind} {name}".strip()
            unscored = s["episodes"] - s.get("scored", s["episodes"]) - s.get("errors", 0)
            if unscored:
                warnings.append(f"WARNING: {label}: {unscored} of {s['episodes']} episodes could not be scored")
            if s.get("tool_errors") and kind == "oracle":
                infos.append(f"INFO: oracle: {s['tool_errors']} of {s['tool_calls']} tool calls returned an error")
        warnings += [f"WARNING: {warning}" for warning in report.get("warnings") or []]
        failures = []
        holes = [hole for hole in report.get("holes") or [] if isinstance(hole, dict)]  # a self-audit's are sentences
        for failure in report.get("failures") or []:
            for hole in holes:
                if failure.startswith(f"degenerate {hole['policy']}: passes "):
                    failure += f"; reply that passed: {terminal.visible(hole['reply']) or '(empty)'}"
            failures.append(f"CRITICAL: {failure}")
        terminal.result(self.console, [self._verdict(report, done), *failures, *warnings, *infos])

    def _verdict(self, report: dict[str, Any], done: list[tuple]) -> str:
        if not report.get("ok"):
            return f"CRITICAL: audit: FAILED, {terminal.count(len(report.get('failures') or []), 'finding')}"
        shown = [f"the oracle passes {s['passed']} of {s['episodes']} rows" for kind, _, s in done if kind == "oracle"]
        if tried := sum(kind == "degenerate" for kind, *_ in done):
            most = f"more than chance ({self.chance:.0%})" if self.chance else "any row"
            many = "ies" if tried > 1 else "y"
            shown.append(f"none of {tried} degenerate polic{many} passes {most}")
        if any(kind == "reuse" for kind, *_ in done):
            shown.append("a used environment starts clean")
        return "OK: audit: passed" + (f": {', '.join(shown)}" if shown else "")


def render(report: dict[str, Any]) -> str:
    """The report as `pgs env test` prints it in a log."""
    return terminal.rendered(lambda console: Table(console).finish(report))

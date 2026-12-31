"""Unified component resolver and discovery registry (`pgs components`).

Every extensible algorithm/backend kind accepts the same five forms:

    built-in name  |  module:attr  |  path/to/file.py:attr  |  entry point  |  Python object

Pure stdlib (never imports `torch`), so config validation and `pgs components` stay fast.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import Any

from palingenesis._loader import load_object
from palingenesis.errors import PalingenesisError


class ComponentError(PalingenesisError, ValueError):
    """A component specification could not be resolved or violates its contract."""


@dataclass(frozen=True, slots=True)
class ComponentKind:
    name: str
    entry_point_group: str
    builtins: tuple[str, ...]
    contract: str
    description: str


COMPONENT_KINDS: dict[str, ComponentKind] = {
    "rl_objectives": ComponentKind(
        name="rl_objectives",
        entry_point_group="palingenesis.rl_objectives",
        builtins=("masked_is", "cispo", "aspo", "icepop", "ipo", "reinforce", "decoupled", "gspo"),
        contract="(t: TokenContext) -> factor | (factor, clipped)",
        description="Per-token RL policy-gradient objectives (loss.type)",
    ),
    "divergences": ComponentKind(
        name="divergences",
        entry_point_group="palingenesis.divergences",
        builtins=("forward_kl", "reverse_kl", "jsd", "skew_forward_kl", "skew_reverse_kl", "tvd"),
        contract="(teacher_lp, student_lq, mask, beta) -> Tensor[rows]",
        description="Off-policy distillation token divergences (distill.divergence)",
    ),
    "sandboxes": ComponentKind(
        name="sandboxes",
        entry_point_group="palingenesis.sandboxes",
        builtins=("subprocess", "docker", "agent_sandbox"),
        contract="Sandbox protocol: async run(jobs) -> list[ExecResult], async close()",
        description="Code execution sandboxes for RL environments (sandbox.backend)",
    ),
    "optimizers": ComponentKind(
        name="optimizers",
        entry_point_group="palingenesis.optimizers",
        builtins=("adamw", "adamw_bf16", "muon", "adamw8bit", "lion8bit", "paged_adamw8bit"),
        contract="(named_params, config) -> Optimizer (or (model, lr, weight_decay) -> Optimizer)",
        description="Training optimizers (train.optimizer)",
    ),
    "token_gates": ComponentKind(
        name="token_gates",
        entry_point_group="palingenesis.token_gates",
        builtins=("deft", "dft", "info_sft", "cadft", "bv_sft"),
        contract="gate(chunk, state) -> Tensor[B, S] (optional prepare(chunk, state) / finalize(state))",
        description="Two-phase SFT token gates (chunked_gated_loss)",
    ),
    "lr_schedules": ComponentKind(
        name="lr_schedules",
        entry_point_group="palingenesis.lr_schedules",
        builtins=("cosine", "linear", "constant", "power_decay", "wsd"),
        contract="(step: int, total_steps: int) -> float",
        description="Learning-rate schedules (train.lr_scheduler)",
    ),
    "plugins": ComponentKind(
        name="plugins",
        entry_point_group="palingenesis.plugins",
        builtins=("ternary-qat", "float-qat", "lora"),
        contract="TrainerPlugin subclass",
        description="Trainer plugins (plugins.custom)",
    ),
    "environments": ComponentKind(
        name="environments",
        entry_point_group="palingenesis.environments",
        builtins=(),
        contract="EnvSpec / ToolEnv",
        description="RL environments (pgs env / env.type)",
    ),
}


def installed_entry_points(kind: str) -> dict[str, Any]:
    """Return `{name: entry_point}` for installed distributions in `kind`'s entry-point group."""
    from importlib.metadata import entry_points

    spec = COMPONENT_KINDS.get(kind)
    if spec is None:
        raise ComponentError(f"unknown component kind {kind!r}; expected one of {sorted(COMPONENT_KINDS)}")
    return {ep.name: ep for ep in entry_points(group=spec.entry_point_group)}


def is_known_or_custom_component(kind: str, spec: Any) -> bool:
    """True when `spec` is a built-in name, an import/file ref (`a:b`), an installed entry point, or a Python object."""
    info = COMPONENT_KINDS[kind]
    if not isinstance(spec, str):
        return callable(spec) or hasattr(spec, "gate") or hasattr(spec, "run")
    if spec in info.builtins:
        return True
    if ":" in spec:
        mod, _, attr = spec.rpartition(":")
        return bool(mod and attr)
    return spec in installed_entry_points(kind)


def resolve_component(kind: str, spec: Any, *, builtins: dict[str, Any] | None = None) -> Any:
    """Resolve `spec` for `kind`: built-in dict lookup, Python object, `module:attr`, `file.py:attr`, or entry point."""
    if kind not in COMPONENT_KINDS:
        raise ComponentError(f"unknown component kind {kind!r}; expected one of {sorted(COMPONENT_KINDS)}")
    info = COMPONENT_KINDS[kind]
    if not isinstance(spec, str):
        return spec
    if builtins is not None and spec in builtins:
        return builtins[spec]
    if ":" in spec:
        return load_object(spec, error_cls=ComponentError)
    eps = installed_entry_points(kind)
    if spec in eps:
        return eps[spec].load()
    known = list(builtins.keys() if builtins is not None else info.builtins) + sorted(eps)
    hint = difflib.get_close_matches(spec, known, n=1)
    extra = f" (did you mean {hint[0]!r}?)" if hint else ""
    raise ComponentError(
        f"unknown {kind} component {spec!r}{extra}; built-ins: {', '.join(info.builtins) or '(none)'} "
        f"(or pass 'module:attr', 'path/to/file.py:attr', or an entry point in {info.entry_point_group!r})."
    )


def list_components(kind: str | None = None) -> list[dict[str, Any]]:
    """Structured listing of registered component kinds, their built-ins, and installed entry points."""
    if kind is not None and kind not in COMPONENT_KINDS:
        raise ComponentError(f"unknown component kind {kind!r}; expected one of {sorted(COMPONENT_KINDS)}")
    selected = [COMPONENT_KINDS[kind]] if kind is not None else list(COMPONENT_KINDS.values())
    rows: list[dict[str, Any]] = []
    for info in selected:
        eps = installed_entry_points(info.name)
        installed = {
            name: f"{ep.value} ({getattr(ep.dist, 'name', '')})" if getattr(ep, "dist", None) else ep.value
            for name, ep in sorted(eps.items())
        }
        rows.append(
            {
                "kind": info.name,
                "group": info.entry_point_group,
                "description": info.description,
                "contract": info.contract,
                "builtins": list(info.builtins),
                "installed": installed,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `pgs components`."""
    from palingenesis import terminal
    from palingenesis._help import Parser

    parser = Parser(prog="pgs components", description="List extensible component kinds, built-ins, and plugins")
    parser.add_argument("kind", nargs="?", default=None, help="Filter to one component kind (e.g. rl_objectives)")
    parser.add_argument("--json", action="store_true", help="Print structured JSON on stdout")
    args = parser.parse_args(argv)

    rows = list_components(args.kind)
    if args.json:
        print(terminal.strict_json_dumps(rows, indent=2))
        return 0

    console = terminal.make_console()
    terminal.title(console, "pgs components", args.kind or "all extensible kinds")
    table = terminal.table("Kind", "Built-ins", "Installed entry points", "Contract")
    for row in rows:
        builtins_str = ", ".join(row["builtins"]) or "—"
        installed_str = ", ".join(row["installed"]) or "—"
        table.add_row(row["kind"], builtins_str, installed_str, row["contract"])
    console.print(table)
    return 0

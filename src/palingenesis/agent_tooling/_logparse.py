"""Parse the trainers' step and evaluation log lines.

`pgs train` (SFT, DEFT, DPO, off-policy distillation) logs one line per optimizer step, as
key=value pairs whose order and set depend on the objective, e.g.

    step=12 loss=0.9027 lr=5.00e-07 tok/s=897 grad_norm=283.6 dt=54.9s
    step=12 loss=0.3121 ce=1.2044 lr=... (DEFT)
    step=12 loss=0.2917 acc=1.000 margin=2.750 lr=... eval=0.3454 (DPO)
    step=0 eval=0.3454 (before training)

Other lines also contain "step=" and "loss" (e.g. "Best model updated: step=10,
eval_loss=0.3454"); only lines with a `loss=` key of their own count.

`pgs rl` and `pgs distill` log every metric of a step or an evaluation, sorted by name, after the
kind and the step:

    step 12 | grad_norm=0.41 loss=0.0123 lr=1e-06 reward=0.375 rewards/correct=0.4 time/step=31.2
    eval 12 | reward=0.41 rewards/correct=0.45
"""

import json
import re

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_STEP = re.compile(r"(?:^|[\s|])step=(\d+)\s")
_KV = re.compile(r"(?<![\w/])([a-z_/]+)=([^\s,]+)")
# RL / OPD: "<kind> <step> | k=v k=v ..." (the logger's own prefix may precede it); "eval_tasks step 50 | ..." is not one
_KIND = re.compile(r"(?:^|[\s|])(?<!eval_tasks )(step|train|eval) (\d+) \| (.*)$")


_LEFT = re.compile(r"\sleft=~?((?:\d+[hms])+)(?:\s|$)")  # left=1h03m: evaluations and checkpoints counted in
_SECONDS = {"h": 3600, "m": 60, "s": 1}
_JSON_STEP_KEYS = {
    "train/loss": "loss",
    "train/loss_avg": "loss_avg",
    "train/lr": "lr",
    "train/grad_norm": "grad_norm",
    "train/tokens_per_sec": "tok/s",
    "train/step_time_s": "dt",
}


def strip_ansi(text: str) -> str:
    """Remove terminal escape sequences so logs captured from a PTY parse like plain files."""
    return _ANSI.sub("", text) if "\x1b" in text else text


def _number(value: str) -> float | None:
    try:
        return float(value.rstrip("s"))
    except ValueError:
        return None


def _parse_json_line(line: str, steps: dict[int, dict], evals: dict[int, dict]) -> bool:
    """Parse one `metrics.jsonl` object into `steps` / `evals`; False if `line` is not a metric row."""
    stripped = line.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return False
    try:
        row = json.loads(stripped)
    except ValueError:
        return False
    if not isinstance(row, dict):
        return False
    raw_step = row.get("step", row.get("train/global_step"))
    if not isinstance(raw_step, int) or isinstance(raw_step, bool):
        return False
    nums = {k: float(v) for k, v in row.items() if isinstance(v, int | float) and not isinstance(v, bool)}
    eval_fields: dict[str, float | int] = {}
    for k, v in nums.items():
        if k.startswith("eval/"):
            sub = k[5:]
            eval_fields["se" if sub == "loss_se" else "change" if sub == "loss_change" else "change_se" if sub == "loss_change_se" else sub] = v
    if eval_fields:
        evals[raw_step] = {**evals.get(raw_step, {}), "step": raw_step, **eval_fields}
    step_fields: dict[str, float | int] = {k: v for k, v in nums.items() if not k.startswith("eval/")}
    for src, dst in _JSON_STEP_KEYS.items():
        if src in nums and dst not in step_fields:
            step_fields[dst] = nums[src]
    if "loss" in step_fields:
        step_fields["step"] = raw_step
        steps[raw_step] = step_fields
    return True


def _parse(text: str) -> tuple[dict[int, dict], dict[int, dict]]:
    """(steps, evaluations) by step. A step logged twice (a resumed run) keeps its last occurrence."""
    steps: dict[int, dict] = {}
    evals: dict[int, dict] = {}
    for line in strip_ansi(text).splitlines():
        if _parse_json_line(line, steps, evals):
            continue
        if m := _KIND.search(line):
            fields = {}
            for pair in m.group(3).split():  # names may hold digits, dots, dashes (k1/<teacher>)
                key, sep, value = pair.partition("=")
                number = _number(value) if sep else None
                if number is not None:
                    fields[key] = number
            fields["step"] = int(m.group(2))
            if m.group(1) == "eval":  # the held-out evaluation and eval_tasks write a line each for one step
                evals[fields["step"]] = {**evals.get(fields["step"], {}), **fields}
            else:
                steps[fields["step"]] = fields
            continue
        m = _STEP.search(line)
        if not m:
            continue
        fields = {k: v for k, v in ((k, _number(v)) for k, v in _KV.findall(line[m.start() :])) if v is not None}
        step = int(m.group(1))
        if left := _LEFT.search(line, m.start()):
            fields["left"] = sum(int(n) * _SECONDS[unit] for n, unit in re.findall(r"(\d+)([hms])", left[1]))
        if "eval" in fields:
            errors = {k: fields[f"eval_{k}"] for k in ("se", "change", "change_se") if f"eval_{k}" in fields}
            evals[step] = {"step": step, "loss": fields["eval"], **errors}
        if "loss" in fields:
            fields["step"] = step
            steps[step] = fields
    return steps, evals


def parse_steps(text: str) -> list[dict]:
    """One dict per logged training step ({"step": int, "loss": float, ...}) of any trainer, ordered
    by step. Only steps that logged a loss."""
    steps, _ = _parse(text)
    return [steps[s] for s in sorted(steps) if "loss" in steps[s]]


def parse_evals(text: str) -> list[dict]:
    """One dict per logged evaluation, ordered by step: {"step", "loss"} from `pgs train` (the eval
    loss), every logged metric (reward, dev_kl, ...) from `pgs rl` / `pgs distill`."""
    _, evals = _parse(text)
    return [evals[s] for s in sorted(evals)]

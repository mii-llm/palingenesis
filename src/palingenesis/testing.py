"""Synthetic contract checker for user-defined algorithm components (`pgs.testing.check_component`).

Catches expensive mistakes (wrong shape/dtype, NaN at ratio 0 or masked -1e30, Python-float
stats hiding GPU syncs, non-finite gradients, non-picklable notebook closures) on tiny CPU
inputs before any weights load.
"""

from __future__ import annotations

import inspect
import math
import pickle
from dataclasses import dataclass, field
from typing import Any

from palingenesis.components import COMPONENT_KINDS, resolve_component


@dataclass
class ComponentCheckReport:
    ok: bool
    kind: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks: dict[str, str] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.ok

    def __repr__(self) -> str:
        status = "OK" if self.ok else f"FAIL ({len(self.errors)} error(s))"
        return f"ComponentCheckReport({self.kind}: {status})"


def _check_picklable(obj: Any, errors: list[str], warnings: list[str]) -> None:
    mod = getattr(obj, "__module__", "")
    qual = getattr(obj, "__qualname__", "")
    if mod == "__main__" or "<locals>" in qual:
        warnings.append(
            f"{obj!r} is defined in {mod or '<locals>'}: it will work in-process, but cannot be "
            "launched in worker subprocesses or multi-GPU jobs."
        )
    try:
        pickle.dumps(obj)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"component is not picklable: {type(exc).__name__}: {exc}")


def check_component(obj: Any, kind: str, *, check_picklable: bool = False) -> ComponentCheckReport:
    """Validate a custom component against its palingenesis contract on synthetic CPU tensors."""
    if kind not in COMPONENT_KINDS:
        return ComponentCheckReport(
            ok=False,
            kind=kind,
            errors=[f"unknown component kind {kind!r}; expected one of {sorted(COMPONENT_KINDS)}"],
        )

    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, str] = {}

    try:
        resolved = resolve_component(kind, obj) if isinstance(obj, str) else obj
    except Exception as exc:  # noqa: BLE001
        return ComponentCheckReport(ok=False, kind=kind, errors=[f"resolution failed: {exc}"])

    if check_picklable:
        _check_picklable(resolved, errors, warnings)

    if kind == "rl_objectives":
        _check_rl_objective(resolved, errors, checks)
    elif kind == "divergences":
        _check_divergence(resolved, errors, checks)
    elif kind == "token_gates":
        _check_token_gate(resolved, errors, checks)
    elif kind == "sandboxes":
        _check_sandbox(resolved, errors, checks)
    elif kind == "optimizers":
        _check_optimizer(resolved, errors, checks)
    elif kind == "lr_schedules":
        _check_lr_schedule(resolved, errors, checks)
    elif kind == "plugins":
        from palingenesis.hooks import build_plugin

        try:
            build_plugin(resolved)
            checks["plugin_validation"] = "ok"
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))

    return ComponentCheckReport(ok=not errors, kind=kind, errors=errors, warnings=warnings, checks=checks)


def _check_rl_objective(fn: Any, errors: list[str], checks: dict[str, str]) -> None:
    import torch

    from palingenesis.rl.config import RLLossConfig
    from palingenesis.rl.losses import TokenContext, policy_loss

    torch.manual_seed(0)
    n = 32
    lp = torch.randn(n, dtype=torch.float32, requires_grad=True)
    behaviour = lp.detach() + 0.3 * torch.randn(n)
    # Include ratio == 0 edge case (very negative log_ratio) and large ratio
    behaviour[0] = lp.detach()[0] + 100.0
    behaviour[1] = lp.detach()[1] - 3.0
    adv = torch.randn(n)
    adv[0] = -1.0
    adv[1] = 1.0
    weight = torch.ones(n)
    seq = torch.arange(4).repeat_interleave(8)
    seq_len = torch.full((4,), 8.0)
    cfg = RLLossConfig()
    cfg.type = fn

    if getattr(fn, "whole_sequence", False):
        try:
            loss, stats = policy_loss(lp, behaviour, adv, weight, seq, 4, seq_len, cfg)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"whole_sequence objective raised: {type(exc).__name__}: {exc}")
            return
        if not torch.is_tensor(loss) or loss.ndim != 0 or not torch.isfinite(loss):
            errors.append(f"loss must be a finite 0-d tensor, got {loss!r}")
        for k, v in stats.items():
            if not torch.is_tensor(v) or v.ndim != 0:
                errors.append(f"stats[{k!r}] must be a 0-d tensor (Python floats hide GPU syncs), got {type(v).__name__}")
        if not errors:
            loss.backward()
            if lp.grad is None or not torch.isfinite(lp.grad).all():
                errors.append("backward produced missing or non-finite gradients")
            else:
                checks["whole_sequence_backward"] = "ok"
        return

    # Test TokenContext factor contract directly (including ratio=0 edge case)
    log_ratio = lp.detach() - behaviour
    ratio = log_ratio.exp()
    ctx = TokenContext(
        ratio=ratio,
        log_ratio=log_ratio,
        advantage=adv,
        forced=None,
        config=cfg,
        _lp=lp.detach(),
        _behaviour=behaviour,
    )
    try:
        out = fn(ctx)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"objective raised on synthetic batch: {type(exc).__name__}: {exc}")
        return

    if isinstance(out, tuple):
        if len(out) != 2:
            errors.append(f"expected factor or (factor, clipped), got tuple of length {len(out)}")
            return
        factor, clipped = out
        if not torch.is_tensor(clipped) or clipped.shape != ratio.shape:
            errors.append(f"clipped must be a Tensor of shape {tuple(ratio.shape)}, got {type(clipped).__name__}")
    else:
        factor = out

    if not torch.is_tensor(factor):
        errors.append(f"factor must be a Tensor, got {type(factor).__name__}")
        return
    if factor.shape != ratio.shape:
        errors.append(f"factor shape {tuple(factor.shape)} != expected {tuple(ratio.shape)}")
    if not torch.isfinite(factor).all():
        errors.append("factor contains NaN or Inf (check ratio=0 / extreme ratio handling)")
    checks["factor_shape_and_finite"] = "ok" if not errors else "failed"

    if not errors:
        loss, stats = policy_loss(lp, behaviour, adv, weight, seq, 4, seq_len, cfg)
        if not torch.isfinite(loss):
            errors.append(f"policy_loss returned non-finite loss: {loss}")
        else:
            loss.backward()
            if lp.grad is None or not torch.isfinite(lp.grad).all():
                errors.append("backward produced missing or non-finite gradients")
            else:
                checks["policy_loss_backward"] = "ok"


def _check_divergence(fn: Any, errors: list[str], checks: dict[str, str]) -> None:
    import torch
    import torch.nn.functional as F

    from palingenesis.distill.losses import _NEG

    torch.manual_seed(0)
    rows, vocab = 4, 16
    t_logits = torch.randn(rows, vocab)
    s_logits = torch.randn(rows, vocab, requires_grad=True)
    lp = F.log_softmax(t_logits, dim=-1)
    lq = F.log_softmax(s_logits, dim=-1)
    mask = torch.ones(rows, vocab, dtype=torch.bool)
    mask[:, -4:] = False
    lp_m = lp.masked_fill(~mask, _NEG)
    lq_m = lq.masked_fill(~mask, _NEG)

    try:
        out = fn(lp_m, lq_m, mask, 0.5)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"divergence raised: {type(exc).__name__}: {exc}")
        return

    if not torch.is_tensor(out) or out.shape != (rows,):
        errors.append(f"divergence must return Tensor[{rows}], got {getattr(out, 'shape', type(out).__name__)}")
        return
    if not torch.isfinite(out).all():
        errors.append("divergence returned NaN/Inf when masked entries hold -1e30")
        return
    out.sum().backward()
    if s_logits.grad is None or not torch.isfinite(s_logits.grad).all():
        errors.append("divergence backward produced missing or non-finite gradients")
        return
    checks["masked_neg_and_backward"] = "ok"


def _check_token_gate(obj: Any, errors: list[str], checks: dict[str, str]) -> None:
    import torch

    from palingenesis.plugins import chunked_gated_loss

    torch.manual_seed(0)
    hidden = torch.randn(2, 8, 12, requires_grad=True)
    labels = torch.randint(0, 16, (2, 8))
    labels[:, :2] = -100
    head = torch.nn.Linear(12, 16, bias=False)
    stats: dict[str, float] = {}
    try:
        loss = chunked_gated_loss(hidden, labels, head, obj, num_chunks=2, global_valid_tokens=12.0, stats=stats)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"token gate raised in chunked_gated_loss: {type(exc).__name__}: {exc}")
        return
    if not torch.is_tensor(loss) or not torch.isfinite(loss):
        errors.append(f"chunked_gated_loss returned non-finite loss: {loss!r}")
        return
    loss.backward()
    if hidden.grad is None or not torch.isfinite(hidden.grad).all():
        errors.append("token gate backward produced missing or non-finite hidden gradients")
        return
    checks["chunked_gated_loss"] = "ok"


def _check_sandbox(obj: Any, errors: list[str], checks: dict[str, str]) -> None:
    from palingenesis._async import run_sync
    from palingenesis.rl.config import SandboxConfig
    from palingenesis.rl.sandbox import ExecJob, ExecResult, make_sandbox

    try:
        if hasattr(obj, "run") and hasattr(obj, "close") and not isinstance(obj, type):
            sb = obj
        else:
            cfg = SandboxConfig(backend=obj, allow_unsafe=True)
            sb = make_sandbox(cfg)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"sandbox construction failed: {type(exc).__name__}: {exc}")
        return

    if not callable(getattr(sb, "run", None)) or not callable(getattr(sb, "close", None)):
        errors.append("sandbox must implement async run(jobs) and async close()")
        return
    if not inspect.iscoroutinefunction(sb.run):
        errors.append("sandbox.run must be an async method")
    if not inspect.iscoroutinefunction(sb.close):
        errors.append("sandbox.close must be an async method")
    if errors:
        return

    async def _exercise():
        try:
            jobs = [
                ExecJob(files={"main.py": "print(1)"}, timeout=5.0),
                ExecJob(files={"main.py": "print(2)"}, timeout=5.0),
            ]
            results = await sb.run(jobs)
            if not isinstance(results, list) or len(results) != 2:
                errors.append(f"sandbox.run(2 jobs) must return a list of 2 ExecResult, got {results!r}")
            elif not all(isinstance(r, ExecResult) for r in results):
                errors.append("every element returned by sandbox.run must be an ExecResult")
            else:
                checks["run_order_and_close"] = "ok"
        finally:
            await sb.close()

    try:
        run_sync(_exercise())
    except Exception as exc:  # noqa: BLE001
        errors.append(f"sandbox.run/close raised: {type(exc).__name__}: {exc}")


def _check_optimizer(factory: Any, errors: list[str], checks: dict[str, str]) -> None:
    import torch

    from palingenesis.optim import build_optimizer

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU(), torch.nn.Linear(8, 4))
    before = [p.detach().clone() for p in model.parameters()]
    try:
        opt = build_optimizer(model, lr=1e-2, weight_decay=0.01, optimizer_name=factory)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"optimizer factory failed: {type(exc).__name__}: {exc}")
        return
    if not isinstance(opt, torch.optim.Optimizer):
        errors.append(f"optimizer factory must return a torch.optim.Optimizer, got {type(opt).__name__}")
        return
    loss = model(torch.randn(2, 8)).pow(2).mean()
    loss.backward()
    opt.step()
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        errors.append("optimizer step produced non-finite parameters")
        return
    if all(torch.equal(p, b) for p, b in zip(model.parameters(), before)):
        errors.append("optimizer step did not update any parameter")
        return
    checks["optimizer_step"] = "ok"


def _check_lr_schedule(fn: Any, errors: list[str], checks: dict[str, str]) -> None:
    from palingenesis.optim import lr_scale_at

    for step in (0, 5, 9, 10):
        try:
            scale = lr_scale_at(step, 10, scheduler_type=fn)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"lr_schedule raised at step={step}: {type(exc).__name__}: {exc}")
            return
        if not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale < 0:
            errors.append(f"lr_schedule returned invalid scale {scale!r} at step={step} (expected finite float >= 0)")
            return
    checks["lr_schedule_range"] = "ok"

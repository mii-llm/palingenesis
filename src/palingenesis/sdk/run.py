"""Steppable training runs (`Run`, `Step`, `StepController`) and low-level researcher primitives.

Usage:
    with pgs.SFT(config, data=rows).start() as run:
        for step in run:
            if step.n == 10:
                run.lr_scale = 0.5
                scores = run.evaluate()
                run.save("probe_10")
            if step.n == 20:
                run.stop()

Lower-level researcher loop (on SFT / DPO runs):
    with pgs.SFT(config, data=rows).start() as run:
        out = run.forward_backward(window)
        step = run.optim_step()

Every run runs on the caller's own thread via a single-thread Python generator so CUDA streams,
signal handlers, and Jupyter interrupts stay deterministic. On exit (`with` / `close()`), `Run`
closes the generator cleanly, restores `RunScope`, and drops strong references to model/optimizer/
engine so IPython tracebacks cannot pin GPU memory (N2).
"""

from __future__ import annotations

import gc
import html
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from palingenesis.errors import PalingenesisError
from palingenesis.sdk.result import Result
from palingenesis.sdk.scope import RunScope


@dataclass
class Step:
    """Snapshot of one completed optimizer step yielded by `for step in run:`."""

    n: int
    logged: bool = True
    metrics: dict[str, float] = field(default_factory=dict)
    skipped: bool = False
    lr: float = 0.0
    grad_norm: float | None = None

    def __repr__(self) -> str:
        bits = [f"n={self.n}"]
        if self.skipped:
            bits.append("skipped=True")
        for key in ("train/loss", "loss", "outcome/reward_all", "reward"):
            if key in self.metrics and isinstance(self.metrics[key], (int, float)):
                bits.append(f"{key}={self.metrics[key]:.4g}")
        if self.lr:
            bits.append(f"lr={self.lr:.2e}")
        return f"Step({', '.join(bits)})"

    def _repr_html_(self) -> str:
        rows = [("step", str(self.n))]
        if self.skipped:
            rows.append(("skipped", "true"))
        if self.lr:
            rows.append(("lr", f"{self.lr:.2e}"))
        if self.grad_norm is not None:
            rows.append(("grad_norm", f"{self.grad_norm:.4g}"))
        for k in sorted(self.metrics):
            v = self.metrics[k]
            if isinstance(v, (int, float)):
                rows.append((k, f"{v:.4g}"))
        body = "".join(
            f"<tr><td style='padding:2px 8px;color:#555'>{html.escape(k)}</td>"
            f"<td style='padding:2px 8px'><code>{html.escape(v)}</code></td></tr>"
            for k, v in rows[:12]
        )
        return f"<div><strong>Step {self.n}</strong><table style='border-collapse:collapse;margin-top:4px'>{body}</table></div>"


class StepController:
    """Internal synchronous bridge between a trainer generator and the user's `Run` handle."""

    __slots__ = (
        "lr_scale",
        "stop_requested",
        "manual",
        "evaluate_fn",
        "save_fn",
        "sample_fn",
        "forward_backward_fn",
        "optim_step_fn",
        "last_step",
        "interrupted",
        "_refs",
    )

    def __init__(self, *, manual: bool = False) -> None:
        self.lr_scale: float = 1.0
        self.stop_requested: bool = False
        self.manual: bool = manual
        self.evaluate_fn: Callable[[], dict[str, float]] | None = None
        self.save_fn: Callable[[str | None], Path | str | None] | None = None
        self.sample_fn: Callable[..., list[str]] | None = None
        self.forward_backward_fn: Callable[..., dict[str, float]] | None = None
        self.optim_step_fn: Callable[[], Step] | None = None
        self.last_step: Step | None = None
        self.interrupted: bool = False
        self._refs: dict[str, Any] = {}

    def clear_refs(self) -> None:
        """Drop references to live model / optimizer / engine objects so GPU VRAM is freed (N2)."""
        self.evaluate_fn = None
        self.save_fn = None
        self.sample_fn = None
        self.forward_backward_fn = None
        self.optim_step_fn = None
        self._refs.clear()


def sample_model_completions(
    model: Any,
    tokenizer: Any,
    prompts: list[str | list[dict]],
    *,
    device: Any,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    is_parallel: bool = False,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> list[str]:
    """Generate completions from a single-process live model (refused under FSDP / TP / PP)."""
    if is_parallel:
        raise PalingenesisError(
            "run.sample() is only supported in single-process runs (refused under FSDP / TP / PP).",
            hint="Save a checkpoint with run.save() and evaluate or sample separately.",
        )
    import torch

    was_training = model.training
    model.eval()
    outputs: list[str] = []
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    tpl_kwargs = dict(chat_template_kwargs or {})
    try:
        with torch.no_grad():
            for prompt in prompts:
                is_chat = isinstance(prompt, list)
                if is_chat:
                    text = tokenizer.apply_chat_template(
                        prompt, tokenize=False, add_generation_prompt=True, **tpl_kwargs
                    )
                else:
                    text = str(prompt)
                enc = tokenizer(text, return_tensors="pt", add_special_tokens=not is_chat)
                input_ids = enc["input_ids"].to(device)
                attention_mask = enc.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": int(max_new_tokens),
                    "pad_token_id": pad_id,
                    "do_sample": temperature > 0.0,
                }
                if temperature > 0.0:
                    gen_kwargs["temperature"] = float(temperature)
                    gen_kwargs["top_p"] = float(top_p)
                if attention_mask is not None:
                    gen_kwargs["attention_mask"] = attention_mask
                generated = model.generate(input_ids=input_ids, **gen_kwargs)
                new_tokens = generated[0, input_ids.shape[1] :]
                outputs.append(tokenizer.decode(new_tokens, skip_special_tokens=True))
    finally:
        model.train(was_training)
    return outputs


def forward_backward_window(
    model: Any,
    window: list[dict[str, Any]],
    *,
    device: Any,
    compute_dtype: Any,
    bf16: bool,
    loss_fn: Callable[[Any, dict[str, Any]], Any] | None = None,
    refuse_reason: str = "",
    ce_chunk_tokens: int = 1024,
) -> dict[str, float]:
    """Run forward + backward over one accumulation window of micro-batches, normalized by total valid tokens.

    Memory & speed guarantees:
      - Counts valid tokens on shifted labels (`labels[..., 1:]`) so denominator matches next-token CE exactly.
      - Disables KV caching (`use_cache=False`) for the forward pass so no cache tensors are allocated.
      - Computes cross-entropy in bounded token chunks (`ce_chunk_tokens`) instead of materializing a full
        `[B, L, V]` float32 logit copy, and drops `out`/`logits` before `.backward()`.
      - Accumulates detached loss scalars on-device with ONE `.item()` sync per window.
    """
    if refuse_reason:
        raise PalingenesisError(refuse_reason)
    if not window:
        raise PalingenesisError("forward_backward(window) requires at least one micro-batch.")

    import math

    import torch
    import torch.nn.functional as F

    from palingenesis.data import IGNORE_INDEX
    from palingenesis.logits import final_hidden_states, output_head
    from palingenesis.loss import chunked_cross_entropy_loss, shift_labels

    model.train()
    valid_tokens = 0
    for batch in window:
        labels = batch.get("labels")
        if labels is not None:
            shifted = labels[..., 1:] if labels.ndim >= 2 and labels.shape[-1] > 1 else labels
            valid_tokens += int((shifted != IGNORE_INDEX).sum().item())
    denom = max(valid_tokens, 1)
    loss_accum: Any = None
    use_autocast = bool(bf16 and getattr(device, "type", str(device)) == "cuda")
    cfg = getattr(model, "config", None)
    prev_use_cache = getattr(cfg, "use_cache", None) if cfg is not None else None
    if cfg is not None and prev_use_cache is not False:
        cfg.use_cache = False

    # Use palingenesis's SOTA fused chunked Linear CE when `loss_fn is None` and `ce_chunk_tokens > 0`:
    # never materializes full [B, L, V] logits and backprops each slice immediately!
    lm_head = None
    if loss_fn is None and ce_chunk_tokens > 0:
        try:
            lm_head = output_head(model)
        except Exception:  # noqa: BLE001 — custom model without standard lm_head falls back to model(...)
            lm_head = None

    try:
        for batch in window:
            moved = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=use_autocast):
                if loss_fn is not None:
                    raw_loss = loss_fn(model, moved)
                    scaled = raw_loss / len(window)
                elif lm_head is not None:
                    hidden = final_hidden_states(
                        model,
                        input_ids=moved["input_ids"],
                        attention_mask=moved.get("attention_mask"),
                    )
                    shifted_labels = shift_labels(moved["labels"])
                    n_chunks = max(1, math.ceil(shifted_labels.numel() / ce_chunk_tokens))
                    scaled = chunked_cross_entropy_loss(
                        hidden,
                        shifted_labels,
                        lm_head,
                        num_chunks=n_chunks,
                        global_valid_tokens=float(denom),
                    )
                    hidden = None
                else:
                    out = model(
                        input_ids=moved["input_ids"],
                        attention_mask=moved.get("attention_mask"),
                    )
                    logits = out.logits
                    labels = moved["labels"]
                    shift_logits = logits[..., :-1, :].reshape(-1, logits.size(-1))
                    shift_labels_flat = labels[..., 1:].reshape(-1)
                    loss_sum = F.cross_entropy(
                        shift_logits.float(),
                        shift_labels_flat,
                        ignore_index=IGNORE_INDEX,
                        reduction="sum",
                    )
                    scaled = loss_sum / denom
                    out = logits = shift_logits = shift_labels_flat = None
            detached = scaled.detach().float()
            loss_accum = detached if loss_accum is None else (loss_accum + detached)
            scaled.backward()
            scaled = moved = None
    finally:
        if cfg is not None and prev_use_cache is not None and prev_use_cache is not False:
            cfg.use_cache = prev_use_cache

    total_loss = float(loss_accum.item()) if loss_accum is not None else 0.0
    return {"loss": total_loss, "tokens": float(valid_tokens)}


class Run:
    """Interactive handle over a steppable training run (`with recipe.start() as run:`)."""

    def __init__(
        self,
        *,
        recipe: str,
        output_dir: Path,
        gen_factory: Callable[[StepController], Iterator[Step]],
        result_builder: Callable[[Any], Result],
        use_scope: bool = True,
        manual: bool = False,
    ):
        self.recipe = recipe
        self.output_dir = Path(output_dir)
        self.manual = manual
        self._gen_factory: Callable[[StepController], Iterator[Step]] | None = gen_factory
        self._result_builder: Callable[[Any], Result] | None = result_builder
        self._scope: RunScope | None = RunScope() if use_scope else None
        self._ctrl = StepController(manual=manual)
        self._gen: Iterator[Step] | None = None
        self._result: Result | None = None
        self._closed: bool = False
        self._started: bool = False

    def __enter__(self) -> Run:
        if self._scope is not None:
            self._scope.__enter__()
        assert self._gen_factory is not None
        self._gen = self._gen_factory(self._ctrl)
        self._gen_factory = None  # release closure over config / in-memory data / plugins once started
        self._started = True
        if self.manual:
            # Advance to step-0 boundary immediately so forward_backward() / optim_step() / save() /
            # evaluate() / sample() are live on entry without running a dataloader step first.
            try:
                step0 = next(self._gen)
                self._ctrl.last_step = step0
            except StopIteration as done:
                if self._result_builder is not None:
                    self._result = self._result_builder(done.value)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close(interrupted=(exc_type is not None or (not self.manual and self._result is None)))

    def _ensure_open(self) -> None:
        if self._closed:
            raise PalingenesisError("Run is already closed.")
        if not self._started:
            self.__enter__()

    @property
    def lr_scale(self) -> float:
        return self._ctrl.lr_scale

    @lr_scale.setter
    def lr_scale(self, value: float) -> None:
        val = float(value)
        if val < 0:
            raise PalingenesisError(f"run.lr_scale must be >= 0, got {value!r}")
        self._ctrl.lr_scale = val

    @property
    def step(self) -> Step | None:
        return self._ctrl.last_step

    @property
    def result(self) -> Result | None:
        return self._result

    def __iter__(self) -> Iterator[Step]:
        self._ensure_open()
        assert self._gen is not None
        while not self._closed:
            try:
                step = next(self._gen)
            except StopIteration as done:
                self._result = self._result_builder(done.value)
                break
            self._ctrl.last_step = step
            yield step
            if self._ctrl.stop_requested:
                # Drain cleanly so the trainer saves and finalizes on all ranks
                try:
                    next(self._gen)
                except StopIteration as done:
                    self._result = self._result_builder(done.value)
                break

    def evaluate(self) -> dict[str, float]:
        """Run evaluation at the current step boundary."""
        self._ensure_open()
        if self._ctrl.evaluate_fn is None:
            raise PalingenesisError(
                "run.evaluate() is available at a step boundary (after at least one step or during setup)."
            )
        return self._ctrl.evaluate_fn()

    def save(self, name: str | None = None) -> Path | None:
        """Save a checkpoint or named export at the current step boundary."""
        self._ensure_open()
        if self._ctrl.save_fn is None:
            raise PalingenesisError("run.save() is available at a step boundary.")
        out = self._ctrl.save_fn(name)
        return Path(out) if out is not None else None

    def sample(
        self,
        prompts: list[str | list[dict]],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> list[str]:
        """Sample completions from the live model at the current step boundary (single-process only)."""
        self._ensure_open()
        if self._ctrl.sample_fn is None:
            raise PalingenesisError("run.sample() is available at a step boundary.")
        kw: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        if chat_template_kwargs is not None:
            kw["chat_template_kwargs"] = chat_template_kwargs
        return self._ctrl.sample_fn(prompts, **kw)

    def forward_backward(
        self,
        window: list[dict[str, Any]],
        *,
        loss_fn: Callable[[Any, dict[str, Any]], Any] | None = None,
    ) -> dict[str, float]:
        """Low-level researcher API: run forward + backward over one accumulation window of micro-batches."""
        self._ensure_open()
        if self._ctrl.forward_backward_fn is None:
            raise PalingenesisError("run.forward_backward() is only available at a step boundary of SFT/DPO runs.")
        return self._ctrl.forward_backward_fn(window, loss_fn=loss_fn)

    def optim_step(self) -> Step:
        """Low-level researcher API: clip gradients, step optimizer + scheduler, and zero gradients."""
        self._ensure_open()
        if self._ctrl.optim_step_fn is None:
            raise PalingenesisError("run.optim_step() is only available at a step boundary of SFT/DPO runs.")
        step = self._ctrl.optim_step_fn()
        self._ctrl.last_step = step
        return step

    def stop(self) -> None:
        """Request a clean stop at the current step boundary (every rank stops together and saves)."""
        self._ctrl.stop_requested = True

    def close(self, *, interrupted: bool = False) -> None:
        """Close the run, release model/optimizer/engine references, and restore `RunScope`."""
        if self._closed:
            return
        self._closed = True
        self._ctrl.interrupted = interrupted
        gen, self._gen = self._gen, None
        result_builder, self._result_builder = self._result_builder, None
        if gen is not None:
            if self.manual and not interrupted and self._result is None:
                # Let the trainer finalize (save_final + TrainResult) cleanly on normal exit from manual mode
                try:
                    next(gen)
                except StopIteration as done:
                    if result_builder is not None:
                        self._result = result_builder(done.value)
                except BaseException:
                    pass
            try:
                gen.close()
            except BaseException:
                pass
        self._ctrl.clear_refs()
        self._gen_factory = None
        scope, self._scope = self._scope, None
        if scope is not None:
            scope.__exit__(None, None, None)
        gc.collect()

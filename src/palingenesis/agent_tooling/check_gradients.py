#!/usr/bin/env python3
"""Gradient health check: one forward and backward pass, norms per tensor and per layer.

Runs a single forward-backward pass on a small batch and reports
gradient statistics to diagnose:
    - Vanishing gradients (norms < 1e-7)
    - Exploding gradients (norms > 100 before clipping)
    - Tensors without a gradient
    - Imbalanced norms across depth (gradient should flow smoothly)

Usage:
    python -m palingenesis.agent_tooling.check_gradients --config configs/single_gpu.yaml

Requires 1 GPU. Loads model, runs 1 forward-backward, reports norms.
"""

import math
import re
import sys
import time
from collections.abc import Callable

import torch
from rich.console import Console
from rich.text import Text
from transformers import AutoModelForCausalLM

from palingenesis import terminal
from palingenesis.agent_tooling import _args
from palingenesis.agent_tooling._pipeline import load_tokenizer, training_samples
from palingenesis.config import Config
from palingenesis.data import collate_fn

STACK = re.compile(r"(.*?\b(?:layers?|blocks?|h))\.(\d+)\.")  # "model.layers.3.": the stack and the layer's number
MAX_DEPTH_ROWS = 12


def check_gradients(config: Config, console: Console | None = None) -> dict:
    """Run one step and collect the gradient norm of every tensor. `console` gets the progress lines (default:
    stderr, since a caller may print JSON)."""
    console = console or terminal.make_console(sys.stderr)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # One batch of exactly what the trainer consumes, read first: data without a sample is known before the model loads
    with terminal.activity(console, "", "reading the tokenizer and 2 rows of the data"):
        tokenizer = load_tokenizer(config)
        samples = []
        for s in training_samples(config, tokenizer):
            samples.append({k: v for k, v in s.items() if k != "side"})
            if len(samples) >= 2:
                break
    if not samples:
        return _empty_result()

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    model_dtype = dtype_map[config.model.torch_dtype]

    how = "initialising at random" if config.model.init == "random" else "loading"
    began = time.perf_counter()
    with terminal.activity(console, "", f"{how} the model {config.model.name_or_path} ({model_dtype})"):
        if (
            config.model.init == "random"
        ):  # training from scratch: the gradients of the initialisation the run starts from
            from palingenesis import model_init

            model = model_init.random_init(
                config.model.name_or_path,
                seed=model_init.init_seed(config),
                dtype=model_dtype,
                trust_remote_code=config.model.trust_remote_code,
                tokenizer=tokenizer,
            ).to(device)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                config.model.name_or_path,
                dtype=model_dtype,
                trust_remote_code=config.model.trust_remote_code,
            ).to(device)
    where = device.type if device.type == "cuda" else "cpu (no GPU found)"
    terminal.timed(console, f"model on {where} after {terminal.duration(time.perf_counter() - began)}")
    model.config.use_cache = False
    model.train()

    pad_id = tokenizer.pad_token_id or 0
    batch = collate_fn(samples, pad_id)
    # The model's own inputs only: loss weights, unlikelihood targets and source tags belong to the trainer's
    # losses, and for packed rows (position_ids) document masking is the trainer's job, not needed here.
    batch = {k: batch[k].to(device) for k in ("input_ids", "attention_mask", "labels")}

    # Forward-backward
    with terminal.activity(console, "", "forward and backward pass"):
        autocast_dtype = torch.bfloat16 if config.train.bf16 else model_dtype
        with torch.amp.autocast(
            device.type, dtype=autocast_dtype, enabled=bool(config.train.bf16 and device.type == "cuda")
        ):
            outputs = model(**batch)
            loss = outputs.loss

        loss.backward()
        loss_value = loss.item()

    # Gradient norm of every tensor
    layer_norms = {}
    total_params = 0
    grad_params = 0
    zero_grad_params = 0

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        total_params += param.numel()

        if param.grad is not None:
            grad_params += param.numel()
            norm = param.grad.float().norm(2).item()
            layer_norms[name] = {
                "norm": norm,
                "shape": list(param.shape),
                "numel": param.numel(),
                "max_abs": param.grad.float().abs().max().item(),
                "has_nan": torch.isnan(param.grad).any().item(),
                "has_inf": torch.isinf(param.grad).any().item(),
            }
            if norm == 0:
                zero_grad_params += param.numel()
        else:
            layer_norms[name] = {"norm": 0.0, "shape": list(param.shape), "numel": param.numel(), "dead": True}
            zero_grad_params += param.numel()

    # Analysis
    issues = []
    norms = [v["norm"] for v in layer_norms.values() if v["norm"] > 0]
    has_nan = any(v.get("has_nan", False) for v in layer_norms.values())
    has_inf = any(v.get("has_inf", False) for v in layer_norms.values())
    dead_layers = [k for k, v in layer_norms.items() if v.get("dead") or v["norm"] == 0]
    tiny_grad = [k for k, v in layer_norms.items() if 0 < v["norm"] < 1e-7]
    huge_grad = [k for k, v in layer_norms.items() if v["norm"] > 100]

    if has_nan:
        issues.append("CRITICAL: NaN in gradients — model numerics broken.")
    if has_inf:
        issues.append("CRITICAL: Inf in gradients — loss explosion.")
    if len(dead_layers) > len(layer_norms) * 0.3:
        issues.append(
            f"WARNING: {len(dead_layers)} layers have zero gradient ({100 * len(dead_layers) / len(layer_norms):.0f}%)."
        )
    if tiny_grad:
        issues.append(f"WARNING: {len(tiny_grad)} layers have vanishing gradients (<1e-7).")
    if huge_grad:
        issues.append(f"WARNING: {len(huge_grad)} layers have large gradients (>100).")

    # Check gradient flow across depth (for transformer layers)
    q_proj = [
        (name, info["norm"])
        for name, info in layer_norms.items()
        if "layers." in name and ".self_attn." in name and "q_proj" in name
    ]
    depth_extremes = None
    if len(q_proj) > 4:
        lowest, highest = min(q_proj, key=lambda x: x[1]), max(q_proj, key=lambda x: x[1])
        ratio = highest[1] / max(lowest[1], 1e-30)
        if ratio > 1000:
            depth_extremes = (lowest, highest)
            issues.append(
                f"WARNING: Gradient norm ratio across layers is {ratio:.0f}x — "
                "possible vanishing/exploding gradient flow."
            )

    if not issues:
        issues.append("OK: Gradient health looks good.")

    return {
        "loss": loss_value,
        "total_grad_norm": sum(n**2 for n in norms) ** 0.5 if norms else 0,
        "total_params": total_params,
        "params_with_grad": grad_params,
        "zero_grad_params": zero_grad_params,
        "num_layers": len(layer_norms),
        "min_norm": min(norms) if norms else 0,
        "max_norm": max(norms) if norms else 0,
        "median_norm": sorted(norms)[len(norms) // 2] if norms else 0,
        "dead_layers": dead_layers[:10],
        "tiny_grad_layers": tiny_grad[:5],
        "huge_grad_layers": huge_grad[:5],
        "issues": issues,
        # Per-layer detail (top 20 by norm)
        "top_layers": sorted(
            [(k, v["norm"]) for k, v in layer_norms.items() if v["norm"] > 0],
            key=lambda x: x[1],
            reverse=True,
        )[:20],
        # Every tensor of each kind, as (name, norm)
        "nan_tensors": [(k, v["norm"]) for k, v in layer_norms.items() if v.get("has_nan")],
        "inf_tensors": [(k, v["norm"]) for k, v in layer_norms.items() if v.get("has_inf")],
        "zero_tensors": [(k, 0.0) for k in dead_layers],
        "vanishing_tensors": [(k, layer_norms[k]["norm"]) for k in tiny_grad],
        "exploding_tensors": [(k, layer_norms[k]["norm"]) for k in huge_grad],
        "layer_norms": _norms_by_layer(layer_norms),
        "depth_extremes": depth_extremes,
        "batch_rows": len(samples),
        "batch_tokens": int(batch["attention_mask"].sum()),
        "trained_tokens": int((batch["labels"][:, 1:] != -100).sum()),  # nothing predicts the first token
        "clip_norm": _clip_norm(config),
    }


def _empty_result() -> dict:
    return {  # every key of a result
        "issues": ["CRITICAL: No samples processed from dataset."],
        "loss": float("nan"),
        "total_grad_norm": 0.0,
        "total_params": 0,
        "params_with_grad": 0,
        "zero_grad_params": 0,
        "num_layers": 0,
        "min_norm": 0,
        "max_norm": 0,
        "median_norm": 0,
        "dead_layers": [],
        "tiny_grad_layers": [],
        "huge_grad_layers": [],
        "top_layers": [],
        "nan_tensors": [],
        "inf_tensors": [],
        "zero_tensors": [],
        "vanishing_tensors": [],
        "exploding_tensors": [],
        "layer_norms": {},
        "depth_extremes": None,
        "batch_rows": 0,
        "batch_tokens": 0,
        "trained_tokens": 0,
        "clip_norm": 0.0,
    }


def _norms_by_layer(tensors: dict[str, dict]) -> dict[str, list[tuple[int, float]]]:
    """Per stack of layers ("model.layers", "model.visual.blocks"): the gradient norm of each layer, in order."""
    squares: dict[str, dict[int, float]] = {}
    for name, info in tensors.items():
        if match := STACK.match(name):
            layers = squares.setdefault(match[1], {})
            layers[int(match[2])] = layers.get(int(match[2]), 0.0) + info["norm"] ** 2
    return {stack: [(i, layers[i] ** 0.5) for i in sorted(layers)] for stack, layers in squares.items()}


def _clip_norm(config: Config) -> float:
    """The global norm the trainer clips to; 0: it does not clip globally."""
    replaced = config.train.adagc or config.memory.gradient_release
    return 0.0 if replaced else config.train.max_grad_norm


def _not_applied(config: Config) -> list[str]:
    """What the config asks for and this check leaves out."""
    options = {
        "train.freeze_embeddings": config.train.freeze_embeddings,
        "train.freeze_non_attention": config.train.freeze_non_attention,
        "plugins.custom": config.plugins.custom,
        "the DPO loss": config.dpo.enabled,
        "images": config.multimodal.enabled,
    }
    return [name for name, used in options.items() if used]


def _tensors(n: int) -> str:
    return f"{n:,} tensor" + ("" if n == 1 else "s")


def _print_depth(console: Console, stacks: dict[str, list[tuple[int, float]]]) -> None:
    """The norm of each layer; in a deep stack, the lowest and the highest of each range of layers."""
    for stack, layers in stacks.items():
        terminal.heading(console, f"Gradient norm by depth, {stack.removeprefix('model.')}")
        bar, scale = _log_bars([norm for _, norm in layers])
        if len(layers) <= MAX_DEPTH_ROWS:
            rows = [(str(i), f"{norm:.2e}", bar(norm)) for i, norm in layers]
            terminal.table(console, [("layer", "left"), ("norm", "right"), ("", "left")], rows)
            terminal.note(console, scale)
            continue
        size = math.ceil(len(layers) / MAX_DEPTH_ROWS)
        rows = []
        for start in range(0, len(layers), size):
            part = layers[start : start + size]
            norms = sorted(norm for _, norm in part if not math.isnan(norm)) or [math.nan]
            highest = math.nan if any(math.isnan(norm) for _, norm in part) else norms[-1]
            first, last = part[0][0], part[-1][0]
            rows.append(
                (str(first) if first == last else f"{first}-{last}", f"{norms[0]:.2e}", f"{highest:.2e}", bar(highest))
            )
        terminal.table(console, [("layers", "left"), ("lowest", "right"), ("highest", "right"), ("", "left")], rows)
        terminal.note(console, f"{scale}, of the highest")


def _log_bars(norms: list[float]) -> tuple[Callable[[float], Text], str]:
    """Bars on a log scale, on which a gradient that vanishes or explodes with the depth is a slope, and that scale."""
    logs = [math.log10(norm) for norm in norms if 0 < norm < math.inf]
    low, high = math.floor(min(logs, default=0)), math.ceil(max(logs, default=0))
    span = max(high - low, 1)

    def bar(norm: float) -> Text:
        return terminal.meter((math.log10(norm) - low) / span) if 0 < norm < math.inf else Text("")

    return bar, f"bars: log scale, 1e{low:+03d} to 1e{low + span:+03d}"


def _printed_issue(issue: str, result: dict) -> str:
    """An issue for the reader: what the messages call layers are tensors, and the depth warning names its two ends."""
    if issue.startswith("OK") and (zero := len(result["zero_tensors"])):
        verb = "has" if zero == 1 else "have"
        return f"{issue} {zero:,} of {_tensors(result['num_layers'])} {verb} a zero gradient (a warning above 30%)."
    if "ratio across layers" in issue:
        (low_name, low), (high_name, high) = result["depth_extremes"]
        ratio = f"{high / low:,.0f}x" if low else "unbounded, one is zero"
        return (
            f"WARNING: Gradient norm ratio across the layers' q_proj is {ratio} ({low_name} {low:.2e}, "
            f"{high_name} {high:.2e}): possible vanishing/exploding gradient flow."
        )
    if match := re.match(r"WARNING: (\d+) layers have ", issue):
        n = int(match[1])
        return f"WARNING: {_tensors(n)} {'has' if n == 1 else 'have'} {issue[match.end() :]}"
    return issue


def print_report(result: dict, console: Console | None = None, verdict=terminal.result):
    console = console or terminal.make_console()
    if result["num_layers"]:
        _print_numbers(result, console)
    verdict(console, [_printed_issue(issue, result) for issue in result["issues"]])


def _print_numbers(result: dict, console: Console) -> None:
    zero, count = len(result["zero_tensors"]), _tensors(result["num_layers"])
    # total_grad_norm and the norms below leave NaN tensors out
    total = "nan" if result["nan_tensors"] else f"{result['total_grad_norm']:.4f}"
    clip = f", before clipping (train.max_grad_norm {result['clip_norm']:g})" if result["clip_norm"] else ""
    left_out = " and ".join(w for w, some in (("zero", zero), ("NaN", result["nan_tensors"])) if some)
    norms = f"min {result['min_norm']:.2e}, median {result['median_norm']:.2e}, max {result['max_norm']:.2e}"
    trained = f"{result['trained_tokens']:,} trained"
    if not result["trained_tokens"]:
        trained += ": the loss has no target"
    terminal.facts(
        console,
        [
            ("Batch", f"{result['batch_rows']} rows, {result['batch_tokens']:,} tokens, {trained}"),
            ("Loss", f"{result['loss']:.4f}"),
            ("Gradient norm", f"{total} in total{clip}"),
            ("Parameters", f"{result['total_params']:,} in total, {result['params_with_grad']:,} with a gradient"),
            ("Zero gradient", f"{result['zero_grad_params']:,} parameters, {zero:,} of {count}"),
            ("Tensor norms", norms + (f" ({left_out} left out)" if left_out else "")),
        ],
    )
    for text, tensors in (
        ("NaN in the gradient", result["nan_tensors"]),
        ("Inf in the gradient", result["inf_tensors"]),
        ("Zero: no gradient, or all zeros", result["zero_tensors"]),
        ("Vanishing: norm below 1e-7", result["vanishing_tensors"]),
        ("Exploding: norm above 100", result["exploding_tensors"]),
    ):
        if tensors:
            shown = tensors[:5]
            more = f", {len(shown)} shown" if len(tensors) > len(shown) else ""
            terminal.heading(console, f"{text} ({_tensors(len(tensors))}{more})")
            for name, norm in shown:
                terminal.paragraph(console, f"{norm:.2e}  {name}" if norm > 0 else name, indent=4)
    _print_depth(console, result["layer_norms"])
    if result["top_layers"]:
        top = result["top_layers"][:10]
        terminal.heading(console, f"Largest gradient norms ({len(top)} of {count})")
        rows = [(f"{norm:.2e}", name.removeprefix("model.")) for name, norm in top]
        terminal.table(console, [("norm", "right"), ("tensor", "left")], rows)


def main(argv: list[str] | None = None):
    parser = _args.config_parser("gradients", __doc__.split("\n")[0])
    _, config = _args.config_command(parser, argv)
    console = terminal.make_console()
    terminal.title(console, "pgs gradients", config.model.name_or_path)
    facts = [*terminal.log_facts(console), ("Data", _args.data_name(config))]
    if missing := _not_applied(config):
        facts.append(("Not applied", f"{', '.join(missing)} (here: the model's own loss, every parameter trained)"))
    terminal.facts(console, facts)
    console.print()
    result = check_gradients(config, console)
    if result["num_layers"] and not terminal.is_live(console):
        console.print()
    print_report(result, console)
    sys.exit(0 if all("OK" in i for i in result["issues"]) else 1)


if __name__ == "__main__":
    main()

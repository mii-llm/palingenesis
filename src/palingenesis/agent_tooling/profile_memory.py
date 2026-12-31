#!/usr/bin/env python3
"""GPU memory for a training config: exact where it can be, measured when asked.

Usage:
    pgs profile --config configs/qwen35_4b/a100_80gb.yaml --gpu 80
    pgs profile --config configs/qwen35_4b/a100_80gb.yaml --measure     # real step on this GPU

Static estimate (no GPU needed):
    - parameters: EXACT, by building the architecture on the meta device (GQA,
      linear attention, MoE experts, tied embeddings and freezing all counted)
    - optimizer states, gradients: exact per the optimizer's state layout and the
      weight dtype (torch AdamW keeps two states in the weight dtype, no master copy)
    - logits: the trainer's per-batch chunk size
    - activations: a ROUGH analytic estimate (architecture-dependent; use --measure)

--measure runs the real trainer (palingenesis.train.train) for two optimizer
steps on worst-case rows (every row rendered to max_seq_length), with the
configured batch size, gradient accumulation and evaluation (run once), and
reports torch's peak allocated memory: exactly what training allocates for the
largest possible batch. Single process, so FSDP sharding is not modelled.

--world_size N (or WORLD_SIZE) adds the memory of ONE rank of an N-process run with the config's
parallel.tp_degree / pp_degree / cp_degree: layer weights, gradients and optimizer states split over
tensor x pipeline ranks and sharded by FSDP2 over the data (x context) ranks; the embeddings and head
sharded over data x tensor ranks (palingenesis.tensor_parallel); activations divided by tp (sequence
parallelism) and held for the micro-batches a pipeline stage keeps in flight (1F1B: up to pp of them,
GPipe: all); one layer's gathered weights for FSDP's all-gather. Rough, like the activations above.
"""

import contextlib
import shlex
import sys
import time
import traceback

import torch
from rich.console import Console
from rich.text import Text

from palingenesis import terminal
from palingenesis.agent_tooling import _args
from palingenesis.config import Config

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
# GiB throughout, like the measured peak: GPUs are sold by GiB ("80 GB" A100 = 80 GiB).
GB = 2**30
# What `pgs fit` lets a measured peak take by default: allocator fragmentation and everything else on the GPU need the rest
SAFE_SHARE = 0.92


def _model_config(config: Config):
    from transformers import AutoConfig

    try:
        return AutoConfig.from_pretrained(config.model.name_or_path, trust_remote_code=config.model.trust_remote_code)
    except Exception as exc:  # no silent defaults: an estimate for the wrong model is worse than none
        raise SystemExit(
            f"Cannot load the model config for {config.model.name_or_path!r} ({type(exc).__name__}: {exc}). "
            "Point model.name_or_path at a local model directory or make the Hub reachable."
        )


def _meta_model(config: Config, model_config):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    # multimodal: the whole architecture (vision tower and projector count, frozen or trained)
    auto = AutoModelForImageTextToText if config.multimodal.enabled else AutoModelForCausalLM
    with torch.device("meta"):
        model = auto.from_config(model_config, trust_remote_code=config.model.trust_remote_code)
    if config.multimodal.enabled:
        from palingenesis.multimodal import set_vision_trainable

        set_vision_trainable(model, config.multimodal.train_vision_tower, config.multimodal.train_projector)
    if config.train.freeze_non_attention:
        from palingenesis.train import _freeze_non_attention_layers

        _freeze_non_attention_layers(model)
    if config.train.freeze_embeddings:
        from palingenesis.train import _freeze_embeddings

        _freeze_embeddings(model)
    if config.plugins.custom:
        try:
            from palingenesis.hooks import PluginContext, load_plugins

            ctx = PluginContext(config=config, device="meta", rank=0, world_size=1)
            for plugin in load_plugins(config.plugins.custom):
                if getattr(plugin, "name", "") == "lora":
                    plugin.transform_model(model, ctx)
        except Exception:
            pass
    return model


def _optimizer_bytes(model, name: str, param_bytes: int, bf16_rounding: str = "stochastic") -> float:
    """Optimizer state bytes for the trainable parameters, per optimizer layout."""
    total = 0.0
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        n = p.numel()
        if name == "muon":  # Muon momentum on matrices, AdamW on the rest
            is_matrix = p.ndim >= 2 and "embed" not in pname.lower()
            total += (1 if is_matrix else 2) * n * param_bytes
        elif name in ("adamw8bit", "paged_adamw8bit"):
            total += 2 * n  # two 8-bit states (block stats negligible)
        elif name == "lion8bit":
            total += n  # one 8-bit momentum
        elif name == "adamw_bf16" and param_bytes == 2 and bf16_rounding == "kahan":
            total += 3 * n * param_bytes  # bf16 moments + the bf16 compensation buffer
        else:  # torch AdamW: exp_avg + exp_avg_sq, weight dtype
            total += 2 * n * param_bytes
    return total


def _text_dims(model_config):
    text = model_config.get_text_config() if hasattr(model_config, "get_text_config") else model_config
    hidden = text.hidden_size
    layers = text.num_hidden_layers
    heads = getattr(text, "num_attention_heads", 1)
    kv_heads = getattr(text, "num_key_value_heads", None) or heads
    head_dim = getattr(text, "head_dim", None) or hidden // max(heads, 1)
    types = getattr(text, "layer_types", None) or ["full_attention"] * layers
    full_layers = sum(1 for t in types if t in ("full_attention", "attention", "hybrid"))
    return hidden, layers, text.vocab_size, kv_heads, head_dim, full_layers


def _vision_memory(config: Config, model_config, model, rows: int, seq: int, act_bytes: int) -> tuple[float, int]:
    """(GiB, parameters) of the vision side of a micro-batch, at worst: every token of every row an
    image token. The language model's share of those tokens is in the activations already (image
    tokens count against data.max_seq_length); this is the tower's own: the pixel patches (fp32,
    merge^2 patches per token) and its activations, kept for the backward only when the tower trains
    (a frozen tower holds one block's worth at a time; a trained projector alone keeps its input)."""
    from palingenesis.multimodal import vision_parameters

    vision = getattr(model_config, "vision_config", None)
    if not config.multimodal.enabled or vision is None:
        return 0.0, 0
    tower, projector = vision_parameters(model)
    merge = int(getattr(vision, "spatial_merge_size", 2))
    patches = rows * seq * merge**2
    patch_values = (
        int(getattr(vision, "in_channels", 3))
        * int(getattr(vision, "temporal_patch_size", 1))
        * int(getattr(vision, "patch_size", 14)) ** 2
    )
    per_block = patches * int(vision.hidden_size) * act_bytes * 10  # as for the language model's layers
    blocks = int(getattr(vision, "depth", None) or getattr(vision, "num_hidden_layers", 1))
    kept = blocks if config.multimodal.train_vision_tower else 1
    total = patches * patch_values * 4 + kept * per_block
    return total / GB, sum(p.numel() for p in tower.values()) + sum(p.numel() for p in projector.values())


def _distill_memory(config: Config, rows: int, seq: int, act_bytes: int) -> tuple[float, float]:
    """Off-policy distillation: (online teachers' weights, per-micro-batch teacher buffers) in GiB.

    Teachers: exact parameter counts from their configs (meta device) in their dtype, divided by the
    data-parallel ranks under placement shard (the world size from WORLD_SIZE, else 1). Buffers: an online
    teacher's final hidden states at every position plus one slice of its fp32 logits; a cached teacher's
    top-k ids and log-probs per position."""
    import os

    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    from palingenesis.distill.chunked import SLICE_ELEMENTS
    from palingenesis.distill.config import parse_teachers

    if not config.distill.enabled:
        return 0.0, 0.0
    world = int(os.environ.get("WORLD_SIZE", "1"))
    weights = buffers = 0.0
    for spec in parse_teachers(config.distill.teachers):
        if spec.cache:
            buffers += rows * seq * (spec.top_k * (4 + 2) + 5)
            continue
        cfg = AutoConfig.from_pretrained(spec.model, trust_remote_code=config.model.trust_remote_code)
        auto = AutoModelForImageTextToText if config.multimodal.enabled else AutoModelForCausalLM
        with torch.device("meta"):
            teacher = auto.from_config(cfg, trust_remote_code=config.model.trust_remote_code)
        n = sum(p.numel() for p in teacher.parameters())
        shards = world if spec.placement == "shard" or (spec.placement == "auto" and world > 1) else 1
        weights += n * (torch.finfo(_DTYPES[spec.dtype]).bits // 8) / shards
        buffers += rows * seq * _text_dims(cfg)[0] * act_bytes + SLICE_ELEMENTS * 4
    return weights / GB, buffers / GB


def _offloaded_per_layer(config: Config, ckpt: str, per_layer: float, layer_input: float) -> float:
    """Bytes activation offload moves to host memory per layer (rough, like the activations themselves)."""
    if ckpt == "none":
        return per_layer
    if ckpt == "full" or config.memory.activation_offload_boundaries_only:
        return layer_input
    from palingenesis.kernels import sac_routes_saved_tensors_hooks

    # selective: the layer input, plus what the policy keeps when this torch routes it through the offload hooks
    return per_layer * 0.4 if sac_routes_saved_tensors_hooks() else layer_input


def estimate_memory(config: Config, gpu_memory_gb: float = 80.0, world_size: int | None = None) -> dict:
    from palingenesis.train import _dynamic_num_chunks

    model_config = _model_config(config)
    model = _meta_model(config, model_config)
    param_bytes = torch.finfo(_DTYPES[config.model.torch_dtype]).bits // 8
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    hidden, layers, vocab, kv_heads, head_dim, full_layers = _text_dims(model_config)

    params_gb = params * param_bytes / GB
    optimizer_gb = _optimizer_bytes(model, config.train.optimizer, param_bytes, config.train.bf16_rounding) / GB
    if config.train.hyperball:
        optimizer_gb += min(1.0, trainable * 4 / GB)  # one snapshot bucket (<= 1 GiB)
    grads_gb = trainable * param_bytes / GB
    if config.memory.gradient_release and config.train.gradient_accumulation_steps <= 1:
        grads_gb = 0.0
    if config.dpo.enabled:
        from palingenesis.dpo import REFERENCE_FREE_LOSSES

        has_lora = any(
            (isinstance(e, str) and "lora" in e.lower())
            or (isinstance(e, dict) and "lora" in str(e.get("class", "")).lower())
            for e in (config.plugins.custom or ())
        )
        needs_ref = (config.dpo.loss_type not in REFERENCE_FREE_LOSSES) and not (
            has_lora and not config.dpo.reference_model
        )
        reference_gb = params_gb if needs_ref else 0.0
    else:
        reference_gb = 0.0

    # Sequences per micro-batch, and tokens whose activations are alive at once.
    rows = config.train.per_device_batch_size * (2 if config.dpo.enabled else 1)
    seq = config.data.max_seq_length
    live_tokens = rows * (min(config.memory.seco_chunk_size, seq) if config.memory.seco else seq)
    act_bytes = 2 if config.train.bf16 else param_bytes
    per_layer = live_tokens * hidden * act_bytes * 10  # rough: ~10 hidden-sized tensors kept per layer
    ckpt = config.train.gradient_checkpointing
    if ckpt == "none":
        activations_gb = layers * per_layer / GB
    elif ckpt == "selective":
        activations_gb = layers * per_layer * 0.4 / GB
    else:  # full: layer inputs kept + one layer recomputed
        activations_gb = (layers * live_tokens * hidden * act_bytes + per_layer) / GB
    offload_host_gb = 0.0
    from palingenesis.accelerator import is_unified_memory
    from palingenesis.activation_offload import resolve_activation_offload

    offload_active = resolve_activation_offload(
        config.memory.activation_offload,
        max_seq_length=seq,
        unified_memory=is_unified_memory(),
        is_cuda=True,
    )
    if offload_active:
        # palingenesis.activation_offload: what a layer saves leaves the GPU, except in the last layer, the layers
        # whose copies are in flight (forward) or prefetched (backward), and the one computing
        offloaded = _offloaded_per_layer(config, ckpt, per_layer, live_tokens * hidden * act_bytes)
        m = config.memory
        resident = min(layers, 2 + max(m.activation_offload_in_flight, m.activation_offload_prefetch))
        activations_gb -= (layers - resident) * offloaded / GB
        offload_host_gb = (layers - 1) * offloaded / GB

    ce_tokens = live_tokens if config.memory.seco else rows * seq
    chunks = _dynamic_num_chunks(ce_tokens, vocab)
    logits_gb = 2 * ce_tokens / chunks * vocab * 4 / GB  # fp32 logits + their gradient, one chunk

    teacher_gb, teacher_buffers_gb = _distill_memory(config, rows, seq, act_bytes)
    if config.distill.enabled:
        logits_gb *= 2  # a slice of the student's logits and one of the teacher's (or its top-k support)

    kv_gb = 0.0
    if config.memory.seco:
        # K/V store + its gradient on the GPU (sdpa); only the gradient with offload;
        # the previous path (non-sdpa attention) also keeps a prefix copy.
        copies = 1 if config.memory.seco_kv_offload else (2 if config.model.attn_implementation == "sdpa" else 3)
        kv_gb = copies * rows * seq * full_layers * 2 * kv_heads * head_dim * act_bytes / GB

    vision_gb, vision_params = _vision_memory(config, model_config, model, rows, seq, act_bytes)

    exact_gb = params_gb + optimizer_gb + grads_gb + reference_gb + teacher_gb
    total_gb = (exact_gb + activations_gb + logits_gb + kv_gb + teacher_buffers_gb + vision_gb) * 1.10
    per_rank = _per_rank(
        config,
        model,
        world_size,
        weights_gb=params_gb + optimizer_gb + grads_gb,
        activations_gb=activations_gb,
        logits_gb=logits_gb,
        layers=layers,
    )
    if per_rank is not None:
        per_rank["gpu_memory_gb"] = gpu_memory_gb
        # a world size the config's degrees do not divide has no per-rank estimate: reported, and not a fit
        per_rank["fits"] = "error" not in per_rank and per_rank["total_gb"] <= gpu_memory_gb
    return {
        "per_rank": per_rank,
        "model": config.model.name_or_path,
        "total_params_B": params / 1e9,
        "trainable_ratio": trainable / max(params, 1),
        "weight_dtype": config.model.torch_dtype,
        "params_memory_gb": params_gb,
        "optimizer_memory_gb": optimizer_gb,
        "optimizer_label": config.train.optimizer + (" + hyperball" if config.train.hyperball else ""),
        "grad_memory_gb": grads_gb,
        "reference_memory_gb": reference_gb,
        "teacher_memory_gb": teacher_gb,
        "teacher_buffers_gb": teacher_buffers_gb,
        "vision_memory_gb": vision_gb,
        "vision_params_B": vision_params / 1e9,
        "activation_memory_gb": activations_gb,
        "activation_offload_host_gb": offload_host_gb,
        "ce_peak_gb": logits_gb,
        "kv_memory_gb": kv_gb,
        "total_estimated_gb": total_gb,
        "gpu_memory_gb": gpu_memory_gb,
        "fits": total_gb <= gpu_memory_gb,
        "headroom_gb": gpu_memory_gb - total_gb,
        "ac_mode": ckpt,
        "seq_len": seq,
        "batch_size": config.train.per_device_batch_size,
        "rows": rows,
        "gradient_release": config.memory.gradient_release,
        "hidden_size": hidden,
        "num_layers": layers,
        "vocab_size": vocab,
    }


def _per_rank(config: Config, model, world_size, *, weights_gb, activations_gb, logits_gb, layers) -> dict | None:
    """One rank's share of an N-process run (see the module docstring); None for a single process without
    tensor / pipeline parallelism."""
    import os

    from palingenesis.parallel_dims import PP_SCHEDULES, ParallelDims, stages_per_rank

    p = config.parallel
    world = world_size or int(os.environ.get("WORLD_SIZE", "0")) or p.tp_degree * p.pp_degree * max(p.cp_degree, 1)
    if world <= 1:
        return None
    cp = (p.cp_degree or min(world // (p.tp_degree * p.pp_degree), 8)) if p.context_parallel else 1
    dims = ParallelDims(world, tp=p.tp_degree, pp=p.pp_degree, cp=cp)
    if dims.errors():
        return {"error": dims.errors()[0]}
    total = sum(q.numel() for q in model.parameters())
    root = sum(
        q.numel()
        for n, q in model.named_parameters()
        if "embed_tokens" in n or n.startswith("lm_head") or n == "model.norm.weight"
    )
    layer_share = (total - root) / max(total, 1)
    # layers split over tensor x pipeline ranks, then FSDP over data x context; the root over data x context x tensor
    layer_weights = weights_gb * layer_share / (dims.tp * dims.pp * dims.dp * dims.cp)
    root_weights = weights_gb * (1 - layer_share) / (dims.dp * dims.cp * dims.tp)
    gather = (
        weights_gb * layer_share / 4 / max(layers, 1) / dims.tp * 2
    )  # one layer's bf16 weights, gathered (x2: prefetch)
    rows = config.train.per_device_batch_size
    microbatches = p.pp_microbatches or rows
    in_flight = 1.0
    if dims.pp > 1:
        per = stages_per_rank(p.pp_schedule, p.pp_stages_per_rank)
        held = (
            microbatches
            if PP_SCHEDULES[p.pp_schedule][0] in ("GPipe", "LoopedBFS")
            else min(microbatches, dims.pp * per)
        )
        in_flight = held / microbatches  # activations of `held` micro-batches of rows / microbatches rows each
    acts = activations_gb / (dims.tp * dims.cp * dims.pp) * in_flight
    logits = logits_gb / (dims.tp * dims.cp) / (microbatches if dims.pp > 1 else 1)
    total_gb = (layer_weights + root_weights + gather + acts + logits) * 1.10
    return {
        "dims": dims.describe(),
        "weights_optimizer_grads_gb": layer_weights + root_weights,
        "fsdp_gather_gb": gather,
        "activations_gb": acts,
        "logits_gb": logits,
        "total_gb": total_gb,
    }


def _worst_case_rows(config: Config, tokenizer, count: int) -> list[dict]:
    """Rows that render to (just under) max_seq_length tokens: the largest batch
    the trainer can see. Random vocabulary text; preference rows under DPO."""
    import random

    rng = random.Random(0)
    target = config.data.max_seq_length

    def fill(prefix_messages, budget):
        n = max(1, budget)
        for _ in range(32):
            text = tokenizer.decode([rng.randrange(tokenizer.vocab_size) for _ in range(n)])
            messages = prefix_messages + [{"role": "assistant", "content": text}]
            length = len(tokenizer(tokenizer.apply_chat_template(messages, tokenize=False))["input_ids"])
            if length <= target or n <= 1:
                return messages[-1]
            n = max(1, n - (length - target + 8))
        return messages[-1]

    prompt = [{"role": "user", "content": "go"}]
    rows = []
    for _ in range(count):
        if config.dpo.enabled:
            rows.append(
                {"prompt": prompt, "chosen": [fill(prompt, target - 32)], "rejected": [fill(prompt, target - 32)]}
            )
        else:
            rows.append({"messages": prompt + [fill(prompt, target - 32)]})
    return rows


def measure_memory(config: Config, steps: int = 2, console: Console | None = None) -> dict:
    """Peak GPU memory of the real trainer (palingenesis.train.train) running
    `steps` optimizer steps on worst-case rows: same code path as training, so
    everything the trainer allocates is counted. Single process (no FSDP). `console`: where to say what runs."""
    if not torch.cuda.is_available():
        raise SystemExit("--measure needs a GPU")
    import copy
    import json
    import tempfile

    from palingenesis.agent_tooling._pipeline import load_tokenizer
    from palingenesis.train import train

    count = steps * config.train.gradient_accumulation_steps * config.train.per_device_batch_size
    what = f"build {count} {'pairs' if config.dpo.enabled else 'rows'} of {config.data.max_seq_length:,} tokens"
    with terminal.activity(console, "", what) if console else contextlib.nullcontext():
        rows = _worst_case_rows(config, load_tokenizer(config), count)
    with tempfile.TemporaryDirectory() as tmp:
        cfg = copy.deepcopy(config)
        data_file = f"{tmp}/worst_case.jsonl"
        with open(data_file, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        cfg.data.dataset, cfg.data.dataset_split, cfg.data.streaming = data_file, "train", False
        cfg.data.sources, cfg.data.pretrain_replay_dataset, cfg.data.pretokenize = [], "", False
        cfg.logging.source_loss_every = 0  # worst-case rows are one synthetic file, not data.sources
        cfg.data.eval_every = steps  # the configured evaluation runs once, at the last step
        cfg.data.messages_field = "messages"
        cfg.data.num_workers = 0  # workers would split the few rows below one batch each
        cfg.preprocess.enabled = False
        cfg.distill.missing = "skip"  # a teacher cache holds the real rows, not these (online teachers still run)
        cfg.train.max_steps = steps
        cfg.train.logging_steps = 1  # the throughput is measured at logged steps
        cfg.train.save_steps, cfg.train.save_final, cfg.train.resume_from = 0, False, None
        cfg.train.output_dir = f"{tmp}/out"
        cfg.logging.use_wandb = cfg.logging.use_trackio = False
        # the health monitor's periodic memory report resets torch's peak counter
        cfg.logging.health_tier2_every = cfg.logging.health_tier3_every = 10**9
        torch.cuda.reset_peak_memory_stats()
        if console:
            terminal.timed(console, f"running: the real trainer, {steps} optimizer steps (its log follows)")
        result = train(cfg)
    from palingenesis.accelerator import memory_budget_bytes

    # GiB: GPUs are sold by GiB ("80 GB" A100 = 80 GiB), so the numbers match the card
    # (on unified-memory GPUs like DGX Spark, use available RAM rather than raw total RAM).
    return {
        "measured_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
        # of the last optimizer step: the first ones carry compilation and allocator warm-up
        "tokens_per_sec": result.metrics.get("train/tokens_per_sec"),
        "gpu_total_gb": memory_budget_bytes(0) / 2**30,
        "rows": config.train.per_device_batch_size * (2 if config.dpo.enabled else 1),
        "micro_batches": config.train.gradient_accumulation_steps,
        "evaluated": bool(config.data.eval_sources or config.data.eval_dataset),
        "seq_len": config.data.max_seq_length,
    }


def _gib(value: float) -> str:
    return f"{value:.1f}"


def _table(console: Console, parts: list[tuple[str, float, str, str]], total: float, have: float, style: str) -> None:
    """The parts (name, GiB, basis, note) with their shares of `total`, which has the 10% overhead in it; have: the GiB
    of the GPU."""
    parts = [*parts, ("overhead", total - total / 1.10, "", "10% of the parts")]
    rows = [
        (name, _gib(gb), f"{gb / total:.0%}", terminal.meter(gb / total), basis, note)
        for name, gb, basis, note in parts
    ]
    against = f"of {have:.0f} GiB on the GPU: {total / have:.0%}"
    rows.append((Text("total", terminal.NAME), Text(_gib(total), style), "", "", "", against))
    columns = [("part", "left"), ("GiB", "right"), ("share", "right"), ("", "left"), ("basis", "left"), ("", "left")]
    terminal.table(console, columns, rows)


def print_report(est: dict, console: Console | None = None, run_facts: list[tuple[str, str]] | None = None):
    """Where the memory goes, one part per row, and whether the total fits. `run_facts`: the first lines."""
    console = console or terminal.make_console()
    batch, sequences = est["batch_size"], est.get("rows", est["batch_size"])
    pairs = f"{batch} pairs = " if sequences != batch else ""
    terminal.facts(
        console,
        [
            *(run_facts or []),
            (
                "Model",
                f"{est['total_params_B']:.2f}B parameters, {est['weight_dtype']} weights, "
                f"{est['trainable_ratio']:.0%} trainable",
            ),
            ("Shape", f"hidden {est['hidden_size']:,}, {est['num_layers']} layers, vocabulary {est['vocab_size']:,}"),
            ("Rows", f"{pairs}{sequences} x {est['seq_len']:,} tokens per micro-batch"),
        ],
    )
    vision = (
        f"pixels and activations if every token were an image; its {est.get('vision_params_B', 0) * 1e3:.0f}M "
        "parameters are in the weights"
    )
    released = "memory.gradient_release" if est.get("gradient_release") and not est["grad_memory_gb"] else ""
    parts = [  # (part, GiB, exact or estimate, note); a part of 0 GiB is left out below unless it always counts
        ("weights", est["params_memory_gb"], "exact", ""),
        ("optimizer", est["optimizer_memory_gb"], "exact", est["optimizer_label"]),
        ("gradients", est["grad_memory_gb"], "exact", released),
        ("DPO reference model", est["reference_memory_gb"], "exact", ""),
        ("teachers", est.get("teacher_memory_gb"), "exact", "frozen (distill.teachers)"),
        ("logits", est["ce_peak_gb"], "estimate", "one chunk"),
        ("SeCO K/V cache", est["kv_memory_gb"], "estimate", ""),
        ("teacher targets", est.get("teacher_buffers_gb"), "estimate", "per micro-batch"),
        ("vision tower", est.get("vision_memory_gb"), "rough", vision),
        ("activations", est["activation_memory_gb"], "rough", f"gradient checkpointing: {est['ac_mode']}"),
    ]
    always = ("weights", "optimizer", "gradients", "logits", "activations")
    terminal.heading(console, "Memory on one GPU, before any FSDP sharding")
    style = terminal.GOOD if est["fits"] else terminal.BAD
    _table(
        console, [p for p in parts if p[1] or p[0] in always], est["total_estimated_gb"], est["gpu_memory_gb"], style
    )
    if est.get("activation_offload_host_gb"):
        host = f"Host memory, pinned: {est['activation_offload_host_gb']:.1f} GiB (memory.activation_offload)"
        terminal.paragraph(console, host)
    rank = est.get("per_rank")
    if rank and "error" not in rank:
        terminal.heading(console, f"Memory per rank ({rank['dims']})")
        rank_parts = [
            ("weights, optimizer, gradients", rank["weights_optimizer_grads_gb"], "estimate", ""),
            ("FSDP gathered layer", rank["fsdp_gather_gb"], "estimate", ""),
            ("activations", rank["activations_gb"], "rough", ""),
            ("logits", rank["logits_gb"], "estimate", "one chunk"),
        ]
        style = terminal.GOOD if rank["fits"] else terminal.BAD
        _table(console, rank_parts, rank["total_gb"], rank["gpu_memory_gb"], style)
    verdict = _verdict("One GPU", est["total_estimated_gb"], est["gpu_memory_gb"], est["fits"])
    if not rank:
        terminal.result(console, [verdict])
        return
    # the run is sharded: its ranks decide (and the exit code)
    verdicts = [verdict.replace("CRITICAL: ", "INFO: ")]
    if "error" in rank:
        verdicts.append(f"CRITICAL: No estimate per rank: {rank['error']}")
    else:
        verdicts.append(_verdict("Each rank", rank["total_gb"], rank["gpu_memory_gb"], rank["fits"]))
        apart = ("DPO reference model", "teachers", "SeCO K/V cache", "teacher targets", "vision tower")
        missing = [f"{name} {_gib(gb)} GiB" for name, gb, _, _ in parts if gb and name in apart]
        if missing:
            verdicts.append(f"WARNING: Not in the total per rank (sizes on one GPU): {', '.join(missing)}.")
    terminal.result(console, verdicts)


def _verdict(what: str, need: float, have: float, fits: bool) -> str:
    level, word = ("OK", "should fit") if fits else ("CRITICAL", "likely does not fit")
    return f"{level}: {what} {word}: {need:.1f} GiB of {have:.0f} GiB ({have - need:+.1f} GiB)."


def _gpu_fact(asked: float | None, gpu_gb: float) -> tuple[str, str]:
    """The memory the verdict is about, and where the number comes from."""
    if asked is not None:
        source = "--gpu"
    elif not torch.cuda.is_available():
        source = "assumed: no GPU here, --gpu sets it"
    else:
        from palingenesis.accelerator import is_unified_memory

        source = torch.cuda.get_device_name(0)
        if is_unified_memory():
            source += ", the host memory available now"
    return "GPU", f"{round(gpu_gb, 1):g} GiB ({source})"


def _fit_command(console: Console, config_path: str, gpu_gb: float | None) -> None:
    terminal.next_steps(console, [_fit_step(config_path, gpu_gb)])


def _fit_step(config_path: str, gpu_gb: float | None) -> tuple[str, str]:
    budget = ["--gpu", f"{gpu_gb:g}"] if gpu_gb is not None else []
    return "measure which memory settings fit:", shlex.join(["pgs", "fit", config_path, *budget])


def _next_steps(console: Console, est: dict, config_path: str) -> None:
    """The commands that measure what this report estimates."""
    rank, gpu_gb, steps = est.get("per_rank"), est["gpu_memory_gb"], []
    if not est["fits"] and not rank:
        names = (
            "params_memory_gb",
            "optimizer_memory_gb",
            "grad_memory_gb",
            "reference_memory_gb",
            "teacher_memory_gb",
        )
        fixed = sum(est.get(name) or 0.0 for name in names) * 1.10
        if fixed > gpu_gb:
            text = (
                f"The parts marked exact take {fixed:.1f} GiB with the overhead: gradient checkpointing, shorter "
                "sequences and smaller batches do not lower them."
            )
            terminal.paragraph(console, text)
        steps.append(_fit_step(config_path, gpu_gb))
    where = "in one process, without sharding" if rank else "on this GPU"
    why = f"activations are approximate; two real optimizer steps give the exact peak {where}:"
    steps.append((why, shlex.join(["pgs", "profile", config_path, "--measure"])))
    terminal.next_steps(console, steps)


def _measured_verdicts(peak: float, this_gpu: float, asked: float | None) -> list[str]:
    """Whether the measured peak fits this GPU (the exit code) and the size asked for with --gpu."""
    fits = peak < this_gpu
    found = [_verdict("The real trainer", peak, this_gpu, fits)]
    found[0] = found[0].replace("should fit", "fits").replace("likely does not", "does not")
    if asked is not None and round(asked) != round(this_gpu):
        level, word = ("OK", "fits") if peak < asked else ("WARNING", "does not fit")
        found.append(f"{level}: It {word} the --gpu size: {peak:.1f} GiB of {asked:g} GiB ({asked - peak:+.1f} GiB).")
    limit = this_gpu if asked is None else asked
    if SAFE_SHARE * limit < peak < limit:
        found.append(
            f"WARNING: The peak is {peak / limit:.0%} of {limit:.0f} GiB. `pgs fit` allows {SAFE_SHARE:.0%} by default: "
            "allocator fragmentation and everything else on the GPU take the rest."
        )
    return found


def _measure(console: Console, config: Config, est: dict, config_path: str, asked: float | None) -> int:
    """Run the real trainer and report its peak; returns the exit code."""
    terminal.heading(console, "Measured")
    start = time.perf_counter()
    try:
        m = measure_memory(config, console=console)
    except torch.OutOfMemoryError as e:
        traceback.print_exc()  # where it happened: the forward, the backward or the optimizer step
        took = terminal.duration(time.perf_counter() - start)
        terminal.issues(
            console, [f"CRITICAL: The real trainer ran out of memory after {took}: {' '.join(str(e).split())}"]
        )
        _fit_command(console, config_path, asked)
        return 1
    took = terminal.duration(time.perf_counter() - start)
    run = f"2 optimizer steps x {m['micro_batches']} micro-batches of {m['rows']} x {m['seq_len']:,} tokens"
    run += ", and one evaluation" if m["evaluated"] else ""
    run += ", one process without sharding" if est.get("per_rank") else ""
    facts = [
        ("Run", f"{run}, in {took} with loading"),
        ("Peak", f"{m['measured_peak_gb']:.1f} GiB (estimate: {est['total_estimated_gb']:.1f} GiB)"),
    ]
    if m["tokens_per_sec"]:
        facts.append(("Speed", f"{m['tokens_per_sec']:,.0f} tok/s in the last step"))
    terminal.facts(console, facts)
    terminal.issues(console, _measured_verdicts(m["measured_peak_gb"], m["gpu_total_gb"], asked))
    return 0 if m["measured_peak_gb"] < m["gpu_total_gb"] else 1


def main(argv: list[str] | None = None):
    parser = _args.config_parser("profile", __doc__.split("\n")[0])
    parser.add_argument(
        "--gpu_memory_gb",
        "--gpu",
        type=float,
        default=None,
        dest="gpu_memory_gb",
        help="GPU memory in GiB (default: this GPU's budget when available, else 80)",
    )
    parser.add_argument("--measure", action="store_true", help="run two real optimizer steps and report the peak")
    parser.add_argument(
        "--world_size",
        type=int,
        default=None,
        help="processes of the run: adds one rank's share under parallel.tp_degree / pp_degree / FSDP",
    )
    args, config = _args.config_command(parser, argv)

    from palingenesis.accelerator import memory_budget_bytes

    gpu_gb = args.gpu_memory_gb
    if gpu_gb is None:
        gpu_gb = memory_budget_bytes(0) / 2**30 if torch.cuda.is_available() else 80.0

    mode = "estimate, then two real optimizer steps" if args.measure else "estimate, nothing is loaded"
    console = terminal.make_console()
    terminal.title(console, "pgs profile", config.model.name_or_path)
    terminal.facts(console, [*terminal.log_facts(console), _gpu_fact(args.gpu_memory_gb, gpu_gb), ("Mode", mode)])
    console.print()
    with terminal.activity(console, "", "read the model config and count its parameters"):
        est = estimate_memory(config, gpu_gb, world_size=args.world_size)
    if not terminal.is_live(console):
        console.print()
    print_report(est, console)
    if args.measure:
        sys.exit(_measure(console, config, est, args.config, args.gpu_memory_gb))
    _next_steps(console, est, args.config)
    rank = est.get("per_rank")
    fits = False if rank and "error" in rank else (rank["fits"] if rank and "fits" in rank else est["fits"])
    sys.exit(0 if fits else 1)


if __name__ == "__main__":
    main()

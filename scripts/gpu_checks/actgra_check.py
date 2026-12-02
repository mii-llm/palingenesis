"""GPU checks of train.optimizer actgra (palingenesis.actgra); see actgra.sh. One check per process:

    python scripts/gpu_checks/actgra_check.py grads|memory|learn [--model Qwen/Qwen3.5-0.8B]

Prints one JSON object per line: {"check", "status", ...}."""

import argparse
import gc
import json
import math
import statistics
import time

import torch


def emit(check, status, **values):
    print(json.dumps({"check": check, "status": status, **values}), flush=True)


def load(model_id, dtype, checkpointing="none"):
    from transformers import AutoModelForCausalLM

    from palingenesis.kernels import apply_activation_checkpointing

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).cuda()
    model.config.use_cache = False
    if getattr(model.config, "text_config", None) is not None:
        model.config.text_config.use_cache = False
    if checkpointing != "none":
        apply_activation_checkpointing(model, mode=checkpointing)
    model.train()
    return model


def batch(vocab, rows, length, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(100, min(vocab, 50000), (rows, length), generator=g).cuda()


def loss_of(model, ids):
    from palingenesis.logits import final_hidden_states, output_head

    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = final_hidden_states(model, ids, None)[:, :-1]
    head = output_head(model)
    total = 0.0
    for start in range(0, hidden.shape[1], 512):  # the vocabulary's logits in chunks
        part = hidden[:, start : start + 512]
        logits = torch.nn.functional.linear(part.to(head.weight.dtype), head.weight).float()
        total = total + torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), ids[:, 1 + start : 1 + start + part.shape[1]].reshape(-1),
            reduction="sum",
        )
    return total / ids[:, 1:].numel()


def calibrate(opt, model, ids):
    from palingenesis.logits import final_hidden_states

    def forward():
        for row in ids:
            if opt.sketch_done():
                break
            with torch.autocast("cuda", dtype=torch.bfloat16):
                final_hidden_states(model, row[None], None)

    opt.refit(forward)


def check_grads(model_id, dtypes=("float32", "bfloat16")):
    """The hooks' accumulated projected gradient against the dense gradient times the basis, two micro-batches, fp32
    and bf16 weights (bf16 autocast forward either way), three checkpointing modes; every projected layer must
    receive its gradient. The bar is the floor: a second dense model's projected gradient against the first's (the
    Gated DeltaNet backward is not deterministic, so two identical runs differ). PASS: no layer missing and the
    median and the worst relative error at most 1.5x the floor's (+ 1e-3)."""
    from palingenesis.actgra import ActGRA

    for dtype in [getattr(torch, d) for d in dtypes]:
        for mode in ("none", "selective", "full"):
            torch.manual_seed(0)
            model = load(model_id, dtype, mode)
            dense = load(model_id, dtype, mode)
            twin = load(model_id, dtype, mode)
            vocab = model.config.get_text_config().vocab_size
            opt = ActGRA(model, lr=1e-6, rank=128, sketch_tokens=4096)
            calibrate(opt, model, batch(vocab, 4, 1024, seed=9))
            for seed in (1, 2):
                ids = batch(vocab, 2, 1024, seed)
                for m in (model, dense, twin):
                    loss_of(m, ids).backward()

            def named(m):
                return {n.replace("_checkpoint_wrapped_module.", ""): x for n, x in m.named_modules()}

            first, second = named(dense), named(twin)
            missing, errors, floors = [], [], []
            for name, layer in opt.layers.items():
                expected = first[name].weight.grad.float() @ layer.basis.T
                again = second[name].weight.grad.float() @ layer.basis.T
                floors.append(float((again - expected).norm() / expected.norm().clamp_min(1e-30)))
                if layer.gradient is None:
                    missing.append(name)
                    continue
                errors.append(float((layer.gradient - expected).norm() / expected.norm().clamp_min(1e-30)))
            med, worst = statistics.median(errors) if errors else 1.0, max(errors, default=1.0)
            floor_med, floor_worst = statistics.median(floors), max(floors)
            ok = not missing and med <= 1.5 * floor_med + 1e-3 and worst <= 1.5 * floor_worst + 1e-3
            emit(
                f"grads_{str(dtype).split('.')[-1]}_{mode}",
                "PASS" if ok else "FAIL",
                model=model_id,
                layers=len(opt.layers),
                missing=missing[:5],
                median_rel_err=med,
                max_rel_err=worst,
                floor_median=floor_med,
                floor_max=floor_worst,
            )
            del model, dense, twin, opt
            gc.collect()
            torch.cuda.empty_cache()


def check_memory(model_id, rows=4, length=2048, micro=2, steps=5):
    """One RL-sized step (micro x rows x length tokens) with adamw8bit on fp32 masters (the trainer's default
    construction), adamw_bf16 (Kahan) and actgra, the latter also with an 8-bit remainder, with frozen embeddings and
    with both: persistent memory after the step, peak, median step time."""
    from types import SimpleNamespace

    from palingenesis.actgra import ActGRA, state_bytes
    from palingenesis.rl.parallel import MasterWeights
    from palingenesis.rl.trainer import _optimizer

    results = {}
    variants = {"actgra": {}, "actgra_remainder8": {"rounding": "remainder8"},
                "actgra_frozen_embeddings": {"train_embeddings": False},
                "actgra_remainder8_frozen_embeddings": {"rounding": "remainder8", "train_embeddings": False}}  # fmt: skip
    for arm in ("adamw8bit", "adamw_bf16", *variants):
        gc.collect()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.manual_seed(0)
        model = load(model_id, torch.bfloat16)
        numel = sum(p.numel() for p in model.parameters())
        vocab = model.config.get_text_config().vocab_size
        t = SimpleNamespace(optimizer=arm, adam_eps=0.0, learning_rate=1e-6, adam_beta1=0.9, adam_beta2=0.95,
                            weight_decay=0.0, seed=0, bf16_rounding="kahan", cpu_offload=False)  # fmt: skip
        master = None
        if arm in variants:
            opt = ActGRA(model, lr=1e-6, **variants[arm])
            stepped = None
        else:
            master = MasterWeights(model) if arm == "adamw8bit" else None
            stepped = master.parameters() if master else list(model.parameters())
            names = [n for n, p in model.named_parameters() if p.requires_grad]
            opt = _optimizer(stepped, t, "cuda", names)
        torch.cuda.reset_peak_memory_stats()
        times, refit = [], None
        for step in range(steps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if arm in variants and opt.needs_refit:
                r0 = time.perf_counter()
                calibrate(opt, model, batch(vocab, rows, length, 50 + step))
                torch.cuda.synchronize()
                refit = time.perf_counter() - r0
            for m in range(micro):
                loss_of(model, batch(vocab, rows, length, 100 * step + m)).backward()
            if arm in variants:
                opt.clip_grad_norm_(1.0)
            else:
                torch.nn.utils.clip_grad_norm_(stepped, 1.0)
            opt.step()
            if master is not None:
                master.publish()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            if step == 0:
                persistent = torch.cuda.memory_allocated() - base
        peak = torch.cuda.max_memory_allocated() - base
        results[arm] = {
            "persistent_gib": persistent / 2**30,
            "bytes_per_param": persistent / numel,
            "peak_gib": peak / 2**30,
            "step_s": statistics.median(times[2:]),  # after the first steps (the refit, allocator warm-up)
        }
        if arm in variants:
            results[arm].update(refit_s=refit, state_gib=state_bytes(opt) / 2**30, projected=len(opt.layers))
        del model, opt, master, stepped
    ok = results["actgra"]["persistent_gib"] < results["adamw8bit"]["persistent_gib"] and results["actgra"][
        "peak_gib"
    ] < results["adamw8bit"]["peak_gib"]
    emit("memory", "PASS" if ok else "FAIL", model=model_id, tokens=rows * length * micro, **results)


def check_learn(model_id, steps=30, lr=1e-5):
    """30 steps on one fixed batch of real text: actgra's loss falls like adamw_bf16's (a smoke test of the trainer
    path on the real architecture, not a quality measurement)."""
    from types import SimpleNamespace

    from transformers import AutoTokenizer

    from palingenesis.actgra import ActGRA
    from palingenesis.rl.trainer import _optimizer

    tok = AutoTokenizer.from_pretrained(model_id)
    text = (
        "La fotosintesi clorofilliana è il processo con cui le piante, le alghe e alcuni batteri convertono l'energia "
        "luminosa in energia chimica. The process takes carbon dioxide and water and releases oxygen. "
    ) * 40
    ids = torch.tensor([tok(text)["input_ids"][:1024]] * 2).cuda()
    curves = {}
    for arm in ("adamw_bf16", "actgra"):
        torch.manual_seed(0)
        model = load(model_id, torch.bfloat16)
        if arm == "actgra":
            opt = ActGRA(model, lr=lr, refresh=8)
        else:
            t = SimpleNamespace(optimizer=arm, adam_eps=0.0, learning_rate=lr, adam_beta1=0.9, adam_beta2=0.95,
                                weight_decay=0.0, seed=0, bf16_rounding="kahan", cpu_offload=False)  # fmt: skip
            opt = _optimizer(list(model.parameters()), t, "cuda", [n for n, _ in model.named_parameters()])
        losses = []
        for _ in range(steps):
            if arm == "actgra" and opt.needs_refit:
                calibrate(opt, model, ids)
            loss = loss_of(model, ids)
            loss.backward()
            if arm == "actgra":
                opt.clip_grad_norm_(1.0)
            else:
                torch.nn.utils.clip_grad_norm_(list(model.parameters()), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
        curves[arm] = losses
        del model, opt
        gc.collect()
        torch.cuda.empty_cache()
    a, b = curves["actgra"], curves["adamw_bf16"]
    ok = all(math.isfinite(x) for x in a) and a[-1] < 0.8 * a[0]
    emit("learn", "PASS" if ok else "FAIL", model=model_id, actgra=[round(x, 4) for x in a[::5] + [a[-1]]],
         adamw_bf16=[round(x, 4) for x in b[::5] + [b[-1]]])  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=("grads", "memory", "learn"))
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--dtypes", default="float32,bfloat16", help="grads: weight dtypes (three models are loaded)")
    a = ap.parse_args()
    if a.check == "grads":
        check_grads(a.model, tuple(a.dtypes.split(",")))
    else:
        {"memory": check_memory, "learn": check_learn}[a.check](a.model)

"""Comprehensive CPU Gloo tests for Context Parallelism modes, optimizations, and multi-node meshes:

  1. AllGather CP optimizations:
     - Full-AC recompute K/V reuse (-33% K/V AllGathers, exact parity)
     - `reduce_dtype` (float32 vs bfloat16) & fused staging reduction
     - Sliding-Window Halo Gather (P2P halo when window-1 <= chunk, window=1 zero-comm, fallback when window-1 > chunk)
     - Gated DeltaNet fast paths (`initial_states` conv1d, 1x width on rank-0 chunk 0, skip final chunk outgoing state)
  2. Zigzag Ring Attention (`cp_rotate_method="ring"`):
     - Direct Q/K/V forward & dQ/dK/dV parity (1-rank vs 2-rank & 4-rank, GQA, mismatched head_dim)
     - Full model parity on Llama, Qwen3 sliding, and Qwen3.5 hybrid Gated DeltaNet
  3. Ulysses All-to-All CP (`cp_rotate_method="ulysses"`):
     - Direct Q/K/V parity (dense, GQA H_kv >= N, extreme GQA H_kv < N, MQA, non-divisor GQA)
     - Packed variable-length sequences (`cu_seqlens` + `shard_packed`) exact parity vs 1-rank
     - Gemma 2 logit soft-capping + sliding window parity
     - Native 1x-width Gated DeltaNet (unpacked and packed `cu_seqlens` + `seq_idx`)
  4. Multi-node topology & meshes:
     - `LOCAL_WORLD_SIZE`-aware default `cp_degree`
     - 3-D `(dp_replicate, dp_shard, cp)` HSDP + CP mesh construction, coordinates, and FSDP2 forward/backward
     - `CP + ExpertParallel` on MoE model (exact parity vs 1-rank)
     - Config & model-support validation for all combinations
"""

import json
import os
import socket
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from palingenesis import context_parallel as C  # noqa: E402
from palingenesis.config import Config, ConfigError, ParallelConfig  # noqa: E402
from palingenesis.distributed import (  # noqa: E402
    _default_cp_cap,
    _resolve_cp_degree,
    apply_fsdp,
    build_mesh,
    cp_mesh,
    data_coordinates,
    dp_mesh,
    fsdp_mesh,
    resolve_parallel_strategy,
    sequence_mesh,
)

IGNORE = -100
VOCAB = 64


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _make_model(kind: str):
    torch.manual_seed(0)
    common = dict(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        attn_implementation="sdpa",
    )
    if kind == "llama":
        from transformers import LlamaConfig, LlamaForCausalLM

        model = LlamaForCausalLM(LlamaConfig(**common))
    elif kind == "llama_8q_2kv":
        from transformers import LlamaConfig, LlamaForCausalLM

        model = LlamaForCausalLM(
            LlamaConfig(**{**common, "hidden_size": 64, "num_attention_heads": 8, "num_key_value_heads": 2})
        )
    elif kind == "qwen3_sliding":
        from transformers import Qwen3Config, Qwen3ForCausalLM

        model = Qwen3ForCausalLM(
            Qwen3Config(
                **common,
                head_dim=8,
                use_sliding_window=True,
                sliding_window=4,
                layer_types=["sliding_attention", "full_attention"],
            )
        )
    elif kind == "qwen3_sliding_large_win":
        from transformers import Qwen3Config, Qwen3ForCausalLM

        model = Qwen3ForCausalLM(
            Qwen3Config(
                **common,
                head_dim=8,
                use_sliding_window=True,
                sliding_window=10,  # window - 1 = 9 > chunk when T=24, N=2 (chunk=6)
                layer_types=["sliding_attention", "full_attention"],
            )
        )
    elif kind == "gemma2_softcap":
        from transformers import Gemma2Config, Gemma2ForCausalLM

        model = Gemma2ForCausalLM(
            Gemma2Config(
                **common,
                head_dim=8,
                sliding_window=5,
                attn_logit_softcapping=30.0,
                final_logit_softcapping=None,
                layer_types=["sliding_attention", "full_attention"],
            )
        )
    elif kind == "qwen3_5":
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

        model = Qwen3_5ForCausalLM(
            Qwen3_5TextConfig(
                **{**common, "num_hidden_layers": 3},
                head_dim=8,
                layer_types=["linear_attention", "full_attention", "linear_attention"],
                linear_num_key_heads=2,
                linear_num_value_heads=4,
                linear_key_head_dim=8,
                linear_value_head_dim=8,
                linear_conv_kernel_dim=4,
            )
        )
        for layer in model.model.layers:
            if hasattr(layer, "linear_attn"):
                with torch.no_grad():
                    layer.linear_attn.A_log.copy_(torch.empty_like(layer.linear_attn.A_log).uniform_(0.01, 0.1).log())
    elif kind == "qwen3_moe":
        from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

        model = Qwen3MoeForCausalLM(
            Qwen3MoeConfig(
                **common,
                head_dim=8,
                num_experts=4,
                num_experts_per_tok=2,
                moe_intermediate_size=32,
                decoder_sparse_step=1,
            )
        )
    else:
        raise ValueError(kind)
    model.config.use_cache = False
    return model


def _batch(seq_len: int):
    torch.manual_seed(7)
    ids = torch.randint(0, VOCAB, (2, seq_len))
    labels = ids.clone()
    labels[:, :3] = IGNORE
    labels[1, seq_len - 5 :] = IGNORE
    return ids, labels


def _loss_sum(model, ids, labels, **fwd_kwargs):
    from palingenesis.logits import final_hidden_states
    from palingenesis.loss import chunked_cross_entropy_loss

    hidden = final_hidden_states(model, input_ids=ids, **fwd_kwargs)
    return chunked_cross_entropy_loss(hidden, labels, model.lm_head, num_chunks=2, global_valid_tokens=1.0)


def _reference_model(kind: str, seq_len: int):
    from palingenesis.loss import shift_labels

    model = _make_model(kind)
    ids, labels = _batch(seq_len)
    loss = _loss_sum(model, ids, shift_labels(labels))
    loss.backward()
    return loss.item(), {n: p.grad.detach().clone() for n, p in model.named_parameters()}


def _max_grad_diff(got_grads: dict[str, list[float]], ref_grads: dict[str, torch.Tensor]) -> float:
    worst = 0.0
    for name, ref in ref_grads.items():
        diff = (torch.tensor(got_grads[name], dtype=ref.dtype).reshape_as(ref) - ref).abs().max().item()
        worst = max(worst, diff)
    return worst


# ══════════════════════════════════════════════════════════════════════════════
# 1. Config, model-support, and LOCAL_WORLD_SIZE-aware default cp_degree
# ══════════════════════════════════════════════════════════════════════════════


def test_config_validation_modes_packing_hsdp_and_ep():
    # Valid rotate methods
    for method in ("allgather", "ring", "ulysses"):
        c = Config()
        c.parallel.context_parallel = True
        c.parallel.cp_rotate_method = method
        c.validate()

    # Packing + CP: refused for allgather & ring, allowed for ulysses
    for method in ("allgather", "ring"):
        c = Config()
        c.data.packing = True
        c.parallel.context_parallel = True
        c.parallel.cp_rotate_method = method
        with pytest.raises(ConfigError, match="packing=true is incompatible with context_parallel=true"):
            c.validate()

    c = Config()
    c.data.packing = True
    c.parallel.context_parallel = True
    c.parallel.cp_rotate_method = "ulysses"
    c.validate()

    # HSDP + CP is allowed; HSDP + EP is refused
    c = Config()
    c.parallel.strategy = "hsdp"
    c.parallel.context_parallel = True
    c.validate()

    c = Config()
    c.parallel.strategy = "hsdp"
    c.parallel.expert_parallel = True
    with pytest.raises(ConfigError, match="strategy=hsdp does not support parallel.expert_parallel"):
        c.validate()

    # CP + EP (under FSDP / auto) is unlocked
    for strat in ("auto", "fsdp"):
        c = Config()
        c.parallel.strategy = strat
        c.parallel.context_parallel = True
        c.parallel.expert_parallel = True
        c.validate()


def test_check_model_support_ulysses_softcap_and_head_divisibility():
    gemma2 = _make_model("gemma2_softcap")
    with pytest.raises(ConfigError, match="soft-capping"):
        C.check_model_support(gemma2, rotate_method="allgather")
    with pytest.raises(ConfigError, match="soft-capping"):
        C.check_model_support(gemma2, rotate_method="ring")
    # Ulysses supports softcap when heads divide cp_size
    C.check_model_support(gemma2, rotate_method="ulysses", cp_size=2)
    C.check_model_support(gemma2, rotate_method="ulysses", cp_size=4)
    # Indivisible attention heads refused for Ulysses
    with pytest.raises(ConfigError, match="num_attention_heads"):
        C.check_model_support(gemma2, rotate_method="ulysses", cp_size=3)

    # Hybrid DeltaNet value heads divisibility check (attention heads=8 divisible by 8, value heads=4 not)
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    qwen35 = Qwen3_5ForCausalLM(
        Qwen3_5TextConfig(
            vocab_size=VOCAB,
            hidden_size=64,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=8,
            layer_types=["linear_attention", "full_attention"],
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_conv_kernel_dim=4,
        )
    )
    C.check_model_support(qwen35, rotate_method="ulysses", cp_size=4)
    with pytest.raises(ConfigError, match="linear_num_value_heads"):
        C.check_model_support(qwen35, rotate_method="ulysses", cp_size=8)


def test_local_world_size_aware_default_cp_degree_and_strategy(monkeypatch):
    # Explicit local_world_size
    assert _default_cp_cap(4) == 4
    assert _default_cp_cap(2) == 2

    # Env var LOCAL_WORLD_SIZE respected so 2-GPU / 4-GPU nodes never span CP across InfiniBand
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    assert _resolve_cp_degree(8, ParallelConfig(context_parallel=True, cp_degree=0)) == 4
    assert _resolve_cp_degree(16, ParallelConfig(context_parallel=True, cp_degree=0)) == 4
    assert _resolve_cp_degree(6, ParallelConfig(context_parallel=True, cp_degree=0)) == 2  # gcd(6, 4)
    assert _resolve_cp_degree(4, ParallelConfig(context_parallel=True, cp_degree=0)) == 4

    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    assert _resolve_cp_degree(8, ParallelConfig(context_parallel=True, cp_degree=0)) == 2

    # Explicit cp_degree still overrides automatic node cap
    assert _resolve_cp_degree(8, ParallelConfig(context_parallel=True, cp_degree=8)) == 8

    # Strategy resolution with CP across multiple nodes selects HSDP when cp_degree divides local_world_size
    assert resolve_parallel_strategy(ParallelConfig(context_parallel=True), world_size=8, local_world_size=4) == "hsdp"
    assert (
        resolve_parallel_strategy(ParallelConfig(context_parallel=True, cp_degree=2), world_size=8, local_world_size=4)
        == "hsdp"
    )
    # Cross-node CP (cp_degree=8 on 4-GPU nodes) falls back to fsdp in auto mode
    assert (
        resolve_parallel_strategy(ParallelConfig(context_parallel=True, cp_degree=8), world_size=8, local_world_size=4)
        == "fsdp"
    )
    # CP + EP stays on fsdp (1-D dp_cp mesh)
    assert (
        resolve_parallel_strategy(
            ParallelConfig(context_parallel=True, expert_parallel=True), world_size=8, local_world_size=4
        )
        == "fsdp"
    )


# ══════════════════════════════════════════════════════════════════════════════
# 2. Direct attention parity: AllGather, Ring, Ulysses (MHA, GQA, extreme GQA, MLA)
# ══════════════════════════════════════════════════════════════════════════════


def _ref_attention(q, k, v, scale=None, window=None, softcap=None):
    scale = scale if scale is not None else q.shape[-1] ** -0.5
    groups = q.shape[1] // k.shape[1]
    kr = k.repeat_interleave(groups, dim=1) if groups > 1 else k
    vr = v.repeat_interleave(groups, dim=1) if groups > 1 else v
    s = torch.matmul(q.double(), kr.double().transpose(-1, -2)) * scale
    if softcap is not None:
        s = torch.tanh(s / softcap) * softcap
    t = q.shape[2]
    pos = torch.arange(t)
    d = pos[:, None] - pos[None, :]
    keep = (d >= 0) & (d < window) if window is not None else (d >= 0)
    s = s.masked_fill(~keep[None, None], float("-inf"))
    p = torch.softmax(s, dim=-1)
    return torch.matmul(p, vr.double()).to(q.dtype).transpose(1, 2).contiguous()


class _DummyAttn(torch.nn.Module):
    is_causal = True


def _direct_attn_worker(rank, world, port, cases, out_path):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        results = {}
        for case in cases:
            name = case["name"]
            method = case["method"]
            b, hq, hkv, t, dk, dv = case["shape"]
            window = case.get("window")
            softcap = case.get("softcap")
            reduce_dtype = case.get("reduce_dtype")

            torch.manual_seed(case["seed"])
            q_full = torch.randn(b, hq, t, dk, dtype=torch.float32)
            k_full = torch.randn(b, hkv, t, dk, dtype=torch.float32)
            v_full = torch.randn(b, hkv, t, dv, dtype=torch.float32)
            dout_full = torch.randn(b, t, hq, dv, dtype=torch.float32)

            cp = C.ContextParallel(dist.group.WORLD, world, rank, rotate_method=method, reduce_dtype=reduce_dtype)
            idx = cp.indices(t, "cpu")
            q_loc = q_full[:, :, idx].clone().requires_grad_(True)
            k_loc = k_full[:, :, idx].clone().requires_grad_(True)
            v_loc = v_full[:, :, idx].clone().requires_grad_(True)
            dout_loc = dout_full[:, idx].clone()

            # Track gather / halo calls for sliding-window verification
            gather_calls = [0]
            halo_calls = [0]
            orig_gather = C._GatherSequence.forward
            orig_halo = C._ExchangeHeadTailHalo.forward

            def _count_gather(ctx, x, _cp, _orig=orig_gather):
                gather_calls[0] += 1
                return _orig(ctx, x, _cp)

            def _count_halo(ctx, sh, st, _cp, _orig=orig_halo):
                halo_calls[0] += 1
                return _orig(ctx, sh, st, _cp)

            C._GatherSequence.forward = staticmethod(_count_gather)
            C._ExchangeHeadTailHalo.forward = staticmethod(_count_halo)
            try:
                out_loc = cp.attention(_DummyAttn(), q_loc, k_loc, v_loc, None, 0.0, window, softcap=softcap)
                (out_loc * dout_loc).sum().backward()
            finally:
                C._GatherSequence.forward = orig_gather
                C._ExchangeHeadTailHalo.forward = orig_halo

            # Reconstruct global tensors via all_gather to compare against 1-rank reference
            def _collect(tensor_loc, seq_dim):
                parts = [torch.empty_like(tensor_loc) for _ in range(world)]
                dist.all_gather(parts, tensor_loc.contiguous())
                full = torch.empty(
                    *(t if d == seq_dim else s for d, s in enumerate(tensor_loc.shape)), dtype=tensor_loc.dtype
                )
                for r in range(world):
                    r_idx = C.ContextParallel(None, world, r, rotate_method=method).indices(t, "cpu")
                    if seq_dim == 1:
                        full[:, r_idx] = parts[r]
                    else:
                        full[:, :, r_idx] = parts[r]
                return full

            out_got = _collect(out_loc.detach(), seq_dim=1)
            dq_got = _collect(q_loc.grad.detach(), seq_dim=2)
            dk_got = _collect(k_loc.grad.detach(), seq_dim=2)
            dv_got = _collect(v_loc.grad.detach(), seq_dim=2)

            if rank == 0:
                q_ref = q_full.clone().requires_grad_(True)
                k_ref = k_full.clone().requires_grad_(True)
                v_ref = v_full.clone().requires_grad_(True)
                out_ref = _ref_attention(q_ref, k_ref, v_ref, window=window, softcap=softcap)
                (out_ref * dout_full).sum().backward()
                results[name] = {
                    "out_diff": (out_got - out_ref.detach()).abs().max().item(),
                    "dq_diff": (dq_got - q_ref.grad).abs().max().item(),
                    "dk_diff": (dk_got - k_ref.grad).abs().max().item(),
                    "dv_diff": (dv_got - v_ref.grad).abs().max().item(),
                    "dk_rel": (dk_got - k_ref.grad).abs().max().item() / max(k_ref.grad.abs().max().item(), 1e-6),
                    "dv_rel": (dv_got - v_ref.grad).abs().max().item() / max(v_ref.grad.abs().max().item(), 1e-6),
                    "gather_calls": gather_calls[0],
                    "halo_calls": halo_calls[0],
                }
        if rank == 0:
            Path(out_path).write_text(json.dumps(results))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_direct_attention_parity_ring_ulysses_and_halo(world):
    cases = [
        # Zigzag Ring: GQA, MHA, and MLA (dk != dv)
        {"name": "ring_gqa", "method": "ring", "shape": (2, 4, 2, 32, 8, 8), "seed": 1},
        {"name": "ring_mha", "method": "ring", "shape": (2, 4, 4, 24, 8, 8), "seed": 2},
        {"name": "ring_mla", "method": "ring", "shape": (1, 4, 2, 24, 8, 12), "seed": 3},
        {"name": "ring_bf16_reduce", "method": "ring", "shape": (1, 4, 2, 24, 8, 8), "seed": 4, "reduce_dtype": "bfloat16"},
        # Ulysses: dense, GQA (H_kv >= N and H_kv < N), MQA (H_kv=1), non-divisor GQA (H_q=12, H_kv=6, N=4)
        {"name": "ulysses_mha", "method": "ulysses", "shape": (2, 4, 4, 24, 8, 8), "seed": 10},
        {"name": "ulysses_gqa_small_kv", "method": "ulysses", "shape": (2, 8, 2, 24, 8, 8), "seed": 11},
        {"name": "ulysses_mqa", "method": "ulysses", "shape": (1, 4, 1, 20, 8, 8), "seed": 12},
        {"name": "ulysses_gqa_nondiv", "method": "ulysses", "shape": (1, 12, 6, 20, 8, 8), "seed": 13},
        {"name": "ulysses_softcap_win", "method": "ulysses", "shape": (2, 4, 2, 24, 8, 8), "window": 5, "softcap": 30.0, "seed": 14},
        # Sliding-window halo gather (window - 1 <= chunk -> P2P halo, 0 full gathers!)
        {"name": "halo_win4", "method": "allgather", "shape": (2, 4, 2, 32, 8, 8), "window": 4, "seed": 20},
        {"name": "halo_win1_zero_comm", "method": "allgather", "shape": (2, 4, 2, 32, 8, 8), "window": 1, "seed": 21},
        # Sliding-window fallback when window - 1 > chunk (T=16, N=4 -> chunk=2, window=6 -> halo=5 > 2)
        {"name": "halo_fallback", "method": "allgather", "shape": (1, 4, 2, 16, 8, 8), "window": 6, "seed": 22},
        # AllGather with bfloat16 reduce_dtype
        {"name": "allgather_bf16_reduce", "method": "allgather", "shape": (1, 4, 2, 24, 8, 8), "seed": 23, "reduce_dtype": "bfloat16"},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        out = f"{tmp}/res.json"
        mp.spawn(_direct_attn_worker, args=(world, _free_port(), cases, out), nprocs=world, join=True)
        res = json.loads(Path(out).read_text())

    for name, metrics in res.items():
        if "bf16_reduce" in name:
            assert metrics["out_diff"] < 1e-5, (name, metrics)
            assert metrics["dq_diff"] < 1e-5, (name, metrics)
            # bf16 has 7-bit mantissa (~0.8% relative ULP): verify relative accuracy
            assert metrics["dk_rel"] < 2e-2, (name, metrics)
            assert metrics["dv_rel"] < 2e-2, (name, metrics)
        else:
            for k in ("out_diff", "dq_diff", "dk_diff", "dv_diff"):
                assert metrics[k] < 1e-5, (name, k, metrics)

    # Verify sliding-window halo fast path used P2P halo and ZERO full-sequence gathers!
    assert res["halo_win4"]["gather_calls"] == 0 and res["halo_win4"]["halo_calls"] == 1
    assert res["halo_win1_zero_comm"]["gather_calls"] == 0 and res["halo_win1_zero_comm"]["halo_calls"] == 0
    if world == 4:  # chunk = 2 < window - 1 = 5 -> fallback
        assert res["halo_fallback"]["gather_calls"] == 2 and res["halo_fallback"]["halo_calls"] == 0


# ══════════════════════════════════════════════════════════════════════════════
# 3. Full-AC recompute K/V reuse (-33% K/V AllGathers) + DeltaNet fast paths
# ══════════════════════════════════════════════════════════════════════════════


def _ac_reuse_worker(rank, world, ac_mode, port, out_path):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        from palingenesis.loss import shift_labels

        model = _make_model("llama")
        layers = list(model.model.layers)
        C.route_attention(model, layers)
        if ac_mode != "none":
            use_reentrant = ac_mode == "reentrant"
            for layer in layers:
                orig_fwd = layer.forward

                def _ckpt_fwd(*args, _orig=orig_fwd, _re=use_reentrant, **kwargs):
                    if _re:
                        return checkpoint(lambda *a: _orig(*a, **kwargs), *args, use_reentrant=True)
                    return checkpoint(_orig, *args, use_reentrant=False, **kwargs)

                layer.forward = _ckpt_fwd

        cp = C.ContextParallel(dist.group.WORLD, world, rank, rotate_method="allgather")
        gather_count = [0]
        orig_gather = cp.gather_pair_async

        def _counted_gather(k, v):
            gather_count[0] += 1
            return orig_gather(k, v)

        cp.gather_pair_async = _counted_gather

        ids, labels = _batch(24)
        labels = shift_labels(labels)
        local_ids, local_labels = cp.shard(ids), cp.shard(labels, IGNORE)
        cp.activate(24)
        try:
            loss = _loss_sum(model, local_ids, local_labels, position_ids=cp.position_ids(24, ids.shape[0], "cpu"))
            loss.backward()
        finally:
            cp.deactivate()

        assert len(cp._recompute_kv_stack) == 0
        total = loss.detach().clone()
        dist.all_reduce(total)
        grads = {}
        for name, p in model.named_parameters():
            dist.all_reduce(p.grad)
            grads[name] = p.grad.flatten().tolist()
        if rank == 0:
            Path(out_path).write_text(
                json.dumps({"loss": total.item(), "grads": grads, "gather_count": gather_count[0]})
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("ac_mode", ["none", "non_reentrant", "reentrant"])
def test_full_ac_recompute_kv_reuse_skips_third_allgather(ac_mode):
    ref_loss, ref_grads = _reference_model("llama", 24)
    with tempfile.TemporaryDirectory() as tmp:
        out = f"{tmp}/ac.json"
        mp.spawn(_ac_reuse_worker, args=(2, ac_mode, _free_port(), out), nprocs=2, join=True)
        got = json.loads(Path(out).read_text())

    # 2 layers:
    # - Without AC: 1 fwd + 1 bwd = 2 gathers/layer = 4 total
    # - With Full AC (both use_reentrant=False and True) + K/V reuse:
    #   1 fwd + 1 recompute fwd + 0 bwd = 2 gathers/layer = 4 total (NOT 6!)
    assert got["gather_count"] == 4, f"Expected 4 gathers (2/layer), got {got['gather_count']} (ac_mode={ac_mode})"
    assert got["loss"] == pytest.approx(ref_loss, rel=1e-5)
    assert _max_grad_diff(got["grads"], ref_grads) < 1e-5


def _deltanet_fastpath_worker(rank, world, port, out_path):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule as real_kernel

        cp = C.ContextParallel(dist.group.WORLD, world, rank, rotate_method="allgather")
        torch.manual_seed(12)
        b, t, h, dk, dv = 2, 24, 4, 8, 8
        q_full = torch.randn(b, t, h, dk)
        k_full = torch.randn(b, t, h, dk)
        v_full = torch.randn(b, t, h, dv)
        g_full = -torch.rand(b, t, h) * 0.1
        beta_full = torch.rand(b, t, h) * 0.5
        w_out = torch.randn(b, t, h, dv)

        idx = cp.indices(t, "cpu")
        q = q_full[:, idx].clone().requires_grad_(True)
        k = k_full[:, idx].clone().requires_grad_(True)
        v = v_full[:, idx].clone().requires_grad_(True)
        g = g_full[:, idx].clone().requires_grad_(True)
        beta = beta_full[:, idx].clone().requires_grad_(True)

        calls = []

        def _spy_kernel(qq, kk, vv, g, beta, initial_state=None, output_final_state=False, **kw):
            calls.append({"v_width": vv.shape[-1], "output_final_state": output_final_state})
            return real_kernel(
                qq, kk, vv, g=g, beta=beta, initial_state=initial_state, output_final_state=output_final_state, **kw
            )

        out = cp.gated_delta_rule(_spy_kernel, q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
        (out * w_out[:, idx]).sum().backward()

        # Also test conv_with_init fast path (simulating causal_conv1d_fn with initial_states)
        torch.manual_seed(13)
        c_dim, ksz = 6, 4
        x_full = torch.randn(b, c_dim, t)
        cw = torch.randn(c_dim, ksz)
        cb = torch.randn(c_dim)
        x_loc = x_full[:, :, idx].clone().requires_grad_(True)
        cw_loc = cw.clone().requires_grad_(True)
        w_conv = torch.randn(b, c_dim, t)

        init_calls = [0]

        def _conv_with_init(x_in, initial_states):
            init_calls[0] += 1
            joined = torch.cat([initial_states, x_in], dim=-1)
            return F.silu(F.conv1d(joined, cw_loc.unsqueeze(1), cb, padding=0, groups=c_dim))

        def _plain_conv(x_in):
            return F.silu(F.conv1d(x_in, cw_loc.unsqueeze(1), cb, padding=ksz - 1, groups=c_dim)[..., : x_in.shape[-1]])

        y_loc = cp.causal_conv1d(_plain_conv, x_loc, ksz, conv_with_init=_conv_with_init)
        (y_loc * w_conv[:, :, idx]).sum().backward()

        # Gather outputs & grads on rank 0
        def _gather_seq(tensor_loc, dim):
            parts = [torch.empty_like(tensor_loc) for _ in range(world)]
            dist.all_gather(parts, tensor_loc.contiguous())
            full = torch.empty(
                *(t if d == dim else s for d, s in enumerate(tensor_loc.shape)), dtype=tensor_loc.dtype
            )
            for r in range(world):
                r_idx = C.ContextParallel(None, world, r).indices(t, "cpu")
                if dim == 1:
                    full[:, r_idx] = parts[r]
                else:
                    full[:, :, r_idx] = parts[r]
            return full

        out_all = _gather_seq(out.detach(), 1)
        dq_all = _gather_seq(q.grad.detach(), 1)
        dv_all = _gather_seq(v.grad.detach(), 1)
        y_all = _gather_seq(y_loc.detach(), 2)
        dx_all = _gather_seq(x_loc.grad.detach(), 2)
        dcw = cw_loc.grad.detach().clone()
        dist.all_reduce(dcw)

        if rank == 0:
            # DeltaNet reference
            qr = q_full.clone().requires_grad_(True)
            kr = k_full.clone().requires_grad_(True)
            vr = v_full.clone().requires_grad_(True)
            gr = g_full.clone().requires_grad_(True)
            br = beta_full.clone().requires_grad_(True)
            ref_out, _ = real_kernel(qr, kr, vr, g=gr, beta=br, use_qk_l2norm_in_kernel=True)
            (ref_out * w_out).sum().backward()

            # Conv reference
            xr = x_full.clone().requires_grad_(True)
            cwr = cw.clone().requires_grad_(True)
            ref_y = F.silu(F.conv1d(xr, cwr.unsqueeze(1), cb, padding=ksz - 1, groups=c_dim)[..., :t])
            (ref_y * w_conv).sum().backward()

            Path(out_path).write_text(
                json.dumps(
                    {
                        "rank0_calls": calls,
                        "init_calls": init_calls[0],
                        "delta_out_diff": (out_all - ref_out.detach()).abs().max().item(),
                        "delta_dq_diff": (dq_all - qr.grad).abs().max().item(),
                        "delta_dv_diff": (dv_all - vr.grad).abs().max().item(),
                        "conv_out_diff": (y_all - ref_y.detach()).abs().max().item(),
                        "conv_dx_diff": (dx_all - xr.grad).abs().max().item(),
                        "conv_dw_diff": (dcw - cwr.grad).abs().max().item(),
                    }
                )
            )
    finally:
        dist.destroy_process_group()


def test_deltanet_cp_fast_paths():
    with tempfile.TemporaryDirectory() as tmp:
        out = f"{tmp}/dn.json"
        mp.spawn(_deltanet_fastpath_worker, args=(2, _free_port(), out), nprocs=2, join=True)
        res = json.loads(Path(out).read_text())

    # Rank 0 chunk 0 ran at 1x width (Dv=8, NOT Dv+Dk=16), and chunk 2N-1 skipped output_final_state!
    assert res["rank0_calls"][0] == {"v_width": 8, "output_final_state": True}
    assert res["rank0_calls"][1] == {"v_width": 16, "output_final_state": False}
    assert res["init_calls"] == 1
    for key in ("delta_out_diff", "delta_dq_diff", "delta_dv_diff", "conv_out_diff", "conv_dx_diff", "conv_dw_diff"):
        assert res[key] < 1e-5, (key, res)


# ══════════════════════════════════════════════════════════════════════════════
# 4. End-to-end model parity: Ring & Ulysses (dense, GQA, softcap, DeltaNet)
# ══════════════════════════════════════════════════════════════════════════════


def _model_worker(rank, world, kind, method, seq_len, port, out_path):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        from palingenesis.loss import shift_labels

        model = _make_model(kind)
        C.check_model_support(model, rotate_method=method, cp_size=world)
        C.route_attention(model, list(model.model.layers))
        cp = C.ContextParallel(dist.group.WORLD, world, rank, rotate_method=method)

        # Verify Ulysses DeltaNet runs at 1x width
        dn_v_widths = []
        if method == "ulysses" and kind == "qwen3_5":
            for layer in model.model.layers:
                if hasattr(layer, "linear_attn"):
                    route = C._LinearAttentionRoute.of(layer.linear_attn)
                    orig_dr = route.delta_rule

                    def _spy_dr(q, k, v, *a, _orig=orig_dr, **kw):
                        dn_v_widths.append(v.shape[-1])
                        return _orig(q, k, v, *a, **kw)

                    route.delta_rule = _spy_dr

        ids, labels = _batch(seq_len)
        labels = shift_labels(labels)
        local_ids, local_labels = cp.shard(ids), cp.shard(labels, IGNORE)
        cp.activate(seq_len)
        try:
            loss = _loss_sum(model, local_ids, local_labels, position_ids=cp.position_ids(seq_len, ids.shape[0], "cpu"))
            loss.backward()
        finally:
            cp.deactivate()

        total = loss.detach().clone()
        dist.all_reduce(total)
        grads = {}
        for name, p in model.named_parameters():
            dist.all_reduce(p.grad)
            grads[name] = p.grad.flatten().tolist()
        if rank == 0:
            Path(out_path).write_text(
                json.dumps({"loss": total.item(), "grads": grads, "dn_v_widths": dn_v_widths})
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "kind,method,world,seq_len",
    [
        ("llama", "ring", 2, 24),
        ("llama", "ring", 4, 21),  # padded to 24
        ("qwen3_sliding", "ring", 2, 24),
        ("qwen3_5", "ring", 2, 24),
        ("llama", "ulysses", 2, 22),
        ("llama_8q_2kv", "ulysses", 4, 22),  # extreme GQA H_kv=2 < cp_size=4 + padding to 24
        ("qwen3_sliding", "ulysses", 2, 22),
        ("gemma2_softcap", "ulysses", 2, 22),  # softcap + sliding window
        ("qwen3_5", "ulysses", 2, 24),  # native 1x-width Gated DeltaNet
        ("qwen3_5", "ulysses", 4, 22),  # 4-rank Ulysses hybrid DeltaNet + padding
    ],
)
def test_end_to_end_model_parity_ring_and_ulysses(kind, method, world, seq_len):
    ref_loss, ref_grads = _reference_model(kind, seq_len)
    with tempfile.TemporaryDirectory() as tmp:
        out = f"{tmp}/model.json"
        mp.spawn(_model_worker, args=(world, kind, method, seq_len, _free_port(), out), nprocs=world, join=True)
        got = json.loads(Path(out).read_text())

    assert got["loss"] == pytest.approx(ref_loss, rel=1e-5)
    assert _max_grad_diff(got["grads"], ref_grads) < 1e-4
    if method == "ulysses" and kind == "qwen3_5":
        # Native 1x-width DeltaNet: value width is Dv=8, NEVER 2x Dv+Dk=16
        assert got["dn_v_widths"] and all(w == 8 for w in got["dn_v_widths"]), got["dn_v_widths"]


# ══════════════════════════════════════════════════════════════════════════════
# 5. Packed varlen sequences (`cu_seqlens`) with Ulysses CP (Llama + Qwen3.5)
# ══════════════════════════════════════════════════════════════════════════════


def _make_packed_docs():
    from palingenesis.loss import shift_labels

    torch.manual_seed(99)
    # 3 documents of uneven lengths (7 + 9 + 5 = 21 tokens, padded to 22 for N=2 or 24 for N=4)
    docs = [torch.randint(0, VOCAB, (1, L)) for L in (7, 9, 5)]
    labels = []
    pos = []
    seq_idx = []
    cu = [0]
    for i, d in enumerate(docs):
        lbl = d.clone()
        lbl[:, :2] = IGNORE
        labels.append(shift_labels(lbl))
        pos.append(torch.arange(d.shape[1]).unsqueeze(0))
        seq_idx.append(torch.full((1, d.shape[1]), i, dtype=torch.int32))
        cu.append(cu[-1] + d.shape[1])
    return (
        docs,
        torch.cat(docs, dim=1),
        torch.cat(labels, dim=1),
        torch.cat(pos, dim=1),
        torch.tensor(cu, dtype=torch.int32),
        torch.cat(seq_idx, dim=1),
    )


def _packed_ulysses_worker(rank, world, kind, port, out_path):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        model = _make_model(kind)
        C.check_model_support(model, rotate_method="ulysses", cp_size=world)
        C.route_attention(model, list(model.model.layers))
        cp = C.ContextParallel(dist.group.WORLD, world, rank, rotate_method="ulysses")

        _, ids, labels, pos, cu, sidx = _make_packed_docs()
        packed = cp.shard_packed(ids, labels, pos, cu, seq_idx=sidx)
        cp.activate(ids.shape[1])
        try:
            fwd = dict(packed["forward_kwargs"])
            local_ids = fwd.pop("input_ids")
            loss = _loss_sum(model, local_ids, packed["labels"], **fwd)
            loss.backward()
        finally:
            cp.deactivate()

        total = loss.detach().clone()
        dist.all_reduce(total)
        grads = {}
        for name, p in model.named_parameters():
            dist.all_reduce(p.grad)
            grads[name] = p.grad.flatten().tolist()
        if rank == 0:
            Path(out_path).write_text(json.dumps({"loss": total.item(), "grads": grads}))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("kind,world", [("llama", 2), ("llama_8q_2kv", 4), ("qwen3_sliding", 2), ("qwen3_5", 2)])
def test_ulysses_packed_varlen_matches_unpacked_per_document_reference(kind, world):
    """Packed variable-length documents under Ulysses CP produce the EXACT same loss and gradients as
    running each document independently on 1 rank (zero cross-document attention or conv/DeltaNet bleed)."""
    from palingenesis.loss import shift_labels

    docs, _, _, _, _, _ = _make_packed_docs()
    ref_model = _make_model(kind)
    total_ref_loss = 0.0
    for d in docs:
        lbl = d.clone()
        lbl[:, :2] = IGNORE
        loss = _loss_sum(ref_model, d, shift_labels(lbl))
        loss.backward()
        total_ref_loss += loss.item()
    ref_grads = {n: p.grad.detach().clone() for n, p in ref_model.named_parameters()}

    with tempfile.TemporaryDirectory() as tmp:
        out = f"{tmp}/packed.json"
        mp.spawn(_packed_ulysses_worker, args=(world, kind, _free_port(), out), nprocs=world, join=True)
        got = json.loads(Path(out).read_text())

    assert got["loss"] == pytest.approx(total_ref_loss, rel=1e-5)
    assert _max_grad_diff(got["grads"], ref_grads) < 1e-4


# ══════════════════════════════════════════════════════════════════════════════
# 6. 3-D (dp_replicate, dp_shard, cp) HSDP + CP mesh & CP + ExpertParallel
# ══════════════════════════════════════════════════════════════════════════════


def _hsdp_cp_worker(rank, world, local_world, cp_deg, port, out_path):
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank % local_world),
        LOCAL_WORLD_SIZE=str(local_world),
        WORLD_SIZE=str(world),
    )
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        p_cfg = ParallelConfig(strategy="hsdp", context_parallel=True, cp_degree=cp_deg)
        mesh = build_mesh(world, p_cfg, strategy="hsdp", local_world_size=local_world)
        assert mesh is not None
        assert mesh.mesh_dim_names == ("dp_replicate", "dp_shard", "cp")
        assert tuple(mesh.shape) == (world // local_world, local_world // cp_deg, cp_deg)

        fmesh = fsdp_mesh(mesh)
        assert fmesh.mesh_dim_names == ("dp_replicate", "dp_shard_cp")
        assert tuple(fmesh.shape) == (world // local_world, local_world)
        assert sequence_mesh(mesh).mesh_dim_names == ("dp_replicate", "dp_shard_cp")

        cmesh = cp_mesh(mesh)
        assert cmesh is not None and cmesh.size() == cp_deg
        dmesh = dp_mesh(mesh)
        assert dmesh.size() == world // cp_deg

        coord = data_coordinates(mesh, rank, world)
        assert coord == (rank // cp_deg, world // cp_deg), (rank, coord)

        # Verify actual FSDP2 + CP forward & backward on the 3-D HSDP+CP mesh
        model = _make_model("llama")
        C.route_attention(model, list(model.model.layers))
        sharded = apply_fsdp(model, mesh, p_cfg, bf16=False)
        cp = C.ContextParallel.from_mesh(cmesh, rotate_method="ring")
        from palingenesis.loss import shift_labels

        torch.manual_seed(coord[0])  # same batch within each CP group, different across DP groups
        ids = torch.randint(0, VOCAB, (1, 16))
        labels = shift_labels(ids.clone())
        cp.activate(16)
        try:
            loss = _loss_sum(sharded, cp.shard(ids), cp.shard(labels, IGNORE), position_ids=cp.position_ids(16, 1, "cpu"))
            loss.backward()
        finally:
            cp.deactivate()

        has_all_grads = all(p.grad is not None and torch.isfinite(p.grad.to_local()).all().item() for p in sharded.parameters())
        if rank == 0:
            Path(out_path).write_text(
                json.dumps(
                    {
                        "mesh_names": list(mesh.mesh_dim_names),
                        "mesh_shape": list(mesh.shape),
                        "fsdp_names": list(fmesh.mesh_dim_names),
                        "fsdp_shape": list(fmesh.shape),
                        "dp_size": dmesh.size(),
                        "cp_size": cmesh.size(),
                        "has_all_grads": has_all_grads,
                    }
                )
            )
    finally:
        dist.destroy_process_group()


def test_hsdp_cp_3d_mesh_and_fsdp_step():
    with tempfile.TemporaryDirectory() as tmp:
        out = f"{tmp}/hsdp_cp.json"
        # 2 nodes x 2 GPUs = 4 ranks, cp_degree = 2 -> (dp_replicate=2, dp_shard=1, cp=2)
        mp.spawn(_hsdp_cp_worker, args=(4, 2, 2, _free_port(), out), nprocs=4, join=True)
        res = json.loads(Path(out).read_text())

    assert res["mesh_names"] == ["dp_replicate", "dp_shard", "cp"]
    assert res["mesh_shape"] == [2, 1, 2]
    assert res["fsdp_names"] == ["dp_replicate", "dp_shard_cp"]
    assert res["fsdp_shape"] == [2, 2]
    assert res["dp_size"] == 2 and res["cp_size"] == 2
    assert res["has_all_grads"] is True


def _cp_ep_worker(rank, world, port, out_path):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        from palingenesis.loss import shift_labels
        from palingenesis.moe_experts import ExpertParallel

        p_cfg = ParallelConfig(strategy="fsdp", context_parallel=True, expert_parallel=True, cp_degree=world)
        mesh = build_mesh(world, p_cfg, strategy="fsdp")
        fmesh = fsdp_mesh(mesh)
        assert fmesh.ndim == 1 and fmesh.size() == world

        model = _make_model("qwen3_moe")
        ep = ExpertParallel.apply(model, fmesh)
        assert ep is not None
        sharded = apply_fsdp(model, mesh, p_cfg, bf16=False, ignored_params=ep.parameters)
        C.route_attention(sharded, list(sharded.model.layers))
        cp = C.ContextParallel.from_mesh(cp_mesh(mesh), rotate_method="ring")

        ids, labels = _batch(20)
        labels = shift_labels(labels)
        cp.activate(20)
        try:
            loss = _loss_sum(
                sharded, cp.shard(ids), cp.shard(labels, IGNORE), position_ids=cp.position_ids(20, ids.shape[0], "cpu")
            )
            loss.backward()
        finally:
            cp.deactivate()

        total = loss.detach().clone()
        dist.all_reduce(total)
        # Gather full DTensor gradients for comparison against 1-rank reference
        full_grads = {}
        for name, p in sharded.named_parameters():
            g = p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad
            if rank == 0:
                full_grads[name] = g.detach().flatten().tolist()
        if rank == 0:
            Path(out_path).write_text(json.dumps({"loss": total.item(), "grads": full_grads}))
    finally:
        dist.destroy_process_group()


def test_cp_plus_expert_parallel_matches_one_process():
    ref_loss, ref_grads = _reference_model("qwen3_moe", 20)
    with tempfile.TemporaryDirectory() as tmp:
        out = f"{tmp}/cp_ep.json"
        mp.spawn(_cp_ep_worker, args=(2, _free_port(), out), nprocs=2, join=True)
        got = json.loads(Path(out).read_text())

    assert got["loss"] == pytest.approx(ref_loss, rel=1e-5)
    assert _max_grad_diff(got["grads"], ref_grads) < 1e-4

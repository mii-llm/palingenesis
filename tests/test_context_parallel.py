"""Context parallelism (palingenesis.context_parallel) is exact: CPU processes (gloo) that each hold a
slice of the sequence give the same loss and gradients as one process on the whole sequence, for
full-causal and sliding-window attention, Gated DeltaNet linear attention with its causal
convolution (Qwen3.5), grouped K/V heads, padding to the layout's multiple and uneven valid-token
counts; and they do not when the linear attention's state or convolution halo is dropped. Also:
the layout's bookkeeping, and the refusal of layer types that cannot be split (other recurrent /
linear attention, soft-capping)."""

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

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from palingenesis import context_parallel as C  # noqa: E402
from palingenesis.config import ConfigError  # noqa: E402

IGNORE = -100
VOCAB = 64


# ── layout bookkeeping (one process) ───────────────────────────────────────────


@pytest.mark.parametrize("size", [1, 2, 3, 4])
def test_load_balanced_indices_partition_the_sequence(size):
    total = 2 * size * 5
    parts = [C.load_balanced_indices(total, size, r) for r in range(size)]
    assert all(p.numel() == total // size for p in parts)
    assert torch.equal(torch.cat(parts).sort().values, torch.arange(total))
    # head-tail: rank r holds chunk r and chunk 2N-1-r, so every rank has the same causal work
    work = [int((p + 1).sum()) for p in parts]
    assert len(set(work)) == 1


def test_indivisible_length_is_rejected():
    with pytest.raises(ValueError, match="multiple"):
        C.load_balanced_indices(10, 4, 0)


@pytest.mark.parametrize("size", [1, 2, 4])
def test_global_and_rank_order_are_inverse(size):
    b, h, local, d = 2, 3, 6, 4
    parts = torch.randn(size, b, h, local, d)
    full = C.to_global_order(parts)
    assert full.shape == (b, h, size * local, d)
    for r in range(size):  # each rank's block lands at its global positions
        idx = C.load_balanced_indices(size * local, size, r)
        assert torch.equal(full[:, :, idx], parts[r])
    assert torch.equal(C.to_rank_order(full, size), parts)


def test_gather_and_scatter_pair_handle_matching_and_mismatched_shapes():
    cp = C.ContextParallel(group=None, size=1, rank=0)
    k = torch.randn(2, 3, 8, 4)
    v_same = torch.randn(2, 3, 8, 4)
    v_mla = torch.randn(2, 3, 8, 6)
    for v in (v_same, v_mla):
        gk, gv = cp.gather_pair_async(k, v)()
        assert torch.equal(gk, cp.gather(k)) and torch.equal(gv, cp.gather(v))
        assert gk.is_contiguous() and gv.is_contiguous()
        sk, sv = cp.scatter_gradient_pair(gk, gv)
        assert torch.equal(sk, cp.scatter_gradient(gk)) and torch.equal(sv, cp.scatter_gradient(gv))
        assert sk.is_contiguous() and sv.is_contiguous()


def test_shard_pads_then_selects():
    cp = C.ContextParallel(group=None, size=2, rank=1)
    t = torch.arange(2 * 10).reshape(2, 10)
    local = cp.shard(t, pad_value=-1)
    assert cp.padded_length(10) == 12 and local.shape == (2, 6)
    idx = C.load_balanced_indices(12, 2, 1)  # chunks 1 and 2 of 4 (3 tokens each)
    padded = torch.cat([t, torch.full((2, 2), -1)], dim=1)
    assert torch.equal(local, padded[:, idx])
    assert torch.equal(cp.position_ids(10, 2, "cpu"), idx.expand(2, -1))


def test_labels_shifted_before_the_split_score_across_chunk_boundaries():
    """The label of the last token of a chunk is the first token of the next chunk, even when another
    rank holds that chunk: shifting happens on the whole sequence."""
    from palingenesis.loss import shift_labels

    ids = torch.arange(12)[None]
    labels = shift_labels(ids.clone())
    for r in range(2):
        cp = C.ContextParallel(group=None, size=2, rank=r)
        local_ids, local_labels = cp.shard(ids), cp.shard(labels, IGNORE)
        nxt = local_ids + 1
        nxt[local_ids == 11] = IGNORE
        assert torch.equal(local_labels, nxt)


def test_gated_delta_net_layers_are_supported():
    model = _model("qwen3_5")
    C.check_model_support(model)
    assert sum(C.is_gated_delta_net(m) for m in model.modules()) == 2
    assert C.route_attention(model, list(model.model.layers)) == 3  # one attention config, two linear layers
    assert C.route_attention(model, list(model.model.layers)) == 3  # routed once


def test_linear_attention_of_another_structure_is_refused():
    """OLMo hybrid's Gated DeltaNet has three convolution modules of its own, not the kernel attributes
    the split computes: refused."""
    from transformers import OlmoHybridConfig, OlmoHybridForCausalLM

    cfg = OlmoHybridConfig(
        vocab_size=VOCAB,
        pad_token_id=0,
        eos_token_id=1,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types=["linear_attention", "full_attention"],
    )
    with pytest.raises(ConfigError, match="linear_attention"):
        C.check_model_support(OlmoHybridForCausalLM(cfg))


def test_incoming_states_compose_the_chunks_in_sequence_order():
    """The state entering chunk c is the composition of chunks 0..c-1 (S -> A S + B), whichever ranks hold them."""
    torch.manual_seed(0)
    b, h, n, dk, dv = 2, 3, 6, 4, 5
    states = torch.randn(b, h, n, dk, dv + dk, dtype=torch.float64)
    expected, s = [], torch.zeros(b, h, dk, dv, dtype=torch.float64)
    for c in range(n):
        expected.append(s)
        s = states[:, :, c, :, dv:] @ s + states[:, :, c, :, :dv]
    for blocks in [(0, 5), (1, 4), (2, 3)]:
        got = C.incoming_states(states, blocks, dv)
        torch.testing.assert_close(got, torch.cat([expected[c] for c in blocks]))


def test_split_delta_rule_equals_the_whole_sequence(single):
    """A group of one holds chunks 0 and 1: the extended-value kernel call, the state of chunk 0 passed
    into chunk 1 and the output correction give the kernel's own result on the whole sequence, values
    and gradients (transformers' torch kernel, whose internal chunks of 64 the split does not align with)."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule as kernel

    torch.manual_seed(0)
    b, t, h, dk, dv = 2, 150, 2, 4, 6
    inputs = [torch.randn(b, t, h, d, dtype=torch.float64) for d in (dk, dk, dv)]
    inputs += [-torch.rand(b, t, h, dtype=torch.float64), torch.rand(b, t, h, dtype=torch.float64)]
    inputs = [x.requires_grad_() for x in inputs]
    q, k, v, g, beta = inputs
    ref, _ = kernel(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
    got = single.gated_delta_rule(kernel, q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)
    weight = torch.randn_like(ref)
    for a, r in zip(
        torch.autograd.grad((got * weight).sum(), inputs), torch.autograd.grad((ref * weight).sum(), inputs)
    ):
        torch.testing.assert_close(a, r, rtol=1e-4, atol=1e-5)  # the kernel computes in fp32


def test_conv_halo_reads_the_previous_chunk(single):
    """A group of one: the convolution of the two local chunks with the halo equals the convolution of the
    whole sequence (the tail chunk reads the head chunk's last inputs)."""
    torch.manual_seed(0)
    x = torch.randn(2, 5, 12)
    weight = torch.randn(5, 4)

    def conv(t):
        return torch.nn.functional.conv1d(t, weight.unsqueeze(1), padding=3, groups=5)[..., : t.shape[-1]]

    torch.testing.assert_close(single.causal_conv1d(conv, x, 4), conv(x))
    with pytest.raises(C.ContextParallelError, match="look-back"):
        single.causal_conv1d(conv, x[..., :4], 4)  # chunks of 2 tokens, a look-back of 3


def test_linear_attention_refuses_a_cached_state_or_packing(single):
    model = _model("qwen3_5")
    C.route_attention(model, list(model.model.layers))
    gdn = model.model.layers[0].linear_attn
    q = torch.randn(1, 6, 4, 8)
    single.activate()
    with pytest.raises(C.ContextParallelError, match="cached state"):
        gdn.chunk_gated_delta_rule(q, q, q, g=q[..., 0], beta=q[..., 0], initial_state=None, output_final_state=True)
    with pytest.raises(C.ContextParallelError, match="packed"):
        gdn.causal_conv1d_fn(x=torch.randn(1, 4, 6), weight=torch.randn(4, 4), seq_idx=torch.zeros(1, 6))


def test_routed_linear_attention_generates_like_the_original():
    """Outside context parallelism the routed kernels are the layer's own: cached generation (prefill,
    one-token and chunked decode) gives the same tokens and logits."""
    ref_model, model = _model("qwen3_5"), _model("qwen3_5")
    C.route_attention(model, list(model.model.layers))
    ids = torch.randint(0, VOCAB, (2, 9))
    kwargs = dict(max_new_tokens=6, do_sample=False, use_cache=True, output_logits=True, return_dict_in_generate=True)
    ref = ref_model.generate(ids, attention_mask=torch.ones_like(ids), **kwargs)
    got = model.generate(ids, attention_mask=torch.ones_like(ids), **kwargs)
    assert torch.equal(got.sequences, ref.sequences)
    for a, b in zip(got.logits, ref.logits):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_softcapping_is_refused():
    from transformers import Gemma2Config, Gemma2ForCausalLM

    model = Gemma2ForCausalLM(
        Gemma2Config(
            vocab_size=VOCAB,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            attn_logit_softcapping=50.0,
        )
    )
    with pytest.raises(ConfigError, match="soft-capping"):
        C.check_model_support(model)


def test_layer_without_attention_interface_is_caught_at_runtime():
    """A decoder layer that never calls the attention interface (here: attention replaced by a
    module of its own) makes the forward raise instead of silently attending within the slice."""
    model = _model("llama")
    layers = list(model.model.layers)
    C.route_attention(model, layers)

    class Identity(torch.nn.Module):
        def forward(self, hidden_states, **kwargs):
            return hidden_states, None

    model.model.layers[1].self_attn = Identity()
    cp = C.ContextParallel(group=None, size=1, rank=0)  # a group of one: no process group needed
    ids = torch.randint(0, VOCAB, (1, 8))
    cp.activate(8)
    try:
        with pytest.raises(C.ContextParallelError, match=r"layer\(s\) \[1\]"):
            model.model(input_ids=ids, position_ids=cp.position_ids(8, 1, "cpu"))
    finally:
        cp.deactivate()


def test_outside_context_parallel_the_original_attention_runs():
    model = _model("qwen3_sliding")
    ids = torch.randint(0, VOCAB, (2, 11))
    mask = torch.ones_like(ids)
    mask[1, :3] = 0  # left padding: a mask the original implementation must still apply
    with torch.no_grad():
        ref = model(input_ids=ids, attention_mask=mask).logits
        C.route_attention(model, list(model.model.layers))
        got = model(input_ids=ids, attention_mask=mask).logits
    torch.testing.assert_close(got, ref)


@pytest.fixture
def single():
    """A context-parallel group of one rank (no process group needed), active for the test."""
    cp = C.ContextParallel(group=None, size=1, rank=0)
    yield cp
    cp.deactivate()


@pytest.mark.parametrize("kind", ["llama", "qwen3_sliding", "gemma3", "qwen3_5"])
@pytest.mark.parametrize("fused", [True, False])
def test_a_group_of_one_equals_the_plain_model(kind, fused, single, monkeypatch):
    """Both attention paths (gathered causal kernel, SDPA under autograd) reproduce the model's own
    attention, sliding windows included, values and gradients."""
    monkeypatch.setattr(C, "FUSED", fused)
    ids = torch.randint(0, VOCAB, (2, 14))
    ref_model, model = _model(kind), _model(kind)
    ref = ref_model(input_ids=ids).logits
    ref.square().mean().backward()
    C.route_attention(model, list(model.model.layers))
    single.activate(14)
    got = model(input_ids=ids, position_ids=single.position_ids(14, 2, "cpu")).logits
    got.square().mean().backward()
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)
    for (name, p), q in zip(model.named_parameters(), ref_model.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=1e-6, msg=name)


def test_activate_and_deactivate_scope_the_routing(single):
    assert C._ACTIVE is None
    single.activate()
    assert C._ACTIVE is single
    single.deactivate()
    assert C._ACTIVE is None


def test_mask_function_returns_none_only_under_context_parallel(single):
    from transformers.masking_utils import causal_mask_function

    mask = C._mask_function("sdpa")
    kwargs = dict(
        batch_size=1,
        q_length=4,
        kv_length=4,
        q_offset=0,
        kv_offset=0,
        mask_function=causal_mask_function,
        attention_mask=torch.tensor([[0, 1, 1, 1]]).bool(),
    )
    assert mask(**kwargs) is not None  # the original (sdpa) mask: left padding must be masked
    single.activate()
    assert mask(**kwargs) is None


def _attention_inputs():
    q = torch.randn(1, 4, 6, 8)
    kv = torch.randn(1, 2, 6, 8)
    return q, kv, kv.clone()


class _Module(torch.nn.Module):
    is_causal = True


def test_attention_refuses_a_mask_bidirectional_attention_and_soft_capping(single):
    attention = C._make_attention("sdpa")
    q, k, v = _attention_inputs()
    single.activate()
    with pytest.raises(C.ContextParallelError, match="attention mask"):
        attention(_Module(), q, k, v, torch.ones(1, 1, 6, 6, dtype=torch.bool))
    with pytest.raises(C.ContextParallelError, match="bidirectional"):
        attention(_Module(), q, k, v, None, is_causal=False)
    with pytest.raises(C.ContextParallelError, match="softcap"):
        attention(_Module(), q, k, v, None, softcap=30.0)
    with pytest.raises(C.ContextParallelError, match="sinks"):
        attention(_Module(), q, k, v, None, sinks=torch.zeros(4))


def test_attention_refuses_an_odd_local_length(single):
    q, k, v = torch.randn(1, 4, 5, 8), torch.randn(1, 2, 5, 8), torch.randn(1, 2, 5, 8)
    with pytest.raises(C.ContextParallelError, match="two equal chunks"):
        single.attention(_Module(), q, k, v, None, 0.0, None)


def test_window_mask_follows_the_sliding_window_convention():
    """transformers: key k is visible from query q iff 0 <= q - k < window."""
    cp = C.ContextParallel(group=None, size=2, rank=1)
    mask = cp._window_mask(chunk=3, lo=2, hi=9, window=4, device="cpu")[0, 0]
    for i, q in enumerate(range(6, 9)):
        for j, k in enumerate(range(2, 9)):
            assert bool(mask[i, j]) == (0 <= q - k < 4), (q, k)


@pytest.mark.parametrize(
    "rank,window,expected",
    [
        (0, None, [(0, 3), (0, 12)]),  # chunks 0 and 3 of a 2-rank, 12-token layout
        (1, None, [(0, 6), (0, 9)]),
        (1, 2, [(2, 6), (5, 9)]),  # only the keys within the window of the chunk's first query
        (0, 100, [(0, 3), (0, 12)]),
    ],
)
def test_key_ranges(rank, window, expected):
    assert C.ContextParallel(group=None, size=2, rank=rank)._key_ranges(3, window) == expected


def test_gather_and_scatter_gradient_with_one_rank_are_identities():
    cp = C.ContextParallel(group=None, size=1, rank=0)
    x = torch.randn(2, 3, 4, 5)
    assert torch.equal(cp.gather(x), x)
    assert torch.equal(cp.scatter_gradient(x), x)


def test_recurrent_module_names_are_refused():
    model = _model("llama")
    model.model.layers[0].add_module("mamba", torch.nn.Linear(2, 2))
    with pytest.raises(ConfigError, match="recurrent"):
        C.check_model_support(model)


def test_supported_models_pass_the_check():
    for kind in ("llama", "qwen3_sliding", "gemma3", "qwen3_5"):
        C.check_model_support(_model(kind))


def test_registered_names_avoid_substrings_transformers_branches_on():
    for original in ("sdpa", "flash_attention_2", "eager"):
        name = C._registered_name(original)
        assert "flash" not in name and "sdpa" not in name
        assert C._registered_name(original) == name  # registered once


# ── configuration and mesh ─────────────────────────────────────────────────────


def test_config_validation_of_context_parallel():
    from palingenesis.config import Config

    c = Config()
    c.parallel.context_parallel = True
    c.validate()
    c.parallel.fsdp = False
    with pytest.raises(ConfigError, match="needs parallel.fsdp"):
        c.validate()
    c.parallel.fsdp = True
    for method in ("allgather", "ring", "ulysses"):
        c.parallel.cp_rotate_method = method
        c.validate()
    c.parallel.cp_rotate_method = "alltoall"
    with pytest.raises(ConfigError, match="allgather, ring, ulysses"):
        c.validate()
    c.parallel.cp_rotate_method = "allgather"
    c.parallel.cp_degree = -1
    with pytest.raises(ConfigError, match="cp_degree"):
        c.validate()


def test_cp_degree_must_divide_the_world():
    from palingenesis.config import ParallelConfig
    from palingenesis.distributed import build_mesh

    with pytest.raises(ConfigError, match="must divide"):
        build_mesh(4, ParallelConfig(context_parallel=True, cp_degree=3))
    assert build_mesh(1, ParallelConfig(context_parallel=True)) is None


# ── multi-process equivalence ──────────────────────────────────────────────────


def _model(kind: str):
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
    elif kind == "qwen3_sliding":
        from transformers import Qwen3Config, Qwen3ForCausalLM

        model = Qwen3ForCausalLM(
            Qwen3Config(
                **common,
                head_dim=8,
                use_sliding_window=True,
                sliding_window=5,
                layer_types=["sliding_attention", "full_attention"],
            )
        )
    elif kind == "gemma3":
        from transformers import Gemma3ForCausalLM, Gemma3TextConfig

        model = Gemma3ForCausalLM(
            Gemma3TextConfig(
                **common, head_dim=8, sliding_window=4, layer_types=["sliding_attention", "full_attention"]
            )
        )
    elif kind == "qwen3_5":  # Gated DeltaNet, full attention, Gated DeltaNet (grouped linear-attention heads)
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
        for layer in model.model.layers:  # slow decays: the state carries across chunk boundaries
            if hasattr(layer, "linear_attn"):
                with torch.no_grad():
                    layer.linear_attn.A_log.copy_(torch.empty_like(layer.linear_attn.A_log).uniform_(0.01, 0.1).log())
    else:
        raise ValueError(kind)
    model.config.use_cache = False
    return model


def _batch(seq_len: int):
    torch.manual_seed(1)
    ids = torch.randint(0, VOCAB, (2, seq_len))
    labels = ids.clone()
    labels[:, :3] = IGNORE  # a prompt
    labels[1, seq_len - 6 :] = IGNORE  # row 1 is right-padded
    return ids, labels


def _loss_sum(model, ids, labels, position_ids=None):
    from palingenesis.loss import chunked_cross_entropy_loss

    kwargs = {} if position_ids is None else {"position_ids": position_ids}
    hidden = model.model(input_ids=ids, **kwargs).last_hidden_state
    return chunked_cross_entropy_loss(hidden, labels, model.lm_head, num_chunks=2, global_valid_tokens=1.0)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _break(what: str):
    """Drop what the split linear attention takes from earlier chunks: the entering state or the halo."""
    if what == "state":
        real = C.incoming_states
        C.incoming_states = lambda states, blocks, dv: torch.zeros_like(real(states, blocks, dv))
    elif what == "halo":

        def local(self, conv, x, kernel_size):
            return torch.cat([conv(part) for part in x.chunk(2, dim=-1)], dim=-1)

        C.ContextParallel.causal_conv1d = local


def _worker(rank, world, kind, seq_len, fused, port, out, broken=None):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        from palingenesis.loss import shift_labels

        C.FUSED = fused
        if broken:
            _break(broken)
        model = _model(kind)
        C.route_attention(model, list(model.model.layers))
        cp = C.ContextParallel(dist.group.WORLD, world, rank)
        ids, labels = _batch(seq_len)
        labels = shift_labels(labels)
        local_ids, local_labels = cp.shard(ids), cp.shard(labels, IGNORE)
        cp.activate(seq_len)
        try:
            loss = _loss_sum(model, local_ids, local_labels, cp.position_ids(seq_len, ids.shape[0], "cpu"))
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
            Path(out).write_text(json.dumps({"loss": total.item(), "grads": grads}))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "kind,world,seq_len,fused",
    [
        ("llama", 2, 24, True),
        ("llama", 2, 24, False),  # every layer through SDPA under autograd
        ("llama", 4, 21, True),  # padded to 24 (a multiple of 2 x 4)
        ("llama", 4, 21, False),
        ("qwen3_sliding", 2, 22, True),
        ("qwen3_sliding", 3, 30, True),
        ("gemma3", 2, 20, True),
        ("qwen3_5", 2, 24, True),
        ("qwen3_5", 3, 30, True),
        ("qwen3_5", 4, 21, True),  # padded to 24: chunks of 3 tokens, the convolution's whole look-back
    ],
)
def test_context_parallel_matches_one_process(kind, world, seq_len, fused):
    ref, ref_grads = _reference(kind, seq_len)
    got = _spawn(world, kind, seq_len, fused)
    assert got["loss"] == pytest.approx(ref.item(), rel=1e-5)
    assert got["grads"].keys() == ref_grads.keys()
    for name, g in ref_grads.items():
        torch.testing.assert_close(torch.tensor(got["grads"][name]), g, rtol=1e-4, atol=1e-6, msg=name)


def _reference(kind: str, seq_len: int):
    from palingenesis.loss import shift_labels

    model = _model(kind)
    ids, labels = _batch(seq_len)
    ref = _loss_sum(model, ids, shift_labels(labels))
    ref.backward()
    return ref, {n: p.grad.flatten() for n, p in model.named_parameters()}


def _spawn(world: int, kind: str, seq_len: int, fused: bool, broken: str | None = None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out = f"{tmp}/result.json"
        mp.spawn(_worker, args=(world, kind, seq_len, fused, _free_port(), out, broken), nprocs=world, join=True)
        return json.loads(Path(out).read_text())


@pytest.mark.parametrize("broken", ["state", "halo"])
def test_dropping_what_earlier_chunks_pass_on_breaks_exactness(broken):
    """The exactness above rests on the state and the halo crossing ranks: without either, the loss and
    the linear-attention gradients move."""
    ref, ref_grads = _reference("qwen3_5", 24)
    got = _spawn(2, "qwen3_5", 24, True, broken)
    assert got["loss"] != pytest.approx(ref.item(), rel=1e-5)
    name = "model.layers.0.linear_attn.in_proj_qkv.weight"
    assert not torch.allclose(torch.tensor(got["grads"][name]), ref_grads[name], rtol=1e-4, atol=1e-6)

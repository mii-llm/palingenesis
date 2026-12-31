"""Repeat and stop unlikelihood on the normal training paths (chunked loss and plain logits).

Verifies:
1. Gradients match a full, unchunked calculation (CE + weight * sum(-log(1 - p(target)))),
   with and without packing, for both chunked (`hidden` + `lm_head`) and plain (`logits`) paths.
2. SeCO and the normal path give the same gradients and CE-only logged loss on the same batch.
3. With both weights at 0, nothing changes (gradients and logged loss are identical).
4. Two-process FSDP2 run where only one rank has targets finishes without hanging and matches
   single-process gradients (for both tied and untied embeddings, with both None and all-IGNORE).
5. End-to-end `train()` loop logs CE-only `train/loss` plus `train/repeat_p`, `train/repeat_targets`,
   `train/stop_p`, and `train/stop_targets`, with zero-target batches handled cleanly.
"""

from __future__ import annotations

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
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from palingenesis.config import Config
from palingenesis.logits import output_head
from palingenesis.loss import (
    IGNORE_INDEX,
    chunked_cross_entropy_loss,
    cross_entropy_loss,
    repeat_unlikelihood,
    shift_labels,
)
from palingenesis.packing import PackedBatch
from palingenesis.seco import chunkwise_forward_backward
from palingenesis.train import _get_hidden_states, train

VOCAB = 96


def _tiny(tie: bool = False, seed: int = 0):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=VOCAB,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            tie_word_embeddings=tie,
        )
    )
    model.config.use_cache = False
    model.config._attn_implementation = "sdpa"
    return model


def _unpacked_batch(batch: int = 2, seq: int = 32, seed: int = 1):
    torch.manual_seed(seed)
    ids = torch.randint(0, VOCAB, (batch, seq))
    labels = ids.clone()
    labels[:, :6] = IGNORE_INDEX
    mask = torch.ones_like(ids)
    repeat = torch.full_like(ids, IGNORE_INDEX)
    repeat[0, [8, 15, 16, 28]] = torch.tensor([3, 50, 7, 11])
    repeat[1, [10, 22]] = torch.tensor([19, 4])
    stop = torch.full_like(ids, IGNORE_INDEX)
    stop[0, [12, 30]] = torch.tensor([2, 41])
    return ids, labels, mask, repeat, stop


def _packed_batch(seed: int = 2):
    """Two rows, each packing two documents (16 tokens + 16 tokens) with boundary position_ids."""
    torch.manual_seed(seed)
    ids = torch.randint(0, VOCAB, (2, 32))
    labels = ids.clone()
    pos = torch.cat([torch.arange(16), torch.arange(16)]).unsqueeze(0).expand(2, -1).clone()
    labels[:, :4] = IGNORE_INDEX
    labels[:, 16:20] = IGNORE_INDEX
    repeat = torch.full_like(ids, IGNORE_INDEX)
    # Include a target right at a document boundary (pos 16 -> must be masked out by shift_labels!)
    repeat[0, [6, 15, 16, 25]] = torch.tensor([5, 12, 44, 9])
    repeat[1, [8, 22]] = torch.tensor([31, 17])
    stop = torch.full_like(ids, IGNORE_INDEX)
    stop[0, [14, 29]] = torch.tensor([1, 20])
    return ids, labels, pos, repeat, stop


def _full_reference(model, ids, labels, *, mask=None, pos=None, repeat=None, w_repeat=0.0, stop=None, w_stop=0.0):
    """Exact full-precision reference for CE + repeat_unlikelihood + stop_unlikelihood."""
    model.zero_grad()
    if pos is not None:
        # Run each document independently so attention never crosses document boundaries.
        B, S = ids.shape
        logits_parts = []
        for b in range(B):
            starts = (pos[b] == 0).nonzero(as_tuple=False).flatten().tolist()
            starts.append(S)
            row_logits = []
            for s, e in zip(starts[:-1], starts[1:]):
                row_logits.append(model(input_ids=ids[b : b + 1, s:e]).logits.double())
            logits_parts.append(torch.cat(row_logits, dim=1))
        logits = torch.cat(logits_parts, dim=0)
    else:
        logits = model(input_ids=ids, attention_mask=mask).logits.double()

    shifted_labels = shift_labels(labels, pos)
    denom = (shifted_labels != IGNORE_INDEX).sum().double()
    ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, VOCAB), shifted_labels.reshape(-1), ignore_index=IGNORE_INDEX, reduction="sum"
    )
    total = ce
    p_sums = []
    counts = []
    for raw, w in ((repeat, w_repeat), (stop, w_stop)):
        if raw is not None and w > 0:
            st = shift_labels(raw, pos)
            where = (st != IGNORE_INDEX).nonzero(as_tuple=True)
            p = torch.softmax(logits[where], -1).gather(-1, st[where].unsqueeze(-1)).squeeze(-1)
            total = total + w * -torch.log1p(-p.clamp(max=1 - 1e-6)).sum()
            p_sums.append(p.sum().item())
            counts.append(int(p.numel()))
        else:
            p_sums.append(0.0)
            counts.append(0)
    (total / denom).backward()
    grads = {n: q.grad.clone() for n, q in model.named_parameters() if q.grad is not None}
    return ce.item() / denom.item(), grads, p_sums, counts


def _max_rel_err(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
    assert a.keys() == b.keys()
    return max(((a[k].double() - b[k].double()).norm() / (b[k].double().norm() + 1e-12)).item() for k in a)


def _normal_step(
    model,
    ids,
    labels,
    *,
    mask=None,
    pos=None,
    flatten_packed: bool = False,
    chunked: bool = True,
    repeat=None,
    w_repeat: float = 0.0,
    stop=None,
    w_stop: float = 0.0,
):
    """Run the exact trainer normal path (chunked CE or plain logits + repeat_unlikelihood)."""
    model.zero_grad()
    shifted_labels = shift_labels(labels, pos)
    denom = float((shifted_labels != IGNORE_INDEX).sum().item())
    head = output_head(model)

    if pos is not None:
        packed = PackedBatch.build(ids, shifted_labels, pos, flatten_packed, "sdpa")
        fwd_ids, fwd_labels, fwd_kwargs = packed.input_ids, packed.labels, packed.forward_kwargs
    else:
        fwd_ids, fwd_labels, fwd_kwargs = ids, shifted_labels, {"attention_mask": mask}

    from palingenesis.seco import PACKED_VARLEN

    tok = PACKED_VARLEN.set(pos is not None and flatten_packed)
    try:
        if chunked:
            hidden = _get_hidden_states(model, fwd_ids, **fwd_kwargs)
            logits = None
            loss = chunked_cross_entropy_loss(hidden, fwd_labels, head, num_chunks=3, global_valid_tokens=denom)
        else:
            hidden = None
            logits = model(input_ids=fwd_ids, **fwd_kwargs).logits
            loss = cross_entropy_loss(logits, fwd_labels, denom)
    finally:
        PACKED_VARLEN.reset(tok)

    ce_logged = loss.detach().float().item()
    accum = [[0.0, 0], [0.0, 0]]
    for term_idx, (raw, w) in enumerate(((repeat, w_repeat), (stop, w_stop))):
        if w <= 0:
            continue
        shifted_t = shift_labels(raw, pos) if raw is not None else None
        pos_idx = (
            (shifted_t.reshape(-1) != IGNORE_INDEX).nonzero(as_tuple=False).flatten() if shifted_t is not None else None
        )
        loss = loss + repeat_unlikelihood(
            hidden,
            shifted_t,
            head,
            w / denom,
            accum[term_idx],
            logits=logits if hidden is None else None,
            positions=pos_idx,
            defer_stats=True,
        )
    loss.backward()
    grads = {n: q.grad.clone() for n, q in model.named_parameters() if q.grad is not None}
    stats = [(float(s[0]), s[1]) for s in accum]
    return ce_logged, grads, stats


@pytest.mark.parametrize("chunked", [True, False])
@pytest.mark.parametrize("tie", [False, True])
def test_repeat_unlikelihood_equals_full_backprop_unpacked(chunked, tie):
    """Normal chunked and plain paths match full unchunked backprop (gradients + CE-only loss + stats)."""
    w_repeat, w_stop = 5.0, 2.5
    ids, labels, mask, repeat, stop = _unpacked_batch()

    ref_ce, ref_grads, ref_p, ref_n = _full_reference(
        _tiny(tie), ids, labels, mask=mask, repeat=repeat, w_repeat=w_repeat, stop=stop, w_stop=w_stop
    )
    got_ce, got_grads, got_stats = _normal_step(
        _tiny(tie),
        ids,
        labels,
        mask=mask,
        chunked=chunked,
        repeat=repeat,
        w_repeat=w_repeat,
        stop=stop,
        w_stop=w_stop,
    )

    assert got_ce == pytest.approx(ref_ce, rel=1e-5)
    assert got_stats[0][1] == ref_n[0] and got_stats[0][0] == pytest.approx(ref_p[0], rel=1e-5)
    assert got_stats[1][1] == ref_n[1] and got_stats[1][0] == pytest.approx(ref_p[1], rel=1e-5)
    assert _max_rel_err(got_grads, ref_grads) < 1e-4

    # Confirm the unlikelihood terms actually changed the gradient relative to CE alone.
    _, plain_grads, _ = _normal_step(_tiny(tie), ids, labels, mask=mask, chunked=chunked)
    assert _max_rel_err(plain_grads, ref_grads) > 1e-3


@pytest.mark.parametrize("chunked", [True, False])
@pytest.mark.parametrize("flatten_packed", [True, False])
def test_repeat_unlikelihood_equals_full_backprop_packed(chunked, flatten_packed):
    """Packed rows (both flattened varlen and unflattened) shift targets per document like labels."""
    w_repeat, w_stop = 4.0, 3.0
    ids, labels, pos, repeat, stop = _packed_batch()

    ref_ce, ref_grads, ref_p, ref_n = _full_reference(
        _tiny(), ids, labels, pos=pos, repeat=repeat, w_repeat=w_repeat, stop=stop, w_stop=w_stop
    )
    # Position 16 is a document start (pos == 0), so shift_labels masks it out: 5 of 6 repeat targets survive.
    assert ref_n == [5, 2]

    got_ce, got_grads, got_stats = _normal_step(
        _tiny(),
        ids,
        labels,
        pos=pos,
        flatten_packed=flatten_packed,
        chunked=chunked,
        repeat=repeat,
        w_repeat=w_repeat,
        stop=stop,
        w_stop=w_stop,
    )

    assert got_ce == pytest.approx(ref_ce, rel=1e-5)
    assert got_stats[0][1] == ref_n[0] and got_stats[0][0] == pytest.approx(ref_p[0], rel=1e-5)
    assert got_stats[1][1] == ref_n[1] and got_stats[1][0] == pytest.approx(ref_p[1], rel=1e-5)
    assert _max_rel_err(got_grads, ref_grads) < 1e-4


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("chunked", [True, False])
def test_seco_and_normal_path_give_same_gradients(packed, chunked):
    """SeCO (`chunkwise`) and the normal path give identical gradients and CE-only logged loss."""
    w_repeat, w_stop = 6.0, 2.0
    if packed:
        ids, labels, pos, repeat, stop = _packed_batch()
        mask = None
    else:
        ids, labels, mask, repeat, stop = _unpacked_batch()
        pos = None

    m_seco = _tiny()
    m_seco.zero_grad()
    seco_res = chunkwise_forward_backward(
        m_seco,
        ids,
        labels,
        chunk_size=16,
        position_ids=pos,
        unlikely=[(repeat, w_repeat), (stop, w_stop)],
    )
    seco_grads = {n: q.grad.clone() for n, q in m_seco.named_parameters() if q.grad is not None}

    got_ce, got_grads, got_stats = _normal_step(
        _tiny(),
        ids,
        labels,
        mask=mask,
        pos=pos,
        flatten_packed=packed,
        chunked=chunked,
        repeat=repeat,
        w_repeat=w_repeat,
        stop=stop,
        w_stop=w_stop,
    )

    assert got_ce == pytest.approx(seco_res.loss, rel=1e-5)
    assert got_stats[0][1] == seco_res.unlikely_n[0]
    assert got_stats[1][1] == seco_res.unlikely_n[1]
    assert got_stats[0][0] == pytest.approx(seco_res.unlikely_p[0], rel=1e-5)
    assert got_stats[1][0] == pytest.approx(seco_res.unlikely_p[1], rel=1e-5)
    assert _max_rel_err(got_grads, seco_grads) < 1e-4


@pytest.mark.parametrize("chunked", [True, False])
def test_zero_weights_change_nothing(chunked):
    """With both weights at 0, targets in the batch leave loss, stats, and gradients unchanged."""
    ids, labels, mask, repeat, stop = _unpacked_batch()

    base_ce, base_grads, base_stats = _normal_step(_tiny(), ids, labels, mask=mask, chunked=chunked)
    zero_ce, zero_grads, zero_stats = _normal_step(
        _tiny(), ids, labels, mask=mask, chunked=chunked, repeat=repeat, w_repeat=0.0, stop=stop, w_stop=0.0
    )

    assert zero_ce == base_ce
    assert zero_stats == base_stats == [(0.0, 0), (0.0, 0)]
    for k in base_grads:
        torch.testing.assert_close(zero_grads[k], base_grads[k], rtol=0, atol=0)


# ── Two-process FSDP2 test: only one rank has targets ─────────────────────────


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _full_grads(model) -> dict[str, list]:
    from palingenesis.checkpoint import hf_state_dict

    grads = {}
    for name, p in model.named_parameters():
        g = p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad
        grads[name] = g.flatten().tolist()
    return hf_state_dict(grads)


def _fsdp_asymmetric_worker(rank, world_size, port, tie, out):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        from torch.distributed.device_mesh import init_device_mesh

        from palingenesis.config import ParallelConfig
        from palingenesis.distributed import apply_fsdp

        model = apply_fsdp(
            _tiny(tie), init_device_mesh("cpu", (world_size,), mesh_dim_names=("dp",)), ParallelConfig(), bf16=False
        )
        ids, labels, mask, repeat, stop = _unpacked_batch(batch=4, seq=32, seed=7)
        # Keep targets ONLY on rank 0 (rows 0..1). Rank 1 gets None for repeat and all-IGNORE for stop.
        repeat[2:] = IGNORE_INDEX
        stop[2:] = IGNORE_INDEX
        w_repeat, w_stop = 5.0, 3.0

        denom = float((shift_labels(labels) != IGNORE_INDEX).sum().item())
        rows = slice(rank * 2, rank * 2 + 2)
        local_ids = ids[rows]
        local_labels = shift_labels(labels[rows])
        local_mask = mask[rows]
        local_repeat = shift_labels(repeat[rows]) if rank == 0 else None
        local_stop = shift_labels(stop[rows])  # all IGNORE_INDEX on rank 1

        head = output_head(model)
        hidden = _get_hidden_states(model, local_ids, local_mask)
        ce_loss = chunked_cross_entropy_loss(hidden, local_labels, head, num_chunks=3, global_valid_tokens=denom)
        accum = [[0.0, 0], [0.0, 0]]
        loss = ce_loss
        for idx, (t, w) in enumerate(((local_repeat, w_repeat), (local_stop, w_stop))):
            loss = loss + repeat_unlikelihood(
                hidden,
                t,
                head,
                w / denom,
                accum[idx],
                sync_head=True,
                defer_stats=True,
            )
        loss.backward()

        total_ce = ce_loss.detach().float().clone()
        dist.all_reduce(total_ce)
        stats = torch.tensor(
            [float(accum[0][0]), float(accum[0][1]), float(accum[1][0]), float(accum[1][1])], dtype=torch.float64
        )
        dist.all_reduce(stats)
        grads = _full_grads(model)
        if rank == 0:
            Path(out).write_text(json.dumps({"ce": total_ce.item(), "stats": stats.tolist(), "grads": grads}))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("tie", [False, True])
def test_fsdp_one_rank_with_targets_does_not_hang_and_matches_single_process(tie):
    """Two-process FSDP2 where rank 0 has targets and rank 1 has None / all-IGNORE finishes and matches."""
    ids, labels, mask, repeat, stop = _unpacked_batch(batch=4, seq=32, seed=7)
    repeat[2:] = IGNORE_INDEX
    stop[2:] = IGNORE_INDEX
    w_repeat, w_stop = 5.0, 3.0

    ref_model = _tiny(tie)
    ref_ce, ref_grads, ref_p, ref_n = _full_reference(
        ref_model, ids, labels, mask=mask, repeat=repeat, w_repeat=w_repeat, stop=stop, w_stop=w_stop
    )

    with tempfile.TemporaryDirectory() as tmp:
        out = f"{tmp}/result.json"
        mp.spawn(_fsdp_asymmetric_worker, args=(2, _free_port(), tie, out), nprocs=2, join=True)
        got = json.loads(Path(out).read_text())

    assert got["ce"] == pytest.approx(ref_ce, rel=1e-5)
    assert got["stats"][1] == ref_n[0] and got["stats"][0] == pytest.approx(ref_p[0], rel=1e-5)
    assert got["stats"][3] == ref_n[1] and got["stats"][2] == pytest.approx(ref_p[1], rel=1e-5)
    assert got["grads"].keys() == ref_grads.keys()
    for name in ref_grads:
        torch.testing.assert_close(
            torch.tensor(got["grads"][name]), ref_grads[name].flatten(), rtol=1e-4, atol=1e-5, msg=name
        )


# ── Composition with gated SFT objectives (BV-SFT, DEFT, DFT, InfoSFT, CADFT) & pre_rl ─


def _gated_reference(
    model,
    objective: str,
    ids,
    labels,
    *,
    mask=None,
    pos=None,
    repeat=None,
    w_repeat: float = 0.0,
    stop=None,
    w_stop: float = 0.0,
    ref_model=None,
):
    """Exact full-precision reference for gated/pre_rl objective + repeat/stop unlikelihood."""
    from palingenesis.plugins import (
        bv_sft_loss,
        cadft_loss,
        deft_loss,
        dft_loss,
        infosft_weighted_loss,
        pre_rl_loss,
    )

    model.zero_grad()
    if pos is not None:
        B, S = ids.shape
        logits_parts = []
        for b in range(B):
            starts = (pos[b] == 0).nonzero(as_tuple=False).flatten().tolist()
            starts.append(S)
            row_logits = []
            for s, e in zip(starts[:-1], starts[1:]):
                row_logits.append(model(input_ids=ids[b : b + 1, s:e]).logits.double())
            logits_parts.append(torch.cat(row_logits, dim=1))
        logits = torch.cat(logits_parts, dim=0)
    else:
        logits = model(input_ids=ids, attention_mask=mask).logits.double()

    shifted_labels = shift_labels(labels, pos)
    denom = float((shifted_labels != IGNORE_INDEX).sum().item())

    if objective == "bv_sft":
        primary = bv_sft_loss(logits, shifted_labels, gamma=0.5) / denom
    elif objective == "dft":
        primary = dft_loss(logits, shifted_labels) / denom
    elif objective == "deft":
        primary = deft_loss(logits, shifted_labels) / denom
    elif objective == "info_sft":
        primary = infosft_weighted_loss(logits, shifted_labels) / denom
    elif objective == "cadft":
        primary = cadft_loss(logits, shifted_labels, beta=1.0) / denom
    elif objective == "pre_rl":
        assert ref_model is not None
        with torch.no_grad():
            ref_logits = ref_model(input_ids=ids, attention_mask=mask).logits.double()
        primary = pre_rl_loss(logits, shifted_labels, ref_logits, entropy_coeff=0.01, kl_coeff=0.05)
    else:
        raise ValueError(objective)

    total = primary
    p_sums = []
    counts = []
    for raw, w in ((repeat, w_repeat), (stop, w_stop)):
        if raw is not None and w > 0:
            st = shift_labels(raw, pos)
            where = (st != IGNORE_INDEX).nonzero(as_tuple=True)
            p = torch.softmax(logits[where], -1).gather(-1, st[where].unsqueeze(-1)).squeeze(-1)
            total = total + (w / denom) * -torch.log1p(-p.clamp(max=1 - 1e-6)).sum()
            p_sums.append(p.sum().item())
            counts.append(int(p.numel()))
        else:
            p_sums.append(0.0)
            counts.append(0)
    total.backward()
    grads = {n: q.grad.clone() for n, q in model.named_parameters() if q.grad is not None}
    return primary.detach().item(), grads, p_sums, counts


def _gated_step(
    model,
    objective: str,
    ids,
    labels,
    *,
    mask=None,
    pos=None,
    flatten_packed: bool = False,
    chunked: bool = True,
    repeat=None,
    w_repeat: float = 0.0,
    stop=None,
    w_stop: float = 0.0,
    ref_model=None,
):
    """Run the trainer gated/pre_rl path (chunked or plain logits) composed with repeat_unlikelihood."""
    from palingenesis.plugins import (
        bv_sft_loss,
        cadft_loss,
        chunked_gated_loss,
        deft_loss,
        dft_loss,
        infosft_weighted_loss,
        pre_rl_loss,
    )
    from palingenesis.seco import PACKED_VARLEN

    model.zero_grad()
    shifted_labels = shift_labels(labels, pos)
    denom = float((shifted_labels != IGNORE_INDEX).sum().item())
    head = output_head(model)

    if pos is not None:
        packed = PackedBatch.build(ids, shifted_labels, pos, flatten_packed, "sdpa")
        fwd_ids, fwd_labels, fwd_kwargs = packed.input_ids, packed.labels, packed.forward_kwargs
    else:
        fwd_ids, fwd_labels, fwd_kwargs = ids, shifted_labels, {"attention_mask": mask}

    tok = PACKED_VARLEN.set(pos is not None and flatten_packed)
    try:
        if chunked and objective != "pre_rl":
            hidden = _get_hidden_states(model, fwd_ids, **fwd_kwargs)
            logits = None
            rows = torch.nonzero(fwd_labels.reshape(-1) != IGNORE_INDEX).flatten() if objective != "cadft" else None
            loss = chunked_gated_loss(
                hidden,
                fwd_labels,
                head,
                objective,
                num_chunks=3,
                global_valid_tokens=denom,
                bv_sft_gamma=0.5,
                rows=rows,
            )
        else:
            hidden = None
            logits = model(input_ids=fwd_ids, **fwd_kwargs).logits
            if objective == "bv_sft":
                loss = bv_sft_loss(logits, fwd_labels, gamma=0.5) / denom
            elif objective == "dft":
                loss = dft_loss(logits, fwd_labels) / denom
            elif objective == "deft":
                loss = deft_loss(logits, fwd_labels) / denom
            elif objective == "info_sft":
                loss = infosft_weighted_loss(logits, fwd_labels) / denom
            elif objective == "cadft":
                loss = cadft_loss(logits, fwd_labels, beta=1.0) / denom
            elif objective == "pre_rl":
                assert ref_model is not None
                with torch.no_grad():
                    ref_logits = ref_model(input_ids=fwd_ids, **fwd_kwargs).logits
                loss = pre_rl_loss(logits, fwd_labels, ref_logits, entropy_coeff=0.01, kl_coeff=0.05)
            else:
                raise ValueError(objective)
    finally:
        PACKED_VARLEN.reset(tok)

    primary_logged = loss.detach().float().item()
    accum = [[0.0, 0], [0.0, 0]]
    for term_idx, (raw, w) in enumerate(((repeat, w_repeat), (stop, w_stop))):
        if w <= 0:
            continue
        shifted_t = shift_labels(raw, pos) if raw is not None else None
        pos_idx = (
            (shifted_t.reshape(-1) != IGNORE_INDEX).nonzero(as_tuple=False).flatten() if shifted_t is not None else None
        )
        loss = loss + repeat_unlikelihood(
            hidden,
            shifted_t,
            head,
            w / denom,
            accum[term_idx],
            logits=logits if hidden is None else None,
            positions=pos_idx,
            defer_stats=True,
        )
    loss.backward()
    grads = {n: q.grad.clone() for n, q in model.named_parameters() if q.grad is not None}
    stats = [(float(s[0]), s[1]) for s in accum]
    return primary_logged, grads, stats


@pytest.mark.parametrize("objective", ["bv_sft", "dft", "deft", "info_sft", "cadft"])
@pytest.mark.parametrize("chunked", [True, False])
def test_gated_objectives_with_unlikelihood_match_full_backprop(objective, chunked):
    """Every gated SFT objective composes with repeat/stop unlikelihood (chunked & plain) with exact gradients."""
    w_repeat, w_stop = 5.0, 2.5
    ids, labels, mask, repeat, stop = _unpacked_batch()

    ref_loss, ref_grads, ref_p, ref_n = _gated_reference(
        _tiny(tie=False), objective, ids, labels, mask=mask, repeat=repeat, w_repeat=w_repeat, stop=stop, w_stop=w_stop
    )
    got_loss, got_grads, got_stats = _gated_step(
        _tiny(tie=False),
        objective,
        ids,
        labels,
        mask=mask,
        chunked=chunked,
        repeat=repeat,
        w_repeat=w_repeat,
        stop=stop,
        w_stop=w_stop,
    )

    assert got_loss == pytest.approx(ref_loss, rel=1e-4)
    assert got_stats[0][1] == ref_n[0] and got_stats[0][0] == pytest.approx(ref_p[0], rel=1e-5)
    assert got_stats[1][1] == ref_n[1] and got_stats[1][0] == pytest.approx(ref_p[1], rel=1e-5)
    assert _max_rel_err(got_grads, ref_grads) < 1e-4

    # Verify unlikelihood actually changes the gradient relative to the gated objective alone.
    _, base_grads, _ = _gated_step(_tiny(tie=False), objective, ids, labels, mask=mask, chunked=chunked)
    assert _max_rel_err(base_grads, ref_grads) > 1e-3


@pytest.mark.parametrize("chunked", [True, False])
@pytest.mark.parametrize("tie", [False, True])
@pytest.mark.parametrize("freeze_emb", [False, True])
def test_bv_sft_with_unlikelihood_packed_and_frozen_embeddings(chunked, tie, freeze_emb):
    """BV-SFT + unlikelihood on flattened packed batches with tied/untied and frozen/unfrozen embeddings."""
    w_repeat, w_stop = 4.0, 3.0
    ids, labels, pos, repeat, stop = _packed_batch()

    def _make():
        m = _tiny(tie=tie)
        if freeze_emb:
            m.get_input_embeddings().requires_grad_(False)
            m.get_output_embeddings().requires_grad_(False)
        return m

    ref_loss, ref_grads, ref_p, ref_n = _gated_reference(
        _make(), "bv_sft", ids, labels, pos=pos, repeat=repeat, w_repeat=w_repeat, stop=stop, w_stop=w_stop
    )
    got_loss, got_grads, got_stats = _gated_step(
        _make(),
        "bv_sft",
        ids,
        labels,
        pos=pos,
        flatten_packed=True,
        chunked=chunked,
        repeat=repeat,
        w_repeat=w_repeat,
        stop=stop,
        w_stop=w_stop,
    )

    assert got_loss == pytest.approx(ref_loss, rel=1e-4)
    assert got_stats[0][1] == ref_n[0] == 5 and got_stats[0][0] == pytest.approx(ref_p[0], rel=1e-5)
    assert got_stats[1][1] == ref_n[1] == 2 and got_stats[1][0] == pytest.approx(ref_p[1], rel=1e-5)
    if freeze_emb:
        assert "model.embed_tokens.weight" not in got_grads
        assert "lm_head.weight" not in got_grads
    assert _max_rel_err(got_grads, ref_grads) < 1e-4


def test_pre_rl_with_unlikelihood_matches_full_backprop():
    """plugins.pre_rl composes with repeat/stop unlikelihood with exact gradients."""
    w_repeat, w_stop = 5.0, 2.5
    ids, labels, mask, repeat, stop = _unpacked_batch()
    ref_anchor = _tiny(seed=99)

    ref_loss, ref_grads, ref_p, ref_n = _gated_reference(
        _tiny(seed=0),
        "pre_rl",
        ids,
        labels,
        mask=mask,
        repeat=repeat,
        w_repeat=w_repeat,
        stop=stop,
        w_stop=w_stop,
        ref_model=ref_anchor,
    )
    got_loss, got_grads, got_stats = _gated_step(
        _tiny(seed=0),
        "pre_rl",
        ids,
        labels,
        mask=mask,
        chunked=False,
        repeat=repeat,
        w_repeat=w_repeat,
        stop=stop,
        w_stop=w_stop,
        ref_model=ref_anchor,
    )

    assert got_loss == pytest.approx(ref_loss, rel=1e-4)
    assert got_stats[0][1] == ref_n[0] and got_stats[0][0] == pytest.approx(ref_p[0], rel=1e-5)
    assert got_stats[1][1] == ref_n[1] and got_stats[1][0] == pytest.approx(ref_p[1], rel=1e-5)
    assert _max_rel_err(got_grads, ref_grads) < 1e-4


def _fsdp_bv_sft_asymmetric_worker(rank, world_size, port, tie, out):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        from torch.distributed.device_mesh import init_device_mesh

        from palingenesis.config import ParallelConfig
        from palingenesis.distributed import apply_fsdp
        from palingenesis.plugins import chunked_gated_loss

        model = apply_fsdp(
            _tiny(tie), init_device_mesh("cpu", (world_size,), mesh_dim_names=("dp",)), ParallelConfig(), bf16=False
        )
        ids, labels, mask, repeat, stop = _unpacked_batch(batch=4, seq=32, seed=7)
        repeat[2:] = IGNORE_INDEX
        stop[2:] = IGNORE_INDEX
        w_repeat, w_stop = 5.0, 3.0

        denom = float((shift_labels(labels) != IGNORE_INDEX).sum().item())
        rows = slice(rank * 2, rank * 2 + 2)
        local_ids = ids[rows]
        local_labels = shift_labels(labels[rows])
        local_mask = mask[rows]
        local_repeat = shift_labels(repeat[rows]) if rank == 0 else None
        local_stop = shift_labels(stop[rows])

        head = output_head(model)
        hidden = _get_hidden_states(model, local_ids, local_mask)
        # Note: bv_sft normalizes gate mean per micro-batch (per rank), matching independent rank micro-batches.
        gated = chunked_gated_loss(
            hidden, local_labels, head, "bv_sft", num_chunks=3, global_valid_tokens=denom, bv_sft_gamma=0.5
        )
        accum = [[0.0, 0], [0.0, 0]]
        loss = gated
        for idx, (t, w) in enumerate(((local_repeat, w_repeat), (local_stop, w_stop))):
            loss = loss + repeat_unlikelihood(hidden, t, head, w / denom, accum[idx], sync_head=True, defer_stats=True)
        loss.backward()

        total_gated = gated.detach().float().clone()
        dist.all_reduce(total_gated)
        stats = torch.tensor(
            [float(accum[0][0]), float(accum[0][1]), float(accum[1][0]), float(accum[1][1])], dtype=torch.float64
        )
        dist.all_reduce(stats)
        grads = _full_grads(model)
        if rank == 0:
            Path(out).write_text(json.dumps({"loss": total_gated.item(), "stats": stats.tolist(), "grads": grads}))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("tie", [False, True])
def test_fsdp_bv_sft_with_unlikelihood_asymmetric_ranks(tie):
    """Two-process FSDP2 with chunked BV-SFT + unlikelihood (only rank 0 has targets) finishes and matches."""
    ids, labels, mask, repeat, stop = _unpacked_batch(batch=4, seq=32, seed=7)
    repeat[2:] = IGNORE_INDEX
    stop[2:] = IGNORE_INDEX
    w_repeat, w_stop = 5.0, 3.0

    # Single-process reference summing the two per-rank micro-batches (same per-microbatch bv_sft normalization)
    denom = float((shift_labels(labels) != IGNORE_INDEX).sum().item())
    ref_model = _tiny(tie)
    ref_model.zero_grad()
    ref_loss_sum = 0.0
    from palingenesis.plugins import bv_sft_loss

    for r in (0, 1):
        sl = slice(r * 2, r * 2 + 2)
        logits = ref_model(input_ids=ids[sl], attention_mask=mask[sl]).logits.double()
        slbl = shift_labels(labels[sl])
        p_loss = bv_sft_loss(logits, slbl, gamma=0.5) / denom
        ref_loss_sum += p_loss.detach().item()
        tot = p_loss
        for raw, w in ((repeat[sl], w_repeat), (stop[sl], w_stop)):
            st = shift_labels(raw)
            where = (st != IGNORE_INDEX).nonzero(as_tuple=True)
            if where[0].numel() > 0:
                p = torch.softmax(logits[where], -1).gather(-1, st[where].unsqueeze(-1)).squeeze(-1)
                tot = tot + (w / denom) * -torch.log1p(-p.clamp(max=1 - 1e-6)).sum()
        tot.backward()
    ref_grads = {n: q.grad.clone() for n, q in ref_model.named_parameters() if q.grad is not None}

    with tempfile.TemporaryDirectory() as tmp:
        out = f"{tmp}/result.json"
        mp.spawn(_fsdp_bv_sft_asymmetric_worker, args=(2, _free_port(), tie, out), nprocs=2, join=True)
        got = json.loads(Path(out).read_text())

    assert got["loss"] == pytest.approx(ref_loss_sum, rel=1e-4)
    assert got["stats"][1] == 6 and got["stats"][3] == 2
    assert got["grads"].keys() == ref_grads.keys()
    for name in ref_grads:
        torch.testing.assert_close(
            torch.tensor(got["grads"][name]), ref_grads[name].flatten(), rtol=1e-4, atol=1e-5, msg=name
        )


# ── End-to-end trainer integration (chunked, plain, and zero-weight baseline) ─


class _ToyTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    pad_token = "<pad>"
    eos_token = "<eos>"

    def __len__(self):
        return VOCAB

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("chunked_loss", [True, False])
def test_trainer_logs_ce_only_and_unlikelihood_metrics(tmp_path, monkeypatch, chunked_loss):
    """End-to-end `train()` with repeat/stop unlikelihood logs CE-only train/loss and train/{repeat,stop}_{p,targets}."""
    import palingenesis.train as train_mod
    from palingenesis.hooks import TrainerPlugin

    model_dir = tmp_path / "tiny_model"
    _tiny(seed=0).save_pretrained(model_dir)

    ids, labels, mask, repeat, stop = _unpacked_batch(batch=2, seq=32, seed=11)
    b1 = {
        "input_ids": ids,
        "labels": labels,
        "attention_mask": mask,
        "repeat_targets": repeat,
        "stop_targets": stop,
    }
    # Second micro-batch has no targets at all (exercises both GA=2 accumulation and target-free batches)
    b2 = {
        "input_ids": ids.clone(),
        "labels": labels.clone(),
        "attention_mask": mask.clone(),
    }

    monkeypatch.setattr(train_mod, "build_dataloader", lambda *a, **kw: DataLoader([b1, b2], batch_size=None))

    class _CaptureWeights(TrainerPlugin):
        def __init__(self):
            self.weights = {}

        def on_train_end(self, model, ctx):
            self.weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def _run(w_repeat: float, w_stop: float, sub: str):
        cfg = Config()
        cfg.model.name_or_path = str(model_dir)
        cfg.model.torch_dtype = "float32"
        cfg.model.compile = False
        cfg.model.attn_implementation = "sdpa"
        cfg.train.bf16 = False
        cfg.train.max_steps = 1
        cfg.train.per_device_batch_size = 2
        cfg.train.gradient_accumulation_steps = 2
        cfg.train.logging_steps = 1
        cfg.train.save_steps = 0
        cfg.train.learning_rate = 1e-3
        cfg.train.output_dir = str(tmp_path / sub)
        cfg.memory.chunked_loss = chunked_loss
        cfg.memory.seco = False
        cfg.data.repeat_unlikelihood = w_repeat
        cfg.data.stop_unlikelihood = w_stop
        cap = _CaptureWeights()
        res = train(
            cfg,
            plugins=[cap],
            data=[{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}],
            tokenizer=_ToyTokenizer(),
        )
        return res, cap.weights

    base_res, base_weights = _run(0.0, 0.0, "base")
    unl_res, unl_weights = _run(5.0, 2.5, "unl")

    # Logged train/loss is CE alone: step 1 sees the exact same initial weights, so train/loss must match.
    assert unl_res.metrics["train/loss"] == pytest.approx(base_res.metrics["train/loss"], rel=1e-5)
    assert "train/repeat_p" not in base_res.metrics and "train/stop_p" not in base_res.metrics
    assert unl_res.metrics["train/repeat_targets"] == 6
    assert unl_res.metrics["train/stop_targets"] == 2
    assert 0.0 < unl_res.metrics["train/repeat_p"] < 1.0
    assert 0.0 < unl_res.metrics["train/stop_p"] < 1.0

    # Updated weights must differ because the unlikelihood gradient entered the optimizer step.
    max_diff = max((base_weights[k] - unl_weights[k]).abs().max().item() for k in base_weights)
    assert max_diff > 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_in_place_weight_grad_ga2_matches_full_backprop():
    """On CUDA with GA=2 and in_place_weight_grad=True + bf16 autocast, lm_head.weight.grad matches full backprop."""
    device = torch.device("cuda")
    w_repeat, w_stop = 5.0, 2.5
    b1 = _unpacked_batch(batch=2, seq=32, seed=21)
    b2 = _unpacked_batch(batch=2, seq=32, seed=22)

    # Full float32 reference summed across both micro-batches (shared denominator)
    denom = float(
        (shift_labels(b1[1]) != IGNORE_INDEX).sum().item() + (shift_labels(b2[1]) != IGNORE_INDEX).sum().item()
    )
    ref = _tiny(tie=False, seed=0).to(device)
    ref.zero_grad()
    for ids, labels, mask, repeat, stop in (b1, b2):
        ids, labels, mask, repeat, stop = (t.to(device) for t in (ids, labels, mask, repeat, stop))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = ref(input_ids=ids, attention_mask=mask).logits.float()
            sl = shift_labels(labels)
            ce = torch.nn.functional.cross_entropy(
                logits.reshape(-1, VOCAB), sl.reshape(-1), ignore_index=IGNORE_INDEX, reduction="sum"
            )
            loss = ce / denom
            for raw, w in ((repeat, w_repeat), (stop, w_stop)):
                st = shift_labels(raw)
                where = (st != IGNORE_INDEX).nonzero(as_tuple=True)
                p = torch.softmax(logits[where], -1).gather(-1, st[where].unsqueeze(-1)).squeeze(-1)
                loss = loss + (w / denom) * -torch.log1p(-p.clamp(max=1 - 1e-6)).sum()
        loss.backward()
    ref_grads = {n: q.grad.clone() for n, q in ref.named_parameters() if q.grad is not None}

    # Chunked path with in_place_weight_grad=True + bf16 autocast on fp32 weights
    got = _tiny(tie=False, seed=0).to(device)
    got.zero_grad()
    head = output_head(got)
    for ids, labels, mask, repeat, stop in (b1, b2):
        ids_g, labels_g, mask_g, repeat_g, stop_g = (t.to(device) for t in (ids, labels, mask, repeat, stop))
        sl_g = shift_labels(labels_g)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hidden = _get_hidden_states(got, ids_g, mask_g)
            loss = chunked_cross_entropy_loss(
                hidden, sl_g, head, num_chunks=2, global_valid_tokens=denom, in_place_weight_grad=True
            )
            for raw_cpu, raw_g, w in ((repeat, repeat_g, w_repeat), (stop, stop_g, w_stop)):
                pos_cpu = (shift_labels(raw_cpu).reshape(-1) != IGNORE_INDEX).nonzero(as_tuple=False).flatten()
                loss = loss + repeat_unlikelihood(
                    hidden,
                    shift_labels(raw_g),
                    head,
                    w / denom,
                    positions=pos_cpu.to(device, non_blocking=True),
                    defer_stats=True,
                )
        loss.backward()
    got_grads = {n: q.grad.clone() for n, q in got.named_parameters() if q.grad is not None}

    assert _max_rel_err(got_grads, ref_grads) < 2e-2  # bf16 autocast tolerance
    torch.testing.assert_close(got_grads["lm_head.weight"], ref_grads["lm_head.weight"], rtol=2e-2, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("chunked_loss", [True, False])
def test_trainer_bv_sft_composed_with_unlikelihood_and_freeze_embeddings(tmp_path, monkeypatch, chunked_loss):
    """End-to-end `train()` composes plugins.bv_sft + repeat/stop_unlikelihood + freeze_embeddings cleanly."""
    import palingenesis.train as train_mod
    from palingenesis.hooks import TrainerPlugin

    model_dir = tmp_path / "tiny_model"
    init_model = _tiny(tie=True, seed=0)
    init_emb = init_model.model.embed_tokens.weight.detach().clone()
    init_model.save_pretrained(model_dir)

    ids, labels, mask, repeat, stop = _unpacked_batch(batch=2, seq=32, seed=11)
    b1 = {
        "input_ids": ids,
        "labels": labels,
        "attention_mask": mask,
        "repeat_targets": repeat,
        "stop_targets": stop,
    }
    b2 = {
        "input_ids": ids.clone(),
        "labels": labels.clone(),
        "attention_mask": mask.clone(),
    }

    monkeypatch.setattr(train_mod, "build_dataloader", lambda *a, **kw: DataLoader([b1, b2], batch_size=None))

    class _CaptureWeights(TrainerPlugin):
        def __init__(self):
            self.weights = {}

        def on_train_end(self, model, ctx):
            self.weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def _run(w_repeat: float, w_stop: float, sub: str):
        cfg = Config()
        cfg.model.name_or_path = str(model_dir)
        cfg.model.torch_dtype = "float32"
        cfg.model.compile = False
        cfg.model.attn_implementation = "sdpa"
        cfg.train.bf16 = False
        cfg.train.max_steps = 1
        cfg.train.per_device_batch_size = 2
        cfg.train.gradient_accumulation_steps = 2
        cfg.train.logging_steps = 1
        cfg.train.save_steps = 0
        cfg.train.learning_rate = 1e-3
        cfg.train.freeze_embeddings = True
        cfg.train.output_dir = str(tmp_path / sub)
        cfg.memory.chunked_loss = chunked_loss
        cfg.memory.seco = False
        cfg.plugins.bv_sft = True
        cfg.plugins.bv_sft_gamma = 0.5
        cfg.data.repeat_unlikelihood = w_repeat
        cfg.data.stop_unlikelihood = w_stop
        cap = _CaptureWeights()
        res = train(
            cfg,
            plugins=[cap],
            data=[{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}],
            tokenizer=_ToyTokenizer(),
        )
        return res, cap.weights

    base_res, base_weights = _run(0.0, 0.0, "bv_base")
    comp_res, comp_weights = _run(5.0, 2.5, "bv_comp")

    # Step 1 logged train/loss is pure BV-SFT (before adding unlikelihood), so it matches the w=0 baseline.
    assert comp_res.metrics["train/loss"] == pytest.approx(base_res.metrics["train/loss"], rel=1e-5)
    if chunked_loss:
        assert "train/ce_loss" in comp_res.metrics
        assert comp_res.metrics["train/token_gate"] == pytest.approx(1.0, abs=1e-3)
    assert comp_res.metrics["train/repeat_targets"] == 6
    assert comp_res.metrics["train/stop_targets"] == 2
    assert 0.0 < comp_res.metrics["train/repeat_p"] < 1.0
    assert 0.0 < comp_res.metrics["train/stop_p"] < 1.0

    # Embeddings & tied head stayed bit-exact frozen, while trunk moved differently from BV-SFT alone.
    torch.testing.assert_close(comp_weights["model.embed_tokens.weight"], init_emb, rtol=0, atol=0)
    torch.testing.assert_close(comp_weights["lm_head.weight"], init_emb, rtol=0, atol=0)
    trunk_diff = max(
        (base_weights[k] - comp_weights[k]).abs().max().item()
        for k in base_weights
        if "embed_tokens" not in k and "lm_head" not in k
    )
    assert trunk_diff > 1e-5

"""Gradient accumulation in the trainer's loop (on the CPU): exact token-weighted equivalence and window behavior."""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))

import distill_helpers as H  # noqa: E402


def _write_imbalanced_rows(path: Path) -> Path:
    """Four SFT examples with wildly different supervised assistant lengths (40x skew)."""
    rows = [
        {"messages": [{"role": "user", "content": "a b c d e f g h"}, {"role": "assistant", "content": "x"}]},
        {"messages": [{"role": "user", "content": "p q r s"}, {"role": "assistant", "content": "a b c d"}]},
        {
            "messages": [
                {"role": "user", "content": "m n"},
                {"role": "assistant", "content": " ".join(["tok"] * 24)},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "u"},
                {"role": "assistant", "content": " ".join(["long"] * 64)},
            ]
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def _state_dict(model_dir: Path) -> dict[str, torch.Tensor]:
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def test_mona_augments_once_per_optimizer_step(tmp_path, monkeypatch):
    # MONA differences successive gradients: under accumulation those are the accumulated ones, not the partial sums
    from palingenesis.optim import MONAAcceleration

    applied = []
    apply = MONAAcceleration.apply
    monkeypatch.setattr(MONAAcceleration, "apply", lambda self: (applied.append(1), apply(self))[1])
    tok = H.tokenizer()
    H.save_model(tmp_path / "student", tok, seed=0)
    c = H.cpu_config(tmp_path, tmp_path / "student", H.write_rows(tmp_path / "rows.jsonl"), steps=3)
    c.train.gradient_accumulation_steps = 2
    c.train.mona = True
    c.train.save_final = False
    result = H.run_cpu(c)
    assert result.global_step == 3
    assert len(applied) == 3


@pytest.mark.parametrize("chunked_loss", [False, True])
def test_ga_matches_full_batch_on_imbalanced_lengths(tmp_path, chunked_loss):
    """(batch=1, GA=4) must produce identical weights and logged loss to (batch=4, GA=1) under 40x length skew."""
    tok = H.tokenizer()
    model_dir = tmp_path / "student"
    H.save_model(model_dir, tok, seed=7)
    data_path = _write_imbalanced_rows(tmp_path / "imbalanced.jsonl")

    def run_variant(name: str, bs: int, ga: int):
        out = tmp_path / name
        c = H.cpu_config(out, model_dir, data_path, steps=1)
        c.train.per_device_batch_size = bs
        c.train.gradient_accumulation_steps = ga
        c.train.learning_rate = 1e-2
        c.train.warmup_ratio = 0.0
        c.train.max_grad_norm = 0.0
        c.train.seed = 42
        c.data.max_seq_length = 128
        c.memory.chunked_loss = chunked_loss
        c.train.save_final = True
        res = H.run_cpu(c)
        return res, _state_dict(Path(res.output_dir) / "final")

    res_full, sd_full = run_variant("bs4_ga1", bs=4, ga=1)
    res_accum, sd_accum = run_variant("bs1_ga4", bs=1, ga=4)

    assert res_full.global_step == 1 and res_accum.global_step == 1
    assert (
        abs(res_full.metrics["train/loss"] - res_accum.metrics["train/loss"]) < 1e-4
    ), f"logged loss mismatch: full={res_full.metrics['train/loss']} vs accum={res_accum.metrics['train/loss']}"
    max_diff = max((sd_full[k] - sd_accum[k]).abs().max().item() for k in sd_full)
    assert max_diff < 2e-5, f"weight mismatch between (bs=4,ga=1) and (bs=1,ga=4): max_diff={max_diff}"


def test_seco_ga_matches_full_batch_on_imbalanced_lengths(tmp_path):
    """SeCO chunked forward/backward under (batch=1, GA=4) matches (batch=4, GA=1) on imbalanced lengths."""
    tok = H.tokenizer()
    model_dir = tmp_path / "student"
    H.save_model(model_dir, tok, seed=11)
    data_path = _write_imbalanced_rows(tmp_path / "imbalanced.jsonl")

    def run_variant(name: str, bs: int, ga: int):
        out = tmp_path / name
        c = H.cpu_config(out, model_dir, data_path, steps=1)
        c.train.per_device_batch_size = bs
        c.train.gradient_accumulation_steps = ga
        c.train.learning_rate = 1e-2
        c.train.warmup_ratio = 0.0
        c.train.max_grad_norm = 0.0
        c.train.seed = 42
        c.data.max_seq_length = 128
        c.memory.seco = True
        c.memory.seco_chunk_size = 32
        c.train.save_final = True
        res = H.run_cpu(c)
        return res, _state_dict(Path(res.output_dir) / "final")

    res_full, sd_full = run_variant("seco_bs4_ga1", bs=4, ga=1)
    res_accum, sd_accum = run_variant("seco_bs1_ga4", bs=1, ga=4)

    assert abs(res_full.metrics["train/loss"] - res_accum.metrics["train/loss"]) < 1e-4
    max_diff = max((sd_full[k] - sd_accum[k]).abs().max().item() for k in sd_full)
    assert max_diff < 2e-5, f"SeCO weight mismatch: max_diff={max_diff}"


def test_cpu_valid_tokens_matches_counted_tokens():
    """_cpu_valid_tokens matches counted_tokens(shift_labels(...), shift_weights(obs)) across all layouts."""
    from palingenesis.data import IGNORE_INDEX, OBSERVATION_FIELD
    from palingenesis.loss import counted_tokens, shift_labels, shift_weights
    from palingenesis.train import _cpu_valid_tokens

    labels = torch.tensor(
        [
            [IGNORE_INDEX, 5, 6, 7, IGNORE_INDEX, 9, 10, IGNORE_INDEX],
            [1, 2, 3, 4, 5, 6, 7, 8],
        ],
        dtype=torch.long,
    )
    pos = torch.tensor(
        [
            [0, 1, 2, 3, 0, 1, 2, 3],
            [0, 1, 0, 1, 2, 0, 1, 2],
        ],
        dtype=torch.long,
    )
    obs = torch.tensor(
        [
            [0, 0, 1, 0, 0, 0, 1, 0],
            [0, 1, 0, 0, 1, 0, 0, 0],
        ],
        dtype=torch.long,
    )

    for use_pos in (False, True):
        for use_obs in (False, True):
            batch = {"labels": labels}
            if use_pos:
                batch["position_ids"] = pos
            if use_obs:
                batch[OBSERVATION_FIELD] = obs
            expected = int(
                counted_tokens(
                    shift_labels(labels, pos if use_pos else None),
                    shift_weights(obs.float()) if use_obs else None,
                ).item()
            )
            assert _cpu_valid_tokens(batch) == expected


def test_accum_window_iter_ramp_skip_and_partial_drop():
    """_AccumWindowIter handles dynamic GA ramp, resume skip_count, max_steps, and drops partial trailing windows."""
    from palingenesis.data import IGNORE_INDEX
    from palingenesis.train import _AccumWindowIter

    # 9 batches with distinct valid-token counts: 1, 2, 3, 4, 5, 6, 7, 8, 9
    raw = []
    for i in range(1, 10):
        lbl = torch.full((1, 12), IGNORE_INDEX, dtype=torch.long)
        lbl[0, 1 : 1 + i] = 42
        raw.append({"labels": lbl, "id": torch.tensor([i])})

    # skip first 1 batch (leaving counts 2..9 = 8 batches), GA ramps 2 -> 3 -> 4
    # Window 0 (step 0, ga=2): counts [2, 3] -> sum=5
    # Window 1 (step 1, ga=3): counts [4, 5, 6] -> sum=15
    # Remaining: [7, 8, 9] (3 < ga=4) -> dropped cleanly!
    w = _AccumWindowIter(
        raw,
        ga_for_step=lambda s: 2 + s,
        start_step=0,
        max_steps=0,
        skip_count=1,
        lockstep_group=None,
        cpu_replicas=1,
    )
    yielded = []
    for b in w:
        m = w.meta_queue.popleft()
        yielded.append((int(b["id"].item()), m.micro_step, m.ga, m.is_last, m.local_valid, m.window_valid))

    assert yielded == [
        (2, 1, 2, False, 2, 5.0),
        (3, 2, 2, True, 3, 5.0),
        (4, 3, 3, False, 4, 15.0),
        (5, 4, 3, False, 5, 15.0),
        (6, 5, 3, True, 6, 15.0),
    ]
    assert not w.meta_queue
    assert w.saw_batch
    assert w.last_micro_step == 8

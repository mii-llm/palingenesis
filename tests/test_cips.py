"""Unit tests for CIPS (Correct-Incorrect Prefix Score, arXiv:2612.36549v1)."""

from __future__ import annotations

import math

import pytest
import torch

from palingenesis.rl.cips import (
    CIPSCoefficient,
    assign_cips_advantages,
    extract_answer,
    find_prefix_boundaries,
    log_mean_exp,
    prefill_prompt_cache_hf,
    score_answer_logprobs_hf,
)
from palingenesis.rl.config import RLConfig, RLConfigError
from palingenesis.rl.trajectory import Trajectory


class _CharTokenizer:
    """Minimal deterministic character-level tokenizer for unit tests."""

    pad_token_id = 0
    eos_token_id = 1

    def __init__(self):
        self._vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1}
        self._inv: dict[int, str] = {0: "<pad>", 1: "<eos>"}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for ch in text:
            if ch not in self._vocab:
                tid = len(self._vocab)
                self._vocab[ch] = tid
                self._inv[tid] = ch
            ids.append(self._vocab[ch])
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._inv.get(int(i), "") for i in ids)


def test_log_mean_exp_stability_and_multiset_weights():
    # Multiset weights match duplicated elements exactly
    direct = log_mean_exp([-2.0, -2.0, -5.0])
    weighted = log_mean_exp([-2.0, -5.0], [2.0, 1.0])
    assert math.isclose(direct, weighted, rel_tol=1e-12, abs_tol=1e-12)

    # Numerically stable on very negative log-probs
    val = log_mean_exp([-1000.0, -999.0])
    expected = -999.0 + math.log((math.exp(-1.0) + 1.0) / 2.0)
    assert math.isclose(val, expected, rel_tol=1e-12, abs_tol=1e-12)


def test_extract_answer_modes():
    assert extract_answer(r"Step 1 \boxed{10} wait actually \boxed{\frac{1}{2}}.", mode="boxed") == r"\frac{1}{2}"
    assert extract_answer("no box here", mode="boxed") == ""
    assert extract_answer("<think>reasoning</think>\n\n42", mode="after_think") == "42"
    assert extract_answer("<think>reasoning</think>\n\nThe answer is \\boxed{7}", mode="auto") == "7"
    assert extract_answer("<think>unterminated thinking", mode="after_think") == "<think>unterminated thinking"
    assert extract_answer("", mode="auto") == ""


def test_find_prefix_boundaries_paragraphs_causal_stop_and_fallback():
    tok = _CharTokenizer()

    # Paragraph breaks with causal stop before </think>
    text = "step 1\n\nstep 2\n\nstep 3</think>\n\nfinal\n\nanswer"
    ids = tok.encode(text)
    think_idx = text.index("</think>")
    bounds = find_prefix_boundaries(ids, tok, max_boundaries=16, stop_at_answer=True)
    assert bounds[0] == 0
    assert all(b < think_idx for b in bounds)
    assert len(bounds) == 3  # 0, after first \n\n, after second \n\n

    # Quartile fallback when there are no paragraph breaks
    flat_ids = tok.encode("a" * 40)
    flat_bounds = find_prefix_boundaries(flat_ids, tok, max_boundaries=16, stop_at_answer=True)
    assert flat_bounds == [0, 10, 20, 30]

    # Subsampling respects max_boundaries and keeps 0
    many_para = "\n\n".join(f"p{i}" for i in range(20))
    sub = find_prefix_boundaries(tok.encode(many_para), tok, max_boundaries=5, stop_at_answer=True)
    assert len(sub) == 5
    assert sub[0] == 0
    assert sub == sorted(set(sub))


def test_cips_coefficient_lagged_ema_and_state_roundtrip():
    coef = CIPSCoefficient(value=0.05, beta=0.9)
    # Phi = [2.0, -2.0], R = [1.0, 0.0] -> num = 2.0, den = 8.0 -> c_hat = 0.25
    updated = coef.update([2.0, -2.0], [1.0, 0.0])
    assert math.isclose(updated, 0.9 * 0.05 + 0.1 * 0.25, rel_tol=1e-6)
    assert coef.updates == 1

    # Negative correlation clips c_hat to 0
    coef2 = CIPSCoefficient(value=0.1, beta=0.8)
    updated2 = coef2.update([-2.0, 2.0], [1.0, 0.0])
    assert math.isclose(updated2, 0.08, rel_tol=1e-6)

    # State dict roundtrip
    restored = CIPSCoefficient(value=0.99, beta=0.9)
    restored.load_state_dict(coef.state_dict())
    assert restored.value == coef.value
    assert restored.updates == coef.updates


def _make_traj(tok: _CharTokenizer, text: str, answer_text: str, reward: float, gold: str = "42") -> Trajectory:
    prompt_ids = tok.encode("Q:")
    comp_ids = tok.encode(text)
    t = Trajectory(
        row={"prompt": "Q:", "answer": gold},
        group=0,
        prompt_ids=prompt_ids,
        messages=[
            {"role": "user", "content": "Q:"},
            {"role": "assistant", "content": answer_text},
        ],
        reward=reward,
        scored=True,
        trained=True,
    )
    t.append_generated(comp_ids, [-0.5] * len(comp_ids), version=0)
    return t


def test_assign_cips_advantages_leave_one_out_fallback_and_token_mapping():
    tok = _CharTokenizer()
    # Group with 2 correct ("42") and 1 incorrect ("99"):
    # - Correct rollouts have A_i^- = {"99"} -> full CIPS prefix advantages
    # - The single incorrect rollout has empty leave-one-out A_i^- -> Dr. GRPO fallback (R - mean_R)
    t_c1 = _make_traj(tok, "p1\n\np2\n\np3</think>42", "42", reward=1.0, gold="42")
    t_c2 = _make_traj(tok, "q1\n\nq2</think>42", "42", reward=1.0, gold="42")
    t_w1 = _make_traj(tok, "w1\n\nw2</think>99", "99", reward=0.0, gold="42")

    seen_calls: list[tuple[int, list[str]]] = []

    def fake_score(traj: Trajectory, boundaries: list[int], answers: list[str]) -> dict[str, list[float]]:
        seen_calls.append((id(traj), list(answers)))
        # Rising log-prob for "42", flat for "99"
        out: dict[str, list[float]] = {}
        for a in answers:
            if a == "42":
                out[a] = [-2.0 + 0.5 * k for k in range(len(boundaries))]
            else:
                out[a] = [-2.0 for _ in boundaries]
        return out

    coef = CIPSCoefficient(value=0.1, beta=0.95)
    stats = assign_cips_advantages(
        [[t_c1, t_c2, t_w1]],
        score_fn=fake_score,
        tokenizer=tok,
        coef=coef,
        gold_field="answer",
    )

    # Single wrong rollout fell back to Dr. GRPO: 0 - 2/3 = -2/3
    assert t_w1.prefix_starts == []
    assert t_w1.prefix_advantages == []
    assert math.isclose(t_w1.advantage, -2.0 / 3.0, rel_tol=1e-9)

    # Correct rollouts got per-prefix CIPS advantages using lagged c = 0.1
    # Phi_k = [0.0, 0.5, 1.0] -> A_{i,k} = 1.0 - 0.1 * [0.0, 0.5, 1.0] = [1.0, 0.95, 0.90]
    assert len(t_c1.prefix_starts) == 3
    assert [round(x, 6) for x in t_c1.prefix_advantages] == [1.0, 0.95, 0.9]
    # Token-level advantage mapping via Trajectory.token_advantages
    b0, b1, b2 = t_c1.prefix_starts
    tok_advs = t_c1.token_advantages([b0, b1, b2, len(t_c1.tokens) - 1])
    assert [round(x, 6) for x in tok_advs] == [1.0, 0.95, 0.9, 0.9]

    # Coefficient updated AFTER processing group
    assert coef.updates == 1
    assert stats["cips/fallback_share"] == pytest.approx(1.0 / 3.0)


def test_assign_cips_advantages_all_incorrect_group_has_signal():
    tok = _CharTokenizer()
    t1 = _make_traj(tok, "a1\n\na2</think>10", "10", reward=0.0, gold="42")
    t2 = _make_traj(tok, "b1\n\nb2</think>20", "20", reward=0.0, gold="42")

    # Each rollout has A_i^+ = {"42"} and A_i^- = {other wrong answer}, neither empty!
    def fake_score(traj: Trajectory, boundaries: list[int], answers: list[str]) -> dict[str, list[float]]:
        # Verify leave-one-out: target's own wrong answer is never requested!
        own = traj.completion
        assert own not in answers
        return {
            a: ([-1.0 - 0.2 * k for k in range(len(boundaries))] if a == "42" else [-2.0] * len(boundaries))
            for a in answers
        }

    coef = CIPSCoefficient(value=0.1, beta=0.95)
    stats = assign_cips_advantages([[t1, t2]], score_fn=fake_score, tokenizer=tok, coef=coef)
    assert stats["cips/fallback_share"] == 0.0
    assert len(t1.prefix_advantages) == 2
    assert len(t2.prefix_advantages) == 2
    # Phi_k = [-1.0 - (-2.0), -1.2 - (-2.0)] = [1.0, 0.8] -> A = 0 - 0.1 * Phi = [-0.1, -0.08]
    assert [round(x, 6) for x in t1.prefix_advantages] == [-0.1, -0.08]
    assert t1.advantage != 0.0


def test_score_answer_logprobs_hf_incremental_cache_parity():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(42)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    model = LlamaForCausalLM(cfg).eval()
    tok = _CharTokenizer()
    # Seed vocabulary to stay inside vocab_size=64
    for ch in "abcdefghijklmnopqrstuvwxyz0123456789\n <>/:\"{}":
        tok.encode(ch)

    prompt_ids = tok.encode("q:1+1")
    comp_ids = tok.encode("step1\n\nstep2\n\nstep3")
    boundaries = find_prefix_boundaries(comp_ids, tok)
    answers = ["2", "35", "100"]

    for ans_prefix, ans_suffix in [("", ""), ("</think>\n", ""), ("<", ">")]:
        inc = score_answer_logprobs_hf(
            model,
            tok,
            prompt_ids,
            comp_ids,
            boundaries,
            answers,
            device="cpu",
            answer_prefix=ans_prefix,
            answer_suffix=ans_suffix,
            use_incremental_cache=True,
            batch_size=2,
        )
        full = score_answer_logprobs_hf(
            model,
            tok,
            prompt_ids,
            comp_ids,
            boundaries,
            answers,
            device="cpu",
            answer_prefix=ans_prefix,
            answer_suffix=ans_suffix,
            use_incremental_cache=False,
            batch_size=2,
        )
        for a in answers:
            assert len(inc[a]) == len(boundaries)
            for v_inc, v_full in zip(inc[a], full[a]):
                assert abs(v_inc - v_full) < 1e-4, f"Mismatch for {a!r} (prefix={ans_prefix!r}): {v_inc} vs {v_full}"

    # Verify group prompt_cache reuse across two different rollouts without parent mutation
    p_cache = prefill_prompt_cache_hf(model, prompt_ids, device="cpu")
    assert p_cache is not None
    comp2 = tok.encode("alt1\n\nalt2")
    b2 = find_prefix_boundaries(comp2, tok)
    for c_ids, b_list in [(comp_ids, boundaries), (comp2, b2)]:
        cached = score_answer_logprobs_hf(
            model,
            tok,
            prompt_ids,
            c_ids,
            b_list,
            answers,
            device="cpu",
            answer_prefix="</think>\n",
            use_incremental_cache=True,
            prompt_cache=p_cache,
        )
        ref = score_answer_logprobs_hf(
            model,
            tok,
            prompt_ids,
            c_ids,
            b_list,
            answers,
            device="cpu",
            answer_prefix="</think>\n",
            use_incremental_cache=False,
        )
        for a in answers:
            for v_c, v_r in zip(cached[a], ref[a]):
                assert abs(v_c - v_r) < 1e-4


def test_score_answer_logprobs_hf_qwen35_hybrid_cache_parity():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(7)
    cfg = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        max_position_embeddings=128,
    )
    model = Qwen3_5ForCausalLM(cfg).eval()
    tok = _CharTokenizer()
    for ch in "abcdefghijklmnopqrstuvwxyz0123456789\n <>/:\"{}":
        tok.encode(ch)

    # Prompt length >= conv_kernel_dim (4) as in all real prompts
    prompt_ids = tok.encode("question:1+1?")
    comp1 = tok.encode("step1\n\nstep2\n\nstep3")
    comp2 = tok.encode("other1\n\nother2")
    answers = ["2", "35", "100"]

    p_cache = prefill_prompt_cache_hf(model, prompt_ids, device="cpu")
    assert p_cache is not None

    for comp_ids in (comp1, comp2):
        boundaries = find_prefix_boundaries(comp_ids, tok)
        for ans_prefix, ans_suffix in [("", ""), ("</think>\n", ""), ("<", ">")]:
            inc = score_answer_logprobs_hf(
                model,
                tok,
                prompt_ids,
                comp_ids,
                boundaries,
                answers,
                device="cpu",
                answer_prefix=ans_prefix,
                answer_suffix=ans_suffix,
                use_incremental_cache=True,
                batch_size=2,
                prompt_cache=p_cache,
            )
            full = score_answer_logprobs_hf(
                model,
                tok,
                prompt_ids,
                comp_ids,
                boundaries,
                answers,
                device="cpu",
                answer_prefix=ans_prefix,
                answer_suffix=ans_suffix,
                use_incremental_cache=False,
                batch_size=2,
            )
            for a in answers:
                assert len(inc[a]) == len(boundaries)
                for v_inc, v_full in zip(inc[a], full[a]):
                    assert abs(v_inc - v_full) < 1e-4, (
                        f"Qwen3.5 hybrid mismatch for {a!r} (prefix={ans_prefix!r}): {v_inc} vs {v_full}"
                    )


def test_cips_config_validation():
    base = RLConfig.from_dict(
        {
            "model": {"policy": "dummy"},
            "data": {"dataset": "dummy.jsonl"},
            "rollout": {"backend": "hf", "group_size": 4},
            "loss": {"baseline": "cips", "advantage_std": "none", "cips_gold_field": "risposta"},
        }
    )
    base.validate(python_rewards=True)

    # Invalid cips_beta
    bad_beta = RLConfig.from_dict(
        {
            "model": {"policy": "dummy"},
            "data": {"dataset": "dummy.jsonl"},
            "rollout": {"backend": "hf", "group_size": 4},
            "loss": {"baseline": "cips", "cips_beta": 1.0},
        }
    )
    with pytest.raises(RLConfigError, match="cips_beta"):
        bad_beta.validate(python_rewards=True)

    # Invalid cips_answer_mode
    bad_mode = RLConfig.from_dict(
        {
            "model": {"policy": "dummy"},
            "data": {"dataset": "dummy.jsonl"},
            "rollout": {"backend": "hf", "group_size": 4},
            "loss": {"baseline": "cips", "cips_answer_mode": "invalid"},
        }
    )
    with pytest.raises(RLConfigError, match="cips_answer_mode"):
        bad_mode.validate(python_rewards=True)

    # FSDP rejected cleanly
    bad_fsdp = RLConfig.from_dict(
        {
            "model": {"policy": "dummy"},
            "data": {"dataset": "dummy.jsonl"},
            "rollout": {"backend": "hf", "group_size": 4},
            "train": {"fsdp": True},
            "loss": {"baseline": "cips"},
        }
    )
    with pytest.raises(RLConfigError, match="FSDP"):
        bad_fsdp.validate(python_rewards=True)


def test_rl_trainer_cips_lora_frozen_base_and_train_step(tmp_path):
    """End-to-end CPU check: RLTrainer with LoRA + loss.baseline='cips' scores using the frozen base
    (adapters.disabled()), produces per-prefix gradients, logs cips/* metrics, and checkpoints cips_coef."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from test_rl import tiny_policy

    from palingenesis.rl.trainer import RLTrainer

    ckpt = tiny_policy(tmp_path)
    rows = [{"prompt": "What is 2 + 2?", "risposta": "4"}]
    rl_cfg = RLConfig.from_dict(
        {
            "model": {"policy": str(ckpt), "use_liger_kernel": False},
            "data": {"dataset": "<python>", "eval_size": 0},
            "rollout": {"backend": "hf", "group_size": 4, "batch_prompts": 1, "max_new_tokens": 32},
            "lora": {"rank": 4, "alpha": 8},
            "loss": {
                "baseline": "cips",
                "advantage_std": "none",
                "seq_mask": 0.0,
                "cips_gold_field": "risposta",
                "cips_init_coef": 0.1,
                "cips_beta": 0.9,
            },
            "train": {
                "output_dir": str(tmp_path / "out"),
                "steps": 1,
                "learning_rate": 1e-3,
                "micro_tokens": 512,
                "prompt_sharing": "off",
            },
        }
    )

    trainer = RLTrainer(rl_cfg, rewards=[lambda completion, row: 1.0 if "4" in completion else 0.0], dataset=rows)
    assert trainer.cips_coef is not None
    assert trainer.adapters is not None

    tok = trainer.tok
    prompt_ids = tok.encode("What is 2 + 2?", add_special_tokens=False)

    def make_t(comp_text: str, ans_text: str, rew: float) -> Trajectory:
        c_ids = tok.encode(comp_text, add_special_tokens=False)
        t = Trajectory(
            row=rows[0],
            group=0,
            prompt_ids=prompt_ids,
            messages=[{"role": "user", "content": rows[0]["prompt"]}, {"role": "assistant", "content": ans_text}],
            reward=rew,
            scored=True,
            trained=True,
        )
        t.append_generated(c_ids, [-2.0] * len(c_ids), version=0)
        return t

    # Mixed group (2 correct, 2 incorrect) -> every rollout has non-empty A_i^+ and A_i^-
    g1 = [
        make_t("First step.\n\nSecond step.\n\n4", "4", 1.0),
        make_t("Compute 2+2.\n\nResult is 4", "4", 1.0),
        make_t("Guessing.\n\nMaybe 5", "5", 0.0),
        make_t("Try 3.\n\nSo 3", "3", 0.0),
    ]

    # Verify frozen-base invariance: perturbing LoRA B weights must NOT change CIPS prefix scores
    stats_before = trainer._assign_cips_advantages([g1])
    advs_before = [list(t.prefix_advantages) for t in g1]
    assert all(len(a) >= 2 for a in advs_before)
    assert "cips/sep" in stats_before and "cips/coef" in stats_before

    with torch.no_grad():
        for name, p in trainer.model.named_parameters():
            if "lora_B" in name:
                p.fill_(1.5)

    # Reset coef to same starting value and re-score with perturbed LoRA weights
    trainer.cips_coef.value = 0.1
    trainer.cips_coef.updates = 0
    _ = trainer._assign_cips_advantages([g1])
    advs_after = [list(t.prefix_advantages) for t in g1]
    for before, after in zip(advs_before, advs_after):
        assert before == pytest.approx(after, abs=1e-6)

    # Run a full _train_step -> verifies per-prefix advantages backprop cleanly into LoRA gradients
    trainer.opt.zero_grad()
    metrics = trainer._train_step([g1])
    assert "cips/coef" in metrics and "cips/phi_mean" in metrics
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in trainer.model.parameters() if p.requires_grad)

    # Verify checkpoint save & resume preserves cips_coef state
    saved_val = trainer.cips_coef.value
    saved_upd = trainer.cips_coef.updates
    trainer.save("step_1", step=1)
    trainer.cips_coef.value = 0.999
    trainer.cips_coef.updates = 999
    trainer._load_state(str(tmp_path / "out" / "step_1"))
    assert trainer.cips_coef.value == pytest.approx(saved_val)
    assert trainer.cips_coef.updates == saved_upd


def test_mean_logprob_from_logits_vectorized_parity_and_padding_safety():
    """Vectorized masked mean matches per-row log_softmax mean and ignores NaN/Inf in padded slots."""
    from palingenesis.rl.cips import _mean_logprob_from_logits

    torch.manual_seed(0)
    logits = torch.randn(4, 5, 17)
    targets = torch.randint(0, 17, (4, 5))
    lengths = [5, 2, 0, 1]
    # Poison padded positions with NaN / -Inf to verify zeroing via torch.where
    logits[1, 2:, :] = float("nan")
    logits[2, :, :] = float("-inf")
    logits[3, 1:, :] = float("nan")

    got = _mean_logprob_from_logits(logits, targets, lengths)
    assert len(got) == 4
    assert got[2] == 0.0
    for i, length in enumerate(lengths):
        if length > 0:
            lp = torch.log_softmax(logits[i, :length].float(), dim=-1)
            want = lp.gather(-1, targets[i, :length].unsqueeze(-1)).squeeze(-1).mean().item()
            assert math.isclose(got[i], want, rel_tol=1e-6, abs_tol=1e-6)
    assert _mean_logprob_from_logits(logits[:0], targets[:0], []) == []


def test_score_answer_logprobs_hf_uses_tensor_logits_to_keep_and_falls_back_cleanly():
    """Pure-attention path with empty answer_prefix passes tensor logits_to_keep for non-zero boundaries
    and falls back cleanly if a model rejects tensor logits_to_keep (even after mutating past_key_values)."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(13)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    base = LlamaForCausalLM(cfg).eval()
    tok = _CharTokenizer()
    for ch in "abcdefghijklmnopqrstuvwxyz0123456789\n ":
        tok.encode(ch)

    prompt_ids = tok.encode("q:2+2")
    comp_ids = tok.encode("first\n\nsecond\n\nthird")
    boundaries = find_prefix_boundaries(comp_ids, tok)
    assert len(boundaries) == 3 and boundaries[0] == 0
    answers = ["4", "55"]

    seen_keep: list[object] = []

    class _SpyModel(torch.nn.Module):
        def __init__(self, inner, *, reject_tensor_keep: bool = False):
            super().__init__()
            self.inner = inner
            self.config = inner.config
            self.reject_tensor_keep = reject_tensor_keep

        def forward(self, *args, **kwargs):
            keep = kwargs.get("logits_to_keep")
            if keep is not None:
                seen_keep.append(keep)
            if self.reject_tensor_keep and torch.is_tensor(keep):
                # Simulate a model that mutates past_key_values before rejecting tensor logits_to_keep
                _ = self.inner(*args, **{k: v for k, v in kwargs.items() if k != "logits_to_keep"})
                raise TypeError("tensor logits_to_keep not supported")
            return self.inner(*args, **kwargs)

    spy = _SpyModel(base).eval()
    fast = score_answer_logprobs_hf(
        spy, tok, prompt_ids, comp_ids, boundaries, answers, device="cpu", answer_prefix="", use_incremental_cache=True
    )
    tensor_keeps = [k for k in seen_keep if torch.is_tensor(k)]
    assert len(tensor_keeps) == 1
    assert tensor_keeps[0].tolist() == [b - 1 for b in boundaries if b > 0]

    ref = score_answer_logprobs_hf(
        base, tok, prompt_ids, comp_ids, boundaries, answers, device="cpu", answer_prefix="", use_incremental_cache=False
    )
    rejecting = _SpyModel(base, reject_tensor_keep=True).eval()
    fallback = score_answer_logprobs_hf(
        rejecting,
        tok,
        prompt_ids,
        comp_ids,
        boundaries,
        answers,
        device="cpu",
        answer_prefix="",
        use_incremental_cache=True,
    )
    for a in answers:
        for v_fast, v_fb, v_ref in zip(fast[a], fallback[a], ref[a]):
            assert abs(v_fast - v_ref) < 1e-4
            assert abs(v_fb - v_ref) < 1e-4


"""Tests for colocated async engine thread safety during RL training steps and whitespace early-release."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from types import SimpleNamespace

from palingenesis.opd.rollout import Rollout
from palingenesis.rl.config import RLConfig
from palingenesis.rl.generation import GenerationClient
from palingenesis.rl.rewards import resolve_rewards
from palingenesis.rl.trainer import RLTrainer


class _FakeStreamingEngine:
    def __init__(self):
        self.version = 0
        self.in_step = False
        self.overlap_detected = False
        self.aborted = 0
        self._pending: dict[str, int] = {}
        self.step_started = threading.Event()
        self.allow_finish = threading.Event()

    def stream_add(self, request_id, prompt, max_new_tokens, temperature, n, **extra):
        self._pending[request_id] = n

    def stream_step(self):
        self.in_step = True
        self.step_started.set()
        self.allow_finish.wait(timeout=2.0)
        done = []
        for rid, n in list(self._pending.items()):
            done.append((rid, [Rollout([1], [-0.1], "stop", self.version) for _ in range(n)]))
            del self._pending[rid]
        self.in_step = False
        return done

    def stream_abort(self, request_id):
        self.aborted += 1
        return None


def test_generation_client_hold_serializes_without_aborting():
    engine = _FakeStreamingEngine()
    stream = GenerationClient(engine, inflight="resume")
    try:

        async def _run():
            fut = asyncio.create_task(stream.generate([1, 2], 8, 1.0))
            await asyncio.sleep(0)
            assert engine.step_started.wait(timeout=2.0)

            held = threading.Event()
            done_hold = threading.Event()

            def _trainer_side():
                with stream.hold():
                    # Must never enter while engine.stream_step() is still running
                    assert not engine.in_step
                    held.set()
                    time.sleep(0.05)
                done_hold.set()

            t = threading.Thread(target=_trainer_side)
            t.start()
            time.sleep(0.02)
            assert not held.is_set()
            engine.allow_finish.set()
            assert held.wait(timeout=2.0)
            assert done_hold.wait(timeout=2.0)
            t.join(timeout=2.0)
            res = await fut
            assert res.ids == [1]

        asyncio.run(_run())
        assert engine.aborted == 0
    finally:
        stream.close()


def test_pause_colocated_engine_only_holds_in_process_async():
    class _SpyClient:
        def __init__(self):
            self.holds = 0
            self.active = False

        @contextlib.contextmanager
        def hold(self):
            self.holds += 1
            self.active = True
            try:
                yield
            finally:
                self.active = False

    for backend, staleness, expect_hold in [
        ("vllm", 4, True),
        ("sglang", 1, True),
        ("hf", 2, True),
        ("vllm", 0, False),
        ("remote", 4, False),
        ("vllm_server", 4, False),
        ("sglang_server", 4, False),
    ]:
        main_client = _SpyClient()
        extra_client = _SpyClient()
        cfg = RLConfig()
        cfg.rollout.backend = backend
        cfg.rollout.max_staleness = staleness
        trainer = SimpleNamespace(
            config=cfg,
            pipeline=SimpleNamespace(client=main_client, clients={"main": main_client, "peer": extra_client}),
        )
        with RLTrainer._pause_colocated_engine(trainer):
            assert main_client.active is expect_hold
            assert extra_client.active is expect_hold
        assert not main_client.active
        assert not extra_client.active
        assert main_client.holds == (1 if expect_hold else 0)
        assert extra_client.holds == (1 if expect_hold else 0)


def test_whitespace_builtin_preserves_early_release():
    from palingenesis.rl.config import RewardConfig

    rewards = resolve_rewards({"whitespace": RewardConfig(fn="whitespace", weight=0.15)})
    assert len(rewards) == 1
    assert not rewards[0].accepts_all
    assert "env" not in rewards[0].accepts
    assert "envs" not in rewards[0].accepts

    # Still scores cleanly when extra columns arrive via Reward.score()
    scores = asyncio.run(
        rewards[0].score(
            [
                {"raw_contents": ["Hello world."], "extra_col": 123},
                {"raw_contents": [" Leading single space"], "extra_col": 456},
            ]
        )
    )
    assert scores == [0.0, -1.0]


def _make_tiny_rl_trainer(tmp_path, steps: int, save_steps: int = 0, resume: str = ""):
    import json

    from tests.test_rl import tiny_policy

    data = tmp_path / "data.jsonl"
    if not data.exists():
        rows = [{"prompt": f"What is {i} plus {i + 1}?", "answer": str(2 * i + 1)} for i in range(20)]
        data.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def length(completion):
        return len(completion) / 40

    config = RLConfig()
    for key, value in {
        "model.policy": tiny_policy(tmp_path),
        "model.use_liger_kernel": False,
        "model.chat_template_kwargs": {"enable_thinking": False},
        "model.gradient_checkpointing": "none",
        "data.dataset": str(data),
        "data.eval_size": 2,
        "rollout.backend": "hf",
        "rollout.batch_prompts": 2,
        "rollout.group_size": 2,
        "rollout.max_new_tokens": 6,
        "rollout.max_staleness": 0,
        "rewards.m.fn": "math",
        "rewards.m.weight": 0.0,
        "train.output_dir": str(tmp_path / "run"),
        "train.steps": steps,
        "train.learning_rate": 1e-3,
        "train.warmup_steps": 1,
        "train.save_steps": save_steps,
        "train.save_final": False,
        "train.resume_from": resume,
    }.items():
        config.set(key, value)
    return RLTrainer(config, rewards=[length])


def test_sigusr1_stop_does_not_launch_unconsumed_rollout(tmp_path):
    import signal

    from palingenesis.rl.trainer import TRAINER_STATE_FILE

    trainer = _make_tiny_rl_trainer(tmp_path, steps=5)
    orig_run = trainer.pipeline.run

    def _run_and_request_stop(*args, **kwargs):
        batch = orig_run(*args, **kwargs)
        # Simulate SIGUSR1 arriving during step 1 rollout before optimizer step completes
        trainer._request_stop(signal.SIGUSR1, None)
        return batch

    trainer.pipeline.run = _run_and_request_stop
    trainer.train()

    # Producer must NOT have started a wasted step-2 rollout after stop was requested
    assert trainer.pipeline.batches == 1
    assert (tmp_path / "run" / "step_1" / TRAINER_STATE_FILE).exists()

    resumed = _make_tiny_rl_trainer(tmp_path, steps=2, resume="auto")
    assert resumed.start_step == 1
    assert resumed.weights.version == 1
    resumed.train()
    assert resumed.pipeline.batches == 2


def test_on_policy_save_runs_before_next_rollout(tmp_path):
    trainer = _make_tiny_rl_trainer(tmp_path, steps=2, save_steps=1)
    batches_at_save: list[int] = []
    orig_save = trainer.save
    orig_run = trainer.pipeline.run

    def _run_with_delay(*args, **kwargs):
        return orig_run(*args, **kwargs)

    def _record_save(name, step=None):
        # Give the producer thread a chance to race if pipeline.lock were not held
        time.sleep(0.05)
        batches_at_save.append(trainer.pipeline.batches)
        return orig_save(name, step)

    trainer.pipeline.run = _run_with_delay
    trainer.save = _record_save
    trainer.train()

    assert batches_at_save == [1, 2]
    assert trainer.pipeline.batches == 2

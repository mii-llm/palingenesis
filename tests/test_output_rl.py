"""What `pgs rl` and `pgs distill` say about a run next to their metric lines: the wait for a batch, progress, alarms and
the three ways a run ends. The metric lines stay the only ones the step parser reads."""

import contextlib
import json
import logging
import sys
import threading
import time
from types import SimpleNamespace

import pytest

sys.path.insert(0, "src")

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from palingenesis.agent_tooling._logparse import parse_evals, parse_steps  # noqa: E402
from palingenesis.opd import orchestrator as orchestration  # noqa: E402
from palingenesis.opd import rollout  # noqa: E402
from palingenesis.opd.orchestrator import Batch, Orchestrator, PublishedWeights  # noqa: E402
from palingenesis.opd.trainer import RunLog, _progress, resume_hint  # noqa: E402


def messages(caplog, prefix=""):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(prefix)]


# ------------------------------------------------------------------ the wait for a batch


class SlowPipeline:
    def __init__(self, seconds, fail_at=None):
        self.weights = PublishedWeights(torch.nn.Linear(2, 2))
        self.seconds, self.fail_at, self.count = seconds, fail_at, 0

    def run(self, requests, temperature):
        time.sleep(self.seconds)
        self.count += 1
        if self.count == self.fail_at:
            raise ValueError("teacher server gone")
        return Batch(samples=[self.count], version=self.weights.version)


@pytest.mark.parametrize("noted", [False, True])
def test_waiting_loses_no_batch_and_keeps_their_order(monkeypatch, noted):
    monkeypatch.setattr(orchestration, "WAIT_NOTE_S", 0.02)
    pipeline, waits = SlowPipeline(0.1), []
    orch = Orchestrator(pipeline, lambda: ["r"], 1.0, max_staleness=1)
    orch.on_wait = waits.append if noted else None
    orch.start(end=5)
    try:
        got = []
        for _ in range(5):
            got += orch.next(pipeline.weights.version).samples
            pipeline.weights.publish()
    finally:
        orch.stop()
    assert got == [1, 2, 3, 4, 5] and orch.dropped == 0 and orch.queue.empty()
    assert bool(waits) == noted and all(w > 0 for w in waits)


def test_a_producer_that_fails_while_the_trainer_waits(monkeypatch):
    monkeypatch.setattr(orchestration, "WAIT_NOTE_S", 0.02)
    waits = []
    orch = Orchestrator(SlowPipeline(0.1, fail_at=1), lambda: ["r"], 1.0, max_staleness=0)
    orch.on_wait = waits.append
    orch.start()
    with pytest.raises(RuntimeError, match="rollout producer failed") as e:
        orch.next(0)
    assert isinstance(e.value.__cause__, ValueError) and waits
    orch.stop()
    assert not orch.thread.is_alive()


def test_a_starting_server_is_mentioned_now_and_then(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    at = [0.0]
    monkeypatch.setattr(rollout.time, "time", lambda: at[0])
    monkeypatch.setattr(rollout.time, "sleep", lambda s: at.__setitem__(0, at[0] + s))
    monkeypatch.setattr(rollout.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(ConnectionError()))
    server = object.__new__(rollout.VLLMServer)
    server.model, server.url, server.log_path = "m", "http://h:1", "runs/x/vllm.log"
    server.process = SimpleNamespace(poll=lambda: None)
    with pytest.raises(TimeoutError):
        server._wait_ready(200.0)
    waits = messages(caplog, "startup: waiting")
    assert len(waits) == 3 and "1m 00s of at most 3m 20s (its log: runs/x/vllm.log)" in waits[0]


# ------------------------------------------------------------------ the lines


def make_log(**options):
    return RunLog(logging.getLogger("t"), 0, 3, {"truncated": (0.2, "raise the budget")}, **options)


def opd_metrics(**changed):
    metrics = {"kl/a": 0.4, "completion_len": 80.0, "stop_rate": 0.7}
    return {**metrics, "time/step": 12.0, "time/wait_batch": 3.0, "time/train": 75.0, **changed}


def test_progress_lines_are_throttled_but_alarms_see_every_step(caplog):
    caplog.set_level(logging.INFO)
    run = RunLog(logging.getLogger("t"), 0, 100, {"truncated": (0.2, "raise the budget")})
    for step in range(1, 13):
        run.step(step, opd_metrics(), _progress, logged=step % 2 == 1)
    lines = messages(caplog, "progress:")
    assert len(lines) == 2 and lines[0] == "progress: step 1 of 100 (1%)"
    assert "70% ended by themselves; step took 12s: 3.0s waiting for rollouts, 1m 15s training" in lines[1]
    (alarm,) = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert (
        alarm.startswith("alarm at step 10: truncated 0.3 > 0.2") and "truncated (since step 10)" in run.alarms.seen()
    )


def test_the_status_of_a_run_has_its_figure_and_the_rollouts_it_waits_for():
    run = RunLog(logging.getLogger("t"), 0, 100, {})
    run.rollouts = lambda: "2 groups finished, 9 rollouts running"
    run.at = "waiting for the rollouts of step 1"
    assert run.state().doing == "waiting for the rollouts of step 1: 2 groups finished, 9 rollouts running"
    for step, reward in enumerate((0.1, 0.2, 0.4), 1):
        run.step(step, opd_metrics(reward=reward), _progress, logged=False)
    run.at = "in step 4"
    state = run.state()
    assert (state.doing, state.step, state.total, state.figures) == ("in step 4", 3, 100, "reward 0.4 ▁▃█")
    distilling = RunLog(logging.getLogger("t"), 0, 100, {})
    distilling.step(1, opd_metrics(), _progress, logged=False)
    assert distilling.figures.startswith("kl to ")


@pytest.mark.parametrize("command", ["rl", "distill"])
def test_the_command_shows_the_status_from_before_the_trainer_exists(command, monkeypatch):
    """main() of both trainers, with a trainer that only looks at what the status line would show."""
    from palingenesis import runlog
    from palingenesis.opd import trainer as opd
    from palingenesis.rl import trainer as rl

    module, name = (rl, "RLTrainer") if command == "rl" else (opd, "OPDTrainer")
    config, reads, seen = "RLConfig" if command == "rl" else "OPDConfig", [], []

    @contextlib.contextmanager
    def status(read):
        reads.append(read)
        yield

    class Trainer:
        def __init__(self, config):
            seen.append(reads[0]().doing)
            self.run_log = RunLog(logging.getLogger("t"), 0, 7, {})

        def train(self):
            seen.append(reads[0]().total)

    monkeypatch.setattr(runlog, "status", status)
    monkeypatch.setattr(module, name, Trainer)
    monkeypatch.setattr(getattr(module, config), "from_cli", lambda *a: SimpleNamespace(sources={}))
    monkeypatch.setattr("palingenesis.logging.setup_logging", lambda rank: None)
    module.main()
    assert seen == ["starting", 7]


def test_other_ranks_only_say_that_they_failed(caplog):
    caplog.set_level(logging.INFO)
    run = make_log(main=False)
    run.evaluating()
    run.waiting(60.0)
    run.step(1, opd_metrics(stop_rate=0.0), _progress, logged=True)
    run.saved("x/step_1", 1.0, resumable=True)
    run.end("finished", [])
    assert not caplog.records
    run.at = "in step 2"
    run.failed(RuntimeError("boom"))
    (line,) = messages(caplog)
    assert "in step 2 (1 of 3 steps done): RuntimeError: boom (last complete checkpoint: x/step_1)" in line


def test_resume_hint_says_what_is_true():
    assert resume_hint("auto", None) == "no checkpoint of this run to resume from"
    assert resume_hint("auto", "o/step_2") == "the same command continues from o/step_2"
    assert resume_hint(None, "a b/step_2").startswith("--train.resume_from 'a b/step_2' continues")


# ------------------------------------------------------------------ whole runs, tiny random models on the CPU


def tiny_policy(path):
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    except Exception as e:  # noqa: BLE001 — offline or not cached
        pytest.skip(f"tokenizer unavailable: {e}")
    torch.manual_seed(0)
    config = transformers.Qwen3Config(
        vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, max_position_embeddings=1024, tie_word_embeddings=True,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
    )  # fmt: skip
    transformers.Qwen3ForCausalLM(config).save_pretrained(path)
    tok.save_pretrained(path)
    return str(path)


def rl_trainer(tmp_path, reward=lambda completion: len(completion) / 40, **options):
    from palingenesis.rl.config import RLConfig
    from palingenesis.rl.trainer import RLTrainer

    rows = [{"prompt": f"What is {i} plus {i + 1}?", "answer": str(2 * i + 1)} for i in range(30)]
    (tmp_path / "data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    settings = {
        "model.policy": tiny_policy(tmp_path / "policy"),
        "model.use_liger_kernel": False,
        "data.dataset": str(tmp_path / "data.jsonl"),
        "data.eval_size": 3,
        "rollout.backend": "hf",
        "rollout.batch_prompts": 3,
        "rollout.group_size": 3,
        "rollout.max_new_tokens": 8,
        "train.output_dir": str(tmp_path / "run"),
        "train.steps": 3,
        "train.eval_every": 2,
        "train.save_steps": 2,
        "train.fsdp": False,
        "train.warmup_steps": 1,
        **options,
    }
    config = RLConfig()
    for key, value in settings.items():
        config.set(key, value)
    return RLTrainer(config, rewards=[reward])


def log_text(caplog):
    return "\n".join(f"[rank 0] 10:00:00 | {r.levelname} | {r.getMessage()}" for r in caplog.records)


def test_the_log_of_an_rl_run(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    rl_trainer(tmp_path, **{"logging.dump_trajectories": 1}).train()
    text = log_text(caplog)
    assert [s["step"] for s in parse_steps(text)] == [1, 2, 3]  # the metric lines alone, one a step
    assert [e["step"] for e in parse_evals(text)] == [0, 2, 3]
    lines = text.splitlines()
    first = {
        word: next(i for i, line in enumerate(lines) if word in line) for word in ("| run: ", " step 1 | ", "| end: ")
    }
    assert first["| run: "] < first[" step 1 | "] < first["| end: "]
    for expected in (
        "startup: loading the policy",
        "run: steps        0 to 3, learning rate",
        "run: evaluation   3 held-out prompts, every 2 steps and at the end",
        "run: checkpoints  every 2 steps (the last 2 kept)",
        "evaluating on 3 held-out prompts after step 0 (it may first wait",
        "progress: step 3 of 3 (100%)",
        "checkpoint to resume from written in",
        "step 0 -> step 3: reward ",
        f"pgs rollouts --dir {tmp_path / 'run'}",
        f"pgs eval --model {tmp_path / 'run' / 'final'}",
    ):
        assert expected in text, expected
    assert "end: failed" not in text


def test_a_stopped_rl_run_says_how_it_continues(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    trainer = rl_trainer(tmp_path)
    trainer.stop_requested = True
    trainer.train()
    text = log_text(caplog)
    assert "stop requested: saving a resumable checkpoint at step 1" in text and "end: stopped" in text
    assert f"the same command continues from {tmp_path / 'run' / 'step_1'}" in text and "end: finished" not in text


def test_a_failed_rl_run_says_why_before_the_teardown(tmp_path, caplog, monkeypatch):
    caplog.set_level(logging.INFO)
    trainer = rl_trainer(tmp_path)
    collect, seen = trainer.pipeline.run, []

    def run(*args):
        if trainer.pipeline.batches == 2:
            raise ValueError("engine gone")
        return collect(*args)

    monkeypatch.setattr(trainer.pipeline, "run", run)
    stop = trainer.orchestrator.stop
    monkeypatch.setattr(trainer.orchestrator, "stop", lambda: (seen.append("end: failed" in log_text(caplog)), stop()))
    with pytest.raises(RuntimeError, match="rollout producer failed"):
        trainer.train()
    (line,) = messages(caplog, "end:")
    assert "waiting for the rollouts of step 3 (2 of 3 steps done)" in line and "from ValueError: engine gone" in line
    assert f"last complete checkpoint: {tmp_path / 'run' / 'step_2'}" in line and seen == [True]


def test_rl_progress_counters_can_be_read_while_a_batch_is_collected(tmp_path):
    trainer = rl_trainer(tmp_path)
    reader, done, read = trainer.pipeline.in_progress, threading.Event(), set()

    def watch():
        while not done.is_set():
            read.add(reader())
            time.sleep(0.001)

    thread = threading.Thread(target=watch)
    thread.start()
    try:
        trainer.train()
    finally:
        done.set()
        thread.join()
    assert any(not r.startswith("0 groups") for r in read) and any(not r.endswith(" 0 rollouts running") for r in read)


def opd_trainer(tmp_path, **options):
    from palingenesis.opd.config import OPDConfig
    from palingenesis.opd.trainer import OPDTrainer

    rows = [
        {"messages": [{"role": "user", "content": f"What is {i} plus 1?"}], "answer": str(i + 1)} for i in range(24)
    ]
    (tmp_path / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    model = tiny_policy(tmp_path / "student")
    settings = {
        "model.student": model,
        "model.use_liger_kernel": False,
        "teachers.big.model": model,
        "sources.math.format": "messages",
        "sources.math.path": str(tmp_path / "prompts.jsonl"),
        "sources.math.teacher": "big",
        "sources.math.dev_size": 4,
        "sources.math.max_new_tokens": 8,
        "rollout.backend": "hf",
        "rollout.batch_prompts": 2,
        "rollout.max_model_len": 256,
        "train.output_dir": str(tmp_path / "run"),
        "train.steps": 3,
        "train.eval_every": 2,
        "train.eval_samples": 2,
        "train.warmup_steps": 1,
        **options,
    }
    config = OPDConfig()
    for key, value in settings.items():
        config.set(key, value, "test")
    return OPDTrainer(config)


def test_the_log_of_a_distillation_run(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    opd_trainer(tmp_path).train()
    text = log_text(caplog)
    assert [s["step"] for s in parse_steps(text)] == [1, 2, 3] and [e["step"] for e in parse_evals(text)] == [0, 2, 3]
    for expected in (
        "startup: loading teacher big",
        "run: teachers     big (",
        "a run that is killed starts over",
        "progress: kl to big ",
        "end: finished",
        "step 0 -> step 3: dev_",
        "model written in",
    ):
        assert expected in text, expected


def test_a_distillation_run_that_stops_at_a_chunk(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    opd_trainer(tmp_path, **{"train.stop_at": 1}).train()
    text = log_text(caplog)
    assert "run: steps        0 to 1 of a schedule of 3" in text and "stop_at 1 reached" in text
    assert (
        "end: stopped" in text
        and f"with train.stop_at above 1, or 0, the same command continues from {tmp_path / 'run' / 'step_1'}" in text
    )

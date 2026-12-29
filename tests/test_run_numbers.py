"""What the numbers in a run's log and files are worth: errors of evaluations, metrics.jsonl, how rollouts end over every
group, alarms, and the verdicts of `pgs monitor` / `pgs loss` on them."""

import json
import logging
import math
import random
from types import SimpleNamespace

import pytest

from palingenesis import runlog, runstats
from palingenesis.agent_tooling import _verdict
from palingenesis.agent_tooling._logparse import parse_evals, parse_steps
from palingenesis.logging import MetricsFile, Tracker
from palingenesis.rl.trajectory import Trajectory

# --------------------------------------------------------------- statistics


def test_the_error_of_a_change_on_the_same_rows_is_that_of_the_differences():
    rng = random.Random(0)
    hard = [(rng.uniform(1, 200), 50) for _ in range(40)]  # (loss sum, tokens): what differs is mostly the batch
    better = [(loss - 5 + rng.gauss(0, 0.5), n) for loss, n in hard]
    mean, error = runstats.mean_error(hard)
    change, change_error = runstats.change_error(better, hard)
    assert mean == pytest.approx(sum(x for x, _ in hard) / 2000) and error > 0.1
    assert change == pytest.approx(-0.1, abs=0.01) and change_error < error / 50
    assert runstats.mean_error([(0.4, 1)] * 12)[1] == 0.0  # not the 1e-17 of rounding
    assert runstats.change_error(better[:-1], hard) is None  # other rows: nothing to pair


def test_mean_error_matches_repeated_sampling():
    rng = random.Random(1)

    def draw():
        return [(n * rng.gauss(2, 0.5), n) for n in (rng.randint(5, 50) for _ in range(60))]

    means = [sum(x for x, _ in u) / sum(n for _, n in u) for u in (draw() for _ in range(400))]
    centre = sum(means) / len(means)
    spread = math.sqrt(sum((m - centre) ** 2 for m in means) / (len(means) - 1))
    said = sum(runstats.mean_error(draw())[1] for _ in range(50)) / 50
    assert said == pytest.approx(spread, rel=0.15)


def test_held_out_scores_are_paired_with_the_first_evaluation_and_written_for_compare(tmp_path):
    from palingenesis.agent_tooling.compare import load_results

    held = runstats.HeldOut(tmp_path / "held_out")
    rows = [{"id": f"p{i}", "scores": [float(i % 2)], "tokens": [9]} for i in range(20)]
    first = held.add(0, [*rows, {"id": "p0", "scores": [1.0]}, {"id": "failed"}], 0.5)
    assert first["n"] == 21 and first["reward_se"] > 0 and "reward_change" not in first  # an id twice: two items
    assert held.describe() == [] and held.compare() == ""
    better = [{**row, "scores": [1.0]} if i < 6 else row for i, row in enumerate(rows)]
    second = held.add(50, better, 0.5)
    assert second["reward_change"] == pytest.approx(3 / 20) and second["pass@1"] == pytest.approx(13 / 20)
    assert held.describe()[0][0] == "change" and "step 50 against 0" in held.describe()[0][1]
    assert held.compare().endswith("step_50.jsonl")
    assert len(load_results(str(tmp_path / "held_out" / "step_0.jsonl"))) == 21
    resumed = runstats.HeldOut(tmp_path / "held_out", resumed=True)
    assert resumed.first == 0 and resumed.add(100, better, 0.5)["reward_change"] == pytest.approx(3 / 20)


# --------------------------------------------------------------- metrics.jsonl


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_every_metric_is_on_disk_without_a_tracker(tmp_path):
    options = SimpleNamespace(use_wandb=False, use_trackio=False, trackers=[], project="p", run_name="")
    tracker = Tracker.for_run(options, {}, str(tmp_path), None)
    tracker.log({"loss": 0.5, "health/x": 3, "image": object()}, 7)
    tracker.finish()
    assert tracker.file == str(tmp_path / "metrics.jsonl")
    (row,) = read(tmp_path / "metrics.jsonl")
    assert (row["loss"], row["health/x"], row["step"]) == (0.5, 3, 7) and "image" not in row and row["time"]
    Tracker.for_run(options, {}, str(tmp_path), "run1").log({"loss": 0.4}, 8)  # resumed: goes on
    assert [r["step"] for r in read(tmp_path / "metrics.jsonl")] == [7, 8]
    Tracker.for_run(options, {}, str(tmp_path), None).log({"loss": 0.9}, 1)  # a new run keeps the old file
    (old,) = tmp_path.glob("metrics.until-*.jsonl")
    assert len(read(old)) == 2 and [r["step"] for r in read(tmp_path / "metrics.jsonl")] == [1]
    options.metrics_file = False
    assert Tracker.for_run(options, {}, str(tmp_path / "off"), None).file == ""
    options.metrics_file = True
    assert Tracker.for_run(options, {}, "", None).file == ""  # no output directory: not in the current one


def test_pgs_loss_reads_the_metrics_file(tmp_path):
    from palingenesis.agent_tooling.check_loss import parse_losses_from_text

    file = MetricsFile(tmp_path / "metrics.jsonl", resuming=False)
    for step in (1, 2):
        file.write({"train/loss": 2.0 / step, "eval/loss": 9.0, "train/global_step": step}, step)
    file.write({"train/loss": math.nan, "train/global_step": 3}, 3)
    pairs = parse_losses_from_text((tmp_path / "metrics.jsonl").read_text())
    assert pairs[:2] == [(1, 2.0), (2, 1.0)] and pairs[2][0] == 3 and math.isnan(pairs[2][1])


# --------------------------------------------------------------- reproducing a run


def test_the_config_is_written_without_its_secrets(tmp_path):
    from palingenesis.rl.config import RLConfig

    config = RLConfig()
    config.set("train.seed", 7)
    config.set("logging.project", "x")
    config.rewards = {"judge": {"api_key": "sk-1234", "weight": 1.0}}
    rows = dict(runstats.config_facts(config, tmp_path / "out" / "rl_config.json"))
    text = (tmp_path / "out" / "rl_config.json").read_text()
    assert json.loads(text)["train"]["seed"] == 7 and "sk-1234" not in text + str(rows)
    assert "train.seed=7" in rows["options"] and rows["options"].startswith("3 not the default")


# --------------------------------------------------------------- RL: how rollouts end


def rollout(reward, tokens, finish="stop", **info):
    t = Trajectory(row={"task": "a"}, group=0, prompt_ids=[1], messages=[], tokens=[5] * tokens, mask=[True] * tokens)
    t.logprobs, t.reward, t.finish, t.info = [-1.0] * tokens, reward, finish, info
    t.scored = finish != "error"
    return t


def outcome(groups):
    from palingenesis.rl.config import RLConfig
    from palingenesis.rl.pipeline import RLPipeline

    return RLPipeline._outcome_stats(SimpleNamespace(config=RLConfig(), sampler=None), groups)


def test_failures_of_groups_that_do_not_train_are_counted():
    cut = [rollout(0.0, 40, "length") for _ in range(4)]  # equal rewards: dropped before `truncated` is computed
    mixed = [rollout(1.0, 10), rollout(1.0, 12), rollout(0.0, 30), rollout(0.0, 28)]
    solved = [rollout(1.0, 10) for _ in range(4)]
    failed = [rollout(0.0, 0, "error") for _ in range(4)]  # no reward at all: not among the scored
    out = outcome([cut, mixed, solved, failed])
    assert out["outcome/truncated"] == 0.25 and out["outcome/rollout_errors"] == 0.25 and out["outcome/rollouts"] == 16
    assert out["outcome/all_fail"] == pytest.approx(1 / 3) and out["outcome/all_pass"] == pytest.approx(1 / 3)
    assert out["outcome/len_pass"] < out["outcome/len_fail"] and out["outcome/len_corr"] < -0.9
    only_failed = outcome([failed])
    assert only_failed["outcome/rollout_errors"] == 1.0 and "outcome/reward_all" not in only_failed


def test_length_correlation_leaves_out_the_difficulty_of_the_prompts():
    easy = [rollout(1.0, 10 + i) for i in (0, 1)] + [rollout(0.9, 10 + i) for i in (0, 1)]
    hard = [rollout(0.1, 500 + i) for i in (0, 1)] + [rollout(0.0, 500 + i) for i in (0, 1)]
    assert outcome([easy, hard])["outcome/len_corr"] == pytest.approx(0.0, abs=1e-6)


def test_the_step_line_starts_with_what_decides_and_counts_are_whole():
    line = runlog.metric_line(
        {"behavior/x": 0.1, "loss": 0.5, "outcome/pass@8": 0.7, "trained_tokens": 1234567.0, "kl/b": 1.0, "kl/a": 2.0},
        ("outcome/pass@", "kl/", "loss"),
    )
    assert line == "outcome/pass@8=0.7 kl/a=2 kl/b=1 loss=0.5 behavior/x=0.1 trained_tokens=1234567"
    assert runlog.number(86412.34) == "86412" and runlog.number(math.nan) == "nan" and runlog.number(3e-7) == "3e-07"


# --------------------------------------------------------------- alarms


def test_alarms_on_nan_at_once_and_on_a_distance_that_grows(caplog):
    caplog.set_level(logging.INFO)
    alarms = runlog.Alarms(logging.getLogger("t"), {}, 3, lowest={"kl/a": (2.0, "it moves away")}, finite=("loss",))
    for step, kl in enumerate([4.0, 2.0, 1.0, 1.0, 1.0, 1.2, 3.0, 4.0, 4.0], 1):
        alarms.check(step, {"kl/a": kl, "loss": math.nan if step in (4, 5) else 1.0})
    said = [r.getMessage() for r in caplog.records]
    assert [m for m in said if "loss" in m][0].startswith("alarm at step 4: loss is nan")
    assert sum("loss is nan" in m for m in said) == 1 and any("cleared at step 6: loss" in m for m in said)
    (moved,) = [m for m in said if m.startswith("alarm") and "kl/a" in m]
    assert "its lowest (1 at step 5" in moved and "limit 2x" in moved
    assert "loss not finite (steps 4 to 6)" in alarms.seen() and "kl/a (since step" in alarms.seen()


# --------------------------------------------------------------- verdicts


def sft(losses, evals=(), errors=""):
    found = dict(evals)
    return "\n".join(
        f"step={i} loss={loss:.4f} lr=1e-5" + (f" eval={found[i]:.4f} total=9{errors}" if i in found else "")
        for i, loss in enumerate(losses, 1)
    )


def verdicts(text):
    steps = parse_steps(text)
    return _verdict.judge_evals(parse_evals(text), steps), _verdict.judge_course(steps)


def falling(n=100):
    rng = random.Random(3)
    return [2 * math.exp(-i / 40) + 0.3 + rng.gauss(0, 0.03) for i in range(n)]


def test_an_evaluation_that_gets_worse_is_overfitting_only_beyond_its_error():
    rising = {20: 1.5, 40: 1.2, 60: 1.3, 80: 1.4, 100: 1.5}
    (found,), course = verdicts(sft(falling(), rising))
    assert found.startswith("WARNING: the held-out loss 1.5 (step 100) is 25% above its best, 1.2 at step 40")
    assert "overfitting" in found and not any(i.startswith("WARNING") for i in course)
    noisy = " eval_se=0.3 eval_change=0.1 eval_change_se=0.2"
    assert verdicts(sft(falling(), rising, noisy))[0] == []  # within two standard errors
    assert verdicts(sft(falling(), {20: 1.5, 40: 1.2, 60: 1.5}))[0] == []  # one worse evaluation is not a course


def test_a_loss_that_leaves_its_lowest_is_seen_and_noise_is_not():
    losses = falling(100) + [0.45 + i / 60 for i in range(60)]
    (found,) = verdicts(sft(losses))[1]
    assert found.startswith("WARNING: the training loss rose from")
    rng = random.Random(5)
    for seed in range(20):
        rng.seed(seed)
        flat = [1.0 + rng.gauss(0, 0.2) for _ in range(300)]
        assert not any(i.startswith("WARNING") for i in verdicts(sft(flat))[1]), seed


def test_rl_is_judged_by_the_reward_of_every_group(tmp_path, capsys):
    from palingenesis.agent_tooling import check_loss, monitor_run

    rng = random.Random(0)
    lines = []
    for i in range(1, 81):
        reward = (0.45 if i < 40 else 0.05) + rng.gauss(0, 0.02)
        lines.append(f"step {i} | outcome/reward_all={reward:.4f} reward=0.5 loss={i / 1000 - 0.04:.4f} time/step=3")
    log = tmp_path / "rl.log"
    log.write_text("\n".join(lines))
    for tool in (check_loss, monitor_run):
        with pytest.raises(SystemExit) as end:
            tool.main(["--log_file", str(log)])
        text = capsys.readouterr().out
        assert end.value.code == 1 and "the training reward fell from" in text
        assert "spikes detected" not in text and "Loss increased" not in text and "diverging" not in text
    log.write_text("\n".join(line.replace("reward_all=0.0", "reward_all=0.6") for line in lines))
    with pytest.raises(SystemExit) as end:
        monitor_run.main(["--log_file", str(log), "--brief"])
    assert end.value.code == 0 and " reward_all=0.6" in capsys.readouterr().out


def test_the_time_left_is_the_one_the_run_gave():
    (step,) = parse_steps("step=5 loss=1.0 total=100 left=~1h03m eval_se=0.1")
    assert step["left"] == 3780 and step["total"] == 100
    assert parse_evals("step=5 eval=1.0 total=9 eval_se=0.1 eval_change_se=0.02")[0]["change_se"] == 0.02


# --------------------------------------------------------------- reports


def test_flips_that_sampling_alone_gives():
    from palingenesis.diff_run import _chance_of_flip

    assert _chance_of_flip([1.0, 0.0], [0.0, 0.0], 0.5) == 1.0  # one success of four: it is on one side
    assert _chance_of_flip([1.0, 1.0], [1.0, 1.0], 0.5) == 0.0
    assert _chance_of_flip([1.0, 1.0], [0.0, 0.0], 0.5) == pytest.approx(1 / 3)
    assert _chance_of_flip([1.0], [0.0], 0.5) is None and _chance_of_flip([0.3, 0.2], [0.1, 0.4], 0.5) is None


def test_a_late_problem_is_not_hidden_by_the_steps_before_it():
    from palingenesis.agent_tooling.rollouts import analyze

    def records(late):
        for step in range(1, 10):
            for i in range(60):
                cut = step > 6 and i < late
                yield {"step": step, "trajectory_id": f"{step}-0-{i}", "finish": "length" if cut else "stop"}

    report = analyze(records(late=30))
    assert report["finish"]["length"] < 0.2 and report["last_third"]["steps"] == [7, 9]
    (alarm,) = report["alarms"]
    assert alarm.startswith("last third: length_share 0.500 > 0.2 (steps 7 to 9, 180 rollouts")
    assert analyze(records(late=13))["alarms"] == []  # 22%: above the limit, not beyond chance


def test_compare_says_what_it_could_have_seen():
    from palingenesis.agent_tooling.compare import compare

    rng = random.Random(2)
    a = {str(i): {"scores": [float(rng.random() < 0.5)], "cluster": None} for i in range(200)}
    b = {str(i): {"scores": [float(rng.random() < 0.5)], "cluster": None} for i in range(200)}
    report = compare(a, b, [1], 0.5, 2000, 0.95, 0)
    assert sum(report["flips"].values()) == 200 and report["flips"]["higher"] > 0
    assert report["detectable_diff"] == pytest.approx(2.8 * math.sqrt(0.5 / 200), rel=0.15)


# --------------------------------------------------------------- several ranks


def _sum_over_ranks(rank, init, queue):
    import torch.distributed as dist

    from palingenesis.distill.distiller import Distiller

    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=2)
    counts = {"kd_sum": 10.0, "kd_tokens": 10.0, "tokens": 20.0} if rank == 0 else {"tokens": 20.0, "ce_sum": 40.0}
    queue.put((rank, Distiller.pop_metrics(SimpleNamespace(_counts=counts), all_ranks=True)))
    dist.barrier()
    dist.destroy_process_group()


def test_distillation_metrics_are_over_all_ranks(tmp_path):
    import torch.multiprocessing as mp

    queue = mp.get_context("spawn").Queue()
    context = mp.spawn(_sum_over_ranks, (f"file://{tmp_path / 'init'}", queue), nprocs=2, join=False)
    found = dict(queue.get(timeout=120) for _ in range(2))
    while not context.join():
        pass
    assert found[0] == found[1] == {"train/kd_loss": 1.0, "train/gold_ce": 1.0, "train/kd_coverage": 0.25}


# --------------------------------------------------------------- edge cases


def test_updates_since_handles_empty_unclipped_and_non_finite_intervals():
    assert runstats.Updates(0.0).since() == ""
    u = runstats.Updates(1.0)
    u.add(float("nan"), skipped=True)
    assert u.since() == "0 of 1 updates clipped at 1, 1 skipped as spikes"
    u.add(0.5)
    assert "norm median 0.5" in u.since()
    # A subsequent interval with only non-finite norms must not reuse norms from the prior interval
    u.add(float("nan"), skipped=True)
    text = u.since()
    assert "norm median" not in text and "1 skipped as spikes" in text


def test_held_out_handles_empty_resume_file_and_no_folder(tmp_path):
    folder = tmp_path / "held_out"
    folder.mkdir()
    (folder / "step_0.jsonl").write_text("", encoding="utf-8")
    resumed = runstats.HeldOut(folder, resumed=True)
    assert resumed.first == -1
    (folder / "step_0.jsonl").write_text(json.dumps({"id": "a", "scores": []}) + "\n", encoding="utf-8")
    assert runstats.HeldOut(folder, resumed=True).first == -1
    in_mem = runstats.HeldOut(None, resumed=True)
    assert in_mem.add(0, [{"id": "a", "scores": [1.0]}, {"id": "b", "scores": [0.0]}], 0.5)["n"] == 2
    assert in_mem.compare() == ""


def test_config_facts_skips_disk_without_path_and_caps_huge_options():
    from palingenesis.rl.config import RLConfig

    config = RLConfig()
    config.model.stop_tokens = [f"tok_{i}" for i in range(1000)]
    rows = dict(runstats.config_facts(config, None))
    assert "no output directory" in rows["config"] and "chars)" in rows["options"] and len(rows["options"]) < 400


def test_verdict_handles_zero_baseline_and_zero_standard_error():
    zero_to_half = [{"step": i, "loss": 0.1, "outcome/reward_all": 0.0 if i <= 10 else 0.5} for i in range(1, 31)]
    course = _verdict.describe_course(zero_to_half)
    assert "+0.5: a clear change" in course and "%" not in course
    tiny_drop = [{"step": i, "loss": 0.1, "outcome/reward_all": 0.0 if i <= 20 else -0.001} for i in range(1, 31)]
    assert _verdict.judge_course(tiny_drop) == []
    zero_se = [
        {"step": 10, "loss": 1.0, "change_se": 0.0},
        {"step": 20, "loss": 1.00001, "change_se": 0.0},
        {"step": 30, "loss": 1.00001, "change_se": 0.0},
    ]
    assert _verdict.judge_evals(zero_se, []) == []
    zero_best = [{"step": 10, "reward": 0.0}, {"step": 20, "reward": -0.001}, {"step": 30, "reward": -0.001}]
    assert _verdict.judge_evals(zero_best, []) == []


def test_ansi_logs_rl_metrics_jsonl_and_all_nan_rewards(tmp_path, capsys):
    from palingenesis.agent_tooling import check_loss, monitor_run

    fmt = runlog.TerminalFormatter("[rank 0] %(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    rec1 = logging.LogRecord("t", logging.INFO, "", 0, "step=1 loss=1.5 lr=1e-5 tok/s=10 grad_norm=1.0 dt=1.0s total=10 left=9s", (), None)
    rec2 = logging.LogRecord("t", logging.ERROR, "", 0, "end: failed  2026-12-30 10:00:01, while training: OOM (no checkpoint)", (), None)
    ansi_log = tmp_path / "ansi.log"
    ansi_log.write_text(fmt.format(rec1) + "\n" + fmt.format(rec2) + "\n")
    assert [s["step"] for s in parse_steps(ansi_log.read_text())] == [1]
    assert monitor_run.log_state(str(ansi_log), ansi_log.read_text())["ended"][0] == "failed"

    # Startup failure with 0 steps is CRASHED, not NO_DATA
    startup_fail = tmp_path / "fail0.log"
    startup_fail.write_text("[rank 0] 10:00:01 | ERROR | end: failed  2026-12-30 10:00:01, while loading: OOM (no checkpoint)\n")
    with pytest.raises(SystemExit) as ended:
        monitor_run.main(["--log_file", str(startup_fail), "--brief"])
    assert ended.value.code == 1 and capsys.readouterr().out.startswith("[CRASHED]")

    # `end: next` without a `| run: ` header and `train.steps: null` in config
    tailed = tmp_path / "tailed.log"
    tailed.write_text("[rank 0] 10:00:01 | INFO | step=1 loss=1.0 lr=1e-5 dt=1.0s total=10 left=9s\n[rank 0] 10:00:02 | INFO | end: next  pgs eval --model out/final\n")
    assert monitor_run.log_state(str(tailed), tailed.read_text())["next"] == ["pgs eval --model out/final"]
    cfg = tmp_path / "null_steps.yaml"
    cfg.write_text("train:\n  steps: null\n")
    assert monitor_run._last_step(monitor_run.Parser(), str(cfg)) is None

    # RL metrics.jsonl is classified as RL, and all-NaN RL rewards do not crash check_loss
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text(
        "\n".join(json.dumps({"step": i, "loss": i * 0.1, "outcome/reward_all": 0.5}) for i in range(1, 25)) + "\n"
    )
    assert check_loss.analyze_log(metrics.read_text()).kind == "rl"
    assert check_loss._score_facts("step 1 | loss=0.1 outcome/reward_all=nan reward=nan\n") == [
        ("Reward", "all non-finite [outcome/reward_all]")
    ]


def test_health_weight_norm_uses_local_shard():
    import torch

    from palingenesis.health import _weight_norm

    class FakeDTensor:
        def __init__(self, local):
            self._local = local

        def detach(self):
            return self

        def to_local(self):
            return self._local

        def float(self):
            raise AssertionError("must not call .float() on DTensor directly")

    t = torch.tensor([[3.0, 4.0]])
    assert _weight_norm(FakeDTensor(t)) == pytest.approx(5.0)

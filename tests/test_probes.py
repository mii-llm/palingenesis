"""The measurements that cost something (palingenesis.probes): what they give is right, turning them on changes nothing of
the training, and off they are not there."""

import json
import math
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from distill_helpers import cpu_config, run_cpu, save_model, tokenizer, write_rows

from palingenesis import probes
from palingenesis.config import ConfigError

IGN = probes.IGNORE_INDEX


def one_process(**more):
    return SimpleNamespace(world=1, fsdp=False, gather=lambda x: [x], reshard=lambda m: None, **more)


# ─────────────────────────────────────────────────────────────── the size of an update


def test_update_ratio_is_the_relative_size_of_the_step_by_part():
    named = {
        "model.embed_tokens.weight": torch.ones(10, 4),
        "model.layers.0.mlp.weight": torch.full((8, 8), 2.0),
        "model.layers.5.mlp.weight": torch.full((8, 8), 2.0),
        "lm_head.weight": torch.ones(4, 10),
    }
    ratio = probes.UpdateRatio(1)
    ratio.before(named.items())
    named["model.layers.5.mlp.weight"] += 0.02
    out = ratio.after()
    assert out["update/ratio_last"] == pytest.approx(0.01, rel=1e-4)
    assert out["update/ratio_embed"] == out["update/ratio_first"] == out["update/ratio_head"] == 0.0
    weights = math.sqrt(40 + 2 * 64 * 4 + 40)
    assert out["update/ratio"] == pytest.approx(0.02 * 8 / weights, rel=1e-4)
    assert not ratio._before  # nothing is kept between the steps that are measured
    assert [s for s in range(1, 13) if probes.UpdateRatio(4).due(s)] == [4, 8, 12]


def test_update_ratio_of_a_large_tensor_is_estimated_from_random_positions():
    torch.manual_seed(0)
    w = torch.randn(1500, 1000)
    change = torch.randn(1500, 1000) * 1e-3 * (1 + torch.arange(1000) / 100)  # large in some columns
    ratio, state = probes.UpdateRatio(1), torch.random.get_rng_state()
    ratio.before([("w", w)])
    assert ratio._before[0][3].numel() == 16_384 and ratio._before[0][3].element_size() == 4  # all that is kept
    w += change
    assert ratio.after()["update/ratio"] == pytest.approx(float(change.norm() / (w - change).norm()), rel=0.03)
    assert torch.equal(torch.random.get_rng_state(), state)  # the run's random numbers are not touched


def test_update_ratio_keeps_a_bounded_sample_whatever_the_number_of_tensors():
    named = [(f"model.layers.{i % 4}.experts.{i}.w", torch.randn(64, 32)) for i in range(600)]
    ratio = probes.UpdateRatio(1, total=60_000)
    ratio.before(named)
    assert sum(old.numel() for *_, old in ratio._before) == 60_000
    change = [torch.randn_like(w) * 1e-3 for _, w in named]
    exact = math.sqrt(sum(float(c.square().sum()) for c in change) / sum(float(w.square().sum()) for _, w in named))
    for (_, w), c in zip(named, change):
        w += c
    assert ratio.after()["update/ratio"] == pytest.approx(exact, rel=0.03)


def test_the_parts_are_those_of_the_model_not_of_the_trained_layers():
    ratio, w = probes.UpdateRatio(1, layers=12), torch.ones(4)
    ratio.before([("model.layers.1.w", w)])  # the only layer that is trained
    assert "update/ratio_first" in ratio.after()


def test_modes_are_kept_module_by_module():
    model = torch.nn.Sequential(torch.nn.Dropout(), torch.nn.Dropout())
    model.train()
    model[1].eval()  # held there by a plugin
    with probes.kept_modes(model):
        model.eval()
        model.train()
    assert model.training and model[0].training and not model[1].training


# ─────────────────────────────────────────────────────────────── the loss on chosen rows


def test_row_batches_are_no_larger_than_a_training_micro_batch():
    shapes = []

    def loss(batches):
        shapes.extend(tuple(b["input_ids"].shape) for b in batches)
        return [(1.0, 1) for _ in batches]

    lengths = [10, 60, 64, 65, 100, 128, 300, 500]
    docs = [{"input_ids": torch.ones(n, dtype=torch.long), "labels": torch.ones(n, dtype=torch.long), "source": -1} for n in lengths]  # fmt: skip
    probes.RowScorer(loss, 0, [], tokens=256).score(docs)
    assert shapes == [(3, 64), (2, 128), (1, 128), (1, 320), (1, 512)]  # one longer document is a batch of its own


def test_the_probe_of_a_resumed_run_has_the_same_rows(tmp_path, caplog):
    scorer = probes.RowScorer(lambda batches: [(float(b["input_ids"].sum()), 1) for b in batches], 0, [], tokens=64)
    batch = {"input_ids": torch.arange(1, 9).reshape(2, 4), "labels": torch.ones(2, 4, dtype=torch.long),
             "attention_mask": torch.ones(2, 4, dtype=torch.long)}  # fmt: skip
    first = probes.TrainProbe(2, scorer, tmp_path / "p.pt", resumed=False)
    first.see(batch)
    found = first.evaluate(1)
    assert "train_probe/loss_se" not in found  # two batches: a guess
    again = probes.TrainProbe(3, scorer, tmp_path / "p.pt", resumed=True)
    again.see({k: v + 1 for k, v in batch.items()})
    assert again.evaluate(2)["train_probe/loss"] == found["train_probe/loss"]
    assert "goes on with the 2 rows" in caplog.text
    probes.TrainProbe(3, scorer, tmp_path / "other.pt", resumed=True)
    assert "takes the first rows after the resume" in caplog.text


def test_packed_rows_are_cut_into_their_documents():
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4, 5, 0, 0, 0]]),
        "labels": torch.tensor([[IGN, 2, 3, IGN, 5, IGN, IGN, IGN]]),
        "position_ids": torch.tensor([[0, 1, 2, 0, 1, 0, 1, 2]]),  # two documents and the padding
        "source_ids": torch.tensor([[4, 4, 4, 1, 1, -1, -1, -1]]),
    }
    docs = probes.documents(batch)
    assert [(d["input_ids"].tolist(), d["source"]) for d in docs] == [([1, 2, 3], 4), ([4, 5], 1)]
    padded = {"input_ids": torch.tensor([[1, 2, 0], [3, 4, 5]]), "labels": torch.tensor([[IGN, 2, IGN], [3, IGN, IGN]]),
              "attention_mask": torch.tensor([[1, 1, 0], [1, 1, 1]])}  # fmt: skip
    docs = probes.documents(padded)  # the second row's only label is on its first token, which nothing predicts
    assert [d["input_ids"].tolist() for d in docs] == [[1, 2]] and docs[0]["source"] == -1


def test_names_of_sources_can_be_metric_names():
    found = probes.metric_names([{"dataset": "org/Some Set"}, {"name": "code"}, {"dataset": "/d/code.jsonl"}, {}])
    assert found == ["Some_Set", "code", "code_2", "source_3"]
    assert probes.metric_names([{"name": n} for n in ("other", "a", "a", "a_2")]) == ["other_0", "a", "a_2", "a_2_3"]


# ─────────────────────────────────────────────────────────────── pgs train


@pytest.fixture(scope="module")
def student(tmp_path_factory):
    path = tmp_path_factory.mktemp("student")
    save_model(path, tokenizer())
    return path


def sft(tmp_path, student, name, **options):
    a, b = write_rows(tmp_path / "a.jsonl"), write_rows(tmp_path / "b.jsonl")
    c = cpu_config(tmp_path, student, a)
    c.data.sources = [{"dataset": str(a), "name": "easy"}, {"dataset": str(b), "name": "hard"}]
    c.data.eval_dataset, c.data.eval_every, c.data.eval_samples = str(a), 2, 8
    c.train.output_dir = str(tmp_path / name)
    for key, value in options.items():
        setattr(c.logging, key, value)
    return c


def metrics_of(config) -> dict[int, dict]:
    with open(f"{config.train.output_dir}/metrics.jsonl") as f:
        out: dict[int, dict] = {}
        for row in map(json.loads, f):
            out.setdefault(row["step"], {}).update(row)
        return out


def weights(config):
    from safetensors.torch import load_file

    return load_file(f"{config.train.output_dir}/final/model.safetensors")


def test_probes_measure_and_leave_the_training_bit_identical(tmp_path, student, caplog):
    caplog.set_level("INFO")
    off = sft(tmp_path, student, "off")
    run_cpu(off)
    on = sft(tmp_path, student, "on", update_ratio_every=1, train_probe_rows=6, source_loss_every=2)
    caplog.clear()
    run_cpu(on)
    a, b = weights(off), weights(on)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    plain, measured = metrics_of(off), metrics_of(on)
    assert [m.get("train/loss") for m in plain.values()] == [m.get("train/loss") for m in measured.values()]
    assert [m.get("eval/loss") for m in plain.values()] == [m.get("eval/loss") for m in measured.values()]
    assert not any(k.startswith(("update/", "train_probe/", "source/")) for m in plain.values() for k in m)

    assert all(0 < measured[s]["update/ratio"] < 1 for s in (1, 2, 3, 4))
    assert "train_probe/loss" not in measured[1] and "train_probe/loss_change" in measured[4]
    assert measured[4]["train_probe/gap"] == pytest.approx(measured[4]["eval/loss"] - measured[4]["train_probe/loss"])
    names = {k.split("/")[1] for k in measured[2] if k.startswith("source/")}
    assert names and names <= {"easy", "hard"} and "source/easy/loss" not in measured[1]
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("step=4 "))
    assert " update_ratio=" in line and " train_probe=" in line and " by_source=" in line
    from palingenesis.agent_tooling._logparse import parse_steps

    assert parse_steps(line)[0]["loss"] == pytest.approx(measured[4]["train/loss"], abs=1e-3)

    # the probe's figure is the cross-entropy of its rows under the final weights
    import transformers

    model = transformers.AutoModelForCausalLM.from_pretrained(f"{on.train.output_dir}/final", dtype=torch.float32)
    docs = torch.load(f"{on.train.output_dir}/train_probe.pt", weights_only=True)
    assert len(docs) == 6
    total = tokens = 0.0
    with torch.no_grad():
        for d in docs:
            logits, labels = model(d["input_ids"][None]).logits[0, :-1], d["labels"][1:]
            total += float(F.cross_entropy(logits, labels, ignore_index=IGN, reduction="sum"))
            tokens += int((labels != IGN).sum())
    assert measured[4]["train_probe/loss"] == pytest.approx(total / tokens, rel=1e-3)


def test_a_probe_step_between_log_steps_is_logged_too(tmp_path, student):
    c = sft(tmp_path, student, "sparse", update_ratio_every=1)
    c.train.logging_steps, c.data.eval_dataset = 4, ""
    run_cpu(c)
    found = metrics_of(c)
    assert all("update/ratio" in found[s] for s in (1, 2, 3, 4)) and "train/loss" not in found[1]


def test_probes_with_fsdp_on_two_ranks(tmp_path, student):
    import parallel_helpers

    found = {}
    for name, options in (
        ("off", {}),
        ("on", {"update_ratio_every": 1, "train_probe_rows": 5, "source_loss_every": 1}),
    ):
        c = sft(tmp_path, student, name, **options)
        c.parallel.fsdp = True
        found[name] = parallel_helpers.run(c, 2), metrics_of(c)
    assert found["on"][0]["weights"] == found["off"][0]["weights"]
    measured = found["on"][1]
    assert all(0 < measured[s]["update/ratio"] < 1 for s in (1, 2, 3, 4)) and measured[4]["train_probe/loss"] > 0
    assert any(k.startswith("source/") for k in measured[3])


def test_off_the_module_is_not_even_imported():
    code = "import sys, palingenesis.train, palingenesis.rl.trainer, palingenesis.opd.trainer, palingenesis.opd.trace_trainer;"
    code += "sys.exit('palingenesis.probes' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
    from palingenesis.config import Config
    from palingenesis.opd.config import OPDConfig
    from palingenesis.opd.trainer import OPDTrainer
    from palingenesis.rl.config import RLConfig
    from palingenesis.rl.trainer import RLTrainer

    options = {"update_ratio_every", "train_probe_rows", "source_loss_every", "update_kl_every", "dev_kl_per_prompt"}
    seen = set()
    for config in (Config(), RLConfig(), OPDConfig()):
        for name in options:
            if hasattr(config.logging, name):
                seen.add(name)
                assert not getattr(config.logging, name), name
    assert seen == options
    assert RLTrainer.update_kl is RLTrainer.update_ratio is OPDTrainer.update_ratio is None


@pytest.mark.parametrize(
    "settings, said",
    [
        ({"logging.update_ratio_every": -1}, "must be >= 0"),
        ({"logging.update_ratio_every": 5, "memory.gradient_release": True}, "gradient_release"),
        ({"logging.source_loss_every": 5}, "there is none"),
        ({"logging.train_probe_rows": 5, "dpo.enabled": True}, "does not support dpo.enabled"),
        ({"logging.train_probe_rows": 5, "data.eval_every": 0}, "eval_every"),
        ({"logging.update_ratio_every": 5, "parallel.tp_degree": 2}, "tp_degree"),
    ],
)
def test_where_a_probe_cannot_measure_is_an_error(settings, said):
    from palingenesis.config import Config

    config = Config()
    for key, value in settings.items():
        section, option = key.split(".")
        setattr(getattr(config, section), option, value)
    with pytest.raises(ConfigError, match=said):
        config.validate()


# ─────────────────────────────────────────────────────────────── pgs rl


def rl_trainer(tmp_path, name, **options):
    from test_rl import tiny_policy

    from palingenesis.rl.config import RLConfig
    from palingenesis.rl.trainer import RLTrainer

    rows = [{"prompt": f"What is {i} plus {i + 1}?", "answer": str(2 * i + 1)} for i in range(20)]
    (tmp_path / "data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    config = RLConfig()
    for key, value in {
        "model.policy": tiny_policy(tmp_path),
        "model.use_liger_kernel": False,
        "model.chat_template_kwargs": {"enable_thinking": False},
        "data.dataset": str(tmp_path / "data.jsonl"),
        "rollout.backend": "hf",
        "rollout.batch_prompts": 3,
        "rollout.group_size": 4,
        "rollout.max_new_tokens": 8,
        "train.output_dir": str(tmp_path / name),
        "train.steps": 3,
        "train.learning_rate": 1e-3,
        "train.warmup_steps": 1,
        **options,
    }.items():
        config.set(key, value)
    trainer = RLTrainer(config, rewards=[lambda completion: len(completion) / 40])
    logged = []
    trainer._log = lambda kind, metrics, step: logged.append((kind, step, dict(metrics)))
    return trainer, logged


@pytest.mark.parametrize("options", [{}, {"lora.rank": 4, "lora.alpha": 8.0}, {"train.packing": "tree"}],
                         ids=["full", "lora", "tree"])  # fmt: skip
def test_update_kl_in_a_run(tmp_path, options):
    found = {}
    for name, more in (("off", {}), ("on", {"logging.update_kl_every": 2, "logging.update_ratio_every": 2})):
        torch.manual_seed(0)
        trainer, logged = rl_trainer(tmp_path, name, **options, **more)
        trainer.train()
        steps = {step: m for kind, step, m in logged if kind == "step"}
        found[name] = steps, {k: v.clone() for k, v in trainer.model.state_dict().items()}
    (plain, a), (measured, b) = found["off"], found["on"]
    # two runs without a probe agree to about 1e-6 (the rollouts of a batch finish in any order); see the next test
    assert all(torch.allclose(a[k], b[k], atol=1e-5) for k in a)
    assert [m["loss"] for m in plain.values()] == pytest.approx([m["loss"] for m in measured.values()], abs=1e-5)
    assert not any("update" in k for m in plain.values() for k in m)
    assert "policy/update_kl" not in measured[1] and "update/ratio" not in measured[3]
    assert measured[2]["policy/update_kl"] > 0 and measured[2]["policy/update_kl_se"] > 0
    assert measured[2]["time/update_kl"] > 0 and "policy/update_kl_floor" not in measured[2]  # fp32: nothing is rounded
    assert measured[2]["update/ratio"] > 0 and measured[2]["policy/update_kl_rollouts"] in (1, 2, 4, 8)


@pytest.mark.parametrize("options", [{}, {"train.packing": "tree"}, {"lora.rank": 4, "lora.alpha": 8.0}], ids=["full", "tree", "lora"])  # fmt: skip
def test_update_kl_leaves_a_step_bit_identical(tmp_path, options):
    trainer, _ = rl_trainer(tmp_path, "step", **options, **{"logging.update_kl_every": 1})
    groups = made_up_groups()
    params = [p for p in trainer.model.parameters() if p.requires_grad]
    start = [p.detach().clone() for p in trainer.model.parameters()]
    try:
        found = []
        for probing in (False, True):
            state = torch.random.get_rng_state()
            if probing:
                trainer.update_kl.before(groups, 1)
            stats = trainer._train_step(groups)
            if probing:
                trainer.update_kl.after()
            assert torch.equal(torch.random.get_rng_state(), state) and trainer.model.training
            found.append((stats["loss"], [p.grad.clone() if p.grad is not None else None for p in params]))
            trainer.opt.zero_grad(set_to_none=True)
        (loss_a, a), (loss_b, b) = found
        assert loss_a == loss_b and any(g is not None and g.any() for g in a)
        assert all((x is None and y is None) or torch.equal(x, y) for x, y in zip(a, b))
        assert all(torch.equal(p, q) for p, q in zip(trainer.model.parameters(), start))
    finally:
        trainer.pipeline.close()


def made_up_groups():
    from palingenesis.rl.trajectory import Trajectory

    torch.manual_seed(1)
    ids = torch.randint(5, 900, (6, 14)).tolist()
    groups = []
    for g in range(3):
        groups.append([])
        for i, tokens in enumerate(ids[2 * g : 2 * g + 2]):
            t = Trajectory(row={}, group=g, prompt_ids=[7, 8, 9 + g], messages=[], tokens=tokens, mask=[True] * 14)
            t.logprobs, t.reward, t.scored = [-11.9] * 14, float(i), True
            groups[-1].append(t)
    return groups


def test_update_kl_is_zero_without_an_update_and_the_estimate_of_the_kl_with_one(tmp_path):
    trainer, _ = rl_trainer(tmp_path, "kl", **{"logging.update_kl_every": 1})
    model, probe = trainer.model, trainer.update_kl
    try:
        groups = made_up_groups()
        model.train()
        probe.before(groups, 1)
        assert model.training and len(probe._rows[0]) == 4  # of 6: a power of two
        assert probe.after()["policy/update_kl"] == 0.0

        def direct(t):
            with torch.no_grad():
                lp = torch.log_softmax(model(torch.tensor([t.prompt_ids + t.tokens])).logits[0].double(), -1)
            at = torch.arange(2, 16)
            return lp[at, torch.tensor(t.tokens)]

        probe.before(groups, 1)
        rows = probe._rows[0]
        old = torch.cat([direct(t) for t in rows])
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.05 * torch.randn_like(p) * p.abs().mean())
        r = torch.cat([direct(t) for t in rows]) - old
        out = probe.after()
        assert out["policy/update_kl"] == pytest.approx(float((r.exp() - r - 1).mean()), rel=0.02)

        # the floor: what the rounding gives without an update, and nothing of the nudge stays
        probe.rounds, probe._measured = True, 0
        probe.before(groups, 1)
        out = probe.after()
        assert out["policy/update_kl"] == 0.0 < out["policy/update_kl_floor"] < 1e-2
        assert not model.get_input_embeddings()._forward_hooks
        probe.rounds = False
        assert probe._rows == [] and probe._old == []

        # rollouts of a broken verifier, without a trained token, or of a rewritten context are not taken
        groups[0][0].scored, groups[1][0].mask = False, [False] * 14
        chosen = probe.choose(groups, 1)
        assert not any(t is groups[0][0] or t is groups[1][0] for t in chosen)
        probe.micro_tokens = 40  # two rows of 16
        assert len(probe.choose(groups, 1)) == 2 and len({t.group for t in probe.choose(groups, 1)}) == 2
        assert probe.choose([], 1) == []
    finally:
        trainer.pipeline.close()


def test_a_measured_rl_step_is_logged_whatever_log_every(tmp_path):
    trainer, logged = rl_trainer(tmp_path, "sparse", **{"logging.update_kl_every": 2, "logging.log_every": 10})
    trainer.train()
    steps = {step: m for kind, step, m in logged if kind == "step"}
    assert sorted(steps) == [1, 2] and "policy/update_kl" in steps[2]


# ─────────────────────────────────────────────────────────────── pgs distill


def test_dev_kl_per_prompt_gives_the_same_figure_with_an_error(tmp_path):
    import inspect

    import test_opd_packing as helpers

    from palingenesis.opd.trainer import OPDTrainer

    class Folders:
        def mktemp(self, name, **_):
            (tmp_path / name).mkdir(exist_ok=True)
            return tmp_path / name

    paths = inspect.unwrap(getattr(helpers.models, "__wrapped__", None) or helpers.models._get_wrapped_function())(
        Folders()
    )
    found = {}
    for alone in (False, True):
        config = helpers.make_config(
            tmp_path,
            paths["qwen3"],
            packing="tree",
            **{"logging.dev_kl_per_prompt": alone, "logging.update_ratio_every": 2, "logging.log_every": 10},
        )
        trainer = OPDTrainer(config)
        logged = []
        trainer._log = lambda kind, metrics, step, to=logged: to.append((kind, metrics))
        torch.manual_seed(0)
        trainer.train()
        found[alone] = logged
    first = {alone: next(m for kind, m in logged if kind == "eval") for alone, logged in found.items()}
    assert "dev_kl_se/chat" not in first[False] and first[True]["dev_kl_se/chat"] > 0  # 4 prompts, one micro-batch
    assert first[True]["dev_kl/chat"] == pytest.approx(first[False]["dev_kl/chat"], rel=1e-3)
    steps = [m for kind, m in found[True] if kind == "step"]
    assert len(steps) > 1 and all(m["update/ratio"] > 0 for m in steps[1:])  # logged whatever log_every


# ─────────────────────────────────────────────────────────────── several ranks


def _two_ranks(rank, init, queue):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=2)
    ratio = probes.UpdateRatio(1)
    w = torch.full((4,), float(rank + 1))  # this rank's shard
    ratio.before([("layers.0.w", w)])
    w += 0.1
    out = ratio.after()

    calls = []

    def loss(batches):
        calls.append(len(batches))
        return [(float(b["input_ids"].sum()), int((b["labels"] != IGN).sum())) for b in batches]

    scorer = probes.RowScorer(loss, 0, ["a", "b"], tokens=256)
    docs = [{"input_ids": torch.tensor([1, 10 * rank + i]), "labels": torch.tensor([IGN, 1]), "source": rank}
            for i in range(5 if rank else 9)]  # fmt: skip
    units = scorer.score(scorer.gather(docs))
    queue.put((rank, out, units, calls))
    dist.barrier()
    dist.destroy_process_group()


def test_probes_over_two_ranks(tmp_path):
    import torch.multiprocessing as mp

    queue = mp.get_context("spawn").Queue()
    context = mp.spawn(_two_ranks, (f"file://{tmp_path / 'init'}", queue), nprocs=2, join=False)
    found = sorted(queue.get(timeout=120) for _ in range(2))
    while not context.join():
        pass
    (_, ratio0, units0, calls0), (_, ratio1, units1, calls1) = found
    assert ratio0 == ratio1 and ratio0["update/ratio"] == pytest.approx(
        0.1 * math.sqrt(8) / math.sqrt(4 + 16), rel=1e-4
    )
    assert units0 == units1 and calls0 == calls1 == [3]  # five batches: three forwards on both ranks
    assert sum(x for x, _ in units0[0]) == 9 + sum(range(9)) and sum(n for _, n in units0[1]) == 5

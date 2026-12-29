"""pgs bench: the kernel classification, the GPU-busy union, variant parsing, the report, and the meter inside a
real (CPU) training run."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from palingenesis.agent_tooling.bench import (  # noqa: E402
    busy_time,
    kernel_kind,
    parse_variant,
    report,
    summarize_profile,
)


@pytest.mark.parametrize(
    "name, kind",
    [
        ("ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_stages_64x3_tn", "matmul"),
        ("chunk_gated_delta_rule_fwd_kernel_h_blockdim64", "linear attention"),
        ("chunk_bwd_kernel_dqkwg", "linear attention"),
        ("void causal_conv1d_channellast_bwd_kernel<Causal_conv1d_channellast_bwd_kernel_traits<128, 4>>", "conv1d"),
        ("void at::native::(anonymous namespace)::cunn_SoftMaxForward<4, float, float>", "loss"),
        ("triton_poi_fused__unsafe_view_mul_silu_1", "compiled"),
        ("triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0", "compiled"),
        ("void at::native::(anonymous namespace)::multi_tensor_apply_kernel<FusedOptimizerTensorListMetadata<4>>", "optimizer"),
        ("void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c10::BFloat16>>", "elementwise (eager)"),
        ("void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda>", "copies and casts"),
        ("Memcpy HtoD (Pinned -> Device)", "host transfers"),
        ("ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL", "communication"),
        ("pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<128, 64>>", "attention"),
        ("something_unknown", "other"),
    ],
)  # fmt: skip
def test_kernel_kinds(name, kind):
    assert kernel_kind(name) == kind


def test_busy_time_counts_overlaps_once():
    assert busy_time([]) == 0
    assert busy_time([(0, 10), (5, 15), (20, 25)]) == 20  # [0, 15) and [20, 25)
    assert busy_time([(0, 10), (2, 3), (12, 14)]) == 12


def test_summarize_profile_per_step():
    kernels = [
        ("gemm_a", 0, 400),
        ("gemm_a", 500, 900),
        ("triton_poi_x", 300, 600),
        ("cunn_SoftMaxForward", 1000, 1100),
    ]
    ranges = {"seco.stage1": {"gpu_us": 800, "cpu_us": 1000, "calls": 4}}
    out = summarize_profile(kernels, ranges, steps=2, wall_s=0.002)
    assert out["kinds_ms_per_step"] == pytest.approx({"matmul": 0.4, "compiled": 0.15, "loss": 0.05})
    assert out["gpu_busy_ms_per_step"] == pytest.approx(0.5)  # union [0, 900) + [1000, 1100) = 1000 us over 2 steps
    assert out["gpu_busy_share"] == pytest.approx(0.5)
    assert out["top_kernels"][0]["name"] == "gemm_a" and out["top_kernels"][0]["calls_per_step"] == 1
    assert out["ranges"]["seco.stage1"] == {"gpu_ms_per_step": 0.4, "cpu_ms_per_step": 0.5, "calls_per_step": 2}


def test_parse_variant():
    v = parse_variant("chunk4k:memory.seco_chunk_size=4096,model.compile=false")
    assert v.name == "chunk4k" and v.overrides == {"memory.seco_chunk_size": "4096", "model.compile": "false"}
    assert v.flags() == ["--memory.seco_chunk_size", "4096", "--model.compile", "false"]
    assert parse_variant("base:").overrides == {}
    assert parse_variant("srcs:data.eval_tasks=a,b,c").overrides == {"data.eval_tasks": "a,b,c"}
    with pytest.raises(ValueError):
        parse_variant(":model.compile=false")
    with pytest.raises(ValueError):
        parse_variant("x:notakeyvalue")


def test_report_renders_variants_and_profiles():
    profile = summarize_profile(
        [("gemm", 0, 1000)], {"seco.stage1": {"gpu_us": 500, "cpu_us": 600, "calls": 2}}, 1, 0.002
    )
    base = {"name": "config", "runs": 2, "ok": 2, "tokens_per_s": 1000.0, "tokens_per_s_range": (990.0, 1010.0),
            "step_ms_median": 500.0, "step_ms_p90": 510.0, "peak_allocated_gib": 10.0, "peak_process_gib": 12.0,
            "slow_steps": 0, "profile": profile}  # fmt: skip
    fast = {**base, "name": "fast", "tokens_per_s": 1100.0, "tokens_per_s_range": (1100.0, 1100.0)}
    failed = {"name": "huge", "runs": 1, "ok": 0, "failure": "out of memory"}
    text = report([base, fast, failed])
    assert "+10.0%" in text and "out of memory" in text and "seco.stage1" in text and "matmul" in text


@pytest.mark.parametrize("gradient_release", [False, True])
def test_meter_inside_a_training_run(tmp_path, gradient_release):
    pytest.importorskip("transformers")
    import distill_helpers as H

    from palingenesis.agent_tooling.bench import _meter_plugin

    tok = H.tokenizer()
    H.save_model(tmp_path / "student", tok, seed=0)
    c = H.cpu_config(tmp_path, tmp_path / "student", H.write_rows(tmp_path / "rows.jsonl"), steps=5)
    c.train.epochs = 100
    if gradient_release:
        c.memory.gradient_release, c.train.gradient_accumulation_steps, c.train.logging_steps = True, 1, 1
    from palingenesis.hooks import TrainerPlugin

    meter = _meter_plugin(warmup=2, timed=3, profile=0, in_metrics=gradient_release)
    forwards = []

    class Record(TrainerPlugin):
        name = "record"

        def on_forward_start(self, model, batch, ctx):
            forwards.append((ctx.step, int(batch["attention_mask"].sum())))

    H.run_cpu(c, plugins=[meter, Record()])
    result = meter.result()
    assert result["steps_run"] == 5 and result["timed_steps"] == 3
    timed = [n for step, n in forwards if 2 <= step < 5]  # the forwards of optimizer steps 3, 4 and 5
    assert result["tokens_per_step"] == pytest.approx(sum(timed) / 3)
    assert result["tokens_per_s"] > 0 and result["step_ms_median"] > 0 and result["slow_steps"] >= 0


# ── attribution to the code

from palingenesis.agent_tooling.bench import (  # noqa: E402
    attribute,
    code_site,
    compile_report,
    findings,
    memory_at_peak,
    own_site,
    phase_of,
    short_frame,
    sync_points,
)

LOSS = "/x/.venv/lib/python3.12/site-packages/palingenesis/loss.py(301): chunked_cross_entropy_loss"
TRAIN = "/x/src/palingenesis/train.py(1912): _train_on"
MODEL = "/x/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py(812): forward"
TORCH = "/x/site-packages/torch/nn/modules/module.py(1790): _call_impl"
UNPACK = "/x/site-packages/torch/utils/checkpoint.py(1177): unpack_hook"
METER = "/x/src/palingenesis/agent_tooling/bench.py(250): on_after_optimizer_step"
RUN_ONE = "/x/src/palingenesis/agent_tooling/bench.py(480): run_one"  # outermost in every benchmarked stack


def test_frames_and_sites():
    assert short_frame(LOSS) == "palingenesis/loss.py:301 chunked_cross_entropy_loss"
    assert short_frame(TRAIN) == "palingenesis/train.py:1912 _train_on"
    assert code_site([TORCH, MODEL, TORCH, TRAIN]).startswith("transformers/models/qwen3_5/modeling_qwen3_5.py:812")
    assert own_site([TORCH, MODEL, TRAIN]) == "palingenesis/train.py:1912 _train_on"
    assert own_site([METER, TRAIN]) == "palingenesis/train.py:1912 _train_on"  # the meter is not the library
    assert code_site([]) == "(no Python frame)"


def test_phases():
    assert phase_of([MODEL, TRAIN], []) == "forward"
    assert phase_of([MODEL, TRAIN], ["MmBackward0", "autograd::engine::evaluate_function: MmBackward0"]) == "backward"
    assert phase_of([MODEL, UNPACK, TRAIN], ["autograd::engine::evaluate_function: X"]) == "recompute"
    assert phase_of([TRAIN], ["Optimizer.step#AdamW.step"]) == "optimizer"


def test_attribute_by_site_caller_and_phase():
    records = [
        {"us": 3000, "name": "ampere_bf16_s16816gemm", "frames": [MODEL, TRAIN, RUN_ONE], "ancestors": []},
        {"us": 1000, "name": "ampere_bf16_s16816gemm", "frames": [MODEL, UNPACK, TRAIN],
         "ancestors": ["autograd::engine::evaluate_function: X"]},
        {"us": 1500, "name": "cunn_SoftMaxForward", "frames": [LOSS, TRAIN], "ancestors": []},
        {"us": 500, "name": "direct_copy_kernel_cuda", "frames": [LOSS, TRAIN], "ancestors": []},
    ]  # fmt: skip
    a = attribute(records, steps=2)
    assert a["kinds_by_site"]["copies and casts"] == [
        {"site": "palingenesis/loss.py:301 chunked_cross_entropy_loss", "ms_per_step": 0.25}
    ]
    loss_site = next(x for x in a["sites"] if x["site"].startswith("palingenesis/loss.py"))
    assert loss_site["kinds_ms_per_step"] == pytest.approx({"loss": 0.75, "copies and casts": 0.25})
    assert a["gpu_ms_per_step"] == pytest.approx(3.0)
    assert a["phases_ms_per_step"] == pytest.approx({"forward": 2.5, "recompute": 0.5})
    top = a["sites"][0]
    assert top["site"].startswith("transformers/models") and top["ms_per_step"] == pytest.approx(2.0)
    assert top["phases_ms_per_step"] == pytest.approx({"forward": 1.5, "recompute": 0.5})
    callers = {c["site"]: c["ms_per_step"] for c in a["callers"]}
    assert callers["palingenesis/loss.py:301 chunked_cross_entropy_loss"] == pytest.approx(1.0)
    assert callers["palingenesis/train.py:1912 _train_on"] == pytest.approx(2.0)


def test_sync_points_leave_out_the_meter():
    seco = "/x/src/palingenesis/seco.py(651): _sweep"
    records = [
        {"op": "aten::_local_scalar_dense", "us": 500, "frames": [seco, TRAIN, RUN_ONE]},
        {"op": "aten::_local_scalar_dense", "us": 700, "frames": [seco, TRAIN, RUN_ONE]},
        {"op": "cudaDeviceSynchronize", "us": 9000, "frames": [METER, TRAIN, RUN_ONE]},
    ]
    s = sync_points(records, steps=2)
    assert s["per_step"] == 1 and s["cpu_ms_per_step"] == pytest.approx(0.6)
    assert s["sites"][0]["site"] == "palingenesis/seco.py:651 _sweep" and s["sites"][0]["op"].startswith("item()")


def test_memory_at_peak_replays_to_the_peak():
    def ev(action, addr, size, filename="/x/src/palingenesis/loss.py", line=1, name="f"):
        return {
            "action": action,
            "addr": addr,
            "size": size,
            "frames": [{"filename": filename, "line": line, "name": name}],
        }

    gib = 2**30
    trace = [
        ev("alloc", 1, 2 * gib, line=10),  # kept to the peak
        ev("alloc", 2, 1 * gib, line=20),
        ev("free_completed", 2, 1 * gib),
        ev("alloc", 3, 3 * gib, filename="/x/site-packages/transformers/models/m.py", line=5),  # the peak: 5 GiB
        ev("free_completed", 3, 3 * gib),
        ev("alloc", 4, 1 * gib, line=30),  # after the peak: not counted
        {"action": "alloc", "addr": 5, "size": gib // 2, "frames": []},
    ]
    m = memory_at_peak(trace, base_bytes=4 * gib)
    assert m["peak_gib"] == pytest.approx(9.0) and m["during_run_gib"] == pytest.approx(5.0)
    sites = {x["site"]: x["gib"] for x in m["sites"]}
    assert sites == pytest.approx({"transformers/models/m.py:5 f": 3.0, "palingenesis/loss.py:10 f": 2.0})


def test_compile_report_and_findings():
    comp = compile_report({"graph_break": {"Attempted to call op with non-contiguous `out=` tensor Explanation: a": 40,
                                           "Attempted to call op with non-contiguous `out=` tensor Explanation: b": 8},
                           "stats": {"unique_graphs": 96, "calls_captured": 1000}})  # fmt: skip
    assert comp["graph_breaks"] == 48 and comp["stats"]["unique_graphs"] == 96
    assert comp["graph_break_reasons"] == [
        {"reason": "Attempted to call op with non-contiguous `out=` tensor", "count": 48}
    ]
    s = {
        "profile": {"gpu_busy_ms_per_step": 800.0, "wall_ms_per_step": 1000.0,
                    "kinds_ms_per_step": {"matmul": 500.0, "elementwise (eager)": 200.0, "loss": 100.0}},
        "sync": {"per_step": 32, "cpu_ms_per_step": 50.0,
                 "sites": [{"site": "palingenesis/seco.py:651 _sweep", "op": "item() / float() / int()", "per_step": 30,
                            "cpu_ms_per_step": 45.0}]},
        "attribution": {"gpu_ms_per_step": 800.0, "phases_ms_per_step": {"forward": 300.0, "recompute": 200.0},
                        "sites": [{"site": "palingenesis/loss.py:301 f", "share": 0.12, "ms_per_step": 96.0}]},
        "compile": comp,
        "slow_steps": 1,
        "memory": {"peak_gib": 17.5, "before_recording_gib": 4.0, "during_run_gib": 13.5,
                   "before_step": {"weights": 1.0, "gradients kept between steps": 1.0},
                   "sites": [{"site": "palingenesis/loss.py:301 f", "gib": 6.0, "blocks": 3}]},
    }  # fmt: skip
    text = " | ".join(findings(s))
    for expected in ("GPU idle 200 ms", "seco.py:651", "elementwise (eager): 25%", "loss: 12%", "activation recompute: 25%",
                     "48 graph breaks", "1 timed steps", "memory peak 17.5 GiB", "6.0 GiB",
                     "gradients kept between steps: 1.0 GiB"):  # fmt: skip
        assert expected in text, expected


def test_most_specific_package_root():
    assert (
        short_frame("liger_kernel/transformers/swiglu.py(119): forward")
        == "liger_kernel/transformers/swiglu.py:119 forward"
    )
    assert short_frame("/a/site-packages/liger_kernel/ops/rms_norm.py(37): f") == "liger_kernel/ops/rms_norm.py:37 f"


def test_memory_sites_name_the_palingenesis_caller():
    gib = 2**30
    frames = [
        {"filename": "/x/site-packages/torch/nn/functional.py", "line": 3504, "name": "cross_entropy"},
        {"filename": "/x/src/palingenesis/loss.py", "line": 109, "name": "_cross_entropy_in"},
        {"filename": "/x/src/palingenesis/train.py", "line": 1912, "name": "_train_on"},
    ]
    m = memory_at_peak([{"action": "alloc", "addr": 1, "size": gib, "frames": frames}], base_bytes=0)
    assert m["sites"][0]["site"] == "palingenesis/loss.py:109 _cross_entropy_in"  # torch's own frames skipped
    assert m["sites"][0]["caller"] is None  # the site is palingenesis code itself
    model = {"filename": "/x/site-packages/transformers/models/m/modeling_m.py", "line": 7, "name": "forward"}
    m = memory_at_peak([{"action": "alloc", "addr": 1, "size": gib, "frames": [model, *frames[2:]]}], base_bytes=0)
    assert m["sites"][0]["site"] == "transformers/models/m/modeling_m.py:7 forward"
    assert m["sites"][0]["caller"] == "palingenesis/train.py:1912 _train_on"


def test_annotations_are_not_kernels():
    from palingenesis.agent_tooling.bench import RANGE_PREFIXES, is_meter

    assert "seco.stage2.forward".startswith(RANGE_PREFIXES) and "ProfilerStep#3".startswith(RANGE_PREFIXES)
    assert not "ampere_bf16_s16816gemm".startswith(RANGE_PREFIXES)
    assert is_meter([METER, TRAIN, RUN_ONE]) and not is_meter([LOSS, TRAIN, RUN_ONE])


def test_operation_of_a_kernel():
    from palingenesis.agent_tooling.bench import operation_of

    assert operation_of("aten::copy_", ["aten::clone", "aten::reshape"]) == "aten::reshape"
    assert (
        operation_of(
            "aten::cat", ["SplitWithSizesBackward0", "autograd::engine::evaluate_function: SplitWithSizesBackward0"]
        )
        == "SplitWithSizesBackward0"
    )
    assert operation_of("cudaMemcpyAsync", []) == "cudaMemcpyAsync"


# ── what the command prints

RUN = {"tokens_per_s": 1000.0, "step_ms_median": 500.0, "step_ms_p90": 510.0, "peak_allocated_gib": 10.0,
       "peak_reserved_gib": 11.0, "peak_process_gib": 12.0, "tokens_per_step": 512.0, "slow_steps": 1,
       "steps_run": 25, "timed_steps": 15, "gpu": "Test GPU"}  # fmt: skip


def run_main(monkeypatch, results, *args):
    """pgs bench with these results instead of runs."""
    from palingenesis.agent_tooling import bench

    config = str(Path(__file__).parent.parent / "configs" / "llama3_8b.yaml")
    left = iter(results)
    monkeypatch.setattr(bench, "_has_gpu", lambda: True)  # no run is started: these tests need none
    monkeypatch.setattr(bench, "measure_in_subprocess", lambda *a: next(left))
    return bench.main(["--config", config, *args])


def test_runs_report_as_they_end_and_the_comparison_is_last(monkeypatch, capsys):
    fast = {**RUN, "tokens_per_s": 1100.0}
    oom = {"oom": True, "steps_run": 3, "timed_steps": 0}
    crash = {"error": "exit code 1: ValueError: bad [data] in file"}
    code = run_main(monkeypatch, [RUN, fast, oom, RUN, fast, crash], "--repeat", "2", "--variant", "base:",
                    "--variant", "fast:model.compile=true", "--variant", "big:train.per_device_batch_size=64")  # fmt: skip
    out = capsys.readouterr().out
    assert code == 1
    assert "train.per_device_batch_size=64" in out and "(base config)" in out
    lines = out.splitlines()
    assert any("1/6" in x and "running: base, run 1/2" in x and "25 steps" in x for x in lines)
    assert any("2/6" in x and "running: fast" in x and "earlier runs took" in x for x in lines)
    assert any("2/6" in x and "1,100 tok/s (+10.0%)" in x and "left" in x for x in lines)
    failed = next(x for x in lines if "3/6" in x and "FAILED" in x)
    assert "out of memory (after 3 steps)" in failed and "done" not in failed
    assert "left" not in next(x for x in lines if "6/6" in x and "FAILED" in x)
    tail = out[out.index("Comparison") :]
    assert "Test GPU" in tail and "2/30" in tail and "base 11.0, fast 11.0" in tail
    assert "big: 2 of 2 runs failed: out of memory (after 3 steps); exit code 1: ValueError: bad [data] in file" in tail
    assert lines[-1].strip() == "INFO: fastest: fast, +10.0% against base; the ranges of their runs do not overlap"


def test_a_partial_failure_keeps_its_reason():
    from palingenesis.agent_tooling.bench import Variant, summary

    text = report([summary(Variant("a", results=[RUN, {"error": "exit code 1: killed"}]))])
    assert "a: 1 of 2 runs failed: exit code 1: killed" in text and "1,000" in text


def test_what_the_runs_say_about_the_fastest():
    from palingenesis.agent_tooling.bench import Variant, summary

    def last_line(*speeds):
        results = [[{**RUN, "tokens_per_s": x} for x in runs] or [{"oom": True}] for runs in speeds]
        variants = [Variant(name, results=r) for name, r in zip("abc", results)]
        return report([summary(v) for v in variants]).splitlines()[-1]

    assert "fastest: b, +5.0% against a; the ranges of their runs overlap" in last_line(
        [900.0, 1100.0], [1050.0, 1050.0]
    )
    assert "fastest: a, +25.0% against b" in last_line([1000.0], [800.0]) and "one run" in last_line([1000.0], [800.0])
    assert "fastest: c, +100.0% against b" in last_line([], [500.0], [1000.0])  # the first variant has no result
    assert "nothing to compare" in last_line([1000.0], [])


def test_json_goes_alone_to_stdout(monkeypatch, capsys):
    import json

    assert run_main(monkeypatch, [RUN], "--json", "--trace", "out", "--profile", "1") == 0
    out, err = capsys.readouterr()
    data = json.loads(out)
    assert set(data) == {"variants", "runs"} and data["runs"] == {"config": [RUN]}
    assert "gpu" not in data["variants"][0] and "seconds" not in data["variants"][0]
    assert "running: config" in err and "28 steps" in err  # 10 + 15, 1 profiled, 1 with stacks, 1 with the allocations


def test_a_run_that_stops_in_the_warm_up_says_so_once():
    from palingenesis.agent_tooling.bench import Variant, summary

    note = "the run stopped after 3 steps"
    text = report([summary(Variant("a", results=[{"steps_run": 3, "timed_steps": 0, "note": note}]))])
    assert "FAILED" in text and text.count(note) == 1

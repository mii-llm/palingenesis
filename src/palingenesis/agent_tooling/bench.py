#!/usr/bin/env python3
"""Throughput, memory and where the GPU time goes, for a training config and variants of it, measured.

Usage:
    pgs bench --config cfg.yaml                                          # the config as it is
    pgs bench --config cfg.yaml --variant chunk4k:memory.seco_chunk_size=4096 \\
                                --variant eager:model.compile=false --repeat 2
    pgs bench --config cfg.yaml --profile 3                              # + GPU time by kind, per step
    pgs bench --config cfg.yaml --worst-case --json                      # every row at data.max_seq_length

Every variant runs the real trainer (palingenesis.train.train) in its own process, so an out-of-memory error ends
that variant only and every variant starts from an empty allocator. The same meter, a trainer plugin, measures
each one:

  tokens/s     the tokens of the batches the trainer consumed (the attention mask, else every position) over the
               timed steps, each step closed by a CUDA synchronisation. The warm-up steps before them carry
               compilation and allocator growth; a step slower than twice the median (a recompilation for a new
               shape, a stall) is counted as a slow step.
  memory       torch's peak allocated and reserved memory over the whole run (a reset of the peak statistics
               during the run, e.g. by the health monitor's memory report, is blocked), and the process's peak as
               nvidia-smi shows it (CUDA context and allocator cache included; sampled every 50 ms, needs pynvml).
  profile      with --profile N, N steps after the timed ones under torch.profiler: GPU time per step by kind
               (matmul, attention, linear attention, compiled kernels, eager elementwise, loss, optimizer, copies,
               host transfers, communication), the share of the wall time the GPU is busy (overlapping kernels
               counted once), the most expensive kernels, and the time inside named ranges (SeCO's stages are
               marked: seco.stage1, seco.stage2.forward, seco.stage2.loss, seco.stage2.backward).
  the code     with --profile, also (each can be turned off):
               - N more steps with Python stacks: GPU time per step by function (the innermost function of
                 palingenesis, transformers or a kernel package whose work it is, shown as the file and the line
                 where the function starts: the profiler records functions, not lines), by the palingenesis
                 function that asked for it, by phase (forward, backward, recompute: activation checkpointing
                 redoing a forward, optimizer); and the sync points, the operations that made the CPU wait for
                 the GPU (item() / float(), nonzero(), synchronize on GPU tensors), by the function that called them;
               - the memory at the peak of a step: torch's allocation history over one step after the others,
                 replayed to the moment of the peak, what is alive there grouped by the code that allocated it,
                 next to what is held between steps (weights, optimizer state); with --trace, the snapshot is
                 saved for https://pytorch.org/memory_viz. Frames inside compiled code are those the compiled
                 graph recorded; a graph reused from torch.compile's cache keeps the names it was compiled with;
               - torch.compile's graph breaks with their reasons and its compile statistics;
               - findings: the observations these numbers support (GPU idle time and its sync points, time
                 outside compiled code, casts, loss, recompute share, the largest allocation at the peak).

The config is run as it is, except what a benchmark must not do: checkpoints, trackers, resuming, and running out
of data (train.epochs is raised so the steps are always there). Variants are `name:key=value,key=value` with the
keys of the config (`pgs train`'s command-line options without the dashes). The first variant is the baseline the
others are compared with; `--variant base:` (no keys) puts the config as it is first.

Exit code 0 when every variant ran, 1 otherwise.
"""

from __future__ import annotations

import copy
import json
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from rich.console import Console
from rich.text import Text

from palingenesis import terminal
from palingenesis.agent_tooling import _args

RESULT_PREFIX = "BENCH_RESULT "

# GPU kernels by kind: the first rule whose words appear in the (lower-cased) kernel name wins
KERNEL_KINDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("communication", ("nccl",)),
    ("host transfers", ("memcpy htod", "memcpy dtoh", "memcpy htoh")),
    (
        "linear attention",
        (
            "gated_delta",
            "chunk_",
            "fused_recurrent",
            "wy_repr",
            "kkt",
            "_fwd_kernel_h",
            "dhu",
            "dqkwg",
            "recompute_w_u",
            "gdn",
            "mamba",
            "selective_scan",
            "ssd_",
        ),
    ),  # fmt: skip
    ("conv1d", ("causal_conv1d",)),
    ("attention", ("flash", "fmha", "attention", "sdpa", "cutlass_mha")),
    ("loss", ("softmax", "cross_entropy", "crossentropy", "nll_loss", "logsumexp", "_ce_", "linear_cross")),
    ("optimizer", ("adam", "multi_tensor", "foreach", "lion", "muon", "_fused_sgd")),
    ("matmul", ("gemm", "cublas", "cutlass", "s16816", "xmma", "matmul", "_mm_", "splitk", "sm80_", "sm90_")),
    ("compiled", ("triton_",)),
    ("copies and casts", ("copy", "memcpy", "memset", "cat_", "fill")),
    (
        "elementwise (eager)",
        (
            "elementwise",
            "reduce_kernel",
            "vectorized",
            "unrolled",
            "index",
            "scatter",
            "gather",
            "where",
            "sum_",
            "mean",
        ),
    ),  # fmt: skip
)


def kernel_kind(name: str) -> str:
    low = name.lower()
    for kind, words in KERNEL_KINDS:
        if any(w in low for w in words):
            return kind
    return "other"


def busy_time(intervals: list[tuple[float, float]]) -> float:
    """The length of the union of [start, end) intervals: kernels that overlap (two streams) counted once."""
    total, end = 0.0, float("-inf")
    for start, stop in sorted(intervals):
        if start > end:
            total += stop - start
            end = stop
        elif stop > end:
            total += stop - end
            end = stop
    return total


def summarize_profile(
    kernels: list[tuple[str, float, float]], ranges: dict[str, dict], steps: int, wall_s: float, top: int = 12
) -> dict:
    """GPU time per step by kind, the busy share of the wall time and the top kernels, from (name, start_us,
    end_us) of every kernel the profiler saw over `steps` steps of `wall_s` seconds."""
    by_kind: dict[str, float] = {}
    by_name: dict[str, list[float]] = {}
    for name, start, end in kernels:
        us = end - start
        by_kind[kernel_kind(name)] = by_kind.get(kernel_kind(name), 0.0) + us
        entry = by_name.setdefault(name, [0.0, 0])
        entry[0] += us
        entry[1] += 1
    busy_s = busy_time([(s, e) for _, s, e in kernels]) / 1e6
    per_step = max(steps, 1)
    return {
        "steps": steps,
        "wall_ms_per_step": 1e3 * wall_s / per_step,
        "gpu_busy_ms_per_step": 1e3 * busy_s / per_step,
        "gpu_busy_share": busy_s / wall_s if wall_s > 0 else 0.0,
        "kinds_ms_per_step": {k: v / 1e3 / per_step for k, v in sorted(by_kind.items(), key=lambda kv: -kv[1])},
        "top_kernels": [
            {"name": n, "ms_per_step": v[0] / 1e3 / per_step, "calls_per_step": v[1] / per_step, "kind": kernel_kind(n)}
            for n, v in sorted(by_name.items(), key=lambda kv: -kv[1][0])[:top]
        ],
        "ranges": {
            name: {
                "gpu_ms_per_step": r["gpu_us"] / 1e3 / per_step,
                "cpu_ms_per_step": r["cpu_us"] / 1e3 / per_step,
                "calls_per_step": r["calls"] / per_step,
            }  # fmt: skip
            for name, r in sorted(ranges.items())
        },
    }


# ───────────────────────────────────────────────────────────────── attribution to the code

# frames of these packages are "code" a kernel can be attributed to; torch's own frames (module dispatch, autograd,
# checkpoint plumbing) are skipped to find them
_CODE_ROOTS = ("palingenesis/", "transformers/", "fla/", "causal_conv1d", "liger_kernel", "cut_cross_entropy",
               "flash_attn", "kernels/")  # fmt: skip
_OWN_ROOT = "palingenesis/"
_METER = "agent_tooling/bench.py"  # the meter's own frames (its per-step synchronisation) are left out
# operations that block the CPU until the GPU has caught up
SYNC_OPS = {
    "aten::_local_scalar_dense": "item() / float() / int()",
    "aten::nonzero": "nonzero()",
    "aten::is_nonzero": "bool(tensor)",
    "aten::equal": "torch.equal()",
    "cudaStreamSynchronize": "stream synchronize",
    "cudaDeviceSynchronize": "device synchronize",
    "cudaEventSynchronize": "event synchronize",
}


def short_frame(frame: str) -> str:
    """'/x/site-packages/palingenesis/loss.py(136): f' -> 'palingenesis/loss.py:136 f'."""
    path, _, rest = frame.partition("(")
    line, _, func = rest.partition("): ")
    for root in ("site-packages/", "/src/"):
        if root in path:
            path = path.rsplit(root, 1)[1]
            break
    else:
        found = [(path.find(root), root) for root in _CODE_ROOTS if root in path]
        if found:
            start = min(found)[0]
            path = path[start:]
    return f"{path}:{line} {func}".strip() if line else frame


RANGE_PREFIXES = ("seco.", "pgs.", "bench.", "ProfilerStep")  # named ranges, not kernels (GPU-side annotations)


def is_meter(frames: list[str]) -> bool:
    """Work the meter itself does (its per-step synchronisation): its frame is the innermost palingenesis one. Every
    stack of a benchmarked run contains the meter's frames further out (it runs the trainer)."""
    first = next((f for f in frames if _OWN_ROOT in f), None)
    return first is not None and _METER in first


def code_site(frames: list[str]) -> str:
    """The innermost frame of library or model code (palingenesis, transformers, kernel packages), else the
    innermost frame: where a kernel's work is written."""
    frames = [f for f in frames if _METER not in f]
    for f in frames:
        if any(root in f for root in _CODE_ROOTS):
            return short_frame(f)
    return short_frame(frames[0]) if frames else "(no Python frame)"


def own_site(frames: list[str]) -> str | None:
    """The innermost palingenesis frame: which part of the library's own code asked for the work."""
    for f in frames:
        if _OWN_ROOT in f and _METER not in f:
            return short_frame(f)
    return None


def phase_of(frames: list[str], ancestors: list[str]) -> str:
    """forward, backward, recompute (activation checkpointing redoing a forward inside the backward), or optimizer."""
    if any(a.startswith("Optimizer.step") or a.startswith("Optimizer.zero_grad") for a in ancestors):
        return "optimizer"
    if any("checkpoint.py" in f and ("unpack" in f or "recompute" in f) for f in frames):
        return "recompute"
    if any(a.startswith("autograd::engine::evaluate_function") for a in ancestors):
        return "backward"
    return "forward"


def operation_of(op: str, ancestors: list[str]) -> str:
    """The operation a kernel belongs to, as the code wrote it: the outermost aten operation above it (aten::reshape
    for the copy a reshape makes, not aten::copy_), or in the backward the autograd node (SplitWithSizesBackward0)."""
    for a in ancestors:
        if a.startswith("autograd::engine::evaluate_function: "):
            return a.split(": ", 1)[1]
    aten = [a for a in [op, *ancestors] if a.startswith("aten::")]
    return aten[-1] if aten else op


def attribute(records: list[dict], steps: int, top: int = 15) -> dict:
    """GPU time per step by code site, by palingenesis call site, by phase, and the code sites behind each kind of
    kernel, from records {"us": kernel time, "name": kernel name, "frames": [...], "ancestors": [...]} of the
    profiled steps (one per kernel)."""
    per = max(steps, 1)
    sites: dict[str, dict] = {}
    own: dict[str, float] = {}
    phases: dict[str, float] = {}
    kind_sites: dict[str, dict[str, float]] = {}
    for r in records:
        phase = phase_of(r["frames"], r["ancestors"])
        site = code_site(r["frames"])
        kind = kernel_kind(r.get("name", ""))
        entry = sites.setdefault(site, {"us": 0.0, "phases": {}, "kinds": {}, "ops": {}})
        entry["us"] += r["us"]
        entry["phases"][phase] = entry["phases"].get(phase, 0.0) + r["us"]
        entry["kinds"][kind] = entry["kinds"].get(kind, 0.0) + r["us"]
        op = f"{operation_of(r.get('op', ''), r['ancestors'])} ({kind})"
        entry["ops"][op] = entry["ops"].get(op, 0.0) + r["us"]
        caller = own_site(r["frames"]) or "(outside palingenesis)"
        own[caller] = own.get(caller, 0.0) + r["us"]
        phases[phase] = phases.get(phase, 0.0) + r["us"]
        by_site = kind_sites.setdefault(kind, {})
        by_site[site] = by_site.get(site, 0.0) + r["us"]
    total = sum(phases.values()) or 1.0
    return {
        "kinds_by_site": {
            kind: [{"site": s, "ms_per_step": us / 1e3 / per} for s, us in sorted(v.items(), key=lambda kv: -kv[1])[:4]]
            for kind, v in sorted(kind_sites.items(), key=lambda kv: -sum(kv[1].values()))
        },
        "gpu_ms_per_step": total / 1e3 / per,
        "phases_ms_per_step": {k: v / 1e3 / per for k, v in sorted(phases.items(), key=lambda kv: -kv[1])},
        "sites": [
            {
                "site": s,
                "ms_per_step": e["us"] / 1e3 / per,
                "share": e["us"] / total,
                "phases_ms_per_step": {k: v / 1e3 / per for k, v in sorted(e["phases"].items(), key=lambda kv: -kv[1])},
                "kinds_ms_per_step": {k: v / 1e3 / per for k, v in sorted(e["kinds"].items(), key=lambda kv: -kv[1])},
                "ops_ms_per_step": {k: v / 1e3 / per for k, v in sorted(e["ops"].items(), key=lambda kv: -kv[1])[:6]},
            }
            for s, e in sorted(sites.items(), key=lambda kv: -kv[1]["us"])[:top]
        ],  # fmt: skip
        "callers": [
            {"site": s, "ms_per_step": us / 1e3 / per, "share": us / total}
            for s, us in sorted(own.items(), key=lambda kv: -kv[1])[:top]
        ],
    }


def sync_points(records: list[dict], steps: int, top: int = 10) -> dict:
    """The operations that made the CPU wait for the GPU, by palingenesis call site (else code site), from records
    {"op": name, "us": CPU time, "frames": [...]}; the meter's own synchronisation is left out."""
    per = max(steps, 1)
    by_site: dict[tuple[str, str], list[float]] = {}
    for r in records:
        if is_meter(r["frames"]):
            continue
        site = own_site(r["frames"]) or code_site(r["frames"])
        entry = by_site.setdefault((site, SYNC_OPS.get(r["op"], r["op"])), [0, 0.0])
        entry[0] += 1
        entry[1] += r["us"]
    rows = sorted(by_site.items(), key=lambda kv: -kv[1][1])
    return {
        "per_step": sum(v[0] for v in by_site.values()) / per,
        "cpu_ms_per_step": sum(v[1] for v in by_site.values()) / 1e3 / per,
        "sites": [
            {"site": site, "op": op, "per_step": n / per, "cpu_ms_per_step": us / 1e3 / per}
            for (site, op), (n, us) in rows[:top]
        ],
    }


def memory_at_peak(trace: list[dict], base_bytes: int, top: int = 12) -> dict:
    """What is allocated at the peak of a torch.cuda.memory allocation history, grouped by the code that allocated
    it. trace: the device trace of torch.cuda.memory._snapshot() (alloc / free_completed events with their Python
    frames); base_bytes: allocated when the recording started (weights and anything else made before)."""
    live: dict[int, tuple[int, list[str]]] = {}
    total = peak = 0
    peak_index = -1
    for i, ev in enumerate(trace):
        if ev["action"] == "alloc":
            total += ev["size"]
            if total > peak:
                peak, peak_index = total, i
        elif ev["action"] == "free_completed":
            total -= ev["size"]
    for ev in trace[: peak_index + 1]:
        if ev["action"] == "alloc":
            frames = [f"{f['filename']}({f['line']}): {f['name']}" for f in ev.get("frames") or []]
            live[ev["addr"]] = (ev["size"], frames)
        elif ev["action"] == "free_completed":
            live.pop(ev["addr"], None)
    sites: dict[str, list] = {}
    for size, frames in live.values():
        site = code_site(frames) if frames else "(no Python frame: gradients and other autograd buffers)"
        entry = sites.setdefault(site, [0.0, 0, {}])
        entry[0] += size
        entry[1] += 1
        caller = own_site(frames)
        if caller and caller != site:
            entry[2][caller] = entry[2].get(caller, 0) + size
    gib = 2**30
    return {
        "peak_gib": (base_bytes + peak) / gib,
        "before_recording_gib": base_bytes / gib,
        "during_run_gib": peak / gib,
        "sites": [
            {"site": s, "gib": b / gib, "blocks": n, "caller": max(callers, key=callers.get) if callers else None}
            for s, (b, n, callers) in sorted(sites.items(), key=lambda kv: -kv[1][0])[:top]
        ],
    }


def compile_report(counters: dict) -> dict:
    """torch._dynamo's counters: graph breaks with their reasons, and the compile statistics."""
    breaks = counters.get("graph_break", {}) or {}
    stats = counters.get("stats", {}) or {}
    grouped: dict[str, int] = {}
    for reason, n in breaks.items():  # one line per cause: the reason's first sentence
        text = " ".join(str(reason).split())
        key = text.split(" Explanation:")[0][:200]
        grouped[key] = grouped.get(key, 0) + int(n)
    return {
        "graph_breaks": int(sum(breaks.values())),
        "graph_break_reasons": [
            {"reason": r, "count": n} for r, n in sorted(grouped.items(), key=lambda kv: -kv[1])[:8]
        ],
        "stats": {k: int(v) for k, v in stats.items()},
    }


def findings(s: dict) -> list[str]:
    """Plain observations from a variant's measurements: where the time and the memory go, in the code's terms."""
    out: list[str] = []
    prof, attr, sync, mem, comp = (s.get(k) for k in ("profile", "attribution", "sync", "memory", "compile"))
    if prof:
        busy, wall = prof["gpu_busy_ms_per_step"], prof["wall_ms_per_step"]
        idle = wall - busy
        if wall > 0 and idle / wall > 0.1:
            line = f"GPU idle {idle:.0f} ms of a {wall:.0f} ms step ({idle / wall:.0%}): launch overhead or waits"
            if sync and sync["sites"]:
                top = sync["sites"][0]
                line += (f"; {sync['per_step']:.0f} sync points per step, the most costly {top['op']} at "
                         f"{top['site']} ({top['per_step']:.0f} per step, {top['cpu_ms_per_step']:.1f} ms)")  # fmt: skip
            out.append(line)
        kinds = prof["kinds_ms_per_step"]
        share = {k: v / busy for k, v in kinds.items()} if busy > 0 else {}
        for kind, limit, why in (
            ("elementwise (eager)", 0.08, "operations outside compiled code (compile off, or graph breaks)"),
            ("copies and casts", 0.06, "dtype casts and copies (an upcast, a .contiguous(), a cat)"),
            ("loss", 0.08, "the loss"),
            ("optimizer", 0.08, "the optimizer step"),
            ("host transfers", 0.05, "host-device copies (offload): overlapped only if the GPU stays busy"),
        ):
            if share.get(kind, 0.0) > limit:
                line = f"{kind}: {share[kind]:.0%} of GPU time ({kinds[kind]:.1f} ms per step): {why}"
                behind = (attr or {}).get("kinds_by_site", {}).get(kind)
                if behind:
                    line += "; mostly at " + ", ".join(f"{x['site']} ({x['ms_per_step']:.0f} ms)" for x in behind[:2])
                out.append(line)
    if attr:
        rec = attr["phases_ms_per_step"].get("recompute", 0.0)
        if attr["gpu_ms_per_step"] > 0 and rec / attr["gpu_ms_per_step"] > 0.15:
            out.append(f"activation recompute: {rec / attr['gpu_ms_per_step']:.0%} of GPU time ({rec:.0f} ms per "
                       "step): the price of checkpointing (selective / none trade it for memory)")  # fmt: skip
        for site in attr["sites"][:3]:
            out.append(f"{site['share']:.0%} of GPU time in {site['site']} ({site['ms_per_step']:.1f} ms per step)")
    if comp and comp["graph_breaks"]:
        reason = comp["graph_break_reasons"][0]["reason"] if comp["graph_break_reasons"] else ""
        out.append(f"torch.compile: {comp['graph_breaks']} graph breaks; the most frequent: {reason[:160]}")
    if s.get("slow_steps"):
        out.append(f"{s['slow_steps']} timed steps took over twice the median: recompilation (a new shape) or stalls")
    if mem:
        kept = (mem.get("before_step") or {}).get("gradients kept between steps", 0.0)
        if kept > 0.25:
            out.append(f"gradients kept between steps: {kept:.1f} GiB held through the next forward (zeroed instead "
                       "of freed, or read after the step): freeing them after the optimizer step lowers the peak")  # fmt: skip
    if mem and mem["sites"]:
        top = mem["sites"][0]
        out.append(f"memory peak {mem['peak_gib']:.1f} GiB: {mem['before_recording_gib']:.1f} held between steps, "
                   f"{mem['during_run_gib']:.1f} allocated during the step; the largest share of that, "
                   f"{top['gib']:.1f} GiB, at {top['site']}" + (f" (from {top['caller']})" if top.get("caller") else ""))  # fmt: skip
    return out


# ───────────────────────────────────────────────────────────────── the meter (inside the trainer)


def _meter_plugin(
    warmup: int,
    timed: int,
    profile: int,
    trace_dir: str = "",
    in_metrics: bool = False,
    stacks: bool = True,
    memory: bool = True,
):
    """A palingenesis.hooks.TrainerPlugin that measures the run it is added to (see the module doc). in_metrics:
    close each step in the metrics hook (with train.logging_steps 1) instead of after the optimizer step, for
    memory.gradient_release, which refuses optimizer-step hooks (the optimizer steps inside the backward).

    Step windows: [0, warmup) warm-up, then `timed` timed steps, then with `profile` N: N steps under the profiler
    (time by kind, busy share), N more with Python stacks (`stacks`: time by code site and phase, sync points;
    slower, so kept out of the first window), and one step with the allocation history (`memory`: what is alive at
    the peak, by the code that allocated it). That step comes last: recording Python stacks for every allocation
    while torch.compile compiles breaks it, and a steady step is the peak to lower."""
    light_end = warmup + timed + profile
    stacks_end = light_end + (profile if stacks else 0)
    memory_start = stacks_end if (memory and profile) else None
    import torch

    from palingenesis.hooks import TrainerPlugin

    class BenchMeter(TrainerPlugin):
        name = "bench"

        def __init__(self):
            self.cuda = torch.cuda.is_available()
            self.step_tokens = 0
            self.steps: list[tuple[float, int]] = []  # (seconds, tokens) of every optimizer step
            self.last = None
            self.nvml_peak = 0
            self.resets_blocked = 0
            self.profile_result: dict | None = None
            self.attribution: dict | None = None
            self.sync: dict | None = None
            self.memory_result: dict | None = None
            self._recording = False
            self._memory_pending = False
            self._mem_base = 0
            self._mem_parts: dict[str, int] = {}
            self.model = None
            self.optimizer = None
            self._prof = None
            self._prof_stacks = False
            self._restore = []
            self._stop = threading.Event()

        # -- the run

        def on_train_start(self, model, ctx):
            if self.cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                self._block_peak_resets()
                self._start_nvml()
            self.model = model
            self.last = time.perf_counter()

        def on_forward_start(self, model, batch, ctx):
            if self._memory_pending:  # the first forward of the recorded step: the trainer is between steps here
                self._memory_pending = False
                self._start_memory()
            if not isinstance(batch, dict):
                return
            masks = [
                v for k, v in batch.items() if k.endswith("attention_mask") and torch.is_tensor(v) and v.dim() == 2
            ]
            if masks:
                self.step_tokens += int(sum(int(m.sum()) for m in masks))
            else:
                self.step_tokens += sum(
                    v.numel() for k, v in batch.items() if k.endswith("input_ids") and torch.is_tensor(v)
                )

        def on_after_optimizer_step(self, model, optimizer, ctx):
            if self.cuda:
                torch.cuda.synchronize()
            now = time.perf_counter()
            self.steps.append((now - self.last, self.step_tokens))
            self.step_tokens = 0
            done = len(self.steps)
            if optimizer is not None:
                self.optimizer = optimizer
            if self._recording and done == memory_start + 1:
                self._end_memory()
            elif memory_start is not None and done == memory_start and self.cuda:
                # not here: the trainer frees the gradients after its logging, later in this step
                self._memory_pending = True
            if profile and done == warmup + timed:
                self._start_profile(with_stack=False)
            elif self._prof is not None and done == light_end and not self._prof_stacks:
                self._end_profile(now)
                if stacks:
                    self._start_profile(with_stack=True)
            elif self._prof is not None and done == stacks_end and self._prof_stacks:
                self._end_profile(now)
            self.last = time.perf_counter()

        def on_train_end(self, model, ctx):
            if self._recording:
                self._end_memory()
            if self._prof is not None:
                self._end_profile(time.perf_counter())
            self._stop.set()
            for owner, attr, value in self._restore:
                setattr(owner, attr, value)

        # -- memory

        def _block_peak_resets(self):
            def blocked(*args, **kwargs):
                self.resets_blocked += 1

            for owner in (torch.cuda, torch.cuda.memory):
                self._restore.append((owner, "reset_peak_memory_stats", owner.reset_peak_memory_stats))
                owner.reset_peak_memory_stats = blocked

        def _start_nvml(self):
            try:
                import os

                import pynvml

                pynvml.nvmlInit()
                visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
                if visible:
                    token = visible.split(",")[torch.cuda.current_device()].strip()
                    handle = (
                        pynvml.nvmlDeviceGetHandleByIndex(int(token))
                        if token.isdigit()
                        else pynvml.nvmlDeviceGetHandleByUUID(token)
                    )
                else:
                    handle = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
            except Exception:  # noqa: BLE001 — the process peak is optional
                return
            pid = os.getpid()

            def sample():
                while not self._stop.is_set():
                    try:
                        for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
                            if p.pid == pid and p.usedGpuMemory:
                                self.nvml_peak = max(self.nvml_peak, p.usedGpuMemory)
                    except Exception:  # noqa: BLE001
                        return
                    self._stop.wait(0.05)

            threading.Thread(target=sample, daemon=True, name="bench-nvml").start()

        def _start_memory(self):
            def cuda_bytes(tensors) -> int:
                return sum(t.numel() * t.element_size() for t in tensors if torch.is_tensor(t) and t.is_cuda)

            # what exists before the recorded step, measured from the objects that hold it
            self._mem_parts = {"weights": cuda_bytes(p for p in self.model.parameters())}
            optimizer = getattr(self, "optimizer", None)
            if optimizer is not None:
                self._mem_parts["optimizer state"] = cuda_bytes(
                    t for state in optimizer.state.values() for t in state.values()
                )
            grads = cuda_bytes(p.grad for p in self.model.parameters() if p.grad is not None)
            if grads:  # measured at the first forward of a step: gradients still allocated then are held across steps
                self._mem_parts["gradients kept between steps"] = grads
            try:
                # Python stacks at allocation only (context "alloc"): recording them at frees too makes a compiled
                # region's recomputation inside the backward fail (torch 2.11, SystemError from Function.apply)
                torch.cuda.memory._record_memory_history(max_entries=2_000_000, context="alloc", stacks="python")
            except Exception:  # noqa: BLE001 — the memory attribution is optional
                return
            self._mem_base = torch.cuda.memory_allocated()
            self._recording = True

        def _end_memory(self):
            self._recording = False
            try:
                snapshot = torch.cuda.memory._snapshot()
            finally:
                torch.cuda.memory._record_memory_history(enabled=None)
            device = torch.cuda.current_device()
            trace = snapshot["device_traces"][device] if len(snapshot["device_traces"]) > device else []
            self.memory_result = memory_at_peak(trace, self._mem_base)
            parts = dict(self._mem_parts)
            parts["other (buffers, allocator, kept tensors)"] = max(0, self._mem_base - sum(parts.values()))
            self.memory_result["before_step"] = {k: v / 2**30 for k, v in parts.items()}
            self.memory_result["steps"] = len(self.steps)
            self.memory_result["truncated"] = len(trace) >= 2_000_000
            if trace_dir:
                import pickle

                path = f"{trace_dir}/memory_snapshot.pickle"
                with open(path, "wb") as f:
                    pickle.dump(snapshot, f)
                self.memory_result["snapshot"] = path  # https://pytorch.org/memory_viz

        # -- profile

        def _start_profile(self, with_stack: bool):
            from torch.profiler import ProfilerActivity, profile

            activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if self.cuda else [])
            kwargs = {}
            if with_stack:  # Python stacks on every operation (the experimental verbose mode records them)
                kwargs = {
                    "with_stack": True,
                    "experimental_config": torch._C._profiler._ExperimentalConfig(verbose=True),
                }
            self._prof = profile(activities=activities, **kwargs)
            self._prof.__enter__()
            self._prof_stacks = with_stack
            self._prof_t0 = time.perf_counter()
            self._prof_steps = len(self.steps)

        def _end_profile(self, now: float):
            prof, self._prof = self._prof, None
            prof.__exit__(None, None, None)
            steps = len(self.steps) - self._prof_steps
            if self._prof_stacks:
                self._analyse_stacks(prof, steps)
                return
            kernels, ranges = [], {}
            for e in prof.events():
                if e.device_type == torch.autograd.DeviceType.CUDA and not e.name.startswith(RANGE_PREFIXES):
                    kernels.append((e.name, e.time_range.start, e.time_range.end))
            for e in prof.key_averages():
                if e.key.startswith(RANGE_PREFIXES[:3]) and e.device_type == torch.autograd.DeviceType.CPU:
                    ranges[e.key] = {"gpu_us": e.device_time_total, "cpu_us": e.cpu_time_total, "calls": e.count}
            self.profile_result = summarize_profile(kernels, ranges, steps, now - self._prof_t0)
            if trace_dir:
                path = f"{trace_dir}/trace.json"
                prof.export_chrome_trace(path)
                self.profile_result["trace"] = path

        def _analyse_stacks(self, prof, steps: int):
            cpu = torch.autograd.DeviceType.CPU

            def touches_gpu(e) -> bool:
                """The operation waited on the GPU: it ran kernels or a CUDA copy / synchronize (a nonzero() or an
                item() of a CPU tensor does not)."""
                stack = [e]
                while stack:
                    x = stack.pop()
                    if x.kernels or x.name.startswith(("cuda", "Memcpy")):
                        return True
                    stack.extend(x.cpu_children)
                return False

            records, syncs = [], []
            for e in prof.events():
                if e.device_type != cpu:
                    continue
                if e.name in SYNC_OPS or e.kernels:
                    ancestors, frames, p = [], list(e.stack or []), e.cpu_parent
                    while p is not None:
                        ancestors.append(p.name)
                        if not frames and p.stack:
                            frames = list(p.stack)
                        p = p.cpu_parent
                    if e.name in SYNC_OPS and not any(a in SYNC_OPS for a in ancestors) and touches_gpu(e):
                        syncs.append({"op": e.name, "us": e.cpu_time_total, "frames": frames})
                    for k in e.kernels:
                        if not k.name.startswith(RANGE_PREFIXES):
                            records.append(
                                {
                                    "us": k.duration,
                                    "name": k.name,
                                    "op": e.name,
                                    "frames": frames,
                                    "ancestors": ancestors,
                                }
                            )
            self.attribution = attribute(records, steps)
            self.sync = sync_points(syncs, steps)

        # -- the result

        def result(self) -> dict:
            timed_steps = self.steps[warmup : warmup + timed]
            out: dict[str, Any] = {"steps_run": len(self.steps), "timed_steps": len(timed_steps)}
            if timed_steps:
                seconds = sum(s for s, _ in timed_steps)
                tokens = sum(t for _, t in timed_steps)
                times = sorted(s for s, _ in timed_steps)
                median = statistics.median(times)
                out.update(
                    tokens_per_s=tokens / seconds if seconds > 0 else 0.0,
                    tokens_per_step=tokens / len(timed_steps),
                    step_ms_median=1e3 * median,
                    step_ms_p90=1e3 * times[min(len(times) - 1, int(0.9 * len(times)))],
                    slow_steps=sum(s > 2 * median for s in times),
                )
            if self.cuda:
                out.update(
                    peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                    peak_process_gib=self.nvml_peak / 2**30 if self.nvml_peak else None,
                    peak_resets_blocked=self.resets_blocked,
                    gpu=torch.cuda.get_device_name(),
                )
            if self.profile_result is not None:
                out["profile"] = self.profile_result
            for key, value in (("attribution", self.attribution), ("sync", self.sync), ("memory", self.memory_result)):
                if value is not None:
                    out[key] = value
            try:
                if "torch._dynamo" in sys.modules:
                    from torch._dynamo.utils import counters

                    out["compile"] = compile_report({k: dict(v) for k, v in counters.items()})
            except Exception:  # noqa: BLE001 — compile statistics are optional
                pass
            return out

    if in_metrics:

        class BenchMeterInMetrics(BenchMeter):
            on_after_optimizer_step = TrainerPlugin.on_after_optimizer_step  # the base's no-op: not "implemented"

            def metrics(self, model, ctx):
                BenchMeter.on_after_optimizer_step(self, model, None, ctx)
                return {}

        return BenchMeterInMetrics()
    return BenchMeter()


# ───────────────────────────────────────────────────────────────── one variant (in its own process)


@dataclass
class Variant:
    name: str
    overrides: dict[str, str] = field(default_factory=dict)
    results: list[dict] = field(default_factory=list)
    seconds: list[float] = field(default_factory=list)  # wall time of each run, start-up included

    def flags(self) -> list[str]:
        out: list[str] = []
        for key, value in self.overrides.items():
            out += [f"--{key}", value]
        return out


def parse_variant(text: str) -> Variant:
    """`name:key=value,key=value` (a value may contain commas: a piece without `=` continues the previous value)."""
    name, _, spec = text.partition(":")
    if not name:
        raise ValueError(f"--variant {text!r}: give it a name, e.g. chunk4k:memory.seco_chunk_size=4096")
    overrides: dict[str, str] = {}
    last = None
    for piece in [p for p in spec.split(",") if p] if spec else []:
        if "=" in piece:
            key, _, value = piece.partition("=")
            last = key.strip().lstrip("-")
            overrides[last] = value.strip()
        elif last is not None:
            overrides[last] += "," + piece
        else:
            raise ValueError(f"--variant {text!r}: {piece!r} is not key=value")
    return Variant(name, overrides)


def steps_per_run(warmup: int, timed: int, profile: int, stacks: bool, memory: bool) -> int:
    """The optimizer steps of one run: the windows of _meter_plugin."""
    return warmup + timed + profile * (2 if stacks else 1) + (1 if memory and profile else 0)


def run_one(
    config,
    warmup: int,
    timed: int,
    profile: int,
    worst_case: bool,
    trace_dir: str = "",
    stacks: bool = True,
    memory: bool = True,
) -> dict:
    """In the child process: the measurements of this config (see the module doc), or why it did not run."""
    import torch

    from palingenesis.train import train

    cfg = copy.deepcopy(config)
    in_metrics = bool(cfg.memory.gradient_release)
    if in_metrics:
        cfg.train.logging_steps = 1  # the meter closes each step in the metrics hook
    meter = _meter_plugin(warmup, timed, profile, trace_dir, in_metrics, stacks, memory)
    with tempfile.TemporaryDirectory() as tmp:
        cfg.train.max_steps = steps_per_run(warmup, timed, profile, stacks, memory)
        cfg.train.epochs = max(cfg.train.epochs, 10_000)  # never run out of data before the last step
        cfg.train.save_steps, cfg.train.save_final, cfg.train.resume_from = 0, False, None
        cfg.data.eval_every = 0
        cfg.eval_tasks.every = 0
        cfg.eval_tasks.tasks = []
        cfg.logging.health_tier2_every = 10**9
        cfg.logging.health_tier3_every = 10**9
        cfg.train.output_dir = f"{tmp}/out"
        cfg.logging.use_wandb = cfg.logging.use_trackio = False
        cfg.logging.trackers = []
        if worst_case:
            from palingenesis.agent_tooling._pipeline import load_tokenizer
            from palingenesis.agent_tooling.profile_memory import _worst_case_rows

            rows = _worst_case_rows(cfg, load_tokenizer(cfg), cfg.train.gradient_accumulation_steps
                                    * cfg.train.per_device_batch_size * 4)  # fmt: skip
            data_file = f"{tmp}/worst_case.jsonl"
            with open(data_file, "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            cfg.data.dataset, cfg.data.dataset_split, cfg.data.streaming = data_file, "train", False
            cfg.data.sources, cfg.data.pretrain_replay_dataset, cfg.data.pretokenize = [], "", False
            cfg.logging.source_loss_every = 0  # worst-case rows are one synthetic file, not data.sources
            cfg.data.messages_field, cfg.data.num_workers, cfg.preprocess.enabled = "messages", 0, False
        try:
            train(cfg, plugins=[meter])
        except torch.OutOfMemoryError:
            return {**meter.result(), "oom": True}
        except Exception as e:  # noqa: BLE001 — reported for this variant; the others still run
            return {**meter.result(), "error": f"{type(e).__name__}: {str(e)[:300]}"}
    result = meter.result()
    if result["steps_run"] < warmup + timed:
        result["note"] = f"the run stopped after {result['steps_run']} steps"
    return result


def _has_gpu() -> bool:
    import torch

    return torch.cuda.is_available()


def measure_in_subprocess(config_path: str, rest: list[str], variant: Variant, args) -> dict:
    command = [sys.executable, "-m", "palingenesis.agent_tooling.bench", "--config", config_path, "--run-one",
               "--warmup", str(args.warmup), "--steps", str(args.steps), "--profile", str(args.profile),
               *(["--worst-case"] if args.worst_case else []), *(["--trace", args.trace] if args.trace else []),
               *(["--no-stacks"] if args.no_stacks else []), *(["--no-memory"] if args.no_memory else []),
               *rest, *variant.flags()]  # fmt: skip
    proc = subprocess.run(command, capture_output=True, text=True)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX) :])
    tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["no output"]
    return {"error": f"exit code {proc.returncode}: {tail[0][:300]}"}


# ───────────────────────────────────────────────────────────────── the report


def _agg(results: list[dict], key: str) -> tuple[float | None, float | None, float | None]:
    values = [r[key] for r in results if r.get(key) is not None]
    if not values:
        return None, None, None
    return statistics.mean(values), min(values), max(values)


def summary(variant: Variant) -> dict:
    ok = [r for r in variant.results if "tokens_per_s" in r and not r.get("error") and not r.get("oom")]
    out: dict[str, Any] = {"name": variant.name, "overrides": variant.overrides, "runs": len(variant.results),
                           "ok": len(ok)}  # fmt: skip
    for key in ("tokens_per_s", "step_ms_median", "step_ms_p90", "peak_allocated_gib", "peak_reserved_gib",
                "peak_process_gib", "tokens_per_step"):  # fmt: skip
        mean, lo, hi = _agg(ok, key)
        out[key] = mean
        if key == "tokens_per_s":
            out["tokens_per_s_range"] = (lo, hi)
    out["slow_steps"] = sum(r.get("slow_steps", 0) for r in ok)
    failures = [r for r in variant.results if r.get("error") or r.get("oom")]
    if failures:
        out["failure"] = "out of memory" if failures[0].get("oom") else failures[0]["error"]
    for key in ("profile", "attribution", "sync", "memory", "compile"):
        found = [r[key] for r in ok if r.get(key)]
        if found:
            out[key] = found[-1]  # of the last run
    notes = {r["note"] for r in variant.results if r.get("note")}
    if notes:
        out["note"] = "; ".join(sorted(notes))
    out["findings"] = findings(out) if ok else []
    return out


def _fmt(value, spec: str, missing: str = "-") -> str:
    return missing if value is None else format(value, spec)


def _failure(result: dict) -> str | None:
    """Why a run gives no measurement; None for one that does."""
    if not (result.get("oom") or result.get("error")):
        return None if "tokens_per_s" in result else result.get("note", "no result")
    reason = "out of memory" if result.get("oom") else result["error"]
    return f"{reason} (after {result['steps_run']} steps)" if "steps_run" in result else reason


def report(summaries: list[dict]) -> str:
    """The report as text."""
    return terminal.rendered(lambda console: print_report(summaries, console)).lstrip("\n")


def print_report(summaries: list[dict], console: Console, variants: Sequence[Variant] = ()) -> None:
    """The evidence first and the comparison last, where a terminal and `tail` show it. variants: the runs behind the
    summaries, for what these leave out (the GPU, the number of timed steps, the reason of every failure)."""
    profiled = [s for s in summaries if s.get("profile")]
    if profiled:
        _print_profiles(console, profiled)
    for s in summaries:
        _print_code(console, s)
    findings: dict[str, list[str]] = {}  # the same finding of several variants is one line
    for s in summaries:
        for finding in s.get("findings") or ():
            findings.setdefault(finding, []).append(s["name"])
    if findings:
        terminal.heading(console, "Findings")
        for finding, names in findings.items():
            terminal.paragraph(console, f"- {', '.join(names)}: {finding}" if len(summaries) > 1 else f"- {finding}")
    _print_comparison(console, summaries, variants)


def _print_comparison(console: Console, summaries: list[dict], variants: Sequence[Variant]) -> None:
    base = summaries[0]
    runs = [v.results for v in variants] or [[] for _ in summaries]
    gpus = list(dict.fromkeys(r["gpu"] for results in runs for r in results if r.get("gpu")))
    several, compared = any(s.get("runs", 1) > 1 for s in summaries), len(summaries) > 1
    # a variant that changes the batch or the rows: its steps are not the same work
    work = len({round(s["tokens_per_step"]) for s in summaries if s.get("tokens_per_step")}) > 1
    columns = [("variant", "left"), ("tok/s", "right"), *([("range", "right")] if several else []),
               *([("vs first", "right")] if compared else []), *([("tokens/step", "right")] if work else []),
               ("step ms", "right"), ("p90", "right"), ("alloc", "right"),
               ("process", "right"), ("slow", "right")]  # fmt: skip
    rows: list[list[str | Text]] = []
    notes = []
    for s, results in zip(summaries, runs):
        reasons: list[str] = []
        if s["ok"] < s["runs"]:
            reasons = list(dict.fromkeys(filter(None, map(_failure, results)))) or [s.get("failure", "no result")]
            notes.append(f"{s['name']}: {s['runs'] - s['ok']} of {s['runs']} runs failed: {'; '.join(reasons)}")
        if s.get("note") and s["note"] not in reasons:
            notes.append(f"{s['name']}: {s['note']}")
        if not s["ok"]:
            rows.append([s["name"], Text("FAILED", terminal.BAD), *["-"] * (len(columns) - 2)])
            continue
        lo, hi = s["tokens_per_s_range"]
        same = s is base or not base.get("tokens_per_s")
        timed = sum(r.get("timed_steps", 0) for r in results if _failure(r) is None)
        rows.append(
            [s["name"], f"{s['tokens_per_s']:,.0f}",
             *([f"{lo:,.0f}-{hi:,.0f}" if s["runs"] > 1 else "-"] if several else []),
             *(["-" if same else _change(s, base)] if compared else []),
             *([_fmt(s.get("tokens_per_step"), ",.0f")] if work else []),
             _fmt(s["step_ms_median"], ".0f"), _fmt(s["step_ms_p90"], ".0f"), _fmt(s["peak_allocated_gib"], ".1f"),
             _fmt(s["peak_process_gib"], ".1f"),
             f"{s['slow_steps']}/{timed}" if timed else str(s["slow_steps"])]
        )  # fmt: skip
    about = ", ".join([*(["mean of the runs that succeeded"] if several else []), *gpus])
    terminal.heading(console, ("Comparison" if compared else "Result") + (f" ({about})" if about else ""))
    terminal.table(console, columns, rows)
    legend = "step ms: median; alloc, process: peak GiB; slow: timed steps over twice the median"
    terminal.note(console, legend + (", all runs" if several else ""))
    reserved = [f"{s['name']} {s['peak_reserved_gib']:.1f}" for s in summaries if s.get("peak_reserved_gib")]
    if reserved:
        terminal.paragraph(console, f"peak reserved by torch's allocator, GiB: {', '.join(reserved)}")
    failed = sum(s["runs"] - s["ok"] for s in summaries)
    found = [f"CRITICAL: {note}" if any(note.startswith(f"{s['name']}: ") and s["ok"] < s["runs"] for s in summaries)
             else f"INFO: {note}" for note in notes]  # fmt: skip
    if compared:
        found.append(f"{'INFO' if failed else 'OK'}: {_fastest(summaries)}")
    elif not failed:
        found.append(f"OK: {base['tokens_per_s']:,.0f} tok/s, step {base['step_ms_median']:.0f} ms (median)")
    terminal.result(console, found)


def _change(s: dict, base: dict) -> str:
    return f"{100 * (s['tokens_per_s'] / base['tokens_per_s'] - 1):+.1f}%"


def _fastest(summaries: list[dict]) -> str:
    """The fastest variant against the first one (the first one against the next), and what the runs say of the noise."""
    ranked = sorted((s for s in summaries if s.get("tokens_per_s")), key=lambda s: -s["tokens_per_s"])
    if len(ranked) < 2:
        return "nothing to compare: fewer than two variants have a result"
    best, base = ranked[0], summaries[0]
    other = base if base.get("tokens_per_s") and base is not best else ranked[1]
    line = f"fastest: {best['name']}, {_change(best, other)} against {other['name']}"
    if min(best["ok"], other["ok"]) < 2:
        return line + "; one run is no measure of the noise (--repeat 3)"
    apart = best["tokens_per_s_range"][0] > other["tokens_per_s_range"][1]
    return line + ("; the ranges of their runs do not overlap" if apart else "; the ranges of their runs overlap")


def _print_profiles(console: Console, profiled: list[dict]) -> None:
    """GPU time per step by kind and by named range, one column per variant; then each variant's top kernels."""
    kinds = list(dict.fromkeys(k for s in profiled for k in s["profile"]["kinds_ms_per_step"]))
    variants = [(s["name"], "right") for s in profiled]
    terminal.heading(console, "GPU time per step (ms), by kind")
    if any(s.get("runs", 1) > 1 for s in profiled):
        text = "this and the sections up to the findings: the last run of each variant that succeeded"
        terminal.paragraph(console, text, style=terminal.QUIET)
    rows = [
        ["wall", *(f"{s['profile']['wall_ms_per_step']:.1f}" for s in profiled)],
        ["GPU busy", *(f"{s['profile']['gpu_busy_ms_per_step']:.1f}" for s in profiled)],
        ["GPU busy share", *(f"{s['profile']['gpu_busy_share']:.0%}" for s in profiled)],
        *([k, *(f"{s['profile']['kinds_ms_per_step'].get(k, 0.0):.1f}" for s in profiled)] for k in kinds),
    ]
    terminal.table(console, [("", "left"), *variants], rows)
    names = list(dict.fromkeys(n for s in profiled for n in s["profile"]["ranges"]))
    if names:
        terminal.heading(console, "Named ranges: wall ms per step (calls per step), with the GPU work they wait for")
        rows = []
        for n in names:
            ranges = [s["profile"]["ranges"].get(n) for s in profiled]
            rows.append([n, *(f"{r['cpu_ms_per_step']:.1f} ({r['calls_per_step']:.0f})" if r else "-" for r in ranges)])
        terminal.table(console, [("range", "left"), *variants], rows)
    rows = _side_by_side(profiled) if len(profiled) > 1 else []
    if rows:
        terminal.heading(
            console, "Per step: phases, waits, compilation, memory (each variant's sections have the code)"
        )
        terminal.table(console, [("", "left"), *variants], rows)
    for s in profiled:
        terminal.heading(console, f"Top kernels, {s['name']} (ms and calls per step)")
        rows = [
            [f"{k['ms_per_step']:.1f}", f"{k['calls_per_step']:.0f}", k["kind"], k["name"][:70]]
            for k in s["profile"]["top_kernels"][:8]
        ]
        terminal.table(console, [("ms", "right"), ("calls", "right"), ("kind", "left"), ("kernel", "left")], rows)
        if s["profile"].get("trace"):
            terminal.paragraph(console, f"Chrome trace: {s['profile']['trace']}")


def _side_by_side(profiled: list[dict]) -> list[list[str]]:
    """The totals of the sections in the code's terms, one column per variant."""
    phases = [(s.get("attribution") or {}).get("phases_ms_per_step", {}) for s in profiled]
    rows = [
        [f"{k}, GPU ms", *(_fmt(p.get(k), ".1f") for p in phases)] for k in dict.fromkeys(k for p in phases for k in p)
    ]
    for label, section, key, spec in (
        ("sync points", "sync", "per_step", ".0f"),
        ("sync points, ms", "sync", "cpu_ms_per_step", ".1f"),
        ("graph breaks (whole run)", "compile", "graph_breaks", ",d"),
        ("memory at the peak, GiB", "memory", "peak_gib", ".1f"),
    ):
        values = [(s.get(section) or {}).get(key) for s in profiled]
        if any(v is not None for v in values):
            rows.append([label, *(_fmt(v, spec) for v in values)])
    return rows


def _print_code(console: Console, s: dict) -> None:
    """The sections in the code's terms for one variant: GPU time by code site and by phase, the palingenesis call
    sites, the sync points, the memory at the peak, compile."""
    attr, sync, mem, comp = (s.get(k) for k in ("attribution", "sync", "memory", "compile"))
    sites = [("ms", "right"), ("share", "right"), ("function", "left")]
    if attr:
        phases = ", ".join(f"{k} {v:.1f}" for k, v in attr["phases_ms_per_step"].items())
        terminal.heading(console, f"{s['name']}: GPU time per step by function (file:line where it starts)")
        terminal.paragraph(console, f"by phase (ms): {phases}")
        columns = [*sites[:2], ("function  [ms by phase, its first three letters]", "left")]
        rows = []
        for i, site in enumerate(attr["sites"]):
            by_phase = " ".join(f"{k[:3]} {v:.1f}" for k, v in site["phases_ms_per_step"].items())
            rows.append([f"{site['ms_per_step']:.1f}", f"{site['share']:.0%}", f"{site['site'][:78]}  [{by_phase}]"])
            ops = list((site.get("ops_ms_per_step") or {}).items())[:5]
            if i < 6 and ops:  # the operations inside the largest functions
                rows.append(["", "", Text("  " + "; ".join(f"{k} {v:.0f}" for k, v in ops), terminal.QUIET)])
        terminal.table(console, columns, rows)
        terminal.heading(console, f"{s['name']}: GPU time per step by the palingenesis function that asked for it")
        rows = [[f"{c['ms_per_step']:.1f}", f"{c['share']:.0%}", c["site"][:90]] for c in attr["callers"][:8]]
        terminal.table(console, sites, rows)
        total = attr["gpu_ms_per_step"] or 1.0
        rows = []
        for kind, where in attr.get("kinds_by_site", {}).items():
            ms = sum(x["ms_per_step"] for x in where)
            if ms / total >= 0.03 and kind not in ("matmul", "attention", "linear attention"):
                rows.append([kind, "; ".join(f"{x['site'][:60]} {x['ms_per_step']:.0f}" for x in where[:3])])
        if rows:
            terminal.heading(console, f"{s['name']}: the functions behind each kind of GPU work (ms per step)")
            terminal.paragraph(console, "without matmul and attention; kinds over 3% of the GPU time", style="dim")
            terminal.table(console, [("kind", "left"), ("functions", "left")], rows)
    if sync:
        waits = f"{sync['per_step']:.0f} per step, {sync['cpu_ms_per_step']:.1f} ms per step"
        terminal.heading(console, f"{s['name']}: sync points, where the CPU waits for the GPU: {waits}")
        rows = [
            [f"{x['per_step']:.0f}", f"{x['cpu_ms_per_step']:.1f}", x["op"], x["site"][:70]] for x in sync["sites"][:8]
        ]
        columns = [("per step", "right"), ("ms", "right"), ("operation", "left"), ("called by", "left")]
        terminal.table(console, columns, rows)
    if mem:
        before = ", ".join(f"{k} {v:.1f}" for k, v in (mem.get("before_step") or {}).items())
        terminal.heading(console, f"{s['name']}: memory at the peak of a step: {mem['peak_gib']:.1f} GiB")
        held = f"{mem['before_recording_gib']:.1f} GiB held between steps ({before})"
        during = f"{mem['during_run_gib']:.1f} GiB allocated during the step, by this code:"
        terminal.paragraph(console, f"{held}, {during}")
        rows = []
        for x in mem["sites"]:
            caller = f"  (from {x['caller'][:52]})" if x.get("caller") else ""
            rows.append([f"{x['gib']:.2f}", f"{x['blocks']:,}", x["site"][:70] + caller])
        terminal.table(console, [("GiB", "right"), ("blocks", "right"), ("allocated by", "left")], rows)
        if mem.get("truncated"):
            text = "WARNING: the allocation history filled its buffer: the peak may be later than recorded"
            terminal.issues(console, [text])
        if mem.get("snapshot"):
            terminal.paragraph(console, f"snapshot: {mem['snapshot']} (open it at https://pytorch.org/memory_viz)")
    if comp:
        stats = comp["stats"]
        captured = f", {stats.get('calls_captured', 0)} calls captured" if stats.get("calls_captured") else ""
        breaks = f"{comp['graph_breaks']} graph breaks, {stats.get('unique_graphs', 0)} graphs{captured}"
        terminal.heading(console, f"{s['name']}: torch.compile: {breaks}")
        rows = [[f"{r['count']}x", r["reason"][:110]] for r in comp["graph_break_reasons"][:4]]
        if rows:
            terminal.table(console, [("", "right"), ("reason", "left")], rows)


def _print_plan(console: Console, config, variants: list[Variant], args) -> None:
    """What is about to be measured."""
    changed = any(v.overrides for v in variants)
    rows = (f"{config.train.per_device_batch_size} x {config.data.max_seq_length:,} tokens per micro-batch, "
            f"{config.train.gradient_accumulation_steps} micro-batches per step")  # fmt: skip
    if args.worst_case:
        rows += ", every row at data.max_seq_length"
    steps = f"{args.warmup} warm-up, {args.steps} timed" + (f", {args.profile} profiled" if args.profile else "")
    width = max(len(v.name) for v in variants)
    plan = [
        f"{v.name:<{width}}  " + (", ".join(f"{k}={x}" for k, x in v.overrides.items()) or "the base config")
        for v in variants
    ]
    terminal.facts(
        console,
        [*terminal.log_facts(console), ("Rows", rows + (" (base config)" if changed else "")),
         ("Steps", steps + (f"; {args.repeat} runs of each variant" if args.repeat > 1 else "")),
         *([("Variants" if i == 0 else "", text) for i, text in enumerate(plan)] if changed or len(plan) > 1 else [])],
    )  # fmt: skip
    if args.trace and args.profile and len(variants) * args.repeat > 1:
        text = f"WARNING: every run writes its trace to the same files in {args.trace}: those of the last run stay"
        terminal.issues(console, [text])
    console.print()


def _run_line(variants: list[Variant], variant: Variant, left: list[Variant]) -> str:
    """What the run that just ended measured, and the time the runs in `left` should take: what the variant's own last
    run took, else the mean of all runs."""
    result, took = variant.results[-1], terminal.duration(variant.seconds[-1])
    failure = _failure(result)
    if failure is not None:
        line = f"FAILED after {took}: {failure}"
    else:
        first = variants[0].results[len(variant.results) - 1]
        against = variant is not variants[0] and _failure(first) is None and first["tokens_per_s"]
        parts = [f"{result['tokens_per_s']:,.0f} tok/s" + (f" ({_change(result, first)})" if against else ""),
                 f"step {result['step_ms_median']:.0f} ms"]  # fmt: skip
        if result.get("peak_allocated_gib") is not None:
            parts.append(f"peak {result['peak_allocated_gib']:.1f} GiB")
        line = f"done in {took}: {', '.join(parts)}"
    if not left:
        return line
    mean = statistics.mean(x for v in variants for x in v.seconds)
    return f"{line}; about {terminal.duration(sum(v.seconds[-1] if v.seconds else mean for v in left))} left"


def main(argv: list[str] | None = None) -> int:
    import argparse

    from palingenesis.config import Config

    parser = _args.config_parser("bench", __doc__.split("\n")[0], overrides=True)
    parser.epilog = __doc__
    parser.add_argument("--variant", action="append", default=[], help="name:key=value,key=value (repeatable)")
    parser.add_argument("--warmup", type=int, default=10, help="optimizer steps before the timed ones (compilation)")
    parser.add_argument("--steps", type=int, default=15, help="timed optimizer steps")
    parser.add_argument("--profile", type=int, default=0, help="steps profiled after the timed ones (0: none)")
    parser.add_argument("--repeat", type=int, default=1, help="runs per variant (the range shows the noise)")
    parser.add_argument("--worst-case", action="store_true", help="every row at data.max_seq_length (as pgs fit)")
    parser.add_argument(
        "--trace",
        default="",
        help="a directory for the profiled steps' Chrome trace and the memory snapshot (memory_viz); one variant",
    )
    parser.add_argument("--no-stacks", action="store_true", help="skip the window with Python stacks (code sites)")
    parser.add_argument("--no-memory", action="store_true", help="skip the allocation history (memory at the peak)")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument("--run-one", action="store_true", help=argparse.SUPPRESS)
    args, rest = _args.parse(parser, argv)

    if args.run_one:
        config = _args.load(parser, lambda: Config.from_cli(["--config", args.config, *rest]))
        result = run_one(config, args.warmup, args.steps, args.profile, args.worst_case, args.trace,
                         stacks=not args.no_stacks, memory=not args.no_memory)  # fmt: skip
        print(RESULT_PREFIX + json.dumps(result), flush=True)
        return 0

    variants = [parse_variant(v) for v in args.variant] or [Variant("config")]
    config = _args.load(parser, lambda: Config.from_cli(["--config", args.config, *rest]))  # fails before children
    for v in variants:
        _args.load(parser, lambda v=v: Config.from_cli(["--config", args.config, *rest, *v.flags()]))
    if not _has_gpu():  # every run would fail
        sys.exit("pgs bench: error: no GPU available, and it measures on one")
    console = terminal.make_console(sys.stderr if args.json else sys.stdout)
    terminal.title(console, "pgs bench", config.model.name_or_path)
    _print_plan(console, config, variants, args)
    steps = steps_per_run(args.warmup, args.steps, args.profile, not args.no_stacks, not args.no_memory)
    todo = [(v, r) for r in range(1, args.repeat + 1) for v in variants]
    for n, (v, r) in enumerate(todo, 1):
        position, name = f"{n}/{len(todo)}", v.name + (f", run {r}/{args.repeat}" if args.repeat > 1 else "")
        past = [x for other in variants for x in other.seconds]
        took = " to ".join(dict.fromkeys(terminal.duration(x) for x in (min(past), max(past)))) if past else ""
        note = f"{steps} steps" + (f"; earlier runs took {took}" if past else "")
        began = time.perf_counter()
        with terminal.activity(console, position, name, note):
            v.results.append(measure_in_subprocess(args.config, rest, v, args))
        v.seconds.append(time.perf_counter() - began)
        terminal.timed(console, position, f"{name}: {_run_line(variants, v, [x for x, _ in todo[n:]])}")
    summaries = [summary(v) for v in variants]
    if args.json:
        print(
            terminal.strict_json_dumps({"variants": summaries, "runs": {v.name: v.results for v in variants}}, indent=2)
        )
    else:
        print_report(summaries, console, variants)
    return 0 if all(s["ok"] == s["runs"] for s in summaries) else 1


if __name__ == "__main__":
    sys.exit(main())

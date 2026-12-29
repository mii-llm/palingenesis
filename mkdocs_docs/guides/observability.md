# Observability: Rollouts, Trackers, Tracing

What a run does, beyond its loss curve: the trajectories RL and on-policy distillation sample, the metrics every trainer logs, and where to send both. None of it adds a dependency, and all of it costs nothing when it is off.

!!! abstract "In short"
    - **Trajectory dumps** (`logging.dump_trajectories`, RL and `pgs distill`): sampled rollouts written by a background thread to compressed JSONL. `pgs rollouts` reads them: how episodes end, rewards and their components, tool errors and latency, loops, the slowest turns and the worst trajectories, with alarms. [`pgs audit`](trajectory-audit.md) goes further: behaviour signals over the steps, the trajectories worth reading (suspicious successes, flips between steps, loops) and hypotheses, as a Markdown packet for you or an agent.
    - **Trackers**: `pgs train`, `pgs rl` and `pgs distill` share one tracker: wandb, trackio, and your own backends through `logging.trackers` (an [MLflow backend](#mlflow) in about 40 lines).
    - **`pgs monitor` / `pgs loss`** read the logs of every trainer (`step=N loss=...` from `pgs train`, `step N | k=v ...` from `pgs rl` and `pgs distill`).
    - **vLLM request tracing** over OTLP, for rollout engines and teacher servers: [below](#vllm-request-tracing-otlp).

## The run's log

`pgs train`, `pgs rl` and `pgs distill` write the same kinds of line next to their metric lines, so that a log file (a
Slurm job's output) can be read from its two ends:

| Line | When |
|---|---|
| `run: ...` | at the start, before anything is loaded: time, host and job, version, the command; then model, data, number of steps, how often it evaluates and saves, where it writes |
| `startup: ...` | when slow work starts, and `startup: done in ...` when it is over: loading, compiling, waiting for an engine |
| `progress: ...` | evaluations and checkpoints with their time, a dated line now and then with the pace and the time left |
| `WARNING ... alarm at step N: ...` | a loss or gradient norm that is not finite, or a rollout share over the limits of `pgs rollouts` |
| `end: ...` | how the run ended: `finished` or `stopped` with the results and the next command, or `failed`, `interrupted`, `terminated` with the step, the cause and the last complete checkpoint |

`grep -E "run: |end: "` is the summary of a run. A log without an `end:` line belongs to a run that is still going, or
that was killed without notice (SIGKILL, for example out of host memory; SIGTERM too in `pgs distill`, while `pgs rl` saves
a checkpoint and stops). On an interactive terminal a status line stays below the log: the step, the time left, the loss
or the reward with its course, and what the run is doing now (compiling, evaluating, saving) with a running clock. It is
not part of the log: files, pipes and `--plain` never have it. A colour terminal also shows the rank, time and level of
each line dim, the prefixes and the step in bold, warnings yellow and errors red; the text is the same, and a file never
gets an escape code. The metric lines are unchanged and none of
these lines looks like one, so scripts that parse `step=N loss=...` or `step N | ...` keep working. `pgs monitor` shows
how a run ended.

### metrics.jsonl

Every value a trainer logs goes to `<output_dir>/metrics.jsonl` too, one JSON object per line with its `step` and
`time`, whether or not a tracker is on (`logging.metrics_file: false` turns it off). A resumed run appends; a new run in
the same folder renames the old file to `metrics.until-<date>.jsonl`. The folder also holds the resolved configuration
(`train_config.json`, `rl_config.json` or `opd_config.json`, without secrets), and the `run:` lines name the options that
differ from the defaults and the versions.

```python
import pandas as pd
df = pd.read_json("outputs/rl/metrics.jsonl", lines=True)
df.dropna(subset=["outcome/reward_all"]).plot(x="step", y="outcome/reward_all")
```

### Is a change larger than its noise?

| Where | What | Read it as |
|---|---|---|
| `pgs train`, step line at an evaluation | `eval_se`, `eval_change`, `eval_change_se` | the standard error of the held-out loss, its change since the evaluation before on the same batches, and that change's error, which is much smaller. A change under two of its errors is not a change |
| `pgs rl`, evaluations | `reward_se`, `reward_change`, `reward_change_se`, `n` | the same for the held-out reward, against the first evaluation, prompt by prompt |
| `pgs rl`, `<output_dir>/held_out/step_N.jsonl` | the score of every held-out prompt | `pgs compare held_out/step_0.jsonl held_out/step_200.jsonl` |
| `pgs distill`, evaluations | `dev_kl_se`, `dev_acc_se`, `dev_n` | the prompts, and the errors of the held-out accuracy (over prompts) and KL (over scoring micro-batches, so on the large side; only with 8 of them or more: a larger `dev_size`, a smaller `train.score_micro_seqs`, or `logging.dev_kl_per_prompt`, which also emits `dev_kl_se/<name>` for `agent_traces` sources) |

### Optional measurements

These cost time, so they are off by default. Off, their code is not even imported: the speed and the peak memory are
those of a build without them. On, they leave the trained weights as they were, bit for bit, and a step that was measured
is logged whatever the logging interval.

| `logging.` option | Command | Gives | Cost of one measurement (RTX 3060, 0.5B model) |
|---|---|---|---|
| `update_kl_every: N` | `pgs rl` | `policy/update_kl`, `_se`, `_floor`, `_rollouts`: KL(policy before the update, after it) per token | 2 forwards of one micro-batch, a third every tenth time: 0.15 s on a 1.0 s training step (`time/update_kl`) |
| `update_ratio_every: N` | all three | `update/ratio`, `update/ratio_embed`, `_first`, `_middle`, `_last`, `_head`: the update's norm over the weights' | 20 to 35 ms, up to 17 MB while the optimizer steps |
| `source_loss_every: N` | `pgs train` | `source/<name>/loss`, `source/<name>/loss_se`, `source/<name>/tokens` for each `data.sources` entry | 1 forward of the step's rows: 0.14 s on a 0.33 s step |
| `train_probe_rows: N` | `pgs train` | `train_probe/loss`, `train_probe/loss_se`, `train_probe/loss_change`, `train_probe/loss_change_se`, `train_probe/gap` | 1 forward of N rows at each evaluation: 0.75 s for 64 rows |
| `dev_kl_per_prompt: true` | `pgs distill` | `dev_kl_se` over completions | evaluations score one completion at a time |

None of the first four raised the peak of allocated memory in these runs. Divide the cost by N: at `update_ratio_every: 10`
it is about 1% of the time. Measure yours: `pgs bench --config cfg.yaml --variant off: --variant
on:logging.update_ratio_every=10`.

How to read them:

- **`policy/update_kl`** says whether the learning rate does what you think. `policy/kl_ref` is the distance from the
  start of the run; this one is the last step alone. Compare it with `policy/update_kl_floor`, the KL that the rounding of
  a bf16 forward gives without any update (1e-4 to 4e-4 in our runs): near the floor, the update is too small to be
  seen this way, which is common below a learning rate of 1e-6. A value that jumps is a reason to look at that step's
  clipping and rewards before the reward falls.
- **`update/ratio`** is comparable between models and optimizers, which a gradient norm is not. Look at the parts: an
  `embed` far above the layers is the usual sign of an embedding drift (`pgs train`: `train.freeze_embeddings`). With weights stepped
  in bf16 (`adamw_bf16`) it includes their rounding. Not with `memory.gradient_release`, `parallel.tp_degree` or
  `pp_degree`.
- **`train_probe/loss`** is on the same rows each time, so it moves only when the model does, unlike the step's loss.
  `train_probe/gap` (held-out loss minus this one) also holds a constant, the difference between the two sets of
  rows: watch whether it grows, not its level.
- **`source/<name>/loss`** is the plain cross-entropy after the update, whatever the objective (distillation, weighted
  tokens). A source that no longer falls, or rises while another falls, is a reason to change the weights.

The two row options are for text SFT and distillation: not with `dpo.enabled`, `multimodal.enabled`, or context, tensor
or pipeline parallelism.

### RL: every group, or the groups that train

`reward` is the mean over the groups that train. Groups whose rollouts all get one reward carry no gradient and are left
out, so it stays near the middle while the policy gets better or worse. `outcome/*` counts every finished group:

| Metric | Meaning |
|---|---|
| `outcome/reward_all`, `outcome/pass@k` | how good the policy is on the training prompts |
| `outcome/all_fail`, `outcome/all_pass` | groups without a solved rollout, and without a failed one: prompts too hard, too easy |
| `outcome/truncated`, `turn_limit`, `rollout_errors`, `tool_errors` | how rollouts end; the alarms of the log are on these |
| `outcome/len_pass`, `len_fail`, `len_corr` | tokens of solved and failed rollouts, and the correlation of length and reward within a prompt |

## Trajectory dumps

```yaml
logging:
  dump_trajectories: 10   # every 10th step (0 = off, the default)
  dump_groups: 8          # 8 groups of the batch, drawn at random (0 = every group)
  dump_content: true      # false: counts, timings, rewards and flags only (no prompts, texts, arguments, results)
```

The same three options exist in `pgs rl` (a group is a prompt's `rollout.group_size` rollouts; zero-variance groups are dumped too, marked `kept: false`) and in `pgs distill` (a group is a prompt with its rollouts; for agent traces, a trace with its regenerated turns). `dump_groups: 0` (the default) writes the whole batch.

**Cost.** The trainer hands the writer references to the batch it already holds; serialisation, JSON encoding and compression run on one background thread. The queue holds at most 4 batches: when the disk falls behind, a batch is dropped instead of waiting, and `logging/dump_dropped` (in the step metrics) counts the dropped trajectories. A queued batch is written before the trainer exits, on SIGTERM too. Sampling with `dump_groups` keeps both the disk and the writer's CPU time small; a dump of every group of every step of a long agentic run can grow by gigabytes a day.

**Files.** `<output_dir>/rollouts/steps_00000000-00000099.jsonl.gz`, one file per 100 steps (`.rank<r>` before `.jsonl.gz` on several ranks), each dumped batch appended as its own gzip member: a crash can cut only the last batch short, and a resumed run that redoes a step appends it again (readers keep the newest copy). JSONL because a trajectory is nested and irregular, gzip because it is in the standard library:

```bash
zcat outputs/rl/rollouts/steps_*.jsonl.gz | jq -c 'select(.kind == "trajectory" and .finish == "length") | {step, reward, tokens: ."gen_ai.usage.output_tokens"}'
```

**Records** (schema version 1). Fields follow OpenTelemetry's [GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai) (`gen_ai.*`) where they name the same thing, so an exporter to a tracing backend is a mapping; the conventions are still marked "Development".

| Field | |
|---|---|
| `schema_version`, `kind`, `trainer`, `step`, `rank`, `trajectory_id` | `kind`: `trajectory`, or `timeline` (RL: the engine's sequences in flight per engine step) |
| `finish` | `stop`, `length` (token budget), `turns` (turn limit), `env_done` (the environment ended it), `error` (the rollout failed) |
| `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` | prompt and sampled tokens |
| `logprob_mean` | the sampler's mean log-prob of the sampled tokens |
| `loop`, `repeated_tool_calls` | a repetition loop in the text, or one call (same arguments) made 3+ times |
| `prompt` | the input messages (with `dump_content`) |
| `turns[]` | per assistant turn: `content`, `reasoning_content`, `gen_ai.usage.*`, `gen_ai.response.finish_reasons`, `duration_s`, `logprob_mean`, `tools_s`, `observations` (results that answer no call: a malformed call's error, a text-protocol reply) |
| `turns[].tool_calls[]` | `gen_ai.tool.name`, `gen_ai.tool.call.id`, `gen_ai.tool.call.arguments`, `gen_ai.tool.call.result`, `error`, `duration_s` |
| RL | `task` (the row: its `id` column, else a hash of the row; the same at every step it is drawn), `family` (with `data.metrics_key`), `group`, `kept`, `scored`, `trained`, `reward`, `rewards` (components), `advantage`, `turn_count`, `tool_calls`, `tool_errors`, `context_tokens`, `version`, `start_s`, `duration_s`, `info` (the environment's and rewards' extras) |
| `pgs distill` | `group`, `source`, `teacher`, `version`, `teacher_logprob_mean` and `k1_mean` (sampled reverse KL per token; same tokenizer only), `meta` (agent traces: `turn`, `onset`, `error`, `weight`) |

In Python: `palingenesis.rollouts.read_records(directory, steps=None)` yields the records.

### pgs rollouts

```bash
pgs rollouts --dir outputs/rl                    # the output_dir, or its rollouts/ directory
pgs rollouts --dir outputs/rl --since 200        # dumped steps >= 200
pgs rollouts --dir outputs/rl --json             # for an agent
pgs rollouts --dir outputs/rl --show 20-0-3      # one trajectory, by the id the report gives
pgs rollouts --dir outputs/rl --threshold loop_share=0.05 --threshold length_share=0.1
```

It reports, over all dumped steps and by step, the finish-reason shares, reward and component means, the zero-variance share (RL), the sampled KL to the teacher (`pgs distill`), tool calls per tool (calls, error rate, latency percentiles), the loop share, why rollouts failed, the slowest turns and tool calls, and the worst trajectories (lowest reward, longest, highest KL) with the tail of their last answer. It exits with 1 when a share crosses its threshold:

| Alarm | Default | Usually means |
|---|---|---|
| `length_share` | 0.2 | episodes hit the token budget: rambling, loops, or a budget too small for the task |
| `turns_share` | 0.2 | episodes hit the turn limit: the policy does not finish |
| `error_share` | 0.02 | rollouts failed (environment, sandbox, parser): `info.error` in the dump says why |
| `loop_share` | 0.1 | repetition loops (see [Repetition loops](agentic-training.md#repetition-loops-and-runaway-episodes)) |
| `tool_error_rate` | 0.3 | bad tool names or arguments, timeouts, a broken tool: the per-tool table says which |
| `zero_variance_share` | 0.5 | most groups carry no gradient: tasks too easy or too hard for the policy |

## Trackers

The three trainers log through `palingenesis.logging.Tracker` on rank 0. For `pgs rl` and `pgs distill`:

```yaml
logging:
  use_wandb: true
  use_trackio: true
  project: my-project
  run_name: ""          # empty: the backend names the run
  trackers: []          # further backends, below
```

Metric names are the ones in the log line; evaluations are logged as `eval/<name>`, and every row carries the training step as `train/global_step` (the x-axis in wandb, so a resumed run's redone steps stay where they belong). The run id is saved with each resumable checkpoint, so a resumed run continues the same run in every backend. A backend that fails to start or to log is warned about and skipped; training continues.

### Your own backend

`logging.trackers` takes `module:Class` or `path/to/file.py:Class` entries, imported only when configured. A backend is a class with three methods:

```python
class MyBackend:
    def __init__(self, *, project, name, config, run_id, output_dir, resuming): ...
    def log(self, metrics: dict[str, float], step: int | None) -> None: ...
    def finish(self, exit_code: int) -> None: ...  # non-zero: the run failed
```

`run_id` is stable across resumes; `resuming` says whether this process continues a run; `config` is the run's configuration as a dictionary. `log` runs on the training thread, so a backend that talks to a server should queue or batch its calls (as MLflow's asynchronous logging does below).

### MLflow

!!! note
    This backend is an example, not part of palingenesis, written against MLflow 3's documented API; it is not covered by the test suite (see [status](../reference/status.md)). Install `mlflow-skinny` (the tracking client without the server, UI and SQL store) and point `MLFLOW_TRACKING_URI` at your server.

```python
# mlflow_tracker.py: logging.trackers: ["mlflow_tracker.py:MLflowTracker"]
import json
from pathlib import Path

import mlflow


def _flat(config: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in config.items():
        if isinstance(value, dict):
            out.update(_flat(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = str(value)[:6000]  # MLflow's limit on a parameter value
    return out


class MLflowTracker:
    def __init__(self, *, project, name, config, run_id, output_dir, resuming):
        mlflow.set_experiment(project)
        state = Path(output_dir) / "mlflow_run.json"  # palingenesis run id -> MLflow run id
        known = json.loads(state.read_text()) if state.exists() else {}
        existing = known.get(run_id) if resuming else None
        mlflow.start_run(run_id=existing, run_name=name or f"run-{run_id}")
        if existing is None:
            state.parent.mkdir(parents=True, exist_ok=True)
            state.write_text(json.dumps({**known, run_id: mlflow.active_run().info.run_id}))
            mlflow.log_params(_flat(config), synchronous=False)

    def log(self, metrics, step):
        numbers = {k: float(v) for k, v in metrics.items() if isinstance(v, int | float)}
        mlflow.log_metrics(numbers, step=step, synchronous=False)  # queued: no network call on the step

    def finish(self, exit_code):
        mlflow.flush_async_logging()
        mlflow.end_run(status="FAILED" if exit_code else "FINISHED")
```

### Registering an exported checkpoint in MLflow

!!! note
    An example written against MLflow 3's transformers flavour, not covered by the test suite (see [status](../reference/status.md)); the flavour loads the model on the CPU to log it.

Every trainer exports a Hugging Face directory (`<output_dir>/final`). To log it to the run and register a version:

```python
import json

import mlflow
from transformers import pipeline

run_id = list(json.load(open("outputs/rl/mlflow_run.json")).values())[-1]  # the run the backend above made
generator = pipeline("text-generation", model="outputs/rl/final", device="cpu")
with mlflow.start_run(run_id=run_id):
    mlflow.transformers.log_model(generator, name="model", registered_model_name="my-policy")
```

## vLLM request tracing (OTLP)

vLLM emits OpenTelemetry traces of its requests (queue time, time to first token, end-to-end latency) when given an OTLP endpoint; OpenTelemetry ships with vLLM, so nothing is installed. palingenesis only passes the option through to vLLM; the traces have not been checked with these trainers (see [status](../reference/status.md)).

Start a collector with a UI, for example Jaeger:

```bash
docker run --rm -p 16686:16686 -p 4317:4317 jaegertracing/all-in-one
export OTEL_SERVICE_NAME=pgs-rollouts OTEL_EXPORTER_OTLP_TRACES_INSECURE=true
```

The colocated RL engine (`rollout.backend: vllm`) takes engine arguments through `rollout.vllm_args`:

```yaml
rollout:
  backend: vllm
  vllm_args:
    otlp_traces_endpoint: grpc://localhost:4317
    # collect_detailed_traces: [model]   # per-step model timing: slower, for a short diagnosis only
```

A vLLM teacher server of `pgs distill` takes server flags through `teachers.<name>.vllm_args`:

```yaml
teachers:
  big:
    backend: vllm
    vllm_args: ["--otlp-traces-endpoint", "grpc://localhost:4317"]
```

A server you start yourself (`rollout.url`, `teachers.<name>.url`) takes `--otlp-traces-endpoint` on its own command line. The engine's own view complements the dump: `engine/*` metrics and the dump's `timeline` records say how full the engine was, the traces say how long each request waited.

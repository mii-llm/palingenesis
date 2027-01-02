# CLI Reference

*All commands of the `palingenesis` entry point (alias `pgs`). `pgs --help` lists them, `pgs <command> --help` gives a
command's options.*

Every command prints the same lines on a terminal and in a log file. On a terminal it adds colour, spinners and progress
bars. In a file, a pipe or a Slurm log there are no escape codes and no redrawn lines: reports begin with the start time,
the host and the job, and long steps print a timed line with the count, the elapsed time and the time left. `--plain`
(any command) or `PGS_PLAIN=1` gives the log form on a terminal too. With `--json`, stdout holds the JSON and the
progress goes to stderr.

The config (or the log, or the folder) a command works on can be its first argument: `pgs train sft.yaml`,
`pgs fit sft.yaml`, `pgs monitor train.log`, `pgs rollouts outputs/rl`. The options `--config`, `--log_file` and `--dir`
do the same.

Commands that read a training config take overrides of single options as `--section.option value` or
`--section.option=value` (for example `--train.learning_rate 1e-5`), applied after the YAML: `pgs train`, `pgs fit`, `pgs prepare` (with `--config`) and
`pgs distill-cache` (the `pgs train` config); `pgs rl` and `pgs screen` (the RL config); `pgs distill` and
`pgs distill-score` (the distillation config); `pgs eval` (the evaluation config). The options are in the
[configuration reference](configuration.md), and in the terminal: [`pgs help`](#help).

Reports have one layout: what the command works on, the steps with the time, the sections, then the result as a line
that starts with `OK:`, `INFO:`, `WARNING:` or `CRITICAL:` (the most serious first), and under `Next` the commands to
run after it. `grep -E "OK:|WARNING:|CRITICAL:"` on a log gives the results.

A mistake in the command or the config (a missing file, an unknown option, a wrong type) is one line that says how to fix
it, with exit code 2, before anything is loaded. `PGS_TRACEBACK=1` shows the Python traceback of every error.

| I want to | Command |
|---|---|
| start from an example config | [`pgs init`](#init) |
| know what a config option does | [`pgs help train.learning_rate`](#help) |
| complete commands and options with Tab | [`pgs completion`](#completion) |
| train (SFT, DPO, off-policy distillation, LoRA) | [`pgs train`](#train) |
| know whether a config fits in memory | [`pgs profile`](#profile) |
| find the fastest memory setting that fits | [`pgs fit`](#fit) |
| check data, masking and config before a run | [`pgs diagnose`](#diagnose), [`pgs inspect`](#inspect), [`pgs validate`](#validate) |
| follow a running training | [`pgs monitor`](#monitor), [`pgs loss`](#loss) |
| read what RL / distillation rollouts do | [`pgs rollouts`](#rollouts) |
| evaluate a checkpoint on tasks (GSM8K, MATH-500, MMLU-Pro, IFEval, function calling, my own) | [`pgs eval`](#eval) |
| compare two checkpoints' evaluations (intervals, paired tests, pass@k) | [`pgs compare`](#compare) |
| diff two eval/rollout runs, isolate regressions, export DPO repair pairs | [`pgs diff-run`](#diff-run) |
| find tool-call and thinking loops, build DPO action pairs, check before and after | [`pgs loops`](#loops) |
| keep the RL prompts the policy solves sometimes (or triage zero-pass families) | [`pgs screen`](#screen) |
| build verified Think→Plain / Best-of-K self-distillation pools | [`pgs distill-self`](#distill-self) |
| find, audit or run an RL / evaluation environment | [`pgs env`](#env) |
| build or check contrastive twin preference pairs | [`pgs pairs`](#pairs) |
| on-policy distillation / RL | [`pgs distill`](#distill), [`pgs rl`](#rl) |
| multi-role RL data, audits and cluster layouts | [`pgs scenario`](#scenario) |
| audit an RL / distillation run's trajectories | [`pgs audit`](#audit) |
| check gradient flow on one batch | [`pgs gradients`](#gradients) |
| merge, quantise or edit checkpoints | [`pgs merge`](#merge), [`pgs quantize`](#quantize), [`pgs surgery`](#surgery) |

---

## Commands

### init

Write a shipped example config to start from (works after `pip install`, no checkout needed).

```bash
pgs init --list              # sft, dpo, distill, kd, lora, rl
pgs init sft                 # ./sft.yaml
pgs init rl my_rl.yaml       # another file name (--force overwrites)
```

### train

SFT, DPO (`dpo.enabled`) and off-policy distillation (`distill.enabled`). The config file is `--config file.yaml` or a
bare `file.yaml`; `--section.option value` overrides follow.

```bash
pgs train --config configs/quickstart.yaml                 # one process, one GPU
pgs train configs/quickstart.yaml --train.learning_rate 1e-5
```

`pgs train` runs in the calling process. For several GPUs, launch the same module with `torchrun`:

```bash
torchrun --standalone --nproc_per_node=8 -m palingenesis.train --config configs/qwen35_4b/a100_80gb_multigpu.yaml
```

Re-running the same command resumes from the last complete checkpoint in `train.output_dir` (`train.resume_from`
defaults to `auto`) and logs the checkpoint it resumes from; `train.resume_from: null` in the config starts
from scratch even when checkpoints exist. See the [configuration reference](configuration.md#train).

LoRA is a trainer plugin of `pgs train`, not a separate command: `pgs init lora`, then `pgs train --config lora.yaml` ([LoRA guide](../guides/lora.md)). In `pgs rl` it is the config's `lora:` section ([LoRA in RL](../guides/lora.md#lora-in-rl)).

### distill

On-policy distillation: the student samples with its current weights, each prompt's teacher scores those exact tokens, and the student is pulled toward the teacher's distribution (full-vocabulary reverse KL for a teacher sharing the student's vocabulary, byte-aligned chunks across different tokenizers). Rollouts come from the trainer's own `generate` or from vLLM (`rollout.backend`); teachers run in-process or on a vLLM server; several teachers can each take their own prompt sources. Overrides: `--section.option value`, and `--teachers.<name>.option` / `--sources.<name>.option` for the named mappings.

```bash
pgs distill --config configs/distill_math.yaml                 # Qwen3-1.7B -> Qwen3-0.6B, vLLM rollouts
pgs distill --config configs/distill_xtok.yaml                 # teacher with another tokenizer
pgs distill --config configs/distill_multi.yaml                # one teacher per prompt source
pgs distill --config configs/distill_math.yaml --train.learning_rate 1e-6 --teachers.qwen3_1_7b.backend vllm
```

See the [On-Policy Distillation guide](../guides/distillation.md).

Off-policy distillation (fixed data, the teacher's distributions as targets) is a mode of `pgs train`: `distill.enabled: true` (`pgs init kd`). See the [Off-Policy Distillation guide](../guides/offpolicy-distillation.md).

### distill-cache

Precompute a teacher's top-k log-probabilities at every trained position of the training config's data, for off-policy distillation against a teacher you cannot run every step. The cache is content-addressed (found by each document's tokens and mask, whatever the order, packing or rank count), sharded, memory-mapped, resumable, and checked against the student's vocabulary.

```bash
pgs distill-cache --config kd.yaml --teacher big --out caches/big --top_k 64        # HF teacher
torchrun --nproc_per_node 8 -m palingenesis.distill.build --config kd.yaml --teacher big
pgs distill-cache --config kd.yaml --teacher big --backend vllm --tensor_parallel_size 4
```

Options: `--teacher` (a name in `distill.teachers` with a `model`), `--out` (default: the teacher's `cache`), `--backend hf|vllm`, `--top_k`, `--temperature` (hf), `--max_batch_tokens`, `--max_docs`, `--lp_dtype float16|float32`, `--gpu_memory_utilization`, `--tensor_parallel_size`, `--max_model_len`, `--max_num_seqs` and
`--max_num_batched_tokens` (vllm), and `--section.option value` overrides of the config.

### distill-score

Annotate a multiple-choice pool with its teacher's own answers (`teacher_answer`, `teacher_correct`) so you can filter or reweight before training — pure KL distills the teacher's errors too. One batched forward per row, no generation. Scores the first `mcqa` source (or `--source NAME`) with that source's teacher; `--batch-size` (48), `--limit N` (only the first N rows); accepts the same overrides as `distill`.

```bash
pgs distill-score --config configs/distill_opd.yaml --out data/prompts_scored.jsonl
```

### distill-self

Build an OPSD-ready verified self-distillation JSONL (`messages`, `privileged`, `answer`, `chat_template_kwargs`) from a checkpoint's own passing Think or Best-of-K rollouts/evals, to distill with `teachers.<name>.model: self` (no external teacher required). Accepts one or more JSONL files or directories; breaks ties on the same prompt in favour of the shortest verified reasoning.

```bash
pgs distill-self eval/v5/items_think.jsonl -o data/self_kd.jsonl --mode think_to_plain --json
pgs distill-self runs/rl/rollouts -o data/self_kd.jsonl --mode compress_think --max-reasoning-chars 2000
```

Options: `-o`/`--output` (required), `--mode think_to_plain|compress_think|best_of_k` (default `think_to_plain`), `--reward-field` (`reward`), `--min-reward` (`0.5`), `--max-reasoning-chars` (`0` = unlimited), `--json`.

### rl

Reinforcement learning: groups of rollouts scored by rewards (checked answers, tests, judges, environments), one policy-gradient step per batch. See the [Reinforcement Learning guide](../guides/rl.md).

```bash
pgs rl --config configs/rl_harbor.yaml
torchrun --nproc_per_node 8 -m palingenesis.rl.trainer --config configs/rl_math.yaml     # several GPUs
```

### scenario

Multi-role RL: patterns over your own RL dataset, generated scenarios, their audits, exports of a run's episodes and
cluster layouts. Training on a scenario is `pgs rl` with a `scenario:` section. See [Multi-Agent RL](../guides/multi-agent.md);
multi-role RL is not yet validated on a GPU ([status](status.md)).

```bash
pgs scenario patterns [--json]                         # the patterns over your RL dataset: roles, row fields, options
pgs scenario check --config rl.yaml [--n N] [--seed 0] [--json]   # the rows against the config's pattern, then the audit
pgs scenario list                                      # the built-in scenarios and their roles
pgs scenario generate take_away --n 2000 --seed 0 --out data/take_away.jsonl [--params '{...}']
pgs scenario audit take_away [--n 500] [--seed 0] [--args '{...}'] [--json]
pgs scenario export runs/x/rollouts --format sft --out sft.jsonl [--roles lead] [--min-reward 1]
pgs scenario export runs/x/rollouts --format dpo --out pairs.jsonl [--margin 0.5]    # also --format traces
pgs scenario plan --config rl.yaml --params-b 0.8 --nodes 2 --gpus-per-node 8 [--gpu-memory-gb 80]
          [--engine-gpus 8] [--engine-tp 1] [--hosts n1,n2] [--link-gbps 25]
```

`check` validates the dataset against the config's pattern (fields, rewards, one rendered prompt per role) and runs
the audit on its rows (default 200 rows; 5 for `plan_execute`). `audit` plays the scripted partners through the
verifier: oracle partners must earn the reward, degenerate ones must not. Both exit 1 on a failure.

### env

The environment catalogue: built-in environments and those other packages register (entry-point group `palingenesis.environments`). See [Environments](../guides/environments.md).

```bash
pgs env list [--family tool-calling] [--trainable | --eval-only] [--permissive] [--json]
pgs env info text-to-sql [--json]                      # data, tools, verifier, sandbox, licence, an example prompt, RL config lines
pgs env test text-to-sql [--n 32] [--seed 0] [--dataset D] [--concurrency 32] [--json]   # or several names, or --all
pgs env run  text-to-sql --model runs/sft/final --k 4 [--n 64] [--output results.jsonl] [--samples DIR] [--json]
pgs env run  tools-shop --base_url URL --model NAME [--sft_out rows.jsonl] [--thinking on] [--reasoning_effort high]
pgs env rows text-to-sql --n 2000 --seed 1 -o rows.jsonl [--option difficulty=3]
pgs env new  acme/my-env [--dir .] [--family other]
```

A name is a registered environment, or `module:SPEC` / `path/to/file.py:SPEC` for one under development.

- `test` is the audit (exit 1 on a failure): the entry's oracle policy must pass every row, its degenerate policies (plus an empty reply, a refusal, the prompt repeated and tool spam) no more than the entry's chance level, and the oracle again on reused instances. Reward-hacking holes are listed with the policy and the first row it passes. No model, no GPU.
- `run` plays k episodes per row with a model through the RL rollout loop and reports pass@1, pass@k, the mean reward, finish reasons, the tool error rate and episodes/s. Options: `--backend vllm | sglang | hf`, `--temperature` (0.7), `--top_p`, `--top_k`, `--thinking on | off | default`, `--dataset` (a dataset of the entry or a file of rows), `--option key=value` (generator options), `--max_turns`, `--max_new_tokens`, `--max_model_len`, `--max_concurrent`, `--tool_timeout`, `--gpu_memory_utilization`, `--env_args '{...}'`, `--sandbox docker | process | agent_sandbox` (code environments; default docker). `--output` writes per-row results that [`pgs compare`](#compare) reads; `--samples DIR` writes every episode as a `pgs eval` sample (`<DIR>/<name>.<mode>.samples.jsonl`), which [`pgs audit`](#audit) reads.
  With `--base_url` the model is served behind an OpenAI-compatible endpoint (llama-server, vLLM, SGLang, Ollama,
  OpenRouter, a provider's API) and `--model` is its name there: `--api_key_env` (default `OPENROUTER_API_KEY` for
  openrouter.ai, else `OPENAI_API_KEY`), `--api_key`, `--reasoning_effort`, `--send_reasoning auto | reasoning |
  reasoning_content | none` (auto: the field the endpoint answers in), `--concurrency` (4), `--request_timeout`
  (600 s), `--extra_body '{...}'`; `--sft_out rows.jsonl` writes the passing episodes as `pgs train` rows
  (`--sft_per_row` 1, `--sft_max_tool_errors` 0). See
  [Generating SFT data](../guides/environments.md#generating-sft-data-with-a-served-model).
- `rows` writes rows for `pgs rl` and prints the `env:` / `data:` / `rollout:` lines of the config. Evaluation-only entries are refused unless `--allow-eval-only`.
- `new` writes a package skeleton: the environment, its `EnvSpec`, the entry point, and a test that runs the audit.

### harbor

Harbor task directories (one Docker environment with tests per task). See [Harbor Environments](../guides/harbor.md).

```bash
pgs harbor check data/harbor_tasks [--workers 8] [--json] [--workdir /app] \
    [--max-image-gb 8] [--cleanup-images] [--agent-network no-network] [--shared-verifier isolated] [--allow-gpus]
                                     # oracle must pass, nop must not; exit 1 if any task is invalid
pgs harbor rows  data/harbor_tasks data/harbor_rows.jsonl [--no-system] [--agent-network no-network] [--for eval]   # rows {task_dir, messages}
pgs harbor inspect data/harbor_tasks/<task>                                  # reading, network per phase, users, verifier (no Docker)
pgs harbor fetch hub:ORG/NAME[@REF] --out DIR                               # Harbor Hub dataset or task (tag, revision, sha256:digest)
pgs harbor fetch path/to/dataset.toml --out DIR                             # tasks pinned by digest, from the Hub
pgs harbor fetch registry:NAME[@VERSION] --out DIR [--registry-path F | --registry-url U]   # a registry.json dataset
pgs harbor fetch git:URL[@REF] --out DIR [--path tasks | --name DATASET[@V] [--registry-path P]]   # a Git repository
pgs harbor fetch harness-hub/UltraTerminal --out data/ut [--pool P] [--per-pool N] [--filter K=V] \
    [--for train|eval] [--require-pinned] [--id ID] [--limit N] [--workers 4] [--json]      # a Hub inventory
```

Tasks whose source or files say they are not for training (`training_admissible = false`, a restricted `usage`, a benchmark canary in any file) are left out unless `--for eval` (older spelling: `--include-restricted`), which keeps them marked so that `pgs harbor rows` (unless `--for eval`) and `HarborEnv` (unless `allow_restricted`) refuse them for training; `OUT/fetch.json` lists the exact versions fetched (Hub digests, Git commits) and what each rule excluded. `HARBOR_API_KEY` (read from the environment only) opens private Hub packages.

### harness

Harness profiles for Harbor tasks: list them, and record what a real agent harness sends to its model. See [Harness Profiles](../guides/harness-profiles.md#recording-a-real-harness-pgs-harness).

```bash
pgs harness profiles                                                     # built-in profiles and their sources
pgs harness serve   --script turns.json --out requests.jsonl [--port 8000] [--model NAME]
pgs harness capture opencode --task task_steps/ --script turns.json --out captures/opencode [--harbor 0.24.0]
```

### quantize

Post-training FP4 / FP8 quantisation (round to nearest, max or MSE-optimal scales) into the compressed-tensors
checkpoint vLLM loads, and optionally its dequantized bf16 twin. See [Quantisation-Aware Training](../guides/qat.md).

```bash
pgs quantize --model Qwen/Qwen3.5-0.8B --format nvfp4 --scales mse --out ptq-nvfp4 [--dequantized ptq-nvfp4-bf16]
pgs quantize --model M --format fp8 --activations fp8 --out m-fp8      # W8A8, dynamic per-token activations
pgs quantize --model M --format nvfp4 --activations nvfp4 --calibration texts.txt --out m-w4a4
```

Options: `--format {nvfp4,mxfp4,fp8,fp8_block}`, `--activations {none,fp8,nvfp4,mxfp4}`, `--scales {max,mse}`,
`--mx_rounding {floor,even,ceil}`, `--exclude REGEX ...`, `--calibration FILE` (NVFP4 activations' static scale),
`--device`. Prints its report on stderr and one JSON line on stdout (layers, mean and max relative weight error).

### merge

Weight-space merging of checkpoints that share an architecture. See [Model Merging](../guides/merging.md).

```bash
pgs merge interpolate START END --lam 0.3 -o OUT          # START + lam (END - START)
pgs merge linear A:0.7 B:0.3 -o OUT                       # weights sum to 1 (--unnormalized to allow others)
pgs merge soup A B C -o OUT                               # mean
pgs merge task-arithmetic --base BASE A:1 B:0.3 -o OUT    # BASE + sum l_i (W_i - BASE)
pgs merge transplant --anchor A S1:E1:0.8 S2:E2:0.35 [--include/--exclude B] -o OUT  # A + sum l_i (E_i - S_i)
pgs merge geometry a=S1:E1 b=S2:E2 [--eps 1e-5] [--dtype common|bf16|fp16|fp32] [--by-module] [--json]  # norms, active share & cosines
pgs merge model-stock --base BASE A B C -o OUT            # BASE + t (mean - BASE), t per tensor from agreement
pgs merge ram --base BASE A B -o OUT                      # unique changes kept whole, shared ones averaged
pgs merge materialize CKPT --template EXPORT -o OUT       # complete a partial checkpoint
pgs merge ternary A B C --method vote -o OUT              # ternary models into a ternary model
pgs merge ternary --check OUT                             # only verify that OUT's ternary tensors are ternary
```

Common options: `--template` (tensor set, layout, dtype and files of the output), `--missing {error,template}`,
`--dtype {bf16,fp16,fp32}`, `--rounding {nearest,stochastic}` and `--seed` (stochastic rounding keeps edits below
one bf16 ulp; see [Precision of small edits](../guides/merging.md#precision-of-small-edits)), `--overwrite`.
`model-stock --filter-wise` takes one `t` per output row; `ram --eps` sets what counts as a change.

`ternary` (methods `requantize`, `vote` (default), `ties`, `consensus`) projects the merge back onto ternary codes
and verifies the result: `--base` (required by `consensus`, optional for `ties`), `--group-size`, `--scale`, `--tie
zero|sign` and `--min-share` (vote), `--density` and `--lam` (ties), `--min-agree` (consensus), `--no-refit`,
`--dtype`, `--overwrite`. See [Ternary QAT: merging](../guides/ternary-qat.md#merging-ternary-models).

### surgery

Margin surgery: a minimal-norm weight edit that moves a decision's margins back to target values. See
[Margin Surgery](../guides/surgery.md).

```bash
pgs surgery run --config surgery.yaml [--set trust=0.2 --set families.cont.groups=8] [--overwrite]
pgs surgery margins --model REF --model CUR --twins TWINS.jsonl --decision "<tool_call>" [--prefix-side pos|neg|both]
pgs surgery span --model CUR --groups TWINS.jsonl --targets TARGET.jsonl --decision "<|im_end|>" --k 1,4,16
```

`margins` prints mean / SE / greedy share per model (common and differential with `both`); `span` prints the fraction
of the target set's margin gradient inside the span of K group gradients. Common options: `--micro-batch`,
`--max-side-tokens`, `--dtype`, `--device`, `--limit`, `--json`.

### internals

Read a model's internals: residual-stream capture, linear probes per layer, logit / tuned lens, checkpoint comparison,
steering, ablation and activation patching. See [Reading Model Internals](../guides/internals.md).

```bash
pgs internals run --config internals.yaml [--set layers=12-20] [--overwrite]
pgs internals capture --model M --data rows.jsonl --out acts/m [--position last_prompt] [--layers all] [--store-dtype bfloat16]
pgs internals probe --acts acts/m --out probes/m [--test it=acts/m_it] [--kind logistic|diffmean|lda] [--bootstrap 1000]
pgs internals compare --a acts/base --b acts/sft
pgs internals lens --model M --data chats.jsonl [--position assistant_all] [--decision "<tool_call>"] [--tuned lens.safetensors]
pgs internals tuned-lens --model M --data chats.jsonl --out lens.safetensors [--steps 250]
pgs internals causal --model M --probe probes/m/best.safetensors --data rows.jsonl --decision TOKEN [--alphas -2,-1,0,1,2]
pgs internals patch --model M --twins twins.jsonl --decision "<tool_call>" [--offsets -1,-2,-3] [--mode denoise|noise]
pgs internals steer --model M --probe P --prompt "..." [--alpha 0,1,2] [--positions all|last_and_new]
pgs internals score --probe P --data rows.jsonl --out scored.jsonl [--column known] [--gate fpr_0.05]
```

Model options: `--dtype`, `--device`, `--chat-template-kwargs '{"enable_thinking": false}'`, `--batch-size`,
`--max-tokens` (longer rows are dropped), `--limit` (the last three on every command that reads a data file). Most
commands take `--json`.

### autopilot

Training with little configuration: profiles the hardware and picks batch, accumulation and memory settings, sweeps
the learning rate, trains, and writes a report. Resumable: re-run the same command to continue. See
[Autopilot](../guides/autopilot.md).

```bash
pgs autopilot --model Qwen/Qwen3.5-4B --dataset my_data.jsonl --output ./out
```

| Option | Default | Meaning |
|---|---|---|
| `--dataset` | required | Hugging Face dataset or local file |
| `--model` | `meta-llama/Llama-3.1-8B-Instruct` | model id or path |
| `--dataset_split` | `train_sft` | training split |
| `--val_dataset`, `--val_split` | none, `test_sft` | validation data (default: a fixed subset of the training split) |
| `--output` | `./autopilot-output` | output directory (also holds the state that makes it resumable) |
| `--max_steps` | `5000` | steps of the final run |
| `--seq_length` | `4096` | maximum sequence length |
| `--lr_sweep_steps` | `100` | steps per learning-rate trial |
| `--ablate` | off | also run data / config ablations at the chosen learning rate |

### prepare

Clean training data with the tokenizer alone: drop the rows training would drop and exact duplicates, hold out an eval set that shares no prompt with the training data, cap sources, select a row or token budget. Dumps parquet (default) or jsonl, a `prepared_meta.json` report and `dropped.jsonl` (every removed row with its reason).

=== "Config-driven (recommended)"

    Reads the **same YAML as training** — tokenizer, dataset, masking options and the `preprocess:` section all come from one file, and the usual `--section.field` overrides apply:

    ```bash
    pgs prepare --config configs/qwen35_4b/a100_80gb.yaml
    pgs prepare --config cfg.yaml --preprocess.eval_holdout 200 --preprocess.budget 5000
    ```

    Afterwards, training consumes the output automatically:

    ```bash
    pgs train --config cfg.yaml --preprocess.enabled true
    ```

=== "Standalone flags"

    ```bash
    pgs prepare --model Qwen/Qwen3.5-4B --data raw.jsonl --output prepared/ \
        --eval_holdout 200 --max_per_prompt 2 --group_field source --max_per_group 20000
    ```

    | Flag | Meaning |
    |------|---------|
    | `--no_dedupe` | Keep exact duplicates |
    | `--max_per_prompt N` | At most N rows that share a prompt |
    | `--group_field F`, `--max_per_group N`, `--max_tokens_per_group N` | Caps per value of column `F` |
    | `--eval_holdout N` | Held-out eval set |
    | `--budget N`, `--token_budget N` | Random subset of N rows / N tokens |
    | `--score`, `--min_ppl`, `--max_ppl`, `--strategy`, `--hes` | Scoring with the model: [experimental](../guides/data.md#scoring-with-the-model-experimental), off by default |

Raw text (`mode: pretrain` sources) is cleaned without a model:

```bash
pgs prepare --data raw_corpus.jsonl --output prepared/corpus --mode pretrain \
    --near_dedupe 0.8 --decontaminate benchmarks/*.jsonl --min_chars 200 --eval_holdout 500
```

| Flag | Raw text (`--mode pretrain`) |
|------|------|
| `--text_field` | The text column (default `text`) |
| `--no_dedupe` | Keep exact duplicate documents (same text up to case and whitespace) |
| `--near_dedupe T` | Drop near-duplicates at or above Jaccard similarity T of the word 5-gram sets (MinHash; 0 = off) |
| `--decontaminate FILE...`, `--decontaminate_ngram N`, `--decontaminate_fields COL...` | Drop documents sharing an N-word n-gram (default 13) with the evaluation files (every string column, or the named ones) |
| `--decontaminate_shared_share S` | N-grams in more than share S of an evaluation file's rows are not matched (default 0.2, off with `--decontaminate_fields`; 0 = match all) |
| `--min_chars N` | Drop documents shorter than N characters |
| `--eval_holdout N` | Hold out N whole documents, drawn after deduplication (`eval_data.*`) |
| `--model` | Optional: only to report token counts |

`pgs prepare --config cpt.yaml` does the same for every `mode: pretrain` entry of `data.sources`, with the options of the [`preprocess`](configuration.md#preprocess) section. See the [pretraining guide](../guides/pretraining.md#preparing-the-data).

See the [Data Preparation guide](../guides/data.md) for the full workflow.

### prepare-multi

Prepares each source of a sources file on its own and writes `manifest.json` with every source's rows, tokens and share of examples and of tokens at its weight. Raw-text sources (`mode: pretrain`) are cleaned like `pgs prepare --mode pretrain`: `--decontaminate`, `--decontaminate_ngram`, `--decontaminate_fields`, `--near_dedupe` and `--min_chars` apply to them (`dedupe`, `near_dedupe`, `min_chars`, `eval_holdout`, `max_samples` and `seed` can also be set per source).

```bash
pgs prepare-multi --model Qwen/Qwen3.5-4B --sources sources.yaml --output prepared/
```

### s0-tune

S0 Tuning for hybrid recurrent-attention models (Qwen3.5 Gated DeltaNet, FalconH1 Mamba-2): the weights stay frozen
and a learned initial recurrent state per layer is trained on chat data, then saved to a file.

```bash
pgs s0-tune --model Qwen/Qwen3.5-4B --data train.jsonl --output s0_states.pt
```

Options: `--model`, `--data` (JSONL or JSON with `messages`; required), `--output` (`./s0_states.pt`), `--alpha`
(state scale, `0.07`; 0.65 for FalconH1), `--lr` (`1e-3`), `--weight_decay` (`1e-4`), `--epochs` (`50`),
`--batch_size` (`4`), `--max_seq_length` (`4096`), `--messages_field` (`messages`).

### diagnose

Pre- and post-training health checks: memory estimate, masking and config sanity (`pre`), the loss curve of a log
(`post`), or `pre` plus one forward and backward pass on the GPU (`full`). Each check is printed when it finishes, with
its numbers; the report ends with the next command for each check that found something. Exit code 1 when the overall status is not healthy.

```bash
pgs diagnose --config config.yaml --mode pre --json
pgs diagnose --config config.yaml --mode post --log_file outputs/train.log
```

Options: `--config` (required), `--mode pre|post|full` (default `pre`), `--log_file` (`post` only), `--gpu` /
`--gpu_memory_gb` (GiB, default: this GPU, 80 without one), `--json`.

### inspect

Show tokenization and masking for sample data (`--num_samples`, default 3): each run of tokens with its text and whether
it is `trained` or `masked` (`x0.42`: the weight of its loss; `tool`: tool output that is trained on). Long samples are
shortened and say by how much; `--full` prints everything. Exit code 1 on a critical masking issue.

```bash
pgs inspect --config config.yaml --num_samples 5
```

### validate

Validate masking correctness across many samples (`--num_samples`, default 100): how many tokens are trained, how that
share is spread over the samples, and what looks wrong. Exit code 1 on a critical issue (0 with warnings only), 2 for a
mistake in the command or the config.

```bash
pgs validate config.yaml --num_samples 200      # or --config config.yaml
```

### profile

Memory for a config: parameters, optimizer states and gradients exactly, activations roughly. `--measure` runs two real optimizer steps on the GPU and reports the true peak. Exit code 1 when it does not fit.

```bash
pgs profile --config config.yaml --gpu 80
pgs profile --config config.yaml --world_size 16    # one rank's share under FSDP / tp_degree / pp_degree
pgs profile --config config.yaml --measure
```

Options: `--config` (required), `--gpu` / `--gpu_memory_gb` (GiB, default: this GPU, 80 without one), `--world_size`, `--measure`.

### fit

Measure the fastest memory settings (activation checkpointing mode, SeCO chunk size) that fit a memory budget, with the real trainer on worst-case rows (every row at `data.max_seq_length`), each setting in its own process. The report gives the peak and the throughput of each setting as it is measured, recommends the fastest one under the budget, as a command and as config lines, and names the settings that give up speed for memory. Exit code 1 when none fits, 2 for a mistake in the command or the config, 130 when interrupted (the settings already measured are summarised).

```bash
pgs fit config.yaml              # budget: this GPU; or --config config.yaml
pgs fit config.yaml --gpu 24     # budget: 24 GiB
pgs fit config.yaml --first-fit  # stop at the first setting that fits
```

| Option | Default | Meaning |
|---|---|---|
| `--gpu` | this GPU's memory (on a GPU that shares the host's RAM, such as DGX Spark: the host memory available now) | budget in GiB |
| `--headroom` | `0.92` | share of the budget the measured peak may use |
| `--steps` | `3` | optimizer steps per setting (the last one is timed) |
| `--first-fit` | off | stop at the first setting that fits |
| `--json` | off | print the report as JSON on stdout (progress goes to stderr) |

What it measures and how to read it: [Single GPU: trading speed for memory](../guides/single-gpu.md#trading-speed-for-memory-pgs-fit).

### bench

Measure a training config and variants of it with the real trainer, each in its own process: throughput, memory, and
where the GPU time and the memory go in the code. Exit code 1 when a variant fails.

```bash
pgs bench --config cfg.yaml                                             # the config as it is
pgs bench --config cfg.yaml --variant base: --variant chunk4k:memory.seco_chunk_size=4096 \
                            --variant eager:model.compile=false --repeat 2
pgs bench --config cfg.yaml --profile 2 --trace out/                    # + GPU time by kind and by code, memory
```

| Option | Default | Meaning |
|---|---|---|
| `--variant` | the config | `name:key=value,key=value` (repeatable); the first is the baseline the others are compared with |
| `--warmup` | `10` | optimizer steps before the timed ones (compilation, allocator growth) |
| `--steps` | `15` | timed optimizer steps |
| `--profile` | `0` | steps profiled after the timed ones (`0`: none); see below |
| `--repeat` | `1` | runs per variant; the range of tokens/s shows the run-to-run noise |
| `--worst-case` | off | every row at `data.max_seq_length`, as `pgs fit` |
| `--trace DIR` | none | the profiled steps' Chrome trace and the memory snapshot |
| `--no-stacks`, `--no-memory` | off | skip the code attribution or the memory at the peak |
| `--json` | off | the report as JSON |

Every variant is measured by the same trainer plugin: tokens from the batches the trainer consumed, a CUDA
synchronisation closing each step, the timed steps after the warm-up (a step over twice the median, usually a
recompilation, is counted as slow), torch's peak allocated memory with the resets during the run blocked, and the
process's peak as `nvidia-smi` shows it (sampled every 50 ms; needs `pynvml`, the `nvidia-ml-py` package, else left
out). With `--profile N` it adds, after the timed steps:

- **GPU time per step by kind**: matmul, attention, linear attention, compiled kernels, eager elementwise, loss,
  optimizer, copies and casts, host transfers, communication; the share of the step the GPU is busy (overlapping
  kernels counted once); the top kernels; the time inside named ranges (SeCO marks `seco.stage1`,
  `seco.stage2.forward`, `seco.stage2.loss`, `seco.stage2.backward`).
- **GPU time by code**: N more steps with Python stacks give the time per function (the innermost function of
  palingenesis, transformers or a kernel package whose work it is, shown as its file and the line where it starts:
  the profiler records functions, not lines), per palingenesis function that asked for it, and per phase (forward,
  backward, recompute by activation checkpointing, optimizer), with the functions behind each kind of work (the
  copies, the eager elementwise operations); and the **sync points**, the operations that made the CPU wait for the
  GPU (`item()` / `float()`, `nonzero()`, synchronize), by the function that called them.
- **Memory at the peak of a step**: torch's allocation history over one steady step, replayed to the peak: what is
  held between steps (weights, optimizer state, gradients kept) and what the step allocates, by the line that
  allocated it (allocation records carry the executing line). With `--trace`, the snapshot opens at [pytorch.org/memory_viz](https://pytorch.org/memory_viz).
- **torch.compile**: graph breaks grouped by cause, compiled graphs.
- **Findings**: the observations these numbers support, such as GPU idle time and the sync points behind it, time
  outside compiled code, the recompute share, gradients held between steps, the largest allocation at the peak.

Frames inside compiled code are those the compiled graph recorded: a graph reused from torch.compile's cache keeps
the names and lines it was compiled with.

### monitor

Check status of a running training from its log file (`pgs train`, `pgs rl` and `pgs distill` logs alike). Exit code 1
when the run is not healthy. The status is `HEALTHY`, `WARNING`, `CRASHED` (the loss is NaN or infinite, or the log ends
with `end: failed`) or `NO_DATA` (no step lines). A run that was interrupted or terminated is judged by its steps, and
the report says how it ended.

`WARNING` also covers a held-out loss or reward that is worse than its best by more than its error, in the last two
evaluations (overfitting), a training loss that left its lowest level, and in `pgs rl` logs a fallen
`outcome/reward_all`. The surrogate loss of RL is not judged: its level means nothing. `pgs loss` and
`pgs diagnose --mode post` give the same verdict.

```bash
pgs monitor --log_file outputs/train.log --brief
pgs monitor --log_file outputs/train.log --max_steps 5000
```

Options: `--log_file` (required), `--brief` (one line), `--last N` (only the last N steps), `--max_steps` (total
expected steps, for progress), `--config` (takes `--max_steps` from `train.max_steps`).

### loss

Analyze a training loss curve. Exit code 1 when the curve is not healthy (the rules of [`pgs monitor`](#monitor)) or nothing could be read.

```bash
pgs loss --log_file outputs/train.log
grep "loss=" outputs/train.log | pgs loss --stdin
pgs loss --wandb_run user/project/run_id            # needs wandb
```

### rollouts

Read the trajectory dumps of `pgs rl` / `pgs distill` (`logging.dump_trajectories`): finish-reason shares (stop / length / turn limit), reward components, tool error rates and latency per tool, the loop share, the slowest turns and tool calls, the worst trajectories. The last third of the dumped steps is judged on its own too, on the lower end of its 95% interval. Exit code 1 when an alarm fires (`--threshold name=value` moves one). See [Observability](../guides/observability.md#pgs-rollouts).

```bash
pgs rollouts --dir outputs/rl --since 200 --json
```

Options: `--dir` (the run's `output_dir` or its `rollouts/` directory; required), `--since N`, `--step N`
(repeatable), `--top N` (rows in each slowest / worst list, default 5), `--threshold name=value`, `--show ID` (print one trajectory, by
the id the report gives), `--json`.

### audit

Audit the trajectories of an RL or distillation run, or of `pgs eval` outputs given as checkpoints in order: behaviour
signals over steps, the cases to read (flips, suspicious successes, loops, failures, a control sample) and
hypotheses. Needs `logging.dump_trajectories` (`pgs rl`, `pgs distill`), `eval_tasks` results or `pgs eval` samples.
See [Trajectory audit](../guides/trajectory-audit.md).

```bash
pgs audit outputs/rl                                   # report; exit 1 on findings
pgs audit outputs/rl --out outputs/rl/audit            # + the audit packet (index.md, cases/, AGENT_AUDIT.md)
pgs audit eval/ckpt_a eval/ckpt_b --out audit/         # pgs eval outputs as checkpoints, in this order
pgs audit outputs/rl --since 200 --per-kind 8 --json
pgs audit outputs/rl --out outputs/rl/audit --wandb my-project    # the cases as a wandb table
pgs audit outputs/rl --trackio my-project [--trackio-group my-run] # the cases as trackio traces
```

Options: `--out DIR`, `--since N`, `--until N`, `--per-kind N` (cases per reason, default 5), `--seed`,
`--success-reward` / `--failure-reward` (default: automatic), `--set PART.KEY=VALUE` (a signal's or selector's
setting), `--plugin` (a module or `.py` file registering more parts), `--json`, `--wandb PROJECT` (+ `--wandb-group`,
`--wandb-entity`), `--trackio PROJECT` (+ `--trackio-group`; default group: the first path's directory name),
`--list` (the signals, selectors, rules and sources). Exit codes: 0 no findings, 1 findings, 2 a usage error or a
failed wandb / trackio export (the report is printed first).

### loops

Find tool-call and thinking loops across RL rollout dumps, `pgs eval` directories, and Harbor jobs; build single-turn
DPO action pairs from escaped tool-call loops (DeLoop, [arXiv:2610.19376](https://arxiv.org/abs/2610.19376)); and
check a candidate checkpoint against its base to verify that loops fell without hurting score or healthy re-tests.
See [DPO loop pairs](../guides/dpo.md#tool-call-loop-pairs-pgs-loops) and [Trajectory audit](../guides/trajectory-audit.md#the-signals).

```bash
pgs loops find  runs/rl/rollouts                                    # loop shares, starts, ends, pair count, top cases
pgs loops pairs runs/rl/rollouts -o loops/actions.jsonl             # DPO rows (chosen escape vs rejected repeat)
pgs train --config configs/loops_actions.yaml                       # train on the pairs (plain DPO, sft_weight: 0.0)
pgs loops check eval/base eval/fixed                                # paired bootstrap: loops fell, score & re-tests kept
```

- **`find PATH...`**: read-only report via `audit.sources.discover` (split by mode when recorded; side-by-side columns for several paths). Options: `--min_count N` (default 3), `--top N` (default 5), `--fail_over SHARE` (exit 1 above it), `--json`. Refuses dumps written with `dump_content: false` instead of printing `0%`.
- **`pairs PATH... -o FILE`**: exports single-turn DPO rows (`prompt`, `chosen`, `rejected`, `tools`, `chat_template_kwargs`, `loop`). Options: `--max_per_loop N` (default 2), `--eval_frac X` + `--eval_out FILE` (task-disjoint split), `--seed N`, `--chat_template_kwargs JSON` (required for older dumps that did not save template kwargs), `--json`. Drops and reports unescaped loops, missing results, unparseable text-protocol calls, images, and `context_rewrites`; exits 1 when 0 pairs are produced.
- **`check BASE CANDIDATE`**: compares two `pgs eval` directories paired by item per task and mode (`evalstats.paired_bootstrap`). Fails (exit 1) if loops did not fall, score dropped below `-margin` (`--margin 0.01`), healthy re-tests (`rechecks`) fell significantly, or items / sampling settings differ. Options: `--kind auto|tools|thinking`, `--margin X`, `--resamples N`, `--confidence X`, `--seed N`, `--json`.

### eval

Evaluate a checkpoint on tasks defined in YAML (ours, or task files of lm-evaluation-harness) with the prompt rendering, chat template arguments, tool-call parsing, environments and rewards of training. One engine serves the run; single-turn tasks are submitted at once and scored while the engine generates; multiple choice is scored by log-likelihood with one prefill per question. Each task and thinking mode is one result, written in the [`pgs compare`](#compare) format. See the [Evaluation guide](../guides/evaluation.md).

```bash
pgs eval --model runs/sft/final --suite core # the curated suite: a table, summary.json, report.md
pgs eval --model runs/sft/final --tasks gsm8k,math500 --k 4 --modes plain,think --out eval/sft
pgs eval --model runs/sft/final --tasks path/to/lm_eval/tasks/gsm8k/gsm8k.yaml   # an lm-eval task file
pgs eval --config eval.yaml                  # model, engine, run, sampling, modes, tasks
pgs eval --model runs/sft/final --tasks my_task.yaml,mmlu_pro --limit 500 --temperature 0.7 --top_p 0.8 --top_k 20
pgs eval --list                              # built-in tasks and suites
```

| Option | |
|---|---|
| `--model` | the checkpoint (a Hugging Face id or a path) |
| `--tasks` | comma-separated built-in names or task YAML files (ours or lm-eval's; globs expand) |
| `--suite` | a built-in suite (`core`, `quick`, `multilingual`, `loglikelihood`) or a suite YAML file |
| `--template` | `chat` or `completion` (raw text) for every task; default: the task's own (lm-eval tasks: completion) |
| `--num_fewshot` | lm-eval tasks: few-shot examples (default: the task's) |
| `--k` | samples per item (default 1) |
| `--modes` | thinking modes, each a separate result: `default` (the template's own), `plain` (`enable_thinking: false`), `think` (`enable_thinking: true`), or modes the config defines |
| `--out` | the output directory (default `eval_results`) |
| `--limit`, `--head` | items per task: a fixed-seed sample, the same for every checkpoint; `--head` keeps the first items instead (lm-eval's `--limit`) |
| `--replicas`, `--devices` | engines per GPU; the GPUs (default: one engine on each visible GPU) |
| `--score_workers` | scorer processes (`-1` automatic, `0` threads) |
| `--cache_dir`, `--no_cache` | the generation cache (default `~/.cache/palingenesis/eval`, or `$PGS_EVAL_CACHE`) |
| `--contamination` | training data files or directories: n-gram overlap with the prompts |
| `--categories` | per-category lines in the table |
| `--push_to_hub` | upload the output directory to a (private) dataset repository |
| `--temperature`, `--top_p`, `--top_k`, `--presence_penalty`, `--max_tokens` | sampling, over every task's and mode's own. Unset: the model's `generation_config.json`; without one, greedy at k = 1 |
| `--backend`, `--max_model_len` | the engine: `vllm` (default), `sglang`, `hf`; its context length |
| `--resume` | keep the items already in the result files |
| `--no_samples` | do not write the per-sample files |
| `--json` | print the run summary as JSON |
| `--config` | an evaluation config (model, engine, run, sampling, modes, tasks) |
| `--list` | list the built-in tasks and suites, then exit |
| `--section.option value` | any option of the [evaluation config](configuration.md#evaluation-config-pgs-eval): `--run.chunk 256`, `--engine.gpu_memory_utilization 0.4` |

Writes `<task>.<mode>.jsonl` (per item: `id`, `scores`, `cluster`), `<task>.<mode>.samples.jsonl`, `<task>.<mode>.summary.json`, `report.md` and `summary.json` (mean score, unbiased pass@k, bootstrap and Wilson intervals, tokens, truncation and loop shares). Exit code 1 on a config error or when nothing could be scored.

```bash
pgs compare eval/base/gsm8k.think.jsonl eval/sft/gsm8k.think.jsonl --require not_worse --margin 0.02
```

The built-in tasks are the files in `configs/eval/` (`pgs eval --list`).

`pgs eval watch` and `pgs eval serve` run the asynchronous evaluator of a training run's `eval_tasks`
(`eval_tasks.placement: async`; see [Asynchronous evaluation](../guides/evaluation.md#asynchronous-evaluation-on-gpus-of-its-own)):

```bash
pgs eval watch runs/sft [--backlog latest|all] [--poll 30] [--once] [--spec_timeout 0]   # its checkpoints as they are saved
pgs eval serve --dir runs/rl [--host 0.0.0.0] [--port 0] [--idle_timeout 300] [--spec_timeout 0]   # the weights it pushes
```

`watch` evaluates the checkpoints `train.save_steps` writes (`eval_tasks.transport: checkpoint`; `--once`: what is
there, then exit); `serve` receives the trainer's weights over TCP (`transport: push`; `--port 0` picks a free port,
written to `<dir>/eval_tasks/service.json`).

### compare

Score an evaluation with intervals, or compare two checkpoints on the same items. Input: JSONL result files ([`pgs eval`](#eval) writes them; any harness can), one row per item with an `id` and its samples' scores (`scores: [1, 0, 1]`, or one `correct` / `score` / `reward`), optionally a `cluster` (items that are not independent: paraphrases, translations, one task's variants resample together).

Options: `--k` (default `1,2,4,8,16,32,64`), `--threshold` (a passing score, default 0.5), `--resamples` (10000),
`--confidence` (0.95), `--seed`, `--id_field` (`id`), `--cluster_field` (`cluster`), `--strict`, `--require
better|not_worse`, `--margin` (default 0.01), `--json`.

```bash
pgs compare results_a.jsonl                                   # mean score and pass@k with bootstrap intervals
pgs compare base.jsonl candidate.jsonl --k 1,4,8 --json       # paired on the common ids
pgs compare base.jsonl candidate.jsonl --require not_worse --margin 0.02    # exit 1 unless met
```

Per file: the mean score (per item, then over items) and the unbiased pass@k (Chen et al. 2021, `1 - C(n-c, k) / C(n, k)` per item) for every k up to the smallest sample count, each with a percentile bootstrap interval over items or clusters. For two files: B - A of each metric with a paired bootstrap interval and p-value, a sign-flip permutation p-value (exact up to 20 items or clusters), and the exact McNemar test when both have one 0 / 1 sample per item. Items in only one file are counted and left out (`--strict`: an error). `--require better` needs the interval of the mean-score difference above 0; `--require not_worse` its lower end above `-margin`. The report also counts the items that moved up and down and gives the smallest difference the set would find 8 times out of 10 (`detectable_diff`). The statistics are in `palingenesis.evalstats` (standard library only) for use from scripts.

### diff-run

Compare two checkpoint evaluation or rollout JSONL dumps (`before` vs `after`) on their shared items: runs paired bootstrap CI and exact McNemar test, isolates flipped episodes (`regressions` and `improvements`), pinpoints the earliest diverging assistant turn and tool calls in multi-turn conversations, and optionally exports length-checked regression-repair DPO pairs (`--mine-out`) directly ready for `pgs train` with `dpo.length_norm: true`. With 2 or more 0 / 1 samples per item on both sides it says how many flips sampling alone would give.

```bash
pgs diff-run eval/v4/items.jsonl eval/v5/items.jsonl --mine-out repairs.jsonl --max-len-ratio 2.5 --json
```

Options: `--score-field` (`score`), `--threshold` (`0.5`), `--mine-out`, `--max-len-ratio` (`0` = off), `--seed` (`0`), `--show N` (flipped items to list in each direction, `5`; `0` = all), `--json`.

### screen

Difficulty screening of an RL prompt pool: k rollouts per row with the RL config's rendering, environment and rewards; rows with `--min_rate` < pass rate < `--max_rate` go to `<output>.kept.jsonl`. With `--triage`, also writes `<output>.zero_pass.jsonl` and `<output>.solved.jsonl` and reports per-family readiness buckets (`frontier`, `zero_pass`, `too_easy`), warning when any family has $\ge 50\%$ zero-pass prompts. Resumable. See [Screening the pool](../guides/rl.md#screening-the-pool-before-the-run).

```bash
pgs screen --config configs/rl_math.yaml --k 8 --triage --output pool_screened.jsonl --json
```

Options: `--config`, `--output` (required), `--k` (8), `--model` (default: the config's), `--temperature`,
`--min_rate` (0), `--max_rate` (1), `--split train|eval|all`, `--rows N` (0 = all), `--chunk` (256), `--triage`, `--json`, and
`--section.option value` overrides of the RL config.

### pairs

Contrastive twin pairs for preference training: prompts that differ by a small edit and need different answers, each pair's rejected side being the sibling's answer, in both directions. `check` reports identical sides, contradictions, duplicates, twin pairs and their direction balance in any DPO file, and warns when the chosen answer is the longer (or the shorter) one in 65% of the pairs or more. See [Contrastive twin pairs](../guides/dpo.md#contrastive-twin-pairs).

```bash
pgs pairs build twins.jsonl -o twin_pairs.jsonl [--prediction_field model_answer --only_misread]
pgs pairs check dpo_rows.jsonl --require_balanced
```

### gradients

One forward and backward pass with the training config: gradient norms per tensor and per layer, vanishing or exploding gradients,
parameters that get no gradient. Needs a GPU for real models. Exit code 1 when an issue is found.

```bash
pgs gradients --config config.yaml
```

### version

Show the installed versions, where palingenesis is installed and its commit: what a bug report needs.

```bash
pgs version
```

### help

What a config option does, its type and default in every command that reads it, and how to set it; the text is the one of the
[configuration reference](configuration.md). A section lists its options; any other word looks for it in the names of the
options, then in their descriptions.

```bash
pgs help train.learning_rate     # an option, in each command that reads it
pgs help memory                  # a section
pgs help packing                 # a word
pgs help fit                     # a command: the same as pgs fit --help
```

### completion

Completes commands, their options and values, and the config options (`pgs train sft.yaml --train.learn<Tab>`; fish and
zsh show their default and description). `pgs completion` alone prints how to install it for your shell:

```bash
pgs completion fish > ~/.config/fish/completions/pgs.fish    # fish
echo 'eval "$(pgs completion bash)"' >> ~/.bashrc            # bash
echo 'eval "$(pgs completion zsh)"' >> ~/.zshrc              # zsh, after compinit
```

The options of each command are read once per installed version and kept in `~/.cache/palingenesis/completion.json`.

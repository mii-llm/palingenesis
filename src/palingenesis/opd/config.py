"""OPD configuration — typed sections, YAML + CLI, strict like the SFT Config.

    config = OPDConfig.from_yaml("configs/distill_math.yaml")
    pgs distill --config configs/distill_math.yaml --train.learning_rate 5e-6 \\
        --teachers.qwen.backend vllm --sources.gsm8k.max_new_tokens 384

Teachers and prompt sources are named mappings (``teachers: {name: {...}}``,
``sources: {name: {...}}``); each source routes its prompts to one teacher.
"""

import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from palingenesis.cmr import CMRConfig
from palingenesis.config import MoEConfig
from palingenesis.config_base import ConfigBase
from palingenesis.errors import PalingenesisError
from palingenesis.eval.config import EvalTasksConfig
from palingenesis.hooks import PolicyPluginsConfig
from palingenesis.validate_data import valid_think_tags

LOSSES = ("full_rkl", "topk_kl", "sampled_rkl", "xtok", "rs_kd")
TOKEN_WEIGHTINGS = ("none", "sure", "entropy")
SOURCE_FORMATS = ("messages", "mcqa", "agent_traces")
ROLLOUT_BACKENDS = ("hf", "vllm", "vllm_server", "sglang", "sglang_server")
ROLLOUT_PUSH_MODES = ("fold", "native")
TEACHER_BACKENDS = ("hf", "vllm")
PACKING_MODES = ("padded", "varlen", "tree")  # train.packing (palingenesis.opd.packing)


@dataclass(slots=True)
class OPDModelConfig:
    # No default on purpose: the student/teacher pair is the experiment's
    # central decision. See configs/distill_*.yaml for worked examples.
    student: str = ""
    gradient_checkpointing: bool = False
    # Liger's fused kernels (RMSNorm, SwiGLU, RoPE, ...) in the student and hf teachers, on CUDA
    use_liger_kernel: bool = True
    # Compile each student transformer layer in place with dynamic=True for variable rollout lengths.
    # Takes precedence over use_liger_kernel (inductor fuses the same ops). Off by default.
    compile: bool = False
    # Sequence-tiled MLP on the student for long contexts: 0 = off, -1 = auto (~256 MiB/tile), >0 = tile tokens.
    tiled_mlp: int = 0
    # Student tokens that end a completion besides its eos/generation-config eos,
    # e.g. ["<|end_of_text|>"].
    stop_tokens: list = field(default_factory=list)
    # Extra apply_chat_template arguments for every model (student and teachers),
    # e.g. {enable_thinking: false} for Qwen3's non-thinking mode.
    chat_template_kwargs: dict = field(default_factory=dict)
    trust_remote_code: bool = False


@dataclass(slots=True)
class TeacherConfig:
    model: str = ""
    # Optional PEFT LoRA adapter (local dir or Hub repo for hf / launched vllm; registered LoRA name or local
    # path for an existing vllm server at `url`). Teachers sharing a base model share ONE loaded base (hf) or
    # ONE multi-LoRA vLLM server (vllm); when the student also uses `lora.rank > 0` on the same base
    # (`model: self` or `model == model.student`, backend hf, same device, offload false), the frozen adapter
    # attaches directly onto the student's base model with zero extra base weight copies.
    adapter: str = ""
    # Tokenizer to render and score with (empty = the model's).
    tokenizer: str = ""
    # "hf": in-process, frozen bf16, full-vocabulary logits (every loss).
    # "vllm": a vLLM server scoring prefill-only top-k log-probs (topk_kl,
    # sampled_rkl, xtok) — launched by the trainer, or reached at `url`.
    backend: str = "hf"
    # Loss for this teacher's samples; empty = full_rkl (hf) / topk_kl (vllm) for a
    # teacher sharing the student's vocabulary, xtok for a different tokenizer.
    loss: str = ""
    # hf: device (empty = the student's), and parking on CPU between scoring
    # calls (for several teachers that do not fit on the GPU together).
    device: str = ""
    offload: bool = False
    # vllm: an already running server (empty = launch one on the student's GPU).
    url: str = ""
    gpu_memory_utilization: float = 0.15
    # vllm: extra server arguments, e.g. ["--quantization", "fp8"] (a 27B teacher in ~28 GB next to the student).
    vllm_args: list = field(default_factory=list)
    # Shared vocabulary: student end-of-turn token -> teacher's, e.g.
    # {"<|im_end|>": "<|eot_id|>"} (empty = auto, see token_bridge).
    eos_map: dict = field(default_factory=dict)
    # Extra texts that must tokenize identically for a shared vocabulary.
    probe_texts: list = field(default_factory=list)
    trust_remote_code: bool = False


@dataclass(slots=True)
class SourceConfig:
    # "messages":     chat JSONL of {"messages": [...]} ending with a user turn, optional
    #                 "answer" (then greedy dev accuracy is reported too)
    # "mcqa":         multiple-choice pool (pool-row JSONL, see palingenesis.opd.pool)
    # "agent_traces": recorded agent conversations (JSONL or parquet with messages and
    #                 tools); the student regenerates their assistant turns (opd.traces)
    format: str = "messages"
    path: str = ""
    weight: float = 1.0
    # Teacher name (empty = the first teacher).
    teacher: str = ""
    # Route rows to teachers by topic: the row field holding the topic, and
    # {teacher: [topics]}; topics not listed go to `teacher`.
    topic_field: str = ""
    topic_teachers: dict = field(default_factory=dict)
    # ---- messages: privileged teacher context ----
    # Row field with text only the teacher sees (a reference solution, the verifier's expected output, a
    # task's solution script), added to the teacher's copy of the last user turn by `privileged_template`
    # ({content}: that turn, {privileged}: the field; also {question}: the last user turn, {system}: the system
    # turn). The student is scored by a teacher that knows the answer: on-policy self-distillation with
    # privileged information (OPSD, 2602.04942) when the teacher is the student's own checkpoint. Empty = off;
    # rows without the field are ordinary rows.
    privileged_field: str = ""
    privileged_template: str = "{content}\n\n{privileged}"
    # "user": the template rewrites the last user turn; "system": it rewrites (or creates) the system turn, so the
    # teacher reads the note as an instruction to itself rather than as the user's words
    privileged_role: str = "user"
    # Several kinds of privileged context in one source (instead of the three options above): a list of views
    # {name, template, role: user | system, field: "", weight: 1}. A view with a `field` applies to the rows where
    # that field is non-empty and places it with {privileged}; a view without one applies to every row and builds
    # the teacher's turn from the conversation itself, e.g. {name: re2, template: "{content}\n\nRead the question
    # again: {question}"} or {name: system_facts, template: "{system}\n\n{content}"}. Each rollout draws one
    # applicable view by weight (held-out rows: one fixed view per row); rows with none are ordinary rows.
    # Logged per source as privileged/<view> (the share of the batch's rollouts).
    # A view may also change the tool schemas the teacher's prompt lists (the student keeps the row's own):
    # tools: drop (the teacher sees none; applies to rows that have tools) or tools_field: a row field with the
    # teacher's own list (OpenAI schemas or their JSON string; applies where present, as `field`; [] = none). Such
    # a view needs no template (context ablation: the teacher is the model without the tools that trigger a refusal).
    privileged_views: list = field(default_factory=list)
    # A row field holding that row's own template (same placeholders), used instead of the view's (or
    # privileged_template) where it is non-empty. Checked when the source loads.
    privileged_template_field: str = ""
    # ---- rollout sampling of this source's prompts ----
    # A mixture drawn per rollout: [{weight, temperature, top_p, top_k, presence_penalty}, ...] (missing keys:
    # weight 1, temperature rollout.temperature, top_p 1, top_k 0, presence_penalty 0). E.g. half the non-thinking rollouts at the
    # deployment sampling ({temperature: 0.7, top_p: 0.8, top_k: 20}) so the student is trained on the states
    # it reaches when deployed, where repetition loops start, not only on its T=1 states. full_rkl, topk_kl
    # and rs_kd score the student's own (unscaled) distribution on whatever states were visited, so they stay
    # exact; sampled_rkl and xtok need the sampling to be the student's own (their behaviour log-probs).
    # Empty = rollout.temperature, untruncated.
    sampling_mix: list = field(default_factory=list)
    # Chat-template arguments for this source, over model.chat_template_kwargs (e.g. {enable_thinking: true}
    # for one thinking source next to non-thinking ones). messages rows: a row's own kwargs win over these.
    # agent_traces runs: every row of the source renders with them (split thinking / non-thinking rows into
    # two sources; a messages row whose own kwargs disagree is an error there).
    chat_template_kwargs: dict = field(default_factory=dict)
    # ---- agent_traces ----
    messages_field: str = "messages"
    tools_field: str = "tools"
    # Delimiters of reasoning baked into the assistant content, e.g. ["[THINK]", "[/THINK]"]
    # (empty = the student template's own, else <think></think>); see data.think_tags.
    think_tags: list = field(default_factory=list)
    branches_per_trace: int = 8  # turns regenerated per sampled trace (0 = all)
    # Repetition onsets (opd.traces.OnsetScan), for traces the student recorded itself: where an assistant turn starts
    # to repeat earlier assistant text (a share >= onset_threshold of the last onset_window tokens close an
    # onset_ngram-token n-gram seen before; n-grams in more than onset_common of the earlier turns are scaffolding and
    # do not count). onset_branches: extra regenerated turns per trace, starting at the earliest onsets, mid-turn
    # (the student continues from the token before the repetition; 0 = off). onset_kd_tokens: recorded-turn
    # distillation keeps this many tokens of each repetitive run (the teacher agrees with a loop a few repeats in;
    # -1 = keep all). Both off by default; with either on, the trunk may be the whole trace (its last turn included).
    onset_branches: int = 0
    onset_kd_tokens: int = -1
    onset_ngram: int = 6
    onset_window: int = 32
    onset_threshold: float = 0.75
    onset_common: float = 0.5
    # Failed tool calls (opd.traces.FailedTurns), read from the data whatever the harness or template: an assistant
    # turn failed when an observation answering it (messages up to the next assistant turn with a role in
    # error_roles) matches one of error_patterns (regular expressions, re.search; e.g. "^Error:", "command not
    # found"), when it or such an observation has a truthy error_field (a per-message error record), or, with
    # error_invalid_calls, when it calls a tool the trace does not declare or with arguments that are not a JSON
    # object. error_weight: loss weight of a failed turn's tokens, regenerated and recorded (SAGE-OPD gives
    # deterministic failures full weight). first_error_weight: the first failed turn's, in failed episodes
    # (success_field: a row field, falsy or <= 0 = failed; empty = every episode). error_branches: extra
    # regenerated turns per trace at failed turns, the first one first. The loss stays a weighted mean (weights
    # renormalized over the batch). All off by default (weights 1, no patterns).
    error_patterns: list = field(default_factory=list)
    error_roles: list = field(default_factory=lambda: ["tool"])
    error_field: str = ""
    error_invalid_calls: bool = False
    error_weight: float = 1.0
    first_error_weight: float = 1.0
    success_field: str = ""
    error_branches: int = 0
    # Teacher-reliability cutoff (opd.traces.TeacherCutoff, STRIDE): per recorded turn, the teacher's mean log-prob
    # of its tokens (the first cutoff_tokens; 0 = all); the trace stops being supervised after the first turn where
    # their sum from the first turn (cutoff_window 0, STRIDE's statistic: -1 to -3 there) or their mean over the
    # last cutoff_window turns falls below cutoff_logp. Later turns, recorded and regenerated, get loss weight
    # cutoff_weight (0 = dropped). 0 = off. Training only: dev metrics score every held-out turn.
    cutoff_logp: float = 0.0
    cutoff_window: int = 0
    cutoff_tokens: int = 0
    cutoff_weight: float = 0.0
    max_context: int = 32768  # tokens of context a regenerated turn may have
    max_new_tokens: int = 512
    # Held-out rows: split off `path` (deterministic, hash-ranked, unique), or all
    # of `dev_path` when set (e.g. a benchmark's test split, same format as path).
    dev_size: int = 200
    dev_path: str = ""
    # System message for rendered mcqa prompts (empty = the template default).
    system_message: str = ""
    # ---- mcqa-only ----
    # Prompt templates (empty = the library's neutral English defaults). To train
    # against a specific benchmark put its VERBATIM templates here. Placeholders:
    # {question} and {options} required; {topic} and {merged_letters} optional.
    fast_template: str = ""
    cot_template: str = ""
    # The benchmark's official few-shot file (empty = pool/zero-shot regimes only).
    shots_path: str = ""
    # Shot-regime mixture per prompt: reference shots / k pool shots / zero-shot.
    p_reference_shots: float = 0.5
    p_pool_shots: float = 0.25
    pool_shots_max_k: int = 5
    # Fraction of prompts rendered with the CoT template (max_new_tokens applies to
    # the fast template, cot_max_new_tokens to CoT).
    cot_fraction: float = 0.0
    cot_max_new_tokens: int = 300

    def privileged_view_list(self) -> list[dict]:
        """The source's privileged views, normalized to {name, template, role, field, weight, tools, tools_field}:
        privileged_views, or the single view of privileged_field / privileged_template / privileged_role
        ("privileged"), or none. template "" = the turn's text is unchanged (a view that changes the tools only)."""
        if self.privileged_views:
            return [
                {
                    "name": str(v.get("name", "")),
                    "template": v.get("template", "") or "",
                    "role": v.get("role", "user"),
                    "field": v.get("field", "") or "",
                    "weight": v.get("weight", 1.0),
                    "tools": v.get("tools", "keep"),
                    "tools_field": v.get("tools_field", "") or "",
                }
                for v in self.privileged_views
                if isinstance(v, dict)
            ]
        if self.privileged_field:
            return [
                {
                    "name": "privileged",
                    "template": self.privileged_template,
                    "role": self.privileged_role,
                    "field": self.privileged_field,
                    "weight": 1.0,
                    "tools": "keep",
                    "tools_field": "",
                }
            ]
        return []


@dataclass(slots=True)
class OPDRolloutConfig:
    # "hf": the trainer's own model.generate (always works, slow).
    # "vllm": an in-process vLLM engine on the student's GPU (sleeps while training).
    # "vllm_server": a separate vLLM server fed weights over CUDA IPC (experimental).
    # "sglang": an in-process SGLang engine on the student's GPU (sleeps while training); "sglang_server": a
    # separate SGLang server (this GPU, or rollout.url). See the RL guide's backend table.
    backend: str = "hf"
    batch_prompts: int = 32  # prompts per optimizer step
    group_size: int = 1  # rollouts per prompt
    temperature: float = 1.0
    # Policy versions a batch may lag behind the weights it trains (0 = on-policy).
    # > 0 overlaps rollout with training (vllm backends only).
    max_staleness: int = 0
    micro_seqs: int = 64  # hf: sequences per generate() call
    gpu_memory_utilization: float = 0.3  # vllm: GPU fraction for weights + KV cache
    max_model_len: int = 4096  # vllm: prompt + completion tokens
    enforce_eager: bool = False  # vllm: no CUDA graphs (faster start, slower decode)
    # vllm: automatic prefix caching (agent traces: the turns of one trace share its prefill)
    prefix_caching: bool = False
    # vllm, max_staleness 0: release the engine's memory while the trainer trains. Off keeps
    # it resident (no wake-up per step) when its gpu_memory_utilization fits beside training.
    sleep: bool = True
    url: str = ""  # vllm_server: a running server (empty = launch one)
    # vllm: sequences decoded concurrently. 0 = every sequence a step generates at once
    # (at least 256; vLLM's own default on an A100 is 256, which caps larger batches).
    max_num_seqs: int = 0
    # sglang / sglang_server: extra SGLang engine arguments (ServerArgs fields); those set above are refused.
    sglang_args: dict = field(default_factory=dict)
    # sglang_server: how the weights reach the server: auto | tensor (CUDA IPC, same GPU) | distributed (NCCL, a
    # server at rollout.url on another GPU or node) | disk (a checkpoint in weight_sync_dir, default
    # <output_dir>/rollout_weights). As in pgs rl.
    weight_sync: str = "auto"
    weight_sync_dir: str = ""
    weight_bucket_mb: int = 512  # sglang backends: weights sent per update call
    # With student lora.rank > 0 on vllm: "fold" (default) lazily folds W + s B A per tensor into the engine
    # (plain-model decode speed, works with sleep and DoRA); "native" pushes only the student PEFT adapter to
    # vLLM's LoRA runtime (needs backend vllm, lora.dora: false; uses level-1 sleep when rollout.sleep is true).
    push: str = "fold"


def rollout_max_num_seqs(config) -> int:
    """vLLM's max_num_seqs for the student engine: rollout.max_num_seqs, or every sequence one
    step generates (prompts x group x regenerated turns per trace, times the steps in flight)."""
    rollout = config.rollout
    if rollout.max_num_seqs > 0:
        return rollout.max_num_seqs
    branches = max([1] + [s.branches_per_trace for s in config.sources.values() if s.format == "agent_traces"])
    return min(2048, max(256, rollout.batch_prompts * rollout.group_size * branches * (1 + rollout.max_staleness)))


@dataclass(slots=True)
class OPDLossConfig:
    top_k: int = 8  # teacher top-k for topk_kl and xtok's dense term
    beta: float = 1.0  # topk_kl / dense: weight of reverse KL (1 - beta: forward)
    is_low: float = 0.5  # sampled_rkl / xtok: importance ratios outside
    is_high: float = 2.0  # [is_low, is_high] are zeroed (ICE-POP)
    length_norm: bool = False  # per-sequence mean instead of per-token mean
    xtok_spread: str = "chunk"  # "chunk" or "proportional" (see losses.xtok)
    xtok_dense_weight: float = 0.0  # xtok: top-k KL at one-to-one chunks
    mask_whitespace: bool = True  # xtok: no loss on whitespace-only chunks
    # rs_kd (Random Sampling KD, arXiv 2503.16870): forward KL to `rs_rounds` tokens drawn
    # from the teacher's distribution raised to `rs_temperature`, importance-weighted.
    rs_rounds: int = 50
    rs_temperature: float = 1.0
    # Which completion tokens the loss weighs, for every loss:
    #   none     all equally
    #   sure     w = 1 + sure_alpha (1 - p_student(token)), detached (SuRe, arXiv 2608.25643)
    #   entropy  only the entropy_keep fraction of tokens with the highest student entropy
    #            in each scoring micro-batch ("forking tokens", arXiv 2506.01939)
    # agent_traces: weight of distillation on the recorded assistant turns inside each trace
    # (off-policy, from the teacher pass the regenerated turns need anyway; 0 = off)
    trace_kd_weight: float = 0.0
    # agent_traces: weight of distillation on the regenerated turns (on-policy). 0 = no
    # rollouts at all: distillation on the recorded turns only (with trace_kd_weight > 0)
    trace_branch_weight: float = 1.0
    token_weighting: str = "none"
    sure_alpha: float = 1.0
    entropy_keep: float = 0.2


@dataclass(slots=True)
class OPDTrainConfig:
    output_dir: str = "./runs/opd"
    steps: int = 1000
    learning_rate: float = 1e-6
    # "adamw" (fp32 moments, 16 bytes/param with the fp32 weights and grads) or "adamw8bit" /
    # "paged_adamw8bit" (bitsandbytes 8-bit moments): room for a large teacher on the same GPU.
    optimizer: str = "adamw"
    # Freeze input token embeddings and output LM head (tied or untied) so vocab weights stay at L2=0 during
    # consolidation, skipping head grad_weight GEMMs (fused_rkl) and vocab optimizer states.
    freeze_embeddings: bool = False
    # Muon (optimizer: muon; palingenesis.muon). muon_ns: "gram" (Gram Newton-Schulz with a restart, ~half the FLOPs
    # on rectangular matrices) or "standard"; muon_scale: "moonlight" (update RMS matched to AdamW: the same learning
    # rate and weight decay apply) or "spectral" (needs a larger LR); muon_min_dim: thinner matrices stay on AdamW;
    # muon_backend: "auto" (quack symmetric-GEMM kernels on Hopper/Blackwell when installed, torch otherwise),
    # "torch" or "quack"; muon_compile: torch.compile the Newton-Schulz step (off: the step is GEMM-bound, compiling
    # gave 0-5% on an A100 for seconds of compile time per matrix shape).
    muon_ns: str = "gram"
    muon_scale: str = "moonlight"
    muon_momentum: float = 0.95
    muon_min_dim: int = 32
    muon_backend: str = "auto"
    muon_compile: bool = False

    def muon_options(self) -> dict:
        return {
            "ns_method": self.muon_ns,
            "scale": self.muon_scale,
            "momentum": self.muon_momentum,
            "min_dim": self.muon_min_dim,
            "backend": self.muon_backend,
            "compile": self.muon_compile,
        }

    warmup_steps: int = 20
    lr_scheduler: str = "cosine"  # "cosine" or "constant"
    max_grad_norm: float = 1.0
    seed: int = 0
    score_micro_seqs: int = 16  # sequences per scoring forward (student and teacher)
    # How a scoring micro-batch is laid out for the student's forward / backward and the hf teachers' forward
    # (palingenesis.opd.packing over palingenesis.tree_packing):
    #   padded  right-padded rows, one per completion (agent_traces: the chunk-wise tree of seco_tree)
    #   varlen  one row, the sequences end to end: no padding
    #   tree    one row, the sequences' prefix trie: a group's prompt is forwarded once for its group_size
    #           completions (agent_traces: the trunk once for every regenerated turn and onset branch), by each
    #           model on its own token sequences (a privileged teacher prompt is shared among its completions)
    # Both packed modes compute the same losses and gradients as padded (up to floating-point order). They need
    # softmax attention configured for sdpa and Gated DeltaNet recurrent layers. vLLM teachers score through their
    # server as before.
    packing: str = "padded"
    # packing varlen / tree: packed tokens per micro-batch (0 = score_micro_seqs x the longest sequence of the
    # batch, what a padded micro-batch holds at most; agent_traces: tree_chunk_size + tree_branch_tokens)
    packing_tokens: int = 0
    # packing tree: K/V rows a micro-batch's attention may gather per layer (0 = 8 x the token budget)
    packing_gather_tokens: int = 0
    eval_every: int = 50  # dev metrics every N steps, and before the first (0 = off)
    eval_samples: int = 200  # dev prompts per source
    # Also sample each messages source's dev prompts at this sampling ({temperature, top_p, top_k, presence_penalty},
    # e.g. a model's
    # recommended deployment settings) and report dev_loop (share of answers that end in a repetition loop or hit
    # the token budget) and dev_len_deploy. Loops after on-policy distillation can appear only at the deployment
    # sampling, not at the rollout temperature. Empty = off.
    eval_sampling: dict = field(default_factory=dict)
    save_steps: int = 0  # checkpoint every N steps (0 = final only)
    keep_checkpoints: int = 3  # newest step_* dirs kept on disk (0 = keep all)
    tree_chunk_size: int = 8192  # agent_traces: tokens per chunk of the trunk (activation memory)
    tree_branch_tokens: int = 8192  # agent_traces: padded tokens per batched forward of regenerated turns
    tree_min_gap: int = 1024  # agent_traces: trunk tokens between cuts at turns (fewer, larger passes)
    # "auto" (the default): the newest complete step_* checkpoint in output_dir, or a fresh start when there is none;
    # a step_* checkpoint dir; null or "": start fresh even when checkpoints exist
    resume_from: str | None = "auto"
    # Stop after this step (0 = run to `steps`): the LR schedule stays the one of `steps`, so a run can be done in
    # chunks (stop_at 50, then resume_from auto with stop_at 100, ...) and still follow one schedule. The stop step is
    # evaluated and saved as step_<stop_at> (resumable); `final` is written only at `steps`.
    stop_at: int = 0


@dataclass(slots=True)
class OPDLoggingConfig:
    log_every: int = 1
    # Every N steps, write the batch's completions (text, finish reason, sampler and teacher log-probs) to
    # <output_dir>/rollouts/ (palingenesis.rollouts; read them with `pgs rollouts`). 0 = never.
    dump_trajectories: int = 0
    dump_groups: int = 0  # prompts (with all their rollouts) per dumped batch, drawn at random (0 = all of them)
    dump_content: bool = True  # false: counts and log-probs only (no prompts or completions)
    # ── Measurements that cost memory or compute: all off by default (palingenesis.probes) ──
    # Every N steps (0 = off), ||update|| / ||weights|| over the trained parameters, by part of the model, from at most
    # 16k random positions of every tensor (up to 17 MB while the optimizer steps, one read from the GPU).
    update_ratio_every: int = 0
    # Score the held-out completions one at a time, so that dev_kl_se is the error over completions and not over
    # micro-batches. Slower evaluations; the training steps do not change.
    dev_kl_per_prompt: bool = False
    # Every metric of every logged step in <output_dir>/metrics.jsonl, with or without a tracker
    metrics_file: bool = True
    use_wandb: bool = False
    use_trackio: bool = False
    # Further metric backends: `module:Class` or `file.py:Class` (palingenesis.logging.Tracker documents the interface)
    trackers: list = field(default_factory=list)
    project: str = "palingenesis-opd"
    run_name: str = ""


# Sections and options of the first OPD config format, with where they went.
_MOVED = {
    "bridge": "moved: eos_map and probe_texts to teachers.<name>, extra_stop_tokens to model.stop_tokens.",
    "data": "replaced by `sources: {<name>: {format, path, ...}}` (prompts_path is now path).",
    "sampling": "replaced by `rollout:` (batch_prompts, group_size, temperature); max_new_tokens, "
    "cot_fraction and cot_max_new_tokens are per source.",
    "model.teacher": "moved to `teachers: {<name>: {model: ...}}`.",
    "model.teacher_device": "moved to teachers.<name>.device.",
    "train.loss_fn": "moved to teachers.<name>.loss (full_kl is now full_rkl, sampled_rkl is unchanged).",
    "train.eval_dev_samples": "renamed train.eval_samples.",
}


@dataclass(slots=True)
class OPDLoRAConfig:
    # Low-rank adapters on the student (palingenesis.lora): rank > 0 freezes the base in bf16 and trains float32
    # low-rank deltas. Any hf teacher on the same base (`model: self` or `model == model.student`) attaches its
    # frozen adapter directly onto the student's base model (zero extra base copies in VRAM). 0 = full weights.
    rank: int = 0
    alpha: float = 32.0
    rslora: bool = False
    dora: bool = False
    lr_ratio: float = 1.0
    targets: list = field(default_factory=list)
    exclude: list = field(default_factory=list)
    # Optional PEFT adapter directory to initialize the student's trainable adapter from (fresh runs only;
    # resume loads the checkpoint's own adapter).
    init_adapter: str = ""


@dataclass(slots=True, repr=False)
class OPDConfig(ConfigBase):
    model: OPDModelConfig = field(default_factory=OPDModelConfig)
    lora: OPDLoRAConfig = field(default_factory=OPDLoRAConfig)
    teachers: dict = field(default_factory=dict)  # name -> TeacherConfig
    sources: dict = field(default_factory=dict)  # name -> SourceConfig
    rollout: OPDRolloutConfig = field(default_factory=OPDRolloutConfig)
    loss: OPDLossConfig = field(default_factory=OPDLossConfig)
    train: OPDTrainConfig = field(default_factory=OPDTrainConfig)
    logging: OPDLoggingConfig = field(default_factory=OPDLoggingConfig)
    cmr: CMRConfig = field(default_factory=CMRConfig)  # common-mode rejection (palingenesis.cmr); off by default
    moe: MoEConfig = field(default_factory=MoEConfig)  # MoE students: router balancing (palingenesis.moe)
    # trainer plugins (palingenesis.hooks), e.g. palingenesis.qat:FloatQAT: plugins: {custom: [...]}
    plugins: PolicyPluginsConfig = field(default_factory=PolicyPluginsConfig)
    # evaluation tasks during training (palingenesis.eval; `pgs eval` tasks every train.eval_every steps, on the
    # rollout engine); off by default
    eval_tasks: EvalTasksConfig = field(default_factory=EvalTasksConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "OPDConfig":
        """Load a YAML config. Unknown sections and options are errors (with a
        did-you-mean hint), as for training configs."""
        from palingenesis.config import ConfigError

        with Path(path).open() as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            raise ConfigError(f"{path}: expected a mapping of sections (model:, teachers:, sources:, ...).")
        config = cls()
        for section, options in raw.items():
            if options is None:
                continue
            if not isinstance(options, dict):
                raise ConfigError(f"{path}: `{section}:` must be a mapping.")
            if section in ("teachers", "sources"):
                for name, entry in options.items():
                    if not isinstance(entry, dict):
                        raise ConfigError(f"{path}: `{section}.{name}:` must be a mapping of options.")
                    for key, value in entry.items():
                        config.set(f"{section}.{name}.{key}", value, where=str(path))
            else:
                for key, value in options.items():
                    config.set(f"{section}.{key}", value, where=str(path))
        return config

    @classmethod
    def from_cli(cls, args: list[str] | None = None) -> "OPDConfig":
        """Parse --config file.yaml and --section.option value overrides
        (--teachers.<name>.option / --sources.<name>.option for the mappings)."""
        import sys

        from palingenesis.config import cli_arguments

        args = sys.argv[1:] if args is None else args
        config = cls()
        path, overrides = cli_arguments(args)
        if path is not None:
            config = cls.from_yaml(path)
        for key, value in overrides:
            config.set(key, value, where="command line")
        return config

    def set(self, key: str, value, where: str = "code") -> None:
        """Set one option by dotted key: section.option, or teachers/sources.<name>.option."""
        from palingenesis.config import ConfigError, _section, _set_option

        parts = key.split(".")
        if parts[0] in _MOVED or ".".join(parts[:2]) in _MOVED:
            moved = parts[0] if parts[0] in _MOVED else ".".join(parts[:2])
            raise ConfigError(f"{where}: `{moved}` {_MOVED[moved]}")
        if parts[0] in ("teachers", "sources"):
            if len(parts) != 3:
                raise ConfigError(f"{where}: {key}: use {parts[0]}.<name>.<option> (names cannot contain dots).")
            entries = getattr(self, parts[0])
            entry = entries.setdefault(parts[1], TeacherConfig() if parts[0] == "teachers" else SourceConfig())
            section, section_name, option = entry, f"{parts[0]}.{parts[1]}", parts[2]
        else:
            if len(parts) != 2:
                raise ConfigError(f"{where}: {key}: use <section>.<option>.")
            section, section_name, option = _section(self, parts[0], where=where), parts[0], parts[1]
        field_names = {f.name for f in dataclasses.fields(section)}
        if option in field_names and isinstance(getattr(section, option), (dict, list)) and isinstance(value, str):
            value = yaml.safe_load(value)  # mappings/lists given on the command line
        _set_option(section, section_name, option, value, where=where)

    def teacher_of(self, source: str) -> str:
        return self.sources[source].teacher or next(iter(self.teachers))

    def validate(self) -> list[str]:
        """Raise OPDConfigError on impossible settings; return warnings for suspicious ones.

        Checks that need the tokenizers (a loss that requires a shared vocabulary
        with a teacher that does not have one) run when the trainer loads them.
        """
        errors: list[str] = []
        warnings: list[str] = []
        from palingenesis.config import _merge_type_errors, validate_config_types

        type_errors = validate_config_types(self)
        try:
            self._validate_body(errors, warnings)
        except TypeError:
            if not type_errors:
                raise
        _merge_type_errors(errors, type_errors)
        if errors:
            raise OPDConfigError(
                "OPD configuration has incompatible settings:\n" + "\n".join(f"  ✗ {e}" for e in errors)
            )
        return warnings

    def _validate_body(self, errors: list[str], warnings: list[str]) -> None:
        if isinstance(self.train.learning_rate, (int, float)) and not isinstance(self.train.learning_rate, bool):
            if not math.isfinite(self.train.learning_rate) or self.train.learning_rate <= 0:
                errors.append(f"train.learning_rate must be a finite number > 0, got {self.train.learning_rate!r}.")
        if isinstance(self.train.max_grad_norm, (int, float)) and not isinstance(self.train.max_grad_norm, bool):
            if not math.isfinite(self.train.max_grad_norm) or self.train.max_grad_norm < 0:
                errors.append(f"train.max_grad_norm must be a finite number >= 0, got {self.train.max_grad_norm!r}.")
        rollout, loss = self.rollout, self.loss

        if not self.model.student:
            errors.append("model.student is required (see configs/distill_*.yaml for worked examples).")
        if (
            isinstance(self.model.tiled_mlp, bool)
            or not isinstance(self.model.tiled_mlp, int)
            or self.model.tiled_mlp < -1
        ):
            errors.append(
                "model.tiled_mlp must be an integer >= -1 (0 = off, -1 = auto, >0 = tile tokens), "
                f"got {self.model.tiled_mlp!r}."
            )
        if self.model.compile and self.train.packing != "padded":
            warnings.append(
                f"model.compile with train.packing={self.train.packing!r}: packed micro-batches carry variable layout "
                "metadata which may trigger extra recompilations."
            )
        if not self.teachers:
            errors.append("at least one teacher is required: teachers: {<name>: {model: ...}}.")
        if self.logging.update_ratio_every < 0:
            errors.append("logging.update_ratio_every must be >= 0 (0 = off).")
        if not isinstance(self.plugins.custom, list):
            errors.append("plugins.custom must be a list of plugin entries (module:Class or {class, args}).")
        if not self.sources:
            errors.append("at least one prompt source is required: sources: {<name>: {path: ...}}.")
        for name, teacher in self.teachers.items():
            where = f"teachers.{name}"
            if teacher.model == "self" and self.model.student:
                teacher.model = self.model.student
            if not teacher.model:
                errors.append(f"{where}.model is required.")
            if teacher.backend not in TEACHER_BACKENDS:
                errors.append(f"{where}.backend must be one of {TEACHER_BACKENDS}, got {teacher.backend!r}.")
            if teacher.loss and teacher.loss not in LOSSES:
                errors.append(f"{where}.loss must be one of {LOSSES} (or empty for auto), got {teacher.loss!r}.")
            if teacher.loss in ("full_rkl", "rs_kd") and teacher.backend == "vllm":
                errors.append(
                    f"{where}: {teacher.loss} needs the teacher's full distribution; a vllm teacher only "
                    "returns its top-k. Use loss topk_kl (top-k plus a tail bucket) or sampled_rkl, "
                    "or backend hf."
                )
            if teacher.backend == "vllm" and (teacher.device or teacher.offload):
                errors.append(f"{where}: device and offload apply to hf teachers only.")
            if teacher.backend == "hf" and teacher.url:
                errors.append(f"{where}.url applies to vllm teachers only.")
        for name, source in self.sources.items():
            where = f"sources.{name}"
            if source.format not in SOURCE_FORMATS:
                errors.append(f"{where}.format must be one of {SOURCE_FORMATS}, got {source.format!r}.")
            if source.think_tags and not valid_think_tags(source.think_tags):
                errors.append(
                    f"{where}.think_tags must be two different non-empty strings [open, close], "
                    f"got {source.think_tags!r}."
                )
            if source.topic_teachers and not source.topic_field:
                errors.append(f"{where}.topic_teachers needs topic_field (the row field holding the topic).")
            seen: dict = {}
            for teacher, topics in source.topic_teachers.items():
                if teacher not in self.teachers:
                    errors.append(
                        f"{where}.topic_teachers: {teacher!r} is not one of the teachers {list(self.teachers)}."
                    )
                if not isinstance(topics, list):
                    errors.append(f"{where}.topic_teachers.{teacher} must be a list of topics, got {topics!r}.")
                    continue
                for topic in topics:
                    if topic in seen and seen[topic] != teacher:
                        errors.append(
                            f"{where}.topic_teachers: topic {topic!r} is assigned to both "
                            f"{seen[topic]!r} and {teacher!r}."
                        )
                    seen[topic] = teacher
            errors += privileged_errors(source, where)
            for entry in source.sampling_mix:
                if not isinstance(entry, dict) or set(entry) - {
                    "weight",
                    "temperature",
                    "top_p",
                    "top_k",
                    "presence_penalty",
                }:
                    errors.append(
                        f"{where}.sampling_mix entries are {{weight, temperature, top_p, top_k, presence_penalty}}, "
                        f"got {entry!r}."
                    )
                    continue
                if entry.get("presence_penalty", 0.0) < 0:
                    errors.append(f"{where}.sampling_mix: presence_penalty must be >= 0, got {entry!r}.")
                if entry.get("weight", 1.0) < 0 or entry.get("temperature", 1.0) <= 0:
                    errors.append(f"{where}.sampling_mix: weight must be >= 0 and temperature > 0, got {entry!r}.")
                if not 0 < entry.get("top_p", 1.0) <= 1 or entry.get("top_k", 0) < 0:
                    errors.append(f"{where}.sampling_mix: top_p must be in (0, 1] and top_k >= 0, got {entry!r}.")
            if source.sampling_mix:
                if source.format != "messages":
                    errors.append(f"{where}.sampling_mix applies to format 'messages' only.")
                if sum(e.get("weight", 1.0) for e in source.sampling_mix if isinstance(e, dict)) <= 0:
                    errors.append(f"{where}.sampling_mix needs a positive total weight.")
                not_student = [
                    e
                    for e in source.sampling_mix
                    if isinstance(e, dict)
                    and (
                        e.get("temperature", self.rollout.temperature) != 1.0
                        or e.get("top_p", 1.0) < 1.0
                        or e.get("top_k", 0) > 0
                        or e.get("presence_penalty", 0.0) != 0
                    )
                ]
                teachers = {source.teacher or next(iter(self.teachers), "")} | set(source.topic_teachers)
                for name in teachers:
                    teacher = self.teachers.get(name)
                    if not_student and teacher is not None and teacher.loss in ("sampled_rkl", "xtok"):
                        errors.append(
                            f"{where}.sampling_mix samples away from the student's own distribution, but teacher "
                            f"{name!r} uses {teacher.loss}, whose importance ratios need the student's samples. Use "
                            "full_rkl, topk_kl or rs_kd for this source, or temperature 1 without truncation."
                        )
            if source.format == "agent_traces":
                if source.max_context < 16:
                    errors.append(f"{where}.max_context must be >= 16, got {source.max_context}.")
                if source.branches_per_trace < 0:
                    errors.append(f"{where}.branches_per_trace must be >= 0 (0 = every turn).")
                if source.onset_branches < 0 or source.onset_kd_tokens < -1:
                    errors.append(f"{where}: onset_branches must be >= 0 and onset_kd_tokens >= -1.")
                if source.onset_ngram < 1 or source.onset_window < 1 or not 0 < source.onset_threshold <= 1:
                    errors.append(f"{where}: onset_ngram and onset_window must be >= 1, onset_threshold in (0, 1].")
                if not 0 < source.onset_common <= 1:
                    errors.append(f"{where}.onset_common must be in (0, 1], got {source.onset_common}.")
                if source.onset_branches > 0 and self.loss.trace_branch_weight == 0:
                    errors.append(f"{where}.onset_branches needs loss.trace_branch_weight > 0 (they are regenerated).")
                if source.onset_kd_tokens >= 0 and self.loss.trace_kd_weight == 0:
                    errors.append(
                        f"{where}.onset_kd_tokens shapes recorded-turn distillation: set loss.trace_kd_weight."
                    )
                errors.extend(_failed_turn_errors(where, source, self.loss.trace_branch_weight))
                if source.cutoff_logp > 0:
                    errors.append(f"{where}.cutoff_logp is a log-prob threshold: < 0 (0 = off).")
                if source.cutoff_window < 0 or source.cutoff_tokens < 0:
                    errors.append(f"{where}: cutoff_window and cutoff_tokens must be >= 0.")
                if not 0 <= source.cutoff_weight < 1:
                    errors.append(f"{where}.cutoff_weight must be in [0, 1) (0 = drop the turns after the cutoff).")
            if not source.path:
                errors.append(f"{where}.path is required.")
            if source.teacher and source.teacher not in self.teachers:
                errors.append(f"{where}.teacher {source.teacher!r} is not one of the teachers {list(self.teachers)}.")
            if source.weight < 0:
                errors.append(f"{where}.weight must be >= 0.")
            for option in ("fast_template", "cot_template"):
                if getattr(source, option):
                    errors.extend(_check_template(f"{where}.{option}", getattr(source, option)))
            if not 0.0 <= source.cot_fraction <= 1.0:
                errors.append(f"{where}.cot_fraction must be in [0, 1], got {source.cot_fraction}.")
            if source.p_reference_shots + source.p_pool_shots > 1.0:
                errors.append(f"{where}: p_reference_shots + p_pool_shots must be <= 1.0 (the remainder is zero-shot).")
            if source.format == "messages" and source.cot_fraction > 0:
                warnings.append(f"{where}.cot_fraction is an mcqa-only option and is ignored.")
            if source.format == "mcqa" and source.p_reference_shots > 0 and not source.shots_path:
                warnings.append(
                    f"{where}: p_reference_shots > 0 without shots_path: that regime falls back to zero-shot."
                )
        if self.sources and sum(s.weight for s in self.sources.values()) <= 0:
            errors.append("the source weights must not all be 0.")
        if self.cmr.enabled:
            errors += self.cmr.validate()
        errors += self.moe.validate()
        formats = {s.format for s in self.sources.values()}
        if "agent_traces" in formats:
            if not formats <= {"agent_traces", "messages"}:
                errors.append(
                    "agent_traces runs take agent_traces and messages sources only (a messages prompt becomes a "
                    "one-turn trace); mcqa sources need a plain OPD run."
                )
            for name, source in self.sources.items():
                if source.format == "messages" and (source.sampling_mix or source.privileged_view_list()):
                    errors.append(
                        f"sources.{name}: in an agent_traces run, messages sources are distilled as one-turn traces "
                        "at rollout.temperature, without sampling_mix or privileged context."
                    )
            if self.model.gradient_checkpointing:
                errors.append(
                    "model.gradient_checkpointing: agent_traces runs train through the shared-prefix tree, which needs "
                    "the KV cache that HF gradient checkpointing disables; leave it off (train.tree_chunk_size bounds "
                    "the activation memory)."
                )
            for name, teacher in self.teachers.items():
                if teacher.backend == "hf" and teacher.loss not in ("", "full_rkl"):
                    errors.append(
                        f"teachers.{name}: agent traces are distilled with full_rkl from an hf teacher "
                        "(the teacher scores each regenerated turn from the trace's shared prefill)."
                    )
                if teacher.backend == "vllm" and teacher.loss not in ("", "topk_kl"):
                    errors.append(
                        f"teachers.{name}: agent traces are distilled with topk_kl from a vllm teacher (its "
                        "prompt log-probs: top-k and the student's token at every position)."
                    )
                if teacher.backend == "vllm" and self.loss.top_k < 1:
                    errors.append(f"teachers.{name}: a vllm teacher of agent traces needs loss.top_k >= 1.")

            if rollout.backend != "hf" and not rollout.prefix_caching:
                warnings.append(
                    "agent_traces without rollout.prefix_caching: every regenerated turn prefills its "
                    "whole context; with it the turns of a trace share one prefill."
                )
            if self.train.tree_chunk_size < 64:
                errors.append(f"train.tree_chunk_size must be >= 64, got {self.train.tree_chunk_size}.")
            if self.train.tree_branch_tokens < 0:
                errors.append("train.tree_branch_tokens must be >= 0 (0 = one turn at a time).")
        train = self.train
        if train.packing not in PACKING_MODES:
            errors.append(f"train.packing must be one of {PACKING_MODES}, got {train.packing!r}.")
        else:
            packed = train.packing != "padded"
            for key in ("packing_tokens", "packing_gather_tokens"):
                value = getattr(train, key)
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    errors.append(f"train.{key} must be an integer >= 0 (0 = automatic), got {value!r}.")
                elif value and not packed:
                    errors.append(f"train.{key}: only used with train.packing varlen or tree.")
            if train.packing_gather_tokens and train.packing == "varlen":
                errors.append(
                    "train.packing_gather_tokens: only used with train.packing tree (varlen gathers nothing)."
                )
            if (
                train.packing == "tree"
                and isinstance(train.packing_tokens, int)
                and isinstance(train.packing_gather_tokens, int)
                and 0 < train.packing_gather_tokens < train.packing_tokens
            ):
                errors.append(
                    f"train.packing_gather_tokens ({train.packing_gather_tokens}) must be >= train.packing_tokens "
                    f"({train.packing_tokens}): a row gathers at least its own tokens."
                )
            if train.packing == "varlen" and "agent_traces" in formats:
                errors.append(
                    "train.packing varlen with agent_traces: end to end, every regenerated turn would forward its "
                    "whole context again. Use train.packing tree (the trace as one prefix trie) or padded (the "
                    "chunk-wise tree, train.tree_chunk_size)."
                )
        if self.loss.trace_kd_weight < 0:
            errors.append(f"loss.trace_kd_weight must be >= 0, got {self.loss.trace_kd_weight}.")
        if self.loss.trace_branch_weight < 0:
            errors.append(f"loss.trace_branch_weight must be >= 0, got {self.loss.trace_branch_weight}.")
        if "agent_traces" in formats and self.loss.trace_branch_weight == 0 and self.loss.trace_kd_weight == 0:
            errors.append("loss.trace_branch_weight and loss.trace_kd_weight are both 0: nothing to train.")

        if rollout.backend not in ROLLOUT_BACKENDS:
            errors.append(f"rollout.backend must be one of {ROLLOUT_BACKENDS}, got {rollout.backend!r}.")
        if rollout.max_staleness < 0:
            errors.append("rollout.max_staleness must be >= 0.")
        if rollout.max_staleness > 0 and rollout.backend == "hf":
            errors.append(
                "rollout.max_staleness > 0 overlaps generation with training, which the hf backend "
                "cannot do (it generates with the model being trained). Use a vllm or sglang backend."
            )
        if rollout.temperature <= 0:
            errors.append("rollout.temperature must be > 0 (distillation samples from the student).")
        if rollout.url and rollout.backend not in ("vllm_server", "sglang_server"):
            errors.append("rollout.url applies to the vllm_server and sglang_server backends only.")
        if rollout.push not in ROLLOUT_PUSH_MODES:
            errors.append(f"rollout.push must be one of {ROLLOUT_PUSH_MODES}, got {rollout.push!r}.")
        elif rollout.push == "native":
            if self.lora.rank <= 0:
                errors.append("rollout.push native sends a LoRA adapter: set lora.rank > 0.")
            elif rollout.backend != "vllm":
                errors.append(
                    f"rollout.push native is supported with rollout.backend 'vllm' only, got {rollout.backend!r}."
                )
            elif self.lora.dora:
                errors.append("rollout.push native does not support lora.dora (use rollout.push fold).")
        errors.extend(_lora_errors(self))
        from palingenesis.opd.sglang_rollout import config_errors as sglang_errors

        errors += sglang_errors(rollout, "rollout")
        if rollout.temperature != 1.0:
            warnings.append(
                f"rollout.temperature={rollout.temperature}: rollouts visit the states of a temperature-scaled "
                "student. full_rkl / topk_kl / rs_kd still score the student's own distribution there; sampled_rkl "
                "and xtok weight by importance ratios against the scaled sampler (ratios far from 1 get clipped)."
            )
        sampling = self.train.eval_sampling
        if sampling and (
            set(sampling) - {"temperature", "top_p", "top_k", "presence_penalty"}
            or sampling.get("temperature", 1.0) <= 0
            or sampling.get("presence_penalty", 0.0) < 0
            or not 0 < sampling.get("top_p", 1.0) <= 1
            or sampling.get("top_k", 0) < 0
        ):
            errors.append(
                "train.eval_sampling must be {temperature > 0, top_p in (0, 1], top_k >= 0, presence_penalty >= 0}, "
                f"got {sampling!r}."
            )
        if not 0.0 <= loss.beta <= 1.0:
            errors.append(f"loss.beta must be in [0, 1], got {loss.beta}.")
        if loss.xtok_spread not in ("chunk", "proportional"):
            errors.append(f"loss.xtok_spread must be 'chunk' or 'proportional', got {loss.xtok_spread!r}.")
        if not 0 < loss.is_low <= 1.0 <= loss.is_high:
            errors.append("loss.is_low must be in (0, 1] and loss.is_high >= 1.")
        if self.train.optimizer not in ("adamw", "muon", "adamw8bit", "paged_adamw8bit"):
            errors.append(
                f"train.optimizer must be adamw, muon, adamw8bit or paged_adamw8bit, got {self.train.optimizer!r}."
            )
        if loss.top_k < 1:
            errors.append(f"loss.top_k must be >= 1, got {loss.top_k}.")
        if loss.rs_rounds < 1:
            errors.append(f"loss.rs_rounds must be >= 1, got {loss.rs_rounds}.")
        if loss.rs_temperature <= 0:
            errors.append(f"loss.rs_temperature must be > 0, got {loss.rs_temperature}.")
        if loss.token_weighting not in TOKEN_WEIGHTINGS:
            errors.append(f"loss.token_weighting must be one of {TOKEN_WEIGHTINGS}, got {loss.token_weighting!r}.")
        if loss.sure_alpha < 0:
            errors.append(f"loss.sure_alpha must be >= 0, got {loss.sure_alpha}.")
        if not 0 < loss.entropy_keep <= 1:
            errors.append(f"loss.entropy_keep must be in (0, 1], got {loss.entropy_keep}.")
        if self.train.lr_scheduler not in ("cosine", "constant"):
            errors.append(f"train.lr_scheduler must be 'cosine' or 'constant', got {self.train.lr_scheduler!r}.")

        errors.extend(self.eval_tasks.errors())
        extra_teacher_gpus: list[dict] = []
        if self.eval_tasks.is_async and self.eval_tasks.devices:
            from palingenesis.eval.placement import device_gpus

            extra_teacher_gpus = device_gpus(
                [(f"teacher {n}", t.device) for n, t in self.teachers.items() if t.backend == "hf" and t.device],
                what="holds a distillation teacher",
            )
        errors.extend(
            self.eval_tasks.trainer_errors(
                save_steps=self.train.save_steps,
                eval_every=self.train.eval_every,
                trainer="distill",
                extra_gpus=extra_teacher_gpus,
            )
        )


def _failed_turn_errors(where: str, source, branch_weight: float) -> list[str]:
    import re

    errors = []
    for pattern in source.error_patterns:
        try:
            re.compile(pattern)
        except (re.error, TypeError) as e:
            errors.append(f"{where}.error_patterns: {pattern!r} is not a regular expression ({e}).")
    if source.error_weight < 0 or source.first_error_weight < 0 or source.error_branches < 0:
        errors.append(f"{where}: error_weight, first_error_weight and error_branches must be >= 0.")
    uses = source.error_weight != 1 or source.first_error_weight != 1 or source.error_branches > 0
    if uses and not (source.error_patterns or source.error_field or source.error_invalid_calls):
        errors.append(
            f"{where}: error_weight / first_error_weight / error_branches need a failure signal: error_patterns, "
            "error_field or error_invalid_calls."
        )
    if source.error_branches > 0 and branch_weight == 0:
        errors.append(f"{where}.error_branches needs loss.trace_branch_weight > 0 (they are regenerated).")
    if source.success_field and source.first_error_weight == 1:
        errors.append(f"{where}.success_field only selects where first_error_weight applies: set it too.")
    return errors


VIEW_KEYS = {"name", "template", "role", "field", "weight", "tools", "tools_field"}
VIEW_TOOLS = ("keep", "drop")


def privileged_errors(source, where: str) -> list[str]:
    """The privileged-context options of a source: privileged_field / _template / _role, or privileged_views, and
    privileged_template_field."""
    import math

    from palingenesis.privileged import privileged_template_error

    errors = []
    if source.privileged_views and (
        source.privileged_field
        or source.privileged_template != "{content}\n\n{privileged}"
        or source.privileged_role != "user"
    ):
        errors.append(
            f"{where}: privileged_views replaces privileged_field / privileged_template / privileged_role; "
            "give each view its own field, template and role."
        )
    if not isinstance(source.privileged_views, list):
        return errors + [f"{where}.privileged_views must be a list of views, got {source.privileged_views!r}."]
    names = []
    for i, view in enumerate(source.privileged_views):
        if not isinstance(view, dict) or set(view) - VIEW_KEYS:
            errors.append(
                f"{where}.privileged_views[{i}] must be a mapping with keys {sorted(VIEW_KEYS)}, got {view!r}."
            )
            continue
        name = view.get("name")
        if not isinstance(name, str) or not name or not name.replace("_", "").replace("-", "").isalnum():
            errors.append(f"{where}.privileged_views[{i}].name must be a short identifier (metrics), got {name!r}.")
        names.append(name)
        if not isinstance(view.get("field", ""), str):
            errors.append(f"{where}.privileged_views[{i}].field must be a row field name, got {view.get('field')!r}.")
        weight = view.get("weight", 1.0)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
            errors.append(f"{where}.privileged_views[{i}].weight must be a number > 0, got {weight!r}.")
    if len(set(map(str, names))) != len(names):
        errors.append(f"{where}.privileged_views: view names must be unique, got {names}.")
    views = source.privileged_view_list()
    if (views or source.privileged_template_field) and source.format != "messages":
        errors.append(f"{where}: privileged context applies to format 'messages' only.")
    if source.privileged_template_field and not views:
        errors.append(
            f"{where}.privileged_template_field gives rows their own template: it needs privileged_field or "
            "privileged_views (which rows get privileged context, with what text)."
        )
    for i, view in enumerate(views):
        listed = bool(source.privileged_views)
        if view["role"] not in ("user", "system"):
            label = f"{where}.privileged_views[{i}].role" if listed else f"{where}.privileged_role"
            errors.append(f"{label} must be 'user' or 'system', got {view['role']!r}.")
        at = f"{where}.privileged_views[{i}]"
        if view["tools"] not in VIEW_TOOLS:
            errors.append(f"{at}.tools must be one of {VIEW_TOOLS}, got {view['tools']!r}.")
        if not isinstance(view["tools_field"], str):
            errors.append(f"{at}.tools_field must be a row field name, got {view['tools_field']!r}.")
        if view["tools"] == "drop" and view["tools_field"]:
            errors.append(
                f"{at}: tools drop and tools_field contradict each other (tools_field gives the teacher its own list; "
                "an empty list there drops them for that row)."
            )
        changes_tools = view["tools"] == "drop" or bool(view["tools_field"])
        if listed and not view["template"]:
            if not changes_tools:
                errors.append(
                    f"{at} changes nothing the teacher sees: give it a template, tools: drop or a tools_field."
                )
            if view["field"]:
                errors.append(f"{at}.field {view['field']!r} needs a template to place it ({{privileged}}).")
            continue
        problem = privileged_template_error(view["template"], with_field=bool(view["field"]))
        if problem:
            label = f"{at}.template" if listed else f"{where}.privileged_template"
            errors.append(f"{label} {problem}.")
    return errors


class OPDConfigError(PalingenesisError):
    """Raised when the OPD config has hard incompatibilities that prevent safe training."""


def _lora_errors(config: OPDConfig) -> list[str]:
    import re

    c = config.lora
    errors: list[str] = []
    if isinstance(c.rank, bool) or not isinstance(c.rank, int) or c.rank < 0:
        return [f"lora.rank must be an integer >= 0 (0 = full-weight distillation), got {c.rank!r}."]
    if c.rank == 0:
        defaults = OPDLoRAConfig()
        changed = [
            f
            for f in ("alpha", "rslora", "dora", "lr_ratio", "targets", "exclude", "init_adapter")
            if getattr(c, f) != getattr(defaults, f)
        ]
        if changed:
            errors.append(
                f"lora.{', lora.'.join(changed)} set without lora.rank: adapters are off (set lora.rank, e.g. 16)."
            )
        return errors
    if not c.alpha > 0:
        errors.append(f"lora.alpha must be > 0, got {c.alpha!r}.")
    if not c.lr_ratio > 0:
        errors.append(f"lora.lr_ratio must be > 0 (1 = plain LoRA), got {c.lr_ratio!r}.")
    for option in ("targets", "exclude"):
        for pattern in getattr(c, option):
            try:
                re.compile(str(pattern))
            except re.error as error:
                errors.append(f"lora.{option}: {pattern!r} is not a regular expression ({error}).")
    if config.train.optimizer == "muon":
        errors.append(
            "lora with train.optimizer muon is not supported: Muon orthogonalises full weight matrices, which is "
            "not defined for low-rank factors. Use adamw."
        )
    if config.cmr.enabled:
        errors.append("lora with cmr is not supported: the correction is defined on the full weight matrices.")
    return errors


_TEMPLATE_FIELDS_REQUIRED = {"question", "options"}
_TEMPLATE_FIELDS_ALLOWED = _TEMPLATE_FIELDS_REQUIRED | {"topic", "merged_letters"}


def _check_template(name: str, template: str) -> list[str]:
    """Validate a prompt template's placeholders (str.format would KeyError at train time)."""
    import string as _string

    try:
        fields = {f for _, f, _, _ in _string.Formatter().parse(template) if f}
    except ValueError as e:
        return [f"{name} is not a valid format string: {e}"]
    errors = []
    if unknown := fields - _TEMPLATE_FIELDS_ALLOWED:
        errors.append(
            f"{name} has unknown placeholders {sorted(unknown)}; "
            f"allowed: {sorted(_TEMPLATE_FIELDS_ALLOWED)}. Escape literal braces as '{{{{'."
        )
    if missing := _TEMPLATE_FIELDS_REQUIRED - fields:
        errors.append(f"{name} is missing required placeholders {sorted(missing)}.")
    return errors

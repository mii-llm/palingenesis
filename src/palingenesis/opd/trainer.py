"""On-policy distillation trainer.

Per step:
  1. the orchestrator's batch arrives: prompts drawn from the sources, sampled by
     the student with (at most max_staleness versions old) current weights, each
     completion aligned with and scored by its source's teacher (orchestrator.py)
  2. the student scores its own completions (the only forward with gradient) and
     each teacher group's loss is accumulated (losses.py): full_rkl, topk_kl,
     sampled_rkl or xtok, normalized by the batch's completion tokens
  3. clipped AdamW step on fp32 master weights (bf16 autocast), then the new
     weights are published to the rollout engine

Launch:
    pgs distill --config configs/distill_math.yaml
    python -m palingenesis.opd.trainer --config configs/distill_math.yaml
"""

import contextlib
import copy
import dataclasses
import functools
import json
import logging
import math
import os
import random
import shlex
import shutil
import sys
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor
from transformers import AutoTokenizer

from palingenesis import runlog, runstats
from palingenesis.accelerator import check_visible_devices, device_scope
from palingenesis.hooks import PolicyPlugins
from palingenesis.kernels import apply_liger_kernel, model_type_of
from palingenesis.logging import Tracker
from palingenesis.logits import final_hidden_states, output_head, verify_output_head
from palingenesis.lora import BASE, attach_frozen_adapter, inspect_peft_adapter
from palingenesis.memory import trim_host_memory
from palingenesis.moe import RouterBalancer, checkpoint_contexts
from palingenesis.opd import fused_rkl, losses
from palingenesis.opd.align import ByteChunkAligner, SharedVocabAligner
from palingenesis.opd.config import OPDConfig, OPDConfigError, TeacherConfig, rollout_max_num_seqs
from palingenesis.opd.formatting import encode_prompt
from palingenesis.opd.fused_rkl import fused_full_rkl
from palingenesis.opd.orchestrator import Batch, Orchestrator, Pipeline, PublishedWeights, Request, Sample, TeacherRoute
from palingenesis.opd.packing import Packing, gather_index, packed_states, support_for
from palingenesis.opd.rollout import (
    HFRollout,
    Sampling,
    VLLMColocateRollout,
    VLLMServer,
    VLLMServerRollout,
    engine_capabilities,
)
from palingenesis.opd.sglang_rollout import (
    SGLangRollout,
    SGLangServer,
    SGLangServerRollout,
    engine_options,
    server_option_errors,
)
from palingenesis.opd.sources import PromptSource, build_source
from palingenesis.opd.teachers import (
    HFTeacher,
    VLLMTeacher,
    completion_positions,
    end_of_turn_id,
    load_causal_lm,
    right_pad,
    vllm_lora_rank,
)
from palingenesis.opd.token_bridge import TokenBridge, TokenBridgeError, check_compatible
from palingenesis.optim import clip_or_measure_grad_norm_, lr_scale_at
from palingenesis.rollouts import DROPPED_METRIC, RolloutSink, completion_record, flush_on_signal, pick
from palingenesis.seco import use_chunk_attention
from palingenesis.terminal import duration, job_fact

logger = logging.getLogger(__name__)

TRAINER_STATE_FILE = "trainer_state.pt"  # written last: its presence marks a complete checkpoint

MIN_COMPLETION = 64  # tokens of room a prompt must leave in rollout.max_model_len to be rolled out
SHARED_VOCAB_LOSSES = ("full_rkl", "topk_kl", "sampled_rkl", "rs_kd")


def student_stop_ids(tok, model: str, extra_tokens: list[str], chat_template_kwargs: dict) -> tuple[int, ...]:
    """Tokens that end a student completion; the chat template's end-of-turn token first."""
    from transformers import GenerationConfig

    ids = [end_of_turn_id(tok, chat_template_kwargs), tok.eos_token_id]
    try:
        eos = GenerationConfig.from_pretrained(model).eos_token_id
        ids += eos if isinstance(eos, list) else [eos]
    except OSError:
        pass
    for name in extra_tokens:
        token = tok.convert_tokens_to_ids(name)
        if token is None or token == tok.unk_token_id:
            raise OPDConfigError(f"model.stop_tokens: {name!r} is not a token of {model}")
        ids.append(token)
    return tuple(dict.fromkeys(i for i in ids if i is not None))


def shared_vocab_bridge(student_tok, teacher_tok, teacher: TeacherConfig, name: str) -> TokenBridge | None:
    """The pair's TokenBridge, or None when the tokenizers do not share a vocabulary."""
    try:
        bridge = TokenBridge.from_tokenizers(student_tok, teacher_tok, eos_map=teacher.eos_map)
        check_compatible(student_tok, teacher_tok, bridge, probe_texts=tuple(teacher.probe_texts))
        return bridge
    except TokenBridgeError as e:
        if teacher.eos_map or teacher.loss in SHARED_VOCAB_LOSSES:
            raise OPDConfigError(
                f"teachers.{name}: {teacher.loss or 'eos_map'} needs a teacher that shares the student's "
                f"vocabulary, and {teacher.model}'s tokenizer does not ({e}). Use loss xtok (cross-tokenizer)."
            ) from None
        return None


def _freeze_embeddings(model: torch.nn.Module) -> None:
    """Freeze input token embeddings and output LM head (both tied and untied).

    Uses ``is_vocab_param`` plus ``get_input_embeddings`` / ``get_output_embeddings`` when available so
    architecture-specific names are covered. Only freezes parameters; parameters frozen earlier stay frozen.
    """
    from palingenesis.merge import is_vocab_param

    vocab_param_ids: set[int] = set()
    for getter in ("get_input_embeddings", "get_output_embeddings"):
        fn = getattr(model, getter, None)
        mod = fn() if callable(fn) else None
        if mod is not None:
            for p in mod.parameters():
                vocab_param_ids.add(id(p))

    frozen_count = trainable_count = matched = 0
    seen: set[int] = set()
    for name, param in model.named_parameters():
        freeze = id(param) in vocab_param_ids or is_vocab_param(name)
        if freeze:
            param.requires_grad = False
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)
        if freeze:
            frozen_count += param.numel()
            matched += 1
        elif param.requires_grad:
            trainable_count += param.numel()
        else:
            frozen_count += param.numel()

    total = frozen_count + trainable_count
    if matched == 0:
        logger.warning("train.freeze_embeddings: no embedding or LM-head parameters found; nothing was frozen.")
        return
    logger.info(
        "Embedding freeze: %s trainable (%.1f%%), %s frozen (%.1f%%, %d vocab tensor(s))",
        f"{trainable_count:,}",
        100 * trainable_count / total,
        f"{frozen_count:,}",
        100 * frozen_count / total,
        matched,
    )


class OPDTrainer:
    """The task-agnostic OPD engine; task-specific data lives in the sources.

    Pass a custom source (opd.sources.PromptSource) for tasks the built-ins don't
    cover; its prompts go to the first teacher unless its meta carries "_src" of
    a configured source.
    """

    plugins = PolicyPlugins([], None, "distill")  # replaced in __init__ (a default for partly built trainers)
    adapters = None  # PolicyAdapters when config.lora.rank > 0
    _student_lock = None
    _has_shared_student_teacher = False
    lr_scales: tuple[float, ...] = ()  # per optimizer group, relative to train.learning_rate (see __init__)

    # measurements with a cost (palingenesis.probes): None unless their logging option is on
    update_ratio = None

    def __init__(self, config: OPDConfig, source: PromptSource | None = None):
        for warning in config.validate():
            logger.warning(warning)
        self.config = config
        # Not MPS: rollouts run on the orchestrator's thread, and Metal command
        # buffers are not safe to use from two threads.
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        check_visible_devices()
        self.rng = random.Random(config.train.seed)
        torch.manual_seed(config.train.seed)
        os.makedirs(config.train.output_dir, exist_ok=True)
        chat_kwargs = config.model.chat_template_kwargs

        # Tokenizers and alignment first: pairing errors surface before any weights load.
        self.tok = AutoTokenizer.from_pretrained(config.model.student, trust_remote_code=config.model.trust_remote_code)
        self.stop_ids = student_stop_ids(self.tok, config.model.student, config.model.stop_tokens, chat_kwargs)
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.stop_ids[0]
        self.kinds: dict[str, str] = {}
        aligners, teacher_toks = {}, {}
        for name, teacher in config.teachers.items():
            teacher_toks[name] = AutoTokenizer.from_pretrained(
                teacher.tokenizer or teacher.model, trust_remote_code=teacher.trust_remote_code
            )
            bridge = shared_vocab_bridge(self.tok, teacher_toks[name], teacher, name)
            kind = teacher.loss or ("xtok" if bridge is None else "full_rkl" if teacher.backend == "hf" else "topk_kl")
            if kind == "xtok":
                aligners[name] = ByteChunkAligner(
                    self.tok,
                    teacher_toks[name],
                    self.stop_ids,
                    end_of_turn_id(teacher_toks[name], chat_kwargs),
                    config.loss.mask_whitespace,
                )
                if bridge is not None:
                    logger.warning(
                        "teachers.%s shares the student's vocabulary; xtok works but full_rkl is exact", name
                    )
            else:
                aligners[name] = SharedVocabAligner(bridge, self.stop_ids)
            self.kinds[name] = kind
            logger.info("teacher %s: %s (%s backend), loss %s", name, teacher.model, teacher.backend, kind)
        if any(s.format == "agent_traces" for s in config.sources.values()):
            bad_tok = sorted(name for name, a in aligners.items() if isinstance(a, ByteChunkAligner))
            if bad_tok:
                raise OPDConfigError(
                    f"agent_traces requires teachers sharing the student's vocabulary; teacher(s) {bad_tok} "
                    "use a different tokenizer (xtok is only supported for plain prompt OPD, not agent_traces)."
                )
        self.sampling_mix = {
            name: _sampling_mix(src, config.rollout.temperature)
            for name, src in config.sources.items()
            if src.sampling_mix
        }
        for name, mix in self.sampling_mix.items():
            routed = {config.teacher_of(name)} | set(config.sources[name].topic_teachers)
            off_policy = any(sp != Sampling(1.0) for _, sp in mix)
            bad = sorted(t for t in routed if self.kinds.get(t) in ("sampled_rkl", "xtok"))
            if off_policy and bad:
                raise OPDConfigError(
                    f"sources.{name}.sampling_mix samples away from the student's own distribution, but teacher(s) "
                    f"{bad} use {self.kinds[bad[0]]}, whose importance ratios need the student's own samples."
                )

        # vLLM servers start before the trainer's models: they claim their share of free GPU memory.
        self.servers: list[VLLMServer | SGLangServer] = []
        teachers = self._build_vllm_teachers()
        rollout = config.rollout
        server = None
        if rollout.backend == "vllm_server":
            import importlib.util

            if not rollout.url and importlib.util.find_spec("ray") is None:
                raise OPDConfigError(
                    "rollout.backend vllm_server: vLLM's weight transfer into the server it "
                    "launches needs ray. Install it with: pip install 'palingenesis[vllm-server]'"
                )
            server = self._server(
                config.model.student,
                rollout.url,
                "rollout",
                [
                    "--gpu-memory-utilization",
                    str(rollout.gpu_memory_utilization),
                    "--max-model-len",
                    str(rollout.max_model_len),
                    "--logprobs-mode",
                    "processed_logprobs",
                    "--weight-transfer-config",
                    '{"backend": "ipc"}',
                    *(["--enforce-eager"] if rollout.enforce_eager else []),
                    *(["--enable-prefix-caching"] if rollout.prefix_caching else []),
                    # a launched server cannot retry a limit its memory refuses: explicit settings only
                    *(["--max-num-seqs", str(rollout.max_num_seqs)] if rollout.max_num_seqs > 0 else []),
                ],
            )
        elif rollout.backend == "sglang_server":
            server = self._sglang_server()

        if config.model.use_liger_kernel and config.model.compile:
            logger.info(
                "Liger Kernel not applied: model.compile fuses the same ops (set model.compile: false to use Liger)"
            )
        elif config.model.use_liger_kernel and self.device == "cuda":  # patches classes: before any model loads
            for model_type in sorted(
                {
                    model_type_of(m)
                    for m in [config.model.student] + [t.model for t in config.teachers.values() if t.backend == "hf"]
                }
                - {None}
            ):
                apply_liger_kernel(model_type)
        self.resume_path = resolve_resume(config.train.resume_from, config.train.output_dir)
        # trainer plugins (palingenesis.hooks.PolicyPlugins): e.g. quantisation-aware training
        self.plugins = PolicyPlugins(
            config.plugins.custom,
            config,
            "distill",
            device=torch.device(self.device),
            output_dir=config.train.output_dir,
            total_steps=config.train.steps,
        )
        self.adapters = None
        if config.lora.rank > 0:
            from palingenesis.lora import LoRA as _LoRAPlugin
            from palingenesis.rl.adapters import PolicyAdapters

            if any(isinstance(p, _LoRAPlugin) for p in self.plugins.mgr.plugins):
                raise OPDConfigError(
                    "lora.rank > 0 and a custom LoRA plugin cannot both be active: configure student LoRA in `lora:`."
                )
            self.adapters = PolicyAdapters(config, device=self.device)
            student_path = config.model.student
            student_dtype = torch.bfloat16 if not self.plugins else torch.float32
            logger.info(
                "Loading student %s (%s base + fp32 LoRA rank %d) on %s",
                student_path,
                "bf16" if student_dtype == torch.bfloat16 else "fp32",
                config.lora.rank,
                self.device,
            )
            with runlog.phase(logger, "loading the student"):
                student = load_causal_lm(student_path, student_dtype, trust_remote_code=config.model.trust_remote_code)
            try:
                student = self.adapters.apply(student, resume=self.resume_path)
            except Exception as e:
                raise OPDConfigError(str(e)) from e
            if self.resume_path is None and config.lora.init_adapter:
                self.adapters.plugin.load_adapter(config.lora.init_adapter)
            if student_dtype != torch.bfloat16:
                self.adapters.lower_base_precision(student, torch.bfloat16)
            student = student.to(self.device)
            self.student = self.plugins.transform_model(student)
            self.adapters.start(self.student)
        else:
            student_path = self.resume_path or config.model.student
            logger.info("Loading student %s (fp32 master weights, bf16 autocast) on %s", student_path, self.device)
            with runlog.phase(logger, "loading the student"):
                student = load_causal_lm(
                    student_path, torch.float32, trust_remote_code=config.model.trust_remote_code
                ).to(self.device)
            self.student = self.plugins.transform_model(student)
        if config.train.freeze_embeddings:
            _freeze_embeddings(self.student)
        # MoE students: router balancing and routing statistics. No routing replay: the loss scores the student's
        # current distribution on its own samples, it has no importance ratio against the rollout engine.
        self.router_balancer = RouterBalancer.attach(self.student, config.moe)
        self._moe_micro_batches = 1
        if config.model.tiled_mlp != 0:
            from palingenesis.tiled_mlp import apply_tiled_mlp

            apply_tiled_mlp(self.student, tile_tokens=config.model.tiled_mlp)
        if config.model.gradient_checkpointing:
            # MoE students: the recomputation must route as the forward did (palingenesis.moe.checkpoint_contexts,
            # which needs the non-reentrant checkpoint); others keep transformers' default
            moe_kwargs = {"use_reentrant": False, "context_fn": checkpoint_contexts}
            self.student.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=moe_kwargs if self.router_balancer is not None else None
            )
            if (config.train.freeze_embeddings or self.adapters is not None) and hasattr(
                self.student, "enable_input_require_grads"
            ):
                self.student.enable_input_require_grads()
        self.head = output_head(self.student)
        verify_output_head(self.student, self.head)
        use_chunk_attention(self.student)  # fused attention under autocast (fp32 master weights)
        self._student_lock = threading.RLock()
        self._build_hf_teachers(teachers)
        self._has_shared_student_teacher = any(getattr(t, "shared_with_student", False) for t in teachers.values())
        self._enable_packing(teachers)
        if config.model.compile:
            from palingenesis.kernels import compile_layers

            n_compiled = compile_layers(self.student, dynamic=True)
            logger.info("Compiled %d student transformer layers (dynamic=True)", n_compiled)

        if rollout.backend == "hf":
            engine = HFRollout(self.student, self.stop_ids, self.pad_id, rollout.micro_seqs)
        elif rollout.backend == "vllm":
            vllm_kwargs = None
            if self.adapters is not None and rollout.push == "native":
                vllm_kwargs = {
                    "enable_lora": True,
                    "max_loras": 2,
                    "max_lora_rank": vllm_lora_rank(config.lora.rank),
                }
            with runlog.phase(logger, "starting the rollout engine (vllm)"):
                engine = VLLMColocateRollout(
                    config.model.student,
                    self.stop_ids,
                    rollout.gpu_memory_utilization,
                    rollout.max_model_len,
                    rollout.enforce_eager,
                    config.train.seed,
                    sleep_mode=rollout.sleep and rollout.max_staleness == 0,
                    prefix_caching=rollout.prefix_caching,
                    max_num_seqs=rollout_max_num_seqs(config),
                    engine_kwargs=vllm_kwargs,
                )
        elif rollout.backend == "sglang":
            try:
                with runlog.phase(logger, "starting the rollout engine (sglang)"):
                    engine = SGLangRollout(
                        config.model.student,
                        self.stop_ids,
                        gpu_memory_utilization=rollout.gpu_memory_utilization,
                        max_model_len=rollout.max_model_len,
                        enforce_eager=rollout.enforce_eager,
                        seed=config.train.seed,
                        sleep_mode=rollout.sleep and rollout.max_staleness == 0,
                        prefix_caching=rollout.prefix_caching,
                        max_num_seqs=rollout.max_num_seqs,
                        engine_kwargs=rollout.sglang_args,
                        bucket_mb=rollout.weight_bucket_mb,
                    )
            except ValueError as e:
                raise OPDConfigError(str(e)) from None
        elif rollout.backend == "sglang_server":
            engine = SGLangServerRollout(
                server,
                self.stop_ids,
                model=config.model.student,
                max_model_len=rollout.max_model_len,
                weight_sync=rollout.weight_sync,
                bucket_mb=rollout.weight_bucket_mb,
                sync_dir=rollout.weight_sync_dir or os.path.join(config.train.output_dir, "rollout_weights"),
            )
        else:
            engine = VLLMServerRollout(server, self.stop_ids)

        self.routes = {
            name: TeacherRoute(
                teacher_toks[name],
                aligners[name],
                teachers[name],
                top_k=config.loss.top_k
                if kind == "topk_kl" or (kind == "xtok" and config.loss.xtok_dense_weight > 0)
                else 0,
                keep_hidden=kind == "full_rkl",
                sample_rounds=config.loss.rs_rounds if kind == "rs_kd" else 0,
                sample_temperature=config.loss.rs_temperature,
            )
            for name, kind in self.kinds.items()
        }
        # full_rkl through the fused kernels where they compute the same thing (fused_rkl.supported)
        self.fused = {
            name
            for name, kind in self.kinds.items()
            if kind == "full_rkl"
            and fused_rkl.supported(self.head, teachers[name].head, aligners[name].bridge.swap)
            and teachers[name].head.weight.device == self.head.weight.device
        }
        self.teacher_to_student = {
            name: torch.tensor(a.teacher_to_student, device=self.device)
            for name, a in aligners.items()
            if isinstance(a, ByteChunkAligner)
        }
        named = None
        sync_fn = None
        if self.adapters is not None:
            if self.plugins.transforms_rollout_weights():
                raise OPDConfigError("lora.rank > 0 cannot be combined with a plugin that transforms rollout weights.")
            named = lambda: self.adapters.engine_parameters(self.student)  # noqa: E731
            if rollout.backend == "vllm" and rollout.push == "native":
                sync_fn = self._sync_native_adapter
        elif self.plugins.transforms_rollout_weights():  # the engine samples from what the student computes with
            from palingenesis.opd.rollout import checkpoint_named_parameters

            def named():
                return checkpoint_named_parameters(
                    self.student, self.plugins.rollout_weights(self.student.named_parameters())
                )

        self.weights = PublishedWeights(self.student, named, sync_fn=sync_fn)
        self.rollout_engine = engine
        # Rollouts overlapping training run on their own CUDA stream (see Pipeline), except
        # with the in-process vLLM engine: next to the trainer's default-stream kernels it
        # hit illegal memory accesses (vLLM 0.26) that CUDA_LAUNCH_BLOCKING=1 made vanish,
        # a race between streams. On the default stream only its host work overlaps.
        overlap = rollout.max_staleness > 0 and rollout.backend.endswith("_server") and self.device == "cuda"
        self.pipeline = self._make_pipeline(engine, overlap)
        if source is None:
            with runlog.phase(logger, "loading the prompts"):
                source = self._make_source()
        self.source = source
        self.skipped_long = 0  # prompts too long for rollout.max_model_len (see _draw)
        self.orchestrator = Orchestrator(self.pipeline, self._draw, rollout.temperature, rollout.max_staleness)
        trainable_pairs = [(n, p) for n, p in self.student.named_parameters() if p.requires_grad]
        trainable = [p for _, p in trainable_pairs]
        if self.adapters is not None:
            groups, scales = self.adapters.param_groups(trainable, [n for n, _ in trainable_pairs])
            opt_groups = (
                [
                    {**g, "lr": config.train.learning_rate * s}
                    if isinstance(g, dict)
                    else {"params": g, "lr": config.train.learning_rate * s}
                    for g, s in zip(groups, scales)
                ]
                if isinstance(groups[0], dict)
                else [{"params": groups, "lr": config.train.learning_rate}]
            )
            if config.train.optimizer == "adamw":
                self.opt = torch.optim.AdamW(
                    opt_groups, lr=config.train.learning_rate, weight_decay=0.0, fused=self.device == "cuda"
                )
            else:
                import bitsandbytes as bnb

                cls = bnb.optim.PagedAdamW8bit if config.train.optimizer == "paged_adamw8bit" else bnb.optim.AdamW8bit
                self.opt = cls(opt_groups, lr=config.train.learning_rate, weight_decay=0.0)
        elif config.train.optimizer == "adamw":
            self.opt = torch.optim.AdamW(
                trainable, lr=config.train.learning_rate, weight_decay=0.0, fused=self.device == "cuda"
            )
        elif config.train.optimizer == "muon":  # Muon on hidden matrices, AdamW on the rest (palingenesis.muon)
            from palingenesis.muon import build_muon

            self.opt = build_muon(self.student, config.train.learning_rate, 0.0, **config.train.muon_options())
        else:  # 8-bit moments (bitsandbytes)
            import bitsandbytes as bnb

            cls = bnb.optim.PagedAdamW8bit if config.train.optimizer == "paged_adamw8bit" else bnb.optim.AdamW8bit
            self.opt = cls(trainable, lr=config.train.learning_rate, weight_decay=0.0)
        self.plugins.param_groups(self.student, self.opt)
        # Each group's rate relative to train.learning_rate (plugin groups: latent weights, scales, LoRA+ B):
        # the schedule multiplies it, as pgs train's LambdaLR does. Kept here, not in the groups: a resume
        # restores the groups' saved rates, which are already scheduled.
        base = config.train.learning_rate
        self.lr_scales = tuple(g["lr"] / base if base else 1.0 for g in self.opt.param_groups)
        self.cmr = None
        if config.cmr.enabled:  # common-mode rejection: hold the twins' common decision margin (palingenesis.cmr)
            from palingenesis.cmr import CommonModeRejection

            self.cmr = CommonModeRejection(
                config.cmr,
                self.student,
                self.tok,
                [p for p in self.student.parameters() if p.requires_grad],
                self.device,
            )
        if config.logging.update_ratio_every > 0:
            from palingenesis.probes import UpdateRatio

            text = getattr(self.student.config, "text_config", None) or self.student.config
            layers = getattr(text, "num_hidden_layers", 0)
            self.update_ratio = UpdateRatio(config.logging.update_ratio_every, layers=layers)
        self.start_step, wandb_id = 0, None
        if self.resume_path:
            wandb_id = self._load_state(self.resume_path)
            self.plugins.load_state(self.resume_path)
        # metrics: wandb, trackio, logging.trackers; the run id is saved with each checkpoint
        self.tracker = Tracker.for_run(config.logging, dataclasses.asdict(config), config.train.output_dir, wandb_id)
        # eval_tasks: `pgs eval` tasks on the rollout engine (inline), or in an evaluator of their own (async)
        self.async_eval = self._make_async_eval()
        self.task_eval = self._make_task_eval() if self.async_eval is None else None
        self.dumps = None  # logging.dump_trajectories: the completions' writer (palingenesis.rollouts)
        if config.logging.dump_trajectories:
            self.dumps = RolloutSink(
                Path(config.train.output_dir) / "rollouts",
                "opd",
                functools.partial(_dump_record, self.tok, config.logging.dump_content),
            )

    def _packing(self) -> Packing | None:
        """train.packing varlen / tree and its budgets (None: padded)."""
        train = self.config.train
        if train.packing == "padded":
            return None
        return Packing(train.packing, train.packing_tokens, train.packing_gather_tokens)

    def _enable_packing(self, teachers: dict) -> None:
        """train.packing varlen / tree: the student and the hf teachers checked and routed for packed rows, before
        anything is generated (a model that cannot run them exactly is a configuration error)."""
        from palingenesis.tree_packing import PackingError

        packing = self._packing()
        if packing is None:
            return
        try:
            self.packing_support = support_for(self.student, self.device)
        except PackingError as error:
            raise OPDConfigError(f"train.packing {packing.mode}: the student: {error}") from error
        # Route each distinct teacher base model at most once (shared bases & student-sharing reuse support).
        seen_support = {id(self.student): self.packing_support}
        for name, teacher in teachers.items():
            if not isinstance(teacher, HFTeacher):
                logger.info(
                    "train.packing %s: teacher %s scores on its vLLM server as before (one request per completion)",
                    packing.mode,
                    name,
                )
                continue
            mid = id(teacher.model)
            try:
                if mid in seen_support:
                    teacher.enable_packing(packing, support=seen_support[mid])
                else:
                    teacher.enable_packing(packing)
                    seen_support[mid] = teacher.packing_support
            except PackingError as error:
                raise OPDConfigError(f"train.packing {packing.mode}: teachers.{name}: {error}") from error

    def _make_pipeline(self, engine, overlap: bool):
        """The rollout pipeline (a subclass for other data shapes, e.g. agent traces)."""
        return Pipeline(
            self.tok,
            engine,
            self.routes,
            self.weights,
            self.config.model.chat_template_kwargs,
            self.config.train.score_micro_seqs,
            torch.cuda.Stream() if overlap else None,
        )

    def _make_source(self):
        return build_source(self.config, self.rng)

    def _server(self, model: str, url: str, role: str, args: list[str]) -> VLLMServer:
        server = VLLMServer(
            model, url=url, args=tuple(args), log_path=os.path.join(self.config.train.output_dir, f"vllm_{role}.log")
        )
        self.servers.append(server)
        return server

    def _sglang_server(self) -> SGLangServer:
        """rollout.backend sglang_server: the student's SGLang server, at rollout.url or launched on this GPU."""
        rollout = self.config.rollout
        options: dict = {}
        if not rollout.url:
            try:
                options = engine_options(
                    self.config.model.student,
                    gpu_memory_utilization=rollout.gpu_memory_utilization,
                    max_model_len=rollout.max_model_len,
                    enforce_eager=rollout.enforce_eager,
                    seed=self.config.train.seed,
                    prefix_caching=rollout.prefix_caching,
                    max_num_seqs=rollout.max_num_seqs,
                    extra=rollout.sglang_args,
                )
            except ValueError as e:
                raise OPDConfigError(str(e)) from None
            problems = server_option_errors(options)
            if problems:
                raise OPDConfigError(problems[0])
            if torch.cuda.is_available():
                options.setdefault("base_gpu_id", torch.cuda.current_device())
        server = SGLangServer(
            self.config.model.student,
            url=rollout.url,
            options=options,
            log_path=os.path.join(self.config.train.output_dir, "sglang_rollout.log"),
        )
        self.servers.append(server)
        return server

    def _sync_native_adapter(self, engine, version: int) -> None:
        """Push the student's PEFT adapter to a native-LoRA vLLM engine (rollout.push: native)."""
        root = Path(self.config.train.output_dir) / "_rollout_adapter"
        dest = root / f"v{version}"
        self.adapters.plugin.save_adapter(dest, self.adapters.ctx)
        engine.load_adapter("student", str(dest), version)
        engine.default_adapter = "student"
        engine.version = version
        keep = max(2, self.config.rollout.max_staleness + 2)
        stale = root / f"v{version - keep}"
        if stale.exists():
            shutil.rmtree(stale, ignore_errors=True)

    def _build_hf_teachers(self, teachers: dict) -> None:
        """Instantiate all `backend: hf` teachers, sharing one loaded base model per distinct base.

        When the student uses LoRA (`lora.rank > 0`, uncompiled) and a teacher targets the same base on the
        student's device without offload, its frozen adapter attaches directly onto `self.student` (zero extra
        base weight copies). Other teachers sharing `(model, device, offload, trust_remote_code)` share one
        frozen bf16 base model with their adapters attached under distinct roles.
        """
        config = self.config
        hf_items = [(name, t) for name, t in config.teachers.items() if t.backend == "hf"]
        if not hf_items:
            return

        # 1. Zero-copy sharing directly on the student's frozen bf16 LoRA base.
        remaining: list[tuple[str, TeacherConfig]] = []
        for name, teacher in hf_items:
            dev = teacher.device or self.device
            can_share_student = (
                self.adapters is not None
                and teacher.model == config.model.student
                and dev == self.device
                and not teacher.offload
                and not config.model.compile
            )
            if can_share_student:
                if teacher.adapter:
                    role = f"__teacher_{name}"
                    try:
                        attach_frozen_adapter(self.student, role, teacher.adapter, dtype=torch.bfloat16)
                    except ValueError as e:
                        raise OPDConfigError(f"teachers.{name}.adapter: {e}") from e
                    logger.info(
                        "teacher %s: attached frozen adapter %s onto student base (zero extra base VRAM)",
                        name,
                        teacher.adapter,
                    )
                else:
                    role = BASE
                    logger.info("teacher %s: sharing student's unadapted frozen base (zero extra base VRAM)", name)
                teachers[name] = HFTeacher.from_shared_base(
                    self.student,
                    self.head,
                    self.device,
                    adapter=role,
                    offload=False,
                    seed=config.train.seed,
                    shared_with_student=True,
                    model_lock=self._student_lock,
                )
            else:
                remaining.append((name, teacher))

        # 2. Group remaining HF teachers by shared base (model, device, offload, trust_remote_code).
        groups: dict[tuple, list[tuple[str, TeacherConfig]]] = defaultdict(list)
        for name, teacher in remaining:
            key = (teacher.model, teacher.device or self.device, bool(teacher.offload), bool(teacher.trust_remote_code))
            groups[key].append((name, teacher))

        for (model_id, dev, offload, trust), members in groups.items():
            has_adapters = any(t.adapter for _, t in members)
            if len(members) == 1 and not has_adapters:
                name, teacher = members[0]
                with runlog.phase(logger, f"loading teacher {name}"):
                    teachers[name] = HFTeacher(
                        model_id,
                        dev,
                        offload,
                        seed=config.train.seed,
                        trust_remote_code=trust,
                    )
                use_chunk_attention(teachers[name].model)
                continue

            names_str = ", ".join(n for n, _ in members)
            with runlog.phase(logger, f"loading shared teacher base ({names_str})"):
                logger.info("Loading shared teacher base %s (bf16, frozen) on %s for [%s]", model_id, dev, names_str)
                base_model = (
                    load_causal_lm(model_id, torch.bfloat16, trust_remote_code=trust)
                    .to(dev)
                    .eval()
                    .requires_grad_(False)
                )
                head = output_head(base_model)
                with device_scope(dev):
                    verify_output_head(base_model, head)
                for name, teacher in members:
                    if teacher.adapter:
                        try:
                            attach_frozen_adapter(
                                base_model, f"__teacher_{name}", teacher.adapter, dtype=torch.bfloat16
                            )
                        except ValueError as e:
                            raise OPDConfigError(f"teachers.{name}.adapter: {e}") from e
                use_chunk_attention(base_model)
                if offload:
                    head = copy.deepcopy(head)
                    base_model.to("cpu")
            for name, teacher in members:
                teachers[name] = HFTeacher.from_shared_base(
                    base_model,
                    head,
                    dev,
                    adapter=f"__teacher_{name}" if teacher.adapter else BASE,
                    offload=offload,
                    seed=config.train.seed,
                )

    def _vllm_teacher(self, name: str, teacher: TeacherConfig) -> VLLMTeacher:
        """Build a single unadapted `backend: vllm` teacher (connecting to `teacher.url` or launching a server)."""
        config = self.config
        if teacher.url:
            server = self._server(teacher.model, teacher.url.rstrip("/"), f"teacher_{name}", [])
            return VLLMTeacher(server, model=teacher.model)
        top_k = max(config.loss.top_k, 1)
        args = [
            "--gpu-memory-utilization",
            str(teacher.gpu_memory_utilization),
            "--max-model-len",
            str(config.rollout.max_model_len + 512),
            "--max-logprobs",
            str(top_k + 1),
            "--enforce-eager",
            *(["--trust-remote-code"] if teacher.trust_remote_code else []),
            *map(str, teacher.vllm_args),
        ]
        server = self._server(teacher.model, "", f"teacher_{name}", args)
        return VLLMTeacher(server, model=teacher.model)

    def _build_vllm_teachers(self) -> dict[str, VLLMTeacher]:
        """Build `backend: vllm` teachers, sharing one multi-LoRA vLLM server per base/URL group."""
        config = self.config
        vllm_items = [(name, t) for name, t in config.teachers.items() if t.backend == "vllm"]
        if not vllm_items:
            return {}

        top_k = max(config.loss.top_k, 1)
        out: dict[str, VLLMTeacher] = {}

        # Group external servers by URL; launched servers by (model, vllm_args, trust_remote_code).
        url_groups: dict[str, list[tuple[str, TeacherConfig]]] = defaultdict(list)
        launch_groups: dict[tuple, list[tuple[str, TeacherConfig]]] = defaultdict(list)
        for name, teacher in vllm_items:
            if teacher.url:
                url_groups[teacher.url.rstrip("/")].append((name, teacher))
            else:
                key = (teacher.model, tuple(map(str, teacher.vllm_args)), bool(teacher.trust_remote_code))
                launch_groups[key].append((name, teacher))

        for url, members in url_groups.items():
            if len(members) == 1 and not members[0][1].adapter:
                name, teacher = members[0]
                out[name] = self._vllm_teacher(name, teacher)
                continue
            primary_model = members[0][1].model
            server = self._server(primary_model, url, f"teacher_{members[0][0]}", [])
            loaded: set[str] | None = None
            try:
                loaded = server.loaded_models()
            except Exception as e:
                logger.warning("Could not query %s/v1/models (%s); skipping adapter check", url, e)
            for name, teacher in members:
                if not teacher.adapter:
                    out[name] = VLLMTeacher(server, model=teacher.model)
                    continue
                if Path(teacher.adapter).is_dir():
                    try:
                        info = inspect_peft_adapter(teacher.adapter)
                    except ValueError as e:
                        raise OPDConfigError(f"teachers.{name}.adapter: {e}") from e
                    if info.dora:
                        raise OPDConfigError(
                            f"teachers.{name}.adapter: DoRA adapters are not supported by vLLM; use backend: hf."
                        )
                    lora_name = f"teacher_{name}"
                    if loaded is None or lora_name not in loaded:
                        try:
                            server.load_lora_adapter(lora_name, str(info.path))
                        except RuntimeError as e:
                            raise OPDConfigError(
                                f"teachers.{name}.adapter: failed to load {info.path} onto {url} ({e}). "
                                "Start the server with --enable-lora and VLLM_ALLOW_RUNTIME_LORA_UPDATING=True, "
                                "or pre-register it via --lora-modules and pass its registered name."
                            ) from None
                        if loaded is not None:
                            loaded.add(lora_name)
                    out[name] = VLLMTeacher(server, model=lora_name)
                else:
                    if loaded is not None and teacher.adapter not in loaded:
                        raise OPDConfigError(
                            f"teachers.{name}.adapter: {teacher.adapter!r} is not served by {url} "
                            f"(served models: {sorted(loaded)})."
                        )
                    out[name] = VLLMTeacher(server, model=teacher.adapter)

        for (model_id, extra_args, trust), members in launch_groups.items():
            if len(members) == 1 and not members[0][1].adapter:
                name, teacher = members[0]
                out[name] = self._vllm_teacher(name, teacher)
                continue
            gpu_util = max(t.gpu_memory_utilization for _, t in members)
            args: list[str] = [
                "--gpu-memory-utilization",
                str(gpu_util),
                "--max-model-len",
                str(config.rollout.max_model_len + 512),
                "--max-logprobs",
                str(top_k + 1),
                "--enforce-eager",
                *(["--trust-remote-code"] if trust else []),
            ]
            flag_set = {a.split("=", 1)[0] for a in extra_args}
            adapter_specs: dict[str, str] = {}  # lora_name -> resolved path
            path_to_name: dict[str, str] = {}
            teacher_target: dict[str, str] = {}
            max_rank = 0
            for name, teacher in members:
                if not teacher.adapter:
                    teacher_target[name] = model_id
                    continue
                try:
                    info = inspect_peft_adapter(teacher.adapter)
                except ValueError as e:
                    raise OPDConfigError(f"teachers.{name}.adapter: {e}") from e
                if info.dora:
                    raise OPDConfigError(
                        f"teachers.{name}.adapter: DoRA adapters are not supported by vLLM; use backend: hf."
                    )
                if any(t in ("lm_head", "embed_tokens", "wte") for t in info.target_modules):
                    raise OPDConfigError(
                        f"teachers.{name}.adapter: vLLM does not support prompt_logprobs with lm_head/embedding LoRA."
                    )
                max_rank = max(max_rank, info.max_rank)
                resolved = str(info.path)
                if resolved not in path_to_name:
                    lora_name = f"teacher_{name}"
                    path_to_name[resolved] = lora_name
                    adapter_specs[lora_name] = resolved
                teacher_target[name] = path_to_name[resolved]

            if adapter_specs:
                if "--enable-lora" not in flag_set:
                    args.append("--enable-lora")
                if "--max-lora-rank" not in flag_set:
                    try:
                        rank_bucket = vllm_lora_rank(max_rank)
                    except ValueError as e:
                        raise OPDConfigError(f"vLLM teacher LoRA: {e}") from None
                    args += ["--max-lora-rank", str(rank_bucket)]
                n_adapters = len(adapter_specs)
                max_loras = min(n_adapters, 8)
                if "--max-loras" not in flag_set:
                    args += ["--max-loras", str(max_loras)]
                if n_adapters > max_loras and "--max-cpu-loras" not in flag_set:
                    args += ["--max-cpu-loras", str(n_adapters)]
                if "--lora-dtype" not in flag_set:
                    args += ["--lora-dtype", "bfloat16"]
                args.append("--lora-modules")
                args += [f"{lname}={lpath}" for lname, lpath in adapter_specs.items()]
                if len(members) > 1:
                    logger.info(
                        "Sharing one multi-LoRA vLLM server (%s, max_lora_rank=%d) for teachers [%s]",
                        model_id,
                        vllm_lora_rank(max_rank),
                        ", ".join(n for n, _ in members),
                    )
            args += list(extra_args)
            role = (
                f"teacher_{members[0][0]}" if len(members) == 1 else f"teachers_{'_'.join(n for n, _ in members[:3])}"
            )
            server = self._server(model_id, "", role, args)
            for name, _ in members:
                out[name] = VLLMTeacher(server, model=teacher_target[name])

        return out

    # ----------------------------------------------------------------- batches

    def _draw(self) -> list[Request]:
        """The next step's requests: batch_prompts prompts x group_size rollouts each.

        A prompt that leaves fewer than MIN_COMPLETION tokens of rollout.max_model_len is skipped and
        another drawn (one over-long chat in a dataset must not end the run); one that fits but not with
        its whole budget gets the room that is left."""
        from dataclasses import replace as _replace

        from palingenesis.opd.traces import topic_teacher

        requests = []
        while len(requests) < self.config.rollout.batch_prompts * self.config.rollout.group_size:
            messages, max_new_tokens, meta = self.source.sample()
            source = meta.get("_src")
            src_cfg = self.config.sources.get(source) if source in self.config.sources else None
            default_teacher = self.config.teacher_of(source) if src_cfg is not None else next(iter(self.routes))
            if src_cfg is not None and src_cfg.topic_field and src_cfg.topic_teachers:
                teacher = topic_teacher(meta, src_cfg.topic_field, src_cfg.topic_teachers, default_teacher)
            else:
                teacher = default_teacher
            request = self.pipeline.request(messages, max_new_tokens, meta, source, teacher)
            if not self._fit(request):
                continue
            if source in self.sampling_mix:
                mix = self.sampling_mix[source]
                sps = [sp for _, sp in mix]
                ws = [w for w, _ in mix]
                for _ in range(self.config.rollout.group_size):
                    sp = self.rng.choices(sps, weights=ws, k=1)[0]
                    requests.append(_replace(request, sampling=sp))
            else:
                requests += [request] * self.config.rollout.group_size
        return requests

    def _fit(self, request: Request) -> bool:
        """Whether `request` fits rollout.max_model_len (its prompt, and its teacher's, leave MIN_COMPLETION tokens);
        if it does, its budget is cut to the room that is left. Training draws and dev evaluation alike: one over-long
        chat in a dataset must not end the run."""
        limit = self.config.rollout.max_model_len
        longest = max(len(request.prompt_ids), len(request.teacher_prompt_ids))
        if longest + MIN_COMPLETION > limit:
            self.skipped_long += 1
            if self.skipped_long in (1, 10, 100) or self.skipped_long % 1000 == 0:
                logger.warning(
                    "Skipped %d prompt(s) longer than rollout.max_model_len=%d allows (last: %d tokens, source %s)",
                    self.skipped_long,
                    limit,
                    longest,
                    request.source,
                )
            return False
        request.max_new_tokens = min(request.max_new_tokens, limit - longest)
        return True

    def _lr_at(self, step: int) -> float:
        train = self.config.train
        return train.learning_rate * lr_scale_at(
            step,
            train.steps,
            train.lr_scheduler,
            warmup_steps=train.warmup_steps,
            min_lr_ratio=0.0,
            warmup_first_step="one",
        )

    # -------------------------------------------------------------------- loss

    def _score(self, samples: list[Sample], weights: list[float], train: bool) -> dict[str, float]:
        """Student forward over `samples` (one teacher) and that teacher's loss; backward when training.

        `weights` is each sample's per-token loss weight (the normalization)."""
        name = samples[0].teacher
        kind, route, loss = self.kinds[name], self.routes[name], self.config.loss
        device = self.device
        sequences = [s.request.prompt_ids + s.completion[:-1] for s in samples]
        packing = self._packing()
        if packing is None:
            ids, mask = right_pad(sequences, self.pad_id, device)
            positions = completion_positions(
                [len(s.request.prompt_ids) for s in samples], [len(s.completion) for s in samples], ids.shape[1]
            ).to(device)
            row = shared = None
        else:  # one row: the sequences end to end, or their prefix trie (each group's prompt once)
            row = packing.row(sequences)
            positions = gather_index(
                row, [(i, len(s.request.prompt_ids) - 1, len(s.completion)) for i, s in enumerate(samples)], device
            )
            mask = torch.ones(1, row.num_tokens, dtype=torch.long)
            # a shared token counts for every sequence through it in the MoE expert loads, as in the padded rows
            shared = None if row.flat else torch.from_numpy(row.multiplicity())[None]
        targets = torch.tensor([t for s in samples for t in s.completion], device=device)
        token_weights = torch.tensor([w for s, w in zip(samples, weights) for _ in s.completion], device=device)
        behaviour = None
        if all(len(s.behaviour_lp) == len(s.completion) for s in samples):
            behaviour = torch.tensor([x for s in samples for x in s.behaviour_lp], device=device)
        if kind != "xtok":  # one teacher token per student token
            teacher_ids = torch.tensor(
                [t for s in samples for t in s.view.input_ids[s.view.prompt_len :]], device=device
            )
            vocab = losses.SharedVocab(route.aligner.bridge.shared_vocab_size, route.aligner.bridge.swap)
        if kind in ("topk_kl", "sampled_rkl", "rs_kd"):
            token_lp = torch.cat([s.scores.token_lp for s in samples]).to(device)

        balancer = getattr(self, "router_balancer", None) if train else None
        if balancer is not None:
            balancer.begin(mask, grad_accum=self._moe_micro_batches, token_weight=shared)
        with (
            torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")),
            torch.set_grad_enabled(train),
        ):
            # right-padded rows: no mask (padding after a row cannot reach it; flash attention)
            if row is None:
                hidden = final_hidden_states(self.student, ids, None)[positions]
            else:
                hidden = packed_states(self.student, self.packing_support, row, device)[positions]
            token_weights = self._token_weights(token_weights, hidden, behaviour)
            if kind == "full_rkl":
                for s in samples:  # made on the pipeline's CUDA stream: keep until this stream is done
                    if s.scores.hidden.is_cuda:
                        s.scores.hidden.record_stream(torch.cuda.current_stream())
                teacher_hidden = torch.cat([s.scores.hidden for s in samples])
                if name in self.fused:
                    value, stats = fused_full_rkl(
                        hidden, self.head, teacher_hidden, route.teacher.head, teacher_ids, token_weights, vocab.size
                    )
                else:
                    value, stats = losses.full_rkl(
                        hidden,
                        self.head,
                        teacher_ids,
                        token_weights,
                        vocab,
                        lambda a, b: route.teacher.log_probs(teacher_hidden[a:b], vocab.size),
                    )
            elif kind == "topk_kl":
                topk_ids = torch.cat([s.scores.topk_ids for s in samples]).to(device)
                topk_lp = torch.cat([s.scores.topk_lp for s in samples]).to(device)
                topk_valid = topk_lp.isfinite()
                realized_in_topk = ((topk_ids == teacher_ids[:, None]) & topk_valid).any(1, keepdim=True)
                support = torch.cat([topk_ids, teacher_ids[:, None]], 1)
                valid = torch.cat([topk_valid, ~realized_in_topk], 1) & (support < vocab.size)
                value, stats = losses.topk_kl(
                    hidden,
                    self.head,
                    teacher_ids,
                    token_weights,
                    vocab,
                    support.clamp(max=vocab.size - 1),
                    torch.cat([topk_lp, token_lp[:, None]], 1),
                    valid,
                    token_lp,
                    beta=loss.beta,
                )
            elif kind == "rs_kd":
                sample = [
                    torch.cat([getattr(s.scores, f) for s in samples]).to(device)
                    for f in ("sample_ids", "sample_weights", "sample_lp")
                ]
                value, stats = losses.rs_kd(hidden, self.head, teacher_ids, token_weights, vocab, *sample, token_lp)
            elif kind == "sampled_rkl":
                value, stats = losses.sampled_rkl(
                    hidden, self.head, targets, token_weights, token_lp, behaviour, loss.is_low, loss.is_high
                )
            else:
                chunks, dense = self._xtok_targets(samples, name)
                value, stats = losses.xtok(
                    hidden,
                    self.head,
                    targets,
                    token_weights,
                    chunks,
                    behaviour,
                    spread=loss.xtok_spread,
                    is_low=loss.is_low,
                    is_high=loss.is_high,
                    dense=dense,
                    dense_weight=loss.xtok_dense_weight,
                    beta=loss.beta,
                )
        if train:
            if balancer is not None:
                balancer.sync()
            value.backward()
        if balancer is not None:
            balancer.end()
        stats["loss"] = float(value.detach())
        stats["tokens"] = targets.numel()
        return stats

    def _token_weights(self, weights: Tensor, hidden: Tensor, behaviour: Tensor | None) -> Tensor:
        """`weights` times loss.token_weighting's per-token factors (detached).

        sure: 1 + alpha (1 - p), p the student's probability of the sampled token when it
        was sampled (the rollout's log-probs; on-policy, the current student's).
        entropy: 1 for the entropy_keep fraction of tokens with the highest student
        entropy in this micro-batch, 0 for the rest."""
        loss = self.config.loss
        if loss.token_weighting == "sure":
            if behaviour is None:
                raise RuntimeError("token_weighting sure needs the rollout's log-probs of the sampled tokens")
            return weights * (1 + loss.sure_alpha * (1 - behaviour.exp()))
        if loss.token_weighting == "entropy":
            entropy = losses.token_entropy(hidden.detach(), self.head)
            keep = max(1, math.ceil(loss.entropy_keep * entropy.numel()))
            threshold = entropy.topk(keep).values[-1]
            return weights * (entropy >= threshold)
        return weights

    def _xtok_targets(self, samples: list[Sample], name: str):
        """Chunk ids and log-probs, and the one-to-one dense targets, over a micro-batch."""
        device = self.device
        chunk_ids, keep, teacher_chunk_lp, ends = [], [], [], []
        dense_rows, dense_support, dense_lp = [], [], []
        row = offset = 0
        for s in samples:
            ch = s.view.chunks
            chunk_ids += [c + offset if c >= 0 else -1 for c in ch.student]
            keep += ch.keep
            t_index = torch.tensor(ch.teacher, dtype=torch.long)
            on = t_index >= 0
            teacher_chunk_lp.append(torch.zeros(ch.n_chunks).index_add_(0, t_index[on], s.scores.token_lp[on]))
            # a loss slice may end wherever no chunk continues across (chunk ids only increase)
            last = -1
            for i, c in enumerate(ch.student):
                if c >= 0:
                    if last >= 0 and c != last:
                        ends.append(row + i)
                    last = c
            ends.append(row + len(ch.student))
            if s.scores.topk_ids is not None:
                for s_pos, t_pos in ch.one_to_one:  # teacher top-k plus the teacher's actual token
                    actual = s.view.input_ids[s.view.prompt_len + t_pos]
                    dense_rows.append(row + s_pos)
                    dense_support.append(torch.cat([s.scores.topk_ids[t_pos], torch.tensor([actual])]))
                    dense_lp.append(torch.cat([s.scores.topk_lp[t_pos], s.scores.token_lp[t_pos : t_pos + 1]]))
            row += len(ch.student)
            offset += ch.n_chunks
        chunks = losses.ChunkTargets(
            torch.tensor(chunk_ids, device=device),
            torch.cat(teacher_chunk_lp).to(device),
            torch.tensor(keep, dtype=torch.bool, device=device),
            sorted(set(ends)),
        )
        if not dense_rows:
            return chunks, None
        support = torch.stack(dense_support).to(device)
        t2s = self.teacher_to_student[name]
        mapped = torch.where(support < t2s.numel(), t2s[support.clamp(max=t2s.numel() - 1)], -1)
        teacher_lp = torch.stack(dense_lp).to(device)
        valid = (mapped >= 0) & teacher_lp.isfinite()
        # Deduplicate mapped student IDs per row (two teacher tokens may map to the same student ID, or the
        # actual token may duplicate a top-k entry): keep the first occurrence so coarse_kl never double-counts q(s).
        if mapped.shape[1] > 1:
            k_cols = mapped.shape[1]
            eq = mapped.unsqueeze(2) == mapped.unsqueeze(1)  # [N, K, K]
            earlier = torch.tril(torch.ones((k_cols, k_cols), dtype=torch.bool, device=device), diagonal=-1)
            dup = (eq & earlier.unsqueeze(0) & valid.unsqueeze(1)).any(dim=2)
            valid = valid & ~dup
        return chunks, losses.DenseTargets(torch.tensor(dense_rows, device=device), mapped, teacher_lp, valid)

    def _micro_batches(self, samples: list[Sample], name: str) -> list[list[Sample]]:
        """The scoring micro-batches of teacher `name`'s samples: train.score_micro_seqs sequences of similar
        length (padded), or packed rows within the token budget, a prompt's completions together (opd.packing)."""
        group = [s for s in samples if s.teacher == name]
        if not group:
            return []
        micro_seqs = self.config.train.score_micro_seqs
        packing = self._packing()
        if packing is not None:
            parts = packing.micro_batches(
                [s.request.prompt_ids + s.completion[:-1] for s in group],
                [len(s.completion) for s in group],
                micro_seqs,
            )
            return [[group[i] for i in part] for part in parts]
        group.sort(key=lambda s: len(s.completion))
        return [group[start : start + micro_seqs] for start in range(0, len(group), micro_seqs)]

    def _scores(
        self, batch: Batch, train: bool, units: list | None = None, one_by_one: bool = False
    ) -> dict[str, float]:
        """Loss over a whole batch in micro-batches per teacher; per-teacher sums of the stats. units: gets each
        micro-batch's (log-ratio sum, tokens), for the error of their mean. one_by_one: a completion each."""
        samples = batch.samples
        total_tokens = sum(len(s.completion) for s in samples)
        stats: dict[str, float] = defaultdict(float)
        micro_batches = [(name, micro) for name in self.routes for micro in self._micro_batches(samples, name)]
        if one_by_one:
            micro_batches = [(name, [s]) for name, micro in micro_batches for s in micro]
        self._moe_micro_batches = max(1, len(micro_batches))  # the MoE balancing losses are averaged over them
        for name, micro in micro_batches:
            weights = [
                1.0 / (len(s.completion) * len(samples)) if self.config.loss.length_norm else 1.0 / total_tokens
                for s in micro
            ]
            scored = self._score(micro, weights, train)
            for k, v in scored.items():
                stats[f"{k}/{name}"] += v
            if units is not None:
                units.append((scored["k1"], scored["tokens"]))
            stats[f"samples/{name}"] += len(micro)
        return stats

    # ------------------------------------------------------------------- train

    def train(self) -> None:
        for _ in self.train_steps(None):
            pass

    def train_steps(self, step_ctrl=None):
        """Two-phase steppable OPD training generator: update -> pause/yield (before publish) -> publish/eval/save."""
        config = self.config
        stop_at = config.train.stop_at
        end = stop_at if 0 < stop_at < config.train.steps else config.train.steps
        if self.start_step >= end:
            logger.warning("the checkpoint is at step %d, the run stops at %d: nothing to train", self.start_step, end)
        run = self.run_log = self._start_run_log(end)
        self.plugins.on_train_start(self.student, self.start_step)  # before the first rollout uses the student
        if (
            (self.weights.named is not None or self.weights.sync_fn is not None)
            and config.rollout.backend != "hf"
            and self.start_step == 0
        ):
            # the engine started from the checkpoint: it samples from the plugins' or adapter's weights from step 0
            self.weights.sync(self.rollout_engine, force=True)
        self.orchestrator.on_wait = run.waiting
        self.orchestrator.start(end=end)
        failed = True  # until the run ends normally
        dumps = self.dumps
        _step_cls = None
        _step_num = [self.start_step]
        if step_ctrl is not None:
            from palingenesis.sdk.run import Step as _Step
            from palingenesis.sdk.run import sample_model_completions

            _step_cls = _Step
            step_ctrl.evaluate_fn = self.evaluate
            step_ctrl.save_fn = lambda name=None: self.save(name or f"step_{_step_num[0]}", _step_num[0])
            step_ctrl.sample_fn = lambda prompts, **kw: sample_model_completions(
                self.student, self.tok, prompts, device=self.device, is_parallel=False, **kw
            )
        with flush_on_signal(dumps):  # SIGTERM writes the queued dumps before the process ends
            try:
                if config.train.eval_every and self.start_step == 0:
                    run.evaluating()
                    self._log("eval", self.evaluate(), 0)
                if self.start_step == 0:
                    self._eval_tasks(0, end)
                start_time = time.time()
                for step in range(self.start_step, end):
                    t0 = time.perf_counter()
                    run.at = f"waiting for the rollouts of step {step + 1}"
                    batch = self.orchestrator.next(self.weights.version)
                    waited = time.perf_counter() - t0
                    run.at = f"in step {step + 1}"
                    if not batch.samples:
                        logger.warning("step %d: no non-empty completions, skipping", step + 1)
                        self.weights.publish()  # the producer waits for this step's version
                        run.done = step + 1
                        continue
                    lr = self._lr_at(step) * (step_ctrl.lr_scale if step_ctrl is not None else 1.0)
                    for i, group in enumerate(self.opt.param_groups):
                        group["lr"] = lr * self.lr_scales[i] if self.lr_scales else lr
                    t1 = time.perf_counter()
                    _score_guard = (
                        self._student_lock
                        if self._has_shared_student_teacher and self._student_lock is not None
                        else contextlib.nullcontext()
                    )
                    with _score_guard:
                        self.student.train()
                        if (
                            self.cmr is not None
                        ):  # its own forward / backward on the twins; grads cleared before the task's
                            self.cmr.pre_step()
                        every = config.logging.dump_trajectories
                        if (
                            dumps is not None and (step + 1) % every == 0
                        ):  # plain values: the batch's tensors are not kept
                            dumps.submit(step + 1, self._dump_items(batch, step + 1))
                        self.plugins.on_step_start(self.student, step)
                        stats = self._scores(batch, train=True)
                    with self.weights.lock:
                        self.plugins.on_before_optimizer_step(self.student, self.opt)
                        grad_norm = clip_or_measure_grad_norm_(
                            [p for p in self.student.parameters() if p.requires_grad], config.train.max_grad_norm
                        )
                        measure_ratio = self.update_ratio is not None and self.update_ratio.due(step + 1)
                        if measure_ratio:
                            self.update_ratio.before(
                                (n, p) for n, p in self.student.named_parameters() if p.requires_grad
                            )
                        self.opt.step()
                        self.plugins.on_after_optimizer_step(self.student, self.opt, step + 1)
                        moe_stats = {}
                        if self.router_balancer is not None:
                            moe_stats = self.router_balancer.metrics()
                            self.router_balancer.step()
                        cmr_stats = self.cmr.post_step() if self.cmr is not None else {}
                        ratio = self.update_ratio.after() if measure_ratio else {}
                        self.opt.zero_grad(set_to_none=True)
                        if self.device == "cuda":
                            torch.cuda.synchronize()
                    train_time = time.perf_counter() - t1
                    staleness = self.weights.version - batch.version
                    metrics = self._summarize(stats, batch)
                    metrics.update(cmr_stats)
                    metrics.update(moe_stats)
                    metrics.update(ratio)
                    if step_ctrl is not None:
                        # Two-phase OPD step boundary (Section 5.5): pause BEFORE publishing weights so the
                        # background producer does not start the next batch ahead of user save()/evaluate().
                        _step_num[0] = step + 1
                        yield _step_cls(
                            n=step + 1,
                            logged=step % config.logging.log_every == 0 or bool(ratio),
                            metrics={k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
                            skipped=False,
                            lr=float(lr),
                            grad_norm=float(grad_norm),
                        )
                        if step_ctrl.stop_requested:
                            self.orchestrator.stop_event.set()
                            self.weights.notify()
                            self.save(f"step_{step + 1}", step + 1)
                            run.end("stopped", [("resume", resume_hint(config.train.resume_from, run.checkpoint))])
                            failed = False
                            return
                    self.weights.publish()
                    metrics.update(
                        {
                            "lr": lr,
                            "grad_norm": float(grad_norm),
                            "staleness": staleness,
                            "dropped_samples": self.orchestrator.dropped,
                            "time/train": train_time,
                            "time/wait_batch": waited,
                            "time/step": time.perf_counter() - t0,
                            "elapsed": time.time() - start_time,
                            **trim_host_memory(),  # after the step: frees what the batch held, then reads the RSS
                        }
                    )
                    if dumps is not None:
                        metrics[DROPPED_METRIC] = dumps.dropped
                    self._async_results(step + 1, metrics)
                    logged = step % config.logging.log_every == 0 or bool(
                        ratio
                    )  # a measured step is logged, whatever log_every
                    if logged:
                        metrics.update(self.plugins.metrics(self.student, step + 1))
                        if self.adapters is not None:
                            metrics.update(self.adapters.metrics(self.student, step + 1))
                        self._log("step", metrics, step + 1)
                    run.step(step + 1, metrics, _progress, logged=logged)
                    if (
                        config.train.eval_every
                        and (step + 1) % config.train.eval_every == 0
                        and step + 1 < config.train.steps
                    ):
                        run.evaluating()
                        self._log("eval", self.evaluate(), step + 1)
                    self._eval_tasks(step + 1, end)
                    if config.train.save_steps and (step + 1) % config.train.save_steps == 0:
                        self.save(f"step_{step + 1}", step + 1)
                        if self.async_eval is not None:
                            self.async_eval.saved(step + 1, Path(config.train.output_dir) / f"step_{step + 1}")
                if end < config.train.steps:  # a chunk of a longer schedule: evaluate and save the stop step, resumable
                    if config.train.eval_every and end % config.train.eval_every and end > self.start_step:
                        run.evaluating()
                        self._log("eval", self.evaluate(), end)
                    if not (config.train.save_steps and end % config.train.save_steps == 0) and end > self.start_step:
                        self.save(f"step_{end}", end)
                    logger.info(
                        "stop_at %d reached (schedule of %d steps); resume to continue", end, config.train.steps
                    )
                    hint = resume_hint(config.train.resume_from, run.checkpoint)
                    run.end("stopped", [("resume", f"with train.stop_at above {end}, or 0, {hint}")])
                else:
                    if config.train.eval_every:
                        run.evaluating()
                        self._log("eval", self.evaluate(), config.train.steps)
                    self.plugins.on_train_end(self.student)
                    self.save("final")
                    final = str(Path(config.train.output_dir) / "final")
                    run.waiting_for_eval(getattr(self, "async_eval", None), config.eval_tasks.final_timeout_s)
                    self._async_finish(final)
                    run.end("finished", end_rows(config.train.output_dir, final, config.logging.dump_trajectories))
                failed = False
            except GeneratorExit:
                self.orchestrator.stop_event.set()
                self.weights.notify()
                run.end("interrupted", [("resume", resume_hint(config.train.resume_from, run.checkpoint))])
                failed = False
                raise
            except BaseException as error:  # before the teardown, which can take minutes
                run.failed(error)
                raise
            finally:
                if getattr(self, "async_eval", None) is not None:
                    self.async_eval.close(wait=False)
                self.orchestrator.stop()
                engine = getattr(self.pipeline, "engine", None)
                if (
                    engine is not None
                    and engine_capabilities(engine).needs_close
                    and callable(getattr(engine, "close", None))
                ):
                    engine.close()  # SGLang / custom engines that own external processes
                for server in self.servers:
                    server.close()
                if dumps is not None:
                    dumps.close()
                self.tracker.finish(1 if failed else 0)

    def _start_run_log(self, end: int) -> "RunLog":
        """The run's readable lines: what it does, before the first rollouts (palingenesis.runlog)."""
        config = self.config
        t, r = config.train, config.rollout
        saves = "only the final model: a run that is killed starts over (train.save_steps 0)"
        if t.save_steps:
            saves = f"every {t.save_steps} steps ({kept_checkpoints(t.keep_checkpoints)})"
        steps = f"{self.start_step} to {end}" + (f" of a schedule of {t.steps}" if end < t.steps else "")
        rollouts = f"{r.batch_prompts} prompts x {r.group_size} a step, {r.backend}, max_staleness {r.max_staleness}"
        rows = [
            ("started", job_fact()[1]),
            ("student", config.model.student + (f", LoRA rank {config.lora.rank}" if config.lora.rank else "")),
            (
                "teachers",
                ", ".join(
                    f"{name} ({x.model}" + (f" + {x.adapter}" if x.adapter else "") + f", {self.kinds[name]})"
                    for name, x in config.teachers.items()
                ),
            ),
            ("output", str(t.output_dir)),
            ("steps", f"{steps}, learning rate {t.learning_rate:g} ({t.lr_scheduler})"),
            ("rollouts", rollouts),
            (
                "evaluation",
                f"every {t.eval_every} steps and at the end" if t.eval_every else "none (train.eval_every 0)",
            ),
            *([("eval tasks", task_names(config.eval_tasks))] if config.eval_tasks.enabled else []),
            ("checkpoints", saves),
            ("sources", ", ".join(f"{n} ({s.path}{runstats.file_fact(s.path)})" for n, s in config.sources.items())),
            ("sampling", f"temperature {r.temperature:g}, seed {t.seed}"),
            *reproduce_rows(config, t.output_dir, "opd_config.json", self.tracker),
        ]
        runlog.summary(logger, "run", rows)
        limits = {"truncated": (_alarm_limit("length_share"), TRUNCATED)}
        pause = max(t.eval_every, t.save_steps)
        lowest = {f"kl/{name}": (2.0, RISEN) for name in config.teachers}
        return RunLog(logger, self.start_step, end, limits, self.resume_path, pause_every=pause, lowest=lowest)

    def _summarize(self, stats: dict[str, float], batch: Batch) -> dict[str, float]:
        metrics = {k: v for k, v in batch.stats.items()}
        total_tokens = sum(v for k, v in stats.items() if k.startswith("tokens/"))
        metrics["loss"] = sum(v for k, v in stats.items() if k.startswith("loss/"))
        metrics["k1"] = sum(v for k, v in stats.items() if k.startswith("k1/")) / max(total_tokens, 1)
        metrics["completion_len"] = total_tokens / max(len(batch.samples), 1)
        for name in self.routes:
            tokens = stats.get(f"tokens/{name}", 0)
            if tokens:
                metrics[f"kl/{name}"] = stats[f"kl/{name}"] / tokens
                metrics[f"k1/{name}"] = stats[f"k1/{name}"] / tokens
                metrics[f"tokens/{name}"] = tokens
                if f"is_dropped/{name}" in stats:
                    metrics[f"is_dropped/{name}"] = stats[f"is_dropped/{name}"] / tokens
                    metrics[f"abs_log_ratio/{name}"] = stats[f"abs_log_ratio/{name}"] / tokens
                if f"rs_unique/{name}" in stats:
                    metrics[f"rs_unique/{name}"] = stats[f"rs_unique/{name}"] / tokens
                if f"residual/{name}" in stats:
                    metrics[f"residual_mass/{name}"] = stats[f"residual/{name}"] / tokens
                if stats.get(f"dense_tokens/{name}"):
                    metrics[f"dense_kl/{name}"] = stats[f"dense_kl/{name}"] / stats[f"dense_tokens/{name}"]
                    metrics[f"dense_fraction/{name}"] = stats[f"dense_tokens/{name}"] / tokens
        metrics.update(
            self.source.batch_stats(
                [(s.request.meta, self.tok.decode(s.completion, skip_special_tokens=True)) for s in batch.samples]
            )
        )
        return metrics

    # -------------------------------------------------------------------- eval

    def _make_task_eval(self):
        """The eval_tasks: hook (palingenesis.eval.training); None when the section is empty."""
        config = self.config
        if not config.eval_tasks.enabled:
            return None
        from palingenesis.eval.training import TrainingEval

        return TrainingEval(
            config.eval_tasks,
            config.model.student,
            self.tok,
            config.train.output_dir,
            every=config.train.eval_every,
            engine_options={"max_model_len": config.rollout.max_model_len},
            chat_template_kwargs=config.model.chat_template_kwargs,
            stop_tokens=config.model.stop_tokens,
            seed=config.train.seed,
        )

    def _make_async_eval(self):
        """eval_tasks.placement async (palingenesis.eval.async_eval)."""
        config = self.config
        if not config.eval_tasks.is_async:
            return None
        from palingenesis.eval.async_eval import RunInfo, make_async_eval

        info = RunInfo(
            trainer="distill",
            model=config.model.student,
            output_dir=config.train.output_dir,
            every=config.eval_tasks.every or config.train.eval_every,
            total_steps=config.train.steps,
            start_step=self.start_step,
            chat_template_kwargs=config.model.chat_template_kwargs,
            stop_tokens=config.model.stop_tokens,
            seed=config.train.seed,
            max_model_len=config.rollout.max_model_len,
            base_step=True,
            checkpoints={"prefix": "step_", "complete": TRAINER_STATE_FILE},
            weights_bytes=2 * sum(p.numel() for p in self.student.parameters()),
        )
        from palingenesis.eval.placement import device_gpus

        teacher_gpus = device_gpus(
            [(f"teacher {n}", t.device) for n, t in config.teachers.items() if t.backend == "hf" and t.device],
            what="holds a distillation teacher",
        )
        return make_async_eval(config.eval_tasks, info, main=True, device=self.device, extra_gpus=teacher_gpus)

    def _served_weights(self):
        """The student's weights under their checkpoint names, as the rollout engine gets them."""
        from palingenesis.opd.rollout import checkpoint_named_parameters

        with self.weights.lock:
            yield from (
                self.weights.named() if self.weights.named is not None else checkpoint_named_parameters(self.student)
            )

    def _async_results(self, step: int, metrics: dict | None = None) -> None:
        evaluator = getattr(self, "async_eval", None)
        if evaluator is None:
            return
        for evaluated, results in evaluator.poll(step):
            self._log("eval", results, evaluated)
        if metrics is not None:
            metrics.update(evaluator.metrics())

    def _async_finish(self, final: str) -> None:
        evaluator = getattr(self, "async_eval", None)
        if evaluator is None:
            return
        named = self._served_weights() if evaluator.transport == "push" else None
        for evaluated, results in evaluator.finish(self.config.train.steps, final, named):
            self._log("eval", results, evaluated)

    def _eval_tasks(self, step: int, end: int) -> None:
        """Run the eval_tasks: tasks when they are due at `step`, with the newest weights in the rollout engine,
        under the pipeline's lock (no training rollout is generated meanwhile)."""
        evaluator = getattr(self, "async_eval", None)
        if evaluator is not None:
            if step < self.config.train.steps and evaluator.wants_push(step, self.config.train.steps):
                evaluator.push(step, self._served_weights())
            return
        task_eval = getattr(self, "task_eval", None)  # subclasses with their own __init__
        if task_eval is None or not task_eval.due(step, end):
            return
        if getattr(self, "run_log", None) is not None:
            self.run_log.evaluating(task_names(self.config.eval_tasks))
        p = self.pipeline
        self.student.eval()
        try:
            with p._exclusive():
                p.weights.sync(p.engine)
                p.engine.wake()
                try:
                    metrics = task_eval.run(p.engine, step)
                finally:
                    p.engine.sleep()
        finally:
            self.student.train()
        if metrics:
            self._log("eval", metrics, step)

    def evaluate(self) -> dict[str, float]:
        """Held-out metrics of every source, each scored against its own teacher."""
        self.student.eval()
        try:
            return self.source.evaluate(lambda name: _SourceEngine(self, name))
        finally:
            self.student.train()

    def greedy_generate(self, messages_list, max_new_tokens: int, metas=None) -> list[str]:
        return [text for text, _, _ in self.sample_generate(messages_list, max_new_tokens, metas, Sampling(0.0))]

    def sample_generate(self, messages_list, max_new_tokens: int, metas, sampling: Sampling):
        """(decoded text, finish reason, completion tokens) per conversation, sampled with `sampling`."""
        metas = metas or [{}] * len(messages_list)
        prompts = [
            encode_prompt(
                self.tok,
                m,
                {**self.config.model.chat_template_kwargs, **meta.get("chat_template_kwargs", {})},
                meta.get("tools"),
            )
            for m, meta in zip(messages_list, metas)
        ]
        limit = self.config.rollout.max_model_len
        fits = [i for i, ids in enumerate(prompts) if len(ids) + MIN_COMPLETION <= limit]
        if len(fits) < len(prompts):
            logger.warning(
                "Dev generation: %d prompt(s) longer than rollout.max_model_len=%d skipped",
                len(prompts) - len(fits),
                limit,
            )
        rollouts, _ = self.pipeline.generate(
            [prompts[i] for i in fits], [min(max_new_tokens, limit - len(prompts[i])) for i in fits], sampling
        )
        out = [("", "skipped", 0)] * len(prompts)  # one entry per conversation, aligned with the caller's rows
        for i, r in zip(fits, rollouts):
            out[i] = (
                self.tok.decode(r.completion_ids, skip_special_tokens=True),
                r.finish_reason,
                len(r.completion_ids),
            )
        return out

    @torch.no_grad()
    def dev_kl(
        self, messages_list, max_new_tokens: int, source: str | None, teacher: str, metas=None
    ) -> dict[str, float]:
        """Sample the held-out prompts on-policy, score them against `teacher`, no gradient.

        dev_kl is the sampled estimate sum(log p_S - log p_T) per student token, on one
        scale for every loss; dev_kl_full (full_rkl teachers) the exact per-token KL."""
        metas = metas or [{}] * len(messages_list)
        requests = [
            self.pipeline.request(m, max_new_tokens, meta, source, teacher) for m, meta in zip(messages_list, metas)
        ]
        requests = [r for r in requests if self._fit(r)]
        if not requests:
            return {"dev_kl": float("nan"), "dev_len": 0.0}
        with self.pipeline.lock:  # no rollout engine activity (vLLM sleep) while this scores on the GPU
            batch = self.pipeline.run(requests, self.config.rollout.temperature)
            if not batch.samples:
                return {"dev_kl": float("nan"), "dev_len": 0.0}
            units: list[tuple[float, float]] = []
            alone = {"one_by_one": True} if self.config.logging.dev_kl_per_prompt else {}
            stats = self._scores(batch, train=False, units=units, **alone)
        tokens = stats[f"tokens/{teacher}"]
        metrics = {"dev_kl": stats[f"k1/{teacher}"] / tokens, "dev_len": tokens / len(batch.samples)}
        metrics["dev_n"] = float(len(batch.samples))
        # The unit is the micro-batch (logging.dev_kl_per_prompt: the completion): the losses return no sum per
        # completion. They are sorted by length, which makes the error too large rather than too small; from a handful
        # of them it would be a guess
        if len(units) >= (2 if alone else MIN_ERROR_UNITS) and (error := runstats.mean_error(units)[1]) is not None:
            metrics["dev_kl_se"] = error
        if self.kinds[teacher] == "full_rkl":
            metrics["dev_kl_full"] = stats[f"kl/{teacher}"] / tokens
        return metrics

    # ------------------------------------------------------------- bookkeeping

    def _log(self, kind: str, metrics: dict[str, float], step: int) -> None:
        first = ("kl/", "k1/", "loss", "stop_rate", "completion_len", "grad_norm", "lr", "time/step")
        logger.info("%s %d | %s", kind, step, runlog.metric_line(metrics, first if kind == "step" else EVAL_SCORES))
        if kind == "eval" and getattr(self, "run_log", None) is not None:
            self.run_log.evaluated(step, metrics)
        self.tracker.log({(f"eval/{k}" if kind == "eval" else k): v for k, v in metrics.items()}, step)

    def _dump_items(self, batch: Batch, step: int) -> list[dict]:
        """The batch's completions to dump (logging.dump_groups prompts, all their rollouts), as plain
        values: the writer thread decodes and encodes them, and keeps no tensor alive."""
        groups: dict[int, list[Sample]] = {}
        for s in batch.samples:
            groups.setdefault(id(s.request), []).append(s)  # a prompt's group_size rollouts share their request
        items = []
        for group, samples in enumerate(pick(list(groups.values()), self.config.logging.dump_groups, step)):
            for s in samples:
                item = {
                    "ids": list(s.completion),
                    "logprobs": list(s.behaviour_lp),
                    "finish": s.finish,
                    "prompt_tokens": len(s.request.prompt_ids),
                    "prompt": s.request.messages,
                    "meta": s.request.meta,
                    "fields": {"group": group, "source": s.request.source, "teacher": s.teacher, "version": s.version},
                }
                token_lp = s.scores.token_lp if s.scores is not None else None
                if token_lp is not None and len(token_lp) == len(s.behaviour_lp):  # same tokenizer: per-token k1
                    teacher = float(token_lp.mean())
                    item["fields"]["teacher_logprob_mean"] = teacher
                    item["fields"]["k1_mean"] = sum(s.behaviour_lp) / max(len(s.behaviour_lp), 1) - teacher
                items.append(item)
        return items

    def save(self, name: str, step: int | None = None) -> None:
        """The student in Hugging Face format; with `step`, also the state to resume from.

        A resumable checkpoint adds the optimizer, the policy version and the random
        states. trainer_state.pt is written last and atomically, so a checkpoint with
        it is complete; `final` is the model export only."""
        from palingenesis.checkpoint import hf_state_dict, save_hf_model

        path = Path(self.config.train.output_dir) / name
        logger.info("Saving checkpoint -> %s", path)
        start = time.monotonic()
        if getattr(self, "run_log", None) is not None:
            self.run_log.at = f"saving {path}"
        with self.weights.lock:  # a rollout engine may be copying the weights (max_staleness > 0)
            if self.adapters is not None:
                save_hf_model(
                    self.student,
                    self.tok,
                    path,
                    self.adapters.export(path)(hf_state_dict(self.student.state_dict())),
                    True,
                )
                if self.plugins and step is not None:
                    self.plugins.save_state(path, main=True)
            elif not self.plugins:
                save_hf_model(self.student, self.tok, path, source_layout=True)
            elif step is None:  # the final export: the plugins' export (e.g. quantised weights and a packed copy)
                export = self.plugins.export(self.student, path)
                save_hf_model(self.student, self.tok, path, export(hf_state_dict(self.student.state_dict())), True)
                export.after_save(path)
            else:  # resume checkpoint: the architecture's tensors (plugin state goes to plugins.pt)
                state = self.plugins.checkpoint_state(hf_state_dict(self.student.state_dict()))
                save_hf_model(self.student, self.tok, path, state, True)
                self.plugins.save_state(path, main=True)
        with open(path / "opd_config.json", "w") as f:
            json.dump(dataclasses.asdict(self.config), f, indent=2)
        if step is not None:
            state = {
                "step": step,
                "optimizer": self.opt.state_dict(),
                "rng": self.rng.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if self.device == "cuda" else None,
                "dropped_samples": self.orchestrator.dropped,
                "wandb_id": self.tracker.run_id,  # the tracker's run id (key kept for older checkpoints)
            }
            torch.save(state, path / (TRAINER_STATE_FILE + ".tmp"))
            os.replace(path / (TRAINER_STATE_FILE + ".tmp"), path / TRAINER_STATE_FILE)
        for old in prunable_checkpoints(self.config.train.output_dir, self.config.train.keep_checkpoints):
            shutil.rmtree(old, ignore_errors=True)
        if getattr(self, "run_log", None) is not None:
            self.run_log.saved(path, time.monotonic() - start, resumable=step is not None)

    def _load_state(self, path: str) -> str | None:
        """Restore the optimizer, the policy version and the random states; the wandb run id.

        The student's weights were loaded from `path` already. Rollout engines hold the
        weights they were built with, older than the policy version restored here, so
        the first rollout syncs them. Prompts continue with the source's random stream
        as it was at the save: the few prompts drawn ahead of training then are skipped,
        none are repeated."""
        # On the CPU: the random states must stay there; load_state_dict moves the optimizer state to the parameters.
        state = torch.load(Path(path) / TRAINER_STATE_FILE, map_location="cpu", weights_only=False)
        self.opt.load_state_dict(state["optimizer"])
        self.rng.setstate(state["rng"])
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] is not None and self.device == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        self.start_step = state["step"]
        self.weights.version = state["step"]
        self.orchestrator.dropped = state["dropped_samples"]
        logger.info("Resumed from %s at step %d", path, self.start_step)
        return state["wandb_id"]


TRUNCATED = "completions reach their token budget before they end: raise max_new_tokens of their source"
RISEN = (
    "the student moves away from this teacher: lower the learning rate, or check that the prompts and the teacher's "
    "context did not change"
)
MIN_ERROR_UNITS = 8  # scoring micro-batches, for dev_kl_se
EVAL_SCORES = ("reward", "dev_kl", "dev_acc")  # what the end of a run compares: first evaluation and last
PROGRESS_S = 30.0  # `progress:` lines are at least this far apart, whatever logging.log_every


class RunLog:
    """The `progress:` and `end:` lines of `pgs distill` and `pgs rl` (palingenesis.runlog), next to the metric lines.
    It only reads what the trainer has computed. `main`: off on the ranks that do not log, which still name their own
    failure. `pause_every`: steps between two evaluations or checkpoints, which the time left averages over. `lowest`:
    see runlog.Alarms. `held_out`: the run's runstats.HeldOut, for the end."""

    def __init__(
        self,
        log,
        start: int,
        total: int,
        limits: dict,
        checkpoint=None,
        main: bool = True,
        pause_every: int = 0,
        lowest: dict | None = None,
        held_out: runstats.HeldOut | None = None,
    ):
        self.log, self.main, self.checkpoint = log, main, checkpoint
        self.first, self.done, self.total = start, start, total
        self.pace = runlog.Pace(total, max(runlog.RECENT, 2 * pause_every))
        self.alarms = runlog.Alarms(log, limits, lowest=lowest, finite=("loss", "grad_norm"))
        self.held_out, self.spent = held_out, runstats.Spent()
        self.course: dict[str, runstats.Ends] = {}  # the training score at both ends of the run
        self.trained = self.sampled = 0.0
        self.at = "before the first step"  # what the trainer is doing, for the line of a failure
        self.evals: list[tuple[int, dict]] = []
        self.figure: runlog.Course | None = None  # the reward, or the distance to the first teacher
        self.figures = ""
        self.rollouts: Callable[[], str] | None = None  # what the batch waited for has done so far
        self.recent: dict[str, deque] = defaultdict(lambda: deque(maxlen=10))
        self._began, self._shown = time.monotonic(), None

    def state(self) -> runlog.State:
        doing = self.at
        if self.rollouts is not None and doing.startswith("waiting for the rollouts"):
            doing += f": {self.rollouts()}"
        return runlog.State(doing, self.done, self.total, self.pace.left(), self.figures)

    def say(self, text: str) -> None:
        if self.main:
            self.log.info(f"progress: {text}")

    def waiting(self, seconds: float, detail: str = "") -> None:
        self.say(f"{self.at}: {duration(seconds)} so far{detail}")

    def evaluating(self, what: str = "the held-out prompts") -> None:
        self.at = f"in evaluation after step {self.done}"
        note = " (it may first wait for the batch of rollouts being generated)" if self.done == self.first else ""
        self.say(f"evaluating on {what} after step {self.done}{note}")

    def waiting_for_eval(self, evaluator, timeout: float) -> None:
        if evaluator is not None and timeout > 0:
            self.at = "waiting for the evaluator after the last step"
            self.say(f"waiting for the evaluator's last results, at most {duration(timeout)}")

    def evaluated(self, step: int, metrics: dict) -> None:
        scores = {k: v for k, v in metrics.items() if k.split("/")[0] in EVAL_SCORES and k.count("/") <= 1}
        if scores:
            self.evals.append((step, scores))

    def saved(self, path, seconds: float, resumable: bool) -> None:
        if resumable:
            self.checkpoint = str(path)
        self.say(f"{'checkpoint to resume from' if resumable else 'model'} written in {duration(seconds)}: {path}")

    def step(self, step: int, metrics: dict, describe, logged: bool) -> None:
        """At the end of every step: its pace and alarms; when its metrics were logged, `describe(metrics, recent)`."""
        self.done = step
        if not self.main:
            return
        self.pace.step(step)
        self.alarms.check(step, {**metrics, **_truncated(metrics)})
        # `reward` covers the groups that train, whose mix shifts: the other one says where the run goes
        rewards = [k for k in ("outcome/reward_all", "reward") if k in metrics]
        name = rewards[0] if rewards else min((k for k in metrics if k.startswith("kl/")), default=None)
        if name is not None:
            self.figure = self.figure or runlog.Course(_spoken(name))
            self.figures = self.figure.add(metrics[name])
        for key in rewards[:1] + [k for k in metrics if k == "outcome/pass@1" or k.startswith("kl/")]:
            self.course.setdefault(key, runstats.Ends()).add(step, metrics[key])
        self.trained += metrics.get("trained_tokens", 0.0)
        self.sampled += metrics.get("rollout_tokens", 0.0)
        for key, what in (("time/wait_batch", "waiting for rollouts"), ("time/train", "training")):
            self.spent.add(what, metrics.get(key, 0.0))
        text = describe(metrics, self._recent)
        now = time.monotonic()
        if logged and (self._shown is None or now - self._shown >= PROGRESS_S or step >= self.total):
            self._shown = now
            self.say(self.pace.describe())
            self.say(text)

    def _recent(self, name: str, value: float) -> str:
        """`0.41 (last 10 steps 0.39)`; it sees every step, logged or not."""
        values = self.recent[name]
        values.append(float(value))
        mean = f" (last {len(values)} steps {sum(values) / len(values):.3g})" if len(values) > 1 else ""
        return f"{value:.3g}{mean}"

    def end(self, state: str, rows: list[tuple[str, str]]) -> None:
        if not self.main:
            return
        steps = f"step {self.done:,} of {self.total:,}"
        out = [(state, f"{runlog.now()}, {steps}, after {duration(time.monotonic() - self._began)}")]
        if self.evals:
            (first, before), (last, after) = self.evals[0], self.evals[-1]
            shown = [f"{k} {before[k]:.3g} -> {v:.3g}" for k, v in after.items() if k in before]
            if last > first and shown:
                out.append(("held-out", f"step {first} -> step {last}: " + ", ".join(shown)))
        if self.held_out is not None:
            out += [(f"held-out {name}", text) for name, text in self.held_out.describe()]
            if command := self.held_out.compare():
                rows = [*rows, ("next", command)]
        out += [(_spoken(name), text) for name, ends in self.course.items() if (text := ends.describe())]
        if self.trained or self.sampled:
            tokens = [f"{n:,.0f} {what}" for n, what in ((self.sampled, "sampled"), (self.trained, "trained on")) if n]
            out.append(("tokens", ", ".join(tokens)))
        if any(self.spent.seconds.values()):
            out.append(
                ("time", self.spent.describe(time.monotonic() - self._began, "evaluation, checkpoints and rest"))
            )
        runlog.summary(self.log, "end", [*out, ("alarms", self.alarms.seen()), *rows])

    def failed(self, error: BaseException) -> None:
        runlog.failed(self.log, error, f"{self.at} ({self.done:,} of {self.total:,} steps done)", self.checkpoint)


def _spoken(metric: str) -> str:
    """`outcome/reward_all` -> `reward`, `kl/teacher` -> `kl to teacher`."""
    return {"outcome/reward_all": "reward", "outcome/pass@1": "pass@1"}.get(metric, metric.replace("/", " to ", 1))


def reproduce_rows(config, output_dir, name: str, tracker) -> list[tuple[str, str]]:
    """The `run:` rows from which the run can be repeated, and where its numbers are."""
    path = Path(output_dir) / name if output_dir else None
    metrics = [("metrics", f"{tracker.file} (every metric of every logged step)")] if tracker.file else []
    return [*runstats.config_facts(config, path), ("versions", runstats.versions_fact()), *metrics]


def _truncated(metrics: dict) -> dict:
    """Distillation logs the share of completions that ended by themselves; RL logs `truncated` itself."""
    return {} if "truncated" in metrics or "stop_rate" not in metrics else {"truncated": 1 - metrics["stop_rate"]}


def _alarm_limit(share: str) -> float:
    from palingenesis.agent_tooling.rollouts import THRESHOLDS

    return THRESHOLDS[share]


def kept_checkpoints(keep: int) -> str:
    return f"the last {keep} kept" if keep > 0 else "all kept"


def short_seconds(seconds: float) -> str:
    return f"{seconds:.1f}s" if seconds < 10 else duration(seconds)


def _progress(metrics: dict, recent) -> str:
    """The distillation step in words: distance to each teacher, completions, where the time went."""
    parts = [f"{k.replace('/', ' to ', 1)} {recent(k, v)}" for k, v in sorted(metrics.items()) if k.startswith("kl/")]
    parts.append(f"{metrics['completion_len']:.0f} tokens a completion")
    if "stop_rate" in metrics:
        parts.append(f"{metrics['stop_rate']:.0%} ended by themselves")
    return ", ".join(parts) + "; " + step_time(metrics)


def step_time(metrics: dict) -> str:
    waited, train = short_seconds(metrics["time/wait_batch"]), short_seconds(metrics["time/train"])
    return f"step took {short_seconds(metrics['time/step'])}: {waited} waiting for rollouts, {train} training"


def resume_hint(resume_from: str | None, checkpoint: str | None) -> str:
    if checkpoint is None:
        return "no checkpoint of this run to resume from"
    how = "the same command" if resume_from == "auto" else f"--train.resume_from {shlex.quote(checkpoint)}"
    return f"{how} continues from {checkpoint}"


def task_names(eval_tasks) -> str:
    names = (t if isinstance(t, str) else str(t.get("name", "inline task")) for t in eval_tasks.tasks)
    return ", ".join(names)


def end_rows(output_dir: str, model: str | None, dumped: bool) -> list[tuple[str, str]]:
    """Where the results are and what reads them."""
    rows = [("model", model)] if model else []
    if dumped:
        rows.append(("next", f"pgs rollouts --dir {shlex.quote(str(output_dir))}"))
    if model:
        rows.append(("next", f"pgs eval --model {shlex.quote(model)} --suite core"))
    return rows


def checkpoint_steps(output_dir: str, complete: bool = True) -> list[str]:
    """The step_* checkpoint dirs in `output_dir`, oldest first; with `complete`, only resumable ones."""
    if not os.path.isdir(output_dir):
        return []
    found = []
    for d in os.listdir(output_dir):
        path = os.path.join(output_dir, d)
        if d.startswith("step_") and d[5:].isdigit() and os.path.isdir(path):
            if not complete or os.path.exists(os.path.join(path, TRAINER_STATE_FILE)):
                found.append((int(d[5:]), path))
    return [path for _, path in sorted(found)]


def prunable_checkpoints(output_dir: str, keep: int) -> list[str]:
    """The step_* dirs to delete so the newest `keep` complete checkpoints remain.

    Only complete checkpoints count toward `keep`: an interrupted save (no trainer_state.pt)
    never pushes the last complete one out. Incomplete dirs older than the oldest kept one
    go with it; a newer incomplete one stays until a later complete save passes it (its
    weights are written, the user may still want them)."""
    complete = checkpoint_steps(output_dir)
    if keep <= 0 or len(complete) < keep:
        return []
    from palingenesis.eval.handoff import held

    oldest_kept = int(os.path.basename(complete[-keep])[5:])
    return [
        p
        for p in checkpoint_steps(output_dir, complete=False)
        if int(os.path.basename(p)[5:]) < oldest_kept and not held(p, output_dir)  # an evaluator still reads it
    ]


def resolve_resume(resume_from: str | None, output_dir: str) -> str | None:
    """The checkpoint to resume from: None to start fresh.

    "auto" picks the newest complete step_* checkpoint in output_dir, and starts
    fresh when there is none (so one command both starts and resumes a run)."""
    if not resume_from:
        return None
    if resume_from == "auto":
        found = checkpoint_steps(output_dir)
        if not found:
            logger.info("resume_from: auto: no checkpoint in %s, starting fresh", output_dir)
            return None
        logger.info("resuming from %s (train.resume_from: auto, the default; set it to null to start fresh)", found[-1])
        return found[-1]
    if not os.path.exists(os.path.join(resume_from, TRAINER_STATE_FILE)):
        raise OPDConfigError(
            f"train.resume_from: {resume_from} is not a complete OPD checkpoint "
            f"(no {TRAINER_STATE_FILE}; `final` holds the model only)"
        )
    return resume_from


def _sampling_mix(source, temperature: float) -> list[tuple[float, Sampling]]:
    """sources.<name>.sampling_mix as (weight, Sampling) pairs."""
    return [
        (
            float(e.get("weight", 1.0)),
            Sampling(
                float(e.get("temperature", temperature)),
                float(e.get("top_p", 1.0)),
                int(e.get("top_k", 0)),
                float(e.get("presence_penalty", 0.0)),
            ),
        )
        for e in source.sampling_mix
    ]


class _SourceEngine:
    """The engine services a source's evaluate() uses, bound to that source's teacher."""

    def __init__(self, trainer: OPDTrainer, source: str):
        self.trainer = trainer
        self.source = source
        config = trainer.config
        self.teacher = config.teacher_of(source) if source in config.sources else next(iter(trainer.routes))

    def greedy_generate(self, messages_list, max_new_tokens: int, metas=None) -> list[str]:
        return self.trainer.greedy_generate(messages_list, max_new_tokens, metas)

    def dev_kl(self, messages_list, max_new_tokens: int, metas=None) -> dict[str, float]:
        return self.trainer.dev_kl(messages_list, max_new_tokens, self.source, self.teacher, metas)

    def deploy_generate(self, messages_list, max_new_tokens: int, metas=None):
        """Dev answers at train.eval_sampling (the deployment sampling), or None when it is not set."""
        sampling = self.trainer.config.train.eval_sampling
        if not sampling:
            return None
        sp = Sampling(
            float(sampling.get("temperature", 1.0)),
            float(sampling.get("top_p", 1.0)),
            int(sampling.get("top_k", 0)),
            float(sampling.get("presence_penalty", 0.0)),
        )
        return self.trainer.sample_generate(messages_list, max_new_tokens, metas, sp)


def main():
    from palingenesis.logging import setup_logging

    setup_logging(rank=0)
    config, trainer = OPDConfig.from_cli(), None
    runlog.launched(logger, f"pgs distill {shlex.join(sys.argv[1:])}")
    try:
        with runlog.status(lambda: trainer_state(trainer)):
            if any(source.format == "agent_traces" for source in config.sources.values()):
                from palingenesis.opd.trace_trainer import TraceTrainer

                trainer = TraceTrainer(config)
            else:
                trainer = OPDTrainer(config)
            trainer.train()
    except BaseException as error:
        if not getattr(error, "in_log", False):
            runlog.failed(logger, error, "during startup", None)
        raise


def trainer_state(trainer) -> runlog.State:
    """For runlog.status, from before the trainer exists."""
    log = getattr(trainer, "run_log", None)
    return log.state() if log is not None else runlog.State("starting")


def _dump_record(tok, content: bool, item: dict) -> dict:
    """A dumped completion (OPDTrainer._dump_items) as a palingenesis.rollouts record (writer thread)."""
    text = tok.decode(item["ids"], skip_special_tokens=True)  # without dump_content, still judged for loops
    meta = {k: v for k, v in (item.get("meta") or {}).items() if isinstance(v, bool | int | float | str)}
    fields = {**item["fields"], **({"meta": meta} if meta else {})}
    return completion_record(
        text, item["finish"], item["prompt_tokens"], item["logprobs"], item.get("prompt"), content, **fields
    )


if __name__ == "__main__":  # torchrun
    from palingenesis import terminal
    from palingenesis._entry import ending

    sys.argv[1:] = terminal.take_plain_flag(sys.argv[1:])
    with ending("pgs distill", sys.argv[1:]):
        main()

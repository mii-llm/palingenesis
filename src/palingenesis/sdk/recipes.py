"""High-level SDK recipes: `SFT`, `DPO`, `KD`, `RL`, `OPD`, and `Eval`.

Each recipe:
  - accepts a typed Config instance, a YAML path, or a dict;
  - deep-copies the config on entry (never mutating the caller's object);
  - provides `check(data=False) -> Report` that validates config, plugins, and signatures without
    loading model weights or touching a GPU;
  - runs inside `RunScope` by default so notebook/script process state (GC, loggers, env vars, CUDA
    cache) is cleanly restored even on `KeyboardInterrupt`.
"""

from __future__ import annotations

import collections.abc
import contextlib
import copy
import inspect
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from palingenesis.config import Config, ConfigError
from palingenesis.errors import PalingenesisError
from palingenesis.eval.config import EvalConfig, EvalConfigError
from palingenesis.opd.config import OPDConfig, OPDConfigError
from palingenesis.rl.config import RLConfig, RLConfigError
from palingenesis.sdk.result import EvalResult, Report, Result, open_run
from palingenesis.sdk.run import Run
from palingenesis.sdk.scope import RunScope, check_irreversible_conflict


def _coerce_config(config: Any, cls: type, label: str):
    if config is None:
        return cls()
    if isinstance(config, cls):
        return copy.deepcopy(config)
    if isinstance(config, (str, Path)):
        return cls.from_yaml(config)
    if isinstance(config, dict):
        return cls.from_dict(config, where=label)
    raise ConfigError(f"{label}: expected {cls.__name__}, YAML path, dict, or None, got {type(config).__name__}.")


def _apply_overrides(cfg: Any, shortcuts: dict[str, Any], overrides: dict[str, Any] | None, label: str):
    """Apply clean shortcut kwargs and optional `overrides` onto a fresh config copy."""
    for key, val in shortcuts.items():
        if val is not None:
            cfg.set(key, val, where=label)
    if overrides:
        cfg = cfg.replace(overrides)
    return cfg


def _check_in_memory_arg(data: Any, label: str) -> list[str]:
    if data is None:
        return []
    if inspect.isgenerator(data) or isinstance(data, collections.abc.Iterator):
        return [f"{label}= cannot be a one-shot generator/iterator; pass a list or HuggingFace Dataset."]
    if hasattr(data, "__len__") and len(data) == 0:
        return [f"{label}= is empty."]
    if not (isinstance(data, (list, tuple)) or (hasattr(data, "shard") and hasattr(data, "shuffle"))):
        return [f"{label}= must be a list of dicts or a HuggingFace Dataset, got {type(data).__name__}."]
    return []


class _TrainRecipe:
    """Shared base for SFT, DPO, and KD recipes (all backed by `palingenesis.train.train`)."""

    _recipe_name: str = "SFT"

    def __init__(
        self,
        config: Config | str | Path | dict[str, Any] | None = None,
        *,
        model: str | Path | None = None,
        data: Any = None,
        eval_data: Any = None,
        tokenizer: Any = None,
        plugins: Sequence[Any] = (),
        name: str | None = None,
        output_dir: str | Path | None = None,
        lr: float | None = None,
        steps: int | None = None,
        epochs: int | None = None,
        batch_size: int | None = None,
        grad_accum: int | None = None,
        seq_len: int | None = None,
        packing: bool | None = None,
        lora_rank: int | None = None,
        overrides: dict[str, Any] | None = None,
    ):
        cfg: Config = _coerce_config(config, Config, self._recipe_name)
        shortcuts: dict[str, Any] = {
            "model.name_or_path": str(model) if model is not None else None,
            "train.output_dir": str(output_dir) if output_dir is not None else None,
            "train.learning_rate": lr,
            "train.max_steps": steps,
            "train.epochs": epochs,
            "train.per_device_batch_size": batch_size,
            "train.gradient_accumulation_steps": grad_accum,
            "data.max_seq_length": seq_len,
            "data.packing": packing,
        }
        self.config = _apply_overrides(cfg, shortcuts, overrides, self._recipe_name)
        if lora_rank is not None and lora_rank > 0:
            r = int(lora_rank)
            kept = [
                entry
                for entry in list(self.config.plugins.custom)
                if not (
                    (isinstance(entry, str) and "lora" in entry.lower())
                    or (isinstance(entry, dict) and "lora" in str(entry.get("class", "")).lower())
                )
            ]
            self.config.plugins.custom = [
                *kept,
                {"class": "palingenesis.lora:LoRA", "args": {"rank": r, "alpha": r * 2}},
            ]
        self.data = data
        self.eval_data = eval_data
        self.tokenizer = tokenizer
        self.plugins = list(plugins) if plugins else []
        if name:
            self.config.logging.run_name = name
        self._configure_mode()

    def _configure_mode(self) -> None:
        if self.config.dpo.enabled:
            raise ConfigError("SFT received a config with dpo.enabled=True; use pgs.DPO(config) instead.")
        if self.config.distill.enabled:
            raise ConfigError("SFT received a config with distill.enabled=True; use pgs.KD(config) instead.")

    def check(self, *, data: bool = False) -> Report:
        """Validate config, plugins, and (with `data=True`) tokenizer/rows without loading weights or GPU."""
        errors: list[str] = []
        warnings: list[str] = []
        facts: dict[str, Any] = {
            "model": self.config.model.name_or_path,
            "output_dir": self.config.train.output_dir,
            "max_steps": self.config.train.max_steps,
            "epochs": self.config.train.epochs,
        }
        try:
            warnings.extend(self.config.validate())
        except PalingenesisError as exc:
            errors.append(str(exc))

        errors.extend(_check_in_memory_arg(self.data, "data"))
        errors.extend(_check_in_memory_arg(self.eval_data, "eval_data"))
        if self.data is not None:
            facts["data"] = f"<in-memory: {len(self.data):,} rows>" if hasattr(self.data, "__len__") else "<in-memory>"
            if self.config.preprocess.enabled:
                errors.append("data= cannot be combined with preprocess.enabled.")
            if self.config.data.pretokenize:
                errors.append("data= cannot be combined with data.pretokenize.")
            if self.config.data.sources:
                errors.append("data= cannot be combined with data.sources.")
        else:
            facts["data"] = self.config.data.dataset or f"{len(self.config.data.sources)} sources"

        # Validate plugin loading & hook signatures without touching GPU
        if self.config.plugins.custom or self.plugins:
            from palingenesis.hooks import PluginError, load_plugins

            try:
                loaded = load_plugins(self.config.plugins.custom, self.plugins)
                facts["plugins"] = [getattr(p, "name", "") or type(p).__name__ for p in loaded]
            except PluginError as exc:
                errors.append(str(exc))

        if data and not errors:
            if self.data is not None:
                first = self.data[0] if len(self.data) else {}
                if not isinstance(first, dict):
                    errors.append(f"data[0] must be a dict, got {type(first).__name__}.")
                elif self.config.dpo.enabled:
                    for col in (self.config.dpo.chosen_field, self.config.dpo.rejected_field):
                        if col not in first:
                            errors.append(f"data[0] is missing DPO column {col!r}.")
                else:
                    msg_col = self.config.data.messages_field
                    if msg_col not in first and "text" not in first:
                        warnings.append(f"data[0] has neither {msg_col!r} nor 'text' (keys: {sorted(first)}).")
            if self.tokenizer is None:
                try:
                    from transformers import AutoTokenizer

                    AutoTokenizer.from_pretrained(
                        self.config.model.name_or_path,
                        trust_remote_code=self.config.model.trust_remote_code,
                    )
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"tokenizer load failed: {exc}")

        return Report(ok=not errors, recipe=self._recipe_name, errors=errors, warnings=warnings, facts=facts)

    def fit(self, *, scope: bool = True) -> Result:
        """Run training to completion and return a `Result`."""
        from palingenesis.train import train as run_train

        if not self.config.model.use_liger_kernel:
            check_irreversible_conflict(
                "liger_kernel",
                False,
                hint="Liger patches HuggingFace model classes globally.",
            )
        ctx = RunScope() if scope else contextlib.nullcontext()
        with ctx:
            tr = run_train(
                copy.deepcopy(self.config),
                plugins=self.plugins or None,
                data=self.data,
                eval_data=self.eval_data,
                tokenizer=self.tokenizer,
            )
        return Result(
            output_dir=Path(tr.output_dir),
            recipe=self._recipe_name,
            global_step=tr.global_step,
            steps_this_run=tr.steps_this_run,
            total_time_s=tr.total_time_s,
            tokens_total=tr.tokens_total,
            metrics=dict(tr.metrics),
            best_eval_loss=tr.best_eval_loss,
            best_step=tr.best_step,
            config=self.config.to_dict(),
        )

    def start(self, *, scope: bool = True, manual: bool = False) -> Run:
        """Start a steppable `Run` context manager (`with recipe.start() as run: for step in run: ...`).

        With `manual=True`, pauses immediately at step 0 (skipping the train dataloader when no `data=` is
        given) so researchers can drive `run.forward_backward(...)` and `run.optim_step()` from step 0.
        """
        from palingenesis.train import train_steps

        if not self.config.model.use_liger_kernel:
            check_irreversible_conflict(
                "liger_kernel",
                False,
                hint="Liger patches HuggingFace model classes globally.",
            )
        cfg_copy = copy.deepcopy(self.config)
        cfg_dict = cfg_copy.to_dict()

        def _make_gen(ctrl):
            return train_steps(
                cfg_copy,
                plugins=self.plugins or None,
                data=self.data,
                eval_data=self.eval_data,
                tokenizer=self.tokenizer,
                step_control=ctrl,
            )

        def _make_result(tr):
            if tr is None:
                out_dir = Path(cfg_copy.train.output_dir)
                return open_run(out_dir) if out_dir.is_dir() else Result(output_dir=out_dir, recipe=self._recipe_name)
            return Result(
                output_dir=Path(tr.output_dir),
                recipe=self._recipe_name,
                global_step=tr.global_step,
                steps_this_run=tr.steps_this_run,
                total_time_s=tr.total_time_s,
                tokens_total=tr.tokens_total,
                metrics=dict(tr.metrics),
                best_eval_loss=tr.best_eval_loss,
                best_step=tr.best_step,
                config=cfg_dict,
            )

        return Run(
            recipe=self._recipe_name,
            output_dir=Path(cfg_copy.train.output_dir),
            gen_factory=_make_gen,
            result_builder=_make_result,
            use_scope=scope,
            manual=manual,
        )


class SFT(_TrainRecipe):
    """Supervised fine-tuning recipe."""

    _recipe_name = "SFT"


class DPO(_TrainRecipe):
    """Preference optimization (DPO / ProD) recipe."""

    _recipe_name = "DPO"

    def _configure_mode(self) -> None:
        if self.config.distill.enabled:
            raise ConfigError("DPO cannot be combined with distill.enabled=True.")
        self.config.dpo.enabled = True


class KD(_TrainRecipe):
    """Off-policy knowledge distillation recipe."""

    _recipe_name = "KD"

    def _configure_mode(self) -> None:
        if self.config.dpo.enabled:
            raise ConfigError("KD cannot be combined with dpo.enabled=True.")
        self.config.distill.enabled = True


class RL:
    """Reinforcement learning recipe wrapping `RLTrainer`."""

    def __init__(
        self,
        config: RLConfig | str | Path | dict[str, Any] | None = None,
        *,
        model: str | Path | None = None,
        rewards: list | dict | None = None,
        env: Callable | str | None = None,
        data: Any = None,
        eval_data: Any = None,
        name: str | None = None,
        output_dir: str | Path | None = None,
        lr: float | None = None,
        steps: int | None = None,
        loss: str | None = None,
        backend: str | None = None,
        overrides: dict[str, Any] | None = None,
    ):
        cfg: RLConfig = _coerce_config(config, RLConfig, "RL")
        shortcuts: dict[str, Any] = {
            "model.policy": str(model) if model is not None else None,
            "train.output_dir": str(output_dir) if output_dir is not None else None,
            "train.learning_rate": lr,
            "train.steps": steps,
            "loss.type": loss,
            "rollout.backend": backend,
        }
        if isinstance(env, str):
            shortcuts["env.type"] = env
            env = None
        self.config = _apply_overrides(cfg, shortcuts, overrides, "RL")
        self.rewards = rewards
        self.env = env
        self.data = data
        self.eval_data = eval_data
        if name:
            self.config.logging.run_name = name

    def check(self, *, data: bool = False) -> Report:
        """Validate RL config, plugins, and (when `data=True`) reward signatures against row columns."""
        errors: list[str] = []
        warnings: list[str] = []
        cfg = copy.deepcopy(self.config)
        if self.data is not None and not cfg.data.dataset:
            cfg.data.dataset = "<python>"
        facts: dict[str, Any] = {
            "policy": cfg.model.policy,
            "steps": cfg.train.steps,
            "loss": cfg.loss.type,
            "backend": cfg.rollout.backend,
            "output_dir": cfg.train.output_dir,
        }
        try:
            warnings.extend(cfg.validate(python_rewards=bool(self.rewards), python_env=self.env is not None))
        except (RLConfigError, ConfigError) as exc:
            errors.append(str(exc))

        errors.extend(_check_in_memory_arg(self.data, "data"))
        errors.extend(_check_in_memory_arg(self.eval_data, "eval_data"))

        if cfg.plugins.custom:
            from palingenesis.hooks import PluginError, load_plugins

            try:
                loaded = load_plugins(cfg.plugins.custom)
                facts["plugins"] = [getattr(p, "name", "") or type(p).__name__ for p in loaded]
            except PluginError as exc:
                errors.append(str(exc))

        if data and not errors:
            # Check reward parameter names against dataset columns before loading any weights (E7)
            rows = self.data
            if rows is None and cfg.data.dataset and cfg.data.dataset != "<python>":
                try:
                    from palingenesis.rl.data import load_rows

                    rows = load_rows(cfg.data.dataset, cfg.data.split)[:1]
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"failed to read dataset {cfg.data.dataset!r}: {exc}")
            if rows:
                sample_row = rows[0] if isinstance(rows, (list, tuple)) else next(iter(rows))
                if isinstance(sample_row, dict):
                    available = set(sample_row) | {
                        "completion",
                        "reasoning",
                        "prompt",
                        "messages",
                        "finish_reason",
                        "tool_calls",
                        "env",
                        "envs",
                        "sandbox",
                    }
                    try:
                        from palingenesis.rl.rewards import resolve_rewards

                        for reward in resolve_rewards(cfg.rewards, self.rewards):
                            if reward.accepts_all:
                                continue
                            sig = inspect.signature(reward.fn)
                            for pname, param in sig.parameters.items():
                                if (
                                    param.default is inspect.Parameter.empty
                                    and param.kind
                                    in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
                                    and pname not in reward.args
                                    and pname not in available
                                ):
                                    errors.append(
                                        f"reward {reward.name!r} requires parameter {pname!r}, "
                                        f"not found in dataset columns {sorted(sample_row)}."
                                    )
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"reward resolution failed: {exc}")

        return Report(ok=not errors, recipe="RL", errors=errors, warnings=warnings, facts=facts)

    def fit(self, *, scope: bool = True) -> Result:
        """Run RL training to completion and return a `Result`."""
        from palingenesis.rl.trainer import RLTrainer

        ctx = RunScope() if scope else contextlib.nullcontext()
        with ctx:
            trainer = RLTrainer(
                copy.deepcopy(self.config),
                rewards=self.rewards,
                env=self.env,
                dataset=self.data,
                eval_dataset=self.eval_data,
            )
            trainer.train()
        out_dir = Path(self.config.train.output_dir)
        result = open_run(out_dir) if out_dir.is_dir() else Result(output_dir=out_dir, recipe="RL")
        result.recipe = "RL"
        result.config = self.config.to_dict()
        return result

    def start(self, *, scope: bool = True) -> Run:
        """Start a steppable two-phase `Run` over `RLTrainer`."""
        cfg_copy = copy.deepcopy(self.config)
        cfg_dict = cfg_copy.to_dict()
        out_dir = Path(cfg_copy.train.output_dir)

        def _make_gen(ctrl):
            from palingenesis.rl.trainer import RLTrainer

            trainer = RLTrainer(
                cfg_copy,
                rewards=self.rewards,
                env=self.env,
                dataset=self.data,
                eval_dataset=self.eval_data,
            )
            return trainer.train_steps(ctrl)

        def _make_result(_val):
            res = open_run(out_dir) if out_dir.is_dir() else Result(output_dir=out_dir, recipe="RL")
            res.recipe = "RL"
            res.config = cfg_dict
            return res

        return Run(
            recipe="RL",
            output_dir=out_dir,
            gen_factory=_make_gen,
            result_builder=_make_result,
            use_scope=scope,
        )


class OPD:
    """On-policy distillation recipe; automatically selects `TraceTrainer` for `agent_traces` sources (N8)."""

    def __init__(
        self,
        config: OPDConfig | str | Path | dict[str, Any] | None = None,
        *,
        student: str | Path | None = None,
        name: str | None = None,
        output_dir: str | Path | None = None,
        lr: float | None = None,
        steps: int | None = None,
        overrides: dict[str, Any] | None = None,
    ):
        cfg: OPDConfig = _coerce_config(config, OPDConfig, "OPD")
        shortcuts: dict[str, Any] = {
            "model.student": str(student) if student is not None else None,
            "train.output_dir": str(output_dir) if output_dir is not None else None,
            "train.learning_rate": lr,
            "train.steps": steps,
        }
        self.config = _apply_overrides(cfg, shortcuts, overrides, "OPD")
        if name:
            self.config.logging.run_name = name

    @property
    def uses_trace_trainer(self) -> bool:
        return any(source.format == "agent_traces" for source in self.config.sources.values())

    def check(self, *, data: bool = False) -> Report:
        """Validate OPD config and plugins without loading weights or GPU."""
        errors: list[str] = []
        warnings: list[str] = []
        cfg = copy.deepcopy(self.config)
        trainer_kind = "TraceTrainer" if self.uses_trace_trainer else "OPDTrainer"
        facts: dict[str, Any] = {
            "student": cfg.model.student,
            "teachers": sorted(cfg.teachers),
            "sources": sorted(cfg.sources),
            "trainer": trainer_kind,
            "steps": cfg.train.steps,
            "output_dir": cfg.train.output_dir,
        }
        try:
            warnings.extend(cfg.validate())
        except (OPDConfigError, ConfigError) as exc:
            errors.append(str(exc))

        if cfg.plugins.custom:
            from palingenesis.hooks import PluginError, load_plugins

            try:
                loaded = load_plugins(cfg.plugins.custom)
                facts["plugins"] = [getattr(p, "name", "") or type(p).__name__ for p in loaded]
            except PluginError as exc:
                errors.append(str(exc))

        if data and not errors:
            for sname, src in cfg.sources.items():
                if not src.path:
                    continue
                p = Path(src.path).expanduser()
                looks_local = (
                    src.path.startswith(("/", "./", "../", "~"))
                    or "/" not in src.path
                    or p.suffix.lower() in (".jsonl", ".json", ".parquet", ".csv", ".txt")
                )
                if looks_local and not p.exists():
                    errors.append(f"sources.{sname}.path {src.path!r} does not exist.")

        return Report(ok=not errors, recipe="OPD", errors=errors, warnings=warnings, facts=facts)

    def fit(self, *, scope: bool = True) -> Result:
        """Run OPD (or TraceTrainer for `agent_traces`) to completion and return a `Result`."""
        cfg = copy.deepcopy(self.config)
        ctx = RunScope() if scope else contextlib.nullcontext()
        with ctx:
            if self.uses_trace_trainer:
                from palingenesis.opd.trace_trainer import TraceTrainer

                trainer = TraceTrainer(cfg)
            else:
                from palingenesis.opd.trainer import OPDTrainer

                trainer = OPDTrainer(cfg)
            trainer.train()
        out_dir = Path(self.config.train.output_dir)
        result = open_run(out_dir) if out_dir.is_dir() else Result(output_dir=out_dir, recipe="OPD")
        result.recipe = "OPD"
        result.config = self.config.to_dict()
        return result

    def start(self, *, scope: bool = True) -> Run:
        """Start a steppable two-phase `Run` over `OPDTrainer` (or `TraceTrainer`)."""
        cfg_copy = copy.deepcopy(self.config)
        cfg_dict = cfg_copy.to_dict()
        out_dir = Path(cfg_copy.train.output_dir)

        def _make_gen(ctrl):
            if self.uses_trace_trainer:
                from palingenesis.opd.trace_trainer import TraceTrainer

                trainer = TraceTrainer(cfg_copy)
            else:
                from palingenesis.opd.trainer import OPDTrainer

                trainer = OPDTrainer(cfg_copy)
            return trainer.train_steps(ctrl)

        def _make_result(_val):
            res = open_run(out_dir) if out_dir.is_dir() else Result(output_dir=out_dir, recipe="OPD")
            res.recipe = "OPD"
            res.config = cfg_dict
            return res

        return Run(
            recipe="OPD",
            output_dir=out_dir,
            gen_factory=_make_gen,
            result_builder=_make_result,
            use_scope=scope,
        )


class Eval:
    """Checkpoint evaluation recipe wrapping `palingenesis.eval`."""

    def __init__(
        self,
        config: EvalConfig | str | Path | dict[str, Any] | None = None,
        *,
        model: str | Path | None = None,
        tasks: Sequence[str] | str | None = None,
        suite: str | None = None,
        k: int | None = None,
        modes: Sequence[str] | None = None,
        limit: int | None = None,
        output_dir: str | Path | None = None,
        backend: str | None = None,
        overrides: dict[str, Any] | None = None,
    ):
        cfg: EvalConfig = _coerce_config(config, EvalConfig, "Eval")
        if model is not None:
            cfg.model.path = str(model)
        if output_dir is not None:
            cfg.run.output_dir = str(output_dir)
        if k is not None:
            cfg.run.k = int(k)
        if modes is not None:
            cfg.run.modes = list(modes)
        if limit is not None:
            cfg.run.limit = int(limit)
        if backend is not None:
            cfg.engine["backend"] = str(backend)
        if suite or tasks:
            from palingenesis.eval.config import load_suite, load_task

            task_refs = (
                [t.strip() for t in tasks.split(",") if t.strip()] if isinstance(tasks, str) else list(tasks or ())
            )
            cfg.tasks = (load_suite(suite) if suite else []) + [load_task(ref) for ref in task_refs]
        if overrides:
            cfg = cfg.replace(overrides)
        self.config = cfg

    def check(self) -> Report:
        """Validate evaluation config without loading weights or GPU."""
        errors: list[str] = []
        warnings: list[str] = []
        facts: dict[str, Any] = {
            "model": self.config.model.path,
            "tasks": [t.name for t in self.config.tasks],
            "k": self.config.run.k,
            "modes": list(self.config.run.modes),
            "output_dir": self.config.run.output_dir,
        }
        try:
            warnings.extend(self.config.validate())
        except (EvalConfigError, ConfigError) as exc:
            errors.append(str(exc))
        return Report(ok=not errors, recipe="Eval", errors=errors, warnings=warnings, facts=facts)

    def run(self, *, scope: bool = True) -> EvalResult:
        """Run evaluation to completion inside `RunScope` and return a typed `EvalResult`."""
        from palingenesis.eval.cli import run as run_eval

        ctx = RunScope() if scope else contextlib.nullcontext()
        with ctx:
            raw = run_eval(copy.deepcopy(self.config))
        return EvalResult.from_report(raw)

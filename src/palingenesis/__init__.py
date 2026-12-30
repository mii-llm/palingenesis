"""
palingenesis: post-train LLMs from one config.

SFT, Agentic RL, on-policy distillation, DPO/ProD, QAT, and merging.

Public Python API (lazy-loaded so `import palingenesis` never imports `torch` eagerly):
    Recipes:  SFT, DPO, KD, RL, OPD, Eval
    Configs:  Config, RLConfig, OPDConfig, EvalConfig
    Runs:     Report, Result, RunScope, open
    Plugins:  TrainerPlugin, Ramp
    Errors:   PalingenesisError, ConfigError, RLConfigError, OPDConfigError, EvalConfigError, PluginError
"""

from __future__ import annotations

import importlib
import os
from typing import TYPE_CHECKING

# Keep Triton autotuning results on disk (read when a kernel's autotuner is created, so before
# flash-linear-attention or Liger load): otherwise every run re-benchmarks every kernel config
# on its first steps, 370 autotunings and a 180-200 s first RL step on Qwen3.5 (37 s cached).
os.environ.setdefault("TRITON_CACHE_AUTOTUNING", "1")

__version__ = "0.3.8"

# NOTE: Never export functions named `train`, `distill`, `eval`, or `merge` here — those are
# submodule/subpackage names, and importing them would shadow a top-level function of the same name.
_EXPORTS: dict[str, tuple[str, str]] = {
    # Recipes
    "SFT": ("palingenesis.sdk.recipes", "SFT"),
    "DPO": ("palingenesis.sdk.recipes", "DPO"),
    "KD": ("palingenesis.sdk.recipes", "KD"),
    "RL": ("palingenesis.sdk.recipes", "RL"),
    "OPD": ("palingenesis.sdk.recipes", "OPD"),
    "Eval": ("palingenesis.sdk.recipes", "Eval"),
    # Results, runs, jobs & scoping
    "Report": ("palingenesis.sdk.result", "Report"),
    "Result": ("palingenesis.sdk.result", "Result"),
    "EvalResult": ("palingenesis.sdk.result", "EvalResult"),
    "CompareResult": ("palingenesis.sdk.result", "CompareResult"),
    "compare": ("palingenesis.sdk.result", "compare"),
    "Run": ("palingenesis.sdk.run", "Run"),
    "Step": ("palingenesis.sdk.run", "Step"),
    "Job": ("palingenesis.sdk.launch", "Job"),
    "launch": ("palingenesis.sdk.launch", "launch"),
    "attach": ("palingenesis.sdk.launch", "attach"),
    "open": ("palingenesis.sdk.result", "open_run"),
    "RunScope": ("palingenesis.sdk.scope", "RunScope"),
    # Environment catalogue (lazy, torch-free)
    "envs": ("palingenesis.rl", "catalog"),
    # Engine capabilities
    "EngineCapabilities": ("palingenesis.opd.capabilities", "EngineCapabilities"),
    # Configs
    "Config": ("palingenesis.config", "Config"),
    "RLConfig": ("palingenesis.rl.config", "RLConfig"),
    "OPDConfig": ("palingenesis.opd.config", "OPDConfig"),
    "EvalConfig": ("palingenesis.eval.config", "EvalConfig"),
    # Components & testing
    "ComponentError": ("palingenesis.components", "ComponentError"),
    "resolve_component": ("palingenesis.components", "resolve_component"),
    "list_components": ("palingenesis.components", "list_components"),
    "testing": ("palingenesis", "testing"),
    # Plugins
    "TrainerPlugin": ("palingenesis.hooks", "TrainerPlugin"),
    "Ramp": ("palingenesis.hooks", "Ramp"),
    # Errors
    "PalingenesisError": ("palingenesis.errors", "PalingenesisError"),
    "ConfigError": ("palingenesis.config", "ConfigError"),
    "RLConfigError": ("palingenesis.rl.config", "RLConfigError"),
    "OPDConfigError": ("palingenesis.opd.config", "OPDConfigError"),
    "EvalConfigError": ("palingenesis.eval.config", "EvalConfigError"),
    "PluginError": ("palingenesis.hooks", "PluginError"),
}

__all__ = [
    "CompareResult",
    "ComponentError",
    "Config",
    "ConfigError",
    "DPO",
    "EngineCapabilities",
    "Eval",
    "EvalConfig",
    "EvalConfigError",
    "EvalResult",
    "Job",
    "KD",
    "OPD",
    "OPDConfig",
    "OPDConfigError",
    "PalingenesisError",
    "PluginError",
    "RL",
    "RLConfig",
    "RLConfigError",
    "Ramp",
    "Report",
    "Result",
    "Run",
    "RunScope",
    "SFT",
    "Step",
    "TrainerPlugin",
    "__version__",
    "attach",
    "compare",
    "envs",
    "launch",
    "list_components",
    "open",
    "resolve_component",
    "testing",
]

if TYPE_CHECKING:
    from palingenesis import testing
    from palingenesis.components import ComponentError, list_components, resolve_component
    from palingenesis.config import Config, ConfigError
    from palingenesis.errors import PalingenesisError
    from palingenesis.eval.config import EvalConfig, EvalConfigError
    from palingenesis.hooks import PluginError, Ramp, TrainerPlugin
    from palingenesis.opd.capabilities import EngineCapabilities
    from palingenesis.opd.config import OPDConfig, OPDConfigError
    from palingenesis.rl import catalog as envs
    from palingenesis.rl.config import RLConfig, RLConfigError
    from palingenesis.sdk.launch import Job, attach, launch
    from palingenesis.sdk.recipes import DPO, KD, OPD, RL, SFT, Eval
    from palingenesis.sdk.result import CompareResult, EvalResult, Report, Result, compare
    from palingenesis.sdk.result import open_run as open
    from palingenesis.sdk.run import Run, Step
    from palingenesis.sdk.scope import RunScope


def __getattr__(name: str):
    if name == "testing":
        mod = importlib.import_module("palingenesis.testing")
        globals()[name] = mod
        return mod
    if name == "envs":
        mod = importlib.import_module("palingenesis.rl.catalog")
        globals()[name] = mod
        return mod
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'palingenesis' has no attribute {name!r}")
    mod_name, attr = target
    value = getattr(importlib.import_module(mod_name), attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

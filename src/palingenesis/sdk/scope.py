"""RunScope: save and restore process-wide state around an in-process training or eval run.

Designed for Jupyter notebooks and multi-run Python scripts where one process hosts multiple
sequential runs. Restores:
  - Python garbage collector enabled state (N1)
  - Root logger + noisy third-party logger levels (N6)
  - Distributed / CUDA / vLLM environment variables (N6)
  - Python `random` RNG state and (when torch is already loaded) PyTorch matmul/TF32 flags
  - Releases lingering GPU memory on exit / KeyboardInterrupt (N2)
  - Records irreversible process-level patches (Liger, vLLM gated norm, CUDA allocator) and warns
    when a subsequent run asks for a conflicting setting.
"""

from __future__ import annotations

import gc
import logging
import os
import random
import sys
import warnings
from typing import Any

logger = logging.getLogger(__name__)

_MANAGED_LOGGERS = (
    "transformers",
    "datasets",
    "torch.distributed",
    "httpx",
    "httpcore",
    "urllib3",
    "huggingface_hub",
    "filelock",
    "fsspec",
)

_MANAGED_ENV_PREFIXES = ("VLLM_",)
_MANAGED_ENV_KEYS = (
    "RANK",
    "WORLD_SIZE",
    "LOCAL_RANK",
    "MASTER_ADDR",
    "MASTER_PORT",
    "CUDA_VISIBLE_DEVICES",
    "PYTORCH_CUDA_ALLOC_CONF",
)

# Process-wide ledger of irreversible mutations (e.g. Liger monkey-patches, CUDA allocator config)
_IRREVERSIBLE_STATE: dict[str, Any] = {}


def record_irreversible(key: str, value: Any) -> None:
    """Record a process-wide change that cannot be undone (e.g. `liger_patched=True`)."""
    _IRREVERSIBLE_STATE[key] = value


def check_irreversible_conflict(key: str, requested: Any, hint: str = "") -> bool:
    """Warn if a previous run left an irreversible process state conflicting with `requested`."""
    if key in _IRREVERSIBLE_STATE and _IRREVERSIBLE_STATE[key] != requested:
        extra = f" {hint}" if hint else ""
        msg = (
            f"RunScope: previous run in this process set irreversible state {key}={_IRREVERSIBLE_STATE[key]!r}, "
            f"which conflicts with requested {key}={requested!r}.{extra} Restart the kernel for a clean comparison."
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=3)
        logger.warning(msg)
        return True
    return False


class RunScope:
    """Context manager that isolates process-wide side effects of a training/eval run."""

    def __init__(
        self,
        *,
        restore_random: bool = False,
        clear_cuda_on_exit: bool = True,
        notebook_logging: bool = False,
    ):
        self.restore_random = restore_random
        self.clear_cuda_on_exit = clear_cuda_on_exit
        self.notebook_logging = notebook_logging
        self._gc_was_enabled: bool = True
        self._root_level: int = logging.WARNING
        self._root_handlers: list[logging.Handler] = []
        self._logger_levels: dict[str, int] = {}
        self._env_snapshot: dict[str, str | None] = {}
        self._extra_vllm_keys: set[str] = set()
        self._random_state: Any = None
        self._torch_state: dict[str, Any] = {}
        self._pkg_handler: logging.Handler | None = None
        self._pkg_prev_level: int | None = None
        self._pkg_prev_propagate: bool | None = None
        self._entered = False

    def __enter__(self) -> RunScope:
        self._entered = True
        # 1. Garbage collector state
        self._gc_was_enabled = gc.isenabled()

        # 2. Logger state
        root = logging.getLogger()
        self._root_level = root.level
        self._root_handlers = list(root.handlers)
        self._logger_levels = {name: logging.getLogger(name).level for name in _MANAGED_LOGGERS}
        if self.notebook_logging:
            pkg = logging.getLogger("palingenesis")
            self._pkg_prev_level = pkg.level
            self._pkg_prev_propagate = pkg.propagate
            if not pkg.handlers:
                handler = logging.StreamHandler(sys.stdout)
                handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
                pkg.addHandler(handler)
                self._pkg_handler = handler
            pkg.setLevel(logging.INFO)
            pkg.propagate = False

        # 3. Environment variables
        self._env_snapshot = {k: os.environ.get(k) for k in _MANAGED_ENV_KEYS}
        self._extra_vllm_keys = {k for k in os.environ if k.startswith(_MANAGED_ENV_PREFIXES)}
        for k in self._extra_vllm_keys:
            self._env_snapshot[k] = os.environ[k]

        # 4. Random state (optional)
        if self.restore_random:
            self._random_state = random.getstate()

        # 5. PyTorch global flags (only if torch is already imported — never trigger eager torch load!)
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            try:
                self._torch_state["matmul_precision"] = torch_mod.get_float32_matmul_precision()
            except Exception:
                pass
            try:
                self._torch_state["cuda_tf32"] = torch_mod.backends.cuda.matmul.allow_tf32
                self._torch_state["cudnn_tf32"] = torch_mod.backends.cudnn.allow_tf32
            except Exception:
                pass
            if self.restore_random:
                try:
                    self._torch_state["rng_cpu"] = torch_mod.get_rng_state()
                except Exception:
                    pass

        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if not self._entered:
            return
        self._entered = False

        # 1. Restore GC state
        if self._gc_was_enabled and not gc.isenabled():
            gc.enable()
        elif not self._gc_was_enabled and gc.isenabled():
            gc.disable()

        # 2. Restore loggers
        if self._pkg_handler is not None:
            pkg = logging.getLogger("palingenesis")
            pkg.removeHandler(self._pkg_handler)
            self._pkg_handler = None
        if self._pkg_prev_level is not None:
            pkg = logging.getLogger("palingenesis")
            pkg.setLevel(self._pkg_prev_level)
            if self._pkg_prev_propagate is not None:
                pkg.propagate = self._pkg_prev_propagate
        root = logging.getLogger()
        root.setLevel(self._root_level)
        root.handlers[:] = self._root_handlers
        for name, level in self._logger_levels.items():
            logging.getLogger(name).setLevel(level)

        # 3. Restore environment variables
        for k, prev in self._env_snapshot.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
        for k in list(os.environ):
            if k.startswith(_MANAGED_ENV_PREFIXES) and k not in self._env_snapshot:
                os.environ.pop(k, None)

        # 4. Restore random state
        if self.restore_random and self._random_state is not None:
            random.setstate(self._random_state)

        # 5. Restore torch flags & release GPU allocations
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            if "matmul_precision" in self._torch_state:
                try:
                    torch_mod.set_float32_matmul_precision(self._torch_state["matmul_precision"])
                except Exception:
                    pass
            if "cuda_tf32" in self._torch_state:
                try:
                    torch_mod.backends.cuda.matmul.allow_tf32 = self._torch_state["cuda_tf32"]
                    torch_mod.backends.cudnn.allow_tf32 = self._torch_state["cudnn_tf32"]
                except Exception:
                    pass
            if self.restore_random and "rng_cpu" in self._torch_state:
                try:
                    torch_mod.set_rng_state(self._torch_state["rng_cpu"])
                except Exception:
                    pass
            if self.clear_cuda_on_exit:
                gc.collect()
                try:
                    if torch_mod.cuda.is_available() and torch_mod.cuda.is_initialized():
                        torch_mod.cuda.empty_cache()
                except Exception:
                    pass

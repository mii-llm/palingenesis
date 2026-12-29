"""Rollout engine capability descriptors (zero-dependency so SDK imports stay torch-free)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EngineCapabilities:
    """Declared capabilities of a `RolloutEngine` (Section 5.3 / Step 5).

    Replaces ad-hoc `isinstance` / `hasattr` probes in the trainers so third-party engines
    (and every built-in backend) receive the right FSDP weight-push, colocation pause, and
    shutdown lifecycle without silently dropping weights.
    """

    # How FSDP pushes full gathered weights to the engine:
    #   "pause_and_gather": hold pipeline/client paused, gather full params, call update_weights(named, version)
    #   "gather":           gather full params on every rank (remote pool stages on rank 0), call update_weights(named, version)
    #   "noop":             engine generates directly from the trainer's own module (HFRollout)
    fsdp_push: str = "pause_and_gather"
    colocated: bool = True
    supports_sleep: bool = False
    supports_prefix_caching: bool = False
    supports_routing_replay: bool = False
    needs_close: bool = False
    is_remote: bool = False


def engine_capabilities(engine: object) -> EngineCapabilities:
    """Return declared `EngineCapabilities`, or safe defaults for a third-party `RolloutEngine`."""
    caps = getattr(engine, "capabilities", None)
    if isinstance(caps, EngineCapabilities):
        return caps
    # Safe default for custom engines: gather & push real weights under FSDP (never silently pass empty `()`)
    is_remote = hasattr(engine, "make_client")
    return EngineCapabilities(
        fsdp_push="gather" if is_remote else "pause_and_gather",
        colocated=not is_remote,
        needs_close=callable(getattr(engine, "close", None)),
        is_remote=is_remote,
    )

"""The transformers versions the exactness-critical paths are tested with.

SeCO (memory.seco, chunk-wise exact backpropagation) and its tree variant patch transformers' attention, cache and
linear-attention layers from the inside. Their gradients are checked against full backpropagation on the transformers
release palingenesis pins (pyproject: transformers 5.12.x). On other releases the internals they rely on move:
measured on transformers 5.15 to 5.25, SeCO's gradients differ from full backpropagation on Qwen3.5, Qwen3.5-MoE and
GPT-2 without any error. So these paths refuse to run on an untested release instead of training on wrong gradients.

`PGS_ALLOW_UNTESTED_TRANSFORMERS=1` turns the refusal into a warning (for checking a new release: run
tests/test_seco.py and tests/test_seco_tree.py against it first).
"""

from __future__ import annotations

import functools
import logging
import os
import re

logger = logging.getLogger(__name__)

TESTED_TRANSFORMERS = ((5, 12), (5, 13))  # [first, last) as (major, minor): the 5.12.x releases
ALLOW_ENV = "PGS_ALLOW_UNTESTED_TRANSFORMERS"


class UntestedTransformersError(RuntimeError):
    """An exactness-critical path on a transformers release it is not tested with."""


@functools.lru_cache(maxsize=1)
def transformers_version() -> str | None:
    """The installed transformers version (from its metadata: transformers is not imported), or None."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("transformers")
    except PackageNotFoundError:
        return None


def _major_minor(text: str) -> tuple[int, int] | None:
    match = re.match(r"(\d+)\.(\d+)", text)
    return (int(match.group(1)), int(match.group(2))) if match else None


def untested_transformers(installed: str | None = None) -> str | None:
    """The installed version when it is outside TESTED_TRANSFORMERS, else None (also None without transformers)."""
    installed = transformers_version() if installed is None else installed
    if installed is None:
        return None
    parsed = _major_minor(installed)
    first, last = TESTED_TRANSFORMERS
    return None if parsed is not None and first <= parsed < last else installed


def _range() -> str:
    (a, b), (c, d) = TESTED_TRANSFORMERS
    return f">={a}.{b},<{c}.{d}"


def transformers_error(feature: str, installed: str | None = None) -> str:
    """A configuration error for `feature` on an untested transformers ("" when tested, or allowed by ALLOW_ENV)."""
    found = untested_transformers(installed)
    if found is None or os.environ.get(ALLOW_ENV) == "1":
        return ""
    return (
        f"{feature} is tested with transformers {_range()} and transformers {found} is installed: on other releases "
        f"its gradients can be wrong without an error. Install the tested release (pip install "
        f"'transformers{_range()}'), or set {ALLOW_ENV}=1 to run it anyway (check tests/test_seco.py first)."
    )


_warned: set[str] = set()


def require_tested_transformers(feature: str) -> None:
    """Raise UntestedTransformersError for `feature` on an untested transformers; with ALLOW_ENV, warn once."""
    found = untested_transformers()
    if found is None:
        return
    if os.environ.get(ALLOW_ENV) == "1":
        if feature not in _warned:
            _warned.add(feature)
            logger.warning("%s on untested transformers %s (%s=1): check its gradients", feature, found, ALLOW_ENV)
        return
    raise UntestedTransformersError(transformers_error(feature, found))

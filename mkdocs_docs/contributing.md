# Contributing

## Setup

```bash
git clone https://github.com/mii-llm/palingenesis.git && cd palingenesis
uv sync --extra all        # .venv with the locked versions; the dev group (pytest, ruff) is included by default
source .venv/bin/activate
```

The `all` extra leaves out `hybrid` (compiled with `nvcc`), `vllm`, `vllm-server` and `agent-sandbox`: add them with
`--extra` when you work on that code ([Installation](getting-started/install.md#optional-extras)).

## Tests

```bash
pytest tests/                        # the whole suite (about 2,100 test functions; GPU tests skip without a GPU)
pytest tests/ -x                     # stop on the first failure
pytest tests/test_integration.py -v  # one file, verbose
```

CI runs `ruff check .`, then `pytest tests/test_container_contract.py tests/test_config_validation.py` with only
pytest, PyYAML and a CPU torch installed, and a CPU training subset inside the container image
(`.github/workflows/container.yaml`).

## Lint and format

```bash
ruff check .
ruff format <files you changed>
```

The settings are in `pyproject.toml` (`[tool.ruff]`, 120 columns). CI reports `ruff format --check .` without failing
on it.

## Docs

```bash
pip install mkdocs-material
mkdocs serve                # → http://localhost:8000
mkdocs build --strict       # fails on broken links
```

## Pull requests

1. Fork, branch from `main`
2. Write tests for new features (see `tests/` for patterns)
3. Run `ruff check .` and the tests that cover your change before pushing
4. Keep PRs focused — one feature or fix per PR
5. Cite the paper (arXiv id) a technique comes from in a comment next to its code

## Architecture rules

- No circular imports. Dependency flows downward (see [architecture overview](architecture/overview.md)).
- Absolute imports only (`from palingenesis.config import Config`, never `from .config`).
- New config fields go in the typed dataclass in `config.py` with a comment explaining the default.

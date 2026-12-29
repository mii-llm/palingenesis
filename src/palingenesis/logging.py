"""Metrics: wandb, trackio and pluggable backends, rank-aware. Only rank 0 logs."""

import itertools
import json
import logging
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from palingenesis.config import Config

logger = logging.getLogger(__name__)

_RUN_ID_FILE = "tracker_run_id.json"

# The x-axis of every wandb chart, logged as a metric in each row (never as wandb's step=).
WANDB_STEP_METRIC = "train/global_step"


def wandb_define_step_axis(run) -> None:
    """Plot every metric (train, eval/*, health/*) against WANDB_STEP_METRIC.

    Called after every wandb.init, a resumed run included: the definitions belong to the
    process, and they are what keeps a resumed run's redone steps on the right x.
    """
    run.define_metric(WANDB_STEP_METRIC)
    run.define_metric("*", step_metric=WANDB_STEP_METRIC)
    run.define_metric("eval/*", step_metric=WANDB_STEP_METRIC)


def wandb_row(metrics: dict[str, Any], step: int) -> dict[str, Any]:
    """The row to pass to wandb's log() WITHOUT step=: the metrics plus the training step.

    wandb DROPS any row whose explicit step is below the run's history step, so a run that
    resumes from an older checkpoint than its last logged step (a crash after logging step
    100 with the last checkpoint at 80) would lose every redone step. Without step=, wandb
    numbers the rows itself and the charts use WANDB_STEP_METRIC as their x-axis.
    """
    return {**metrics, WANDB_STEP_METRIC: step}


class Tracker:
    """Metrics backends behind one log(): wandb, trackio and any configured in `logging.trackers`.

    Robustness properties (a metrics backend must never kill a training run):
      - init failures degrade to a warning, training continues
      - log() failures are caught and rate-limited-warned per backend
      - the wandb run id is persisted in output_dir; a run that RESUMES from a
        checkpoint (train.resume_from) continues the same wandb run, while a
        FRESH start in the same output_dir rotates to a new run id. Reusing the
        id on a fresh start would reattach to the old run at a higher history
        step, and wandb silently drops all rows with a lower step.
      - wandb.log is called WITHOUT an explicit step: train/global_step is
        embedded in the payload and define_metric pins it as the x-axis for
        all metrics. This keeps charts aligned across restarts and makes
        step-monotonicity data loss impossible.

    Further backends (`logging.trackers: ["module:Class"]` or `"path/to/file.py:Class"`) are classes
    built with keyword arguments, imported only when configured:

        class MyBackend:
            def __init__(self, *, project, name, config, run_id, output_dir, resuming): ...
            def log(self, metrics: dict[str, float], step: int | None) -> None: ...
            def finish(self, exit_code: int) -> None: ...

    `run_id` is stable across a resumed run (persisted with the checkpoints), `resuming` says whether
    this process continues one. Each call is guarded like the built-in backends'.
    """

    def __init__(self, config: Config, is_main: bool):
        """The SFT / DPO / off-policy distillation tracker (pgs train)."""
        self._reset()
        if not is_main:
            return
        self._file = MetricsFile.of(config.logging, config.train.output_dir, _will_resume(config))

        stage = "dpo" if config.dpo.enabled else "sft"
        name = config.logging.run_name or f"{stage}-{config.model.name_or_path.split('/')[-1]}"
        resuming = _will_resume(config)
        log = config.logging
        if log.use_wandb or log.use_trackio or log.trackers:
            self.run_id = _load_or_create_run_id(config.train.output_dir, name, reuse=resuming)
        # trackio continues a run by (project, name): without logging.run_name, the name carries the run id (kept
        # with the checkpoints), so a resume continues its run and a new run of the same model starts its own
        trackio_name = name if log.run_name or not self.run_id else f"{name}-{self.run_id[:8]}"
        self._open(
            project=log.project,
            name=name,
            trackio_name=trackio_name,
            config=_flatten(config),
            output_dir=config.train.output_dir,
            resuming=resuming,
            use_wandb=log.use_wandb,
            use_trackio=log.use_trackio,
            trackers=log.trackers,
        )

    @classmethod
    def for_run(
        cls,
        logging_config,
        config: dict,
        output_dir: str,
        run_id: str | None,
        is_main: bool = True,
    ) -> "Tracker":
        """The tracker of the RL and on-policy distillation trainers. Their `logging` section has
        use_wandb, use_trackio, trackers, project and run_name; `run_id` is the one their resumed
        checkpoint recorded (None: a fresh run, which gets a new one: save it as `tracker.run_id`)."""
        tracker = cls.__new__(cls)
        tracker._reset()
        if not is_main:
            return tracker
        import secrets

        resuming = run_id is not None
        tracker._file = MetricsFile.of(logging_config, output_dir, resuming)
        tracker.run_id = run_id or secrets.token_hex(8)
        log = logging_config
        tracker._open(
            project=log.project,
            name=log.run_name or None,
            config=config,
            output_dir=output_dir,
            resuming=resuming,
            use_wandb=log.use_wandb,
            use_trackio=log.use_trackio,
            trackers=log.trackers,
        )
        return tracker

    def _reset(self) -> None:
        self._file: MetricsFile | None = None
        self._backends: list[list] = []  # [spec, backend, errors]
        self._wandb = None
        self._trackio = None
        self._wandb_errors = 0
        self._trackio_errors = 0
        self.run_id: str | None = None
        # The latest value of every scalar logged (train/loss, eval/loss, ...): train() returns it.
        self.latest: dict[str, float] = {}

    def _open(
        self,
        project: str,
        name: str | None,
        config: dict,
        output_dir: str,
        resuming: bool,
        use_wandb: bool,
        use_trackio: bool,
        trackers: list,
        trackio_name: str | None = None,
    ) -> None:
        if use_wandb:
            try:
                import wandb

                self._wandb = wandb.init(
                    project=project,
                    name=name,
                    id=self.run_id,
                    config=config,
                    resume="allow",
                    dir=output_dir,
                )
                # Use the training step as x-axis for ALL metrics so train/*,
                # eval/* and health/* line up on the same axis across resumes.
                wandb_define_step_axis(self._wandb)
            except Exception as e:
                logger.warning(f"wandb init failed: {e}")
                self._wandb = None

        if use_trackio:
            try:
                import trackio

                # trackio resumes by (project, name): same name + resume="allow"
                # continues the run after a crash/restart.
                self._trackio = trackio.init(
                    project=project,
                    name=trackio_name or name or f"run-{self.run_id}",
                    config=config,
                    resume="allow",
                )
            except Exception as e:
                logger.warning(f"trackio init failed: {e}")
                self._trackio = None

        for spec in trackers or []:
            try:
                from palingenesis.hooks import load_object

                backend = load_object(spec)(
                    project=project,
                    name=name,
                    config=config,
                    run_id=self.run_id,
                    output_dir=output_dir,
                    resuming=resuming,
                )
                self._backends.append([spec, backend, 0])
            except Exception as e:
                logger.warning(f"tracker {spec} init failed: {e}")

    @property
    def file(self) -> str:
        """The run's metrics.jsonl; empty when there is none."""
        return str(self._file.path) if self._file else ""

    def log(self, metrics: dict[str, Any], step: int | None = None):
        if self._file:
            self._file.write(metrics, step)
        self.latest.update({k: float(v) for k, v in metrics.items() if isinstance(v, int | float)})
        plain = metrics
        # Include the step as a metric so wandb's define_metric x-axis works
        if step is not None and WANDB_STEP_METRIC not in metrics:
            metrics = wandb_row(metrics, step)

        if self._wandb:
            try:
                # No step= on purpose: wandb DROPS any row whose explicit step
                # is <= the run's history step (e.g. after a resume or a rerun
                # attached to an old run). The x-axis comes from
                # train/global_step in the payload via define_metric instead.
                self._wandb.log(metrics)
            except Exception as e:
                self._wandb_errors += 1
                if self._wandb_errors <= 3:
                    logger.warning(f"wandb log failed (continuing training): {e}")

        if self._trackio:
            try:
                import trackio

                trackio.log(metrics, step=step)
            except Exception as e:
                self._trackio_errors += 1
                if self._trackio_errors <= 3:
                    logger.warning(f"trackio log failed (continuing training): {e}")

        for entry in self._backends:
            try:
                entry[1].log(plain, step)
            except Exception as e:
                entry[2] += 1
                if entry[2] <= 3:
                    logger.warning(f"tracker {entry[0]} log failed (continuing training): {e}")

    def finish(self, exit_code: int = 0):
        """Close the runs (idempotent). A non-zero exit_code marks the wandb run as failed."""
        if self._wandb:
            try:
                self._wandb.finish(exit_code=exit_code)
            except Exception as e:
                logger.warning(f"wandb finish failed: {e}")
            self._wandb = None
        if self._trackio:
            try:
                import trackio

                trackio.finish()
            except Exception as e:
                logger.warning(f"trackio finish failed: {e}")
            self._trackio = None
        backends, self._backends = self._backends, []
        for spec, backend, _ in backends:
            try:
                backend.finish(exit_code)
            except Exception as e:
                logger.warning(f"tracker {spec} finish failed: {e}")


class MetricsFile:
    """<output_dir>/metrics.jsonl: every value that goes to the trackers, one JSON object per call, with or without a
    tracker. The step log has the values people read; the others (health/*, plugins, per-task and per-family ones)
    would be nowhere on a machine without wandb or trackio.

    A resumed run goes on in the file, so a step done twice is there twice: the later line counts. A new run in the
    same folder keeps the old file under the time it was last written."""

    NAME = "metrics.jsonl"

    def __init__(self, path: Path, resuming: bool):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size and not resuming:
            written = datetime.fromtimestamp(path.stat().st_mtime)
            kept = path.with_name(f"metrics.until-{written:%Y%m%d-%H%M%S}.jsonl")
            for n in itertools.count(2):
                if not kept.exists():
                    break
                kept = path.with_name(f"metrics.until-{written:%Y%m%d-%H%M%S}.{n}.jsonl")
            path.rename(kept)
        self._broken = False

    @classmethod
    def of(cls, logging_config, output_dir: str, resuming: bool) -> "MetricsFile | None":
        if not output_dir or not getattr(logging_config, "metrics_file", True):
            return None  # without an output directory it would land in the current one
        try:
            return cls(Path(output_dir) / cls.NAME, resuming)
        except OSError as e:
            logger.warning(f"no {cls.NAME}: {e}")
            return None

    def write(self, metrics: dict[str, Any], step: int | None) -> None:
        if self._broken:
            return
        row = {k: v if isinstance(v, bool | int | str) else _number(v) for k, v in metrics.items()}
        row = {k: v for k, v in row.items() if v is not None}
        if step is not None:
            row["step"] = step
        row["time"] = datetime.now().isoformat(timespec="seconds")
        try:
            with open(self.path, "a", encoding="utf-8") as f:  # opened each time: complete lines, whatever ends the run
                f.write(json.dumps(row) + "\n")
        except OSError as e:  # a full disk must not end the training
            self._broken = True
            logger.warning(f"{self.path}: {e}; no more metrics are written to it (training goes on)")


def _number(value: Any) -> float | None:
    """None for what is not one number (a tracker's image or table)."""
    try:
        return float(value)
    except (TypeError, ValueError, RuntimeError):
        return None


def _will_resume(config: Config) -> bool:
    """True when this training will resume from a checkpoint.

    Mirrors train.py's resume logic: an explicit path always resumes;
    "auto" resumes only if a checkpoint actually exists in output_dir.
    """
    resume_from = config.train.resume_from
    if not resume_from:
        return False
    if resume_from == "auto":
        try:
            from palingenesis.checkpoint import find_latest_checkpoint

            return find_latest_checkpoint(config.train.output_dir) is not None
        except Exception:
            return False
    return True


def _load_or_create_run_id(output_dir: str, name: str, reuse: bool = True) -> str:
    """Persist a wandb run id next to the checkpoints.

    reuse=True (checkpoint resume): return the persisted id so logging
    continues in the SAME wandb run instead of scattering one training
    over several runs.

    reuse=False (fresh start): always mint a new id, even if one is
    persisted. Reattaching a fresh run to an old wandb run would resume
    it at the old history step and wandb would silently drop everything.
    """
    path = Path(output_dir) / _RUN_ID_FILE
    if reuse:
        try:
            if path.exists():
                data = json.loads(path.read_text())
                if data.get("id"):
                    return data["id"]
        except Exception:
            pass

    import secrets

    run_id = secrets.token_hex(8)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"id": run_id, "name": name}))
    except Exception as e:
        logger.warning(f"Could not persist tracker run id: {e}")
    return run_id


def _flatten(config: Config) -> dict:
    out = {}
    for section in ("model", "data", "train", "parallel", "memory", "plugins", "preprocess", "logging",
                    "dpo", "distill", "moe", "multimodal", "eval_tasks"):  # fmt: skip
        for k, v in asdict(getattr(config, section)).items():
            out[f"{section}/{k}"] = v
    return out


def _colour_the_terminal() -> None:
    """The root handlers that write to a colour terminal get runlog.TerminalFormatter; files and pipes keep plain text."""
    from palingenesis import runlog, terminal

    for handler in logging.getLogger().handlers:
        if not isinstance(handler, logging.StreamHandler):
            continue
        if terminal.is_coloured(terminal.make_console(handler.stream)):
            plain = handler.formatter
            handler.setFormatter(runlog.TerminalFormatter(plain._fmt, plain.datefmt))


def setup_logging(rank: int):
    level = logging.INFO if rank == 0 else logging.WARNING
    logging.basicConfig(
        format=f"[rank {rank}] %(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        level=level,
        force=True,
    )
    _colour_the_terminal()
    # Silence noisy third-party loggers. httpx/httpcore emit an INFO line for
    # EVERY HuggingFace Hub HTTP request, which floods the training log.
    for name in (
        "transformers",
        "datasets",
        "torch.distributed",
        "httpx",
        "httpcore",
        "urllib3",
        "huggingface_hub",
        "filelock",
        "fsspec",
    ):
        logging.getLogger(name).setLevel(logging.WARNING)

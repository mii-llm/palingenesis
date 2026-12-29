"""The sample stream the trainer builds from a config, for diagnostics.

Diagnostics must look at exactly what training consumes, so this goes through
the trainer's own functions (`_load_dataset_source`, `build_dataset`,
`PreferenceDataset`) with the same arguments `palingenesis.train` passes:
local files, multi-source mixes, prepared datasets, masking options and
packing all behave as in training.
"""

import dataclasses
from collections import Counter
from collections.abc import Iterator

from torch.utils.data import IterableDataset

from palingenesis.config import Config


def load_tokenizer(config: Config):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config.model.name_or_path, trust_remote_code=config.model.trust_remote_code, padding_side="right"
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    if config.multimodal.enabled:  # the tools read the data as the trainer does: images expanded and positioned
        from palingenesis.multimodal import VisionProcessor, attach

        attach(
            tokenizer,
            VisionProcessor.from_pretrained(
                config.model.name_or_path,
                tokenizer,
                config.multimodal.min_pixels,
                config.multimodal.max_pixels,
                config.model.trust_remote_code,
            ),
        )
    return tokenizer


def dataset_id(config: Config) -> str:
    """The data the trainer reads: the prepared output when preprocess is enabled."""
    if config.preprocess.enabled:
        from palingenesis.prepare import find_prepared_dataset

        prepared = find_prepared_dataset(config.preprocess.output_dir)
        if prepared is None:
            raise FileNotFoundError(
                f"preprocess.enabled=true but no prepared dataset in '{config.preprocess.output_dir}'. "
                "Run: pgs prepare --config <this config>"
            )
        return str(prepared)
    return config.data.dataset


def training_samples(config: Config, tokenizer) -> Iterator[dict]:
    """Per-sequence dicts (input_ids, attention_mask, labels[, position_ids]) as
    the trainer's DataLoader receives them. With DPO enabled, each preference
    pair yields its chosen and rejected sequences, marked with `side`."""
    return iterate(config, training_dataset(config, tokenizer))


def iterate(config: Config, dataset) -> Iterator[dict]:
    """The sequences of `training_dataset(config, ...)` (see training_samples)."""
    if not config.dpo.enabled:
        yield from dataset
        return
    for pair in dataset:
        yield {**pair["chosen"], "side": "chosen"}
        yield {**pair["rejected"], "side": "rejected"}


def row_counts(dataset) -> Counter:
    """What became of the rows read so far, summed over the sources: `kept`, `truncated`, `dropped_too_long`,
    `dropped_no_target`, ... (ChatDataset.stats), or `pairs`, `dropped_identical`, ... (PreferenceDataset.stats). A
    pretraining source counts nothing."""
    counts, seen, todo = Counter(), set(), [dataset]
    while todo:
        stage = todo.pop()
        if id(stage) in seen:
            continue
        seen.add(id(stage))
        if isinstance(stats := getattr(stage, "stats", None), dict):
            counts.update(stats)
        for value in getattr(stage, "__dict__", {}).values():  # the stages it wraps, or mixes
            todo += [
                v for v in (value if isinstance(value, list | tuple) else [value]) if isinstance(v, IterableDataset)
            ]
    return counts


def training_dataset(config: Config, tokenizer) -> IterableDataset:
    """The dataset the trainer iterates over: per-sequence dicts, or preference pairs with DPO."""
    from palingenesis.data import _load_dataset_source, build_dataset

    batch_size = config.train.per_device_batch_size
    # Length grouping only reorders the rows, and fills a buffer (512 rows by default) before it yields the first:
    # a diagnostic that looks at a few samples must not tokenise hundreds.
    data = dataclasses.replace(config.data, length_group_buffer=0)
    if config.dpo.enabled:
        from palingenesis.dpo import PreferenceDataset

        d = config.dpo
        return PreferenceDataset(
            _load_dataset_source(dataset_id(config), config.data.dataset_split, config.data.streaming),
            tokenizer,
            config.data.max_seq_length,
            prompt_field=d.prompt_field,
            chosen_field=d.chosen_field,
            rejected_field=d.rejected_field,
            last_turn_only=config.data.last_turn_only,
            train_on_reasoning=config.data.train_on_reasoning,
            truncate_rejected=d.truncate_rejected,
            tools_field=config.data.tools_field,
            chat_template_kwargs=config.data.chat_template_kwargs,
        )
    if config.data.sources:
        return build_dataset(data, tokenizer, data, 0, 1, batch_size)
    raw = _load_dataset_source(dataset_id(config), config.data.dataset_split, config.data.streaming)
    return build_dataset(raw, tokenizer, data, 0, 1, batch_size)

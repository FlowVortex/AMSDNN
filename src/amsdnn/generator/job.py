"""Batch-job identities, splits, and channel distributions.

These values are not part of ``AMSDNNGeneratorConfig``. A record's arrays are
determined by the job manifest and ``sample_seed``, not by the worker that
happens to write them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from amsdnn.generator.config import AMSDNNGeneratorConfig
from amsdnn.generator.errors import ConfigError
from amsdnn.generator.generator import AMSDNNDataGenerator

SEED_MULTIPLIER = 2654435761
MAX_RECORDS = 2**32
SPLIT_NAMES = ("train", "validation", "test")
DEFAULT_SPLIT_WEIGHTS = (8, 1, 1)

DEFAULT_CHANNEL_COUNTS = tuple(range(1, 33))
_HEAD_PROBS = (0.12, 0.10, 0.10, 0.10, 0.10, 0.06, 0.05, 0.04, 0.04, 0.04)
_TAIL = (0.25 / 22.0,) * 22
DEFAULT_CHANNEL_PROBS = _HEAD_PROBS + _TAIL


def default_channel_probs() -> tuple[float, ...]:
    """Return the default 1..32 distribution, closed so the weights sum to 1."""

    values = [float(value) for value in DEFAULT_CHANNEL_PROBS]
    gap = 1.0 - float(sum(values[:-1]))
    values[-1] = gap
    _check_channels(DEFAULT_CHANNEL_COUNTS, values)
    return tuple(values)


def sample_seed(base_seed: int, global_identifier: int) -> int:
    """Return the 32-bit seed for one ``(length, record)`` pair."""

    return (int(base_seed) + SEED_MULTIPLIER * int(global_identifier)) & 0xFFFFFFFF


def make_global_id(
    length_index: int, samples_per_length: int, record_index: int
) -> int:
    """Map a stable length index and record index onto one integer id."""

    return int(length_index) * int(samples_per_length) + int(record_index)


def length_grid(minimum: int, maximum: int, step: int) -> list[int]:
    """Inclusive length grid. ``maximum - minimum`` must be divisible by ``step``."""

    if type(minimum) is not int or type(maximum) is not int or type(step) is not int:
        raise ConfigError("length bounds and step must be integers")
    if minimum <= 0 or step <= 0:
        raise ConfigError("min length and length step must be positive")
    if maximum < minimum:
        raise ConfigError("max length must be >= min length")
    if (maximum - minimum) % step != 0:
        raise ConfigError("(max length - min length) must be divisible by the step")
    return list(range(minimum, maximum + 1, step))


def split_counts(total: int, weights: Sequence[int]) -> list[int]:
    """Largest-remainder split. Ties keep the earlier split name."""

    if type(total) is not int or total <= 0:
        raise ConfigError("samples_per_length must be a positive integer")
    if any(type(weight) is not int or weight <= 0 for weight in weights):
        raise ConfigError("split weights must be positive integers")
    weight_sum = int(sum(weights))
    raw = [total * weight / weight_sum for weight in weights]
    counts = [int(value) for value in raw]
    leftover = total - sum(counts)
    order = sorted(
        range(len(weights)),
        key=lambda index: (-(raw[index] - counts[index]), index),
    )
    for index in order[:leftover]:
        counts[index] += 1
    if sum(counts) != total:
        raise ConfigError("split counts do not add up to samples_per_length")
    return counts


def split_for_index(
    record_index: int, counts: Sequence[int], names: Sequence[str]
) -> str:
    """Return the split that owns this record index inside one length."""

    cursor = 0
    for name, count in zip(names, counts):
        if record_index < cursor + int(count):
            return str(name)
        cursor += int(count)
    raise ConfigError(f"record index {record_index} is outside the split partition")


def draw_record(
    config: AMSDNNGeneratorConfig,
    channel_counts: Sequence[int],
    channel_probs: Sequence[float],
    seed: int,
    length: int,
) -> dict[str, Any]:
    """Draw the channel count and the record from one seed.

    Replaying a stored seed must call this function. Skipping the channel
    draw and passing a known channel count into ``generate`` is a different
    random stream.
    """

    rng = np.random.RandomState(int(seed))
    counts = np.asarray(list(channel_counts), dtype=np.int64)
    probabilities = np.asarray(list(channel_probs), dtype=np.float64)
    channel = int(rng.choice(counts, p=probabilities))
    generator = AMSDNNDataGenerator(config)
    return generator.generate(rng, length=int(length), num_channels=channel)


def fingerprint(payload: dict[str, Any]) -> str:
    """Hash the canonical JSON of a job manifest."""

    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def code_version() -> str:
    """Hash the generator sources so a code change is visible in the manifest."""

    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _check_channels(counts: Sequence[int], probabilities: Sequence[float]) -> None:
    if len(counts) != len(probabilities) or not counts:
        raise ConfigError("channel counts and probabilities must have the same length")
    if len(set(int(value) for value in counts)) != len(counts):
        raise ConfigError("channel counts must be unique")
    if any(type(value) is not int or value <= 0 for value in counts):
        raise ConfigError("channel counts must be positive integers")
    if any(float(value) < 0.0 for value in probabilities):
        raise ConfigError("channel probabilities must be nonnegative")
    if abs(float(sum(probabilities)) - 1.0) > 1e-8:
        raise ConfigError("channel probabilities must sum to 1")


def validate_channels(
    counts: Sequence[int], probabilities: Sequence[float]
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Validate a channel distribution and return immutable copies."""

    count_tuple = tuple(int(value) for value in counts)
    probability_tuple = tuple(float(value) for value in probabilities)
    _check_channels(count_tuple, probability_tuple)
    return count_tuple, probability_tuple

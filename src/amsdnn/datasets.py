"""In-memory batches of shared oracle masks.

Each process loads the length shards it was given. Records stay whole, and
one batch uses one signal length. Disk files are not rewritten.
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from enum import Enum
from multiprocessing import get_context
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset, get_worker_info
from tqdm.auto import tqdm

from amsdnn.generator.config import AMSDNNGeneratorConfig
from amsdnn.generator.errors import ConfigError
from amsdnn.generator.generator import AMSDNNDataGenerator
from amsdnn.generator.job import (
    DEFAULT_CHANNEL_COUNTS,
    default_channel_probs,
    length_grid,
)
from amsdnn.generator.schema import expand_record

MAX_SIGNAL_MODES = 6
NUM_OUTPUT_MODES = 7
NOISE_MODE_INDEX = 6
ONLINE_TEST_LENGTHS = (768, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3096)
ONLINE_TEST_RECORDS_PER_LENGTH = 2000


class DatasetMode(str, Enum):
    """Split name used by the dataset iterator."""

    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


@dataclass
class MaskRecord:
    """One record kept in the on-disk layout, with ``q + 1`` mode columns."""

    sample_id: int
    num_channels: int
    num_samples: int
    num_modes: int
    sampling_rate: float
    mixture: np.ndarray
    components: np.ndarray
    masks: np.ndarray
    mask_valid: np.ndarray
    signal_mode_present: np.ndarray
    has_trend: bool = False
    noise_present: bool = False


def record_from_disk(row: dict) -> MaskRecord:
    """Validate one parquet row and keep its original mode count."""

    mixture = np.asarray(row["mixture"], dtype=np.float32)
    components = np.asarray(row["components"], dtype=np.float32)
    masks = np.asarray(row["masks"], dtype=np.float32)
    valid = np.asarray(row["mask_valid"], dtype=bool)
    channels, length = mixture.shape
    modes = int(row["num_modes"])
    bins = length // 2 + 1
    if components.shape != (channels, modes + 1, length):
        raise ConfigError(
            f"components shape {components.shape} does not match "
            f"[C, q+1, N] = {(channels, modes + 1, length)}"
        )
    if masks.shape != (bins, modes + 1):
        raise ConfigError(
            f"masks shape {masks.shape} does not match [F, q+1] = {(bins, modes + 1)}"
        )
    if valid.shape != (bins,):
        raise ConfigError(f"mask_valid shape {valid.shape} does not match {(bins,)}")
    if modes > MAX_SIGNAL_MODES:
        raise ConfigError(f"record q={modes} exceeds {MAX_SIGNAL_MODES}")
    _require_finite("mixture", mixture)
    _require_finite("components", components)
    _require_finite("masks", masks)
    summed = components.sum(axis=1)
    if not np.allclose(mixture, summed, rtol=1e-5, atol=1e-5):
        raise ConfigError("mixture is not the sum of the stored components")
    present = np.zeros(MAX_SIGNAL_MODES, dtype=bool)
    present[:modes] = True
    metadata = row.get("metadata") or {}
    families = list(metadata.get("families") or [])
    return MaskRecord(
        sample_id=int(row.get("sample_id", -1)),
        num_channels=int(channels),
        num_samples=int(length),
        num_modes=modes,
        sampling_rate=float(
            row.get("sampling_rate", metadata.get("sampling_rate", 1.0))
        ),
        mixture=np.array(mixture, dtype=np.float32, copy=True),
        components=np.array(components, dtype=np.float32, copy=True),
        masks=np.array(masks, dtype=np.float32, copy=True),
        mask_valid=np.array(valid, dtype=bool, copy=True),
        signal_mode_present=present,
        has_trend=bool(families) and str(families[-1]).endswith("trend"),
        noise_present=bool(metadata.get("noise_present", False))
        or float(np.max(np.abs(components[:, -1]))) > 0.0,
    )


def load_parquet_records(path: str | Path) -> list[MaskRecord]:
    """Read one shard from Arrow buffers, without building a Python float per sample."""

    table = pq.read_table(
        Path(path),
        columns=[
            "sample_id",
            "num_channels",
            "num_samples",
            "num_modes",
            "sampling_rate",
            "mixture",
            "components",
            "masks",
            "mask_valid",
            "metadata_json",
        ],
    )
    sample_ids = table.column("sample_id").to_numpy()
    channels = table.column("num_channels").to_numpy()
    lengths = table.column("num_samples").to_numpy()
    modes = table.column("num_modes").to_numpy()
    rates = table.column("sampling_rate").to_numpy()
    metadata = table.column("metadata_json").to_pylist()
    mixture_chunks = _list_chunks(table.column("mixture"))
    component_chunks = _list_chunks(table.column("components"))
    mask_chunks = _list_chunks(table.column("masks"))
    valid_chunks = _list_chunks(table.column("mask_valid"))
    records: list[MaskRecord] = []
    row = 0
    for pieces in zip(mixture_chunks, component_chunks, mask_chunks, valid_chunks):
        (
            (mix_values, mix_offsets),
            (comp_values, comp_offsets),
            (
                mask_values,
                mask_offsets,
            ),
            (valid_values, valid_offsets),
        ) = pieces
        count = len(mix_offsets) - 1
        for local in range(count):
            index = row + local
            record_channels = int(channels[index])
            length = int(lengths[index])
            mode_count = int(modes[index])
            bins = length // 2 + 1
            mixture = mix_values[mix_offsets[local] : mix_offsets[local + 1]].reshape(
                record_channels, length
            )
            components = comp_values[
                comp_offsets[local] : comp_offsets[local + 1]
            ].reshape(record_channels, mode_count + 1, length)
            masks = mask_values[mask_offsets[local] : mask_offsets[local + 1]].reshape(
                bins, mode_count + 1
            )
            valid = np.asarray(
                valid_values[valid_offsets[local] : valid_offsets[local + 1]],
                dtype=bool,
            )
            records.append(
                _record_from_arrays(
                    sample_id=int(sample_ids[index]),
                    channels=record_channels,
                    length=length,
                    modes=mode_count,
                    sampling_rate=float(rates[index]),
                    mixture=mixture,
                    components=components,
                    masks=masks,
                    valid=valid,
                    metadata_text=metadata[index],
                    check_values=False,
                )
            )
        row += count
    if row != table.num_rows:
        raise ConfigError(f"{path} has {table.num_rows} rows but decoded {row}")
    return records


def collate_mask_records(
    records: Sequence[MaskRecord],
    *,
    patch_size: int = 8,
) -> dict[str, torch.Tensor]:
    """Pad one list of whole records into the training batch tensors.

    Each record is transformed at its own length before any zero padding.
    ``group_ids`` are rewritten to ``0 .. G-1`` in this batch.
    """

    if not records:
        raise ConfigError("cannot collate an empty record list")
    if int(patch_size) <= 0:
        raise ConfigError("patch_size must be positive")
    lengths = [int(record.num_samples) for record in records]
    n_pad = max(lengths)
    frequencies = [length // 2 + 1 for length in lengths]
    f_pad = int(math.ceil(max(frequencies) / int(patch_size)) * int(patch_size))
    mixtures = []
    spectra = []
    features = []
    components = []
    mask_rows = []
    time_valid = []
    frequency_valid = []
    mask_loss = []
    row_lengths = []
    groups = []
    present = []
    sample_ids = []
    rates = []
    for group_id, record in enumerate(records):
        channels = int(record.num_channels)
        length = int(record.num_samples)
        bins = length // 2 + 1
        wave = torch.tensor(record.mixture, dtype=torch.float32)
        if wave.shape != (channels, length):
            raise ConfigError(
                f"mixture shape {tuple(wave.shape)} is not {(channels, length)}"
            )
        spectrum = torch.fft.rfft(wave, n=length, dim=-1, norm="ortho")
        if spectrum.shape[-1] != bins:
            raise ConfigError("rFFT length does not match N//2+1")
        spectrum = spectrum.to(dtype=torch.complex64)
        padded_spectrum = torch.zeros(channels, f_pad, dtype=torch.complex64)
        padded_spectrum[:, :bins] = spectrum
        # Channel 0 is asinh(|rFFT|). Channels 1 and 2 are the original real
        # and imaginary parts. Padded bins stay NaN on every channel.
        feature = torch.stack(
            (torch.asinh(spectrum.abs()), spectrum.real, spectrum.imag), dim=1
        )
        padded_feature = torch.full(
            (channels, 3, f_pad), float("nan"), dtype=torch.float32
        )
        padded_feature[:, :, :bins] = feature
        padded_wave = torch.zeros(channels, n_pad, dtype=torch.float32)
        padded_wave[:, :length] = wave
        stored_components, stored_masks = _expand_to_output_slots(record)
        stored = torch.as_tensor(stored_components, dtype=torch.float32)
        if stored.shape != (channels, NUM_OUTPUT_MODES, length):
            raise ConfigError(
                f"expanded components shape {tuple(stored.shape)} is not "
                f"{(channels, NUM_OUTPUT_MODES, length)}"
            )
        padded_components = torch.zeros(
            channels, NUM_OUTPUT_MODES, n_pad, dtype=torch.float32
        )
        padded_components[:, :, :length] = stored
        shared = torch.as_tensor(stored_masks, dtype=torch.float32)
        if shared.shape != (bins, NUM_OUTPUT_MODES):
            raise ConfigError(
                f"expanded masks shape {tuple(shared.shape)} is not {(bins, NUM_OUTPUT_MODES)}"
            )
        padded_masks = torch.zeros(f_pad, NUM_OUTPUT_MODES, dtype=torch.float32)
        padded_masks[:bins] = shared
        repeated = (
            padded_masks.transpose(0, 1)
            .unsqueeze(0)
            .expand(channels, NUM_OUTPUT_MODES, f_pad)
            .clone()
        )
        time = torch.zeros(channels, n_pad, dtype=torch.bool)
        time[:, :length] = True
        frequency = torch.zeros(channels, f_pad, dtype=torch.bool)
        frequency[:, :bins] = True
        reliable = torch.zeros(f_pad, dtype=torch.bool)
        reliable[:bins] = torch.as_tensor(record.mask_valid, dtype=torch.bool)
        mixtures.append(padded_wave)
        spectra.append(padded_spectrum)
        features.append(padded_feature)
        components.append(padded_components)
        mask_rows.append(repeated)
        time_valid.append(time)
        frequency_valid.append(frequency)
        mask_loss.append(frequency & reliable.unsqueeze(0))
        row_lengths.append(torch.full((channels,), length, dtype=torch.long))
        groups.append(torch.full((channels,), group_id, dtype=torch.long))
        present.append(torch.as_tensor(record.signal_mode_present, dtype=torch.bool))
        sample_ids.append(int(record.sample_id))
        rates.append(float(record.sampling_rate))
    tokens = f_pad // int(patch_size)
    frequency_mask = torch.cat(frequency_valid, dim=0)
    patch_valid = frequency_mask.view(-1, tokens, int(patch_size)).any(dim=-1)
    return {
        "mixture": torch.cat(mixtures, dim=0),
        "mixture_spectrum": torch.cat(spectra, dim=0),
        "spectral_features": torch.cat(features, dim=0),
        "component_targets": torch.cat(components, dim=0),
        "mask_targets": torch.cat(mask_rows, dim=0),
        "lengths": torch.cat(row_lengths, dim=0),
        "group_ids": torch.cat(groups, dim=0),
        "time_valid_mask": torch.cat(time_valid, dim=0),
        "frequency_valid_mask": frequency_mask,
        "mask_loss_mask": torch.cat(mask_loss, dim=0),
        "signal_mode_present": torch.stack(present, dim=0),
        "sample_lengths": torch.tensor(lengths, dtype=torch.long),
        "sample_ids": torch.tensor(sample_ids, dtype=torch.long),
        "sampling_rates": torch.tensor(rates, dtype=torch.float64),
        "patch_valid_mask": patch_valid,
        "num_groups": torch.tensor(len(records), dtype=torch.long),
    }


class AMSDNNDataset(IterableDataset):
    """Yield channel-row batches from records that are already in memory.

    Training draws one length at random, then draws whole records from that
    length until the channel-row count reaches ``target_channels_per_batch``.
    A record is never split. Validation and test walk each length once.
    """

    def __init__(
        self,
        records: Sequence[MaskRecord],
        *,
        mode: DatasetMode | str = DatasetMode.TRAIN,
        target_channels_per_batch: int = 128,
        patch_size: int = 8,
        repeat: bool | None = None,
        seed: int = 0,
    ) -> None:
        if int(target_channels_per_batch) < 1:
            raise ConfigError("target_channels_per_batch must be positive")
        self.records = list(records)
        self.mode = DatasetMode(mode)
        self.target_channels_per_batch = int(target_channels_per_batch)
        self.patch_size = int(patch_size)
        self.repeat = self.mode == DatasetMode.TRAIN if repeat is None else bool(repeat)
        self.seed = int(seed)

    @classmethod
    def from_parquet(
        cls,
        files: Sequence[tuple[int, str | Path]],
        *,
        progress_position: int = 0,
        progress_description: str | None = None,
        **kwargs,
    ) -> "AMSDNNDataset":
        """Load every given length shard into memory.

        ``progress_position`` is the tqdm row. One training process uses one
        row, so two GPUs show two bars.
        """

        records: list[MaskRecord] = []
        shards = list(files)
        progress = tqdm(
            shards,
            total=len(shards),
            position=int(progress_position),
            desc=progress_description or "load",
            leave=False,
            dynamic_ncols=True,
            disable=progress_description is None,
        )
        for length, path in progress:
            progress.set_postfix(length=int(length))
            loaded = load_parquet_records(path)
            records.extend(loaded)
            progress.set_postfix(length=int(length), records=len(loaded))
        progress.close()
        return cls(records, **kwargs)

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        worker = get_worker_info()
        worker_id = 0 if worker is None else int(worker.id)
        worker_count = 1 if worker is None else int(worker.num_workers)
        grouped: dict[int, list[MaskRecord]] = defaultdict(list)
        for index, record in enumerate(self.records):
            if index % worker_count != worker_id:
                continue
            grouped[int(record.num_samples)].append(record)
        lengths = sorted(grouped)
        generator = np.random.RandomState(self.seed + worker_id)

        def train_batches() -> Iterator[dict[str, torch.Tensor]]:
            while True:
                length = lengths[int(generator.randint(len(lengths)))]
                chosen = _draw_records(
                    grouped[length], self.target_channels_per_batch, generator
                )
                yield collate_mask_records(chosen, patch_size=self.patch_size)

        def once() -> Iterator[dict[str, torch.Tensor]]:
            order = list(lengths)
            for length in order:
                pool = list(grouped[length])
                yield from _pack(pool, self.target_channels_per_batch, self.patch_size)

        if self.repeat:
            yield from train_batches()
        else:
            yield from once()


def _limit_blas_threads() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


def _generate_record(task: dict) -> dict:
    """Generate one record in a worker process."""

    _limit_blas_threads()
    config = AMSDNNGeneratorConfig.from_dict(task["config"])
    generated = AMSDNNDataGenerator(config).generate(
        np.random.RandomState(int(task["seed"])),
        length=int(task["length"]),
        num_channels=int(task["channels"]),
    )
    metadata = generated["metadata"]
    return {
        "sample_id": int(task["sample_id"]),
        "num_modes": int(metadata["num_modes"]),
        "sampling_rate": float(metadata["sampling_rate"]),
        "mixture": generated["mixture"],
        "components": generated["components"],
        "masks": generated["masks"],
        "mask_valid": generated["mask_valid"],
        "metadata": metadata,
    }


def _channel_plan(
    budget: int,
    counts: Sequence[int],
    probabilities: Sequence[float],
    generator: np.random.RandomState,
) -> list[int]:
    """Sample channel counts that add up to ``budget``."""

    available = np.asarray(list(counts), dtype=np.int64)
    weights = np.asarray(list(probabilities), dtype=np.float64)
    chosen: list[int] = []
    remaining = int(budget)
    while remaining > 0:
        fit = available <= remaining
        if not bool(fit.any()):
            raise ConfigError(f"no channel count fits the remaining budget {remaining}")
        fitted = weights[fit]
        fitted = fitted / fitted.sum()
        pick = int(generator.choice(available[fit], p=fitted))
        chosen.append(pick)
        remaining -= pick
    return chosen


class AMSDNNOnlineGenerationDataset(IterableDataset):
    """Generate one length per batch while training.

    Channel counts are chosen first and add up to ``target_channels_per_batch``.
    Records in one batch are generated together. Training repeats. A test pass
    draws ``records_per_length`` records on every length, packed into batches,
    and keeps those records for figures.
    """

    def __init__(
        self,
        *,
        mode: DatasetMode | str = DatasetMode.TRAIN,
        target_channels_per_batch: int = 128,
        patch_size: int = 8,
        repeat: bool | None = None,
        seed: int = 0,
        lengths: Sequence[int] | None = None,
        records_per_length: int = ONLINE_TEST_RECORDS_PER_LENGTH,
        num_workers: int = 1,
        channel_counts: Sequence[int] | None = None,
        channel_probs: Sequence[float] | None = None,
        config: AMSDNNGeneratorConfig | None = None,
    ) -> None:
        if int(target_channels_per_batch) < 1:
            raise ConfigError("target_channels_per_batch must be positive")
        if int(num_workers) < 1:
            raise ConfigError("num_workers must be positive")
        self.records: list[MaskRecord] = []
        self.mode = DatasetMode(mode)
        self.target_channels_per_batch = int(target_channels_per_batch)
        self.patch_size = int(patch_size)
        self.repeat = self.mode == DatasetMode.TRAIN if repeat is None else bool(repeat)
        self.seed = int(seed)
        self.lengths = tuple(
            int(length)
            for length in (
                lengths if lengths is not None else length_grid(512, 3072, 16)
            )
        )
        if not self.lengths:
            raise ConfigError("online generation needs at least one length")
        self.records_per_length = int(records_per_length)
        if self.records_per_length < 1:
            raise ConfigError("records_per_length must be positive")
        self.num_workers = int(num_workers)
        self.channel_counts = tuple(
            int(count)
            for count in (
                channel_counts if channel_counts is not None else DEFAULT_CHANNEL_COUNTS
            )
        )
        self.channel_probs = tuple(
            float(prob)
            for prob in (
                channel_probs if channel_probs is not None else default_channel_probs()
            )
        )
        if len(self.channel_counts) != len(self.channel_probs):
            raise ConfigError(
                "channel counts and probabilities must have the same length"
            )
        if min(self.channel_counts) > self.target_channels_per_batch:
            raise ConfigError("every channel count is larger than the batch")
        self.config_payload = (config or AMSDNNGeneratorConfig()).to_dict()
        planner = np.random.RandomState(self.seed)
        self._plans = [] if self.repeat else self._plan_test(planner)
        self.planned_record_count = sum(
            len(channels) for _length, channels in self._plans
        )
        self._pool: ProcessPoolExecutor | None = None

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            return

    def _sample_channel(self, generator: np.random.RandomState) -> int:
        counts = np.asarray(self.channel_counts, dtype=np.int64)
        weights = np.asarray(self.channel_probs, dtype=np.float64)
        fit = counts <= self.target_channels_per_batch
        weights = weights[fit]
        weights = weights / weights.sum()
        return int(generator.choice(counts[fit], p=weights))

    def _plan_test(
        self, generator: np.random.RandomState
    ) -> list[tuple[int, list[int]]]:
        plans = []
        for length in self.lengths:
            channels = [
                self._sample_channel(generator) for _ in range(self.records_per_length)
            ]
            plans.append((int(length), channels))
        return plans

    def _plan_batch(self, generator: np.random.RandomState) -> tuple[int, list[int]]:
        length = int(self.lengths[int(generator.randint(len(self.lengths)))])
        channels = _channel_plan(
            self.target_channels_per_batch,
            self.channel_counts,
            self.channel_probs,
            generator,
        )
        return length, channels

    def _pool_or_create(self) -> ProcessPoolExecutor | None:
        if self.num_workers <= 1:
            return None
        if self._pool is None:
            self._pool = ProcessPoolExecutor(
                max_workers=self.num_workers,
                mp_context=get_context("spawn"),
                initializer=_limit_blas_threads,
            )
        return self._pool

    def _make_batch(
        self, length: int, channels: Sequence[int], generator: np.random.RandomState
    ) -> list[MaskRecord]:
        tasks = [
            {
                "config": self.config_payload,
                "seed": int(generator.randint(0, 2**31 - 1)),
                "length": int(length),
                "channels": int(count),
                "sample_id": int(generator.randint(0, 2**31 - 1)),
            }
            for count in channels
        ]
        pool = self._pool_or_create()
        if pool is None:
            rows = [_generate_record(task) for task in tasks]
        else:
            rows = list(pool.map(_generate_record, tasks))
        return [record_from_disk(row) for row in rows]

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        generator = np.random.RandomState(self.seed + (0 if self.repeat else 1))
        if self.repeat:
            while True:
                length, channels = self._plan_batch(generator)
                records = self._make_batch(length, channels, generator)
                yield collate_mask_records(records, patch_size=self.patch_size)
        self.records = []
        for length, channels in self._plans:
            records = self._make_batch(length, channels, generator)
            self.records.extend(records)
            yield from _pack(records, self.target_channels_per_batch, self.patch_size)


def _list_chunks(column) -> list[tuple[np.ndarray, np.ndarray]]:
    chunks = []
    for chunk in column.chunks:
        try:
            values = chunk.values.to_numpy(zero_copy_only=True)
        except pa.ArrowInvalid:
            values = chunk.values.to_numpy(zero_copy_only=False)
        chunks.append((values, chunk.offsets.to_numpy()))
    return chunks


def _record_from_arrays(
    *,
    sample_id: int,
    channels: int,
    length: int,
    modes: int,
    sampling_rate: float,
    mixture: np.ndarray,
    components: np.ndarray,
    masks: np.ndarray,
    valid: np.ndarray,
    metadata_text: str | None,
    check_values: bool = True,
) -> MaskRecord:
    bins = length // 2 + 1
    if components.shape != (channels, modes + 1, length):
        raise ConfigError(
            f"components shape {components.shape} does not match "
            f"[C, q+1, N] = {(channels, modes + 1, length)}"
        )
    if masks.shape != (bins, modes + 1):
        raise ConfigError(
            f"masks shape {masks.shape} does not match [F, q+1] = {(bins, modes + 1)}"
        )
    if valid.shape != (bins,):
        raise ConfigError(f"mask_valid shape {valid.shape} does not match {(bins,)}")
    if modes > MAX_SIGNAL_MODES:
        raise ConfigError(f"record q={modes} exceeds {MAX_SIGNAL_MODES}")
    if check_values:
        _require_finite("mixture", mixture)
        _require_finite("components", components)
        _require_finite("masks", masks)
        if not np.allclose(mixture, components.sum(axis=1), rtol=1e-5, atol=1e-5):
            raise ConfigError("mixture is not the sum of the stored components")
    present = np.zeros(MAX_SIGNAL_MODES, dtype=bool)
    present[:modes] = True
    metadata = {} if not metadata_text else json.loads(metadata_text)
    families = list(metadata.get("families") or [])
    return MaskRecord(
        sample_id=sample_id,
        num_channels=channels,
        num_samples=length,
        num_modes=modes,
        sampling_rate=sampling_rate,
        mixture=mixture,
        components=components,
        masks=masks,
        mask_valid=valid,
        signal_mode_present=present,
        has_trend=bool(families) and str(families[-1]).endswith("trend"),
        noise_present=bool(metadata.get("noise_present", False))
        or (check_values and float(np.max(np.abs(components[:, -1]))) > 0.0),
    )


def _expand_to_output_slots(record: MaskRecord) -> tuple[np.ndarray, np.ndarray]:
    """Move one stored record onto the seven output slots."""

    expanded = expand_record(
        {
            "num_modes": int(record.num_modes),
            "components": record.components,
            "masks": record.masks,
        },
        MAX_SIGNAL_MODES,
    )
    return expanded["components"], expanded["masks"]


def _draw_records(
    pool: Sequence[MaskRecord], budget: int, generator: np.random.RandomState
) -> list[MaskRecord]:
    """Draw whole records from one length until the channel budget is met."""

    count = len(pool)
    if count == 0:
        raise ConfigError("cannot draw from an empty length")
    order = generator.permutation(count)
    chosen: list[MaskRecord] = []
    used = 0
    for index in order:
        record = pool[int(index)]
        chosen.append(record)
        used += int(record.num_channels)
        if used >= budget:
            break
    return chosen


def _pack(
    records: Sequence[MaskRecord], budget: int, patch_size: int
) -> Iterator[dict[str, torch.Tensor]]:
    current: list[MaskRecord] = []
    used = 0
    for record in records:
        channels = int(record.num_channels)
        if channels > budget:
            raise ConfigError(
                f"record C={channels} exceeds target_channels_per_batch={budget}"
            )
        if current and used + channels > budget:
            yield collate_mask_records(current, patch_size=patch_size)
            current = [record]
            used = channels
        else:
            current.append(record)
            used += channels
    if current:
        yield collate_mask_records(current, patch_size=patch_size)


def _require_finite(name: str, values: np.ndarray) -> None:
    if not np.isfinite(values).all():
        raise ConfigError(f"{name} contains a non-finite value")

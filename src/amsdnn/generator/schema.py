"""Parquet records for one length, plus padding back to a global mode count.

The on-disk component axis is ``K + 1`` for that record. Readers move the
noise column to index ``K_max`` and leave unused mode slots at zero.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from amsdnn.generator.errors import ConfigError
from amsdnn.generator.config import SCHEMA_VERSION

ARROW_SCHEMA = pa.schema(
    [
        ("schema_version", pa.string()),
        ("sample_id", pa.int64()),
        ("sample_seed", pa.int64()),
        ("num_channels", pa.int32()),
        ("num_samples", pa.int32()),
        ("num_modes", pa.int32()),
        ("sampling_rate", pa.float64()),
        ("mixture", pa.list_(pa.float32())),
        ("components", pa.list_(pa.float32())),
        ("masks", pa.list_(pa.float32())),
        ("mask_valid", pa.list_(pa.bool_())),
        ("metadata_json", pa.string()),
    ]
)


def record_row(
    sample_id: int,
    sample_seed: int,
    generated: dict[str, Any],
) -> dict[str, Any]:
    """Flatten one generated record into a Parquet row."""

    mixture = np.asarray(generated["mixture"], dtype=np.float32)
    components = np.asarray(generated["components"], dtype=np.float32)
    masks = np.asarray(generated["masks"], dtype=np.float32)
    valid = np.asarray(generated["mask_valid"], dtype=bool)
    channels, length = mixture.shape
    modes = int(components.shape[1] - 1)
    metadata = dict(generated["metadata"])
    metadata["sample_id"] = int(sample_id)
    metadata["sample_seed"] = int(sample_seed)
    return {
        "schema_version": SCHEMA_VERSION,
        "sample_id": int(sample_id),
        "sample_seed": int(sample_seed),
        "num_channels": int(channels),
        "num_samples": int(length),
        "num_modes": modes,
        "sampling_rate": float(metadata["sampling_rate"]),
        "mixture": mixture.reshape(-1),
        "components": components.reshape(-1),
        "masks": masks.reshape(-1),
        "mask_valid": valid.reshape(-1),
        "metadata_json": json.dumps(metadata, sort_keys=True, allow_nan=False),
    }


class ShardWriter:
    """Append rows to one length shard and publish it only when ``close`` succeeds."""

    def __init__(self, path: Path, chunk_rows: int = 8) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.partial = self.path.with_suffix(self.path.suffix + ".partial")
        if self.partial.exists():
            self.partial.unlink()
        self.chunk_rows = max(int(chunk_rows), 1)
        self.buffer: list[dict[str, Any]] = []
        self.rows = 0
        self._writer: pq.ParquetWriter | None = None
        self._closed = False

    def add(self, row: dict[str, Any]) -> None:
        self.buffer.append(row)
        self.rows += 1
        if len(self.buffer) >= self.chunk_rows:
            self._flush()

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._flush()
            if self._writer is None:
                self._writer = pq.ParquetWriter(self.partial, ARROW_SCHEMA)
            self._writer.close()
            self._writer = None
            self.partial.replace(self.path)
            self._closed = True
        finally:
            if self._writer is not None:
                self._writer.close()
                self._writer = None
            if self.partial.exists():
                self.partial.unlink()

    def abort(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        if self.partial.exists():
            self.partial.unlink()
        self._closed = True

    def _flush(self) -> None:
        if not self.buffer:
            return
        table = _table(self.buffer)
        if self._writer is None:
            self._writer = pq.ParquetWriter(self.partial, table.schema)
        self._writer.write_table(table)
        self.buffer.clear()


def write_parquet(rows: list[dict[str, Any]], path: Path, chunk_rows: int = 16) -> None:
    """Write rows to a temporary file and replace ``path`` only after success."""

    writer = ShardWriter(path, chunk_rows=chunk_rows)
    try:
        for row in rows:
            writer.add(row)
        writer.close()
    except Exception:
        writer.abort()
        raise


def read_records(path: str | Path) -> list[dict[str, Any]]:
    """Read one finished length shard into waveform arrays."""

    table = pq.read_table(Path(path))
    records = []
    for index in range(table.num_rows):
        row = {name: table.column(name)[index].as_py() for name in table.column_names}
        channels = int(row["num_channels"])
        length = int(row["num_samples"])
        modes = int(row["num_modes"])
        bins = length // 2 + 1
        mixture = np.asarray(row["mixture"], dtype=np.float32).reshape(channels, length)
        components = np.asarray(row["components"], dtype=np.float32).reshape(
            channels, modes + 1, length
        )
        masks = np.asarray(row["masks"], dtype=np.float32).reshape(bins, modes + 1)
        valid = np.asarray(row["mask_valid"], dtype=bool).reshape(bins)
        records.append(
            {
                "sample_id": int(row["sample_id"]),
                "sample_seed": int(row["sample_seed"]),
                "num_channels": channels,
                "num_samples": length,
                "num_modes": modes,
                "sampling_rate": float(row["sampling_rate"]),
                "mixture": mixture,
                "components": components,
                "masks": masks,
                "mask_valid": valid,
                "metadata": json.loads(row["metadata_json"]),
            }
        )
    return records


def expand_record(record: dict[str, Any], k_max: int) -> dict[str, Any]:
    """Pad real modes and move the stored noise column to index ``k_max``."""

    if type(k_max) is not int or k_max < 0:
        raise ConfigError("k_max must be a nonnegative integer")
    modes = int(record["num_modes"])
    if modes > k_max:
        raise ConfigError(f"record K={modes} exceeds k_max={k_max}")
    expanded = dict(record)
    expanded["components"] = _expand_components(record["components"], modes, k_max)
    expanded["masks"] = _expand_masks(record["masks"], modes, k_max)
    expanded["k_max"] = int(k_max)
    return expanded


def collate_records(records: list[dict[str, Any]], k_max: int) -> dict[str, Any]:
    """Stack one length into channel rows and record-level masks.

    ``group_ids`` is one id per channel row. Masks stay one row per record;
    they are not repeated for every channel.
    """

    if not records:
        raise ConfigError("cannot collate an empty record list")
    mixtures = []
    components = []
    masks = []
    valid = []
    groups = []
    for group_id, record in enumerate(records):
        expanded = expand_record(record, k_max)
        channels = int(expanded["mixture"].shape[0])
        mixtures.append(expanded["mixture"])
        components.append(expanded["components"])
        masks.append(expanded["masks"])
        valid.append(expanded["mask_valid"])
        groups.append(np.full(channels, group_id, dtype=np.int64))
    return {
        "mixture": np.concatenate(mixtures, axis=0),
        "components": np.concatenate(components, axis=0),
        "masks": np.stack(masks, axis=0),
        "mask_valid": np.stack(valid, axis=0),
        "group_ids": np.concatenate(groups, axis=0),
    }


def _expand_components(components: np.ndarray, modes: int, k_max: int) -> np.ndarray:
    channels, slots, length = components.shape
    if slots != modes + 1:
        raise ConfigError("component axis is not K+1")
    output = np.zeros((channels, k_max + 1, length), dtype=np.float32)
    output[:, :modes, :] = components[:, :modes, :]
    output[:, k_max, :] = components[:, modes, :]
    return output


def _expand_masks(masks: np.ndarray, modes: int, k_max: int) -> np.ndarray:
    bins, slots = masks.shape
    if slots != modes + 1:
        raise ConfigError("mask axis is not K+1")
    output = np.zeros((bins, k_max + 1), dtype=np.float32)
    output[:, :modes] = masks[:, :modes]
    output[:, k_max] = masks[:, modes]
    return output


def _table(rows: list[dict[str, Any]]) -> pa.Table:
    return pa.table(
        {
            "schema_version": pa.array(
                [row["schema_version"] for row in rows], type=pa.string()
            ),
            "sample_id": pa.array([row["sample_id"] for row in rows], type=pa.int64()),
            "sample_seed": pa.array(
                [row["sample_seed"] for row in rows], type=pa.int64()
            ),
            "num_channels": pa.array(
                [row["num_channels"] for row in rows], type=pa.int32()
            ),
            "num_samples": pa.array(
                [row["num_samples"] for row in rows], type=pa.int32()
            ),
            "num_modes": pa.array([row["num_modes"] for row in rows], type=pa.int32()),
            "sampling_rate": pa.array(
                [row["sampling_rate"] for row in rows], type=pa.float64()
            ),
            "mixture": pa.array(
                [np.asarray(row["mixture"], dtype=np.float32) for row in rows],
                type=pa.list_(pa.float32()),
            ),
            "components": pa.array(
                [np.asarray(row["components"], dtype=np.float32) for row in rows],
                type=pa.list_(pa.float32()),
            ),
            "masks": pa.array(
                [np.asarray(row["masks"], dtype=np.float32) for row in rows],
                type=pa.list_(pa.float32()),
            ),
            "mask_valid": pa.array(
                [np.asarray(row["mask_valid"], dtype=bool) for row in rows],
                type=pa.list_(pa.bool_()),
            ),
            "metadata_json": pa.array(
                [row["metadata_json"] for row in rows], type=pa.string()
            ),
        },
        schema=ARROW_SCHEMA,
    )

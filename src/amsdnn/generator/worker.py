"""Generate every record of one signal length.

The function is importable so a spawn worker can call it without executing
the command-line entry point. It writes only this length's shards.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from amsdnn.generator.config import AMSDNNGeneratorConfig
from amsdnn.generator.errors import ConfigError, GenerationError
from amsdnn.generator.job import (
    draw_record,
    make_global_id,
    sample_seed,
    split_for_index,
)
from amsdnn.generator.schema import ShardWriter, record_row as _record_row


def generate_length(task: dict[str, Any]) -> dict[str, Any]:
    """Write one length and return counts plus small histograms.

    Resume is per length. A length is reused only when every nonempty split
    has a matching completion marker. Otherwise those splits are deleted and
    the length is built again from its original sample ids.
    """

    output = Path(task["output_dir"])
    fingerprint = str(task["fingerprint"])
    length = int(task["length"])
    names = [str(value) for value in task["split_names"]]
    counts = [int(value) for value in task["split_counts"]]
    expected = {
        name: count for name, count in zip(names, counts, strict=True) if count > 0
    }
    directories = {name: output / name / str(length) for name in expected}
    if all(
        _already_done(directories[name], fingerprint, expected[name])
        for name in expected
    ):
        for directory in directories.values():
            _remove_temps(directory)
        stats = _empty_stats()
        for name in expected:
            stored = json.loads(
                (directories[name] / "COMPLETE").read_text(encoding="utf-8")
            )
            _add_stats(stats, stored.get("stats") or _empty_stats())
        return {"length": length, "stats": stats, "reused": True}

    for directory in directories.values():
        _clear_incomplete(directory, fingerprint)
    config = AMSDNNGeneratorConfig.from_dict(task["config"])
    if task.get("max_modes") is not None:
        payload = config.to_dict()
        payload["max_modes"] = int(task["max_modes"])
        payload["mode_count_probs"] = None
        config = AMSDNNGeneratorConfig.from_dict(payload)
    writers = {
        name: ShardWriter(directories[name] / "data.parquet") for name in expected
    }
    split_stats = {name: _empty_stats() for name in expected}
    try:
        for record_index in range(int(task["samples_per_length"])):
            split = split_for_index(record_index, counts, names)
            if split not in writers:
                continue
            identifier = make_global_id(
                int(task["length_index"]),
                int(task["samples_per_length"]),
                record_index,
            )
            seed = sample_seed(int(task["base_seed"]), identifier)
            try:
                generated = draw_record(
                    config,
                    task["channel_counts"],
                    task["channel_probs"],
                    seed,
                    length,
                )
            except GenerationError as exc:
                raise GenerationError(
                    f"length={length} sample_id={identifier} seed={seed}: {exc}"
                ) from exc
            observed = _observe(generated["metadata"])
            _add_stats(split_stats[split], observed)
            writers[split].add(_record_row(identifier, seed, generated))
        for name, writer in writers.items():
            writer.close()
            if writer.rows != expected[name]:
                raise GenerationError(
                    f"length={length} split={name} wrote {writer.rows} rows, "
                    f"expected {expected[name]}"
                )
            _write_complete(
                directories[name], fingerprint, writer.rows, split_stats[name]
            )
    except Exception:
        for writer in writers.values():
            writer.abort()
        raise
    stats = _empty_stats()
    for name in expected:
        _add_stats(stats, split_stats[name])
    return {"length": length, "stats": stats, "reused": False}


def _remove_temps(directory: Path) -> None:
    for name in ("data.parquet.partial", "COMPLETE.partial"):
        path = directory / name
        if path.exists():
            path.unlink()


def _already_done(directory: Path, fingerprint: str, rows: int) -> bool:
    marker = directory / "COMPLETE"
    parquet = directory / "data.parquet"
    if not marker.is_file() or not parquet.is_file():
        return False
    payload = json.loads(marker.read_text(encoding="utf-8"))
    if payload.get("fingerprint") != fingerprint:
        raise ConfigError(f"{directory} was produced by a different job fingerprint")
    return int(payload.get("rows", -1)) == int(rows)


def _clear_incomplete(directory: Path, fingerprint: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "COMPLETE"
    if marker.is_file():
        payload = json.loads(marker.read_text(encoding="utf-8"))
        if payload.get("fingerprint") != fingerprint:
            raise ConfigError(
                f"{directory} was produced by a different job fingerprint"
            )
        marker.unlink()
    for name in ("data.parquet", "data.parquet.partial"):
        path = directory / name
        if path.exists():
            path.unlink()


def _write_complete(
    directory: Path, fingerprint: str, rows: int, stats: dict[str, Any]
) -> None:
    payload = {
        "fingerprint": fingerprint,
        "rows": int(rows),
        "stats": stats,
    }
    temporary = directory / "COMPLETE.partial"
    temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    temporary.replace(directory / "COMPLETE")


def _empty_stats() -> dict[str, Any]:
    return {
        "records": 0,
        "channels": {},
        "scenes": {},
        "noise_tiers": {},
        "mode_counts": {},
        "sine_components": 0,
        "oscillatory_components": 0,
        "pure_sine_records": 0,
        "grid_sines": 0,
        "offgrid_sines": 0,
    }


def _observe(metadata: dict[str, Any]) -> dict[str, Any]:
    stats = _empty_stats()
    stats["records"] = 1
    channel_key = str(int(metadata["num_channels"]))
    stats["channels"][channel_key] = 1
    scene = str(metadata["oscillation_scene"])
    stats["scenes"][scene] = 1
    tier = str(metadata["noise_tier"])
    stats["noise_tiers"][tier] = 1
    mode_key = str(int(metadata["num_modes"]))
    stats["mode_counts"][mode_key] = 1
    if metadata.get("pure_sine_record"):
        stats["pure_sine_records"] = 1
    for family, aligned in zip(
        metadata["families"], metadata["sine_grid_aligned"], strict=True
    ):
        if str(family).endswith("trend"):
            continue
        stats["oscillatory_components"] += 1
        if family == "sine":
            stats["sine_components"] += 1
            if aligned:
                stats["grid_sines"] += 1
            else:
                stats["offgrid_sines"] += 1
    return stats


def merge_length_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum length histograms in length order. Worker count is not an input."""

    total = _empty_stats()
    reused = 0
    for result in sorted(results, key=lambda item: int(item["length"])):
        _add_stats(total, result["stats"])
        reused += int(bool(result.get("reused")))
    total["reused_lengths"] = reused
    return total


def _add_stats(total: dict[str, Any], extra: dict[str, Any]) -> None:
    total["records"] += int(extra["records"])
    total["sine_components"] += int(extra["sine_components"])
    total["oscillatory_components"] += int(extra["oscillatory_components"])
    total["pure_sine_records"] += int(extra["pure_sine_records"])
    total["grid_sines"] += int(extra["grid_sines"])
    total["offgrid_sines"] += int(extra["offgrid_sines"])
    for key in ("channels", "scenes", "noise_tiers", "mode_counts"):
        bucket = total[key]
        for name, count in extra[key].items():
            bucket[str(name)] = int(bucket.get(str(name), 0)) + int(count)

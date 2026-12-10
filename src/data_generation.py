"""
Write an AMSDNN oracle-mask dataset.

The generator configuration describes one record. This script owns the length
grid, the channel distribution, the seeds, and the split assignment.

Run from the repository root:

python src/data_generation.py --samples-per-length 4 --lengths 512 528 544 --num-workers 1 --output-dir /tmp/amsdnn-smoke

python src/data_generation.py --samples-per-length 256 --output-dir dataset/amsdnn_mask --num-workers 4 --base-seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_MIN_LENGTH = 512
DEFAULT_MAX_LENGTH = 3072
DEFAULT_LENGTH_STEP = 16
DEFAULT_WORKERS = 4
DEFAULT_BASE_SEED = 42

from amsdnn.generator.config import AMSDNNGeneratorConfig, SCHEMA_VERSION
from amsdnn.generator.errors import ConfigError
from amsdnn.generator.job import (
    DEFAULT_SPLIT_WEIGHTS,
    SPLIT_NAMES,
    code_version,
    default_channel_probs,
    fingerprint,
    length_grid,
    split_counts,
    validate_channels,
)
from amsdnn.generator.worker import generate_length, merge_length_results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate AMSDNN mixtures and shared oracle masks."
    )
    parser.add_argument("--min-length", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--length-step", type=int, default=None)
    parser.add_argument("--lengths", type=int, nargs="+", default=None)
    parser.add_argument("--channel-counts", type=int, nargs="+", default=None)
    parser.add_argument("--channel-probs", default=None)
    parser.add_argument("--samples-per-length", type=int, required=True)
    parser.add_argument("--max-modes", type=int, default=None)
    parser.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--split-weights",
        default=",".join(str(weight) for weight in DEFAULT_SPLIT_WEIGHTS),
    )
    parser.add_argument("--only-split", choices=("train", "test"), default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def resolve_lengths(args: argparse.Namespace) -> list[int]:
    explicit = [args.min_length, args.max_length, args.length_step]
    if args.lengths is not None and any(value is not None for value in explicit):
        raise ConfigError("--lengths cannot be combined with length range arguments")
    if args.lengths is not None:
        lengths = [int(value) for value in args.lengths]
        if any(value <= 0 for value in lengths) or lengths != sorted(set(lengths)):
            raise ConfigError(
                "--lengths must be unique positive integers in ascending order"
            )
        return lengths
    return length_grid(
        DEFAULT_MIN_LENGTH if args.min_length is None else args.min_length,
        DEFAULT_MAX_LENGTH if args.max_length is None else args.max_length,
        DEFAULT_LENGTH_STEP if args.length_step is None else args.length_step,
    )


def resolve_channels(
    args: argparse.Namespace,
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    if args.channel_counts is None and args.channel_probs is None:
        counts = tuple(range(1, 33))
        return validate_channels(counts, default_channel_probs())
    if args.channel_counts is None or args.channel_probs is None:
        raise ConfigError(
            "changing the channel list requires --channel-probs, " "or the word uniform"
        )
    counts = tuple(int(value) for value in args.channel_counts)
    if str(args.channel_probs).strip().lower() == "uniform":
        probabilities = tuple(1.0 / len(counts) for _ in counts)
    else:
        probabilities = tuple(
            float(part) for part in str(args.channel_probs).split(",") if part.strip()
        )
    return validate_channels(counts, probabilities)


def resolve_weights(text: str) -> tuple[int, ...]:
    parts = [int(part) for part in str(text).split(",") if part.strip()]
    if len(parts) != len(SPLIT_NAMES):
        raise ConfigError(
            f"--split-weights must have {len(SPLIT_NAMES)} positive integers"
        )
    return tuple(parts)


def load_config(path: Path | None, max_modes: int | None) -> AMSDNNGeneratorConfig:
    if path is None:
        payload: dict[str, Any] = {}
    else:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ConfigError("--config must contain a JSON object")
    if max_modes is not None:
        payload = dict(payload)
        payload["max_modes"] = int(max_modes)
        payload["mode_count_probs"] = None
    return AMSDNNGeneratorConfig.from_dict(payload)


def assignment(
    args: argparse.Namespace, samples: int
) -> tuple[list[int], list[int] | None]:
    """Return per-split counts, and weights when the 8:1:1 path is used."""

    chosen = args.only_split
    if chosen is None:
        weights = resolve_weights(args.split_weights)
        return split_counts(samples, weights), list(weights)
    if chosen not in ("train", "test"):
        raise ConfigError("--only-split must be train or test")
    counts = [samples if name == chosen else 0 for name in SPLIT_NAMES]
    return counts, None


def manifest_directory(output_dir: Path, manifest: dict[str, Any]) -> Path:
    """Keep a single-split job's manifest beside that split, not at the root."""

    chosen = manifest.get("only_split")
    if chosen:
        return output_dir / str(chosen)
    return output_dir


def build_manifest(args: argparse.Namespace) -> dict[str, Any]:
    lengths = resolve_lengths(args)
    counts, probabilities = resolve_channels(args)
    config = load_config(args.config, args.max_modes)
    samples = int(args.samples_per_length)
    total = len(lengths) * samples
    if total > 2**32:
        raise ConfigError("the job has more than 2**32 records")
    split_rows, weights = assignment(args, samples)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generator_version": code_version(),
        "base_seed": int(args.base_seed),
        "samples_per_length": samples,
        "lengths": lengths,
        "channel_counts": list(counts),
        "channel_probs": list(probabilities),
        "split_names": list(SPLIT_NAMES),
        "split_weights": weights,
        "split_counts": split_rows,
        "only_split": args.only_split,
        "config": config.to_dict(),
    }
    manifest["fingerprint"] = fingerprint(
        {key: value for key, value in manifest.items() if key != "fingerprint"}
    )
    return manifest


def estimate(manifest: dict[str, Any], workers: int) -> dict[str, float]:
    config = manifest["config"]
    lengths = manifest["lengths"]
    samples = int(manifest["samples_per_length"])
    counts = manifest["channel_counts"]
    probabilities = manifest["channel_probs"]
    mean_channels = sum(
        float(channel) * float(probability)
        for channel, probability in zip(counts, probabilities, strict=True)
    )
    max_modes = int(config["max_modes"])
    mean_modes = 0.5 * (int(config["min_modes"]) + max_modes)
    mean_length = sum(lengths) / len(lengths)
    slots = mean_modes + 1.0
    bytes_per_record = (
        mean_channels * mean_length * 4.0 * (1.0 + slots)
        + (mean_length // 2.0 + 1.0) * slots * 4.0
    )
    worst_length = max(lengths)
    worst_record = 32 * worst_length * 4.0 * (1.0 + max_modes + 1.0)
    return {
        "mean_channels": mean_channels,
        "records": float(len(lengths) * samples),
        "uncompressed_bytes": bytes_per_record * len(lengths) * samples,
        "worker_buffer_bytes": worst_record * samples * max(workers, 1),
    }


def print_plan(manifest: dict[str, Any], workers: int) -> None:
    sizes = estimate(manifest, workers)
    lengths = manifest["lengths"]
    nonempty = sum(1 for count in manifest["split_counts"] if int(count) > 0)
    print(f"schema {manifest['schema_version']}  code {manifest['generator_version']}")
    print(
        f"lengths {len(lengths)}  first {lengths[0]}  last {lengths[-1]}  "
        f"samples_per_length {manifest['samples_per_length']}"
    )
    print("length list " + " ".join(str(value) for value in lengths))
    print(
        "channels "
        + " ".join(
            f"{channel}:{probability:.5f}"
            for channel, probability in zip(
                manifest["channel_counts"], manifest["channel_probs"], strict=True
            )
        )
    )
    print(
        "splits "
        + " ".join(
            f"{name}:{count}"
            for name, count in zip(
                manifest["split_names"], manifest["split_counts"], strict=True
            )
        )
    )
    print(
        f"records {int(sizes['records'])}  "
        f"shards {len(lengths) * nonempty}  "
        f"mean_channels {sizes['mean_channels']:.3f}"
    )
    print(
        f"uncompressed_bytes {sizes['uncompressed_bytes']:.0f}  "
        f"memory_budget_bytes_at_C32 {sizes['worker_buffer_bytes']:.0f}"
    )


def run_job(manifest: dict[str, Any], output_dir: Path, workers: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    book = manifest_directory(output_dir, manifest)
    book.mkdir(parents=True, exist_ok=True)
    manifest_path = book / "job_manifest.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("fingerprint") != manifest["fingerprint"]:
            raise ConfigError(
                "output directory already contains a different job fingerprint"
            )
    else:
        temporary = book / "job_manifest.json.partial"
        temporary.write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        temporary.replace(manifest_path)
    tasks = []
    for length_index, length in enumerate(manifest["lengths"]):
        tasks.append(
            {
                "output_dir": str(output_dir),
                "fingerprint": manifest["fingerprint"],
                "length": int(length),
                "length_index": int(length_index),
                "samples_per_length": int(manifest["samples_per_length"]),
                "base_seed": int(manifest["base_seed"]),
                "channel_counts": list(manifest["channel_counts"]),
                "channel_probs": list(manifest["channel_probs"]),
                "split_names": list(manifest["split_names"]),
                "split_counts": list(manifest["split_counts"]),
                "config": manifest["config"],
                "max_modes": None,
            }
        )
    tasks.sort(key=lambda task: -int(task["length"]))
    worker_count = max(1, min(int(workers), len(tasks)))
    if worker_count == 1:
        results = [generate_length(task) for task in tasks]
    else:
        os.environ["PYTHONPATH"] = (
            str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
        )
        import multiprocessing

        context = multiprocessing.get_context("spawn")
        with context.Pool(processes=worker_count) as pool:
            results = pool.map(generate_length, tasks)
    summary = merge_length_results(results)
    summary["fingerprint"] = manifest["fingerprint"]
    (book / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        f"finished records {summary['records']}  "
        f"reused_lengths {summary['reused_lengths']}"
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if type(args.num_workers) is not int or args.num_workers < 1:
        raise ConfigError("--num-workers must be a positive integer")
    manifest = build_manifest(args)
    print_plan(manifest, args.num_workers)
    if args.dry_run:
        return
    run_job(manifest, Path(args.output_dir), args.num_workers)


if __name__ == "__main__":
    try:
        main()
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)

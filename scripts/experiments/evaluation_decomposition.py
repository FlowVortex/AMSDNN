"""Experiment 1: quantitative comparison of signal decomposition.

Test mixtures come from ``AMSDNNDataGenerator``. One seeded stream draws every
sample, so every algorithm sees the same records. White noise is added with a
power ratio drawn uniformly from ``[0, max_noise_power_ratio]``. Scores are
computed on the clean modes, not on the noisy mixture.

The headline metric is the IDSD matched relative error, with one sign flip
allowed per mode and the Frobenius norm on the channel-time plane:

``E_mode = (1/K) min_π Σ_k ||û_π(k) − u_k||_F / ||u_k||_F``.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from amsdnn.generator.config import AMSDNNGeneratorConfig
from amsdnn.generator.errors import RetrySample
from amsdnn.generator.generator import AMSDNNDataGenerator
from amsdnn.generator.job import code_version
import utils

PROTOCOL = "decomp-v2"
MAX_SIGNAL_MODES = 6
MAX_NOISE_POWER_RATIO = 0.1
ALPHAS = (100, 500, 1000, 1500, 3000)
EEMD_TRIALS = 20
MEMD_MIN_CHANNELS = 3
MEMD_MAX_CHANNELS = 16
UNIVARIATE_METHODS = (
    "amsdnn",
    "emd",
    "eemd",
    "ewt",
    "vmd",
    "ovmd",
    "svmd",
    "lmd",
    "itd",
    "rrcnn",
    "idsd",
)
MULTIVARIATE_METHODS = ("amsdnn", "memd", "mvmd")
TUNED_METHODS = ("vmd", "svmd", "ovmd")
MVMD_ALPHA = 1000.0
DNN_METHODS = ("amsdnn", "idsd", "rrcnn")
MVMD_DEFAULT_SAMPLES = 512
SIGNAL_SLOTS = 6

COLUMNS = (
    "timestamp",
    "model",
    "checkpoint",
    "seed",
    "length",
    "num_modes",
    "num_channels",
    "num_samples",
    "noise_power_max",
    "generator_version",
    "protocol",
    "status",
    "e_mode",
    "e_mode_std",
    "per_mode_e_mode",
    "mse",
    "mae",
    "nmse",
    "rmse",
    "r_square",
    "pearson",
    "mix_mse",
    "mix_mae",
    "mix_nmse",
    "n_failed",
    "n_scored",
    "mean_noise_ratio",
    "seconds_per_sample",
    "alphas",
    "alpha_counts",
    "mean_best_alpha",
    "note",
)


def evaluation_generator_config() -> AMSDNNGeneratorConfig:
    """Return the generator used for this protocol: no trend and no built-in noise."""

    return AMSDNNGeneratorConfig(
        trend_probability=0.0,
        noise_tier_probs={"absent": 1.0, "high": 0.0, "mid": 0.0, "low": 0.0},
        min_modes=1,
        max_modes=MAX_SIGNAL_MODES,
    )


def add_power_ratio_noise(
    rng: np.random.RandomState,
    clean: np.ndarray,
    max_power_ratio: float,
) -> tuple[np.ndarray, float]:
    """Add Gaussian noise whose power is ``U[0, max_power_ratio]`` of ``clean``."""

    ratio = float(rng.uniform(0.0, float(max_power_ratio)))
    mixture = np.array(clean, dtype=np.float64, copy=True)
    if ratio <= 0.0:
        return mixture, 0.0
    for channel in range(int(mixture.shape[0])):
        power = float(np.mean(np.square(clean[channel])))
        if power <= 0.0:
            continue
        mixture[channel] = clean[channel] + rng.normal(
            0.0, math.sqrt(ratio * power), size=int(mixture.shape[-1])
        )
    return mixture, ratio


def generate_dataset(
    num_samples: int,
    length: int,
    num_modes: int,
    num_channels: int,
    seed: int,
    max_noise_power_ratio: float = MAX_NOISE_POWER_RATIO,
) -> list[dict]:
    """Draw ``num_samples`` records from one seeded AMSDNN generator."""

    generator = AMSDNNDataGenerator(evaluation_generator_config())
    rng = np.random.RandomState(int(seed))
    records = []
    for _sample in range(int(num_samples)):
        sample = None
        last_error = "no attempt was made"
        for _try in range(32):
            try:
                sample = generator.generate(
                    rng,
                    length=int(length),
                    num_channels=int(num_channels),
                    num_modes=int(num_modes),
                )
                if sample["metadata"].get("trend_family"):
                    raise RetrySample("test records must not contain a trend")
                break
            except RetrySample as exc:
                last_error = exc.reason
                sample = None
        if sample is None:
            raise RuntimeError(f"failed to draw a test record: {last_error}")
        waves = np.asarray(
            sample["components"][:, : int(num_modes), :], dtype=np.float64
        )
        if waves.shape != (int(num_channels), int(num_modes), int(length)):
            raise RuntimeError(
                f"component shape {waves.shape} does not match "
                f"[{num_channels}, {num_modes}, {length}]"
            )
        components = np.transpose(waves, (1, 0, 2))
        clean = components.sum(axis=0)
        mixture, ratio = add_power_ratio_noise(rng, clean, max_noise_power_ratio)
        records.append(
            {
                "mixture": mixture,
                "components": components,
                "clean": clean,
                "noise_ratio": ratio,
                "sampling_rate": float(sample["metadata"]["sampling_rate"]),
                "num_modes": int(num_modes),
            }
        )
    return records


def match_modes(
    truth: np.ndarray, estimate: np.ndarray
) -> dict[str, np.ndarray | float | list[float]]:
    """Match estimated modes to the ground truth and align their signs.

    ``truth`` and ``estimate`` have shape ``(modes, channels, time)``. Extra
    estimated modes are left unmatched. Missing modes are filled with zeros,
    which scores 1 on a nonzero true mode.
    """

    truth = np.asarray(truth, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    if truth.ndim != 3 or estimate.ndim != 3:
        raise ValueError("truth and estimate must have shape (modes, channels, time)")
    if truth.shape[1] != estimate.shape[1]:
        raise ValueError("truth and estimate have different channel counts")
    length = min(int(truth.shape[-1]), int(estimate.shape[-1]))
    truth = truth[..., :length]
    estimate = estimate[..., :length]
    count = int(truth.shape[0])
    if estimate.shape[0] < count:
        pad = np.zeros(
            (count - int(estimate.shape[0]),) + estimate.shape[1:], dtype=np.float64
        )
        estimate = np.concatenate([estimate, pad], axis=0)
    true_flat = truth.reshape(count, -1)
    est_flat = estimate.reshape(int(estimate.shape[0]), -1)
    true_norm = np.linalg.norm(true_flat, axis=1)
    est_norm = np.linalg.norm(est_flat, axis=1)
    safe_norm = np.maximum(true_norm, 1e-12)
    positive = np.linalg.norm(true_flat[:, None, :] - est_flat[None, :, :], axis=2)
    negative = np.linalg.norm(true_flat[:, None, :] + est_flat[None, :, :], axis=2)
    cost = np.minimum(positive, negative) / safe_norm[:, None]
    tiny = true_norm <= 1e-12
    if np.any(tiny):
        cost[tiny, :] = np.where(est_norm[None, :] <= 1e-12, 0.0, 1.0)
    rows, cols = linear_sum_assignment(cost)
    aligned = np.zeros_like(truth)
    per_mode = np.ones(count, dtype=np.float64)
    signs = np.ones(count, dtype=np.float64)
    used = set()
    for row, col in zip(rows, cols):
        row_i = int(row)
        col_i = int(col)
        if row_i >= count or col_i in used:
            continue
        used.add(col_i)
        per_mode[row_i] = float(cost[row_i, col_i])
        if float(negative[row_i, col_i]) < float(positive[row_i, col_i]):
            aligned[row_i] = -estimate[col_i]
            signs[row_i] = -1.0
        else:
            aligned[row_i] = estimate[col_i]
    return {
        "aligned": aligned,
        "mean": float(np.mean(per_mode)),
        "per_mode": per_mode.tolist(),
        "signs": signs,
    }


def reconstruction_metrics(truth: np.ndarray, aligned: np.ndarray) -> dict[str, float]:
    """Return MSE, MAE, NMSE, RMSE, R², Pearson r, and mixture errors."""

    truth = np.asarray(truth, dtype=np.float64)
    aligned = np.asarray(aligned, dtype=np.float64)
    error = aligned - truth
    mse = float(np.mean(np.square(error)))
    mae = float(np.mean(np.abs(error)))
    energy = float(np.sum(np.square(truth)))
    nmse = float(np.sum(np.square(error)) / max(energy, 1e-12))
    rmse = math.sqrt(max(mse, 0.0))
    residual = float(np.sum(np.square(error)))
    centered = truth - float(np.mean(truth))
    total = float(np.sum(np.square(centered)))
    r_square = 1.0 - residual / total if total > 1e-12 else 1.0
    true_flat = truth.reshape(-1)
    est_flat = aligned.reshape(-1)
    true_std = float(np.std(true_flat))
    est_std = float(np.std(est_flat))
    if true_std <= 1e-12 or est_std <= 1e-12:
        pearson = 0.0
    else:
        pearson = float(np.corrcoef(true_flat, est_flat)[0, 1])
    mix_true = truth.sum(axis=0)
    mix_est = aligned.sum(axis=0)
    mix_error = mix_est - mix_true
    mix_energy = float(np.sum(np.square(mix_true)))
    return {
        "mse": mse,
        "mae": mae,
        "nmse": nmse,
        "rmse": rmse,
        "r_square": r_square,
        "pearson": pearson,
        "mix_mse": float(np.mean(np.square(mix_error))),
        "mix_mae": float(np.mean(np.abs(mix_error))),
        "mix_nmse": float(np.sum(np.square(mix_error)) / max(mix_energy, 1e-12)),
    }


def score_estimate(truth: np.ndarray, estimate: np.ndarray) -> dict:
    """Match, align signs, and return the full metric dictionary."""

    matched = match_modes(truth, estimate)
    metrics = reconstruction_metrics(truth, matched["aligned"])
    metrics["mean"] = float(matched["mean"])
    metrics["per_mode"] = [float(value) for value in matched["per_mode"]]
    metrics["failed"] = False
    metrics["alpha"] = None
    metrics["error"] = ""
    return metrics


def _failed_score(num_modes: int, message: str) -> dict:
    blank = {
        "mean": 1.0,
        "per_mode": [1.0] * int(num_modes),
        "mse": 1.0,
        "mae": 1.0,
        "nmse": 1.0,
        "rmse": 1.0,
        "r_square": 0.0,
        "pearson": 0.0,
        "mix_mse": 1.0,
        "mix_mae": 1.0,
        "mix_nmse": 1.0,
        "failed": True,
        "alpha": None,
        "error": message,
    }
    return blank


def _fit_time(modes: np.ndarray, length: int) -> np.ndarray:
    current = int(modes.shape[-1])
    if current == int(length):
        return modes
    if current > int(length):
        return modes[..., : int(length)]
    pad = int(length) - current
    return np.pad(modes, [(0, 0)] * (modes.ndim - 1) + [(0, pad)], mode="edge")


def _univariate_modes(imfs: np.ndarray, length: int) -> np.ndarray:
    if isinstance(imfs, tuple):
        imfs = imfs[0]
    values = np.asarray(imfs, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2:
        raise ValueError(f"expected a univariate mode matrix, got shape {values.shape}")
    if values.shape[-1] != int(length) and values.shape[0] == int(length):
        values = values.T
    values = _fit_time(values, length)
    return values[:, None, :]


def _mvmd_modes(imfs: np.ndarray, mixture: np.ndarray) -> np.ndarray:
    if isinstance(imfs, tuple):
        imfs = imfs[0]
    values = np.asarray(imfs, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError(f"expected MVMD modes of rank 3, got shape {values.shape}")
    channels = int(mixture.shape[0])
    length = int(mixture.shape[-1])
    if values.shape[1] == channels and values.shape[-1] != channels:
        values = np.transpose(values, (0, 2, 1))
    if values.shape[-1] != channels and values.shape[1] == channels:
        values = np.transpose(values, (0, 2, 1))
    modes = np.transpose(values, (0, 2, 1))
    modes = _fit_time(modes, length)
    shifted = np.fft.fftshift(modes, axes=1)

    def _error(candidate: np.ndarray) -> float:
        return float(np.linalg.norm(candidate.sum(axis=0) - mixture))

    if _error(shifted) < _error(modes):
        return shifted
    return modes


def _memd_modes(imfs: np.ndarray, length: int) -> np.ndarray:
    values = np.asarray(imfs, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError(f"expected MEMD modes of rank 3, got shape {values.shape}")
    modes = np.transpose(values, (0, 2, 1))
    return _fit_time(modes, length)


def _run_method(
    method: str,
    mixture: np.ndarray,
    num_modes: int,
    alpha: float | None,
    seed: int,
    sampling_rate: float,
) -> np.ndarray:
    import pysdkit

    signal = np.asarray(mixture, dtype=np.float64)
    channels, length = signal.shape
    count = int(num_modes)
    if method == "emd":
        modes = pysdkit.EMD(max_imfs=count).fit_transform(signal[0])
        return _univariate_modes(modes, length)
    if method == "eemd":
        model = pysdkit.EEMD(
            max_imfs=count,
            trials=EEMD_TRIALS,
            parallel=False,
            random_seed=int(seed),
        )
        modes = model.fit_transform(signal[0], progress=False)
        return _univariate_modes(modes, length)
    if method == "ewt":
        modes = pysdkit.EWT(K=count, completion=1).fit_transform(signal[0])
        return _univariate_modes(modes, length)
    if method == "vmd":
        model = pysdkit.VMD(
            alpha=int(alpha),
            K=count,
            tau=0.0,
            init="uniform",
            DC=False,
            max_iter=500,
            store_history=False,
        )
        return _univariate_modes(model.fit_transform(signal[0]), length)
    if method == "ovmd":
        model = pysdkit.OVMD(
            alpha=100.0 if alpha is None else float(alpha),
            K=count,
            tau=0.0,
            tol=1e-5,
            max_iter=500,
        )
        return _univariate_modes(model.fit_transform(signal[0]), length)
    if method == "svmd":
        model = pysdkit.SVMD(
            max_alpha=float(alpha),
            tau=0.0,
            max_modes=count,
            max_iter=300,
            random_seed=int(seed),
        )
        return _univariate_modes(model.fit_transform(signal[0]), length)
    if method == "lmd":
        modes = pysdkit.LMD(K=count).fit_transform(signal[0], K=count)
        return _univariate_modes(modes, length)
    if method == "itd":
        modes = pysdkit.ITD(N_max=count).fit_transform(signal[0])
        return _univariate_modes(modes, length)
    if method == "mvmd":
        model = pysdkit.MVMD(
            alpha=float(MVMD_ALPHA if alpha is None else alpha),
            K=count,
            tau=0.0,
            init="uniform",
            DC=False,
            tol=1e-7,
            max_iter=100,
        )
        return _mvmd_modes(model.fit_transform(signal), signal)
    if method == "memd":
        if not MEMD_MIN_CHANNELS <= channels <= MEMD_MAX_CHANNELS:
            raise ValueError(
                f"MEMD accepts {MEMD_MIN_CHANNELS} to {MEMD_MAX_CHANNELS} channels, "
                f"got {channels}"
            )
        return _memd_modes(pysdkit.MEMD().fit_transform(signal), length)
    raise ValueError(f"unknown method {method}")


def _evaluate_task(task: dict) -> dict:
    method = str(task["method"])
    mixture = np.asarray(task["mixture"], dtype=np.float64)
    components = np.asarray(task["components"], dtype=np.float64)
    seed = int(task["seed"]) + int(task["index"])
    sampling_rate = float(task["sampling_rate"])
    num_modes = int(components.shape[0])
    alphas = list(task["alphas"])
    started = time.perf_counter()
    try:
        if method in TUNED_METHODS:
            best = None
            errors = []
            for alpha in alphas:
                try:
                    modes = _run_method(
                        method, mixture, num_modes, float(alpha), seed, sampling_rate
                    )
                    score = score_estimate(components, modes)
                except Exception as exc:
                    errors.append(f"alpha={alpha}: {exc}")
                    continue
                if best is None or float(score["mean"]) < float(best["mean"]):
                    best = score
                    best["alpha"] = float(alpha)
            if best is None:
                failed = _failed_score(
                    num_modes, "; ".join(errors) or "no alpha succeeded"
                )
                failed["index"] = int(task["index"])
                failed["seconds"] = time.perf_counter() - started
                return failed
            best["index"] = int(task["index"])
            best["seconds"] = time.perf_counter() - started
            return best
        modes = _run_method(method, mixture, num_modes, None, seed, sampling_rate)
        score = score_estimate(components, modes)
        score["index"] = int(task["index"])
        score["seconds"] = time.perf_counter() - started
        return score
    except Exception as exc:
        failed = _failed_score(num_modes, str(exc))
        failed["index"] = int(task["index"])
        failed["seconds"] = time.perf_counter() - started
        return failed


def _score_amsdnn(
    records: list[dict],
    checkpoint: str,
    batch_size: int,
) -> list[dict]:
    from amsdnn.pipeline import AMSDNNPipeline

    pipeline = AMSDNNPipeline.from_pretrained(checkpoint)
    sampling_rate = float(records[0]["sampling_rate"])
    channels = int(records[0]["mixture"].shape[0])
    chunk = max(1, int(batch_size) // max(channels, 1))
    scores: list[dict] = []
    progress = tqdm(total=len(records), desc="amsdnn")
    started = time.perf_counter()
    for start in range(0, len(records), chunk):
        group = records[start : start + chunk]
        try:
            batch = np.stack([item["mixture"] for item in group], axis=0)
            output = pipeline.fit_transform(
                batch,
                sampling_rate=sampling_rate,
                batch_size=int(batch_size),
            )
            imfs = np.asarray(output.imfs, dtype=np.float64)
            if imfs.ndim != 4:
                raise ValueError(
                    f"expected AMSDNN imfs of rank 4, got shape {imfs.shape}"
                )
            estimates = np.transpose(imfs[..., :SIGNAL_SLOTS], (0, 3, 1, 2))
            for item, estimate in zip(group, estimates):
                try:
                    score = score_estimate(item["components"], estimate)
                    scores.append(score)
                except Exception as exc:
                    scores.append(_failed_score(item["components"].shape[0], str(exc)))
        except Exception as exc:
            for item in group:
                scores.append(_failed_score(item["components"].shape[0], str(exc)))
        progress.update(len(group))
    progress.close()
    elapsed = (time.perf_counter() - started) / max(len(records), 1)
    for score in scores:
        score["seconds"] = elapsed
    return scores


def _score_idsd(
    records: list[dict],
    checkpoint: str,
    batch_size: int,
) -> list[dict]:
    import decomp_dnn

    length = int(records[0]["mixture"].shape[-1])
    model = decomp_dnn.load_idsd(checkpoint, length=length)
    mixtures = np.stack([item["mixture"] for item in records], axis=0)
    started = time.perf_counter()
    modes = decomp_dnn.predict_idsd(
        model,
        mixtures,
        int(records[0]["components"].shape[0]),
        batch_size=int(batch_size),
    )
    elapsed = (time.perf_counter() - started) / max(len(records), 1)
    scores = []
    for item, estimate in zip(records, modes):
        try:
            score = score_estimate(item["components"], estimate[:, None, :])
        except Exception as exc:
            score = _failed_score(item["components"].shape[0], str(exc))
        score["seconds"] = elapsed
        scores.append(score)
    return scores


def _score_rrcnn(records: list[dict], checkpoint: str) -> list[dict]:
    import decomp_dnn

    length = int(records[0]["mixture"].shape[-1])
    model = decomp_dnn.load_rrcnn(checkpoint, length=length)
    mixtures = np.stack([item["mixture"] for item in records], axis=0)
    started = time.perf_counter()
    modes = decomp_dnn.predict_rrcnn(
        model, mixtures, int(records[0]["components"].shape[0])
    )
    elapsed = (time.perf_counter() - started) / max(len(records), 1)
    scores = []
    for item, estimate in zip(records, modes):
        try:
            score = score_estimate(item["components"], estimate[:, None, :])
        except Exception as exc:
            score = _failed_score(item["components"].shape[0], str(exc))
        score["seconds"] = elapsed
        scores.append(score)
    return scores


def _summarize(scores: list[dict], alphas: tuple[float, ...]) -> dict[str, str]:
    valid = [item for item in scores if not item["failed"]]
    failed = [item for item in scores if item["failed"]]
    if not valid:
        note = ""
        if failed:
            note = "first error: " + str(failed[0]["error"]).replace("\n", " ")[:300]
        return {
            "e_mode": "",
            "e_mode_std": "",
            "per_mode_e_mode": "",
            "mse": "",
            "mae": "",
            "nmse": "",
            "rmse": "",
            "r_square": "",
            "pearson": "",
            "mix_mse": "",
            "mix_mae": "",
            "mix_nmse": "",
            "n_failed": str(len(failed)),
            "n_scored": "0",
            "seconds_per_sample": "",
            "alpha_counts": "",
            "mean_best_alpha": "",
            "note": note,
            "status": "failed",
        }
    means = np.asarray([float(item["mean"]) for item in valid], dtype=np.float64)
    per_mode = np.mean(
        np.asarray([item["per_mode"] for item in valid], dtype=np.float64), axis=0
    )
    chosen = [float(item["alpha"]) for item in valid if item["alpha"] is not None]
    counts = []
    for alpha in alphas:
        counts.append(sum(1 for value in chosen if abs(value - float(alpha)) < 1e-9))
    note = ""
    if failed:
        note = "first error: " + str(failed[0]["error"]).replace("\n", " ")[:300]
    seconds = np.asarray(
        [float(item.get("seconds", 0.0)) for item in scores], dtype=np.float64
    )

    def _mean(name: str) -> str:
        return f"{float(np.mean([item[name] for item in valid])):.6f}"

    return {
        "e_mode": f"{float(np.mean(means)):.6f}",
        "e_mode_std": f"{float(np.std(means)):.6f}",
        "per_mode_e_mode": ",".join(f"{float(value):.6f}" for value in per_mode),
        "mse": _mean("mse"),
        "mae": _mean("mae"),
        "nmse": _mean("nmse"),
        "rmse": _mean("rmse"),
        "r_square": _mean("r_square"),
        "pearson": _mean("pearson"),
        "mix_mse": _mean("mix_mse"),
        "mix_mae": _mean("mix_mae"),
        "mix_nmse": _mean("mix_nmse"),
        "n_failed": str(len(failed)),
        "n_scored": str(len(valid)),
        "seconds_per_sample": f"{float(np.mean(seconds)):.6f}",
        "alpha_counts": ",".join(str(count) for count in counts) if alphas else "",
        "mean_best_alpha": f"{float(np.mean(chosen)):.6f}" if chosen else "",
        "note": note,
        "status": "ok",
    }


def _alpha_text(method: str) -> str:
    if method not in TUNED_METHODS:
        return ""
    return ",".join(str(int(alpha)) for alpha in ALPHAS)


def experiment_key(
    model: str,
    checkpoint: str,
    seed: int,
    length: int,
    num_modes: int,
    num_channels: int,
    num_samples: int,
    noise_power_max: float,
    generator_version: str,
    alphas: str,
) -> tuple[str, ...]:
    """Identity of one finished algorithm configuration."""

    return (
        str(model),
        str(checkpoint),
        str(int(seed)),
        str(int(length)),
        str(int(num_modes)),
        str(int(num_channels)),
        str(int(num_samples)),
        f"{float(noise_power_max):.6g}",
        str(generator_version),
        PROTOCOL,
        str(alphas),
    )


def _key_from_row(row: dict[str, str]) -> tuple[str, ...] | None:
    try:
        return experiment_key(
            row["model"],
            row.get("checkpoint", ""),
            int(row["seed"]),
            int(row["length"]),
            int(row["num_modes"]),
            int(row["num_channels"]),
            int(row["num_samples"]),
            float(row["noise_power_max"]),
            row["generator_version"],
            row.get("alphas", ""),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _base_row(args: argparse.Namespace, method: str, checkpoint: str) -> dict[str, str]:
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": method,
        "checkpoint": checkpoint,
        "seed": str(int(args.seed)),
        "length": str(int(args.length)),
        "num_modes": str(int(args.num_modes)),
        "num_channels": str(int(args.num_channels)),
        "num_samples": str(int(args.num_samples)),
        "noise_power_max": f"{float(args.noise_power_max):.6g}",
        "generator_version": code_version(),
        "protocol": PROTOCOL,
        "status": "",
        "e_mode": "",
        "e_mode_std": "",
        "per_mode_e_mode": "",
        "mse": "",
        "mae": "",
        "nmse": "",
        "rmse": "",
        "r_square": "",
        "pearson": "",
        "mix_mse": "",
        "mix_mae": "",
        "mix_nmse": "",
        "n_failed": "",
        "n_scored": "",
        "mean_noise_ratio": "",
        "seconds_per_sample": "",
        "alphas": _alpha_text(method),
        "alpha_counts": "",
        "mean_best_alpha": "",
        "note": "",
    }


def _memd_supported(num_channels: int) -> bool:
    return MEMD_MIN_CHANNELS <= int(num_channels) <= MEMD_MAX_CHANNELS


def _limit_worker_threads() -> None:
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"


def _run_classical(
    method: str,
    records: list[dict],
    seed: int,
    workers: int,
) -> list[dict]:
    alphas = list(ALPHAS) if method in TUNED_METHODS else []
    tasks = [
        {
            "method": method,
            "mixture": item["mixture"],
            "components": item["components"],
            "sampling_rate": float(item["sampling_rate"]),
            "alphas": alphas,
            "seed": int(seed),
            "index": index,
        }
        for index, item in enumerate(records)
    ]
    if int(workers) <= 1:
        return [_evaluate_task(task) for task in tqdm(tasks, desc=method)]
    _limit_worker_threads()
    context = multiprocessing.get_context("spawn")
    scores = []
    with context.Pool(processes=int(workers)) as pool:
        progress = tqdm(total=len(tasks), desc=method)
        for score in pool.imap(_evaluate_task, tasks):
            scores.append(score)
            progress.update(1)
            valid = [item["mean"] for item in scores if not item["failed"]]
            if valid:
                progress.set_postfix(e_mode=f"{np.mean(valid):.4f}")
        progress.close()
    order = [int(item["index"]) for item in scores]
    if order != list(range(len(scores))):
        ranked = {int(item["index"]): item for item in scores}
        scores = [ranked[index] for index in range(len(scores))]
    return scores


def _print_summary(method: str, row: dict[str, str]) -> None:
    if row["status"] == "ok":
        print(
            f"{method}: E_mode={row['e_mode']}  std={row['e_mode_std']}  "
            f"NMSE={row['nmse']}  R2={row['r_square']}  failed={row['n_failed']}"
        )
        return
    print(f"{method}: status={row['status']}  {row['note']}")


def _method_checkpoint(args: argparse.Namespace, method: str) -> str:
    if method == "amsdnn":
        return str(Path(args.checkpoint).resolve()) if args.checkpoint else ""
    if method == "idsd":
        return str(Path(args.idsd_checkpoint).resolve())
    if method == "rrcnn":
        return str(Path(args.rrcnn_checkpoint).resolve())
    return ""


def default_methods(num_channels: int) -> tuple[str, ...]:
    """Return the algorithm set for a channel count."""

    if int(num_channels) <= 1:
        return UNIVARIATE_METHODS
    return MULTIVARIATE_METHODS


def run_experiment(args: argparse.Namespace) -> None:
    """Generate one dataset and score every requested algorithm."""

    methods = tuple(args.methods)
    output = Path(args.output)
    generator_version = code_version()
    print(
        f"Generating {args.num_samples} records  "
        f"length={args.length}  modes={args.num_modes}  "
        f"channels={args.num_channels}  seed={args.seed}  "
        f"noise_power<= {args.noise_power_max}"
    )
    records = generate_dataset(
        args.num_samples,
        args.length,
        args.num_modes,
        args.num_channels,
        args.seed,
        args.noise_power_max,
    )
    mean_noise = float(np.mean([item["noise_ratio"] for item in records]))
    done = utils.completed_keys(output, _key_from_row)
    for method in methods:
        checkpoint = _method_checkpoint(args, method)
        key = experiment_key(
            method,
            checkpoint,
            args.seed,
            args.length,
            args.num_modes,
            args.num_channels,
            args.num_samples,
            args.noise_power_max,
            generator_version,
            _alpha_text(method),
        )
        if key in done:
            print(f"{method}: already recorded, skipping")
            continue
        row = _base_row(args, method, checkpoint)
        row["generator_version"] = generator_version
        row["mean_noise_ratio"] = f"{mean_noise:.6f}"
        if method == "memd" and not _memd_supported(args.num_channels):
            row["status"] = "unsupported"
            row["note"] = (
                f"MEMD accepts {MEMD_MIN_CHANNELS} to {MEMD_MAX_CHANNELS} channels"
            )
        elif method == "amsdnn":
            scores = _score_amsdnn(records, checkpoint, args.batch_size)
            row["timestamp"] = datetime.now().isoformat(timespec="seconds")
            row.update(_summarize(scores, ()))
        elif method == "idsd":
            scores = _score_idsd(records, checkpoint, args.batch_size)
            row["timestamp"] = datetime.now().isoformat(timespec="seconds")
            row.update(_summarize(scores, ()))
        elif method == "rrcnn":
            scores = _score_rrcnn(records, checkpoint)
            row["timestamp"] = datetime.now().isoformat(timespec="seconds")
            row.update(_summarize(scores, ()))
        else:
            scores = _run_classical(method, records, args.seed, args.num_workers)
            row["timestamp"] = datetime.now().isoformat(timespec="seconds")
            alphas = ALPHAS if method in TUNED_METHODS else ()
            row.update(_summarize(scores, alphas))
        if utils.append_csv_row(output, COLUMNS, row, key, _key_from_row):
            _print_summary(method, row)
        else:
            print(f"{method}: recorded by another process, skipping the write")
        done.add(key)


def train_baselines(args: argparse.Namespace) -> None:
    """Train IDSD and RRCNN+ on the AMSDNN generator."""

    import decomp_dnn

    print("Training IDSD")
    decomp_dnn.train_idsd(
        output_dir=(
            Path(args.idsd_checkpoint).parent
            if args.idsd_checkpoint.endswith(".pt")
            else args.idsd_checkpoint
        ),
        length=int(args.length),
        seed=int(args.seed),
        max_noise_power_ratio=float(args.noise_power_max),
        n_epochs=int(args.idsd_epochs),
        force=bool(args.force_train),
    )
    print("Training RRCNN+")
    decomp_dnn.train_rrcnn(
        output_dir=(
            Path(args.rrcnn_checkpoint).parent
            if args.rrcnn_checkpoint.endswith(".pt")
            else args.rrcnn_checkpoint
        ),
        length=int(args.length),
        seed=int(args.seed),
        max_noise_power_ratio=float(args.noise_power_max),
        n_epochs=int(args.rrcnn_epochs),
        force=bool(args.force_train),
    )


def _parse_methods(text: str | None, num_channels: int) -> tuple[str, ...]:
    if text is None or text.strip() == "":
        return default_methods(num_channels)
    methods = tuple(part.strip().lower() for part in text.split(",") if part.strip())
    known = set(UNIVARIATE_METHODS + MULTIVARIATE_METHODS)
    unknown = [name for name in methods if name not in known]
    if unknown:
        raise SystemExit("unknown methods: " + ", ".join(unknown))
    if not methods:
        raise SystemExit("at least one method is required")
    return methods


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 1: matched relative-error decomposition benchmark."
    )
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--idsd-checkpoint",
        default=str(
            ROOT
            / "results"
            / "evaluation_decomposition_models"
            / "idsd"
            / "best_model.pt"
        ),
    )
    parser.add_argument(
        "--rrcnn-checkpoint",
        default=str(
            ROOT
            / "results"
            / "evaluation_decomposition_models"
            / "rrcnn"
            / "best_model.pt"
        ),
    )
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--num-modes", type=int, default=2)
    parser.add_argument("--num-channels", type=int, default=1)
    parser.add_argument("--num-samples", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=32)
    parser.add_argument("--methods", default=None)
    parser.add_argument(
        "--output",
        default=str(ROOT / "results" / "evaluation_decomposition.csv"),
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--noise-power-max",
        type=float,
        default=MAX_NOISE_POWER_RATIO,
    )
    parser.add_argument("--train-dnn", action="store_true")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--idsd-epochs", type=int, default=500)
    parser.add_argument("--rrcnn-epochs", type=int, default=60)
    args = parser.parse_args(argv)
    if args.length < 16:
        raise SystemExit("length must be at least 16")
    if not 1 <= args.num_modes <= MAX_SIGNAL_MODES:
        raise SystemExit(f"num-modes must lie in [1, {MAX_SIGNAL_MODES}]")
    if args.num_channels < 1:
        raise SystemExit("num-channels must be positive")
    if args.num_samples < 1:
        raise SystemExit("num-samples must be positive")
    if args.num_workers < 1:
        raise SystemExit("num-workers must be positive")
    if args.batch_size < 1:
        raise SystemExit("batch-size must be positive")
    if not 0.0 <= args.noise_power_max <= 1.0:
        raise SystemExit("noise-power-max must lie in [0, 1]")
    args.methods = _parse_methods(args.methods, args.num_channels)
    single_channel = {
        "emd",
        "eemd",
        "ewt",
        "vmd",
        "ovmd",
        "svmd",
        "lmd",
        "itd",
        "rrcnn",
        "idsd",
    }
    if args.num_channels != 1:
        blocked = [name for name in args.methods if name in single_channel]
        if blocked:
            raise SystemExit(
                "These methods take one channel: "
                + ", ".join(blocked)
                + ". Multi-channel records use amsdnn, memd, and mvmd."
            )
    if args.train_dnn:
        return args
    if "amsdnn" in args.methods:
        if not args.checkpoint:
            raise SystemExit("AMSDNN requires --checkpoint")
        if not Path(args.checkpoint).exists():
            raise SystemExit(f"checkpoint not found: {args.checkpoint}")
    if "idsd" in args.methods and not Path(args.idsd_checkpoint).exists():
        raise SystemExit(
            f"IDSD checkpoint not found: {args.idsd_checkpoint}. "
            "Run with --train-dnn first."
        )
    if "rrcnn" in args.methods and not Path(args.rrcnn_checkpoint).exists():
        raise SystemExit(
            f"RRCNN checkpoint not found: {args.rrcnn_checkpoint}. "
            "Run with --train-dnn first."
        )
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.train_dnn:
        train_baselines(args)
        return
    run_experiment(args)


if __name__ == "__main__":
    main()

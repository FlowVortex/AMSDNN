"""Small checks for the AMSDNN shared-mask generator and its batch entry.

The 161-length job is planned here and is not executed.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from amsdnn.generator import (
    AMSDNNDataGenerator,
    AMSDNNGeneratorConfig,
    ConfigError,
    GenerationError,
    PACKAGED_GENERATOR_CONFIG,
    draw_record,
)
from amsdnn.generator.config import SCHEMA_VERSION
from amsdnn.generator.job import (
    default_channel_probs,
    length_grid,
    sample_seed,
    split_counts,
    split_for_index,
)
from amsdnn.generator.oracle import project_simplex, shared_oracle_masks
from amsdnn.generator.schema import (
    collate_records,
    expand_record,
    read_records,
    write_parquet,
    record_row,
)
import data_generation

ROOT = Path(__file__).resolve().parents[3]
PYTHON = sys.executable
ABSENT = {"absent": 1.0, "high": 0.0, "mid": 0.0, "low": 0.0}
HIGH = {"absent": 0.0, "high": 1.0, "mid": 0.0, "low": 0.0}
MID = {"absent": 0.0, "high": 0.0, "mid": 1.0, "low": 0.0}
LOW = {"absent": 0.0, "high": 0.0, "mid": 0.0, "low": 1.0}
WHITE = {"gaussian_white": 1.0, "pink": 0.0, "colored": 0.0}
PINK = {"gaussian_white": 0.0, "pink": 1.0, "colored": 0.0}
COLORED = {"gaussian_white": 0.0, "pink": 0.0, "colored": 1.0}


def _generator(**kwargs) -> AMSDNNDataGenerator:
    # Keep the older family draws unless a test asks for the piecewise waves.
    kwargs.setdefault("sawtooth_probability", 0.0)
    kwargs.setdefault("triangle_probability", 0.0)
    return AMSDNNDataGenerator(AMSDNNGeneratorConfig(**kwargs))


def _one(generator, seed, **kwargs):
    return generator.generate(np.random.RandomState(seed), **kwargs)


def _scores(mixture, components):
    signal = np.asarray(mixture, dtype=np.float64)
    parts = np.asarray(components, dtype=np.float64)
    spectrum_x = np.fft.rfft(signal, axis=-1, norm="ortho")
    spectrum_v = np.fft.rfft(parts, axis=-1, norm="ortho")
    energy = np.sum(np.abs(spectrum_x) ** 2, axis=0)
    product = spectrum_v * np.conj(spectrum_x)[:, None, :]
    numerator = np.sum(np.real(product), axis=0).T
    return energy, numerator


def _assert_kkt(scores, projected, atol=1e-6):
    values = np.asarray(scores, dtype=np.float64)
    weights = np.asarray(projected, dtype=np.float64)
    assert np.all(weights >= -atol)
    if abs(float(weights.sum()) - 1.0) > atol:
        raise AssertionError(f"mask weights sum to {float(weights.sum())}")
    support = weights > 1e-8
    tau = (values[support] - weights[support]).mean()
    assert np.allclose(values[support] - weights[support], tau, atol=1e-5)
    if np.any(~support):
        assert np.all(values[~support] <= tau + 1e-5)


def _assert_record_masks(sample):
    masks = sample["masks"]
    valid = sample["mask_valid"]
    length = sample["mixture"].shape[-1]
    assert masks.shape == (length // 2 + 1, sample["components"].shape[1])
    assert valid.shape == (length // 2 + 1,)
    assert np.isfinite(masks).all()
    if np.any(valid):
        assert masks[valid].min() >= -1e-6
        assert np.allclose(masks[valid].sum(axis=1), 1.0, atol=1e-5)
    if np.any(~valid):
        assert np.allclose(masks[~valid, :-1], 0.0, atol=1e-6)
        assert np.allclose(masks[~valid, -1], 1.0, atol=1e-6)
    _energy, numerator = _scores(sample["mixture"], sample["components"])
    energy = _energy
    threshold = max(1e-20, 1e-8 * float(np.mean(energy)))
    assert np.array_equal(valid, energy > threshold)
    if np.any(valid):
        projected = project_simplex(numerator[valid] / energy[valid, None])
        assert np.allclose(masks[valid], projected, atol=1e-5)
        for scores, weights in zip(
            numerator[valid] / energy[valid, None], masks[valid]
        ):
            _assert_kkt(scores, weights)


def _peak_bin(waveform):
    spectrum = np.abs(np.fft.rfft(np.asarray(waveform, dtype=np.float64), norm="ortho"))
    return int(np.argmax(spectrum))


def _load(root: Path) -> dict[int, dict]:
    found = {}
    for path in sorted(root.rglob("data.parquet")):
        for record in read_records(path):
            found[int(record["sample_id"])] = record
    return found


def _same_record(left, right):
    assert left["sample_id"] == right["sample_id"]
    assert left["sample_seed"] == right["sample_seed"]
    assert left["metadata"] == right["metadata"]
    for key in ("mixture", "components", "masks"):
        assert np.array_equal(left[key], right[key])
    assert np.array_equal(left["mask_valid"], right["mask_valid"])


def _same_sample(left, right):
    assert left["metadata"] == right["metadata"]
    for key in ("mixture", "components", "masks"):
        assert np.array_equal(left[key], right[key])
    assert np.array_equal(left["mask_valid"], right["mask_valid"])


def _bash_executable() -> str:
    """Return a Bash that can run the launch script.

    On Windows, ``System32\\bash.exe`` is the WSL launcher. With no
    distribution installed it exits 1, which is what the GitHub-hosted
    runner does. Git for Windows provides the Bash this script needs.
    """

    if os.name != "nt":
        return "bash"
    roots = (
        os.environ.get("ProgramFiles"),
        os.environ.get("ProgramFiles(x86)"),
    )
    for root in roots:
        if not root:
            continue
        for relative in ("Git/bin/bash.exe", "Git/usr/bin/bash.exe"):
            candidate = Path(root) / relative
            if candidate.is_file():
                return str(candidate)
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        if "system32" in directory.casefold():
            continue
        candidate = Path(directory) / "bash.exe"
        if candidate.is_file():
            return str(candidate)
    return "bash"


def _smoke_args(output: Path, workers: int) -> list[str]:
    return [
        "--samples-per-length",
        "10",
        "--lengths",
        "512",
        "528",
        "544",
        "--channel-counts",
        "1",
        "2",
        "--channel-probs",
        "uniform",
        "--max-modes",
        "2",
        "--base-seed",
        "42",
        "--num-workers",
        str(workers),
        "--output-dir",
        str(output),
    ]


class GeneratorTest(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._temporary.name)

    def tearDown(self):
        self._temporary.cleanup()

    def test_config_has_no_job_fields_and_rejects_bad_values(self):
        """The generator config has no job fields and rejects illegal values, a Boolean mode count, and too many modes."""
        names = {
            field.name for field in AMSDNNGeneratorConfig.__dataclass_fields__.values()
        }
        for banned in (
            "lengths",
            "length",
            "num_channels",
            "channel_counts",
            "channel_probs",
            "samples_per_length",
            "base_seed",
            "num_workers",
            "output_dir",
            "split",
        ):
            assert banned not in names
        with self.assertRaisesRegex(ConfigError, "does not accept"):
            AMSDNNGeneratorConfig.from_dict({"lengths": [64], "sampling_rate": 1.0})
        with self.assertRaises(ConfigError):
            AMSDNNGeneratorConfig(sampling_rate=-1.0)
        with self.assertRaises(ConfigError):
            AMSDNNGeneratorConfig(min_modes=True)
        with self.assertRaises(ConfigError):
            AMSDNNGeneratorConfig(
                private_mode_probability=0.8, partial_mode_probability=0.4
            )
        generated = _generator()
        before = generated.config.to_dict()
        sample = generated.generate(
            np.random.RandomState(0), length=32, num_channels=1, num_modes=1
        )
        assert generated.config.to_dict() == before
        assert sample["mixture"].ndim == 2
        with self.assertRaises(TypeError):
            generated.generate(np.random.RandomState(0), num_channels=1)
        with self.assertRaises(TypeError):
            generated.generate(np.random.default_rng(0), length=32, num_channels=1)
        with self.assertRaisesRegex(GenerationError, "num_modes"):
            generated.generate(
                np.random.RandomState(0), length=32, num_channels=1, num_modes=9
            )

    def test_simplex_projection_matches_the_known_example(self):
        """Simplex projection matches the known example and differs from clipping followed by normalization."""
        scores = np.array([0.8, 0.5, -0.3])
        projected = project_simplex(scores)
        assert np.allclose(projected, [0.65, 0.35, 0.0])
        _assert_kkt(scores, projected)
        clipped = np.maximum(scores, 0.0)
        clipped = clipped / clipped.sum()
        assert not np.allclose(projected, clipped)
        rows = project_simplex(np.vstack([scores, scores]))
        assert rows.shape == (2, 3)
        assert np.allclose(rows[1], projected)

    def test_same_seed_repeats_and_the_rng_advances(self):
        """The same seed repeats a record, and reusing the random state draws the next record."""
        generator = _generator(max_modes=2, min_modes=1)
        first = generator.generate(np.random.RandomState(11), length=48, num_channels=2)
        second = generator.generate(
            np.random.RandomState(11), length=48, num_channels=2
        )
        _same_sample(first, second)
        rng = np.random.RandomState(11)
        followed = generator.generate(rng, length=48, num_channels=2)
        later = generator.generate(rng, length=48, num_channels=2)
        _same_sample(first, followed)
        assert not np.array_equal(followed["mixture"], later["mixture"])

    def test_replay_must_draw_the_channel_count(self):
        """Replaying a record must first draw the channel count from the seed; skipping that draw changes the signal."""
        config = AMSDNNGeneratorConfig(max_modes=2)
        counts = [1, 2, 8]
        probabilities = [0.2, 0.5, 0.3]
        record = draw_record(config, counts, probabilities, 99, 64)
        rng = np.random.RandomState(99)
        channel = int(
            rng.choice(np.asarray(counts, dtype=np.int64), p=np.asarray(probabilities))
        )
        manual = AMSDNNDataGenerator(config).generate(
            rng, length=64, num_channels=channel
        )
        assert channel == record["metadata"]["num_channels"]
        assert np.array_equal(manual["mixture"], record["mixture"])
        skipped = AMSDNNDataGenerator(config).generate(
            np.random.RandomState(99),
            length=64,
            num_channels=record["metadata"]["num_channels"],
        )
        assert not np.array_equal(skipped["mixture"], record["mixture"])

    def test_mixture_is_the_sum_and_snr_follows_the_stored_waveforms(self):
        """The mixture equals the sum of the components, and the measured SNR matches the stored target."""
        quiet = dict(
            min_modes=1,
            max_modes=1,
            trend_probability=0.0,
            private_mode_probability=0.0,
            partial_mode_probability=0.0,
        )
        absent = _one(
            _generator(**quiet, noise_tier_probs=ABSENT, noise_type_probs=WHITE),
            3,
            length=96,
            num_channels=2,
            num_modes=1,
        )
        assert np.array_equal(absent["mixture"], absent["components"].sum(axis=1))
        assert np.all(absent["components"][:, -1] == 0)
        assert absent["metadata"]["noise_present"] is False
        assert absent["metadata"]["snr_db"] is None
        assert absent["metadata"]["noise_type"] is None
        for tier, span, family in (
            (HIGH, (10.0, 30.0), WHITE),
            (MID, (0.0, 10.0), PINK),
            (LOW, (-5.0, 0.0), COLORED),
        ):
            sample = _one(
                _generator(**quiet, noise_tier_probs=tier, noise_type_probs=family),
                4,
                length=128,
                num_channels=2,
                num_modes=1,
            )
            metadata = sample["metadata"]
            assert span[0] <= metadata["snr_db"] <= span[1]
            assert metadata["noise_type"] == next(
                name for name, weight in family.items() if weight == 1
            )
            assert np.max(np.abs(sample["components"][:, -1])) > 0
            for requested, measured in zip(
                metadata["snr_db_per_channel"],
                metadata["snr_db_measured_per_channel"],
                strict=True,
            ):
                self.assertAlmostEqual(measured, requested, delta=1e-3)
            assert np.array_equal(sample["mixture"], sample["components"].sum(axis=1))
        jittered = _one(
            _generator(
                **quiet,
                noise_tier_probs=HIGH,
                channel_snr_jitter_db=2.0,
            ),
            5,
            length=96,
            num_channels=4,
            num_modes=1,
        )
        assert all(
            10.0 <= value <= 30.0
            for value in jittered["metadata"]["snr_db_per_channel"]
        )
        unit = _one(
            _generator(**quiet, noise_tier_probs=HIGH, global_scale=1.0),
            6,
            length=64,
            num_channels=1,
            num_modes=1,
        )
        scaled = _one(
            _generator(**quiet, noise_tier_probs=HIGH, global_scale=3.0),
            6,
            length=64,
            num_channels=1,
            num_modes=1,
        )
        assert np.allclose(
            scaled["components"], unit["components"] * 3.0, rtol=1e-5, atol=1e-5
        )
        self.assertAlmostEqual(
            scaled["metadata"]["snr_db"], unit["metadata"]["snr_db"], delta=1e-6
        )
        oscillatory = _one(
            _generator(**quiet, noise_tier_probs=HIGH, snr_reference="oscillatory"),
            8,
            length=96,
            num_channels=1,
            num_modes=1,
        )
        for requested, measured in zip(
            oscillatory["metadata"]["snr_db_per_channel"],
            oscillatory["metadata"]["snr_db_measured_per_channel"],
            strict=True,
        ):
            self.assertAlmostEqual(measured, requested, delta=1e-3)
        with self.assertRaisesRegex(GenerationError, "oscillatory SNR reference"):
            _one(
                _generator(
                    min_modes=1,
                    max_modes=1,
                    trend_probability=1.0,
                    snr_reference="oscillatory",
                    noise_tier_probs=HIGH,
                    max_attempts=2,
                ),
                9,
                length=48,
                num_channels=1,
                num_modes=1,
            )

    def test_masks_cover_every_bin_including_dc_and_nyquist(self):
        """Shared masks cover every bin, including DC and Nyquist, and cancelling components are marked invalid."""
        generator = _generator(
            min_modes=2,
            max_modes=2,
            trend_probability=0.0,
            oscillation_scene_probs={"pure_sine": 1.0, "mixed": 0.0, "non_sine": 0.0},
            sine_bin_aligned_probability=1.0,
            delay_samples_range=(0.0, 0.0),
            noise_tier_probs=ABSENT,
            private_mode_probability=0.0,
            partial_mode_probability=0.0,
        )
        sample = _one(generator, 12, length=64, num_channels=1, num_modes=2)
        _assert_record_masks(sample)
        assert sample["mask_valid"].shape[0] == 33
        assert np.any(~sample["mask_valid"])
        length = 64
        tone = np.sin(2.0 * np.pi * 5.0 * np.arange(length) / length).astype(np.float32)
        parts = np.stack([tone, tone], axis=0)[None, :, :]
        mixture = parts.sum(axis=1)
        masks, valid = shared_oracle_masks(
            mixture, parts, energy_rtol=1e-8, energy_atol=1e-20
        )
        assert valid[5]
        assert np.allclose(masks[5], [0.5, 0.5], atol=1e-5)
        cancel = np.stack([tone, -tone], axis=0)[None, :, :]
        cancelled, cancel_valid = shared_oracle_masks(
            cancel.sum(axis=1), cancel, energy_rtol=1e-8, energy_atol=1e-20
        )
        assert not np.any(cancel_valid)
        assert np.allclose(cancelled[:, -1], 1.0)
        assert np.allclose(cancelled[:, :-1], 0.0)
        left = np.sin(2.0 * np.pi * 10.4 * np.arange(128) / 128.0)
        right = np.sin(2.0 * np.pi * 10.7 * np.arange(128) / 128.0)
        overlap = np.stack([left, right, np.zeros_like(left)], axis=0)[None].astype(
            np.float32
        )
        mixed = overlap.sum(axis=1)
        overlap_masks, overlap_valid = shared_oracle_masks(
            mixed, overlap, energy_rtol=1e-8, energy_atol=1e-20
        )
        assert np.isfinite(overlap_masks).all()
        assert np.allclose(overlap_masks[overlap_valid].sum(axis=1), 1.0, atol=1e-5)
        spectrum_x = np.fft.rfft(mixed.astype(np.float64), axis=-1, norm="ortho")
        spectrum_v = np.fft.rfft(overlap.astype(np.float64), axis=-1, norm="ortho")
        residual = np.abs(
            overlap_masks.T[None, :, :] * spectrum_x[:, None, :] - spectrum_v
        )
        assert float(np.sum(residual[:, :, overlap_valid] ** 2)) > 1e-4

    def test_channels_scenes_sines_and_trend(self):
        """Multiple channels, oscillation scenes, sine and non-sine components, and trends all produce finite signals."""
        shared = _one(
            _generator(
                min_modes=1,
                max_modes=1,
                trend_probability=0.0,
                private_mode_probability=0.0,
                partial_mode_probability=0.0,
                noise_tier_probs=ABSENT,
            ),
            1,
            length=48,
            num_channels=32,
            num_modes=1,
        )
        assert shared["mixture"].shape == (32, 48)
        assert shared["components"].shape == (32, 2, 48)
        assert np.all(np.asarray(shared["metadata"]["mode_present"]))
        with self.assertRaisesRegex(GenerationError, "private"):
            _one(
                _generator(
                    min_modes=1,
                    max_modes=1,
                    private_mode_probability=1.0,
                    partial_mode_probability=0.0,
                ),
                1,
                length=32,
                num_channels=3,
                num_modes=1,
            )
        private = _one(
            _generator(
                min_modes=2,
                max_modes=2,
                trend_probability=0.0,
                private_mode_probability=1.0,
                partial_mode_probability=0.0,
                noise_tier_probs=ABSENT,
            ),
            2,
            length=48,
            num_channels=2,
            num_modes=2,
        )
        present = np.asarray(private["metadata"]["mode_present"])
        assert present.shape == (2, 2)
        assert present.any(axis=1).all() and present.any(axis=0).all()
        assert not present.all()
        for channel in range(2):
            for mode in range(2):
                column = private["components"][channel, mode]
                assert np.all(column == 0) == (not present[channel, mode])
        partial = _generator(
            min_modes=2,
            max_modes=2,
            trend_probability=0.0,
            private_mode_probability=0.0,
            partial_mode_probability=1.0,
            partial_presence_range=(0.35, 0.35),
            noise_tier_probs=ABSENT,
        )
        found_gap = False
        for seed in range(20):
            present = np.asarray(
                partial.generate(
                    np.random.RandomState(seed), length=48, num_channels=4, num_modes=2
                )["metadata"]["mode_present"]
            )
            assert present.any(axis=0).all()
            assert present.any(axis=1).all()
            found_gap = found_gap or not bool(present.all())
        assert found_gap
        pure = _one(
            _generator(
                min_modes=2,
                max_modes=2,
                trend_probability=0.0,
                oscillation_scene_probs={
                    "pure_sine": 1.0,
                    "mixed": 0.0,
                    "non_sine": 0.0,
                },
                sine_bin_aligned_probability=1.0,
                delay_samples_range=(0.0, 0.0),
                noise_tier_probs=ABSENT,
                private_mode_probability=0.0,
                partial_mode_probability=0.0,
            ),
            3,
            length=128,
            num_channels=2,
            num_modes=2,
        )
        assert pure["metadata"]["oscillation_scene"] == "pure_sine"
        assert pure["metadata"]["pure_sine_record"] is True
        peaks = []
        for mode in range(2):
            spectrum = np.abs(np.fft.rfft(pure["components"][0, mode], norm="ortho"))
            positive = spectrum[1:-1]
            assert int(np.sum(positive > 1e-6 * positive.max())) == 1
            peaks.append(_peak_bin(pure["components"][0, mode]))
            assert _peak_bin(pure["components"][1, mode]) == peaks[-1]
        assert peaks[0] > peaks[1]
        assert abs(peaks[0] - peaks[1]) >= 1
        offgrid = _one(
            _generator(
                min_modes=1,
                max_modes=1,
                trend_probability=0.0,
                single_oscillation_sine_probability=1.0,
                sine_bin_aligned_probability=0.0,
                delay_samples_range=(0.0, 0.0),
                noise_tier_probs=ABSENT,
                private_mode_probability=0.0,
                partial_mode_probability=0.0,
            ),
            4,
            length=128,
            num_channels=1,
            num_modes=1,
        )
        assert offgrid["metadata"]["oscillation_scene"] == "single"
        assert offgrid["metadata"]["sine_grid_aligned"] == [False]
        spectrum = np.abs(np.fft.rfft(offgrid["components"][0, 0], norm="ortho"))
        assert int(np.sum(spectrum[1:-1] > 1e-2 * spectrum[1:-1].max())) >= 2
        mixed = _one(
            _generator(
                min_modes=3,
                max_modes=3,
                trend_probability=0.0,
                oscillation_scene_probs={
                    "pure_sine": 0.0,
                    "mixed": 1.0,
                    "non_sine": 0.0,
                },
                noise_tier_probs=ABSENT,
            ),
            5,
            length=128,
            num_channels=2,
            num_modes=3,
        )
        families = mixed["metadata"]["families"]
        assert mixed["metadata"]["oscillation_scene"] == "mixed"
        assert any(name == "sine" for name in families)
        assert any(name != "sine" for name in families)
        assert mixed["metadata"]["pure_sine_record"] is False
        single = _one(
            _generator(
                min_modes=1,
                max_modes=1,
                trend_probability=0.0,
                oscillation_scene_probs={
                    "pure_sine": 0.0,
                    "mixed": 1.0,
                    "non_sine": 0.0,
                },
                single_oscillation_sine_probability=1.0,
                noise_tier_probs=ABSENT,
            ),
            6,
            length=64,
            num_channels=1,
            num_modes=1,
        )
        assert single["metadata"]["oscillation_scene"] == "single"
        assert single["metadata"]["pure_sine_record"] is True
        trend = _one(
            _generator(
                min_modes=3,
                max_modes=3,
                trend_probability=1.0,
                oscillation_scene_probs={
                    "pure_sine": 1.0,
                    "mixed": 0.0,
                    "non_sine": 0.0,
                },
                noise_tier_probs=ABSENT,
                private_mode_probability=0.0,
                partial_mode_probability=0.0,
            ),
            7,
            length=96,
            num_channels=1,
            num_modes=3,
        )
        assert trend["metadata"]["num_modes"] == 3
        assert trend["metadata"]["oscillation_scene"] == "pure_sine"
        assert trend["metadata"]["families"][-1].endswith("trend")
        assert trend["metadata"]["families"][:-1] == ["sine", "sine"]
        assert trend["metadata"]["pure_sine_record"] is False
        assert trend["components"].shape[1] == 4
        only_trend = _one(
            _generator(
                min_modes=1, max_modes=1, trend_probability=1.0, noise_tier_probs=ABSENT
            ),
            8,
            length=32,
            num_channels=1,
            num_modes=1,
        )
        assert only_trend["metadata"]["oscillation_scene"] == "none"
        positive = _one(
            _generator(
                min_modes=1,
                max_modes=1,
                trend_probability=0.0,
                negative_gain_probability=0.0,
                delay_samples_range=(0.0, 0.0),
                noise_tier_probs=ABSENT,
                private_mode_probability=0.0,
                partial_mode_probability=0.0,
                single_oscillation_sine_probability=1.0,
            ),
            15,
            length=64,
            num_channels=1,
            num_modes=1,
        )
        negative = _one(
            _generator(
                min_modes=1,
                max_modes=1,
                trend_probability=0.0,
                negative_gain_probability=1.0,
                delay_samples_range=(0.0, 0.0),
                noise_tier_probs=ABSENT,
                private_mode_probability=0.0,
                partial_mode_probability=0.0,
                single_oscillation_sine_probability=1.0,
            ),
            15,
            length=64,
            num_channels=1,
            num_modes=1,
        )
        assert np.allclose(positive["components"][:, 0], -negative["components"][:, 0])
        for family, chosen in (
            (
                "non_sine_family_probs",
                {"am_fm": 1.0, "chirp": 0.0, "intermittent": 0.0},
            ),
            (
                "non_sine_family_probs",
                {"am_fm": 0.0, "chirp": 1.0, "intermittent": 0.0},
            ),
            (
                "non_sine_family_probs",
                {"am_fm": 0.0, "chirp": 0.0, "intermittent": 1.0},
            ),
        ):
            rendered = _one(
                _generator(
                    min_modes=1,
                    max_modes=1,
                    trend_probability=0.0,
                    single_oscillation_sine_probability=0.0,
                    noise_tier_probs=ABSENT,
                    **{family: chosen},
                ),
                16,
                length=96,
                num_channels=1,
                num_modes=1,
            )
            assert rendered["metadata"]["families"][0] != "sine"
            assert np.isfinite(rendered["mixture"]).all()

    def test_sawtooth_and_triangle_are_sampled_at_two_percent(self):
        """Sawtooth and triangle waves follow their formulas and are each sampled at about two percent by default."""
        from amsdnn.generator.generator import _render
        from amsdnn.generator.signals import sawtooth_wave, triangle_wave

        defaults = AMSDNNGeneratorConfig()
        self.assertAlmostEqual(defaults.sawtooth_probability, 0.02)
        self.assertAlmostEqual(defaults.triangle_probability, 0.02)
        with self.assertRaisesRegex(ConfigError, "exceed 1"):
            AMSDNNGeneratorConfig(sawtooth_probability=0.6, triangle_probability=0.5)
        length = 160
        rate = 80.0
        saw = _render(
            {
                "family": "sawtooth",
                "frequency_hz": 4.0,
                "phase0": 0.4,
                "rms": 0.7,
            },
            length,
            rate,
            0.2,
        )
        tri = _render(
            {
                "family": "triangle",
                "frequency_hz": 4.0,
                "phase0": 0.4,
                "rms": 0.7,
            },
            length,
            rate,
            0.2,
        )
        assert np.allclose(saw, sawtooth_wave(length, rate, 4.0, 0.6, 0.7))
        assert np.allclose(tri, triangle_wave(length, rate, 4.0, 0.6, 0.7))
        time = np.arange(length, dtype=np.float64) / rate
        ramp = 2.0 * np.mod(4.0 * time + 0.6 / (2.0 * np.pi), 1.0) - 1.0
        assert np.allclose(saw, ramp * (0.7 / np.sqrt(np.mean(np.square(ramp)))))
        cycle = np.mod(4.0 * time + 0.6 / (2.0 * np.pi), 1.0)
        folded = np.where(cycle < 0.5, 4.0 * cycle - 1.0, 3.0 - 4.0 * cycle)
        assert np.allclose(tri, folded * (0.7 / np.sqrt(np.mean(np.square(folded)))))
        quiet = dict(
            min_modes=1,
            max_modes=1,
            trend_probability=0.0,
            noise_tier_probs=ABSENT,
            delay_samples_range=(0.0, 0.0),
            private_mode_probability=0.0,
            partial_mode_probability=0.0,
        )
        for family, sawtooth, triangle in (
            ("sawtooth", 1.0, 0.0),
            ("triangle", 0.0, 1.0),
        ):
            sample = _one(
                _generator(
                    **quiet,
                    sawtooth_probability=sawtooth,
                    triangle_probability=triangle,
                ),
                3,
                length=128,
                num_channels=1,
                num_modes=1,
            )
            assert sample["metadata"]["families"] == [family]
            assert np.isfinite(sample["components"]).all()
            _assert_record_masks(sample)
        generator = AMSDNNDataGenerator(
            AMSDNNGeneratorConfig(
                min_modes=1,
                max_modes=1,
                trend_probability=0.0,
            )
        )
        counts = {"sawtooth": 0, "triangle": 0, "other": 0}
        draws = 2000
        for seed in range(draws):
            family = generator.generate(
                np.random.RandomState(seed),
                length=64,
                num_channels=1,
                num_modes=1,
            )["metadata"]["families"][0]
            if family in ("sawtooth", "triangle"):
                counts[family] += 1
            else:
                counts["other"] += 1
        self.assertAlmostEqual(counts["sawtooth"] / draws, 0.02, delta=0.012)
        self.assertAlmostEqual(counts["triangle"] / draws, 0.02, delta=0.012)

    def test_job_seeds_splits_and_default_channels(self):
        """The length grid, default channel distribution, split counts, and sample seeds follow the agreed rules."""
        assert len(length_grid(512, 3072, 16)) == 161
        assert length_grid(512, 3072, 16)[-1] == 3072
        with self.assertRaises(ConfigError):
            length_grid(512, 520, 16)
        probabilities = default_channel_probs()
        assert len(probabilities) == 32
        self.assertAlmostEqual(probabilities[0], 0.12, delta=1e-6)
        self.assertAlmostEqual(probabilities[1], 0.10, delta=1e-6)
        self.assertAlmostEqual(probabilities[5], 0.06, delta=1e-6)
        self.assertAlmostEqual(probabilities[6], 0.05, delta=1e-6)
        self.assertAlmostEqual(probabilities[7], 0.04, delta=1e-6)
        self.assertAlmostEqual(sum(probabilities[:10]), 0.75, delta=1e-6)
        self.assertAlmostEqual(sum(probabilities[10:]), 0.25, delta=1e-6)
        self.assertAlmostEqual(sum(probabilities), 1.0, delta=1e-6)
        draws = np.random.RandomState(0).choice(
            np.arange(1, 33), size=400, p=np.asarray(probabilities)
        )
        assert draws.min() >= 1 and draws.max() <= 32
        assert len(set(draws.tolist())) > 5
        assert 6.0 < float(draws.mean()) < 12.0
        assert split_counts(10, (8, 1, 1)) == [8, 1, 1]
        assert split_counts(4, (8, 1, 1)) == [3, 1, 0]
        assert split_counts(1, (8, 1, 1)) == [1, 0, 0]
        assert split_counts(4, (1, 1, 1)) == [2, 1, 1]
        names = ("train", "validation", "test")
        counts = split_counts(10, (8, 1, 1))
        assert [split_for_index(index, counts, names) for index in range(10)] == (
            ["train"] * 8 + ["validation", "test"]
        )
        assert sample_seed(42, 7) == (42 + 2654435761 * 7) & 0xFFFFFFFF
        assert 0 <= sample_seed(1, 10**12) < 2**32

    def test_reader_moves_noise_to_k_max_and_builds_group_ids(self):
        """Reading a record moves noise to the last mode slot, and channels of one sample share a group id."""
        low = _one(
            _generator(min_modes=1, max_modes=3),
            1,
            length=32,
            num_channels=2,
            num_modes=1,
        )
        high = _one(
            _generator(min_modes=1, max_modes=3),
            2,
            length=32,
            num_channels=1,
            num_modes=3,
        )
        path = self.tmp_path / "data.parquet"
        write_parquet(
            [record_row(4, 10, low), record_row(5, 11, high)],
            path,
            chunk_rows=1,
        )
        records = read_records(path)
        assert [record["num_modes"] for record in records] == [1, 3]
        assert records[0]["components"].shape[1] == 2
        assert "min_modes" not in records[0]["metadata"]
        expanded = expand_record(records[0], 3)
        assert expanded["components"].shape == (2, 4, 32)
        assert np.array_equal(
            expanded["components"][:, :1], records[0]["components"][:, :1]
        )
        assert np.all(expanded["components"][:, 1:3] == 0)
        assert np.array_equal(
            expanded["components"][:, 3], records[0]["components"][:, 1]
        )
        assert np.array_equal(expanded["masks"][:, 3], records[0]["masks"][:, 1])
        assert np.all(expanded["masks"][:, 1:3] == 0)
        batch = collate_records(records, 3)
        assert batch["mixture"].shape[0] == 3
        assert batch["masks"].shape == (2, 17, 4)
        assert batch["group_ids"].tolist() == [0, 0, 1]
        with self.assertRaises(ConfigError):
            expand_record(records[1], 2)

    def test_cli_plans_the_full_grid_without_writing_it(self):
        """A dry run prints the full length grid and channel distribution without writing data, and conflicting arguments raise an error."""
        output = self.tmp_path / "full"
        printed = io.StringIO()
        with redirect_stdout(printed):
            data_generation.main(
                [
                    "--samples-per-length",
                    "1",
                    "--output-dir",
                    str(output),
                    "--dry-run",
                    "--num-workers",
                    "1",
                ]
            )
        text = printed.getvalue()
        assert "lengths 161" in text
        assert "1:0.12000" in text
        assert "uncompressed_bytes" in text
        assert "memory_budget_bytes_at_C32" in text
        assert not output.exists()
        with self.assertRaisesRegex(ConfigError, r"2\*\*32"):
            data_generation.main(
                [
                    "--samples-per-length",
                    str(2**25),
                    "--output-dir",
                    str(self.tmp_path / "too-many"),
                    "--dry-run",
                ]
            )
        with self.assertRaisesRegex(ConfigError, "--lengths"):
            data_generation.main(
                [
                    "--samples-per-length",
                    "1",
                    "--lengths",
                    "64",
                    "--min-length",
                    "64",
                    "--output-dir",
                    str(self.tmp_path / "conflict"),
                    "--dry-run",
                ]
            )
        with self.assertRaisesRegex(ConfigError, "channel"):
            data_generation.main(
                [
                    "--samples-per-length",
                    "1",
                    "--lengths",
                    "64",
                    "--channel-counts",
                    "1",
                    "2",
                    "--output-dir",
                    str(self.tmp_path / "channels"),
                    "--dry-run",
                ]
            )
        uniform = io.StringIO()
        with redirect_stdout(uniform):
            data_generation.main(
                [
                    "--samples-per-length",
                    "1",
                    "--lengths",
                    "64",
                    "--channel-counts",
                    "2",
                    "4",
                    "--channel-probs",
                    "uniform",
                    "--output-dir",
                    str(self.tmp_path / "uniform"),
                    "--dry-run",
                    "--num-workers",
                    "1",
                ]
            )
        uniform_text = uniform.getvalue()
        assert "2:0.50000" in uniform_text and "4:0.50000" in uniform_text
        script = subprocess.run(
            [
                PYTHON,
                "src/data_generation.py",
                "--samples-per-length",
                "1",
                "--lengths",
                "64",
                "--min-length",
                "32",
                "--output-dir",
                str(self.tmp_path / "exit"),
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        assert script.returncode == 2

    def test_three_adjacent_lengths_match_across_workers_and_resume(self):
        """One worker and several workers write the same records for three adjacent lengths, and completed lengths are kept on resume."""
        serial = self.tmp_path / "serial"
        parallel = self.tmp_path / "parallel"
        data_generation.main(_smoke_args(serial, 1))
        data_generation.main(_smoke_args(parallel, 2))
        left = _load(serial)
        right = _load(parallel)
        assert set(left) == set(range(30))
        assert set(right) == set(left)
        for identifier in left:
            _same_record(left[identifier], right[identifier])
            assert left[identifier]["sample_seed"] == sample_seed(42, identifier)
        manifest = json.loads(
            (serial / "job_manifest.json").read_text(encoding="utf-8")
        )
        other = json.loads((parallel / "job_manifest.json").read_text(encoding="utf-8"))
        assert manifest["fingerprint"] == other["fingerprint"]
        assert manifest["schema_version"] == SCHEMA_VERSION
        assert "num_workers" not in manifest
        assert manifest["lengths"] == [512, 528, 544]
        assert manifest["split_counts"] == [8, 1, 1]
        summary = json.loads((serial / "summary.json").read_text(encoding="utf-8"))
        assert summary["records"] == 30
        assert summary["reused_lengths"] == 0
        for length_index, length in enumerate((512, 528, 544)):
            for split, count in zip(
                ("train", "validation", "test"), (8, 1, 1), strict=True
            ):
                records = read_records(serial / split / str(length) / "data.parquet")
                expected = [
                    length_index * 10 + offset
                    for offset, name in enumerate(
                        ["train"] * 8 + ["validation", "test"]
                    )
                    if name == split
                ]
                assert sorted(record["sample_id"] for record in records) == expected
                assert len(records) == count
                assert {record["num_samples"] for record in records} == {length}
                for record in records:
                    assert "min_modes" not in record["metadata"]
                    assert np.array_equal(
                        record["mixture"], record["components"].sum(axis=1)
                    )
                    assert record["masks"].shape[0] == length // 2 + 1
                    assert record["components"].shape[1] == record["num_modes"] + 1
        import pyarrow.parquet as pq

        schema_values = (
            pq.read_table(
                serial / "train" / "512" / "data.parquet", columns=["schema_version"]
            )
            .column(0)
            .to_pylist()
        )
        assert set(schema_values) == {SCHEMA_VERSION}
        columns = set(pq.read_schema(serial / "train" / "512" / "data.parquet").names)
        assert columns == {
            "schema_version",
            "sample_id",
            "sample_seed",
            "num_channels",
            "num_samples",
            "num_modes",
            "sampling_rate",
            "mixture",
            "components",
            "masks",
            "mask_valid",
            "metadata_json",
        }
        varied = read_records(serial / "train" / "512" / "data.parquet")
        k_max = max(record["num_modes"] for record in varied)
        batch = collate_records(varied, k_max)
        assert batch["masks"].shape[0] == len(varied)
        assert batch["masks"].shape[-1] == k_max + 1
        assert batch["group_ids"].shape[0] == batch["mixture"].shape[0]
        assert batch["mixture"].shape[0] == sum(
            record["num_channels"] for record in varied
        )
        longer = read_records(serial / "train" / "544" / "data.parquet")
        assert longer[0]["num_samples"] != varied[0]["num_samples"]
        finished = serial / "train" / "512" / "data.parquet"
        stamp = finished.stat().st_mtime_ns
        stray = serial / "train" / "512" / "data.parquet.partial"
        stray.write_bytes(b"UNFINISHED")
        data_generation.main(_smoke_args(serial, 2))
        assert not stray.exists()
        assert finished.stat().st_mtime_ns == stamp
        assert (
            json.loads((serial / "summary.json").read_text(encoding="utf-8"))[
                "reused_lengths"
            ]
            == 3
        )
        target = serial / "train" / "528"
        target.joinpath("COMPLETE").unlink()
        target.joinpath("data.parquet").write_bytes(b"UNFINISHED-PARQUET")
        target.joinpath("data.parquet.partial").write_bytes(b"UNFINISHED")
        kept = {
            length: (serial / "train" / str(length) / "data.parquet").stat().st_mtime_ns
            for length in (512, 544)
        }
        data_generation.main(_smoke_args(serial, 1))
        rebuilt = _load(serial)
        assert set(rebuilt) == set(range(30))
        for identifier in rebuilt:
            _same_record(rebuilt[identifier], right[identifier])
        assert (
            json.loads((serial / "summary.json").read_text(encoding="utf-8"))[
                "reused_lengths"
            ]
            == 2
        )
        for length, previous in kept.items():
            assert (
                serial / "train" / str(length) / "data.parquet"
            ).stat().st_mtime_ns == previous
        assert not list(serial.rglob("*.partial"))
        assert (
            b"UNFINISHED"
            not in (serial / "train" / "528" / "data.parquet").read_bytes()
        )

    def test_resume_keeps_a_different_job(self):
        """Resume refuses to overwrite existing data when the job configuration or fingerprint differs."""
        output = self.tmp_path / "job"
        args = [
            "--samples-per-length",
            "2",
            "--lengths",
            "64",
            "--channel-counts",
            "1",
            "--channel-probs",
            "1",
            "--max-modes",
            "1",
            "--num-workers",
            "1",
            "--base-seed",
            "7",
            "--output-dir",
            str(output),
        ]
        data_generation.main(args)
        parquet = output / "train" / "64" / "data.parquet"
        original = parquet.read_bytes()
        changed = [item if item != "7" else "8" for item in args]
        with self.assertRaisesRegex(ConfigError, "different job"):
            data_generation.main(changed)
        assert parquet.read_bytes() == original
        marker = output / "train" / "64" / "COMPLETE"
        payload = json.loads(marker.read_text(encoding="utf-8"))
        payload["fingerprint"] = "0" * 64
        marker.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "fingerprint"):
            data_generation.main(args)
        assert parquet.read_bytes() == original

    def test_worker_reports_the_length_sample_and_seed(self):
        """A failed worker reports the length, sample id, and seed, and leaves no partial output."""
        from amsdnn.generator.worker import generate_length

        config = AMSDNNGeneratorConfig(
            min_modes=1,
            max_modes=1,
            trend_probability=1.0,
            snr_reference="oscillatory",
            noise_tier_probs=HIGH,
            max_attempts=1,
        )
        with self.assertRaisesRegex(GenerationError, "length=32") as caught:
            generate_length(
                {
                    "output_dir": str(self.tmp_path),
                    "fingerprint": "abc",
                    "length": 32,
                    "length_index": 0,
                    "samples_per_length": 1,
                    "base_seed": 1,
                    "channel_counts": [1],
                    "channel_probs": [1.0],
                    "split_names": ["train", "validation", "test"],
                    "split_counts": [1, 0, 0],
                    "config": config.to_dict(),
                    "max_modes": None,
                }
            )
        message = str(caught.exception)
        assert "sample_id=0" in message
        assert f"seed={sample_seed(1, 0)}" in message
        assert "oscillatory" in message
        assert list(self.tmp_path.rglob("data.parquet")) == []
        assert list(self.tmp_path.rglob("COMPLETE")) == []

    def test_shell_sets_threads_and_does_not_own_the_channel_distribution(self):
        """The launch script limits numeric libraries to one thread and prints usage when the arguments are wrong."""
        script = (ROOT / "scripts" / "data_generation.sh").read_text(encoding="utf-8")
        self.assertNotIn("eval ", script)
        self.assertNotIn("0.25/22", script)
        env = os.environ.copy()
        for name in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
        ):
            env.pop(name, None)
        env["PYTHON"] = PYTHON
        env["PYTHONPATH"] = str(ROOT / "src")
        traced = subprocess.run(
            [_bash_executable(), "-x", "scripts/data_generation.sh", "not-a-split"],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(traced.returncode, 2, traced.stderr)
        self.assertIn("OMP_NUM_THREADS=1", traced.stderr)
        self.assertIn("MKL_NUM_THREADS=1", traced.stderr)
        self.assertIn("OPENBLAS_NUM_THREADS=1", traced.stderr)
        self.assertIn("Usage:", traced.stderr)

    def test_example_config_matches_the_generator_defaults(self):
        """The packaged config matches the generator defaults and contains no job fields."""
        payload = json.loads(PACKAGED_GENERATOR_CONFIG.read_text(encoding="utf-8"))
        assert "lengths" not in payload
        assert "num_workers" not in payload
        assert (
            AMSDNNGeneratorConfig.from_dict(payload).to_dict()
            == AMSDNNGeneratorConfig().to_dict()
        )

    def test_generator_sources_do_not_import_torch_or_reseed(self):
        """Generator sources do not import torch and do not reset the global random state."""
        for path in (ROOT / "src" / "amsdnn" / "generator").glob("*.py"):
            text = path.read_text(encoding="utf-8")
            assert "import torch" not in text
            assert "import datasets" not in text
            assert "np.random.seed" not in text
            assert "default_rng" not in text
        current = (ROOT / "src" / "data_generation.py").read_text(encoding="utf-8")
        assert "def run_quota" not in current

    def test_config_file_max_modes_override_resets_the_distribution(self):
        """A command-line maximum mode count overrides the config file and rebuilds the mode-count distribution."""
        output = self.tmp_path / "override"
        data_generation.main(
            [
                "--samples-per-length",
                "1",
                "--lengths",
                "64",
                "--channel-counts",
                "1",
                "--channel-probs",
                "1",
                "--config",
                str(PACKAGED_GENERATOR_CONFIG),
                "--max-modes",
                "2",
                "--num-workers",
                "1",
                "--output-dir",
                str(output),
            ]
        )
        manifest = json.loads(
            (output / "job_manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["config"]["max_modes"] == 2
        assert len(manifest["config"]["mode_count_probs"]) == 2
        records = read_records(output / "train" / "64" / "data.parquet")
        assert len(records) == 1
        assert records[0]["num_modes"] <= 2

    def test_only_split_keeps_train_and_test_side_by_side(self):
        """Generating only one split leaves the other splits untouched, and each split uses its own seed."""
        output = self.tmp_path / "dataset"
        shared = [
            "--lengths",
            "64",
            "--channel-counts",
            "1",
            "2",
            "--channel-probs",
            "uniform",
            "--max-modes",
            "2",
            "--num-workers",
            "1",
            "--output-dir",
            str(output),
        ]
        data_generation.main(
            [
                "--only-split",
                "train",
                "--samples-per-length",
                "3",
                "--base-seed",
                "42",
                *shared,
            ]
        )
        train_path = output / "train" / "64" / "data.parquet"
        stamp = train_path.stat().st_mtime_ns
        assert len(read_records(train_path)) == 3
        assert (output / "train" / "job_manifest.json").is_file()
        assert (output / "train" / "summary.json").is_file()
        assert not (output / "job_manifest.json").exists()
        assert not (output / "validation").exists()
        assert not (output / "test").exists()
        manifest = json.loads(
            (output / "train" / "job_manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["only_split"] == "train"
        assert manifest["split_counts"] == [3, 0, 0]

        data_generation.main(
            [
                "--only-split",
                "test",
                "--samples-per-length",
                "2",
                "--base-seed",
                "43",
                *shared,
            ]
        )
        test_records = read_records(output / "test" / "64" / "data.parquet")
        assert len(test_records) == 2
        assert len(read_records(train_path)) == 3
        assert train_path.stat().st_mtime_ns == stamp
        test_manifest = json.loads(
            (output / "test" / "job_manifest.json").read_text(encoding="utf-8")
        )
        assert test_manifest["only_split"] == "test"
        assert test_manifest["split_counts"] == [0, 0, 2]
        assert test_manifest["fingerprint"] != manifest["fingerprint"]
        train_by_id = {
            record["sample_id"]: record for record in read_records(train_path)
        }
        test_by_id = {record["sample_id"]: record for record in test_records}
        assert not np.array_equal(train_by_id[0]["mixture"], test_by_id[0]["mixture"])

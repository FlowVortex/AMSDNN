"""Tests for the experiment-1 decomposition metrics and generator protocol."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_DIR = ROOT / "scripts" / "experiments"
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

import evaluation_decomposition as ed


class MatchModesTests(unittest.TestCase):
    def test_identity_is_zero(self) -> None:
        """The match error is zero when the estimate equals the truth."""
        truth = np.random.RandomState(0).normal(size=(3, 2, 32))
        score = ed.match_modes(truth, truth)
        self.assertLess(float(score["mean"]), 1e-12)

    def test_permutation_and_sign_are_recovered(self) -> None:
        """A permutation and a sign flip are recovered, and the reconstruction error is zero."""
        truth = np.zeros((3, 2, 16), dtype=np.float64)
        truth[0, 0] = np.sin(np.linspace(0.0, 6.0, 16))
        truth[1, 1] = np.cos(np.linspace(0.0, 5.0, 16))
        truth[2] = 0.3 * np.sin(np.linspace(0.0, 9.0, 16))
        estimate = np.stack([-truth[2], truth[0], -truth[1]], axis=0)
        score = ed.match_modes(truth, estimate)
        self.assertLess(float(score["mean"]), 1e-10)
        metrics = ed.reconstruction_metrics(truth, score["aligned"])
        self.assertLess(metrics["mse"], 1e-20)
        self.assertGreater(metrics["r_square"], 0.999)

    def test_missing_mode_scores_one(self) -> None:
        """A missing mode scores one."""
        truth = np.ones((2, 1, 8), dtype=np.float64)
        estimate = truth[:1]
        score = ed.match_modes(truth, estimate)
        self.assertAlmostEqual(float(score["per_mode"][1]), 1.0)


class DatasetTests(unittest.TestCase):
    def test_same_seed_same_records(self) -> None:
        """The same seed produces the same records."""
        first = ed.generate_dataset(4, 64, 2, 1, seed=7, max_noise_power_ratio=0.1)
        second = ed.generate_dataset(4, 64, 2, 1, seed=7, max_noise_power_ratio=0.1)
        for left, right in zip(first, second):
            np.testing.assert_allclose(left["mixture"], right["mixture"])
            np.testing.assert_allclose(left["components"], right["components"])
            self.assertEqual(left["noise_ratio"], right["noise_ratio"])

    def test_prefix_is_stable(self) -> None:
        """A shorter draw matches the prefix of the full dataset."""
        full = ed.generate_dataset(6, 64, 3, 2, seed=11, max_noise_power_ratio=0.1)
        head = ed.generate_dataset(3, 64, 3, 2, seed=11, max_noise_power_ratio=0.1)
        for left, right in zip(head, full[:3]):
            np.testing.assert_allclose(left["mixture"], right["mixture"])
            np.testing.assert_allclose(left["components"], right["components"])

    def test_noise_ratio_bounds_and_clean_components(self) -> None:
        """Noise power ratios stay within the requested bound, and the clean components sum to the noiseless signal."""
        records = ed.generate_dataset(12, 128, 2, 1, seed=3, max_noise_power_ratio=0.1)
        ratios = [float(item["noise_ratio"]) for item in records]
        self.assertTrue(all(0.0 <= ratio <= 0.1 + 1e-12 for ratio in ratios))
        self.assertTrue(any(ratio == 0.0 or ratio > 0.0 for ratio in ratios))
        for item in records:
            clean = item["components"].sum(axis=0)
            np.testing.assert_allclose(clean, item["clean"])
            residual = item["mixture"] - item["clean"]
            if item["noise_ratio"] <= 0.0:
                np.testing.assert_allclose(residual, 0.0, atol=1e-12)
            else:
                power = float(np.mean(np.square(item["clean"])))
                noise_power = float(np.mean(np.square(residual)))
                self.assertGreater(noise_power, 0.0)
                self.assertLess(abs(noise_power / power - item["noise_ratio"]), 0.05)

    def test_no_trend_in_records(self) -> None:
        """Generated records have the requested component and mixture shapes."""
        records = ed.generate_dataset(8, 96, 4, 3, seed=5, max_noise_power_ratio=0.1)
        self.assertEqual(records[0]["components"].shape, (4, 3, 96))
        self.assertEqual(records[0]["mixture"].shape, (3, 96))


if __name__ == "__main__":
    unittest.main()

"""Checks for trend tests and removal before a decomposition."""

from __future__ import annotations

import unittest

import numpy as np

from amsdnn.configuration import AMSDNNConfig
from amsdnn.modeling import AMSDNNModel
from amsdnn.pipeline import AMSDNNPipeline
from amsdnn.utils.remove_trend import (
    cox_stuart_test,
    emd_trend,
    mann_kendall_test,
    moving_average_trend,
    seasonal_trend_decomposition_trend_test,
    sen_slopeestimate,
)


def _pipeline() -> AMSDNNPipeline:
    config = AMSDNNConfig(
        num_layers=1,
        d_model=32,
        d_ff=64,
        num_heads=4,
        d_kv=8,
        dropout_rate=0.0,
        context_length=1024,
        min_past=128,
    )
    return AMSDNNPipeline(AMSDNNModel(config).eval())


class RemoveTrendTest(unittest.TestCase):
    def test_moving_average_leaves_the_cosine(self):
        """A moving average separates the line, and the remaining oscillation stays close to the cosine."""
        time = np.linspace(0.0, 1.0, 256, endpoint=False)
        cosine = np.cos(8.0 * np.pi * time)
        periodic, trend = moving_average_trend(
            (6.0 * time + cosine)[None, :], window=65
        )
        self.assertGreater(np.corrcoef(periodic[0], cosine)[0, 1], 0.95)
        self.assertGreater(np.corrcoef(trend[0], 6.0 * time)[0, 1], 0.95)

    def test_emd_residue_follows_the_line(self):
        """The EMD residue follows the line, and the oscillation plus the trend restores the mixture."""
        time = np.linspace(0.0, 1.0, 256, endpoint=False)
        mixture = 6.0 * time + np.cos(8.0 * np.pi * time)
        periodic, trend = emd_trend(mixture[None, :])
        self.assertTrue(np.allclose(periodic + trend, mixture))
        self.assertGreater(np.corrcoef(trend[0], 6.0 * time)[0, 1], 0.98)

    def test_memd_returns_one_trend_per_channel(self):
        """A multivariate decomposition returns one trend for each channel."""
        time = np.linspace(0.0, 1.0, 128, endpoint=False)
        channels = np.stack(
            [
                6.0 * time + 0.2 * np.cos(2.0 * np.pi * (index + 1) * 8.0 * time)
                for index in range(3)
            ]
        )
        periodic, trend = emd_trend(channels)
        self.assertEqual(trend.shape, channels.shape)
        self.assertTrue(np.allclose(periodic + trend, channels))
        for index in range(3):
            self.assertGreater(np.corrcoef(trend[index], 6.0 * time)[0, 1], 0.95)

    def test_stl_accepts_a_ramp_and_rejects_a_sine(self):
        """The STL trend test accepts a ramp and rejects a pure sine."""
        time = np.linspace(0.0, 1.0, 200, endpoint=False)
        self.assertTrue(seasonal_trend_decomposition_trend_test(6.0 * time))
        self.assertFalse(
            seasonal_trend_decomposition_trend_test(np.cos(8.0 * np.pi * time))
        )

    def test_multivariate_tests_return_one_decision_per_channel(self):
        """Mann-Kendall returns one decision per channel, and a ramp is marked as a trend."""
        time = np.linspace(0.0, 1.0, 80, endpoint=False)
        channels = np.stack([6.0 * time, np.cos(8.0 * np.pi * time)])
        decisions = mann_kendall_test(channels)
        self.assertEqual(decisions, [True, False])
        self.assertIsInstance(sen_slopeestimate(channels), list)
        self.assertTrue(cox_stuart_test(6.0 * time))

    def test_pipeline_rejects_emd_for_a_batch_and_keeps_a_moving_average(self):
        """A batch cannot be detrended with EMD, a moving average returns a trend, and the default leaves the trend empty."""
        pipeline = _pipeline()
        batch = np.zeros((2, 1, 512))
        with self.assertRaises(ValueError):
            pipeline.fit_transform(batch, detrend="emd")
        result = pipeline.fit_transform(batch, detrend="moving_average")
        self.assertIsNotNone(result.trend)
        self.assertEqual(tuple(result.trend.shape), batch.shape)
        self.assertIsNone(pipeline.fit_transform(batch).trend)

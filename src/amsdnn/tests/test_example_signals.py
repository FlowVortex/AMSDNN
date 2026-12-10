"""Checks that the closed-form examples sum to the mixture."""

from __future__ import annotations

import unittest

import numpy as np

from amsdnn.utils.examples import (
    idsd_signal_1,
    test_multivariate_noise_robustness as multivariate_noise_robustness,
    test_univariate_noise_robustness as univariate_noise_robustness,
    vmd_signal_1,
    vmd_signal_2,
    vmd_signal_3,
)


class ExampleSignalsTest(unittest.TestCase):
    def test_vmd_examples_match_their_component_sum(self):
        """Each VMD example equals its components plus noise, with the expected number of rows."""
        for builder, rows in (
            (vmd_signal_1, 3),
            (lambda: vmd_signal_2(split_switch=False), 3),
            (lambda: vmd_signal_2(split_switch=True), 4),
            (vmd_signal_3, 2),
        ):
            _time, signal, components, noise = builder()
            self.assertEqual(components.shape[0], rows)
            self.assertTrue(np.allclose(signal, components.sum(axis=0) + noise))

    def test_idsd_example_repeats_for_the_same_seed(self):
        """The AM-FM example repeats for the same seed, and the mixture equals the components plus noise."""
        first = idsd_signal_1(seq_length=64, seed=3)
        second = idsd_signal_1(seq_length=64, seed=3)
        self.assertTrue(np.allclose(first[1], second[1]))
        self.assertEqual(first[2].shape, (2, 64))
        self.assertTrue(np.allclose(first[1], first[2].sum(axis=0) + first[3]))

    def test_noise_robustness_examples_keep_the_requested_tones(self):
        """The noise-robustness examples keep the requested tones, and a tone missing from a channel is zero there."""
        _time, signal, components, noise = univariate_noise_robustness(
            seq_length=1024, noise_variance=0.0, seed=1
        )
        self.assertEqual(components.shape, (3, 1024))
        self.assertTrue(np.allclose(signal, components.sum(axis=0) + noise))
        self.assertTrue(np.allclose(noise, 0.0))
        _time, signal, components, noise, frequencies = multivariate_noise_robustness(
            seq_length=1024, noise_variance=0.0, seed=1
        )
        self.assertEqual(frequencies, (2.0, 24.0, 288.0))
        self.assertEqual(signal.shape, (2, 1024))
        self.assertTrue(np.allclose(components[0, 1], 0.0))
        self.assertGreater(float(np.max(np.abs(components[1, 1]))), 0.0)
        self.assertTrue(np.allclose(signal, components.sum(axis=1) + noise))

    def test_trend_examples_match_the_vmd_formulas(self):
        """The linear trend is 6t, the squared trend is 6t squared, and the split switch adds one row."""
        from amsdnn.utils.examples import (
            test_liner_trend_example as linear_trend,
            test_squared_trend_example as squared_trend,
        )

        time, signal, components, noise = linear_trend(seq_length=32)
        self.assertEqual(components.shape, (3, 32))
        self.assertTrue(np.allclose(components[0], 6.0 * time))
        self.assertTrue(np.allclose(signal, components.sum(axis=0) + noise))
        time, signal, components, noise = squared_trend(seq_length=32)
        self.assertEqual(components.shape, (3, 32))
        self.assertTrue(np.allclose(components[0], 6.0 * time**2))
        self.assertTrue(np.allclose(signal, components.sum(axis=0) + noise))
        _time, _signal, split, _noise = squared_trend(seq_length=32, split_switch=True)
        self.assertEqual(split.shape, (4, 32))

    def test_sawtooth_wave_is_a_sum_of_linear_ramps(self):
        """The sawtooth is a sum of linear ramps, and the amplitude list must match the frequency list."""
        from amsdnn.utils.examples import test_sawtooth_signal as sawtooth

        time, signal, components, noise = sawtooth(
            seq_length=200,
            frequencies=(10.0, 40.0),
            amplitudes=(2.0, 0.5),
            noise_std=0.0,
            seed=0,
        )
        self.assertEqual(time.shape, (200,))
        self.assertEqual(components.shape, (2, 200))
        self.assertTrue(np.allclose(noise, 0.0))
        self.assertTrue(np.allclose(signal, components.sum(axis=0) + noise))
        slow = 2.0 * (2.0 * np.mod(10.0 * time, 1.0) - 1.0)
        fast = 0.5 * (2.0 * np.mod(40.0 * time, 1.0) - 1.0)
        self.assertTrue(np.allclose(components[0], slow))
        self.assertTrue(np.allclose(components[1], fast))
        self.assertLess(float(components[0, 0]), 0.0)
        with self.assertRaises(ValueError):
            sawtooth(seq_length=200, frequencies=(10.0,), amplitudes=(2.0, 0.5))

    def test_harmonic_beat_and_sawtooth_cosine_match_their_formulas(self):
        """The harmonic beat and the sawtooth-plus-cosine equal their closed-form expressions."""
        from amsdnn.utils.examples import harmonic_beat_signal, sawtooth_cosine_signal

        time, signal, components, noise = harmonic_beat_signal(seq_length=64)
        self.assertEqual(components.shape, (3, 64))
        self.assertTrue(np.allclose(noise, 0.0))
        self.assertTrue(np.allclose(components[0], np.cos(4.0 * np.pi * time)))
        self.assertTrue(np.allclose(components[1], 0.2 * np.cos(48.0 * np.pi * time)))
        self.assertTrue(np.allclose(components[2], 0.2 * np.cos(50.0 * np.pi * time)))
        self.assertTrue(np.allclose(signal, components.sum(axis=0)))

        time, signal, components, noise = sawtooth_cosine_signal(seq_length=512)
        self.assertEqual(components.shape, (2, 512))
        sawtooth = 2.0 * (2.0 * np.mod(10.0 * time, 1.0) - 1.0)
        cosine = 0.5 * np.cos(2.0 * np.pi * 128.0 * time)
        self.assertTrue(np.allclose(components[0], sawtooth))
        self.assertTrue(np.allclose(components[1], cosine))
        self.assertTrue(np.allclose(signal, components.sum(axis=0) + noise))

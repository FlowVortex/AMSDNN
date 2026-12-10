"""Checks for FFT helpers, length alignment, and the training clock."""

from __future__ import annotations

import time
import unittest

import numpy as np

from amsdnn.utils import (
    RemainingTrainingTime,
    align_signal_length,
    count_parameters_text,
    fft,
    ifft,
    interpolate_missing,
    irfft,
    mirror_extend,
    rfft,
)


class ToolsTest(unittest.TestCase):
    def test_fft_round_trip_keeps_the_series(self):
        """Forward and inverse FFT, including the real FFT, restore the original series."""
        wave = np.sin(np.linspace(0.0, 6.0, 32))
        restored = ifft(fft(wave))
        self.assertTrue(np.allclose(restored.real, wave, atol=1e-10))
        self.assertTrue(np.allclose(irfft(rfft(wave), n=32), wave, atol=1e-10))

    def test_mirror_and_alignment_restore_the_middle(self):
        """Mirror extension is symmetric, and the aligned length is a multiple of 16."""
        wave = np.arange(5.0)
        extended = mirror_extend(wave, 2, 2)
        self.assertTrue(np.allclose(extended, [1, 0, 0, 1, 2, 3, 4, 4, 3]))
        aligned, left, right = align_signal_length(np.ones(300), context_length=1024)
        self.assertEqual(int(aligned.shape[-1]), left + 300 + right)
        self.assertGreaterEqual(int(aligned.shape[-1]), 512)
        self.assertEqual(int(aligned.shape[-1]) % 16, 0)

    def test_linear_fill_replaces_a_gap(self):
        """A missing sample is filled by linear interpolation between its neighbors."""
        wave = np.array([0.0, np.nan, 2.0])
        filled = interpolate_missing(wave)
        self.assertTrue(np.allclose(filled, [0.0, 1.0, 2.0]))

    def test_parameter_text_uses_one_thousand(self):
        """A parameter count is written in thousands with one decimal place."""
        self.assertEqual(count_parameters_text(1500), "1.50K")

    def test_training_clock_scales_the_measured_round(self):
        """Remaining training time scales from the duration measured for one round."""
        clock = RemainingTrainingTime()
        clock.start()
        time.sleep(0.01)
        elapsed = clock.stop()
        self.assertGreater(elapsed, 0.0)
        self.assertAlmostEqual(clock.remaining_seconds(2, 4), elapsed * 2.0)

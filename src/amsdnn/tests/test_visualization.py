"""Checks for one mask page and a decomposition grid."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from amsdnn.utils import plot_decomposition, plot_shared_masks, save_shared_mask_pdf


class VisualizationTest(unittest.TestCase):
    def test_one_channel_draws_a_single_waveform_line(self):
        """One channel draws a single waveform, and an invalid frequency bin is NaN on the mask curve."""
        bins = 17
        truth = np.linspace(0.0, 1.0, bins)
        masks = np.vstack([truth for _ in range(7)])
        valid = np.ones(bins, dtype=bool)
        valid[0] = False
        waves = np.sin(np.linspace(0.0, 4.0, 32))[None, None, :]
        waves = np.repeat(waves, 7, axis=0)
        figure = plot_shared_masks(
            masks,
            1.0 - masks,
            valid,
            true_waveforms=waves,
            predicted_waveforms=waves,
            sampling_rate=256.0,
            length=32,
            title="channel",
        )
        self.assertEqual(len(figure.axes[0].lines), 1)
        self.assertTrue(np.isnan(figure.axes[2].lines[0].get_ydata()[0]))
        figure.clf()

    def test_pdf_has_one_page_per_channel(self):
        """The shared-mask PDF has one page per channel."""
        bins = 8
        masks = np.ones((7, bins))
        valid = np.ones(bins, dtype=bool)
        waves = np.ones((7, 3, 16))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "masks.pdf"
            save_shared_mask_pdf(
                path,
                masks,
                masks,
                valid,
                true_waveforms=waves,
                predicted_waveforms=waves,
                sampling_rate=1.0,
                length=16,
                title="pages",
            )
            self.assertEqual(path.read_bytes().count(b"/Type /Page "), 3)

    def test_decomposition_figure_has_one_row_per_mode(self):
        """The decomposition figure has one row for the signal and one row for each mode."""
        signal = np.zeros((2, 16))
        modes = np.zeros((2, 3, 16))
        figure = plot_decomposition(signal, modes, title="modes")
        self.assertEqual(len(figure.axes), 8)
        figure.clf()

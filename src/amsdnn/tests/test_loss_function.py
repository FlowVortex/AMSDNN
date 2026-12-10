"""Checks that shared masks reconstruct a waveform and the loss stays finite."""

from __future__ import annotations

import unittest

import torch

from amsdnn.utils import compute_loss, reconstruct_components


class LossFunctionTest(unittest.TestCase):
    def test_a_one_hot_mask_reconstructs_that_slot(self):
        """A one-hot mask reconstructs that slot and leaves the other slots at zero."""
        length = 32
        wave = torch.sin(torch.linspace(0.0, 4.0, length)).view(1, length)
        spectrum = torch.fft.rfft(wave, norm="ortho")
        masks = torch.zeros(1, 7, spectrum.shape[-1])
        masks[0, 0] = 1.0
        _spectra, waveforms = reconstruct_components(
            masks, spectrum, torch.tensor([length]), length
        )
        self.assertTrue(torch.allclose(waveforms[0, 0], wave[0], atol=1e-4))
        self.assertTrue(
            torch.allclose(waveforms[0, 1:], torch.zeros(6, length), atol=1e-5)
        )

    def test_compute_loss_is_a_finite_scalar(self):
        """The total loss is a finite scalar."""
        length = 16
        rows = 1
        bins = length // 2 + 1
        wave = torch.randn(rows, length)
        spectrum = torch.fft.rfft(wave, norm="ortho")
        masks = torch.zeros(rows, 7, bins)
        masks[:, 0] = 1.0
        components = torch.zeros(rows, 7, length)
        components[:, 0] = torch.fft.irfft(spectrum, n=length, norm="ortho")
        loss = compute_loss(
            masks,
            spectrum,
            components,
            masks.clone(),
            torch.tensor([length]),
            torch.ones(rows, length, dtype=torch.bool),
            torch.ones(rows, bins, dtype=torch.bool),
            torch.ones(rows, bins, dtype=torch.bool),
            torch.zeros(rows, dtype=torch.long),
            torch.tensor([[True, True, False, False, False, False]]),
        )
        self.assertEqual(tuple(loss.total.shape), ())
        self.assertTrue(torch.isfinite(loss.total))

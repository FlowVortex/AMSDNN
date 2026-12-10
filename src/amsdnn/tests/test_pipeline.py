"""Inference shapes for the shared Wiener-gain pipeline."""

from __future__ import annotations

import gc
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from amsdnn.configuration import AMSDNNConfig
from amsdnn.modeling import AMSDNNModel
from amsdnn.pipeline import AMSDNNPipeline, _fold_empty_modes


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


class SharedMaskPipelineTest(unittest.TestCase):
    def test_univariate_modes_sum_to_the_signal(self):
        """The seven univariate slots sum to the input, and the mask probabilities sum to one at every bin."""
        pipeline = _pipeline()
        time = np.linspace(0.0, 1.0, 512, dtype=np.float64)
        signal = np.sin(2.0 * np.pi * 8.0 * time)[None, :]
        result = pipeline.fit_transform(signal, sampling_rate=256.0)
        self.assertEqual(tuple(result.signal.shape), (1, 512))
        self.assertEqual(tuple(result.imfs.shape), (1, 512, 7))
        self.assertEqual(tuple(result.spectrum.shape), (1, 257))
        self.assertEqual(tuple(result.mask_probs.shape), (7, 257))
        self.assertEqual(tuple(result.mask_logits.shape), (7, 257))
        self.assertIsNone(result.dataframe)
        self.assertTrue(np.allclose(result.mask_probs.sum(axis=0), 1.0, atol=1e-5))
        self.assertTrue(np.allclose(result.imfs.sum(axis=-1), result.signal, atol=1e-4))

    def test_multivariate_record_keeps_one_shared_mask(self):
        """A multivariate record keeps one shared mask, and the modes on an empty channel stay near zero."""
        pipeline = _pipeline()
        time = np.linspace(0.0, 1.0, 512, dtype=np.float64)
        signal = np.stack(
            [
                np.sin(2.0 * np.pi * 4.0 * time),
                np.sin(2.0 * np.pi * 17.0 * time),
                np.zeros(512, dtype=np.float64),
            ]
        )
        result = pipeline.fit_transform(signal)
        self.assertEqual(tuple(result.signal.shape), (3, 512))
        self.assertEqual(tuple(result.imfs.shape), (3, 512, 7))
        self.assertEqual(tuple(result.spectrum.shape), (3, 257))
        self.assertEqual(tuple(result.mask_probs.shape), (7, 257))
        self.assertTrue(np.allclose(result.imfs.sum(axis=-1), signal, atol=1e-4))
        self.assertTrue(np.allclose(result.imfs[2], 0.0, atol=1e-5))
        self.assertGreater(float(np.max(np.abs(result.imfs[0] - result.imfs[1]))), 0.1)

    def test_short_series_is_cropped_back_to_the_original_length(self):
        """A short series is aligned to the model length and then cropped back to its original length."""
        pipeline = _pipeline()
        signal = np.ones((1, 300), dtype=np.float64)
        result = pipeline.fit_transform(signal)
        self.assertEqual(tuple(result.signal.shape), (1, 300))
        self.assertEqual(tuple(result.imfs.shape), (1, 300, 7))
        self.assertEqual(result.spectrum.shape[-1], 305)
        self.assertEqual(result.mask_probs.shape, (7, 305))
        self.assertTrue(np.allclose(result.imfs.sum(axis=-1), signal, atol=1e-4))

    def test_batch_list_torch_and_frame_layouts(self):
        """An array, a list, a tensor, and a table can all be decomposed, and the output type follows the input."""
        pipeline = _pipeline()
        batch = np.zeros((2, 1, 512), dtype=np.float64)
        batch[0, 0] = 1.0
        batch[1, 0] = -0.5
        result = pipeline.fit_transform(batch)
        self.assertEqual(tuple(result.imfs.shape), (2, 1, 512, 7))
        self.assertEqual(tuple(result.mask_probs.shape), (2, 7, 257))
        self.assertTrue(np.allclose(result.imfs.sum(axis=-1), batch, atol=1e-4))

        listed = pipeline.fit_transform([np.zeros((1, 512)), torch.zeros(3, 512)])
        self.assertEqual(len(listed), 2)
        self.assertIsInstance(listed[0].signal, np.ndarray)
        self.assertIsInstance(listed[1].signal, torch.Tensor)
        self.assertEqual(tuple(listed[0].imfs.shape), (1, 512, 7))
        self.assertEqual(tuple(listed[1].imfs.shape), (3, 512, 7))
        self.assertEqual(tuple(listed[1].mask_probs.shape), (7, 257))

        frame = pd.DataFrame({"a": np.ones(512), "b": np.full(512, 0.25)})
        framed = pipeline.fit_transform(frame)
        self.assertIs(framed.dataframe, frame)
        self.assertEqual(tuple(framed.signal.shape), (2, 512))
        self.assertEqual(tuple(framed.mask_probs.shape), (7, 257))

    def test_prepare_inputs_matches_the_training_spectrum(self):
        """The spectrum prepared for inference matches the training features: magnitude, real part, and imaginary part."""
        pipeline = _pipeline()
        signal = np.sin(np.linspace(0.0, 4.0, 512))[None, :]
        batches, layout = pipeline.prepare_inputs(signal, sampling_rate=32.0)
        self.assertEqual(len(batches), 1)
        self.assertEqual(layout["sampling_rate"], 32.0)
        batch = batches[0]
        bins = 512 // 2 + 1
        spectrum = batch["mixture_spectrum"][0, :bins]
        features = batch["spectral_features"][0, :, :bins]
        self.assertTrue(torch.allclose(features[0], torch.asinh(spectrum.abs())))
        self.assertTrue(torch.allclose(features[1], spectrum.real))
        self.assertTrue(torch.allclose(features[2], spectrum.imag))
        self.assertEqual(tuple(batch["group_ids"].shape), (1,))
        self.assertEqual(int(batch["group_ids"][0]), 0)

    def test_tiny_signal_slots_move_into_the_noise_slot(self):
        """A weak signal slot is folded into the noise slot, and disabling the ratio leaves the slots unchanged."""
        time = np.linspace(0.0, 1.0, 64, dtype=np.float64)
        carrier = np.sin(2.0 * np.pi * 3.0 * time)
        signal = carrier[None, :]
        imfs = np.zeros((1, 64, 7), dtype=np.float64)
        imfs[0, :, 0] = 0.8 * carrier
        imfs[0, :, 1] = 0.2 * carrier
        imfs[0, :, 4] = 1.0e-4 * np.sin(2.0 * np.pi * 9.0 * time)
        imfs[0, :, 6] = signal[0] - imfs[0, :, :6].sum(axis=-1)
        folded, count = _fold_empty_modes(imfs, signal, 0.01)
        self.assertEqual(count, 2)
        self.assertTrue(np.allclose(folded[:, :, 4], 0.0))
        self.assertTrue(np.allclose(folded[:, :, 0], imfs[:, :, 0]))
        self.assertTrue(np.allclose(folded[:, :, 6], imfs[:, :, 6] + imfs[:, :, 4]))
        self.assertTrue(np.allclose(folded.sum(axis=-1), signal, atol=1e-12))

        kept, unchanged = _fold_empty_modes(imfs, signal, None)
        self.assertEqual(unchanged, 6)
        self.assertTrue(np.allclose(kept, imfs))

    def test_rejected_shapes_and_a_reloaded_checkpoint(self):
        """A rank-1 series and a series that is too short are rejected, and a reloaded checkpoint still decomposes."""
        pipeline = _pipeline()
        with self.assertRaises(ValueError):
            pipeline.fit_transform(np.zeros(512))
        with self.assertRaises(ValueError):
            pipeline.fit_transform(np.zeros((1, 200)))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            pipeline.model.save_pretrained(directory)
            restored = AMSDNNPipeline.from_pretrained(directory)
            self.assertFalse(restored.model.training)
            result = restored.fit_transform(np.zeros((1, 512)))
            self.assertEqual(tuple(result.imfs.shape), (1, 512, 7))
            self.assertTrue((Path(directory) / "model.safetensors").is_file())
            # safetensors keeps the file mapped until these objects are collected.
            # Windows then refuses to delete it while the temporary directory exits.
            del restored, result
            gc.collect()

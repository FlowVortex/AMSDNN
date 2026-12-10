"""Forward shapes, shared masks, and checkpoint loading for AMSDNNModel."""

from __future__ import annotations

import unittest

import torch

from amsdnn.configuration import AMSDNNConfig
from amsdnn.modeling import (
    AMSDNNModel,
    _channel_counts,
    load_backbone_weights,
    share_group_logits,
)


def _model() -> AMSDNNModel:
    config = AMSDNNConfig(
        num_layers=1,
        d_model=32,
        d_ff=64,
        num_heads=4,
        d_kv=8,
        dropout_rate=0.0,
    )
    return AMSDNNModel(config)


class ModelTest(unittest.TestCase):
    def test_forward_shares_one_mask_inside_a_group(self):
        """Rows in one group share one seven-slot mask, the probabilities sum to one, and a spectrum with NaN still yields finite scores."""
        torch.manual_seed(0)
        model = _model().eval()
        rows, bins = 4, 17
        spectrum = torch.randn(rows, 3, bins)
        group_ids = torch.tensor([0, 0, 1, 1])
        output = model(spectrum, group_ids)
        self.assertEqual(tuple(output.mask_logits.shape), (rows, 7, bins))
        self.assertEqual(tuple(output.mask_probs.shape), (rows, 7, bins))
        tokens = (bins + model.patch_size - 1) // model.patch_size
        self.assertEqual(
            tuple(output.hidden_states.shape), (rows, tokens, model.config.d_model)
        )
        self.assertTrue(torch.isfinite(output.mask_logits).all())
        self.assertTrue(
            torch.allclose(
                output.mask_probs.sum(dim=1), torch.ones(rows, bins), atol=1e-5
            )
        )
        self.assertTrue(
            torch.allclose(output.mask_probs[0], output.mask_probs[1], atol=1e-5)
        )
        self.assertTrue(
            torch.allclose(output.mask_probs[2], output.mask_probs[3], atol=1e-5)
        )

        missing = spectrum.clone()
        missing[:, :, -1] = float("nan")
        masked = model(missing, group_ids, output_attentions=True)
        self.assertTrue(torch.isfinite(masked.mask_logits).all())
        self.assertEqual(tuple(masked.mask_probs.shape), (rows, 7, bins))

        with self.assertRaises(ValueError):
            model(torch.randn(rows, 2, bins), group_ids)

    def test_right_pad_appends_nan_only_when_the_length_is_short(self):
        """NaN is appended on the right only when the frequency length is not a multiple of the patch size."""
        model = _model()
        exact = torch.randn(2, 3, model.patch_size)
        self.assertTrue(torch.equal(model._right_pad(exact), exact))
        short = torch.randn(2, 3, model.patch_size + 1)
        padded = model._right_pad(short)
        self.assertEqual(padded.shape[-1] % model.patch_size, 0)
        self.assertTrue(torch.isnan(padded[:, :, short.shape[-1] :]).all())
        self.assertTrue(torch.equal(padded[:, :, : short.shape[-1]], short))

    def test_a_training_step_reaches_the_output_projection(self):
        """One backward pass sends a finite, nonzero gradient to the output projection."""
        torch.manual_seed(0)
        model = _model().train()
        spectrum = torch.randn(2, 3, 16)
        output = model(spectrum, torch.zeros(2, dtype=torch.long))
        output.mask_probs.sum().backward()
        gradient = model.output_proj.output_layer.weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0.0)

    def test_share_group_logits_replaces_rows_with_the_group_mean(self):
        """Rows in a group are replaced by that group's mean, and an empty batch is returned unchanged."""
        logits = torch.tensor([[[1.0]], [[3.0]], [[5.0]]])
        shared = share_group_logits(logits, torch.tensor([0, 0, 1]))
        self.assertTrue(torch.allclose(shared[0], torch.tensor([[2.0]])))
        self.assertTrue(torch.allclose(shared[1], torch.tensor([[2.0]])))
        self.assertTrue(torch.allclose(shared[2], torch.tensor([[5.0]])))
        empty = torch.randn(0, 7, 4)
        self.assertTrue(
            torch.equal(
                share_group_logits(empty, torch.zeros(0, dtype=torch.long)), empty
            )
        )

    def test_channel_counts_partition_the_batch(self):
        """Channel counts cycle from 1 through 8 and add up exactly to the requested number of rows."""
        self.assertEqual(_channel_counts(1), [1])
        self.assertEqual(_channel_counts(3), [1, 2])
        counts = _channel_counts(20)
        self.assertEqual(sum(counts), 20)
        self.assertTrue(all(1 <= count <= 8 for count in counts))

    def test_load_backbone_weights_keeps_a_mismatched_head(self):
        """A mismatched head keeps its current values, while a missing or mismatched encoder weight raises an error."""
        torch.manual_seed(0)
        model = _model()
        state = model.state_dict()
        prefixed = {f"module.{name}": value.clone() for name, value in state.items()}
        self.assertEqual(load_backbone_weights(model, prefixed), [])

        missing = {
            name: value
            for name, value in state.items()
            if name != "encoder.final_layer_norm.weight"
        }
        with self.assertRaises(RuntimeError):
            load_backbone_weights(model, missing)

        mismatched = {name: value.clone() for name, value in state.items()}
        head = "output_proj.output_layer.weight"
        mismatched[head] = torch.zeros(1, 1)
        before = state[head].clone()
        reset = load_backbone_weights(model, mismatched)
        self.assertIn(head, reset)
        self.assertTrue(torch.equal(model.state_dict()[head], before))

        bad_encoder = {name: value.clone() for name, value in state.items()}
        bad_encoder["encoder.final_layer_norm.weight"] = torch.zeros(1)
        with self.assertRaises(RuntimeError):
            load_backbone_weights(model, bad_encoder)

"""Shape and invariance checks for the AMSDNN encoder layers."""

from __future__ import annotations

import unittest

import torch

from amsdnn.configuration import AMSDNNConfig
from amsdnn.layers import (
    AMSDNNEncoder,
    AMSDNNEncoderBlock,
    AMSDNNLayerNorm,
    AMSDNNRotaryEmbedding,
    CausalConv1d,
    FeedForward,
    FrequencySelfAttention,
    GroupSelfAttention,
    InstanceNorm,
    MHA,
    MLP,
    Patch,
    ResidualBlock,
    _zero_queries_without_keys,
)


def _config() -> AMSDNNConfig:
    return AMSDNNConfig(
        num_layers=1,
        d_model=32,
        d_ff=64,
        num_heads=4,
        d_kv=8,
        dropout_rate=0.0,
    )


class LayerTest(unittest.TestCase):
    def test_patch_left_pads_a_short_tail_with_nan(self):
        """A short tail is left-padded with NaN before it is split into patches."""
        layer = Patch(patch_size=4, patch_stride=4)
        exact = torch.arange(8, dtype=torch.float32)
        patches = layer(exact)
        self.assertEqual(tuple(patches.shape), (2, 4))
        self.assertTrue(torch.equal(patches.reshape(-1), exact))

        short = torch.arange(6, dtype=torch.float32)
        patches = layer(short)
        self.assertEqual(tuple(patches.shape), (2, 4))
        self.assertTrue(torch.isnan(patches[0, :2]).all())
        self.assertTrue(torch.equal(patches[0, 2:], torch.tensor([0.0, 1.0])))
        self.assertTrue(
            torch.equal(patches[1], torch.arange(2, 6, dtype=torch.float32))
        )

    def test_instance_norm_ignores_nan_and_inverts(self):
        """Instance normalization ignores NaN, replaces a zero scale with eps, and inverts arcsinh."""
        layer = InstanceNorm(eps=1e-5, use_arcsinh=False)
        values = torch.tensor([[1.0, 3.0, float("nan")]])
        scaled, (location, scale) = layer(values)
        self.assertTrue(torch.allclose(location, torch.tensor([[2.0]])))
        self.assertTrue(torch.allclose(scale, torch.tensor([[1.0]])))
        self.assertTrue(torch.isnan(scaled[0, 2]))
        restored = layer.inverse(scaled, (location, scale))
        self.assertTrue(torch.allclose(restored[0, :2], values[0, :2]))

        constant = torch.ones(1, 4)
        _scaled, (_location, scale) = layer(constant)
        self.assertTrue(torch.allclose(scale, torch.full((1, 1), layer.eps)))

        curved = InstanceNorm(use_arcsinh=True)
        wave = torch.tensor([[0.0, 2.0, -3.0]])
        scaled, loc_scale = curved(wave)
        self.assertTrue(
            torch.allclose(curved.inverse(scaled, loc_scale), wave, atol=1e-5)
        )

    def test_causal_convolution_ignores_the_future(self):
        """A causal convolution ignores future samples, and the streaming cache keeps the left-pad length."""
        torch.manual_seed(0)
        layer = CausalConv1d(1, 1, kernel_size=3)
        source = torch.randn(1, 1, 8)
        original = layer(source)
        shifted = source.clone()
        shifted[..., -1] += 10.0
        changed = layer(shifted)
        self.assertTrue(torch.allclose(original[..., :-1], changed[..., :-1]))
        self.assertFalse(torch.allclose(original[..., -1:], changed[..., -1:]))

        cache = torch.zeros(1, 1, layer._max_cache_len)
        streamed, updated = layer(source, cache=cache)
        self.assertIsInstance(streamed, torch.Tensor)
        self.assertEqual(streamed.shape[-1], source.shape[-1])
        self.assertEqual(updated.shape[-1], layer._max_cache_len)

        with self.assertRaises(ValueError):
            CausalConv1d(1, 1, kernel_size=3, padding=[1, 0])
        with self.assertRaises(ValueError):
            CausalConv1d(1, 1, kernel_size=3, stride=2, padding=1)

    def test_rotary_embedding_is_identity_at_position_zero(self):
        """Rotary embedding is the identity at position zero and rotates later tokens."""
        config = _config()
        layer = AMSDNNRotaryEmbedding(config)
        query = torch.randn(2, config.num_heads, 4, config.d_kv)
        key = torch.randn_like(query)
        positions = torch.zeros(2, 4, dtype=torch.long)
        cosine, sine = layer(query, positions)
        rotated_query, rotated_key = layer.apply_rotary_pos_emb(
            query, key, cosine, sine
        )
        self.assertTrue(torch.allclose(rotated_query, query, atol=1e-5))
        self.assertTrue(torch.allclose(rotated_key, key, atol=1e-5))

        half = layer.rotate_half(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        self.assertTrue(torch.equal(half, torch.tensor([-3.0, -4.0, 1.0, 2.0])))

        moved = positions.clone()
        moved[:, 1] = 3
        cosine, sine = layer(query, moved)
        rotated_query, _rotated_key = layer.apply_rotary_pos_emb(
            query, key, cosine, sine
        )
        self.assertFalse(torch.allclose(rotated_query[:, :, 1], query[:, :, 1]))

    def test_layer_norm_scales_without_subtracting_the_mean(self):
        """Layer norm scales by the root mean square without subtracting the mean, and a zero input stays finite."""
        layer = AMSDNNLayerNorm(4, eps=1e-6)
        hidden = torch.tensor([[2.0, 2.0, 2.0, 2.0]])
        scaled = layer(hidden)
        expected = hidden * torch.rsqrt(
            hidden.pow(2).mean(-1, keepdim=True) + layer.variance_epsilon
        )
        self.assertTrue(torch.allclose(scaled, expected, atol=1e-5))
        self.assertTrue(torch.isfinite(layer(torch.zeros(1, 4))).all())

    def test_mlp_and_feed_forward_keep_the_model_width(self):
        """The MLP and residual feed-forward keep the model width, and a gated activation is rejected."""
        config = _config()
        hidden = torch.randn(2, 5, config.d_model)
        mlp = MLP(config).eval()
        self.assertEqual(tuple(mlp(hidden).shape), tuple(hidden.shape))
        block = FeedForward(config).eval()
        self.assertEqual(tuple(block(hidden).shape), tuple(hidden.shape))
        self.assertTrue(torch.isfinite(block(hidden)).all())
        config.is_gated_act = True
        with self.assertRaises(AssertionError):
            FeedForward(config)

    def test_attention_zeros_a_query_with_no_valid_key(self):
        """A query with no valid key is zeroed, and rotary attention requires position ids."""
        config = _config()
        batch, length = 1, 3
        hidden = torch.randn(batch, length, config.d_model)
        mask = torch.zeros(batch, 1, length, length)
        mask[:, :, 0, :] = torch.finfo(torch.float32).min
        positions = torch.arange(length).view(1, length)
        attention = MHA(config, use_rope=True).eval()
        with self.assertRaises(AssertionError):
            attention(hidden, mask)
        weights = attention(
            hidden, mask, position_ids=positions, output_attentions=True
        )
        self.assertEqual(tuple(weights.hidden_states.shape), tuple(hidden.shape))
        self.assertTrue(
            torch.allclose(
                weights.hidden_states[:, 0],
                torch.zeros(batch, config.d_model),
                atol=1e-5,
            )
        )
        self.assertEqual(
            tuple(weights.attn_weights.shape), (batch, config.num_heads, length, length)
        )

        plain = MHA(config, use_rope=False).eval()
        eager = plain(hidden, mask, output_attentions=True).hidden_states
        sdpa = plain._sdpa_attention(
            plain.q(hidden)
            .view(batch, length, config.num_heads, config.d_kv)
            .transpose(1, 2),
            plain.k(hidden)
            .view(batch, length, config.num_heads, config.d_kv)
            .transpose(1, 2),
            plain.v(hidden)
            .view(batch, length, config.num_heads, config.d_kv)
            .transpose(1, 2),
            mask,
        )[0]
        self.assertEqual(
            tuple(sdpa.shape), (batch, config.num_heads, length, config.d_kv)
        )
        self.assertTrue(torch.isfinite(eager).all())

        output = torch.ones(1, 1, 2, 2)
        attn = torch.ones(1, 1, 2, 2)
        invalid = torch.zeros(1, 1, 2, 2)
        invalid[:, :, 1, :] = torch.finfo(torch.float32).min
        cleared, cleared_weights = _zero_queries_without_keys(output, attn, invalid)
        self.assertTrue(torch.equal(cleared[:, :, 0], output[:, :, 0]))
        self.assertTrue(
            torch.equal(cleared[:, :, 1], torch.zeros_like(output[:, :, 1]))
        )
        self.assertTrue(
            torch.equal(cleared_weights[:, :, 1], torch.zeros_like(attn[:, :, 1]))
        )

    def test_frequency_and_group_attention_keep_the_token_shape(self):
        """Frequency and group attention keep the token shape and return weights when asked."""
        config = _config()
        rows, tokens = 4, 5
        hidden = torch.randn(rows, tokens, config.d_model)
        positions = torch.arange(tokens).view(1, tokens)
        frequency_mask = torch.zeros(rows, 1, 1, tokens)
        frequency = FrequencySelfAttention(config).eval()
        frequency_out = frequency(
            hidden, frequency_mask, positions, output_attentions=True
        )
        self.assertEqual(tuple(frequency_out.hidden_states.shape), tuple(hidden.shape))
        self.assertIsNotNone(frequency_out.attn_weights)

        group_mask = torch.zeros(tokens, 1, rows, rows)
        group = GroupSelfAttention(config).eval()
        group_out = group(hidden, group_mask, output_attentions=True)
        self.assertEqual(tuple(group_out.hidden_states.shape), tuple(hidden.shape))
        self.assertEqual(
            tuple(group_out.attn_weights.shape),
            (tokens, config.num_heads, rows, rows),
        )

    def test_residual_block_projects_the_last_axis(self):
        """A residual block projects the last axis to the requested width and applies layer norm."""
        block = ResidualBlock(
            4, 8, 6, "relu", dropout_p=0.0, use_layer_norm=True
        ).eval()
        values = torch.randn(3, 4)
        projected = block(values)
        self.assertEqual(tuple(projected.shape), (3, 6))
        self.assertTrue(torch.isfinite(projected).all())
        self.assertIsInstance(block.layer_norm, AMSDNNLayerNorm)

    def test_encoder_keeps_attention_inside_a_record(self):
        """The encoder attends only inside one record and collects the weights from every layer."""
        config = _config()
        rows, tokens = 4, 5
        embeds = torch.randn(rows, tokens, config.d_model)
        group_ids = torch.tensor([0, 0, 1, 1])
        encoder = AMSDNNEncoder(config).eval()
        first = encoder(embeds, group_ids=group_ids)
        self.assertEqual(tuple(first.last_hidden_state.shape), tuple(embeds.shape))

        changed = embeds.clone()
        changed[2:] += 3.0
        second = encoder(changed, group_ids=group_ids)
        self.assertTrue(
            torch.allclose(
                first.last_hidden_state[:2], second.last_hidden_state[:2], atol=1e-5
            )
        )
        self.assertFalse(
            torch.allclose(first.last_hidden_state[2:], second.last_hidden_state[2:])
        )

        with_weights = encoder(embeds, group_ids=group_ids, output_attentions=True)
        self.assertEqual(
            len(with_weights.all_time_self_attn_weights), config.num_layers
        )
        self.assertEqual(
            len(with_weights.all_group_self_attn_weights), config.num_layers
        )

        block = AMSDNNEncoderBlock(config).eval()
        frequency_mask = encoder._expand_and_invert_time_attention_mask(
            torch.ones(rows, tokens), torch.float32
        )
        group_mask = encoder._construct_and_invert_group_time_mask(
            group_ids, torch.ones(rows, tokens), torch.float32
        )
        self.assertEqual(tuple(frequency_mask.shape), (rows, 1, 1, tokens))
        self.assertEqual(float(frequency_mask[0, 0, 0, 0]), 0.0)
        self.assertEqual(tuple(group_mask.shape), (tokens, 1, rows, rows))
        self.assertEqual(float(group_mask[0, 0, 0, 1]), 0.0)
        self.assertEqual(float(group_mask[0, 0, 0, 2]), torch.finfo(torch.float32).min)
        block_out = block(
            embeds,
            position_ids=torch.arange(tokens).view(1, tokens),
            attention_mask=frequency_mask,
            group_time_mask=group_mask,
            output_attentions=True,
        )
        self.assertEqual(tuple(block_out.hidden_states.shape), tuple(embeds.shape))
        self.assertIsNotNone(block_out.time_self_attn_weights)
        self.assertIsNotNone(block_out.group_self_attn_weights)

    def test_dropped_tokens_become_the_dtype_minimum(self):
        """Dropped tokens become the dtype minimum in the additive attention mask."""
        binary = torch.tensor([[1.0, 0.0]])
        additive = AMSDNNEncoder._expand_and_invert_time_attention_mask(
            binary, torch.float32
        )
        self.assertEqual(float(additive[0, 0, 0, 0]), 0.0)
        self.assertEqual(float(additive[0, 0, 0, 1]), torch.finfo(torch.float32).min)
        with self.assertRaises(AssertionError):
            AMSDNNEncoder._expand_and_invert_time_attention_mask(
                binary[:, None, :], torch.float32
            )

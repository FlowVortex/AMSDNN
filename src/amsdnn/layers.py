from typing import Union, Tuple

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from transformers.activations import ACT2FN
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS

try:
    from transformers.utils.generic import maybe_autocast
except ImportError:
    from contextlib import contextmanager

    @contextmanager
    def maybe_autocast(device_type=None, enabled=True):  # type: ignore[misc]
        with torch.autocast(device_type=device_type, enabled=enabled):
            yield


from .configuration import AMSDNNConfig
from .outputs import AttentionOutput, AMSDNNEncoderBlockOutput, AMSDNNEncoderOutput


def _zero_queries_without_keys(
    attn_output: torch.Tensor,
    attn_weights: torch.Tensor | None,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Set an attention row to zero when every key is invalid.

    A row of ``-inf`` scores makes softmax emit NaN. That NaN would otherwise
    ride the residual into group attention and reach channels that are valid.
    Valid queries are multiplied by one, so their values and gradients stay put.

    Arguments
    ----------
    attn_output
        Attention result of shape ``[batch, heads, queries, head_dim]``.
    attn_weights
        Softmax weights, or ``None`` when the SDPA path does not return them.
    mask
        Additive mask. A key is invalid when its score is near the dtype minimum.

    Returns
    -------
        The output and weights with invalid query rows replaced by zeros.
    """
    valid_key = mask > (torch.finfo(mask.dtype).min / 2)
    has_key = valid_key.any(dim=-1, keepdim=True)
    attn_output = torch.where(has_key, attn_output, torch.zeros_like(attn_output))
    if attn_weights is not None:
        attn_weights = torch.where(
            has_key, attn_weights, torch.zeros_like(attn_weights)
        )
    return attn_output, attn_weights


class Patch(nn.Module):
    """
    Split the last axis into patches, left-padding with NaN when needed.

    The cut model does not use this module. Left padding would move cut
    index ``i`` into a later patch, so ``AMSDNNModel`` right-pads instead.
    """

    def __init__(self, patch_size: int, patch_stride: int) -> None:
        """
        Store the patch width and the step between patches.

        Arguments
        ----------
        patch_size
            Number of values in one patch.
        patch_stride
            Distance between the starts of adjacent patches.

        Returns
        -------
            None
        """
        super().__init__()
        self.patch_size = patch_size
        self.patch_stride = patch_stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Unfold the last axis into patches.

        Arguments
        ----------
        x
            Tensor whose last axis is the sequence to split.

        Returns
        -------
            Patches of shape ``[..., num_patches, patch_size]``. A short tail
            is padded with NaN on the left.
        """
        length = x.shape[-1]

        if length % self.patch_size != 0:
            padding_size = (
                *x.shape[:-1],
                self.patch_size - (length % self.patch_size),
            )
            padding = torch.full(
                size=padding_size, fill_value=torch.nan, dtype=x.dtype, device=x.device
            )
            x = torch.concat((padding, x), dim=-1)

        x = x.unfold(dimension=-1, size=self.patch_size, step=self.patch_stride)
        return x


class InstanceNorm(nn.Module):
    """
    Standardize along the last dimension and optionally apply arcsinh.
    """

    def __init__(self, eps: float = 1e-5, use_arcsinh: bool = False) -> None:
        """
        Store the numerical floor and the arcsinh switch.

        Arguments
        ----------
        eps
            Scale used when a row has zero variance.
        use_arcsinh
            Apply arcsinh after standardization when true. The inverse uses sinh.

        Returns
        -------
            None
        """
        super().__init__()
        self.eps = eps
        self.use_arcsinh = use_arcsinh

    def forward(
        self,
        x: torch.Tensor,
        loc_scale: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        Standardize each row, ignoring NaN values in the mean and variance.

        Arguments
        ----------
        x
            Tensor standardized along its last axis.
        loc_scale
            Location and scale from a previous call. ``None`` computes them
            from ``x``. A zero scale is replaced by ``eps``.

        Returns
        -------
            The standardized tensor, in the original dtype, and the
            ``(location, scale)`` pair used to produce it.
        """
        orig_dtype = x.dtype
        x = x.to(torch.float32)
        if loc_scale is None:
            loc = torch.nan_to_num(torch.nanmean(x, dim=-1, keepdim=True), nan=0.0)
            scale = torch.nan_to_num(
                (x - loc).square().nanmean(dim=-1, keepdim=True).sqrt(), nan=1.0
            )
            scale = torch.where(scale == 0, self.eps, scale)
        else:
            loc, scale = loc_scale

        scaled_x = (x - loc) / scale

        if self.use_arcsinh:
            scaled_x = torch.arcsinh(scaled_x)

        return scaled_x.to(orig_dtype), (loc, scale)

    def inverse(
        self,
        x: torch.Tensor,
        loc_scale: tuple[torch.Tensor, torch.Tensor],
        output_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """
        Undo instance normalization.

        Arguments
        ----------
        x
            Standardized values.
        loc_scale
            Location and scale returned by ``forward``.
        output_dtype
            Cast the result to this dtype. ``None`` keeps float32.

        Returns
        -------
            Values on the original scale.
        """
        x = x.to(torch.float32)
        loc, scale = loc_scale

        if self.use_arcsinh:
            x = torch.sinh(x)

        x = x * scale + loc

        return x if output_dtype is None else x.to(output_dtype)


class CausalConv1d(nn.Conv1d):
    """
    A 1D causal convolution layer for time series modeling.

    This module behaves like ``nn.Conv1d`` but ensures that the output at each
    time step only depends on the current and previous positions. It is
    therefore suitable for forecasting, autoregressive decoding, and other
    temporal tasks where future information must not leak into the present.

    The layer supports two padding modes:

    - ``padding=None``: the layer automatically chooses left padding so the
      convolution is strictly causal.
    - ``padding=int`` or ``padding=[left, right]``: the caller can explicitly
      control how much context is visible on both sides.

    Arguments
    ----------
    in_channels
        Number of input channels in the sequence tensor.
    out_channels
        Number of output channels produced by the convolution.
    kernel_size
        Size of the temporal convolution kernel.
    stride
        Stride of the convolution along the time axis.
    padding
        Padding configuration. If ``None``, causal left padding is applied
        automatically. If an integer is provided, the same amount of padding is
        used on both sides. If a list of length 2 is provided, it is interpreted
        as ``[left_padding, right_padding]``.
    dilation
        Dilation factor for the convolution kernel.
    groups
        Number of blocked connections from input channels to output channels.
    bias
        Whether to include a learnable bias term.
    padding_mode
        Padding mode used by the parent ``nn.Conv1d`` implementation.
    device
        Optional device on which the parameters are initialized.
    dtype
        Optional data type used for parameter initialization.

    Returns
    -------
    torch.Tensor or tuple[torch.Tensor, torch.Tensor]
        If ``cache`` is not provided, returns the causal convolution output with
        shape [batch_size, out_channels, seq_length_out]. If ``cache`` is
        provided, returns ``(output, updated_cache)`` where ``updated_cache``
        contains the most recent causal context for incremental inference.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Union[str, int] = None,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
        device=None,
        dtype=None,
    ) -> None:
        self.cache_drop_size = None
        if padding is None:
            self._left_padding = kernel_size - 1
            self._right_padding = stride - 1
        else:
            if stride != 1 and padding != kernel_size - 1:
                raise ValueError("No striding allowed for non-symmetric convolutions!")
            if isinstance(padding, int):
                self._left_padding = padding
                self._right_padding = padding
            elif (
                isinstance(padding, list)
                and len(padding) == 2
                and padding[0] + padding[1] == kernel_size - 1
            ):
                self._left_padding = padding[0]
                self._right_padding = padding[1]
            else:
                raise ValueError(f"Invalid padding param: {padding}!")

        self._max_cache_len = self._left_padding

        super(CausalConv1d, self).__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode,
            device=device,
            dtype=dtype,
        )

    def update_cache(
        self, x: torch.FloatTensor, cache: torch.FloatTensor = None
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor]:
        """
        Update the causal cache and prepare the padded input for convolution.

        Arguments
        ----------
        x
            Input tensor with shape [batch_size, channels, seq_length].
        cache
            Optional cached context from the previous forward call. When provided,
            it is concatenated to the left of the current input so incremental
            inference can reuse historical context without recomputing it.

        Returns
        -------
        new_x
            The padded or concatenated input tensor that will be passed to the
            underlying convolution layer.
        next_cache
            The updated cache tensor containing the most recent causal context.
        """
        if cache is None:
            new_x = F.pad(x, pad=(self._left_padding, self._right_padding))
            next_cache = cache
        else:
            new_x = F.pad(x, pad=(0, self._right_padding))
            new_x = torch.cat([cache, new_x], dim=-1)
            if self.cache_drop_size is not None and self.cache_drop_size > 0:
                next_cache = new_x[:, :, : -self.cache_drop_size]
            else:
                next_cache = new_x
            next_cache = next_cache[:, :, -self._max_cache_len :]
        return new_x, next_cache

    def forward(
        self, x: torch.FloatTensor, cache: torch.FloatTensor = None
    ) -> Union[torch.FloatTensor, Tuple[torch.FloatTensor, torch.FloatTensor]]:
        """
        Apply the causal convolution.

        Arguments
        ----------
        x
            Input tensor with shape [batch_size, channels, seq_length].
        cache
            Optional cached context from the previous step. If provided, the
            method returns both the convolution output and the updated cache.

        Returns
        -------
        torch.Tensor or tuple[torch.Tensor, torch.Tensor]
            If ``cache`` is ``None``, returns only the convolution output.
            Otherwise returns ``(output, cache)`` for streaming or incremental
            inference.
        """
        x, cache = self.update_cache(x, cache=cache)
        x = super().forward(x)
        if cache is None:
            return x
        else:
            return x, cache


class AMSDNNRotaryEmbedding(nn.Module):
    """
    Apply rotary position embeddings to query and key tensors.

    This implementation follows the transformers v5 pattern for RotaryEmbedding classes,
    which enables automatic buffer reinitialization via the base `_init_weights` method.

    Implementation adapted from:
    https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py
    """

    inv_freq: torch.Tensor  # type hint for register_buffer

    def __init__(self, config: AMSDNNConfig, device=None):
        """
        Build the inverse-frequency buffer from the model config.

        Arguments
        ----------
        config
            Supplies ``rope_theta`` and ``d_kv``.
        device
            Device of the inverse-frequency buffer. ``None`` uses the default device.

        Returns
        -------
            None
        """
        super().__init__()

        self.config = config
        self.rope_type = "default"
        inv_freq, self.attention_scaling = self.compute_default_rope_parameters(
            config, device
        )

        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)

    @staticmethod
    def compute_default_rope_parameters(
        config: AMSDNNConfig,
        device: torch.device | None = None,
        seq_len: int | None = None,
    ) -> tuple[torch.Tensor, float]:
        """
        Compute the inverse frequencies for rotary embeddings.

        Arguments
        ----------
        config
            Supplies ``rope_theta`` as the base and ``d_kv`` as the head width.
        device
            Device of the returned frequency tensor. ``None`` uses the default device.
        seq_len
            Unused. Kept so the signature matches the transformers helper.

        Returns
        -------
            The inverse-frequency tensor and an attention scale of 1.
        """
        base = config.rope_theta
        dim = config.d_kv

        attention_factor = 1.0  # Unused in default RoPE

        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, dim, 2, dtype=torch.int64).to(
                    device=device, dtype=torch.float
                )
                / dim
            )
        )
        return inv_freq, attention_factor

    @torch.no_grad()
    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the cosine and sine tables for the given positions.

        Arguments
        ----------
        x
            Query or key tensor. Its dtype and device are used for the tables.
            Shape ``[batch, heads, seq_len, head_size]``.
        position_ids
            Integer position of each token. Shape ``[batch, seq_len]``.

        Returns
        -------
            Cosine and sine tensors broadcastable onto the query and key.
        """
        # x: [bs, num_attention_heads, seq_len, head_size]
        inv_freq_expanded = (
            self.inv_freq[None, :, None]
            .float()
            .expand(position_ids.shape[0], -1, 1)
            .to(x.device)
        )
        position_ids_expanded = position_ids[:, None, :].float()
        # Force float32 since bfloat16 loses precision on long contexts
        # See https://github.com/huggingface/transformers/pull/29285
        device_type = x.device.type
        device_type = (
            device_type
            if isinstance(device_type, str) and device_type != "mps"
            else "cpu"
        )
        with maybe_autocast(device_type=device_type, enabled=False):
            freqs = (
                inv_freq_expanded.float() @ position_ids_expanded.float()
            ).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    @staticmethod
    def rotate_half(x):
        """
        Swap the two halves of the last axis and negate the second half.

        Arguments
        ----------
        x
            Tensor whose last axis has an even width.

        Returns
        -------
            ``[-x2, x1]`` along the last axis.
        """
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    @staticmethod
    def apply_rotary_pos_emb(
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Rotate the query and key with the precomputed cosine and sine tables.

        Arguments
        ----------
        q
            Query tensor.
        k
            Key tensor.
        cos
            Cosine table of shape ``[batch, seq_len, head_dim]``.
        sin
            Sine table of the same shape as ``cos``.
        unsqueeze_dim
            Axis inserted into ``cos`` and ``sin`` so they broadcast onto ``q``
            and ``k``. Use 1 when those tensors are ``[batch, heads, seq_len, head_dim]``.
            Use 2 when they are ``[batch, seq_len, heads, head_dim]``.

        Returns
        -------
            The rotated query and the rotated key.
        """
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        q_embed = (q * cos) + (AMSDNNRotaryEmbedding.rotate_half(q) * sin)
        k_embed = (k * cos) + (AMSDNNRotaryEmbedding.rotate_half(k) * sin)
        return q_embed, k_embed


class AMSDNNLayerNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        """
        Build a T5-style layer norm with no bias and no mean subtraction.

        Arguments
        ----------
        hidden_size
            Width of the last axis that is rescaled.
        eps
            Added inside the variance square root.

        Returns
        -------
            None
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        """
        Rescale the last axis by the inverse root-mean-square.

        Arguments
        ----------
        hidden_states
            Tensor whose last axis has length ``hidden_size``.

        Returns
        -------
            The rescaled tensor, cast back to the input dtype.
        """
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)

        # convert into half-precision if necessary
        if self.weight.dtype in [torch.float16, torch.bfloat16]:
            hidden_states = hidden_states.to(self.weight.dtype)

        return self.weight * hidden_states


# This is how transformers keeps track of LayerNorm classes ¯\_(ツ)_/¯
ALL_LAYERNORM_LAYERS.append(AMSDNNLayerNorm)  # type: ignore


class MLP(nn.Module):
    """
    Two-layer feed-forward network used inside an encoder block.
    """

    def __init__(self, config: AMSDNNConfig):
        """
        Build the up projection, activation, and down projection.

        Arguments
        ----------
        config
            Supplies ``d_model``, ``d_ff``, ``dropout_rate``, and ``dense_act_fn``.

        Returns
        -------
            None
        """
        super().__init__()
        self.wi = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.wo = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout_rate)
        self.act = ACT2FN[config.dense_act_fn]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Apply the up projection, activation, dropout, and down projection.

        Arguments
        ----------
        hidden_states
            Token states of shape ``[..., d_model]``.

        Returns
        -------
            Token states of shape ``[..., d_model]``.
        """
        hidden_states = self.wi(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.wo(hidden_states)
        return hidden_states


class FeedForward(nn.Module):
    """
    Pre-norm residual feed-forward layer.
    """

    def __init__(self, config: AMSDNNConfig):
        """
        Build the layer norm and the plain MLP.

        Arguments
        ----------
        config
            Architecture fields. ``is_gated_act`` must be false.

        Returns
        -------
            None
        """
        super().__init__()

        assert not config.is_gated_act, "gated activations are unsupported"
        self.mlp: nn.Module = MLP(config)
        self.layer_norm = AMSDNNLayerNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Add the MLP output to the residual stream.

        Arguments
        ----------
        hidden_states
            Token states of shape ``[..., d_model]``.

        Returns
        -------
            The residual sum, same shape as ``hidden_states``.
        """
        forwarded_states = self.layer_norm(hidden_states)
        forwarded_states = self.mlp(forwarded_states)
        hidden_states = hidden_states + self.dropout(forwarded_states)
        return hidden_states


class MHA(nn.Module):
    """
    Multi-head attention with an optional rotary embedding.
    """

    def __init__(self, config: AMSDNNConfig, use_rope: bool = True):
        """
        Build the query, key, value, and output projections.

        Arguments
        ----------
        config
            Supplies ``d_model``, ``d_kv``, ``num_heads``, and ``dropout_rate``.
        use_rope
            Attach a rotary embedding when true. Group attention sets this false
            because channel rows have no order.

        Returns
        -------
            None
        """
        super().__init__()
        self.d_model: int = config.d_model
        self.kv_proj_dim: int = config.d_kv
        self.n_heads: int = config.num_heads
        self.dropout: float = config.dropout_rate
        self.inner_dim: int = self.n_heads * self.kv_proj_dim
        self.config = config

        self.q = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.k = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.v = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.o = nn.Linear(self.inner_dim, self.d_model, bias=False)

        self.use_rope = use_rope
        if use_rope:
            self.rope_embed = AMSDNNRotaryEmbedding(config=config)

    def _eager_attention(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute attention with explicit scores and a softmax.

        Arguments
        ----------
        query_states
            Queries of shape ``[batch, heads, seq_len, d_kv]``.
        key_states
            Keys of the same shape.
        value_states
            Values of the same shape.
        mask
            Additive mask of shape ``[batch, heads, query_len, key_len]``.
            Invalid keys are near the dtype minimum.

        Returns
        -------
            Attention output of shape ``[batch, heads, seq_len, d_kv]`` and
            the softmax weights. Query rows with no valid key are zeroed.
        """
        # Compute attention weights (no scaling)
        scores = torch.matmul(
            query_states, key_states.transpose(3, 2)
        )  # "bnqd,bnkd->bnqk"
        scores += mask
        attn_weights = nn.functional.softmax(scores.float(), dim=-1).type_as(scores)
        attn_weights = nn.functional.dropout(
            attn_weights, p=self.dropout, training=self.training
        )
        attn_output = torch.matmul(attn_weights, value_states)
        return _zero_queries_without_keys(attn_output, attn_weights, mask)

    def _sdpa_attention(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, None]:
        """
        Compute attention with scaled dot-product attention.

        The scale is 1 so the scores match the eager path. This path does not
        return weights.

        Arguments
        ----------
        query_states
            Queries of shape ``[batch, heads, seq_len, d_kv]``.
        key_states
            Keys of the same shape.
        value_states
            Values of the same shape.
        mask
            Additive mask of shape ``[batch, heads, query_len, key_len]``.
            Zero keeps a key and the dtype minimum drops it.

        Returns
        -------
            Attention output of shape ``[batch, heads, seq_len, d_kv]``, and
            ``None`` in place of the weights.
        """
        attn_output = nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            scale=1.0,  # Match eager implementation (no scaling)
        )
        attn_output, _ = _zero_queries_without_keys(attn_output, None, mask)
        return attn_output, None

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask: torch.Tensor,
        encoder_states: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        output_attentions: bool = False,
    ) -> AttentionOutput:
        """
        Project the hidden states and run eager or SDPA attention.

        Arguments
        ----------
        hidden_states
            Input of shape ``[batch, seq_len, d_model]``.
        mask
            Additive mask of shape ``[batch, heads, query_len, key_len]``.
        encoder_states
            Reserved for cross-attention. ``None`` uses self-attention.
        position_ids
            Token positions for the rotary embedding. Required when ``use_rope``
            is true.
        output_attentions
            Return softmax weights when true. This forces the eager path.

        Returns
        -------
            Hidden states of shape ``[batch, seq_len, d_model]`` and, when
            requested, the attention weights.
        """
        if self.use_rope:
            assert (
                position_ids is not None
            ), "position_ids must be provided when self.use_rope=True"

        # Force eager attention if output_attentions is True (only eager returns weights)
        attn_implementation = self.config._attn_implementation
        if output_attentions:
            attn_implementation = "eager"

        seq_length = hidden_states.shape[1]

        def shape(states: torch.Tensor) -> torch.Tensor:
            """
            Split the last axis into heads.

            Arguments
            ----------
            states
                Tensor of shape ``[batch, seq_len, num_heads * d_kv]``.

            Returns
            -------
                Tensor of shape ``[batch, heads, seq_len, d_kv]``.
            """
            return rearrange(
                states,
                "b s (h d) -> b h s d",
                h=self.n_heads,
                s=seq_length,
                d=self.kv_proj_dim,
            )

        def unshape(states: torch.Tensor) -> torch.Tensor:
            """
            Merge the head axis back into the last dimension.

            Arguments
            ----------
            states
                Tensor of shape ``[batch, heads, seq_len, d_kv]``.

            Returns
            -------
                Tensor of shape ``[batch, seq_len, num_heads * d_kv]``.
            """
            return rearrange(
                states,
                "b h s d -> b s (h d)",
                h=self.n_heads,
                s=seq_length,
                d=self.kv_proj_dim,
            )

        # Construct query states
        query_states = shape(self.q(hidden_states))
        is_cross_attention = encoder_states is not None

        # Construct key/value states
        if is_cross_attention:
            key_states = shape(self.k(encoder_states))
            value_states = shape(self.v(encoder_states))
        else:
            key_states = shape(self.k(hidden_states))
            value_states = shape(self.v(hidden_states))
            if self.use_rope:
                cos, sin = self.rope_embed(value_states, position_ids)
                query_states, key_states = AMSDNNRotaryEmbedding.apply_rotary_pos_emb(
                    query_states, key_states, cos, sin
                )

        if attn_implementation == "sdpa":
            attn_output, attn_weights = self._sdpa_attention(
                query_states, key_states, value_states, mask
            )
        else:  # eager
            attn_output, attn_weights = self._eager_attention(
                query_states, key_states, value_states, mask
            )

        # Project attention output
        attn_output = unshape(attn_output)
        attn_output = self.o(attn_output)

        return AttentionOutput(
            hidden_states=attn_output,
            attn_weights=attn_weights if output_attentions else None,
        )


class FrequencySelfAttention(nn.Module):
    """
    Pre-norm self-attention along the frequency-token axis, with rotary embeddings.
    """

    def __init__(self, config: AMSDNNConfig):
        """
        Build the frequency attention layer.

        Arguments
        ----------
        config
            Width, depth, dropout, and rotary base.

        Returns
        -------
            None
        """
        super().__init__()
        self.self_attention = MHA(config, use_rope=True)
        self.layer_norm = AMSDNNLayerNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        output_attentions: bool = False,
    ) -> AttentionOutput:
        """
        Attend across frequency tokens of one channel row.

        Arguments
        ----------
        hidden_states
            Token states of shape ``[channel_rows, tokens, d_model]``.
        attention_mask
            Additive mask over frequency tokens.
        position_ids
            Position of each frequency token, used by the rotary embedding.
        output_attentions
            Return the softmax weights when true.

        Returns
        -------
            Residual-updated hidden states and optional attention weights.
        """
        normed_hidden_states = self.layer_norm(hidden_states)
        attention_output: AttentionOutput = self.self_attention(
            normed_hidden_states,
            position_ids=position_ids,
            mask=attention_mask,
            output_attentions=output_attentions,
        )
        hidden_states = hidden_states + self.dropout(attention_output[0])

        return AttentionOutput(
            hidden_states=hidden_states, attn_weights=attention_output.attn_weights
        )


class GroupSelfAttention(nn.Module):
    """
    Self-attention along the batch axis, masked to one multivariate record.

    The batch and token axes are swapped because attention runs on the
    second axis. Rotary embeddings are off because channel rows have no order.
    """

    def __init__(self, config: AMSDNNConfig):
        """
        Build group attention without a rotary embedding.

        Arguments
        ----------
        config
            Width, head size, and dropout.

        Returns
        -------
            None
        """
        super().__init__()
        # we don't use RoPE here because there's no natural ordering along the batch axis
        self.self_attention = MHA(config, use_rope=False)
        self.layer_norm = AMSDNNLayerNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        output_attentions: bool = False,
    ) -> AttentionOutput:
        """
        Attend across channel rows that share a record.

        Arguments
        ----------
        hidden_states
            Token states of shape ``[channel_rows, tokens, d_model]``.
        attention_mask
            Additive mask that keeps tokens from the same record and drops
            padding. The encoder builds this mask.
        output_attentions
            Return the softmax weights when true.

        Returns
        -------
            Hidden states in the original axis order, plus optional weights.
        """
        # flip time and batch axes because attention operates along dim=-2
        hidden_states = rearrange(hidden_states, "batch time d -> time batch d")
        normed_hidden_states = self.layer_norm(hidden_states)
        attention_output: AttentionOutput = self.self_attention(
            normed_hidden_states,
            mask=attention_mask,
            output_attentions=output_attentions,
        )
        hidden_states = hidden_states + self.dropout(attention_output[0])
        # flip time and batch axes back to their original position
        hidden_states = rearrange(hidden_states, "time batch d -> batch time d")

        return AttentionOutput(
            hidden_states=hidden_states, attn_weights=attention_output.attn_weights
        )


class ResidualBlock(nn.Module):
    """
    Residual projection used for the input embedding and the cut head.
    """

    def __init__(
        self,
        in_dim: int,
        h_dim: int,
        out_dim: int,
        act_fn_name: str,
        dropout_p: float = 0.0,
        use_layer_norm: bool = False,
    ) -> None:
        """
        Build the hidden, output, and residual projections.

        Arguments
        ----------
        in_dim
            Width of the incoming last axis.
        h_dim
            Width of the hidden activation.
        out_dim
            Width of the output last axis.
        act_fn_name
            Activation name, such as ``relu``.
        dropout_p
            Dropout applied after the output projection.
        use_layer_norm
            Apply a T5-style layer norm to the residual sum when true.

        Returns
        -------
            None
        """
        super().__init__()

        self.dropout = nn.Dropout(dropout_p)
        self.hidden_layer = nn.Linear(in_dim, h_dim)
        self.act = ACT2FN[act_fn_name]
        self.output_layer = nn.Linear(h_dim, out_dim)
        self.residual_layer = nn.Linear(in_dim, out_dim)

        self.use_layer_norm = use_layer_norm
        if use_layer_norm:
            self.layer_norm = AMSDNNLayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add a nonlinear projection to a linear skip connection.

        Arguments
        ----------
        x
            Input whose last axis has width ``in_dim``.

        Returns
        -------
            Tensor whose last axis has width ``out_dim``.
        """
        hid = self.act(self.hidden_layer(x))
        out = self.dropout(self.output_layer(hid))
        res = self.residual_layer(x)

        out = out + res

        if self.use_layer_norm:
            return self.layer_norm(out)
        return out


class AMSDNNEncoderBlock(nn.Module):
    """
    One encoder block: frequency attention, then group attention, then a feed-forward layer.
    """

    def __init__(self, config: AMSDNNConfig):
        """
        Stack the three sublayers of one block.

        Arguments
        ----------
        config
            Width, head count, and dropout shared by the three sublayers.

        Returns
        -------
            None
        """
        super().__init__()
        assert not getattr(config, "is_decoder", False)

        self.layer = nn.ModuleList()
        self.layer.append(FrequencySelfAttention(config))
        self.layer.append(GroupSelfAttention(config))
        self.layer.append(FeedForward(config))

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        group_time_mask: torch.Tensor,
        output_attentions: bool = False,
    ) -> AMSDNNEncoderBlockOutput:
        """
        Run frequency attention, group attention, and the feed-forward layer.

        Arguments
        ----------
        hidden_states
            Token states of shape ``[channel_rows, tokens, d_model]``.
        position_ids
            Position of each frequency token.
        attention_mask
            Additive mask for frequency attention.
        group_time_mask
            Additive mask that keeps tokens inside one record.
        output_attentions
            Request attention weights from the two attention sublayers.

        Returns
        -------
            The updated hidden states and the two optional weight tensors.
        """
        # apply time attention
        frequency_self_attn_output = self.layer[0](
            hidden_states=hidden_states,
            position_ids=position_ids,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
        )
        hidden_states = frequency_self_attn_output.hidden_states

        # apply group attention
        group_self_attn_output = self.layer[1](
            hidden_states=hidden_states,
            attention_mask=group_time_mask,
            output_attentions=output_attentions,
        )
        hidden_states = group_self_attn_output.hidden_states

        # apply feed forward layer
        hidden_states = self.layer[2](hidden_states)

        return AMSDNNEncoderBlockOutput(
            hidden_states=hidden_states,
            time_self_attn_weights=frequency_self_attn_output.attn_weights,
            group_self_attn_weights=group_self_attn_output.attn_weights,
        )


class AMSDNNEncoder(nn.Module):
    """
    Stack of encoder blocks with a final layer norm.

    ``group_ids`` restrict attention to the channel rows of one record.
    ``attention_mask`` uses 1 for a valid frequency token and 0 for padding.
    """

    def __init__(self, config: AMSDNNConfig):
        """
        Build ``num_layers`` encoder blocks and the final layer norm.

        Arguments
        ----------
        config
            Depth, width, and dropout of the stack.

        Returns
        -------
            None
        """
        super().__init__()

        assert not getattr(config, "is_decoder", False)

        self.block = nn.ModuleList(
            [AMSDNNEncoderBlock(config) for _ in range(config.num_layers)]
        )
        self.final_layer_norm = AMSDNNLayerNorm(
            config.d_model, eps=config.layer_norm_epsilon
        )
        self.dropout = nn.Dropout(config.dropout_rate)

    @staticmethod
    def _expand_and_invert_time_attention_mask(
        attention_mask: torch.Tensor, floating_type: torch.dtype
    ) -> torch.Tensor:
        """
        Turn a binary token mask into an additive attention mask.

        Arguments
        ----------
        attention_mask
            Binary mask of shape ``[batch, seq_len]``. 1 keeps a token and 0 drops it.
        floating_type
            Dtype of the additive mask. Dropped keys use this dtype's minimum.

        Returns
        -------
            Additive mask of shape ``[batch, 1, 1, seq_len]``.
        """
        assert (
            attention_mask.ndim == 2
        ), "attention_mask must have shape (batch, seq_len)"

        # Add new dims for attention heads and q_len
        attention_mask = attention_mask[:, None, None, :]

        # Invert binary mask to float mask which can be added to attention scores
        attention_mask = attention_mask.to(dtype=floating_type)
        attention_mask = (1.0 - attention_mask) * torch.finfo(floating_type).min
        return attention_mask

    @staticmethod
    def _construct_and_invert_group_time_mask(
        group_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        floating_type: torch.dtype,
    ) -> torch.Tensor:
        """
        Build the mask that keeps attention inside one record and one valid token.

        Arguments
        ----------
        group_ids
            Record id of each channel row. Shape ``[channel_rows]``.
        attention_mask
            Binary token mask of shape ``[channel_rows, tokens]``.
        floating_type
            Dtype of the additive mask when the product is not already floating.

        Returns
        -------
            Additive mask of shape ``[tokens, 1, channel_rows, channel_rows]``.
            A query may attend only to keys from the same record that are valid tokens.
        """
        # construct group_mask (batch, batch) from group ids
        # a cell is True if both row and col had the same group id
        group_mask = group_ids[:, None] == group_ids[None, :]
        # outer product of group_mask and attention_mask (time_mask)
        # group_time_mask combines group and time masks to ensure that attention only uses
        # tokens from the same group which are also not masked in time
        group_time_mask = torch.einsum("qb, bt -> qbt", group_mask, attention_mask)

        if torch.is_floating_point(group_time_mask):
            # this ensures that mixed precision training does not overflow
            floating_type = group_time_mask.dtype

        # reshape mask to shape of attention scores
        group_time_mask = rearrange(group_time_mask, "q b t -> t 1 q b")
        group_time_mask = (1.0 - group_time_mask) * torch.finfo(floating_type).min

        return group_time_mask

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        *,
        group_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        output_attentions: bool = False,
    ) -> AMSDNNEncoderOutput:
        """
        Run every encoder block and the final layer norm.

        Arguments
        ----------
        inputs_embeds
            Patch embeddings of shape ``[channel_rows, tokens, d_model]``.
        group_ids
            Record id of each channel row.
        attention_mask
            Binary mask of shape ``[channel_rows, tokens]``. 1 keeps a token.
            ``None`` keeps every token.
        position_ids
            Frequency-token positions. ``None`` uses ``0 .. tokens-1``.
        output_attentions
            Collect frequency and group attention weights from every block.

        Returns
        -------
            The final hidden state and, when requested, one weight tuple per
            attention type.
        """
        batch_size, seq_length = inputs_embeds.size()[:-1]

        if position_ids is None:
            position_ids = torch.arange(
                0, seq_length, dtype=torch.long, device=inputs_embeds.device
            ).unsqueeze(0)

        if attention_mask is None:
            attention_mask = torch.ones(
                batch_size,
                seq_length,
                device=inputs_embeds.device,
                dtype=inputs_embeds.dtype,
            )

        # make the time attention mask broadcastable to attention scores (batch, n_heads, q_len, kv_len) and invert
        extended_attention_mask = self._expand_and_invert_time_attention_mask(
            attention_mask, inputs_embeds.dtype
        )

        # construct group time mask
        group_time_mask = self._construct_and_invert_group_time_mask(
            group_ids, attention_mask, inputs_embeds.dtype
        )

        all_time_self_attentions: tuple[torch.Tensor, ...] = ()
        all_group_self_attentions: tuple[torch.Tensor, ...] = ()

        hidden_states = self.dropout(inputs_embeds)

        for i, (layer_module) in enumerate(self.block):
            layer_outputs: AMSDNNEncoderBlockOutput = layer_module(
                hidden_states,
                position_ids=position_ids,
                attention_mask=extended_attention_mask,
                group_time_mask=group_time_mask,
                output_attentions=output_attentions,
            )

            hidden_states = layer_outputs[0]

            if output_attentions:
                assert layer_outputs.time_self_attn_weights is not None
                assert layer_outputs.group_self_attn_weights is not None

                all_time_self_attentions = (
                    *all_time_self_attentions,
                    layer_outputs.time_self_attn_weights,
                )
                all_group_self_attentions = (
                    *all_group_self_attentions,
                    layer_outputs.group_self_attn_weights,
                )

        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.dropout(hidden_states)

        return AMSDNNEncoderOutput(
            last_hidden_state=hidden_states,
            all_time_self_attn_weights=all_time_self_attentions,
            all_group_self_attn_weights=all_group_self_attentions,
        )

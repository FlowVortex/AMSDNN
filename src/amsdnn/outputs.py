from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from transformers.modeling_outputs import ModelOutput


@dataclass
class AttentionOutput(ModelOutput):
    """
    Hidden states and optional weights from one attention layer.

    Arguments
    ----------
    hidden_states
        Token states after the attention projection.
    attn_weights
        Attention weights when the caller requested them.
    """

    hidden_states: torch.Tensor | None = None
    attn_weights: torch.Tensor | None = None


@dataclass
class AMSDNNEncoderBlockOutput(ModelOutput):
    """
    States and optional weights from one encoder block.

    Arguments
    ----------
    hidden_states
        Token states after frequency attention, group attention, and the feed-forward layer.
    time_self_attn_weights
        Frequency-attention weights when they were requested.
    group_self_attn_weights
        Group-attention weights when they were requested.
    """

    hidden_states: torch.Tensor | None = None
    time_self_attn_weights: torch.Tensor | None = None
    group_self_attn_weights: torch.Tensor | None = None


@dataclass
class AMSDNNEncoderOutput(ModelOutput):
    """
    States and optional weights from the full encoder stack.

    Arguments
    ----------
    last_hidden_state
        Token states after the final layer norm.
    all_time_self_attn_weights
        One frequency-attention weight tensor per block, when requested.
    all_group_self_attn_weights
        One group-attention weight tensor per block, when requested.
    """

    last_hidden_state: torch.Tensor | None = None
    all_time_self_attn_weights: tuple[torch.Tensor, ...] | None = None
    all_group_self_attn_weights: tuple[torch.Tensor, ...] | None = None


@dataclass
class AMSDNNOutput(ModelOutput):
    """
    Shared mask scores for one batch of channel rows.

    Arguments
    ----------
    mask_logits
        Scores before the softmax. Shape ``[channel_rows, 7, F]``.
        Rows that share a group id carry the same scores.
    mask_probs
        Softmax of ``mask_logits`` over the seven mode slots.
    hidden_states
        Encoder states after the last layer. Shape ``[channel_rows, tokens, d_model]``.
    """

    mask_logits: torch.Tensor | None = None
    mask_probs: torch.Tensor | None = None
    hidden_states: torch.Tensor | None = None


@dataclass
class AMSDNNLossOutput(ModelOutput):
    """
    Time, mask, and order terms, their weights, and the weighted sum.

    The loss fields are unweighted. ``total`` is
    ``time_loss_weight * time_loss + mask_loss_weight * mask_loss
    + order_loss_weight * order_loss + psd_loss_weight * psd_loss``.
    """

    total: torch.Tensor | None = None
    time_loss: torch.Tensor | None = None
    mask_loss: torch.Tensor | None = None
    order_loss: torch.Tensor | None = None
    psd_loss: torch.Tensor | None = None
    time_loss_weight: float | None = None
    mask_loss_weight: float | None = None
    order_loss_weight: float | None = None
    psd_loss_weight: float | None = None
    order_pairs: int | None = None


@dataclass
class DecompositionOutputs(ModelOutput):
    """Modes recovered by applying the shared Wiener gains.

    ``signal`` and ``imfs`` use the original length ``T``. ``spectrum``,
    ``mask_logits``, and ``mask_probs`` use the scored length ``N``, with
    ``F = N // 2 + 1``. The last axis of ``imfs`` is the seven output slots.
    Slot 6 is noise. The gains on one frequency bin sum to one, so the seven
    modes sum to the mixture that entered the model. ``trend`` is that mixture
    subtracted before scoring, or ``None`` when detrending was not requested.
    ``num_effective_modes`` counts signal slots whose amplitude stays above
    the empty-mode ratio. It does not include the noise slot. A batch has one
    count per record.
    """

    signal: np.ndarray | torch.Tensor | None = None
    spectrum: np.ndarray | torch.Tensor | None = None
    imfs: np.ndarray | torch.Tensor | None = None
    trend: np.ndarray | torch.Tensor | None = None
    dataframe: pd.DataFrame | None = None
    mask_logits: np.ndarray | torch.Tensor | None = None
    mask_probs: np.ndarray | torch.Tensor | None = None
    num_effective_modes: int | np.ndarray | torch.Tensor | None = None

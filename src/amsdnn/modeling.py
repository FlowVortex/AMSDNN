import sys
from pathlib import Path

import torch
from transformers.modeling_utils import PreTrainedModel

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from amsdnn.configuration import AMSDNNConfig
    from amsdnn.layers import InstanceNorm, AMSDNNEncoder, ResidualBlock
    from amsdnn.outputs import AMSDNNLossOutput, AMSDNNOutput
else:
    from .configuration import AMSDNNConfig
    from .layers import InstanceNorm, AMSDNNEncoder, ResidualBlock
    from .outputs import AMSDNNLossOutput, AMSDNNOutput


class AMSDNNModel(PreTrainedModel):
    """
    Adaptive Multivariate Signal Decomposition Neural Network.

    Assign every frequency bin to one mode class.

    Each channel is one row of the spectrum. Rows that share a ``group_id``
    attend to each other. The head is a softmax over ``num_modes`` classes.
    Class 0 is the highest-frequency band.
    """

    config_class = AMSDNNConfig
    _supports_sdpa = True

    def __init__(self, config: AMSDNNConfig):
        """
        Build the normalizer, patch embedding, encoder, and mode head.

        Arguments
        ----------
        config
            Model widths, patch size, depth, dropout, and the arcsinh flag.
            ``input_patch_size`` is the number of frequency bins in one patch.

        Returns
        -------
            None
        """
        super().__init__(config)

        # The patch size is the number of frequency bins in one patch for embedding
        patch_size = int(config.input_patch_size)
        self.patch_size = patch_size
        self.num_modes = int(config.num_output_modes)
        self.num_output_modes = int(config.num_output_modes)

        # Create the instance norm for frequency normalization before embedding
        self.norm = InstanceNorm(use_arcsinh=bool(config.use_arcsinh))

        # Magnitude, real, and imaginary parts are concatenated inside each patch.
        self.input_embed = ResidualBlock(
            in_dim=patch_size * 3,
            h_dim=config.d_model,
            out_dim=config.d_model,
            act_fn_name="relu",
            dropout_p=config.dropout_rate,
            use_layer_norm=False,
        )

        # Create the Transformer encoder backbone
        self.encoder = AMSDNNEncoder(config=config)

        # Create the output projection layer
        self.output_proj = ResidualBlock(
            in_dim=config.d_model,
            h_dim=config.d_ff,
            out_dim=patch_size * self.num_modes,
            act_fn_name="relu",
            dropout_p=config.dropout_rate,
            use_layer_norm=False,
        )

        # Initialize the model
        self.post_init()

    def forward(
        self,
        spectrum: torch.Tensor,
        group_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_attentions: bool = False,
    ) -> AMSDNNOutput:
        """
        Map a batch of spectra to one shared mask over seven mode slots.

        Labels are not read. Rows in one group receive the same mask.

        Arguments
        ----------
        spectrum
            Three spectral channels stacked as magnitude, real, and imaginary.
            Shape ``[channel_rows, 3, F]``. Invalid bins may be NaN. This
            tensor is not inverse-transformed.
        group_ids
            Record id of each channel row. Shape ``[channel_rows]``.
        attention_mask
            Optional token mask of shape ``[channel_rows, tokens]``.
        output_attentions
            When true, the encoder also returns attention weights.

        Returns
        -------
            ``mask_logits`` and ``mask_probs`` of shape
            ``[channel_rows, 7, F]``.
        """
        if spectrum.ndim != 3 or spectrum.shape[1] != 3:
            raise ValueError(
                "spectrum must have shape [batch, 3, F] with magnitude, real, "
                f"and imaginary channels, found {tuple(spectrum.shape)}"
            )
        frequency_length = spectrum.shape[-1]
        padded = self._right_pad(spectrum)
        valid_bins = torch.isfinite(padded).all(dim=1)
        normalized, _loc_scale = self.norm(padded)

        # Each channel becomes [batch, tokens, patch]. Concatenate them so the
        # embedding sees [batch, tokens, patch_size * 3]: magnitude, real, imag.
        channels = torch.nan_to_num(normalized, nan=0.0).unfold(
            -1, self.patch_size, self.patch_size
        )
        patches = torch.cat(channels.unbind(dim=1), dim=-1)
        token_valid = valid_bins.unfold(-1, self.patch_size, self.patch_size).any(-1)
        token_mask = token_valid.to(dtype=patches.dtype)

        # Get the attention mask for the Transformer encoder backbone
        if attention_mask is not None:
            attention_mask = token_mask * attention_mask.to(dtype=patches.dtype)

        # Get the embedding of the patches with shape of [batch_size, num_patches, d_model]
        embedding = self.input_embed(patches)

        # Forward the Transformer encoder backbone of AMDSNN
        hidden_states = self.encoder(
            embedding,
            group_ids=group_ids.to(device=spectrum.device, dtype=torch.long),
            attention_mask=attention_mask,
            output_attentions=output_attentions,
        ).last_hidden_state  # Get the last hidden state with shape of [batch_size, num_patches, d_model]

        rows, tokens, _width = hidden_states.shape
        projected = self.output_proj(
            hidden_states
        ).reshape(  # Project the hidden states to the output logits with shape of [batch_size, num_patches, num_output_modes]
            rows, tokens, self.patch_size, self.num_output_modes
        )

        logits = projected.permute(0, 3, 1, 2).reshape(
            rows, self.num_output_modes, tokens * self.patch_size
        )
        logits = logits[:, :, :frequency_length]

        #
        logits = share_group_logits(
            logits.float(), group_ids.to(device=logits.device, dtype=torch.long)
        )

        return AMSDNNOutput(
            mask_logits=logits,
            mask_probs=torch.softmax(logits, dim=1),
            hidden_states=hidden_states,
        )

    def _right_pad(self, spectrum: torch.FloatTensor) -> torch.FloatTensor:
        """
        Pad the frequency axis on the right up to a multiple of the patch size.

        Arguments
        ----------
        spectrum
            Spectral features of shape ``[channel_rows, 3, F]``.

        Returns
        -------
            The same tensor when ``F`` is already divisible by the patch size.
            Otherwise NaN columns are appended on the right. Left padding is
            not used, because it would move cut index ``i`` into a later patch.
        """
        remainder = spectrum.shape[-1] % self.patch_size
        if remainder == 0:
            return spectrum
        padding = torch.full(
            (*spectrum.shape[:-1], self.patch_size - remainder),
            torch.nan,
            dtype=spectrum.dtype,
            device=spectrum.device,
        )
        return torch.cat((spectrum, padding), dim=-1)


def load_backbone_weights(model: torch.nn.Module, state: dict) -> list[str]:
    """
    Load encoder weights and reset a task head whose shape does not match.

    Arguments
    ----------
    model
        The current shared-mask model.
    state
        A checkpoint state dictionary. Keys may use the ``module.`` prefix.

    Returns
    -------
        Names of parameters that were left at their new initialization
        because the checkpoint tensor had a different shape.

    Raises
    ------
    RuntimeError
        An encoder parameter is missing or has a different shape.
    """

    current = model.state_dict()
    incoming = {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in state.items()
    }
    reset: list[str] = []
    selected = {}
    for key, value in current.items():
        if key not in incoming:
            if key.startswith("encoder."):
                raise RuntimeError(f"missing backbone parameter: {key}")
            continue
        loaded = incoming[key]
        if tuple(loaded.shape) != tuple(value.shape):
            if key.startswith("encoder."):
                raise RuntimeError(
                    f"backbone parameter {key} has shape {tuple(loaded.shape)}, "
                    f"expected {tuple(value.shape)}"
                )
            reset.append(key)
            continue
        selected[key] = loaded
    model.load_state_dict(selected, strict=False)
    return reset


def share_group_logits(logits: torch.Tensor, group_ids: torch.Tensor) -> torch.Tensor:
    """Replace each group's rows with the mean of those rows."""

    if group_ids.numel() == 0:
        return logits
    groups = int(group_ids.max().item()) + 1
    totals = torch.zeros(
        groups, *logits.shape[1:], dtype=logits.dtype, device=logits.device
    )
    counts = torch.zeros(groups, dtype=logits.dtype, device=logits.device)
    totals.index_add_(0, group_ids, logits)
    counts.index_add_(0, group_ids, torch.ones_like(group_ids, dtype=logits.dtype))
    means = totals / counts.clamp_min(1).view(-1, *([1] * (logits.ndim - 1)))
    return means[group_ids]


def _channel_counts(batch_rows: int) -> list[int]:
    """
    Cycle channel counts from 1 to 8 until the rows sum to ``batch_rows``.

    Arguments
    ----------
    batch_rows
        Total number of channel rows to fill. A count is skipped when adding
        it would pass this total.

    Returns
    -------
        Channel counts whose sum is exactly ``batch_rows``.
    """

    counts: list[int] = []
    while sum(counts) < batch_rows:
        for channels in range(1, 9):
            if sum(counts) + channels > batch_rows:
                continue
            counts.append(channels)
            if sum(counts) == batch_rows:
                return counts
    return counts


if __name__ == "__main__":
    torch.manual_seed(0)
    batch_rows = 128
    frequency_length = 257
    counts = _channel_counts(batch_rows)

    group_ids = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))

    spectrum = torch.rand(batch_rows, 3, frequency_length)
    labels = torch.zeros(len(counts), frequency_length, dtype=torch.long)
    labels[:, :40] = 1
    valid = torch.ones(batch_rows, frequency_length, dtype=torch.bool)

    config = AMSDNNConfig(
        num_layers=2,
        d_model=64,
        d_ff=128,
        num_heads=4,
        d_kv=16,
        dropout_rate=0.0,
    )
    model = AMSDNNModel(config).eval()
    output = model(spectrum, group_ids)

    print(f"records {len(counts)}  channel rows {batch_rows}")
    print(f"channels per record {counts}")
    print(f"spectrum {tuple(spectrum.shape)}")
    print(f"group_ids {tuple(group_ids.shape)}  values 0..{len(counts) - 1}")
    print(f"hidden_states {tuple(output.hidden_states.shape)}")
    print(f"mask_logits {tuple(output.mask_logits.shape)}")
    print(f"mask_probs {tuple(output.mask_probs.shape)}")

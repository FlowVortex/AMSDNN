import math
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Union

from transformers.configuration_utils import PretrainedConfig


AMSDNN_PRESETS: Dict[str, Dict[str, Any]] = {
    # tiny
    "amsdnn-tiny": {
        "d_model": 256,
        "d_ff": 384,
        "d_kv": 32,
        "num_heads": 8,
        "num_layers": 4,
    },
    # small
    "amsdnn-small": {
        "d_model": 256,
        "d_ff": 512,
        "d_kv": 32,
        "num_heads": 8,
        "num_layers": 6,
    },
    # base
    "amsdnn-base": {
        "d_model": 384,
        "d_ff": 768,
        "d_kv": 32,
        "num_heads": 12,
        "num_layers": 6,
    },
}


@dataclass
class AMSDNNConfig(PretrainedConfig):
    """
    Architecture of the Adaptive Multivariate Signal Decomposition Neural Network.

    This config describes the mode-label encoder.

    ``input_patch_size`` is the width of one frequency patch, in bins.
    It is not the step of the signal-length grid. ``min_past`` here is the
    shortest context the model accepts and is separate from the generator's
    minimum length of 512.
    """

    model_type: Literal["amsdnn"] = "amsdnn"
    attribute_map = {
        "hidden_size": "d_model",
        "num_attention_heads": "num_heads",
        "num_hidden_layers": "num_layers",
        "head_dim": "d_kv",
    }

    def __init__(
        self,
        context_length: int = 2560,
        input_patch_size: int = 8,
        input_patch_stride: int = 8,
        d_model: int = 256,
        d_kv: int = 32,
        num_heads: int = 8,
        d_ff: int = 512,
        num_layers: int = 6,
        dropout_rate: float = 0.05,
        dense_act_fn: str = "relu",
        is_gated_act: bool = False,
        rope_theta: float = 10000.0,
        layer_norm_epsilon: float = 1e-6,
        initializer_factor: float = 0.05,
        min_past: int = 128,
        max_channels: int = 128,
        num_modes: int = 7,
        max_signal_modes: int = 6,
        num_output_modes: int = 7,
        noise_mode_index: int = 6,
        task_type: str = "shared_mask",
        use_arcsinh: bool = True,
        attn_implementation: Optional[Literal["eager", "sdpa"]] = "sdpa",
        **kwargs: Any,
    ) -> None:
        """
        Store the architecture fields and check the length and patch constraints.

        Arguments
        ----------
        context_length
            Longest time context the model is built for. Must be greater than
            ``min_past``.
        input_patch_size
            Number of frequency bins inside one patch. Must be positive and
            equal to ``input_patch_stride``.
        input_patch_stride
            Step between patches. Non-overlapping patches require this to equal
            ``input_patch_size``.
        d_model
            Width of the token embedding and of the residual stream.
        d_kv
            Width of one attention head. The query, key, and value projections
            use ``num_heads * d_kv`` features.
        num_heads
            Number of attention heads.
        d_ff
            Hidden width of the feed-forward layer and of the output projection.
        num_layers
            Number of encoder blocks.
        dropout_rate
            Dropout probability inside the residual blocks and attention.
        dense_act_fn
            Activation name read by the feed-forward layer. ``relu`` is the default.
        is_gated_act
            Whether the feed-forward layer uses a gated activation. The default
            encoder uses a plain MLP, so this stays false.
        rope_theta
            Base of the rotary position embedding on the frequency-token axis.
        layer_norm_epsilon
            Epsilon of the bias-free layer norms.
        initializer_factor
            Scale used by the pretrained-model weight initializer.
        min_past
            Shortest context this model accepts. This is not the generator's
            minimum length of 512.
        max_channels
            Upper bound on channel rows the configuration allows in one group.
        num_modes
            Number of mode classes. The head scores every frequency bin over
            these classes. The highest-frequency band is class 0. Six classes
            cover the current data, whose records have at most six modes.
        use_arcsinh
            Apply arcsinh after instance normalization when true.
        attn_implementation
            ``sdpa`` or ``eager``. Scaled-dot-product attention is the default.
            Requesting attention weights forces the eager path at runtime.
        kwargs
            Extra fields forwarded to ``PretrainedConfig``.

        Returns
        -------
            None
        """

        self.context_length = context_length
        self.min_past = min_past
        if self.context_length < self.min_past:
            raise ValueError("context_length must be at least min_past")

        self.input_patch_size = input_patch_size
        self.input_patch_stride = input_patch_stride
        assert self.input_patch_size > 0, "input_patch_size must be greater than 0"
        assert (
            self.input_patch_size == self.input_patch_stride
        ), "input_patch_size must be equal to input_patch_stride"

        self.d_model = d_model
        self.d_kv = d_kv
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.num_layers = num_layers
        self.dropout_rate = dropout_rate
        self.dense_act_fn = dense_act_fn
        self.is_gated_act = is_gated_act
        self.rope_theta = rope_theta

        self.layer_norm_epsilon = layer_norm_epsilon
        self.initializer_factor = initializer_factor
        self.use_arcsinh = use_arcsinh

        assert self.min_past > 0, "min_past must be greater than 0"
        assert (
            self.min_past < self.context_length
        ), "min_past must be less than context_length"

        self.max_channels = max_channels
        assert self.max_channels > 0, "max_channels must be greater than 0"
        self.max_signal_modes = int(max_signal_modes)
        self.num_output_modes = int(num_output_modes)
        self.noise_mode_index = int(noise_mode_index)
        self.task_type = str(task_type)
        self.num_modes = int(self.num_output_modes)
        if self.max_signal_modes < 1:
            raise ValueError("max_signal_modes must be positive")
        if self.num_output_modes != self.max_signal_modes + 1:
            raise ValueError("num_output_modes must be max_signal_modes + 1")
        if self.noise_mode_index != self.num_output_modes - 1:
            raise ValueError("noise_mode_index must be the last output slot")
        if int(num_modes) not in (self.num_output_modes, self.max_signal_modes):
            raise ValueError("num_modes must name the output slots or the signal slots")

        attn_implementation = (
            attn_implementation or kwargs.pop("attn_implementation", None) or "sdpa"
        )
        if attn_implementation not in ("eager", "sdpa"):
            raise ValueError(
                f"attn_implementation {attn_implementation} is not supported"
            )

        kwargs.pop("is_encoder_decoder", None)

        super().__init__(
            is_encoder_decoder=False,
            attn_implementation=attn_implementation,
            **kwargs,
        )

    @classmethod
    def from_preset(
        cls,
        name: str,
        **overrides: Any,
    ) -> "AMSDNNConfig":
        """
        Build a config from a named size preset.

        Arguments
        ----------
        name
            One of ``amsdnn-tiny``, ``amsdnn-small``, or ``amsdnn-base``.
            The preset sets ``d_model``, ``d_ff``, and ``num_layers``.
        overrides
            Fields that replace the preset values. Any ``AMSDNNConfig``
            argument is accepted.

        Returns
        -------
            A validated ``AMSDNNConfig``.

        Raises
        ------
        ValueError
            ``name`` is not one of the known presets.
        """
        if name not in AMSDNN_PRESETS:
            known = ", ".join(sorted(AMSDNN_PRESETS))
            raise ValueError(f"Unknown AMSDNN preset {name!r}. Available: {known}")
        params = {**AMSDNN_PRESETS[name], **overrides}
        return cls(**params)


class AMSDNNPreTrainingConfig(PretrainedConfig):
    """Optimizer, schedule, and logging settings for pretraining.

    ``train_batch_size`` and ``test_batch_size`` are channel rows per batch.
    The dataset already assembles those rows, so the DataLoader uses
    ``batch_size=None``.
    """

    model_type: Literal["amsdnn-pretraining"] = "amsdnn-pretraining"

    def __init__(
        self,
        learning_rate: float = 1e-4,
        train_batch_size: int = 128,
        test_batch_size: int = 128,
        num_training_steps: int = 100000,
        num_evaluation_steps: int = 1000,
        num_warmup_steps: int = 1024,
        random_seed: int = 42,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        weight_decay: float = 0.01,
        time_loss_weight: float = 1.0,
        mask_loss_weight: float = 0.1,
        order_loss_weight: float = 0.001,
        psd_loss_weight: float = 0.05,
        time_loss_normalization: str = "record_energy",
        loss_eps: float = 1e-8,
        order_energy_rtol: float = 1e-8,
        order_energy_atol: float = 1e-12,
        order_frequency_tolerance: float = 1e-4,
        visualization_records: int = 9,
        anneal_strategy: str = "cos",
        project_name: str = "amsdnn",
        run_name: str = "amsdnn-pretraining",
        logging: Union[bool, str] = "swanlab",
        **kwargs: Any,
    ) -> None:
        """
        Store the optimizer, schedule, and logging settings.

        Arguments
        ----------
        learning_rate
            Peak learning rate of the one-cycle schedule.
        train_batch_size
            Target number of channel rows in one training batch. The dataset
            assembles those rows, so the DataLoader uses ``batch_size=None``.
        test_batch_size
            Target number of channel rows in one evaluation batch.
        num_training_steps
            Optimizer steps on each process. The schedule is not multiplied
            by the number of GPUs.
        num_evaluation_steps
            Training steps between evaluations. One progress bar covers this many steps.
        num_warmup_steps
            Steps spent raising the learning rate. The one-cycle ``pct_start``
            is this value divided by ``num_training_steps``.
        random_seed
            Seed for NumPy, PyTorch, and the dataset sampler.
        beta1
            AdamW first-moment coefficient. The one-cycle schedule also anneals it.
        beta2
            AdamW second-moment coefficient.
        epsilon
            AdamW numerical epsilon.
        weight_decay
            AdamW decoupled weight decay.
        order_loss_weight
            Multiplier on the penalty that stops the expected class from
            rising as frequency increases. The penalty itself is logged
            without this multiplier.
        psd_loss_weight
            Multiplier on the white-noise spectrum penalty. The penalty
            itself is logged without this multiplier.
        anneal_strategy
            One-cycle decay shape. ``cos`` uses a cosine decay.
        project_name
            SwanLab or WandB project name.
        run_name
            Experiment name and the checkpoint directory name.
        logging
            ``swanlab``, ``wandb``, or false to disable remote logging.
        kwargs
            Extra fields forwarded to ``PretrainedConfig``.

        Returns
        -------
            None
        """
        super().__init__(**kwargs)

        self.learning_rate = learning_rate
        self.train_batch_size = train_batch_size
        self.test_batch_size = test_batch_size
        self.num_training_steps = num_training_steps
        self.num_evaluation_steps = num_evaluation_steps
        self.num_warmup_steps = num_warmup_steps
        self.random_seed = random_seed
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weight_decay = weight_decay
        self.time_loss_weight = float(time_loss_weight)
        self.mask_loss_weight = float(mask_loss_weight)
        self.order_loss_weight = float(order_loss_weight)
        self.psd_loss_weight = float(psd_loss_weight)
        self.time_loss_normalization = str(time_loss_normalization)
        self.loss_eps = float(loss_eps)
        self.order_energy_rtol = float(order_energy_rtol)
        self.order_energy_atol = float(order_energy_atol)
        self.order_frequency_tolerance = float(order_frequency_tolerance)
        self.visualization_records = int(visualization_records)
        weights = (
            self.time_loss_weight,
            self.mask_loss_weight,
            self.order_loss_weight,
            self.psd_loss_weight,
        )
        if any(not math.isfinite(weight) or weight < 0.0 for weight in weights):
            raise ValueError("loss weights must be finite and nonnegative")
        if sum(weights) <= 0.0:
            raise ValueError("at least one loss weight must be positive")
        if self.time_loss_normalization not in {"record_energy", "none"}:
            raise ValueError("time_loss_normalization must be record_energy or none")
        if self.visualization_records < 1:
            raise ValueError("visualization_records must be positive")
        self.anneal_strategy = anneal_strategy

        self.project_name = project_name
        self.run_name = run_name

        self.logging = logging
        if self.logging:
            assert self.logging in (
                "swanlab",
                "wandb",
            ), "logging must be either swanlab or wandb"

        super().__init__(**kwargs)

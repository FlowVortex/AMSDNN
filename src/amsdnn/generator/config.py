"""How to generate one AMSDNN record at a given length and channel count.

Length grids, channel distributions, seeds, workers, splits, and output paths
belong to the batch job. They are not fields of this configuration.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Mapping

from amsdnn.generator.errors import ConfigError

SCENE_NAMES = ("pure_sine", "mixed", "non_sine")
NON_SINE_FAMILIES = ("am_fm", "chirp", "intermittent")
AM_FM_SUBTYPES = ("smooth_am", "sinusoidal_fm")
CHIRP_SUBTYPES = ("linear_chirp", "quadratic_chirp")
TREND_FAMILIES = ("linear_trend", "quadratic_trend")
NOISE_TYPES = ("gaussian_white", "pink", "colored")
NOISE_TIERS = ("absent", "high", "mid", "low")
SNR_REFERENCES = ("clean", "oscillatory")
PRESENCE_KINDS = ("shared", "partial", "private")
SCHEMA_VERSION = "amsdnn-mask-1.0"


def _copy_map(
    mapping: Mapping[str, float] | None, default: dict[str, float]
) -> dict[str, float]:
    source = default if mapping is None else mapping
    return {str(key): float(value) for key, value in source.items()}


def _check_probability_map(
    name: str, mapping: Mapping[str, float], expected: tuple[str, ...]
) -> dict[str, float]:
    keys = tuple(mapping)
    if set(keys) != set(expected):
        raise ConfigError(
            f"{name} keys must be {list(expected)}, got {sorted(mapping)}"
        )
    values = {key: float(mapping[key]) for key in expected}
    if any(value < 0.0 for value in values.values()):
        raise ConfigError(f"{name} probabilities must be nonnegative")
    if abs(sum(values.values()) - 1.0) > 1e-8:
        raise ConfigError(f"{name} probabilities must sum to 1")
    return values


def _check_range(
    name: str, span: tuple[float, float], *, positive: bool
) -> tuple[float, float]:
    if len(span) != 2:
        raise ConfigError(f"{name} must be a pair")
    low = float(span[0])
    high = float(span[1])
    if not np_isfinite(low) or not np_isfinite(high) or low > high:
        raise ConfigError(f"{name} must be a finite increasing pair")
    if positive and low <= 0.0:
        raise ConfigError(f"{name} must be positive")
    return low, high


def np_isfinite(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))


@dataclass
class AMSDNNGeneratorConfig:
    """Mechanics for one record. ``length`` and ``num_channels`` are call arguments."""

    min_modes: int = 1
    max_modes: int = 6
    mode_count_probs: tuple[float, ...] | None = None
    sampling_rate: float = 1.0
    oscillation_scene_probs: dict[str, float] | None = None
    single_oscillation_sine_probability: float = 0.60
    mixed_sine_slot_probability: float = 0.50
    non_sine_family_probs: dict[str, float] | None = None
    am_fm_subtype_probs: dict[str, float] | None = None
    chirp_subtype_probs: dict[str, float] | None = None
    sawtooth_probability: float = 0.02
    triangle_probability: float = 0.02
    sine_bin_aligned_probability: float = 0.70
    sine_min_separation_bins: float = 1.0
    nyquist_margin_bins: float = 1.0
    carrier_low_fraction: float = 0.04
    carrier_high_fraction: float = 0.92
    bandwidth_bins_range: tuple[float, float] = (1.5, 8.0)
    component_rms_range: tuple[float, float] = (0.25, 1.5)
    am_depth_range: tuple[float, float] = (0.15, 0.55)
    am_cycles_range: tuple[float, float] = (0.4, 2.0)
    fm_deviation_fraction_range: tuple[float, float] = (0.15, 0.45)
    fm_cycles_range: tuple[float, float] = (0.5, 2.5)
    burst_width_fraction_range: tuple[float, float] = (0.15, 0.55)
    burst_edge_fraction: float = 0.15
    channel_gain_range: tuple[float, float] = (0.4, 1.4)
    negative_gain_probability: float = 0.5
    phase_offset_range: tuple[float, float] = (0.0, 6.283185307179586)
    delay_samples_range: tuple[float, float] = (0.0, 3.0)
    private_mode_probability: float = 0.20
    partial_mode_probability: float = 0.30
    partial_presence_range: tuple[float, float] = (0.35, 0.80)
    trend_probability: float = 0.05
    trend_family_probs: dict[str, float] | None = None
    trend_rms_range: tuple[float, float] = (0.20, 1.0)
    noise_tier_probs: dict[str, float] | None = None
    noise_tier_db: dict[str, tuple[float, float] | None] | None = None
    noise_type_probs: dict[str, float] | None = None
    colored_psd_exponent_range: tuple[float, float] = (0.5, 1.5)
    pink_psd_exponent: float = 1.0
    shared_noise_probability: float = 0.35
    shared_noise_fraction_range: tuple[float, float] = (0.20, 0.70)
    noise_envelope_probability: float = 0.0
    snr_reference: str = "clean"
    channel_snr_jitter_db: float = 0.0
    global_scale: float = 1.0
    mask_energy_rtol: float = 1e-8
    mask_energy_atol: float = 1e-20
    max_attempts: int = 32

    def __post_init__(self) -> None:
        self.min_modes = _check_int("min_modes", self.min_modes, minimum=0)
        self.max_modes = _check_int("max_modes", self.max_modes, minimum=0)
        if self.max_modes < self.min_modes:
            raise ConfigError("max_modes must be >= min_modes")
        count = self.max_modes - self.min_modes + 1
        if self.mode_count_probs is None:
            if (self.min_modes, self.max_modes) == (1, 6):
                self.mode_count_probs = (0.05, 0.20, 0.25, 0.20, 0.15, 0.15)
            else:
                self.mode_count_probs = tuple(1.0 / count for _ in range(count))
        else:
            probs = tuple(float(value) for value in self.mode_count_probs)
            if len(probs) != count:
                raise ConfigError(
                    "mode_count_probs length must equal max_modes - min_modes + 1"
                )
            if any(value < 0.0 for value in probs) or abs(sum(probs) - 1.0) > 1e-8:
                raise ConfigError("mode_count_probs must be nonnegative and sum to 1")
            self.mode_count_probs = probs
        self.sampling_rate = float(self.sampling_rate)
        if self.sampling_rate <= 0.0 or not np_isfinite(self.sampling_rate):
            raise ConfigError("sampling_rate must be positive")
        self.oscillation_scene_probs = _check_probability_map(
            "oscillation_scene_probs",
            _copy_map(
                self.oscillation_scene_probs,
                {"pure_sine": 0.30, "mixed": 0.50, "non_sine": 0.20},
            ),
            SCENE_NAMES,
        )
        self.single_oscillation_sine_probability = _unit(
            "single_oscillation_sine_probability",
            self.single_oscillation_sine_probability,
        )
        self.mixed_sine_slot_probability = _unit(
            "mixed_sine_slot_probability", self.mixed_sine_slot_probability
        )
        self.non_sine_family_probs = _check_probability_map(
            "non_sine_family_probs",
            _copy_map(
                self.non_sine_family_probs,
                {"am_fm": 0.50, "chirp": 0.30, "intermittent": 0.20},
            ),
            NON_SINE_FAMILIES,
        )
        self.am_fm_subtype_probs = _check_probability_map(
            "am_fm_subtype_probs",
            _copy_map(
                self.am_fm_subtype_probs,
                {"smooth_am": 0.50, "sinusoidal_fm": 0.50},
            ),
            AM_FM_SUBTYPES,
        )
        self.chirp_subtype_probs = _check_probability_map(
            "chirp_subtype_probs",
            _copy_map(
                self.chirp_subtype_probs,
                {"linear_chirp": 0.50, "quadratic_chirp": 0.50},
            ),
            CHIRP_SUBTYPES,
        )
        self.sawtooth_probability = _unit(
            "sawtooth_probability", self.sawtooth_probability
        )
        self.triangle_probability = _unit(
            "triangle_probability", self.triangle_probability
        )
        if self.sawtooth_probability + self.triangle_probability > 1.0 + 1e-8:
            raise ConfigError("sawtooth_probability and triangle_probability exceed 1")
        self.sine_bin_aligned_probability = _unit(
            "sine_bin_aligned_probability", self.sine_bin_aligned_probability
        )
        self.sine_min_separation_bins = float(self.sine_min_separation_bins)
        if self.sine_min_separation_bins < 0.0:
            raise ConfigError("sine_min_separation_bins must be nonnegative")
        self.nyquist_margin_bins = float(self.nyquist_margin_bins)
        if self.nyquist_margin_bins < 0.0:
            raise ConfigError("nyquist_margin_bins must be nonnegative")
        self.carrier_low_fraction = float(self.carrier_low_fraction)
        self.carrier_high_fraction = float(self.carrier_high_fraction)
        if not 0.0 <= self.carrier_low_fraction < self.carrier_high_fraction <= 1.0:
            raise ConfigError("carrier fractions must satisfy 0 <= low < high <= 1")
        self.bandwidth_bins_range = _check_range(
            "bandwidth_bins_range", self.bandwidth_bins_range, positive=True
        )
        self.component_rms_range = _check_range(
            "component_rms_range", self.component_rms_range, positive=True
        )
        self.am_depth_range = _check_range(
            "am_depth_range", self.am_depth_range, positive=False
        )
        if self.am_depth_range[0] < 0.0 or self.am_depth_range[1] >= 1.0:
            raise ConfigError("am_depth_range must lie in [0, 1)")
        self.am_cycles_range = _check_range(
            "am_cycles_range", self.am_cycles_range, positive=True
        )
        self.fm_deviation_fraction_range = _check_range(
            "fm_deviation_fraction_range",
            self.fm_deviation_fraction_range,
            positive=True,
        )
        if self.fm_deviation_fraction_range[1] >= 1.0:
            raise ConfigError("fm_deviation_fraction_range must stay below 1")
        self.fm_cycles_range = _check_range(
            "fm_cycles_range", self.fm_cycles_range, positive=True
        )
        self.burst_width_fraction_range = _check_range(
            "burst_width_fraction_range",
            self.burst_width_fraction_range,
            positive=True,
        )
        if self.burst_width_fraction_range[1] > 1.0:
            raise ConfigError("burst_width_fraction_range cannot exceed 1")
        self.burst_edge_fraction = float(self.burst_edge_fraction)
        if not 0.0 < self.burst_edge_fraction < 0.5:
            raise ConfigError("burst_edge_fraction must lie in (0, 0.5)")
        self.channel_gain_range = _check_range(
            "channel_gain_range", self.channel_gain_range, positive=True
        )
        self.negative_gain_probability = _unit(
            "negative_gain_probability", self.negative_gain_probability
        )
        self.phase_offset_range = _check_range(
            "phase_offset_range", self.phase_offset_range, positive=False
        )
        self.delay_samples_range = _check_range(
            "delay_samples_range", self.delay_samples_range, positive=False
        )
        if self.delay_samples_range[0] < 0.0:
            raise ConfigError("delay_samples_range cannot be negative")
        self.private_mode_probability = _unit(
            "private_mode_probability", self.private_mode_probability
        )
        self.partial_mode_probability = _unit(
            "partial_mode_probability", self.partial_mode_probability
        )
        if self.private_mode_probability + self.partial_mode_probability > 1.0 + 1e-8:
            raise ConfigError("private and partial mode probabilities exceed 1")
        self.partial_presence_range = _check_range(
            "partial_presence_range", self.partial_presence_range, positive=False
        )
        if (
            self.partial_presence_range[0] <= 0.0
            or self.partial_presence_range[1] > 1.0
        ):
            raise ConfigError("partial_presence_range must lie in (0, 1]")
        self.trend_probability = _unit("trend_probability", self.trend_probability)
        self.trend_family_probs = _check_probability_map(
            "trend_family_probs",
            _copy_map(
                self.trend_family_probs,
                {"linear_trend": 0.50, "quadratic_trend": 0.50},
            ),
            TREND_FAMILIES,
        )
        self.trend_rms_range = _check_range(
            "trend_rms_range", self.trend_rms_range, positive=True
        )
        self.noise_tier_probs = _check_probability_map(
            "noise_tier_probs",
            _copy_map(
                self.noise_tier_probs,
                {"absent": 0.30, "high": 0.40, "mid": 0.20, "low": 0.10},
            ),
            NOISE_TIERS,
        )
        default_tiers = {
            "absent": None,
            "high": (10.0, 30.0),
            "mid": (0.0, 10.0),
            "low": (-5.0, 0.0),
        }
        provided = default_tiers if self.noise_tier_db is None else self.noise_tier_db
        if set(provided) != set(NOISE_TIERS):
            raise ConfigError(f"noise_tier_db keys must be {list(NOISE_TIERS)}")
        parsed: dict[str, tuple[float, float] | None] = {}
        for name in NOISE_TIERS:
            span = provided[name]
            if name == "absent":
                if span is not None:
                    raise ConfigError("the absent noise tier has no SNR range")
                parsed[name] = None
                continue
            if span is None:
                raise ConfigError(f"noise tier {name} needs an SNR range")
            parsed[name] = _check_range(
                f"noise_tier_db[{name}]", tuple(span), positive=False
            )
        self.noise_tier_db = parsed
        self.noise_type_probs = _check_probability_map(
            "noise_type_probs",
            _copy_map(
                self.noise_type_probs,
                {"gaussian_white": 0.60, "pink": 0.25, "colored": 0.15},
            ),
            NOISE_TYPES,
        )
        self.colored_psd_exponent_range = _check_range(
            "colored_psd_exponent_range",
            self.colored_psd_exponent_range,
            positive=False,
        )
        self.pink_psd_exponent = float(self.pink_psd_exponent)
        if self.pink_psd_exponent <= 0.0:
            raise ConfigError("pink_psd_exponent must be positive")
        self.shared_noise_probability = _unit(
            "shared_noise_probability", self.shared_noise_probability
        )
        self.shared_noise_fraction_range = _check_range(
            "shared_noise_fraction_range",
            self.shared_noise_fraction_range,
            positive=False,
        )
        low, high = self.shared_noise_fraction_range
        if low < 0.0 or high > 1.0:
            raise ConfigError("shared_noise_fraction_range must lie in [0, 1]")
        self.noise_envelope_probability = _unit(
            "noise_envelope_probability", self.noise_envelope_probability
        )
        if self.snr_reference not in SNR_REFERENCES:
            raise ConfigError(f"snr_reference must be one of {list(SNR_REFERENCES)}")
        self.channel_snr_jitter_db = float(self.channel_snr_jitter_db)
        if self.channel_snr_jitter_db < 0.0:
            raise ConfigError("channel_snr_jitter_db must be nonnegative")
        self.global_scale = float(self.global_scale)
        if self.global_scale <= 0.0 or not np_isfinite(self.global_scale):
            raise ConfigError("global_scale must be positive")
        self.mask_energy_rtol = float(self.mask_energy_rtol)
        self.mask_energy_atol = float(self.mask_energy_atol)
        if self.mask_energy_rtol < 0.0 or self.mask_energy_atol < 0.0:
            raise ConfigError("mask energy tolerances must be nonnegative")
        self.max_attempts = _check_int("max_attempts", self.max_attempts, minimum=1)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready copy of the validated configuration."""

        payload: dict[str, Any] = {}
        for field in fields(self):
            value = getattr(self, field.name)
            payload[field.name] = _plain(value)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AMSDNNGeneratorConfig":
        """Build a configuration and reject job-level or unknown fields."""

        known = {field.name for field in fields(cls)}
        unknown = sorted(set(payload) - known)
        if unknown:
            raise ConfigError(
                "AMSDNNGeneratorConfig does not accept these fields: "
                + ", ".join(unknown)
            )
        return cls(**dict(payload))


def _check_int(name: str, value: int, *, minimum: int) -> int:
    if type(value) is not int:
        raise ConfigError(f"{name} must be an integer")
    number = value
    if number < minimum:
        raise ConfigError(f"{name} must be >= {minimum}")
    return number


def _unit(name: str, value: float) -> float:
    number = float(value)
    if not 0.0 <= number <= 1.0 or not np_isfinite(number):
        raise ConfigError(f"{name} must lie in [0, 1]")
    return number


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ConfigError(f"cannot serialize config value {value!r}")

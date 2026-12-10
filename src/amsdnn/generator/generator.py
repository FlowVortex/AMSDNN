"""Draw one AMSDNN record and its shared oracle mask.

``generate`` takes the length and the channel count from the caller. It does
not sample those two values, write files, or reseed the generator it is given.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from amsdnn.generator.channels import activity_matrix
from amsdnn.generator.config import AMSDNNGeneratorConfig
from amsdnn.generator.errors import GenerationError, RetrySample
from amsdnn.generator.noise import (
    color_noise,
    correlate_channels,
    measured_snr_db,
    scale_channel_snr,
)
from amsdnn.generator.oracle import shared_oracle_masks
from amsdnn.generator.signals import (
    amplitude_modulated,
    apply_delay,
    chirp_wave,
    frequency_modulated,
    intermittent_wave,
    sawtooth_wave,
    sine_wave,
    triangle_wave,
    trend_wave,
)


class AMSDNNDataGenerator:
    """Synthetic mixtures with a shared nonnegative oracle mask."""

    def __init__(self, config: AMSDNNGeneratorConfig):
        if not isinstance(config, AMSDNNGeneratorConfig):
            raise TypeError("config must be an AMSDNNGeneratorConfig")
        self.config = config

    def generate(
        self,
        rng: np.random.RandomState,
        *,
        length: int,
        num_channels: int,
        num_modes: int | None = None,
    ) -> dict[str, Any]:
        """Generate one record.

        Arguments
        ----------
        rng
            The only source of randomness. A ``numpy.random.RandomState``.
        length
            Number of time samples. Required on every call.
        num_channels
            Number of channels. Required on every call. ``C=1`` stays
            two-dimensional.
        num_modes
            Real-component count for this record, including a trend when one
            is drawn. ``None`` samples the count from the configuration.

        Returns
        -------
            ``mixture``, ``components``, ``masks``, ``mask_valid``, and
            ``metadata``. Noise is the last component and the last mask column.
        """

        if not isinstance(rng, np.random.RandomState):
            raise TypeError("rng must be numpy.random.RandomState")
        length = _require_int("length", length, minimum=4)
        num_channels = _require_int("num_channels", num_channels, minimum=1)
        if num_modes is not None:
            num_modes = _require_int("num_modes", num_modes, minimum=0)
            if not self.config.min_modes <= num_modes <= self.config.max_modes:
                raise GenerationError(
                    "num_modes must lie in "
                    f"[{self.config.min_modes}, {self.config.max_modes}]"
                )
        last_reason = "no attempt was made"
        for _attempt in range(self.config.max_attempts):
            try:
                return self._one(rng, length, num_channels, num_modes)
            except RetrySample as exc:
                last_reason = exc.reason
        raise GenerationError(
            f"failed after {self.config.max_attempts} attempts: {last_reason}"
        )

    def _one(
        self,
        rng: np.random.RandomState,
        length: int,
        num_channels: int,
        num_modes: int | None,
    ) -> dict[str, Any]:
        config = self.config
        count = _mode_count(rng, config, num_modes)
        if count <= 0:
            raise RetrySample("no real component was requested")
        if config.private_mode_probability >= 1.0 - 1e-12 and num_channels > count:
            raise GenerationError(
                "all modes are private, so "
                f"C={num_channels} cannot be covered by K={count}"
            )
        use_trend = bool(rng.rand() < config.trend_probability) and count >= 1
        oscillatory_count = count - 1 if use_trend else count
        scene, families = _oscillation_families(rng, config, oscillatory_count)
        if use_trend:
            families = families + [_choice(rng, config.trend_family_probs)]
        occupied: list[float] = []
        specs = []
        for family in families:
            specs.append(_draw_mode_spec(rng, config, length, family, occupied))
        kinds = [_presence_kind(rng, config) for _ in families]
        partial = [float(rng.uniform(*config.partial_presence_range)) for _ in families]
        present = activity_matrix(num_channels, count, kinds, partial, rng)
        gains = np.zeros((num_channels, count), dtype=np.float64)
        phases = np.zeros((num_channels, count), dtype=np.float64)
        delays = np.zeros((num_channels, count), dtype=np.float64)
        for mode in range(count):
            for channel in range(num_channels):
                magnitude = float(rng.uniform(*config.channel_gain_range))
                sign = (
                    -1.0
                    if float(rng.rand()) < config.negative_gain_probability
                    else 1.0
                )
                gains[channel, mode] = sign * magnitude
                phases[channel, mode] = float(rng.uniform(*config.phase_offset_range))
                delays[channel, mode] = float(rng.uniform(*config.delay_samples_range))
        waves = np.zeros((num_channels, count, length), dtype=np.float64)
        centers = []
        grid_flags: list[bool | None] = []
        for mode, spec in enumerate(specs):
            centers.append(float(spec["center_hz"]))
            grid_flags.append(spec["grid_aligned"])
            for channel in range(num_channels):
                if not present[channel, mode]:
                    continue
                rendered = _render(
                    spec,
                    length,
                    config.sampling_rate,
                    float(phases[channel, mode]),
                )
                delayed = apply_delay(rendered, float(delays[channel, mode]))
                waves[channel, mode] = delayed * float(gains[channel, mode])
        oscillatory_index = list(range(oscillatory_count))
        if oscillatory_count:
            order = np.argsort(
                -np.asarray(centers[:oscillatory_count], dtype=np.float64),
                kind="mergesort",
            )
            order = [int(index) for index in order]
            if use_trend:
                order.append(count - 1)
        else:
            order = [count - 1] if use_trend else []
        waves = waves[:, order, :]
        families = [families[index] for index in order]
        grid_flags = [grid_flags[index] for index in order]
        present = present[:, order]
        signal = waves.sum(axis=1)
        if np.any(np.mean(np.square(signal), axis=1) <= 1e-18):
            raise RetrySample("channel signal power vanished")
        oscillatory = (
            waves[:, :oscillatory_count, :].sum(axis=1)
            if oscillatory_count
            else np.zeros((num_channels, length), dtype=np.float64)
        )
        noise, noise_meta = _draw_noise(
            rng,
            config,
            signal,
            oscillatory,
            length,
            num_channels,
        )
        scaled_waves = waves * float(config.global_scale)
        scaled_noise = noise * float(config.global_scale)
        components = np.empty((num_channels, count + 1, length), dtype=np.float32)
        components[:, :count, :] = scaled_waves.astype(np.float32)
        components[:, count, :] = scaled_noise.astype(np.float32)
        mixture = components.sum(axis=1)
        measured = _measured_channels(
            components, noise_meta, oscillatory_count, config.snr_reference
        )
        masks, mask_valid = shared_oracle_masks(
            mixture,
            components,
            energy_rtol=config.mask_energy_rtol,
            energy_atol=config.mask_energy_atol,
        )
        pure = (
            oscillatory_count > 0
            and not use_trend
            and not noise_meta["noise_present"]
            and all(family == "sine" for family in families)
        )
        metadata = {
            "num_samples": int(length),
            "num_channels": int(num_channels),
            "num_modes": int(count),
            "sampling_rate": float(config.sampling_rate),
            "oscillation_scene": scene,
            "families": families,
            "sine_grid_aligned": grid_flags,
            "trend_family": families[-1] if use_trend else None,
            "noise_present": noise_meta["noise_present"],
            "noise_tier": noise_meta["noise_tier"],
            "noise_type": noise_meta["noise_type"],
            "snr_reference": config.snr_reference,
            "snr_db": noise_meta["snr_db"],
            "snr_db_per_channel": noise_meta["snr_db_per_channel"],
            "snr_db_measured_per_channel": measured["target_reference"],
            "snr_db_oscillatory_per_channel": measured["oscillatory"],
            "shared_noise": noise_meta["shared_noise"],
            "pure_sine_record": bool(pure),
            "mode_present": present.astype(bool).tolist(),
        }
        return {
            "mixture": mixture,
            "components": components,
            "masks": masks,
            "mask_valid": mask_valid,
            "metadata": metadata,
        }


def _require_int(name: str, value: int, *, minimum: int) -> int:
    if type(value) is not int:
        raise GenerationError(f"{name} must be an integer")
    if value < minimum:
        raise GenerationError(f"{name} must be >= {minimum}")
    return value


def _choice(rng: np.random.RandomState, probabilities: dict[str, float]) -> str:
    names = list(probabilities)
    weights = [float(probabilities[name]) for name in names]
    return str(rng.choice(np.asarray(names), p=np.asarray(weights)))


def _mode_count(
    rng: np.random.RandomState,
    config: AMSDNNGeneratorConfig,
    num_modes: int | None,
) -> int:
    if num_modes is not None:
        return int(num_modes)
    counts = list(range(config.min_modes, config.max_modes + 1))
    probabilities = list(config.mode_count_probs or ())
    return int(rng.choice(np.asarray(counts), p=np.asarray(probabilities)))


def _oscillation_families(
    rng: np.random.RandomState,
    config: AMSDNNGeneratorConfig,
    count: int,
) -> tuple[str, list[str]]:
    if count <= 0:
        return "none", []
    if count == 1:
        if float(rng.rand()) < config.single_oscillation_sine_probability:
            families = ["sine"]
        else:
            families = [_non_sine_family(rng, config)]
        return "single", [_with_piecewise(rng, config, family) for family in families]
    scene = _choice(rng, config.oscillation_scene_probs)
    if scene == "pure_sine":
        families = ["sine"] * count
    elif scene == "non_sine":
        families = [_non_sine_family(rng, config) for _ in range(count)]
    else:
        sine_count = 1 + int(
            rng.binomial(count - 2, config.mixed_sine_slot_probability)
        )
        sine_count = min(max(sine_count, 1), count - 1)
        families = ["sine"] * sine_count + [
            _non_sine_family(rng, config) for _ in range(count - sine_count)
        ]
        rng.shuffle(families)
        scene = "mixed"
    return scene, [_with_piecewise(rng, config, family) for family in families]


def _with_piecewise(
    rng: np.random.RandomState, config: AMSDNNGeneratorConfig, family: str
) -> str:
    """Replace one oscillatory slot with a sawtooth or triangle.

    Each oscillatory component is a sawtooth with ``sawtooth_probability``
    and a triangle with ``triangle_probability``. The remaining probability
    keeps the family already drawn by the sine or non-sine scene. A zero
    total does not consume the random stream.
    """

    sawtooth = float(config.sawtooth_probability)
    triangle = float(config.triangle_probability)
    total = sawtooth + triangle
    if total <= 0.0:
        return family
    draw = float(rng.rand())
    if draw < sawtooth:
        return "sawtooth"
    if draw < total:
        return "triangle"
    return family


def _non_sine_family(rng: np.random.RandomState, config: AMSDNNGeneratorConfig) -> str:
    group = _choice(rng, config.non_sine_family_probs)
    if group == "am_fm":
        return _choice(rng, config.am_fm_subtype_probs)
    if group == "chirp":
        return _choice(rng, config.chirp_subtype_probs)
    return "smooth_intermittent"


def _presence_kind(rng: np.random.RandomState, config: AMSDNNGeneratorConfig) -> str:
    draw = float(rng.rand())
    if draw < config.private_mode_probability:
        return "private"
    if draw < config.private_mode_probability + config.partial_mode_probability:
        return "partial"
    return "shared"


def _band(config: AMSDNNGeneratorConfig, length: int) -> tuple[float, float, float]:
    rate = float(config.sampling_rate)
    nyquist = 0.5 * rate
    margin = float(config.nyquist_margin_bins) * rate / float(length)
    low = max(margin, float(config.carrier_low_fraction) * nyquist)
    high = min(nyquist - margin, float(config.carrier_high_fraction) * nyquist)
    if high <= low:
        raise RetrySample("frequency band collapsed after the Nyquist margin")
    return low, high, rate / float(length)


def _draw_mode_spec(
    rng: np.random.RandomState,
    config: AMSDNNGeneratorConfig,
    length: int,
    family: str,
    occupied: list[float],
) -> dict[str, Any]:
    low, high, bin_hz = _band(config, length)
    rms = float(
        np.exp(
            rng.uniform(
                np.log(config.component_rms_range[0]),
                np.log(config.component_rms_range[1]),
            )
        )
    )
    if family in ("linear_trend", "quadratic_trend"):
        trend_rms = float(rng.uniform(*config.trend_rms_range))
        return {
            "family": family,
            "center_hz": 0.0,
            "grid_aligned": None,
            "rms": trend_rms,
        }
    if family in ("sine", "sawtooth", "triangle"):
        draw_high = high
        if family in ("sawtooth", "triangle"):
            # A ramp needs several samples per period. Cap the fundamental so
            # its eighth harmonic still lies inside the legal carrier band.
            capped = high / 8.0
            if capped > low:
                draw_high = capped
        frequency, aligned = _draw_sine_frequency(
            rng, config, length, low, draw_high, bin_hz, occupied
        )
        occupied.append(frequency)
        return {
            "family": family,
            "center_hz": frequency,
            "frequency_hz": frequency,
            "grid_aligned": aligned,
            "phase0": float(rng.uniform(0.0, 2.0 * np.pi)),
            "rms": rms,
        }
    center = _draw_center(rng, low, high, bin_hz)
    spec: dict[str, Any] = {
        "family": family,
        "center_hz": center,
        "grid_aligned": None,
        "phase0": float(rng.uniform(0.0, 2.0 * np.pi)),
        "rms": rms,
    }
    if family == "smooth_am":
        spec["am_depth"] = float(rng.uniform(*config.am_depth_range))
        spec["am_cycles"] = float(rng.uniform(*config.am_cycles_range))
        spec["envelope_phase"] = float(rng.uniform(0.0, 2.0 * np.pi))
    elif family == "sinusoidal_fm":
        room = min(center - low, high - center)
        if room <= 0.0:
            raise RetrySample("FM carrier has no room inside the band")
        fraction = float(rng.uniform(*config.fm_deviation_fraction_range))
        spec["fm_deviation_hz"] = fraction * room
        spec["fm_cycles"] = float(rng.uniform(*config.fm_cycles_range))
        spec["modulation_phase"] = float(rng.uniform(0.0, 2.0 * np.pi))
    elif family in ("linear_chirp", "quadratic_chirp"):
        bandwidth = float(rng.uniform(*config.bandwidth_bins_range)) * bin_hz
        bandwidth = min(bandwidth, high - low)
        if bandwidth <= 0.0:
            raise RetrySample("chirp bandwidth collapsed")
        start = float(rng.uniform(low, high - bandwidth))
        upward = bool(rng.rand() < 0.5)
        spec["start_hz"] = start if upward else start + bandwidth
        spec["stop_hz"] = start + bandwidth if upward else start
        spec["center_hz"] = 0.5 * (spec["start_hz"] + spec["stop_hz"])
        spec["chirp_order"] = 1 if family == "linear_chirp" else 2
    elif family == "smooth_intermittent":
        fraction = float(rng.uniform(*config.burst_width_fraction_range))
        width = max(8, int(round(fraction * length)))
        width = min(width, length)
        start = int(rng.randint(0, length - width + 1))
        spec["burst_start"] = start
        spec["burst_width"] = width
        spec["burst_edge"] = max(1, int(round(config.burst_edge_fraction * width)))
    else:
        raise RetrySample(f"unsupported component family {family}")
    return spec


def _draw_sine_frequency(
    rng: np.random.RandomState,
    config: AMSDNNGeneratorConfig,
    length: int,
    low: float,
    high: float,
    bin_hz: float,
    occupied: list[float],
) -> tuple[float, bool]:
    aligned = bool(rng.rand() < config.sine_bin_aligned_probability)
    separation = float(config.sine_min_separation_bins) * bin_hz
    q_lo = max(1, int(np.ceil(low / bin_hz - 1e-9)))
    q_hi = min(length // 2 - 1, int(np.floor(high / bin_hz + 1e-9)))
    if q_hi < q_lo:
        raise RetrySample("no legal sine bin inside the frequency margin")
    for _try in range(64):
        if aligned:
            frequency = int(rng.randint(q_lo, q_hi + 1)) * bin_hz
        else:
            frequency = float(rng.uniform(low, high))
            if abs(frequency / bin_hz - round(frequency / bin_hz)) < 0.2:
                continue
        if all(abs(frequency - previous) >= separation - 1e-9 for previous in occupied):
            return float(frequency), aligned
    raise RetrySample("sine frequencies ran out of separated candidates")


def _draw_center(
    rng: np.random.RandomState, low: float, high: float, bin_hz: float
) -> float:
    del bin_hz
    if high <= low:
        raise RetrySample("cannot place a carrier in an empty band")
    return float(rng.uniform(low, high))


def _render(
    spec: dict[str, Any],
    length: int,
    sampling_rate: float,
    phase_offset: float,
) -> np.ndarray:
    family = str(spec["family"])
    phase = float(spec.get("phase0", 0.0)) + phase_offset
    rms = float(spec["rms"])
    if family == "sine":
        return sine_wave(length, sampling_rate, float(spec["frequency_hz"]), phase, rms)
    if family == "sawtooth":
        return sawtooth_wave(
            length, sampling_rate, float(spec["frequency_hz"]), phase, rms
        )
    if family == "triangle":
        return triangle_wave(
            length, sampling_rate, float(spec["frequency_hz"]), phase, rms
        )
    if family == "smooth_am":
        return amplitude_modulated(
            length,
            sampling_rate,
            float(spec["center_hz"]),
            phase,
            rms,
            float(spec["am_depth"]),
            float(spec["am_cycles"]),
            float(spec["envelope_phase"]),
        )
    if family == "sinusoidal_fm":
        waveform, instantaneous = frequency_modulated(
            length,
            sampling_rate,
            float(spec["center_hz"]),
            float(spec["fm_deviation_hz"]),
            float(spec["fm_cycles"]),
            phase,
            float(spec["modulation_phase"]),
            rms,
        )
        _check_band(instantaneous, sampling_rate, length)
        return waveform
    if family in ("linear_chirp", "quadratic_chirp"):
        waveform, instantaneous = chirp_wave(
            length,
            sampling_rate,
            float(spec["start_hz"]),
            float(spec["stop_hz"]),
            int(spec["chirp_order"]),
            phase,
            rms,
        )
        _check_band(instantaneous, sampling_rate, length)
        return waveform
    if family == "smooth_intermittent":
        return intermittent_wave(
            length,
            sampling_rate,
            float(spec["center_hz"]),
            phase,
            rms,
            int(spec["burst_start"]),
            int(spec["burst_width"]),
            int(spec["burst_edge"]),
        )
    if family in ("linear_trend", "quadratic_trend"):
        return trend_wave(length, family, rms)
    raise RetrySample(f"cannot render {family}")


def _check_band(instantaneous: np.ndarray, sampling_rate: float, length: int) -> None:
    nyquist = 0.5 * float(sampling_rate)
    margin = nyquist / float(length)
    lowest = float(np.min(instantaneous))
    highest = float(np.max(instantaneous))
    if lowest < margin or highest > nyquist - margin:
        raise RetrySample("instantaneous frequency left the Nyquist margin")


def _draw_noise(
    rng: np.random.RandomState,
    config: AMSDNNGeneratorConfig,
    signal: np.ndarray,
    oscillatory: np.ndarray,
    length: int,
    num_channels: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    tier = _choice(rng, config.noise_tier_probs)
    if tier == "absent":
        return np.zeros((num_channels, length), dtype=np.float64), {
            "noise_present": False,
            "noise_tier": "absent",
            "noise_type": None,
            "snr_db": None,
            "snr_db_per_channel": [None] * num_channels,
            "shared_noise": False,
        }
    family = _choice(rng, config.noise_type_probs)
    exponent = _noise_exponent(rng, config, family)
    span = config.noise_tier_db[tier]
    if span is None:
        raise RetrySample(f"noise tier {tier} has no SNR range")
    nominal = float(rng.uniform(span[0], span[1]))
    targets = []
    for _channel in range(num_channels):
        if config.channel_snr_jitter_db == 0.0:
            targets.append(nominal)
            continue
        jitter = float(
            rng.uniform(-config.channel_snr_jitter_db, config.channel_snr_jitter_db)
        )
        targets.append(float(min(max(nominal + jitter, span[0]), span[1])))
    shared = bool(rng.rand() < config.shared_noise_probability)
    fraction = (
        float(rng.uniform(*config.shared_noise_fraction_range)) if shared else 0.0
    )
    common = (
        color_noise(length, config.sampling_rate, family, exponent, rng)
        if shared
        else None
    )
    private = np.stack(
        [
            color_noise(length, config.sampling_rate, family, exponent, rng)
            for _channel in range(num_channels)
        ],
        axis=0,
    )
    mixed = correlate_channels(private, fraction, common)
    if float(rng.rand()) < config.noise_envelope_probability:
        mixed = mixed * _smooth_envelope(rng, length)
    reference = signal if config.snr_reference == "clean" else oscillatory
    scaled = np.zeros_like(mixed)
    for channel, target in enumerate(targets):
        if float(np.mean(np.square(reference[channel]))) <= 0.0:
            raise RetrySample(
                f"{config.snr_reference} SNR reference has no power on a channel"
            )
        scaled[channel] = scale_channel_snr(mixed[channel], reference[channel], target)
    return scaled, {
        "noise_present": True,
        "noise_tier": tier,
        "noise_type": family,
        "snr_db": nominal,
        "snr_db_per_channel": targets,
        "shared_noise": shared,
    }


def _noise_exponent(
    rng: np.random.RandomState, config: AMSDNNGeneratorConfig, family: str
) -> float:
    if family == "pink":
        return float(config.pink_psd_exponent)
    if family == "colored":
        return float(rng.uniform(*config.colored_psd_exponent_range))
    return 0.0


def _smooth_envelope(rng: np.random.RandomState, length: int) -> np.ndarray:
    width = max(3, int(length) // 16)
    kernel = np.ones(width, dtype=np.float64) / float(width)
    smooth = np.convolve(rng.normal(size=int(length)), kernel, mode="same")
    envelope = smooth - np.min(smooth) + 0.05
    return envelope / max(float(np.mean(envelope)), 1e-12)


def _measured_channels(
    components: np.ndarray,
    noise_meta: dict[str, Any],
    oscillatory_count: int,
    reference_name: str,
) -> dict[str, list[float | None]]:
    signal = components[:, :-1, :].astype(np.float64)
    noise = components[:, -1, :].astype(np.float64)
    oscillatory = (
        signal[:, :oscillatory_count, :].sum(axis=1)
        if oscillatory_count
        else np.zeros(noise.shape, dtype=np.float64)
    )
    clean = signal.sum(axis=1)
    reference = clean if reference_name == "clean" else oscillatory
    if not noise_meta["noise_present"]:
        empty = [None] * noise.shape[0]
        return {"target_reference": empty, "oscillatory": empty}
    target_reference = [
        measured_snr_db(reference[channel], noise[channel])
        for channel in range(noise.shape[0])
    ]
    oscillatory_snr = [
        measured_snr_db(oscillatory[channel], noise[channel])
        for channel in range(noise.shape[0])
    ]
    return {"target_reference": target_reference, "oscillatory": oscillatory_snr}

r"""
Noise robustness
================

Each column is one draw of the three-tone signal at a different input SNR. The tones are


.. math::

   f(t) = \cos(4\pi t) + \tfrac{1}{4}\cos(48\pi t) + \tfrac{1}{8}\cos(576\pi t)


on :math:`[0, 1)`, sampled at 1024 Hz: 2 Hz, 24 Hz, and 288 Hz. AMSDNN's waveform is the sum of the six signal slots. The noise slot is not included. The bottom row shows the spectrum of those slots in color, the spectrum of the noisy input in gray, and dashed lines at the three tone frequencies.
"""

# %%
import contextlib
import io
import math
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.gridspec import GridSpec


def repository_root() -> Path:
    starts = [Path.cwd().resolve()]
    script = Path(sys.argv[0]).resolve()
    starts.append(script if script.is_dir() else script.parent)
    seen = set()
    for start in starts:
        for candidate in (start, *start.parents):
            if candidate in seen:
                continue
            seen.add(candidate)
            if (candidate / "src" / "amsdnn").is_dir():
                return candidate
    raise FileNotFoundError("repository root was not found")


ROOT = repository_root()
sys.path.insert(0, str(ROOT / "src"))

from amsdnn.pipeline import AMSDNNPipeline
from amsdnn.utils.examples import (
    test_multivariate_noise_robustness,
    test_univariate_noise_robustness,
)

MODEL_ID = "FlowVortex/AMSDNN"
LENGTH = 1024
SAMPLING_RATE = float(LENGTH)
FIGURE_SNRS = (-7.5, -5.0, 0.0, 5.0)
SIGNAL_SLOTS = 6
TONE_COUNT = 3
VMD_ALPHA = 2000
CHANNEL_FREQUENCIES = ((2.0, 288.0), (2.0, 24.0, 288.0), (24.0, 288.0))
COMPONENT_COLORS = ("#C51B7D", "#1B9E77", "#3565A8")


def apply_style() -> None:
    """Use Times New Roman when the font is installed."""

    available = {font.name for font in font_manager.fontManager.ttflist}
    family = "Times New Roman" if "Times New Roman" in available else "serif"
    plt.rcParams.update(
        {
            "font.family": family,
            "mathtext.fontset": "stix",
            "axes.labelsize": 10,
            "axes.titlesize": 12,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.6,
        }
    )


def univariate_clean(length: int = LENGTH) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return time, the clean sum, and the three tones.

    ``f(t) = cos(4 π t) + (1/4) cos(48 π t) + (1/8) cos(576 π t)``
    on ``[0, 1)``. The tones are 2 Hz, 24 Hz, and 288 Hz.
    """

    time, _signal, components, _noise = test_univariate_noise_robustness(
        seq_length=length,
        noise_variance=0.0,
        seed=0,
    )
    return time, components.sum(axis=0), components


def multivariate_clean(
    length: int = LENGTH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, ...]]:
    """Return time, the clean mixture, the tones, and their frequencies.

    MEMD needs at least three channels. Channel 0 carries 2 Hz and 288 Hz,
    channel 1 carries all three tones, and channel 2 carries 24 Hz and 288 Hz.
    A missing tone is zero on that channel. ``components`` has shape
    ``[C, K, T]``.
    """

    time, _signal, components, _noise, frequencies = test_multivariate_noise_robustness(
        seq_length=length,
        channel_frequencies=CHANNEL_FREQUENCIES,
        noise_variance=0.0,
        seed=0,
    )
    return time, components.sum(axis=1), components, frequencies


def add_snr_noise(
    clean: np.ndarray, snr_db: float, rng: np.random.Generator
) -> np.ndarray:
    """Add white Gaussian noise at ``snr_db`` relative to ``clean``."""

    values = np.asarray(clean, dtype=np.float64)
    power = float(np.mean(np.square(values)))
    if power <= 1e-18:
        return np.array(values, copy=True)
    sigma = math.sqrt(power / (10.0 ** (float(snr_db) / 10.0)))
    return values + rng.normal(0.0, sigma, size=values.shape)


def _observations(
    clean: np.ndarray, snrs: tuple[float, ...], seed: int
) -> list[np.ndarray]:
    rng = np.random.default_rng(int(seed))
    return [add_snr_noise(clean, snr_db, rng) for snr_db in snrs]


def reconstruct_vmd(noisy: np.ndarray) -> np.ndarray:
    """Sum three VMD modes of one univariate series."""

    import pysdkit

    modes = pysdkit.VMD(
        alpha=VMD_ALPHA,
        K=TONE_COUNT,
        tau=0.0,
        init="uniform",
        DC=False,
        max_iter=500,
    ).fit_transform(np.asarray(noisy, dtype=np.float64).ravel())
    return np.sum(np.asarray(modes, dtype=np.float64), axis=0)


def reconstruct_memd(record: np.ndarray) -> np.ndarray:
    """Sum every MEMD mode except the leading IMF. The result has shape ``[C, T]``."""

    import pysdkit

    sink = io.StringIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stdout(sink):
            modes = pysdkit.MEMD(max_iter=80).fit_transform(
                np.asarray(record, dtype=np.float64)
            )
    values = np.asarray(modes, dtype=np.float64)
    kept = values if values.shape[0] < 2 else values[1:]
    return np.swapaxes(np.sum(kept, axis=0), 0, 1)


def reconstruct_mvmd(record: np.ndarray) -> np.ndarray:
    """Sum three MVMD modes and return shape ``[C, T]``."""

    import pysdkit

    modes = pysdkit.MVMD(
        alpha=float(VMD_ALPHA),
        K=TONE_COUNT,
        tau=0.0,
        init="zero",
        DC=False,
        tol=1e-7,
        max_iter=100,
    ).fit_transform(np.asarray(record, dtype=np.float64))
    return np.swapaxes(np.sum(np.asarray(modes, dtype=np.float64), axis=0), 0, 1)


def amsdnn_imfs(pipeline: AMSDNNPipeline, records: list[np.ndarray]) -> np.ndarray:
    """Return AMSDNN modes for each record, shape ``[N, C, T, 7]``."""

    batch = np.stack(
        [
            record if np.asarray(record).ndim == 2 else np.asarray(record)[None, :]
            for record in records
        ]
    )
    output = pipeline.fit_transform(
        batch,
        sampling_rate=SAMPLING_RATE,
        empty_mode_ratio=None,
    )
    return np.asarray(output.imfs, dtype=np.float64)


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    if np.ptp(left) <= 1e-8 or np.ptp(right) <= 1e-8:
        return 0.0
    score = float(np.corrcoef(left.ravel(), right.ravel())[0, 1])
    if not np.isfinite(score):
        return 0.0
    return abs(score)


def _pair_modes(modes: np.ndarray, references: np.ndarray) -> list[np.ndarray | None]:
    """Give each reference the unused mode with the largest absolute correlation.

    ``modes`` is ``[K, T]`` or ``[C, T, K]``. ``references`` is ``[R, T]`` or
    ``[C, R, T]``. A multivariate score ignores channels where that reference
    is zero.
    """

    if modes.ndim == 2:
        mode_list = [modes[index] for index in range(modes.shape[0])]
        reference_list = [references[index] for index in range(references.shape[0])]
    else:
        mode_list = [modes[:, :, index] for index in range(modes.shape[-1])]
        reference_list = [
            references[:, index, :] for index in range(references.shape[1])
        ]
    pairs: list[tuple[float, int, int]] = []
    for mode_index, mode in enumerate(mode_list):
        for ref_index, reference in enumerate(reference_list):
            if reference.ndim == 1:
                score = _correlation(mode, reference)
            else:
                active = np.ptp(reference, axis=1) > 1e-8
                if not np.any(active):
                    score = 0.0
                else:
                    score = float(
                        np.mean(
                            [
                                _correlation(mode[channel], reference[channel])
                                for channel in np.flatnonzero(active)
                            ]
                        )
                    )
            pairs.append((score, mode_index, ref_index))
    pairs.sort(reverse=True)
    used: set[int] = set()
    chosen: dict[int, np.ndarray] = {}
    for score, mode_index, ref_index in pairs:
        if score <= 0.0 or mode_index in used or ref_index in chosen:
            continue
        used.add(mode_index)
        chosen[ref_index] = mode_list[mode_index]
    return [chosen.get(index) for index in range(len(reference_list))]


def amplitude_spectrum(series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean one-sided amplitude spectrum, omitting the DC bin."""

    values = np.asarray(series, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    spectrum = np.abs(np.fft.rfft(values, axis=-1)) / values.shape[-1]
    spectrum = np.mean(spectrum, axis=0)
    frequency = np.fft.rfftfreq(values.shape[-1], d=1.0 / SAMPLING_RATE)
    return frequency[1:], np.maximum(spectrum[1:], 1e-8)


def univariate_columns(
    pipeline: AMSDNNPipeline, snrs: tuple[float, ...] = FIGURE_SNRS, seed: int = 0
) -> tuple[np.ndarray, list[dict], np.ndarray]:
    """One noisy draw per SNR, with the VMD sum and the AMSDNN signal slots."""

    time, clean, components = univariate_clean()
    observed = _observations(clean, snrs, seed)
    imfs = amsdnn_imfs(pipeline, observed)
    columns = []
    for index, (snr_db, noisy) in enumerate(zip(snrs, observed)):
        slots = np.moveaxis(imfs[index, 0, :, :SIGNAL_SLOTS], -1, 0)
        columns.append(
            {
                "snr": float(snr_db),
                "waves": {
                    "Input": noisy,
                    "VMD": reconstruct_vmd(noisy),
                    "AMSDNN": slots.sum(axis=0),
                },
                "components": _pair_modes(slots, components),
            }
        )
    return time, columns, components


def multivariate_columns(
    pipeline: AMSDNNPipeline, snrs: tuple[float, ...] = FIGURE_SNRS, seed: int = 1
) -> tuple[np.ndarray, list[dict], np.ndarray, tuple[float, ...]]:
    """One noisy draw per SNR, with MEMD, MVMD, and the AMSDNN signal slots."""

    time, clean, components, frequencies = multivariate_clean()
    observed = _observations(clean, snrs, seed)
    imfs = amsdnn_imfs(pipeline, observed)
    columns = []
    for index, (snr_db, noisy) in enumerate(zip(snrs, observed)):
        slots = imfs[index, :, :, :SIGNAL_SLOTS]
        columns.append(
            {
                "snr": float(snr_db),
                "waves": {
                    "Input": noisy,
                    "MEMD": reconstruct_memd(noisy),
                    "MVMD": reconstruct_mvmd(noisy),
                    "AMSDNN": slots.sum(axis=-1),
                },
                "components": _pair_modes(slots, components),
            }
        )
    return time, columns, components, frequencies


def _draw_wave(axis, time: np.ndarray, values: np.ndarray) -> None:
    series = np.atleast_2d(np.asarray(values, dtype=np.float64))
    if series.shape[0] == 1:
        axis.plot(time, series[0], color="black", linewidth=0.55)
        return
    span = float(np.max(np.ptp(series, axis=1)))
    gap = 1.35 * span if span > 0.0 else 1.0
    for index, channel in enumerate(series):
        axis.plot(time, channel - index * gap, color="black", linewidth=0.5)


def _draw_spectrum(
    axis,
    noisy: np.ndarray,
    components: list[np.ndarray | None],
    frequencies: tuple[float, ...],
    legend: bool,
) -> None:
    frequency, amplitude = amplitude_spectrum(noisy)
    axis.loglog(
        frequency, amplitude, color="0.72", linewidth=0.8, label="Input", zorder=1
    )
    for component, color, tone in zip(components, COMPONENT_COLORS, frequencies):
        if component is None:
            continue
        component_frequency, component_amplitude = amplitude_spectrum(component)
        axis.loglog(
            component_frequency,
            component_amplitude,
            color=color,
            linewidth=1.15,
            label=f"{tone:g} Hz",
            zorder=2,
        )
    for tone in frequencies:
        axis.axvline(
            tone, color="0.35", linewidth=0.6, linestyle=(0, (2.0, 1.6)), zorder=0
        )
    axis.set_xlim(1.0, SAMPLING_RATE / 2.0)
    if legend:
        axis.legend(frameon=False, fontsize=7, loc="lower right")


def plot_denoising(
    time: np.ndarray,
    columns: list[dict],
    frequencies: tuple[float, ...],
    path: Path | None = None,
):
    """Draw one SNR per column. The last row is the AMSDNN component spectra."""

    row_names = tuple(columns[0]["waves"])
    figure = plt.figure(figsize=(12.4, 1.35 * (len(row_names) + 1.35)))
    grid = GridSpec(
        len(row_names) + 1,
        len(columns),
        figure=figure,
        height_ratios=(1.0,) * len(row_names) + (1.35,),
        hspace=0.28,
        wspace=0.16,
    )
    for column_index, column in enumerate(columns):
        previous = None
        for row_index, name in enumerate(row_names):
            axis = figure.add_subplot(grid[row_index, column_index], sharex=previous)
            previous = axis
            _draw_wave(axis, time, column["waves"][name])
            axis.set_xlim(0.0, 1.0)
            show_scale = (
                column_index == 0 and np.asarray(column["waves"][name]).ndim == 1
            )
            axis.tick_params(direction="in", labelleft=show_scale)
            if column_index == 0:
                axis.set_ylabel(name)
            if row_index == 0:
                axis.set_title(f"{column['snr']:g} dB")
            if row_index == len(row_names) - 1:
                axis.set_xlabel("Time (s)")
            else:
                axis.tick_params(labelbottom=False)
        spectrum = figure.add_subplot(grid[-1, column_index])
        _draw_spectrum(
            spectrum,
            column["waves"]["Input"],
            column["components"],
            frequencies,
            legend=column_index == 0,
        )
        spectrum.set_xlabel("Frequency (Hz)")
        spectrum.tick_params(direction="in", labelleft=column_index == 0)
        if column_index == 0:
            spectrum.set_ylabel("Spectrum")
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=160, bbox_inches="tight")
    return figure


apply_style()
pipeline = AMSDNNPipeline.from_pretrained(MODEL_ID)

# %%
# Univariate signal
# -----------------
#
# The classical row is VMD with three modes, one for each tone. Their sum is the waveform. The four columns are :math:`-7.5`, :math:`-5`, :math:`0`, and :math:`5` dB.

# %%
time, columns, _components = univariate_columns(pipeline)
univariate_figure = plot_denoising(time, columns, (2.0, 24.0, 288.0))

# %%
# Multivariate signal
# -------------------
#
# The record has three channels, because MEMD does not accept fewer. Channel 0 carries 2 Hz and 288 Hz, channel 1 carries all three tones, and channel 2 carries 24 Hz and 288 Hz. A missing tone is zero on that channel. Inside each waveform panel the channels are stacked with a vertical gap, from top to bottom. MEMD drops its leading IMF and sums the rest. MVMD uses three modes. The spectrum row is again the AMSDNN signal slots.

# %%
time, columns, _components, frequencies = multivariate_columns(pipeline)
multivariate_figure = plot_denoising(time, columns, frequencies)

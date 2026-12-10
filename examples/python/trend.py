"""
Trends
======

AMSDNN is pretrained on trend-free mixtures from ModeMaskGen. A slow trend is not a mode the network was trained to isolate, and a low-frequency oscillation can be folded into that trend. This notebook repeats the linear-trend signal from the manuscript, then keeps the same two tones and replaces the line with a quadratic.

Each comparison has four columns.

- **AMSDNN** scores the mixture in one forward pass.
- **AMSDNN + EMD** removes the trend with EMD, then scores only the residual. This is the remedy in the manuscript. The first step is ``AMSDNNPipeline.remove_trend``.
- **EMD** and **VMD** estimate a trend mode of their own.

A solid line is an estimate. A dashed line is the closed-form component. A zero line means that component was not recovered as its own mode: no estimate reached an absolute correlation of 0.8 with it. Rows follow the formula, with the trend first.
"""

# %%
import sys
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

MODEL_ID = "FlowVortex/AMSDNN"
LENGTH = 1024
SAMPLING_RATE = float(LENGTH)
MIN_CORRELATION = 0.8
EMPTY_RATIO = 0.01
COMPONENT_COLORS = ("#1f77b4", "#2ca02c", "#c51b7d")
METHOD_NAMES = ("AMSDNN", "AMSDNN + EMD", "EMD", "VMD")


def apply_style() -> None:
    """Use a serif face when Times New Roman is installed."""

    available = {font.name for font in font_manager.fontManager.ttflist}
    family = "Times New Roman" if "Times New Roman" in available else "serif"
    plt.rcParams.update(
        {
            "font.family": family,
            "mathtext.fontset": "stix",
            "axes.labelsize": 11,
            "axes.titlesize": 13,
            "xtick.labelsize": 9,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.6,
        }
    )


def linear_signal(length: int = LENGTH) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return time, the mixture, and the three linear-trend references.

    ``f(t) = 6t + cos(8 π t) + 0.5 cos(40 π t)`` on ``[0, 1)``.
    The rows are the line, the 4 Hz cosine, and the 20 Hz cosine.
    """

    time = np.arange(length, dtype=np.float64) / float(length)
    references = np.stack(
        [
            6.0 * time,
            np.cos(8.0 * np.pi * time),
            0.5 * np.cos(40.0 * np.pi * time),
        ]
    )
    return time, references.sum(axis=0), references


def quadratic_signal(length: int = LENGTH) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the same two tones added to a quadratic trend.

    ``f(t) = 6t² + cos(8 π t) + 0.5 cos(40 π t)`` on ``[0, 1)``.
    """

    time = np.arange(length, dtype=np.float64) / float(length)
    references = np.stack(
        [
            6.0 * time**2,
            np.cos(8.0 * np.pi * time),
            0.5 * np.cos(40.0 * np.pi * time),
        ]
    )
    return time, references.sum(axis=0), references


def _significant(modes: np.ndarray, scale: float) -> list[np.ndarray]:
    """Keep rows whose peak-to-peak range is at least ``EMPTY_RATIO`` of ``scale``."""

    threshold = EMPTY_RATIO * float(scale)
    return [
        np.asarray(row, dtype=np.float64) for row in modes if np.ptp(row) >= threshold
    ]


def match_components(
    candidates: list[np.ndarray],
    references: np.ndarray,
    min_correlation: float = MIN_CORRELATION,
) -> np.ndarray:
    """Pair each reference with one candidate, or with zeros when none qualifies.

    Pairing is greedy on absolute correlation. A pair below
    ``min_correlation`` is refused, so a missed oscillation stays a zero row
    instead of being filled by an unrelated slot.
    """

    pairs: list[tuple[float, int, int]] = []
    for index, row in enumerate(candidates):
        if np.ptp(row) <= 1e-8:
            continue
        for component, reference in enumerate(references):
            score = float(np.corrcoef(row, reference)[0, 1])
            pairs.append((abs(score), index, component))
    pairs.sort(reverse=True)
    used: set[int] = set()
    chosen: dict[int, np.ndarray] = {}
    for score, index, component in pairs:
        if score < min_correlation or index in used or component in chosen:
            continue
        used.add(index)
        chosen[component] = candidates[index]
    length = int(references.shape[-1])
    return np.stack(
        [
            chosen.get(component, np.zeros(length))
            for component in range(len(references))
        ]
    )


def compare(
    pipeline: AMSDNNPipeline, references: np.ndarray, mixture: np.ndarray
) -> list[np.ndarray]:
    """Decompose ``mixture`` four ways and align every result to ``references``."""

    import pysdkit

    observed = np.asarray(mixture, dtype=np.float64)
    scale = float(np.ptp(observed))
    record = observed[None, :]

    direct = pipeline.fit_transform(
        record,
        sampling_rate=SAMPLING_RATE,
        empty_mode_ratio=None,
    )
    direct_modes = np.moveaxis(np.asarray(direct.imfs)[0], -1, 0)[:-1]

    periodic, trend = pipeline.remove_trend(record, method="emd")
    residual = pipeline.fit_transform(
        periodic,
        sampling_rate=SAMPLING_RATE,
        empty_mode_ratio=None,
    )
    residual_modes = np.moveaxis(np.asarray(residual.imfs)[0], -1, 0)[:-1]
    detrended = [np.asarray(trend).reshape(-1), *_significant(residual_modes, scale)]

    emd = np.asarray(pysdkit.EMD(max_imfs=3).fit_transform(observed), dtype=np.float64)
    vmd = np.asarray(
        pysdkit.VMD(
            alpha=2000,
            K=3,
            tau=0.0,
            init="uniform",
            DC=False,
            max_iter=500,
        ).fit_transform(observed),
        dtype=np.float64,
    )
    groups = (
        _significant(direct_modes, scale),
        detrended,
        _significant(emd, scale),
        _significant(vmd, scale),
    )
    return [match_components(group, references) for group in groups]


def correlation_table(
    estimates: list[np.ndarray], references: np.ndarray, names: tuple[str, str, str]
) -> str:
    """Format one correlation per method and reference. A zero row is missed."""

    lines = [f"{'method':<16}" + "".join(f"{name:>12}" for name in names)]
    for method, estimate in zip(METHOD_NAMES, estimates):
        cells = []
        for row, reference in zip(estimate, references):
            if np.allclose(row, 0.0):
                cells.append(f"{'missed':>12}")
                continue
            score = float(np.corrcoef(row, reference)[0, 1])
            cells.append(f"{score:12.3f}")
        lines.append(f"{method:<16}" + "".join(cells))
    return "\n".join(lines)


def _spectrum(
    series: np.ndarray, sampling_rate: float
) -> tuple[np.ndarray, np.ndarray]:
    """One-sided amplitude spectrum, omitting the DC bin so the axis can be logarithmic."""

    spectrum = np.fft.rfft(np.asarray(series, dtype=np.float64))
    frequency = np.fft.rfftfreq(series.size, d=1.0 / float(sampling_rate))
    amplitude = np.abs(spectrum) / series.size
    return frequency[1:], amplitude[1:]


def plot_references(
    time: np.ndarray,
    mixture: np.ndarray,
    references: np.ndarray,
    labels: tuple[str, str, str],
    title: str,
    path: Path | None = None,
):
    """Plot the mixture and the three closed-form components."""

    figure, axes = plt.subplots(4, 1, figsize=(7.2, 5.6), sharex=True)
    axes[0].plot(time, mixture, color="black", linewidth=1.0)
    axes[0].set_ylabel("signal")
    axes[0].set_title(title)
    for axis, row, label, color in zip(axes[1:], references, labels, COMPONENT_COLORS):
        axis.plot(time, row, color=color, linewidth=1.0)
        axis.set_ylabel(label)
    axes[-1].set_xlabel("Time (s)")
    for axis in axes:
        axis.set_xlim(0.0, 1.0)
        axis.tick_params(direction="in")
    figure.tight_layout()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=160)
    return figure


def plot_comparison(
    time: np.ndarray,
    references: np.ndarray,
    estimates: list[np.ndarray],
    path: Path | None = None,
):
    """Plot four methods against the references, with one spectrum row."""

    figure = plt.figure(figsize=(12.4, 7.0))
    grid = GridSpec(
        4,
        4,
        figure=figure,
        height_ratios=(1.0, 1.0, 1.0, 1.15),
        hspace=0.28,
        wspace=0.16,
    )
    row_labels = (r"$u_1$", r"$u_2$", r"$u_3$")
    time_axes = [[None, None, None, None] for _ in range(3)]
    for column, (name, estimate) in enumerate(zip(METHOD_NAMES, estimates)):
        for row in range(3):
            share_x = time_axes[0][column]
            share_y = time_axes[row][0]
            axis = figure.add_subplot(grid[row, column], sharex=share_x, sharey=share_y)
            time_axes[row][column] = axis
            axis.plot(
                time,
                references[row],
                color="0.45",
                linestyle=(0, (3, 1.4)),
                linewidth=1.0,
                zorder=1,
            )
            axis.plot(
                time,
                estimate[row],
                color=COMPONENT_COLORS[row],
                linewidth=1.05,
                zorder=2,
            )
            axis.set_xlim(0.0, 1.0)
            axis.tick_params(direction="in")
            if column == 0:
                axis.set_ylabel(row_labels[row])
            else:
                axis.tick_params(labelleft=False)
            if row == 0:
                axis.set_title(name)
            if row == 2:
                axis.set_xlabel("Time (s)")
            else:
                axis.tick_params(labelbottom=False)
        spectrum = figure.add_subplot(grid[3, column])
        for row in range(3):
            if np.allclose(estimates[column][row], 0.0):
                continue
            frequency, amplitude = _spectrum(estimates[column][row], SAMPLING_RATE)
            spectrum.loglog(
                frequency,
                np.maximum(amplitude, 1e-8),
                color=COMPONENT_COLORS[row],
                linewidth=1.0,
            )
        spectrum.set_xlim(1.0, SAMPLING_RATE / 2.0)
        spectrum.set_xlabel("Frequency (Hz)")
        spectrum.tick_params(direction="in")
        if column == 0:
            spectrum.set_ylabel(r"$|\hat{u}(f)|$")
    time_axes[0][0].plot(
        [], [], color="0.45", linestyle=(0, (3, 1.4)), label="reference"
    )
    time_axes[0][0].legend(frameon=False, fontsize=8, loc="upper left")
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=160, bbox_inches="tight")
    return figure


apply_style()
pipeline = AMSDNNPipeline.from_pretrained(MODEL_ID)

# %%
# Linear trend
# ------------
#
# The mixture is the linear-trend example from the VMD paper, sampled at 1024 Hz on :math:`[0, 1)`:
#
#
# .. math::
#
#    f(t) = 6t + \cos(8\pi t) + 0.5\cos(40\pi t).
#
#
# The terms are a line, a 4 Hz cosine, and a 20 Hz cosine. No noise is added. The sampling rate equals the length, so those two frequencies fall on integer bins.

# %%
time, mixture, references = linear_signal()
reference_figure = plot_references(
    time,
    mixture,
    references,
    (r"$6t$", r"$\cos(8\pi t)$", r"$0.5\cos(40\pi t)$"),
    "Linear trend",
)

# %%
# Four decompositions
# -------------------
#
# ``remove_trend(..., method="emd")`` splits one record of shape ``[1, T]`` into the oscillatory part and the EMD residue. On this signal the residue follows the line. AMSDNN then decomposes the oscillatory part. ``fit_transform(..., detrend="emd")`` does the same removal internally and stores the residue on ``result.trend``.
#
# EMD is limited to three modes, including the residue. VMD uses three modes, a bandwidth penalty :math:`\alpha = 2000`, :math:`\tau = 0`, and no DC mode. Each estimate is paired with one reference by absolute correlation. A pair below 0.8 is refused, so a slot that mixes the trend with the 4 Hz tone is kept on the trend row and is not also drawn as the cosine.

# %%
periodic, extracted = pipeline.remove_trend(mixture[None, :], method="emd")
residue = np.asarray(extracted).reshape(-1)
score = float(np.corrcoef(residue, references[0])[0, 1])
print(f"periodic {tuple(np.shape(periodic))}, trend {tuple(np.shape(extracted))}")
print(f"EMD residue correlation with 6t: {score:.3f}")

estimates = compare(pipeline, references, mixture)
print(correlation_table(estimates, references, ("trend", "4 Hz", "20 Hz")))
comparison_figure = plot_comparison(time, references, estimates)

# %%
# What the linear trend shows
# ---------------------------
#
# The direct call recovers the 20 Hz tone and does not return a separate 4 Hz tone. That tone is the ripple on :math:`u_1`, and it is the peak near 4 Hz in the spectrum of the trend. The line still correlates with :math:`u_1`, because the ramp is much larger than the cosine, but the two are not separated.
#
# After the EMD residue is removed, the same network separates both tones. EMD and VMD already separate the line from both tones. Training never showed AMSDNN a trend, so the trend has to be removed before the forward pass.

# %%
# Quadratic trend
# ---------------
#
# The next mixture keeps both cosines and replaces the line with :math:`6t^2`:
#
#
# .. math::
#
#    f(t) = 6t^2 + \cos(8\pi t) + 0.5\cos(40\pi t).
#
#
# The oscillatory part is unchanged, so a difference from the previous figure comes from the shape of the trend. This is not the chirp example from the VMD paper.

# %%
time, mixture, references = quadratic_signal()
reference_figure = plot_references(
    time,
    mixture,
    references,
    (r"$6t^{2}$", r"$\cos(8\pi t)$", r"$0.5\cos(40\pi t)$"),
    "Quadratic trend",
)
estimates = compare(pipeline, references, mixture)
print(correlation_table(estimates, references, ("trend", "4 Hz", "20 Hz")))
comparison_figure = plot_comparison(time, references, estimates)

# %%
# What the quadratic trend shows
# ------------------------------
#
# The quadratic is also outside the training distribution, and the direct call fails in the same way. The 4 Hz tone is folded into :math:`u_1`. Its spectral peak sits on the trend, and the 4 Hz row is empty. Removing the EMD residue first lets AMSDNN recover both tones. EMD and VMD again separate all three components.

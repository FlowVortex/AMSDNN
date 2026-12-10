r"""
Three-mode modulation
=====================

The mixture is on :math:`[0, 1)` at 1024 Hz:

.. math::

   x(t) = \frac{4}{\pi}\left(\sin(2\pi 10 t) + \frac{1}{3}\sin(2\pi 30 t) + \frac{1}{2}\sin\left(2\pi\left(50t + 20t^{2}\right)\right)\right).

The first two terms are 10 Hz and 30 Hz. The phase of the third term is :math:`50t + 20t^{2}`, so its instantaneous frequency is :math:`50 + 40t` Hz and it sweeps from 50 Hz to 90 Hz. No noise is added.
"""

# %%
import contextlib
import inspect
import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pysdkit
from matplotlib import font_manager
from scipy.integrate import cumulative_trapezoid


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

available = {font.name for font in font_manager.fontManager.ttflist}
plt.rcParams.update(
    {
        "font.family": "Times New Roman" if "Times New Roman" in available else "serif",
        "mathtext.fontset": "stix",
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.linewidth": 0.6,
    }
)

MODEL_ID = "FlowVortex/AMSDNN"
NFFT = 8192
COLORS = ("#2166ac", "#1b7837", "#c51b7d")
TRUTH_COLOR = "#bdbdbd"
pipeline = AMSDNNPipeline.from_pretrained(MODEL_ID)


def style_axis(axis) -> None:
    axis.tick_params(direction="in", width=0.6, length=3)
    for spine in axis.spines.values():
        spine.set_linewidth(0.6)


def modulus_spectrum(wave: np.ndarray, rate: float, window: bool = False):
    values = np.asarray(wave, dtype=np.float64).ravel()
    if window:
        values = values * np.hanning(values.size)
    modulus = np.abs(np.fft.rfft(values, n=NFFT))
    frequency = np.fft.rfftfreq(NFFT, d=1.0 / rate)
    return frequency, modulus


def _correlation(mode: np.ndarray, reference: np.ndarray) -> float:
    mode = np.asarray(mode, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if np.ptp(mode) <= 1e-8 or np.ptp(reference) <= 1e-8:
        return 0.0
    score = float(np.corrcoef(mode, reference)[0, 1])
    return 0.0 if not np.isfinite(score) else abs(score)


def _align(mode: np.ndarray, reference: np.ndarray) -> np.ndarray:
    sign = 1.0 if float(np.sum(mode * reference)) >= 0.0 else -1.0
    return sign * np.asarray(mode, dtype=np.float64)


def collect_components(
    modes: np.ndarray, references: np.ndarray, minimum: float = 0.15
):
    """Add every occupied mode to the reference it matches, or drop it."""

    rows = [np.asarray(mode, dtype=np.float64) for mode in modes]
    span = np.array([np.ptp(row) for row in rows])
    limit = 0.01 * float(np.max(span)) if span.size else 0.0
    groups = [[] for _ in range(len(references))]
    for row, width in zip(rows, span):
        if width <= limit:
            continue
        scores = [_correlation(row, reference) for reference in references]
        index = int(np.argmax(scores))
        if scores[index] < minimum:
            continue
        groups[index].append(_align(row, references[index]))
    collected = []
    for group, reference in zip(groups, references):
        if group:
            collected.append(np.sum(group, axis=0))
        else:
            collected.append(np.zeros_like(reference, dtype=np.float64))
    return collected


def amsdnn_modes(signal: np.ndarray) -> np.ndarray:
    record = np.asarray(signal, dtype=np.float64).ravel()
    output = pipeline.fit_transform(
        record.reshape(1, -1),
        sampling_rate=SAMPLING_RATE,
        empty_mode_ratio=None,
    )
    imfs = np.asarray(output.imfs)
    if imfs.ndim == 4:
        imfs = imfs[0]
    return np.moveaxis(imfs[..., :-1], -1, 0)[:, 0, :]


def plot_mixture(time, mixture, rate, fmax, ticks, window=False):
    frequency, modulus = modulus_spectrum(mixture, rate, window=window)
    figure, axes = plt.subplots(2, 1, figsize=(7.2, 4.8))
    axes[0].plot(time, mixture, color="#222222", linewidth=0.8)
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_xticks((0.0, 0.5, 1.0))
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel(r"$x(t)$")
    style_axis(axes[0])
    shown = frequency <= fmax
    floor = max(float(np.max(modulus)) * 1e-4, 1e-8)
    axes[1].plot(
        frequency[shown],
        np.maximum(modulus[shown], floor),
        color="#222222",
        linewidth=0.9,
    )
    axes[1].set_yscale("log")
    axes[1].set_ylim(floor, float(np.max(modulus)) * 3.0)
    axes[1].set_xlim(0.0, fmax)
    axes[1].set_xticks(ticks)
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel(r"$|X(f)|$")
    style_axis(axes[1])
    figure.tight_layout()
    return figure


def plot_decomposition(
    time, references, recovered, names, rate, fmax, ticks, window=False
):
    labels = tuple(rf"$u_{index + 1}$" for index in range(len(references)))
    figure = plt.figure(figsize=(3.35 * len(names), 2.05 * (len(references) + 1.05)))
    grid = figure.add_gridspec(
        len(references) + 1,
        len(names),
        height_ratios=(1.0,) * len(references) + (1.15,),
        hspace=0.32,
        wspace=0.22,
    )
    for column, name in enumerate(names):
        share_x = None
        for row, reference in enumerate(references):
            axis = figure.add_subplot(grid[row, column], sharex=share_x)
            if share_x is None:
                share_x = axis
            axis.plot(
                time,
                reference,
                color=TRUTH_COLOR,
                linewidth=1.15,
                linestyle=(0, (3, 1.4)),
                zorder=1,
            )
            axis.plot(
                time,
                recovered[name][row],
                color=COLORS[row],
                linewidth=1.0,
                zorder=2,
            )
            axis.set_xlim(0.0, 1.0)
            axis.set_xticks((0.0, 0.5, 1.0))
            style_axis(axis)
            if column == 0:
                axis.set_ylabel(labels[row])
            else:
                axis.tick_params(labelleft=False)
            if row == 0:
                axis.set_title(name)
            if row == len(references) - 1:
                axis.set_xlabel("Time (s)")
            else:
                axis.tick_params(labelbottom=False)
        spectrum = figure.add_subplot(grid[-1, column])
        drawn = []
        for row, component in enumerate(recovered[name]):
            if np.ptp(component) <= 1e-8:
                continue
            frequency, modulus = modulus_spectrum(component, rate, window=window)
            drawn.append(
                (frequency, modulus, COLORS[row], labels[row] if column == 0 else None)
            )
        peak = max(
            (float(np.max(modulus)) for _frequency, modulus, _color, _label in drawn),
            default=1.0,
        )
        floor = max(peak * 1e-4, 1e-8)
        for frequency, modulus, color, label in drawn:
            shown = frequency <= fmax
            spectrum.plot(
                frequency[shown],
                np.maximum(modulus[shown], floor),
                color=color,
                linewidth=1.05,
                label=label,
            )
        spectrum.set_yscale("log")
        spectrum.set_ylim(floor, peak * 3.0)
        spectrum.set_xlim(0.0, fmax)
        spectrum.set_xticks(ticks)
        spectrum.set_xlabel("Frequency (Hz)")
        style_axis(spectrum)
        if column == 0:
            spectrum.set_ylabel(r"$|X(f)|$")
            spectrum.legend(frameon=False, loc="upper right", fontsize=8)
        else:
            spectrum.tick_params(labelleft=False)
    return figure


# %%
# The mixture
# -----------
#
# The upper row is the waveform. The lower row is the modulus of a Hann-windowed, zero-padded real FFT, on a logarithmic scale, out to 120 Hz. The window keeps the chirp from breaking into a comb of bins.

# %%
LENGTH = 1024
SAMPLING_RATE = float(LENGTH)
FMAX = 120.0
TICKS = (0.0, 10.0, 30.0, 50.0, 90.0)
time = np.arange(LENGTH, dtype=np.float64) / SAMPLING_RATE
scale = 4.0 / np.pi
tone_10 = scale * np.sin(2.0 * np.pi * 10.0 * time)
tone_30 = scale / 3.0 * np.sin(2.0 * np.pi * 30.0 * time)
chirp = scale / 2.0 * np.sin(2.0 * np.pi * (50.0 * time + 20.0 * time**2))
references = np.stack([tone_10, tone_30, chirp])
mixture = references.sum(axis=0)
signal_figure = plot_mixture(time, mixture, SAMPLING_RATE, FMAX, TICKS, window=True)

# %%
# Four decompositions
# -------------------
#
# Columns are AMSDNN, EMD, VMD, and VNCMD. Rows are :math:`u_1` at 10 Hz, :math:`u_2` at 30 Hz, and :math:`u_3` the chirp. AMSDNN adds the signal slots that match one component and leaves the noise slot out. EMD keeps the IMFs and the residue; a mode whose correlation with every component is below 0.15 is dropped. VMD uses :math:`K = 3`. VNCMD is started from the instantaneous frequencies 10 Hz, 30 Hz, and :math:`50 + 40t` Hz. The gray dashed line is the noise-free component.
#
# PySDKit 0.5.0 adds the updated sine carrier without removing the previous one, so the residual grows and the call does not finish. The iteration below removes that term, keeps the last step inside the saved history, and sums a restart over modes rather than over time.


# %%
def emd_modes(signal: np.ndarray) -> np.ndarray:
    model = pysdkit.EMD()
    model.fit_transform(np.asarray(signal, dtype=np.float64).ravel())
    imfs = np.atleast_2d(np.asarray(model.imfs, dtype=np.float64))
    if imfs.shape[-1] != signal.size and imfs.shape[0] == signal.size:
        imfs = imfs.T
    residue = np.asarray(model.residue, dtype=np.float64).reshape(1, -1)
    return np.vstack([imfs, residue])


def vmd_modes(signal: np.ndarray) -> np.ndarray:
    modes = np.asarray(
        pysdkit.VMD(
            alpha=2000.0,
            K=3,
            tau=0.0,
            init="uniform",
            DC=False,
            max_iter=500,
        ).fit_transform(np.asarray(signal, dtype=np.float64).ravel()),
        dtype=np.float64,
    )
    if modes.shape[-1] != signal.size and modes.shape[0] == signal.size:
        modes = modes.T
    return modes


def prepare_vncmd() -> None:
    """Restore the quadrature update missing from PySDKit 0.5.0."""

    import pysdkit._vncmd.vncmd as vncmd_module

    if getattr(vncmd_module, "_modulation_patch", False):
        return
    if not hasattr(vncmd_module, "cumtrapz"):
        vncmd_module.cumtrapz = cumulative_trapezoid
    source = inspect.getsource(vncmd_module.VNCMD.fit_transform)
    replacements = {
        "while sDif > self.tol and iter <= self.max_iter:": (
            "while sDif > self.tol and iter < self.max_iter:"
        ),
        "np.sum(xm * cosm, axis=1), np.sum(ym * sinm, axis=1)": (
            "np.sum(xm * cosm, axis=0), np.sum(ym * sinm, axis=0)"
        ),
        "lamuda = np.zeros(shape=(1, len(t)))": "lamuda = np.zeros(len(t))",
        "sum_y = sum_y + ym[i, :] * sinm[i, :]\n\n                # compute the derivative of the functions": (
            "intery = ym[i, :] * sinm[i, :]\n"
            "                sum_y = sum_y + intery\n\n"
            "                # compute the derivative of the functions"
        ),
        "sum_y = sum_y + ym[i, :] * sinm[i, :]\n                ssetiter[i, :, iter + 1]": (
            "sum_y = sum_y - intery + ym[i, :] * sinm[i, :]\n"
            "                ssetiter[i, :, iter + 1]"
        ),
    }
    for old, new in replacements.items():
        if old not in source:
            raise RuntimeError("PySDKit VNCMD no longer matches the expected iteration")
        source = source.replace(old, new)
    defined: dict[str, object] = {}
    exec(
        "def fit_transform" + source[source.find("(") :], vncmd_module.__dict__, defined
    )
    vncmd_module.VNCMD.fit_transform = defined["fit_transform"]
    vncmd_module._modulation_patch = True


def vncmd_modes(signal: np.ndarray, time: np.ndarray) -> np.ndarray:
    prepare_vncmd()
    frequencies = np.vstack(
        [
            np.full(time.size, 10.0),
            np.full(time.size, 30.0),
            50.0 + 40.0 * np.asarray(time, dtype=np.float64),
        ]
    )
    model = pysdkit.VNCMD(
        fs=SAMPLING_RATE,
        alpha=3e-4,
        beta=1e-9,
        var=0.0,
        max_iter=300,
        tol=1e-6,
    )
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        _frequencies, modes, _amplitudes = model.fit_transform(
            np.asarray(signal, dtype=np.float64).ravel(),
            eIF=frequencies,
        )
    return np.asarray(modes, dtype=np.float64)


names = ("AMSDNN", "EMD", "VMD", "VNCMD")
recovered = {
    "AMSDNN": collect_components(amsdnn_modes(mixture), references),
    "EMD": collect_components(emd_modes(mixture), references),
    "VMD": collect_components(vmd_modes(mixture), references),
    "VNCMD": collect_components(vncmd_modes(mixture, time), references),
}
decomposition_figure = plot_decomposition(
    time,
    references,
    recovered,
    names,
    SAMPLING_RATE,
    FMAX,
    TICKS,
    window=True,
)

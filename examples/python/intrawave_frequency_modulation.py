r"""
Intrawave frequency modulation
==============================

The mixture is Example 3 of variational mode decomposition, on :math:`[0, 1)` at 1024 Hz:


.. math::

   f(t) = \frac{1}{1.2 + \cos(2\pi t)} + \frac{\cos(32\pi t + 0.2\cos(64\pi t))}{1.5 + \sin(2\pi t)}.


The first term is a low-frequency pulse train. The second is one amplitude-modulated intrawave-FM component: a carrier near 16 Hz and a phase-modulation sideband near 48 Hz. There is no added noise.
"""

# %%
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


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
from amsdnn.utils.examples import vmd_signal_3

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

LENGTH = 1024
SAMPLING_RATE = float(LENGTH)
FMAX = 60.0
NFFT = 8192
LOW_COLOR = "#2166ac"
INTRAWAVE_COLOR = "#1b7837"
TRUTH_COLOR = "#bdbdbd"
time, mixture, truth, _noise = vmd_signal_3(LENGTH)
pipeline = AMSDNNPipeline.from_pretrained("FlowVortex/AMSDNN")

# %%
# The mixture
# -----------
#
# The upper row is the waveform. The lower row is the modulus of a zero-padded real FFT, on a logarithmic scale, out to 60 Hz.


# %%
def modulus_spectrum(wave: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(wave, dtype=np.float64).ravel()
    modulus = np.abs(np.fft.rfft(values, n=NFFT))
    frequency = np.fft.rfftfreq(NFFT, d=1.0 / SAMPLING_RATE)
    return frequency, modulus


def style_axis(axis) -> None:
    axis.tick_params(direction="in", width=0.6, length=3)
    for spine in axis.spines.values():
        spine.set_linewidth(0.6)


frequency, mixture_modulus = modulus_spectrum(mixture)
signal_figure, signal_axes = plt.subplots(2, 1, figsize=(7.2, 4.8))
signal_axes[0].plot(time, mixture, color="#222222", linewidth=0.9)
signal_axes[0].set_xlim(0.0, 1.0)
signal_axes[0].set_xlabel("Time (s)")
signal_axes[0].set_ylabel(r"$f(t)$")
style_axis(signal_axes[0])
shown = frequency <= FMAX
signal_axes[1].plot(
    frequency[shown], mixture_modulus[shown], color="#222222", linewidth=0.95
)
signal_axes[1].set_yscale("log")
signal_axes[1].set_xlim(0.0, FMAX)
signal_axes[1].set_xticks((0.0, 16.0, 32.0, 48.0))
signal_axes[1].set_xlabel("Frequency (Hz)")
signal_axes[1].set_ylabel(r"$|X(f)|$")
style_axis(signal_axes[1])
signal_figure.tight_layout()

# %%
# Two components
# --------------
#
# AMSDNN, EMD, and VMD each return two components. VMD uses :math:`K = 2`. EMD keeps its one extracted IMF and the residue. AMSDNN can put the 16 Hz carrier and the 48 Hz sideband in different slots; slots that belong to the same closed-form component are added, so the column still has two traces.
#
# In the time rows the gray dashed line is that closed-form component. The bottom row is the spectrum of the two estimates.

# %%
import pysdkit


def align(estimate: np.ndarray, reference: np.ndarray) -> np.ndarray:
    wave = np.asarray(estimate, dtype=np.float64).ravel()
    if float(np.dot(wave, reference)) < 0.0:
        return -wave
    return wave


def pair_with_truth(modes: np.ndarray, references: np.ndarray) -> np.ndarray:
    rows = [np.asarray(mode, dtype=np.float64).ravel() for mode in modes]
    pairs = []
    for mode_index, mode in enumerate(rows):
        for ref_index, reference in enumerate(references):
            if np.ptp(mode) <= 1e-8:
                score = 0.0
            else:
                score = abs(float(np.corrcoef(mode, reference)[0, 1]))
            pairs.append((score, mode_index, ref_index))
    pairs.sort(reverse=True)
    used = set()
    chosen = {}
    for score, mode_index, ref_index in pairs:
        if score <= 0.0 or mode_index in used or ref_index in chosen:
            continue
        used.add(mode_index)
        chosen[ref_index] = align(rows[mode_index], references[ref_index])
    blank = np.zeros(references.shape[1], dtype=np.float64)
    return np.stack([chosen.get(index, blank) for index in range(references.shape[0])])


def emd_modes(signal: np.ndarray) -> np.ndarray:
    model = pysdkit.EMD(max_imfs=2)
    model.fit_transform(np.asarray(signal, dtype=np.float64).ravel())
    imf = np.asarray(model.imfs, dtype=np.float64)
    residue = np.asarray(model.residue, dtype=np.float64).ravel()
    if imf.ndim == 1:
        imf = imf.reshape(1, -1)
    return np.vstack([imf, residue.reshape(1, -1)])


def vmd_modes(signal: np.ndarray) -> np.ndarray:
    modes = pysdkit.VMD(
        alpha=2000,
        K=2,
        tau=0.1,
        init="uniform",
        DC=False,
        max_iter=800,
        tol=1e-8,
    ).fit_transform(np.asarray(signal, dtype=np.float64).ravel())
    return np.asarray(modes, dtype=np.float64)


def amsdnn_modes(signal: np.ndarray) -> np.ndarray:
    output = pipeline.fit_transform(
        np.asarray(signal, dtype=np.float64).reshape(1, -1),
        sampling_rate=SAMPLING_RATE,
        empty_mode_ratio=None,
    )
    modes = np.moveaxis(np.asarray(output.imfs)[0], -1, 0)[:-1]
    span = np.ptp(modes, axis=1)
    keep = span > 0.01 * float(np.max(span))
    return modes[keep]


recovered = {
    "AMSDNN": pair_with_truth(amsdnn_modes(mixture), truth),
    "EMD": pair_with_truth(emd_modes(mixture), truth),
    "VMD": pair_with_truth(vmd_modes(mixture), truth),
}
names = ("AMSDNN", "EMD", "VMD")
colors = (LOW_COLOR, INTRAWAVE_COLOR)
labels = (r"$u_1$", r"$u_2$")

decomposition = plt.figure(figsize=(10.6, 6.4))
grid = decomposition.add_gridspec(
    3, 3, height_ratios=(1.0, 1.0, 1.15), hspace=0.28, wspace=0.16
)
time_axes = [None, None]
for column, name in enumerate(names):
    share_x = None
    for row in range(2):
        axis = decomposition.add_subplot(
            grid[row, column], sharex=share_x, sharey=time_axes[row]
        )
        if share_x is None:
            share_x = axis
        if time_axes[row] is None:
            time_axes[row] = axis
        axis.plot(
            time,
            truth[row],
            color=TRUTH_COLOR,
            linewidth=1.15,
            linestyle=(0, (3, 1.4)),
            zorder=1,
        )
        axis.plot(
            time, recovered[name][row], color=colors[row], linewidth=1.0, zorder=2
        )
        axis.set_xlim(0.0, 1.0)
        style_axis(axis)
        if column == 0:
            axis.set_ylabel(labels[row])
        else:
            axis.tick_params(labelleft=False)
        if row == 0:
            axis.set_title(name)
            axis.tick_params(labelbottom=False)
        else:
            axis.set_xlabel("Time (s)")
    spectrum = decomposition.add_subplot(grid[2, column])
    for row in range(2):
        component_frequency, component_modulus = modulus_spectrum(recovered[name][row])
        keep = component_frequency <= FMAX
        spectrum.plot(
            component_frequency[keep],
            component_modulus[keep],
            color=colors[row],
            linewidth=1.05,
            label=labels[row] if column == 0 else None,
        )
    spectrum.set_yscale("log")
    spectrum.set_xlim(0.0, FMAX)
    spectrum.set_xticks((0.0, 16.0, 32.0, 48.0))
    spectrum.set_xlabel("Frequency (Hz)")
    style_axis(spectrum)
    if column == 0:
        spectrum.set_ylabel(r"$|X(f)|$")
        spectrum.legend(frameon=False, loc="upper right")
    else:
        spectrum.tick_params(labelleft=False)
for row in range(2):
    waves = [truth[row], *(recovered[name][row] for name in names)]
    low = min(float(np.min(wave)) for wave in waves)
    high = max(float(np.max(wave)) for wave in waves)
    pad = 0.08 * max(high - low, 1e-6)
    time_axes[row].set_ylim(low - pad, high + pad)

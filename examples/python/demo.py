r"""
Demo
====

``AMSDNNPipeline`` is the inference entry point. This notebook loads ``FlowVortex/AMSDNN``, then decomposes two records from the signal-decomposition figures: a noisy univariate mixture, and a noisy two-channel mixture that shares one tone. Each half draws the mixture before the recovered modes.

``from_pretrained`` reads a Hugging Face model id or a checkpoint directory and returns the model in evaluation mode. ``fit_transform`` is the call that decomposes a waveform. It accepts one record, a batch of equal-length records, a list of records, or a pandas object whose columns are channels.

The shape rules are:

- A vector ``[T]`` is not a signal. One channel is ``[1, T]``.
- One multivariate record is ``[C, T]``. Its channels share a single mask.
- A batch of equal-length records is ``[N, C, T]``. One ``DecompositionOutputs`` comes back, with ``N`` as the leading axis.
- A list may mix those layouts and lengths. The return value is one object per entry.
- A ``DataFrame`` uses columns as channels and rows as time.

``imfs`` always ends with the seven mode slots. Slots 0 through 5 are signal modes, with higher-frequency content first. Slot 6 is the noise estimate. ``signal`` is the waveform that was scored, cropped back to the original length. The seven slots sum to that waveform. ``trend`` is set only when ``detrend`` is requested; it stays ``None`` here.

A series shorter than about 256 samples cannot be mirrored up to 512 and is rejected. A length that is already at least 512 and divisible by 16 is scored without mirroring, so the scored length ``N`` equals ``T`` and the one-sided spectrum has ``F = N // 2 + 1`` bins. These records have 768 samples, which is on that grid.
"""

# %%
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


def repository_root() -> Path:
    # A notebook has no reliable __file__. Walk upward from the working
    # directory and from the script path until the package source appears.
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

# from_pretrained is the only constructor a caller normally needs. The
# argument is a Hugging Face model id or a local checkpoint directory.
# The model is placed in evaluation mode before it is returned.
MODEL_ID = "FlowVortex/AMSDNN"
pipeline = AMSDNNPipeline.from_pretrained(MODEL_ID)

# 768 samples over one second. The length is at least 512 and divisible
# by 16, so fit_transform scores the record in place: N = T and the
# one-sided spectrum has F = N // 2 + 1 bins.
LENGTH = 768
SAMPLING_RATE = float(LENGTH)
FMAX = 200.0
TICKS = (0.0, 2.0, 16.0, 128.0, 200.0)
COLORS = ("#2166ac", "#1b7837", "#c51b7d")
TRUTH_COLOR = "#bdbdbd"
NOISE_COLOR = "#4a4a4a"


def style_axis(axis) -> None:
    axis.tick_params(direction="in", width=0.6, length=3)
    for spine in axis.spines.values():
        spine.set_linewidth(0.6)


def modulus_spectrum(wave: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One-sided modulus of the unpadded real FFT."""

    values = np.asarray(wave, dtype=np.float64).ravel()
    modulus = np.abs(np.fft.rfft(values))
    frequency = np.fft.rfftfreq(values.size, d=1.0 / SAMPLING_RATE)
    return frequency, modulus


def draw_modulus(axis, wave: np.ndarray, **kwargs) -> None:
    frequency, modulus = modulus_spectrum(wave)
    shown = frequency <= FMAX
    peak = float(np.max(modulus[shown])) if np.any(shown) else 1.0
    floor = max(peak * 1e-4, 1e-8)
    axis.plot(frequency[shown], np.maximum(modulus[shown], floor), **kwargs)
    axis.set_yscale("log")
    axis.set_xlim(0.0, FMAX)
    axis.set_xticks(TICKS)


def match_modes(slots: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Put each true component on the occupied slot closest to it.

    The pipeline does not know these frequencies. Matching is only for the
    figure, so the low tone is drawn first. A slot whose range is below 1%
    of the largest slot is left unused.
    """

    slot_list = [np.asarray(slot, dtype=np.float64) for slot in slots]
    span = np.array([np.ptp(slot) for slot in slot_list])
    limit = 0.01 * float(np.max(span)) if span.size else 0.0
    pairs = []
    for slot_index, slot in enumerate(slot_list):
        if span[slot_index] <= limit:
            continue
        for ref_index, reference in enumerate(truth):
            scale = max(float(np.linalg.norm(reference)), 1e-12)
            positive = float(np.linalg.norm(reference - slot))
            negative = float(np.linalg.norm(reference + slot))
            pairs.append(
                (
                    min(positive, negative) / scale,
                    slot_index,
                    ref_index,
                    negative < positive,
                )
            )
    pairs.sort()
    used = set()
    chosen = {}
    for error, slot_index, ref_index, flip in pairs:
        if error >= 0.9 or slot_index in used or ref_index in chosen:
            continue
        used.add(slot_index)
        wave = slot_list[slot_index]
        chosen[ref_index] = -wave if flip else wave
    return np.stack(
        [chosen.get(index, np.zeros_like(truth[index])) for index in range(len(truth))]
    )


# %%
# Univariate mixture
# ------------------
#
# The mixture is three cosines plus white noise of standard deviation 0.1, on :math:`[0, 1)` at 768 Hz:
#
#
# .. math::
#
#    f(t) = \cos(4\pi t) + \cos(32\pi t) + \cos(256\pi t) + \eta.
#
#
# The tones are 2 Hz, 16 Hz, and 128 Hz. The upper row is the noisy waveform. The lower row is the modulus of its real FFT.

# %%
# Three unit cosines, then white noise with standard deviation 0.1.
# cos(4 π t), cos(32 π t), and cos(256 π t) are the 2 Hz, 16 Hz, and 128 Hz tones.
time = np.arange(LENGTH, dtype=np.float64) / SAMPLING_RATE
references = np.stack(
    [
        np.cos(4.0 * np.pi * time),
        np.cos(32.0 * np.pi * time),
        np.cos(256.0 * np.pi * time),
    ]
)
noise = 0.1 * np.random.default_rng(423).standard_normal(LENGTH)
mixture = references.sum(axis=0) + noise

signal_figure, signal_axes = plt.subplots(2, 1, figsize=(7.2, 4.8))
signal_axes[0].plot(time, mixture, color="#222222", linewidth=0.8)
signal_axes[0].set_xlim(0.0, 1.0)
signal_axes[0].set_xlabel("Time (s)")
signal_axes[0].set_ylabel(r"$f(t)$")
style_axis(signal_axes[0])
draw_modulus(signal_axes[1], mixture, color="#222222", linewidth=0.9)
signal_axes[1].set_xlabel("Frequency (Hz)")
signal_axes[1].set_ylabel(r"$|X(f)|$")
style_axis(signal_axes[1])
signal_figure.tight_layout()

# %%
# One channel
# -----------
#
# Pass the mixture as shape ``[1, T]``. ``sampling_rate`` is stored with the result and does not move the frequency bins, because the gains are indexed by bin rather than by hertz. ``empty_mode_ratio=None`` keeps every signal slot. The default ``0.01`` folds a signal slot whose range is below one hundredth of the input range into the noise slot.
#
# After the call, ``imfs`` has shape ``[1, T, 7]``, ``spectrum`` has shape ``[1, F]``, and ``mask_probs`` has shape ``[7, F]``. ``num_effective_modes`` counts signal slots that were not judged empty. It does not count the noise slot.

# %%
# Shape [1, T] is one univariate record. A vector of shape [T] is rejected.
# sampling_rate is recorded for the caller; it does not retune the bins.
# empty_mode_ratio=None leaves weak signal slots in place. The default,
# 0.01, would add any signal slot smaller than 1% of the input range into
# the noise slot and then zero that signal slot.
result = pipeline.fit_transform(
    mixture[None, :],
    sampling_rate=SAMPLING_RATE,
    empty_mode_ratio=None,
)

# NumPy in, NumPy out. imfs is [1, T, 7]: six signal slots, then the noise
# slot. signal is the scored waveform at the original length, not a sum the
# caller has to form. spectrum and mask_probs stay on the scored grid.
# For this length that grid is the original one, so spectrum is [1, F]
# and the shared mask is [7, F].
imfs = np.asarray(result.imfs)
print(f"signal {tuple(result.signal.shape)}")
print(f"imfs {tuple(imfs.shape)}")
print(f"spectrum {tuple(result.spectrum.shape)}")
print(f"mask_probs {tuple(result.mask_probs.shape)}")
print(f"num_effective_modes {result.num_effective_modes}")
print(f"trend is {result.trend}")
print(
    f"max |sum(imfs) - signal| = {np.max(np.abs(imfs.sum(axis=-1) - result.signal)):.3e}"
)

signal_slots = np.moveaxis(imfs[0, :, :6], -1, 0)
noise_slot = imfs[0, :, 6]
recovered = match_modes(signal_slots, references)

labels = (r"$u_1$", r"$u_2$", r"$u_3$", r"noise")
waves = [recovered[0], recovered[1], recovered[2], noise_slot]
guides = [references[0], references[1], references[2], noise]
colors = (*COLORS, NOISE_COLOR)
decomposition_figure, axes = plt.subplots(5, 1, figsize=(7.2, 8.4), sharex=False)
for index, (wave, guide, label, color) in enumerate(zip(waves, guides, labels, colors)):
    axes[index].plot(
        time,
        guide,
        color=TRUTH_COLOR,
        linewidth=1.15,
        linestyle=(0, (3, 1.4)),
        zorder=1,
    )
    axes[index].plot(time, wave, color=color, linewidth=0.9, zorder=2)
    axes[index].set_xlim(0.0, 1.0)
    axes[index].set_ylabel(label)
    style_axis(axes[index])
    if index < 3:
        axes[index].tick_params(labelbottom=False)
    else:
        axes[index].set_xlabel("Time (s)")
draw_modulus(axes[4], recovered[0], color=COLORS[0], linewidth=1.0, label=labels[0])
draw_modulus(axes[4], recovered[1], color=COLORS[1], linewidth=1.0, label=labels[1])
draw_modulus(axes[4], recovered[2], color=COLORS[2], linewidth=1.0, label=labels[2])
draw_modulus(axes[4], noise_slot, color=NOISE_COLOR, linewidth=0.9, label=labels[3])
axes[4].set_xlabel("Frequency (Hz)")
axes[4].set_ylabel(r"$|X(f)|$")
axes[4].legend(frameon=False, loc="upper right", fontsize=8)
style_axis(axes[4])
decomposition_figure.tight_layout()

# %%
# Multivariate mixture
# --------------------
#
# The second record has two channels and the same three tones. Channel 1 carries 2 Hz and 128 Hz. Channel 2 carries 16 Hz and 128 Hz. The noise on each channel again has standard deviation 0.1. Each column below is one channel: the waveform, then its spectrum.

# %%
# Rows of the presence matrix are the 2 Hz, 16 Hz, and 128 Hz tones.
# Columns are the two channels. The 128 Hz tone is the only shared one.
presence = np.array(
    [
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ]
)
tones = np.stack(
    [np.cos(2.0 * np.pi * frequency * time) for frequency in (2.0, 16.0, 128.0)]
)
multi_references = presence[:, :, None] * tones[:, None, :]
multi_noise = 0.1 * np.random.default_rng(42).standard_normal((2, LENGTH))
multi_mixture = multi_references.sum(axis=0) + multi_noise

multi_signal_figure, multi_axes = plt.subplots(2, 2, figsize=(9.2, 4.8), sharex="row")
for channel in range(2):
    multi_axes[0, channel].plot(
        time, multi_mixture[channel], color="#222222", linewidth=0.8
    )
    multi_axes[0, channel].set_xlim(0.0, 1.0)
    multi_axes[0, channel].set_title(f"Channel {channel + 1}")
    style_axis(multi_axes[0, channel])
    draw_modulus(
        multi_axes[1, channel], multi_mixture[channel], color="#222222", linewidth=0.9
    )
    multi_axes[1, channel].set_xlabel("Frequency (Hz)")
    style_axis(multi_axes[1, channel])
multi_axes[0, 0].set_ylabel(r"$f(t)$")
multi_axes[1, 0].set_ylabel(r"$|X(f)|$")
multi_signal_figure.tight_layout()

# %%
# One shared mask
# ---------------
#
# Pass this record as shape ``[2, T]``. That is one multivariate signal, not a batch of two univariate signals. A batch would be ``[N, C, T]`` and would return one mask per record. Here ``imfs`` has shape ``[2, T, 7]``, while ``mask_probs`` stays ``[7, F]``: both channels are multiplied by the same seven gains.
#
# The time rows are the mixture, the three signal components from low frequency to high, and the noise slot. A gray dashed line is the closed-form wave, including the noise that was added. A component that does not belong on a channel stays near zero there. The spectrum uses the channel that carries each component, and the louder noise-slot channel.

# %%
# Shape [C, T] is one multivariate record, not a batch of C series.
# Both channels are scored together and receive the same seven gains.
# mask_probs is therefore [7, F], not one mask per channel.
multi_result = pipeline.fit_transform(
    multi_mixture,
    sampling_rate=SAMPLING_RATE,
    empty_mode_ratio=None,
)
multi_imfs = np.asarray(multi_result.imfs)
print(f"signal {tuple(multi_result.signal.shape)}")
print(f"imfs {tuple(multi_imfs.shape)}")
print(f"spectrum {tuple(multi_result.spectrum.shape)}")
print(f"mask_probs {tuple(multi_result.mask_probs.shape)}")
print(f"num_effective_modes {multi_result.num_effective_modes}")
print(
    "max |sum(imfs) - signal| = "
    f"{np.max(np.abs(multi_imfs.sum(axis=-1) - multi_result.signal)):.3e}"
)

# Signal slots become [6, C, T]. The noise slot stays [C, T].
multi_slots = np.moveaxis(multi_imfs[:, :, :6], -1, 0)
multi_noise_slot = multi_imfs[:, :, 6]
multi_recovered = match_modes(multi_slots, multi_references)

multi_figure = plt.figure(figsize=(9.2, 8.6))
grid = multi_figure.add_gridspec(
    6, 2, height_ratios=(1, 1, 1, 1, 1, 1.15), hspace=0.28, wspace=0.16
)
row_names = (r"$f(t)$", r"$u_1$", r"$u_2$", r"$u_3$", r"noise")
row_colors = ("#222222", *COLORS, NOISE_COLOR)
row_waves = (multi_mixture, *multi_recovered, multi_noise_slot)
row_guides = (None, *multi_references, multi_noise)
for row, (name, color, wave, guide) in enumerate(
    zip(row_names, row_colors, row_waves, row_guides)
):
    share = None
    for channel in range(2):
        axis = multi_figure.add_subplot(grid[row, channel], sharey=share)
        if share is None:
            share = axis
        if guide is not None:
            axis.plot(
                time,
                guide[channel],
                color=TRUTH_COLOR,
                linewidth=1.1,
                linestyle=(0, (3, 1.4)),
                zorder=1,
            )
        axis.plot(time, wave[channel], color=color, linewidth=0.85, zorder=2)
        axis.set_xlim(0.0, 1.0)
        style_axis(axis)
        if row == 0:
            axis.set_title(f"Channel {channel + 1}")
        if channel == 0:
            axis.set_ylabel(name)
        else:
            axis.tick_params(labelleft=False)
        if row == 4:
            axis.set_xlabel("Time (s)")
        else:
            axis.tick_params(labelbottom=False)
spectrum = multi_figure.add_subplot(grid[5, :])
# Each mode is drawn from the channel that actually carries it. The noise
# curve is the louder of the two noise-slot channels. The mask itself is
# not repeated per channel.
for index, color in enumerate(COLORS):
    carrier = int(np.argmax(np.sum(multi_recovered[index] ** 2, axis=1)))
    draw_modulus(
        spectrum,
        multi_recovered[index, carrier],
        color=color,
        linewidth=1.05,
        label=rf"$u_{index + 1}$",
    )
louder = int(np.argmax(np.sum(multi_noise_slot**2, axis=1)))
draw_modulus(
    spectrum, multi_noise_slot[louder], color=NOISE_COLOR, linewidth=0.9, label="noise"
)
for tone in (2.0, 16.0, 128.0):
    spectrum.axvline(tone, color="0.45", linewidth=0.6, linestyle=(0, (2, 1.4)))
spectrum.set_xlabel("Frequency (Hz)")
spectrum.set_ylabel(r"$|X(f)|$")
spectrum.legend(frameon=False, loc="upper right", fontsize=8)
style_axis(spectrum)

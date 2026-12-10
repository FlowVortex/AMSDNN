"""Shared nonnegative masks on the probability simplex.

The mask is the same for every channel. It minimizes the summed squared error

``sum_c sum_j |m[j] X[c, f] - V[c, j, f]|^2``

subject to ``m[j] >= 0`` and ``sum_j m[j] = 1``. That projection is not a
Wiener filter and it does not promise to recover overlapping components.
"""

from __future__ import annotations

import numpy as np


def project_simplex(scores: np.ndarray) -> np.ndarray:
    """Project rows of real scores onto the probability simplex.

    Arguments
    ----------
    scores
        Shape ``[J]`` or ``[F, J]``. Values are not clipped before projection.

    Returns
    -------
        Nonnegative weights of the same shape. Each row sums to 1.
    """

    values = np.asarray(scores, dtype=np.float64)
    single = values.ndim == 1
    if single:
        values = values.reshape(1, -1)
    if values.ndim != 2:
        raise ValueError("scores must have shape [J] or [F, J]")
    rows, count = values.shape
    if count == 0:
        return values.reshape(-1) if single else values.copy()
    order = np.argsort(-values, axis=1)
    descending = np.take_along_axis(values, order, axis=1)
    cumulative = np.cumsum(descending, axis=1)
    index = np.arange(1, count + 1, dtype=np.float64)
    positive = descending - (cumulative - 1.0) / index > 0.0
    has = positive.any(axis=1)
    last = count - 1 - np.argmax(positive[:, ::-1], axis=1)
    rho = np.where(has, last, 0)
    tau = (cumulative[np.arange(rows), rho] - 1.0) / (rho.astype(np.float64) + 1.0)
    projected = np.maximum(values - tau[:, None], 0.0)
    if not bool(has.all()):
        missing = ~has
        projected[missing] = 0.0
        chosen = np.argmax(values[missing], axis=1)
        projected[np.flatnonzero(missing), chosen] = 1.0
    if single:
        return projected[0]
    return projected


def shared_oracle_masks(
    mixture: np.ndarray,
    components: np.ndarray,
    *,
    energy_rtol: float,
    energy_atol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute one shared mask for every frequency bin.

    The inputs are the waveforms that will be stored. Callers cast them to
    float32 before calling, and this function promotes those values to
    float64 for the FFT. Intermediate spectra are not returned.

    Arguments
    ----------
    mixture
        Stored mixture, shape ``[C, N]``.
    components
        Stored components, shape ``[C, J, N]``. The last component is noise.
    energy_rtol
        Relative energy tolerance.
    energy_atol
        Absolute energy tolerance.

    Returns
    -------
        ``masks`` of shape ``[F, J]`` in float32, and ``mask_valid`` of shape
        ``[F]``. Invalid bins are a placeholder: the noise column is 1 and the
        other columns are 0.
    """

    signal = np.asarray(mixture, dtype=np.float64)
    parts = np.asarray(components, dtype=np.float64)
    if signal.ndim != 2 or parts.ndim != 3:
        raise ValueError("mixture must be [C, N] and components must be [C, J, N]")
    if signal.shape[0] != parts.shape[0] or signal.shape[1] != parts.shape[2]:
        raise ValueError("mixture and components do not share channels and time")
    spectrum_x = np.fft.rfft(signal, axis=-1, norm="ortho")
    spectrum_v = np.fft.rfft(parts, axis=-1, norm="ortho")
    energy = np.sum(np.abs(spectrum_x) ** 2, axis=0)
    product = spectrum_v * np.conj(spectrum_x)[:, None, :]
    numerator = np.sum(np.real(product), axis=0).T
    threshold = max(float(energy_atol), float(energy_rtol) * float(np.mean(energy)))
    valid = energy > threshold
    denominator = np.where(valid, energy, 1.0)
    scores = numerator / denominator[:, None]
    masks = project_simplex(scores)
    masks = np.where(valid[:, None], masks, 0.0)
    if masks.shape[1] == 0:
        raise ValueError("oracle mask needs at least one component")
    masks[~valid, :] = 0.0
    masks[~valid, -1] = 1.0
    return masks.astype(np.float32), valid.astype(bool)

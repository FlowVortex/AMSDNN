"""Channel presence for one multivariate record.

The activity matrix is built so that every channel contains at least one real
component and every global component appears on at least one channel. A sharing
pattern that cannot satisfy both constraints raises ``RetrySample`` instead of
drawing forever.
"""

from __future__ import annotations

import numpy as np

from amsdnn.generator.errors import RetrySample


def activity_matrix(
    num_channels: int,
    num_modes: int,
    kinds: list[str],
    partial_probabilities: list[float],
    rng: np.random.RandomState,
) -> np.ndarray:
    """Return a boolean matrix of shape ``[C, K]``.

    ``kinds`` has one entry per mode: ``shared``, ``partial``, or ``private``.
    """

    channels = int(num_channels)
    modes = int(num_modes)
    present = np.zeros((channels, modes), dtype=bool)
    if modes == 0:
        return present
    if len(kinds) != modes:
        raise RetrySample("presence kinds do not match the mode count")
    private = [index for index, kind in enumerate(kinds) if kind == "private"]
    if len(private) > channels:
        raise RetrySample(
            f"private modes ({len(private)}) exceed channels ({channels})"
        )
    if private:
        chosen = rng.choice(channels, size=len(private), replace=False)
        for mode, channel in zip(private, np.asarray(chosen).reshape(-1)):
            present[int(channel), int(mode)] = True
    flexible = [index for index, kind in enumerate(kinds) if kind != "private"]
    uncovered = [channel for channel in range(channels) if not present[channel].any()]
    if uncovered and not flexible:
        raise RetrySample(
            "private modes cannot cover every channel; "
            f"C={channels}, K={modes}, private={len(private)}"
        )
    for offset, channel in enumerate(uncovered):
        present[channel, flexible[offset % len(flexible)]] = True
    for mode in flexible:
        if not present[:, mode].any():
            present[int(rng.randint(0, channels)), mode] = True
    for mode, kind in enumerate(kinds):
        if kind == "shared":
            present[:, mode] = True
        elif kind == "partial":
            probability = float(partial_probabilities[mode])
            for channel in range(channels):
                if float(rng.rand()) < probability:
                    present[channel, mode] = True
            if not present[:, mode].any():
                present[int(rng.randint(0, channels)), mode] = True
    if modes > 0 and (
        not bool(present.any(axis=1).all()) or not bool(present.any(axis=0).all())
    ):
        raise RetrySample("presence matrix lost channel or mode coverage")
    return present

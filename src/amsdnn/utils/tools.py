"""FFT helpers, length alignment, and the training clock."""

from __future__ import annotations

import time
from typing import Optional, Union

import numpy as np
from numpy import fft as numpy_fft
import torch
from torch import fft as torch_fft


def seed_worker(worker_id: int) -> None:
    """
    Seed function for DataLoader workers to ensure reproducibility.
    The seed is derived from the initial seed of the main process.

    Arguments
    ----------
    worker_id
        The worker ID provided by DataLoader.

    Returns
    -------
        None
    """
    import random

    import numpy as np
    import torch

    seed = torch.initial_seed() % 2**32 + worker_id
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters_text(count: int) -> str:
    """
    Format a parameter count with a K, M, or B suffix.

    Arguments
    ----------
    count
        Number of trainable parameters.

    Returns
    -------
        The count as a short decimal. Values under 1,000 stay integers.
        Larger values use one unit step of 1,000, such as ``4.93M``.
    """
    value = float(count)
    for unit in ("", "K", "M", "B", "T"):
        if abs(value) < 1000.0 or unit == "T":
            if unit == "":
                return str(int(value))
            return f"{value:.2f}{unit}"
        value /= 1000.0
    return f"{value:.2f}T"


def release_cufft_plans() -> None:
    """Drop cached cuFFT plans on the current GPU.

    Each training step uses a new length and a new channel-row count, and
    cuFFT keeps a plan for every combination. Those plans hold workspace
    until a later allocation fails with ``CUFFT_INTERNAL_ERROR``.
    """

    if not torch.cuda.is_available():
        return
    cache = torch.backends.cuda.cufft_plan_cache
    cache.max_size = 4
    cache.clear()


def fft(signal: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
    """
    Compute the two-sided discrete Fourier transform along time.

    The last axis is time. A series of shape ``[N]`` and a multivariate
    series of shape ``[C, N]`` are both accepted, and any extra leading
    dimensions stay in place. Each channel is transformed on its own.
    Bin 0 is the zero frequency. For a real series the upper half of the
    spectrum holds the negative frequencies and is the conjugate of the
    lower half.

    Normalization is the library default, ``backward``, so ``ifft(fft(x))``
    reproduces ``x``. This is not the orthogonal normalization used inside
    ``masdnn.generator.spectral``. A real series that only needs the nonnegative
    bins should use ``rfft``. The bins stay in FFT order; ``fftshift`` moves
    the zero frequency to the center. The sampling rate does not enter the
    coefficients. Bin spacing in hertz is the sampling rate divided by ``N``.

    Arguments
    ----------
    signal
        Time-domain series of shape ``[N]`` or ``[C, N]``. Real and complex
        values are both valid.

    Returns
    -------
        Complex spectrum with the same shape as ``signal``. A NumPy input
        returns a NumPy array, and a tensor returns a tensor.

    Raises
    ------
    ValueError
        ``signal`` is neither a NumPy array nor a PyTorch tensor.
    """
    if isinstance(signal, np.ndarray):
        return numpy_fft.fft(signal, axis=-1)
    elif isinstance(signal, torch.Tensor):
        return torch_fft.fft(signal, axis=-1)
    else:
        raise ValueError(f"Unsupported signal type: {type(signal)}")


def ifft(spectrum: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
    """
    Invert a two-sided spectrum back to the time domain.

    This is the inverse of ``fft``. The last axis is frequency, and the
    result has the same length on that axis. The library default
    normalization divides by that length, which cancels the scaling inside
    ``fft``. A one-sided spectrum from ``rfft`` is not a valid input; use
    ``irfft`` for that spectrum.

    Arguments
    ----------
    spectrum
        Complex spectrum produced by ``fft``, of shape ``[N]`` or ``[C, N]``.

    Returns
    -------
        Time-domain series with the same shape as ``spectrum``. The values
        are complex. They are real, up to a numerical imaginary part, when
        the spectrum came from a real series.

    Raises
    ------
    ValueError
        ``spectrum`` is neither a NumPy array nor a PyTorch tensor.
    """
    if isinstance(spectrum, np.ndarray):
        return numpy_fft.ifft(spectrum, axis=-1)
    elif isinstance(spectrum, torch.Tensor):
        return torch_fft.ifft(spectrum, axis=-1)
    else:
        raise ValueError(f"Unsupported spectrum type: {type(spectrum)}")


def rfft(signal: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
    """
    Compute the one-sided discrete Fourier transform of a real series.

    Only the nonnegative frequencies are stored. A time axis of length ``N``
    becomes ``N // 2 + 1`` bins. Bin 0 is the zero frequency. When ``N`` is
    even, the last bin is the Nyquist frequency and has no separate negative
    partner. When ``N`` is odd, there is no Nyquist bin. The omitted negative
    frequencies are the conjugates of bins ``1`` through the last interior bin.

    The last axis is time, so shapes ``[N]`` and ``[C, N]`` both work.
    Normalization is ``backward``. ``irfft`` restores the series when it is
    given the original length. A complex series has no conjugate symmetry;
    use ``fft`` for that input.

    Arguments
    ----------
    signal
        Real time-domain series of shape ``[N]`` or ``[C, N]``.

    Returns
    -------
        Complex one-sided spectrum of shape ``[F]`` or ``[C, F]``, with
        ``F = N // 2 + 1``. The return type follows the input type.

    Raises
    ------
    ValueError
        ``signal`` is complex, or it is neither a NumPy array nor a tensor.
    """
    if isinstance(signal, np.ndarray):
        if np.iscomplexobj(signal):
            raise ValueError("rfft expects a real signal; use fft for complex values")
        return numpy_fft.rfft(signal, axis=-1)
    elif isinstance(signal, torch.Tensor):
        if torch.is_complex(signal):
            raise ValueError("rfft expects a real signal; use fft for complex values")
        return torch_fft.rfft(signal, axis=-1)
    else:
        raise ValueError(f"Unsupported signal type: {type(signal)}")


def irfft(
    spectrum: Union[np.ndarray, torch.Tensor],
    n: Optional[int] = None,
) -> Union[np.ndarray, torch.Tensor]:
    """
    Invert a one-sided spectrum back to a real series.

    This is the inverse of ``rfft``. The last axis is the nonnegative
    frequency axis. The original time length cannot be read from the
    spectrum alone: ``F`` bins come from either ``N = 2F - 2`` or
    ``N = 2F - 1``. The default assumes the even length ``2F - 2``. Pass
    ``n`` when the original series had an odd length, or when the forward
    transform was zero-padded to a different length.

    Arguments
    ----------
    spectrum
        One-sided complex spectrum from ``rfft``, of shape ``[F]`` or ``[C, F]``.
    n
        Length of the time axis to restore. ``None`` uses ``2F - 2``.

    Returns
    -------
        Real series of shape ``[n]`` or ``[C, n]``. The return type follows
        the input type.

    Raises
    ------
    ValueError
        ``spectrum`` is neither a NumPy array nor a PyTorch tensor.
    """
    if isinstance(spectrum, np.ndarray):
        return numpy_fft.irfft(spectrum, n=n, axis=-1)
    elif isinstance(spectrum, torch.Tensor):
        return torch_fft.irfft(spectrum, n=n, axis=-1)
    else:
        raise ValueError(f"Unsupported spectrum type: {type(spectrum)}")


def interpolate_missing(
    signal: np.ndarray,
    method: str = "linear",
    order: int = 3,
) -> np.ndarray:
    """
    Fill non-finite samples along the last axis.

    Arguments
    ----------
    signal
        Array whose last axis is time. Any leading shape is kept.
    method
        ``linear`` draws a straight line between finite samples.
        ``lagrange`` uses a local polynomial of degree ``order``.
    order
        Polynomial degree for ``lagrange``. Ignored by ``linear``.

    Returns
    -------
        A float64 copy with the same shape. Finite samples are unchanged.

    Raises
    ------
    ValueError
        ``method`` is unknown, or a row has no finite sample.
    """
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim == 0 or values.shape[-1] == 0:
        raise ValueError("signal needs a non-empty time axis")
    filled = np.empty_like(values)
    for index in np.ndindex(values.shape[:-1]):
        filled[index] = _fill_row(values[index], method, order)
    return filled


def _fill_row(row: np.ndarray, method: str, order: int) -> np.ndarray:
    finite = np.isfinite(row)
    if bool(finite.all()):
        return row.copy()
    if not bool(finite.any()):
        raise ValueError("a channel has no finite samples to interpolate")
    positions = np.arange(row.shape[0])
    known = positions[finite]
    observed = row[finite]
    if method == "linear":
        return np.interp(positions, known, observed)
    if method != "lagrange":
        raise ValueError(f"unknown interpolation method {method!r}")
    filled = row.copy()
    degree = max(int(order), 0)
    for position in positions[~finite]:
        nearest = np.argsort(np.abs(known - position))[: degree + 1]
        filled[position] = _lagrange(float(position), known[nearest], observed[nearest])
    return filled


def _lagrange(position: float, nodes: np.ndarray, values: np.ndarray) -> float:
    total = 0.0
    for index, (node, value) in enumerate(zip(nodes, values)):
        term = float(value)
        for other, other_node in enumerate(nodes):
            if other != index:
                term *= (position - float(other_node)) / (
                    float(node) - float(other_node)
                )
        total += term
    return total


def mirror_extend(signal: np.ndarray, left: int, right: int) -> np.ndarray:
    """
    Mirror the ends of the last axis.

    ``left`` copies a reversed prefix to the front and ``right`` copies a
    reversed suffix to the end. Mirroring both ends by ``sym`` matches the
    usual half-signal extension: ``[1, 2, 3, 4, 5]`` with ``sym=2`` becomes
    ``[2, 1, 1, 2, 3, 4, 5, 5, 4]``.

    Arguments
    ----------
    signal
        Array whose last axis is time.
    left
        Number of samples prepended. Zero leaves that side unchanged.
    right
        Number of samples appended. Zero leaves that side unchanged.

    Returns
    -------
        A copy extended on the last axis. The original samples stay in the middle.

    Raises
    ------
    ValueError
        A side asks for more samples than the signal has, or a count is negative.
    """
    values = np.asarray(signal)
    left = int(left)
    right = int(right)
    if left < 0 or right < 0:
        raise ValueError("mirror widths must be non-negative")
    length = int(values.shape[-1])
    if left > length or right > length:
        raise ValueError(
            f"cannot mirror {left} and {right} samples from a length of {length}"
        )
    parts = []
    if left:
        parts.append(np.flip(values[..., :left], axis=-1))
    parts.append(values)
    if right:
        parts.append(np.flip(values[..., -right:], axis=-1))
    return np.concatenate(parts, axis=-1)


def align_signal_length(
    signal: np.ndarray,
    context_length: int,
    minimum: int = 512,
    multiple: int = 16,
) -> tuple[np.ndarray, int, int]:
    """
    Mirror a waveform onto the length grid used at inference.

    A series shorter than ``minimum`` is mirrored once on both ends by half
    its length. The result has to reach ``minimum``; a second mirror is not
    applied. The length is then mirrored up to a multiple of ``multiple``,
    with the extra samples split across the two ends and any odd sample placed
    on the right. ``1020`` with a multiple of 16 gains 2 samples on each side.

    Arguments
    ----------
    signal
        Array whose last axis is time.
    context_length
        Longest length the model accepts, including the mirrored samples.
    minimum
        Shortest length after the half-signal mirror. The default is 512.
    multiple
        Divisor of the length that enters the model. The default is 16.

    Returns
    -------
        The extended array, the number of samples added on the left, and the
        number added on the right. Cropping ``[left:left + original]`` restores
        the input.

    Raises
    ------
    ValueError
        The series is already longer than ``context_length``, the half-signal
        mirror still falls short of ``minimum``, or the 16-sample alignment
        would pass ``context_length``.
    """
    values = np.asarray(signal)
    length = int(values.shape[-1])
    limit = int(context_length)
    if length > limit:
        raise ValueError(f"signal length {length} exceeds context_length {limit}")
    left = 0
    right = 0
    current = values
    if length < int(minimum):
        sym = length // 2
        if sym < 1 or length + 2 * sym < int(minimum):
            raise ValueError(
                f"signal length {length} is too short to mirror to {int(minimum)}"
            )
        current = mirror_extend(current, sym, sym)
        left += sym
        right += sym
    extra = (int(multiple) - int(current.shape[-1]) % int(multiple)) % int(multiple)
    add_left = extra // 2
    add_right = extra - add_left
    if extra:
        current = mirror_extend(current, add_left, add_right)
        left += add_left
        right += add_right
    if int(current.shape[-1]) > limit:
        raise ValueError(
            f"aligned length {int(current.shape[-1])} exceeds context_length {limit}"
        )
    return current, left, right


def fftshift(
    spectrum: Union[np.ndarray, torch.Tensor],
) -> Union[np.ndarray, torch.Tensor]:
    """
    Move the zero-frequency bin to the center of the last axis.

    ``fft`` stores the zero frequency at index 0 and packs the negative
    frequencies at the end. This swaps the two halves so the spectrum reads
    from negative frequencies, through zero, to positive frequencies.
    Only the last axis moves, so a shape ``[C, N]`` does not reorder channels.
    An even length puts the Nyquist bin at the left edge of the positive
    half. An odd length puts zero at index ``N // 2``. ``ifftshift`` undoes
    this reorder. The two swaps are different when ``N`` is odd, so applying
    ``fftshift`` twice does not restore an odd-length spectrum.

    Arguments
    ----------
    spectrum
        Spectrum of shape ``[N]`` or ``[C, N]``, in ordinary FFT order.

    Returns
    -------
        Spectrum of the same shape, with the zero frequency centered on the
        last axis. The return type follows the input type.

    Raises
    ------
    ValueError
        ``spectrum`` is neither a NumPy array nor a PyTorch tensor.
    """
    if isinstance(spectrum, np.ndarray):
        return numpy_fft.fftshift(spectrum, axes=-1)
    elif isinstance(spectrum, torch.Tensor):
        return torch_fft.fftshift(spectrum, axis=-1)
    else:
        raise ValueError(f"Unsupported spectrum type: {type(spectrum)}")


def ifftshift(
    spectrum: Union[np.ndarray, torch.Tensor],
) -> Union[np.ndarray, torch.Tensor]:
    """
    Move a centered spectrum back to ordinary FFT order.

    This is the inverse of ``fftshift`` on the last axis. Zero frequency
    returns to index 0, and the negative frequencies return to the upper
    half. Channels in a shape ``[C, N]`` stay in their original order.
    Use this before ``ifft`` when the spectrum was centered for display.

    Arguments
    ----------
    spectrum
        Spectrum of shape ``[N]`` or ``[C, N]`` whose last axis has already
        been centered by ``fftshift``.

    Returns
    -------
        Spectrum of the same shape in ordinary FFT order. The return type
        follows the input type.

    Raises
    ------
    ValueError
        ``spectrum`` is neither a NumPy array nor a PyTorch tensor.
    """
    if isinstance(spectrum, np.ndarray):
        return numpy_fft.ifftshift(spectrum, axes=-1)
    elif isinstance(spectrum, torch.Tensor):
        return torch_fft.ifftshift(spectrum, axis=-1)
    else:
        raise ValueError(f"Unsupported spectrum type: {type(spectrum)}")


class RemainingTrainingTime:
    """
    Time one train-and-evaluate round and estimate the time still left.

    Start the clock before the training steps of a round. Stop it after that
    round's evaluation. The estimate scales the measured round by the number
    of training steps that have not run yet.
    """

    def __init__(self) -> None:
        self._start: float | None = None
        self.elapsed: float = 0.0

    def start(self) -> None:
        """Mark the beginning of a train-and-evaluate round."""
        self._start = time.perf_counter()

    def stop(self) -> float:
        """
        Mark the end of the round and store its duration.

        Returns
        -------
            Elapsed seconds since ``start``.

        Raises
        ------
        RuntimeError
            ``start`` was not called.
        """
        if self._start is None:
            raise RuntimeError("start the training clock before stopping it")
        self.elapsed = time.perf_counter() - self._start
        self._start = None
        return self.elapsed

    def remaining_seconds(self, steps_done: int, steps_left: int) -> float:
        """
        Estimate the seconds required for the steps that remain.

        Arguments
        ----------
        steps_done
            Training steps included in the measured round.
        steps_left
            Training steps that have not run yet.

        Returns
        -------
            The measured round scaled by ``steps_left / steps_done``.
        """
        if int(steps_done) <= 0:
            return 0.0
        return self.elapsed * float(steps_left) / float(steps_done)

    @staticmethod
    def format_duration(seconds: float) -> str:
        """
        Format a duration as days, hours, minutes, and seconds.

        Arguments
        ----------
        seconds
            A non-negative duration.

        Returns
        -------
            A short string such as ``2d 04h 15m 09s``.
        """
        total = max(0, int(round(float(seconds))))
        days, rest = divmod(total, 24 * 60 * 60)
        hours, rest = divmod(rest, 60 * 60)
        minutes, secs = divmod(rest, 60)
        parts = []
        if days:
            parts.append(f"{days}d")
        if days or hours:
            parts.append(f"{hours:02d}h")
        parts.append(f"{minutes:02d}m")
        parts.append(f"{secs:02d}s")
        return " ".join(parts)

    def report(self, steps_done: int, steps_left: int) -> str:
        """
        Describe the measured round and the estimated time that remains.

        Arguments
        ----------
        steps_done
            Training steps included in the measured round.
        steps_left
            Training steps that have not run yet.

        Returns
        -------
            One line suitable for ``accelerator.print``.
        """
        remaining = self.remaining_seconds(steps_done, steps_left)
        return (
            f"Round {int(steps_done)} steps in {self.format_duration(self.elapsed)}, "
            f"remaining {int(steps_left)} steps, "
            f"about {self.format_duration(remaining)}"
        )

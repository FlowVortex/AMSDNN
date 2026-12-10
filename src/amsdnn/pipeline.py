from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import torch
from accelerate import Accelerator
from accelerate.utils import gather_object

from .modeling import AMSDNNModel
from .outputs import DecompositionOutputs
from .utils import (
    align_signal_length,
    interpolate_missing,
    reconstruct_components,
    release_cufft_plans,
)
from .utils.remove_trend import emd_trend, moving_average_trend


class AMSDNNPipeline(object):
    """
    Load a pretrained shared-mask model and decompose waveforms.

    ``from_pretrained`` reads a local checkpoint or a Hugging Face model id.
    ``prepare_inputs`` fills gaps and mirrors each record onto the inference
    length grid. ``fit_transform`` predicts one Wiener gain per frequency bin,
    applies that shared gain to every channel, and inverse-transforms the
    seven mode slots.
    """

    def __init__(self, model: AMSDNNModel) -> None:
        """
        Keep a model and the accelerator used for later calls.

        Arguments
        ----------
        model
            A shared-mask model. ``fit_transform`` moves it when an accelerator
            is created.

        Returns
        -------
            None
        """
        self.model = model
        self.config = model.config
        self.accelerator: Accelerator | None = None
        self.prepared: torch.nn.Module | None = None
        self.precision: str | None = None

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path: str, **kwargs: Any
    ) -> "AMSDNNPipeline":
        """
        Load weights from a directory or the Hugging Face Hub.

        Arguments
        ----------
        pretrained_model_name_or_path
            A checkpoint directory, such as ``checkpoints/.../step-45000``,
            or a Hub id such as ``user/amsdnn``.
        kwargs
            Forwarded to ``AMSDNNModel.from_pretrained``.

        Returns
        -------
            A pipeline whose model is in evaluation mode.
        """
        model = AMSDNNModel.from_pretrained(pretrained_model_name_or_path, **kwargs)
        model.eval()
        return cls(model)

    def prepare_inputs(
        self,
        signal: Any,
        *,
        sampling_rate: float = 1.0,
        interpolation: str = "linear",
        batch_size: int = 128,
        rank: int = 0,
        world_size: int = 1,
        detrend: str | None = None,
        detrend_window: int | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Check, fill, and mirror waveforms into model batches.

        A single array or tensor is one call. ``[channels, time]`` is one
        multivariate record, including ``[1, time]``. ``[samples, channels, time]``
        stacks several records of equal length. A list may mix those shapes and
        lengths; each list entry becomes one returned object. A ``DataFrame``
        is one record whose columns are channels and whose rows are time.

        Records that share a scored length are packed until ``batch_size``
        channel rows are used. A record is never split across batches. Only
        this rank's records are placed in the returned batches. The layout
        still lists every record, so the gathered modes can be reassembled.

        Arguments
        ----------
        signal
            Array, tensor, frame, or a list of arrays and tensors.
        sampling_rate
            Stored with the layout. The gains depend on bin index, not on this
            rate, so it does not move the decomposition.
        interpolation
            ``linear`` or ``lagrange``, applied to non-finite samples.
        batch_size
            Maximum number of channel rows in one forward pass.
        rank
            Process index. Only records with ``index % world_size == rank``
            are batched on this process.
        world_size
            Number of processes.

        Returns
        -------
            Batches for this rank, and a layout that maps every record back
            to the call. Each batch holds ``spectral_features`` of shape
            ``[rows, 3, F_pad]``, the complex ``mixture_spectrum``,
            ``group_ids``, the patch mask, and the record ids.

        Raises
        ------
        ValueError
            The shape, length, channel count, rank, or batch size is outside
            what the model accepts.
        """
        if int(batch_size) < 1:
            raise ValueError("batch_size must be positive")
        if int(world_size) < 1:
            raise ValueError("world_size must be positive")
        if int(rank) < 0 or int(rank) >= int(world_size):
            raise ValueError("rank is outside the process group")
        container, pieces = _parse_input(signal)
        limit = int(self.config.context_length)
        channels_cap = int(self.config.max_channels)
        grouped: dict[int, list[dict[str, Any]]] = {}
        records: list[dict[str, Any]] = []
        for piece in pieces:
            array = interpolate_missing(piece["values"], interpolation)
            source, trend = _detrend_piece(
                values=array,
                method=detrend,
                window=detrend_window,
                allowed=container == "single"
                and piece["kind"] != "frame"
                and bool(piece["single_record"]),
            )
            extended, left, right = align_signal_length(source, limit)
            if int(extended.shape[-2]) > channels_cap:
                raise ValueError(
                    f"a record has {int(extended.shape[-2])} channels, "
                    f"above max_channels {channels_cap}"
                )
            length = int(extended.shape[-1])
            for record_index in range(extended.shape[0]):
                uid = f"{piece['slot']}-{record_index}"
                record = {
                    "uid": uid,
                    "slot": piece["slot"],
                    "kind": piece["kind"],
                    "signal": np.array(
                        array[record_index], dtype=np.float64, copy=True
                    ),
                    "trend": (
                        None
                        if trend is None
                        else np.array(trend[record_index], dtype=np.float64, copy=True)
                    ),
                    "wave": np.array(
                        extended[record_index], dtype=np.float64, copy=True
                    ),
                    "left": int(left),
                    "right": int(right),
                    "frame": piece["frame"],
                }
                records.append(record)
                if (len(records) - 1) % int(world_size) == int(rank):
                    grouped.setdefault(length, []).append(record)
        batches = [
            _inference_batch(chunk, int(self.config.input_patch_size))
            for length in sorted(grouped)
            for chunk in _pack_records(grouped[length], int(batch_size))
        ]
        layout = {
            "container": container,
            "records": records,
            "sampling_rate": float(sampling_rate),
        }
        return batches, layout

    def fit_transform(
        self,
        signal: Any,
        *,
        sampling_rate: float = 1.0,
        interpolation: str = "linear",
        batch_size: int = 128,
        mixed_precision: str = "no",
        num_processes: int | None = None,
        detrend: str | None = None,
        detrend_window: int | None = None,
        empty_mode_ratio: float | None = 0.01,
    ) -> DecompositionOutputs | list[DecompositionOutputs]:
        """
        Decompose waveforms into seven modes.

        The model predicts one shared gain for every frequency bin. The seven
        gains on a bin sum to one. Each gain multiplies every channel of the
        mixture spectrum, and each slot is inverse-transformed on its own.
        ``imfs[..., 6]`` is the noise slot. Slots ``0`` through ``5`` are the
        signal modes in the training order: higher-frequency oscillatory modes
        come first, and a trend, when the record has one, occupies the later
        signal slot. Empty signal slots stay near zero. ``K`` below is
        ``config.num_output_modes`` (7).

        A NumPy input returns NumPy arrays. A torch input returns tensors. A
        list returns one object per entry.

        Time is mirrored before scoring. A length below 512 is mirrored once
        by half its length and must then reach 512, so about 256 is the
        shortest usable series. The scored length is then filled out to a
        multiple of 16, split across the two ends, with a leftover sample on
        the right. ``signal`` and ``imfs`` are cropped back to the original
        length ``T``. ``spectrum``, ``mask_logits``, and ``mask_probs`` stay
        on the scored length ``N``, with ``F = N // 2 + 1``. A length that is
        already at least 512 and divisible by 16 has ``N = T``. ``N`` cannot
        exceed ``context_length``.

        A rank-1 vector ``[T]`` is not a signal. One channel is ``[1, T]``.
        The mask is shared, so a multivariate record has one mask, not one
        mask per channel.

        1. One univariate record, ``[1, T]``, NumPy or torch.

           Input ``np.zeros((1, 512))`` is already on the grid, so ``N = 512``
           and ``F = 257``.

           - ``signal`` ``[1, 512]``
           - ``imfs`` ``[1, 512, 7]``
           - ``spectrum`` ``[1, 257]``
           - ``mask_logits`` and ``mask_probs`` ``[7, 257]``
           - ``dataframe`` ``None``

           ``np.zeros((1, 1020))`` is mirrored to ``N = 1024``. The cropped
           fields stay at 1020 and the frequency fields use ``F = 513``.
           ``np.zeros((1, 200))`` cannot reach 512 and raises. ``(1, 2561)``
           is longer than the default context and raises.

        2. One multivariate record, ``[C, T]``. The channels belong to one
           signal and share one mask.

           Input ``np.zeros((8, 1024))`` has ``N = 1024`` and ``F = 513``.

           - ``signal`` ``[8, 1024]``
           - ``imfs`` ``[8, 1024, 7]``
           - ``spectrum`` ``[8, 513]``
           - ``mask_logits`` and ``mask_probs`` ``[7, 513]``

        3. A batch of equal-length records, ``[N, 1, T]`` or ``[N, C, T]``.
           One returned object. The leading axis is the record axis.

           Input ``np.zeros((4, 1, 512))``:

           - ``signal`` ``[4, 1, 512]``
           - ``imfs`` ``[4, 1, 512, 7]``
           - ``spectrum`` ``[4, 1, 257]``
           - ``mask_probs`` ``[4, 7, 257]``

           Input ``np.zeros((2, 3, 2048))`` has ``F = 1025``:

           - ``signal`` ``[2, 3, 2048]``
           - ``imfs`` ``[2, 3, 2048, 7]``
           - ``spectrum`` ``[2, 3, 1025]``
           - ``mask_probs`` ``[2, 7, 1025]``

        4. A list or tuple of the arrays above, possibly with different
           lengths. The return value is a list of the same length. Entries
           are grouped by the scored length only internally.

        5. One ``DataFrame`` or ``Series``. Columns are channels and rows are
           time. The returned arrays use channels first. ``dataframe`` is the
           object that was passed in.

           A frame of shape ``(512, 2)``:

           - ``signal`` ``[2, 512]``
           - ``imfs`` ``[2, 512, 7]``
           - ``spectrum`` ``[2, 257]``
           - ``mask_probs`` ``[7, 257]``

        Non-finite samples are filled along time before the length rules.
        ``interpolation="linear"`` is the default. ``interpolation="lagrange"``
        uses a local cubic.

        Arguments
        ----------
        signal
            One of the five layouts above.
        sampling_rate
            Stored on the prepared layout. It does not move the gains.
        interpolation
            ``linear`` or ``lagrange``.
        batch_size
            Maximum number of channel rows in one forward pass. A multivariate
            record is never split. The default is 128.
        mixed_precision
            ``no``, ``fp16``, or ``bf16``.
        num_processes
            Expected Accelerate process count. ``None`` uses the running
            group. A count above 1 in a single process asks for
            ``accelerate launch --num_processes N``.
        detrend
            ``None`` leaves the waveform unchanged. ``moving_average`` removes
            a wide moving-average trend from every accepted layout.
            ``emd`` removes the EMD or MEMD residue from one record of shape
            ``[1, T]`` or ``[C, T]`` and rejects a batch, a list, or a frame.
        detrend_window
            Odd kernel width for ``moving_average``. ``None`` uses about one
            eighth of the length.
        empty_mode_ratio
            A signal slot whose peak-to-peak range stays below this fraction
            of the input range on every channel is treated as empty. Its
            samples are added to the noise slot and the slot is set to zero.
            ``0.01`` means one hundredth of the input range. ``None`` leaves
            every slot unchanged. The stored masks are the model's own gains.

        Returns
        -------
            One ``DecompositionOutputs`` for an array, tensor, or frame.
            A list input returns one object per entry, in the same order.

        Raises
        ------
        ValueError
            The rank is not 2 or 3, a record is empty, a channel is entirely
            missing, the mirrored length cannot reach 512, the scored length
            exceeds ``context_length``, a record has more channels than
            ``max_channels``, or ``mixed_precision`` is not supported.
        RuntimeError
            ``num_processes`` does not match the running Accelerate group.
        """
        accelerator, module = self.runtime(mixed_precision, num_processes)
        batches, layout = self.prepare_inputs(
            signal,
            sampling_rate=sampling_rate,
            interpolation=interpolation,
            batch_size=batch_size,
            rank=int(accelerator.process_index),
            world_size=int(accelerator.num_processes),
            detrend=detrend,
            detrend_window=detrend_window,
        )
        local: list[dict[str, Any]] = []
        module.eval()
        release_cufft_plans()
        for batch in batches:
            local.extend(self._decompose_batch(module, accelerator, batch))
        merged = _merge_parts(gather_object(local))
        return _pack_outputs(
            layout,
            merged,
            int(self.config.num_output_modes),
            empty_mode_ratio=_check_empty_mode_ratio(empty_mode_ratio),
        )

    def remove_trend(
        self,
        signal: Any,
        method: str = "moving_average",
        window: int | None = None,
    ) -> tuple[Any, Any]:
        """
        Split a waveform into a periodic part and a trend.

        ``moving_average`` follows the last axis of an array, a tensor, a
        frame, or each entry of a list. ``emd`` accepts one record of shape
        ``[1, T]`` or ``[C, T]``. A univariate record uses EMD. Three to
        sixteen channels use MEMD. Any other channel count uses one EMD call
        per channel.

        Arguments
        ----------
        signal
            The same layouts accepted by ``fit_transform``, subject to the
            method limits above.
        method
            ``moving_average`` or ``emd``.
        window
            Odd kernel width for the moving average.

        Returns
        -------
            The periodic part and the trend. Arrays and tensors keep their
            input type. A list returns two lists.
        """

        name = str(method)
        if isinstance(signal, (list, tuple)):
            if name == "emd":
                raise ValueError(
                    "emd detrending accepts one record of shape [1, T] or [C, T]"
                )
            periodic = []
            trend = []
            for item in signal:
                left, right = self.remove_trend(item, method=name, window=window)
                periodic.append(left)
                trend.append(right)
            if isinstance(signal, tuple):
                return tuple(periodic), tuple(trend)
            return periodic, trend
        if isinstance(signal, (pd.DataFrame, pd.Series)):
            if name == "emd":
                raise ValueError(
                    "emd detrending accepts one record of shape [1, T] or [C, T]"
                )
            return moving_average_trend(_frame_values(signal), window=window)
        if isinstance(signal, torch.Tensor):
            values = signal.detach().to(device="cpu", dtype=torch.float64).numpy()
            kind = "torch"
        elif isinstance(signal, np.ndarray):
            values = np.array(signal, dtype=np.float64, copy=True)
            kind = "numpy"
        else:
            raise ValueError(
                "expected an array, a tensor, a DataFrame, or a list of those"
            )
        if name == "emd" and values.ndim == 3:
            raise ValueError(
                "emd detrending accepts one record of shape [1, T] or [C, T]"
            )
        if name == "moving_average":
            periodic, trend = moving_average_trend(values, window=window)
        elif name == "emd":
            periodic, trend = emd_trend(values)
        else:
            raise ValueError("method must be 'moving_average' or 'emd'")
        return _cast(periodic, kind), _cast(trend, kind)

    def runtime(
        self, mixed_precision: str, num_processes: int | None
    ) -> tuple[Accelerator, torch.nn.Module]:
        precision = str(mixed_precision)
        if precision not in {"no", "fp16", "bf16"}:
            raise ValueError("mixed_precision must be 'no', 'fp16', or 'bf16'")
        if self.accelerator is None or self.precision != precision:
            self.accelerator = Accelerator(mixed_precision=precision)
            self.prepared = self.accelerator.prepare(self.model)
            self.precision = precision
        assert self.accelerator is not None and self.prepared is not None
        running = int(self.accelerator.num_processes)
        if num_processes is not None and int(num_processes) != running:
            if running == 1 and int(num_processes) > 1:
                raise RuntimeError(
                    "This process is not in a distributed group. Start it with "
                    f"`accelerate launch --num_processes {int(num_processes)}`."
                )
            raise RuntimeError(
                f"num_processes={int(num_processes)} does not match the running "
                f"group size {running}"
            )
        return self.accelerator, self.prepared

    def _decompose_batch(
        self,
        module: torch.nn.Module,
        accelerator: Accelerator,
        batch: dict[str, Any],
    ) -> list[dict[str, Any]]:
        device = accelerator.device
        spectrum = batch["spectral_features"].to(device=device, dtype=torch.float32)
        valid = batch["frequency_valid_mask"].to(device=device).unsqueeze(1)
        spectrum = spectrum.masked_fill(~valid, torch.nan)
        group_ids = batch["group_ids"].to(device=device, dtype=torch.long)
        attention = batch["patch_valid_mask"].to(device=device, dtype=spectrum.dtype)
        mixture = batch["mixture_spectrum"].to(device=device)
        lengths = batch["lengths"].to(device=device, dtype=torch.long)
        with torch.no_grad():
            with accelerator.autocast():
                output = module(spectrum, group_ids, attention)
            _filtered, waveforms = reconstruct_components(
                output.mask_probs,
                mixture,
                lengths,
                int(batch["scored_length"]),
            )
        probs = output.mask_probs.float().detach().cpu().numpy()
        logits = output.mask_logits.float().detach().cpu().numpy()
        waves = waveforms.detach().float().cpu().numpy()
        bounds = batch["group_ptr"]
        length = int(batch["scored_length"])
        bins = length // 2 + 1
        found: list[dict[str, Any]] = []
        for group, uid in enumerate(batch["record_uids"]):
            start, stop = int(bounds[group]), int(bounds[group + 1])
            extended = np.asarray(batch["waves"][group], dtype=np.float64)
            modes = np.transpose(waves[start:stop, :, :length], (0, 2, 1))
            found.append(
                {
                    "uid": str(uid),
                    "imfs": modes,
                    "spectrum": np.fft.rfft(extended, axis=-1, norm="ortho"),
                    "mask_logits": np.asarray(
                        logits[start, :, :bins], dtype=np.float64
                    ),
                    "mask_probs": np.asarray(probs[start, :, :bins], dtype=np.float64),
                }
            )
        return found


def _pack_records(
    records: list[dict[str, Any]], batch_size: int
) -> list[list[dict[str, Any]]]:
    """Keep whole records together until the channel-row budget is spent."""

    packed: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    used = 0
    for record in records:
        channels = int(record["wave"].shape[0])
        if current and used + channels > int(batch_size):
            packed.append(current)
            current = [record]
            used = channels
        else:
            current.append(record)
            used += channels
    if current:
        packed.append(current)
    return packed


def _inference_batch(records: list[dict[str, Any]], patch_size: int) -> dict[str, Any]:
    """Build the three-channel spectrum the shared-mask model consumes."""

    if int(patch_size) < 1:
        raise ValueError("patch_size must be positive")
    length = int(records[0]["wave"].shape[-1])
    bins = length // 2 + 1
    f_pad = int(math.ceil(bins / int(patch_size)) * int(patch_size))
    features = []
    spectra = []
    row_lengths = []
    groups = []
    frequency = []
    waves = []
    ptr = [0]
    for group_id, record in enumerate(records):
        wave = torch.tensor(record["wave"], dtype=torch.float32)
        channels = int(wave.shape[0])
        if int(wave.shape[-1]) != length:
            raise ValueError("a batch must contain one scored length")
        spectrum = torch.fft.rfft(wave, n=length, dim=-1, norm="ortho")
        spectrum = spectrum.to(dtype=torch.complex64)
        padded_spectrum = torch.zeros(channels, f_pad, dtype=torch.complex64)
        padded_spectrum[:, :bins] = spectrum
        feature = torch.stack(
            (torch.asinh(spectrum.abs()), spectrum.real, spectrum.imag), dim=1
        )
        padded_feature = torch.full(
            (channels, 3, f_pad), float("nan"), dtype=torch.float32
        )
        padded_feature[:, :, :bins] = feature
        features.append(padded_feature)
        spectra.append(padded_spectrum)
        row_lengths.append(torch.full((channels,), length, dtype=torch.long))
        groups.append(torch.full((channels,), group_id, dtype=torch.long))
        valid = torch.zeros(channels, f_pad, dtype=torch.bool)
        valid[:, :bins] = True
        frequency.append(valid)
        waves.append(np.asarray(record["wave"], dtype=np.float64))
        ptr.append(ptr[-1] + channels)
    frequency_mask = torch.cat(frequency, dim=0)
    tokens = f_pad // int(patch_size)
    patch_valid = frequency_mask.view(-1, tokens, int(patch_size)).any(dim=-1)
    return {
        "spectral_features": torch.cat(features, dim=0),
        "frequency_valid_mask": frequency_mask,
        "patch_valid_mask": patch_valid.to(dtype=torch.float32),
        "mixture_spectrum": torch.cat(spectra, dim=0),
        "lengths": torch.cat(row_lengths, dim=0),
        "group_ids": torch.cat(groups, dim=0),
        "group_ptr": ptr,
        "record_uids": [str(record["uid"]) for record in records],
        "waves": waves,
        "scored_length": length,
    }


def _parse_input(signal: Any) -> tuple[str, list[dict[str, Any]]]:
    if isinstance(signal, (list, tuple)):
        if len(signal) == 0:
            raise ValueError("the signal list is empty")
        pieces = []
        for slot, item in enumerate(signal):
            if isinstance(item, (pd.DataFrame, pd.Series)):
                raise ValueError("list entries must be arrays or tensors")
            values, kind = _array_from(item)
            pieces.append(_piece(values, kind, slot, None))
        return "list", pieces
    if isinstance(signal, (pd.DataFrame, pd.Series)):
        values = _frame_values(signal)
        return "single", [_piece(values, "frame", 0, signal)]
    values, kind = _array_from(signal)
    return "single", [_piece(values, kind, 0, None)]


def _piece(values: np.ndarray, kind: str, slot: int, frame: Any) -> dict[str, Any]:
    single_record = values.ndim == 2
    if values.ndim == 2:
        batch = values[None, ...]
    elif values.ndim == 3:
        batch = values
    else:
        raise ValueError(
            "expected [channels, time] or [samples, channels, time], "
            f"got {tuple(values.shape)}"
        )
    if batch.shape[-2] < 1 or batch.shape[-1] < 1:
        raise ValueError(f"a record is empty: {tuple(values.shape)}")
    return {
        "values": batch,
        "kind": kind,
        "slot": slot,
        "frame": frame,
        "single_record": single_record,
    }


def _array_from(value: Any) -> tuple[np.ndarray, str]:
    if isinstance(value, torch.Tensor):
        if value.ndim not in {2, 3} or torch.is_complex(value):
            raise ValueError(
                "a tensor must be real and have shape [channels, time] "
                f"or [samples, channels, time], got {tuple(value.shape)}"
            )
        array = value.detach().to(device="cpu", dtype=torch.float64).numpy()
        return np.array(array, dtype=np.float64, copy=True), "torch"
    if isinstance(value, np.ndarray):
        if value.ndim not in {2, 3} or np.iscomplexobj(value):
            raise ValueError(
                "an array must be real and have shape [channels, time] "
                f"or [samples, channels, time], got {tuple(value.shape)}"
            )
        return np.array(value, dtype=np.float64, copy=True), "numpy"
    raise ValueError("expected an array, a tensor, a DataFrame, or a list of those")


def _frame_values(frame: pd.DataFrame | pd.Series) -> np.ndarray:
    if isinstance(frame, pd.Series):
        return np.asarray(frame.to_numpy(), dtype=np.float64).reshape(1, -1)
    numeric = frame.select_dtypes(include="number")
    if numeric.shape[1] != frame.shape[1]:
        raise ValueError("every DataFrame column must be numeric")
    if numeric.shape[0] < 1 or numeric.shape[1] < 1:
        raise ValueError("the frame needs at least one row and one column")
    return np.asarray(numeric.to_numpy(), dtype=np.float64).T


def _merge_parts(gathered: list[dict[str, Any]]) -> dict[str, dict[str, np.ndarray]]:
    merged: dict[str, dict[str, np.ndarray]] = {}
    for item in gathered:
        uid = str(item["uid"])
        merged[uid] = {key: value for key, value in item.items() if key != "uid"}
    return merged


def _pack_outputs(
    layout: dict[str, Any],
    found: dict[str, dict[str, np.ndarray]],
    num_modes: int,
    empty_mode_ratio: float | None,
) -> DecompositionOutputs | list[DecompositionOutputs]:
    slots: dict[int, list[dict[str, Any]]] = {}
    for record in layout["records"]:
        slots.setdefault(int(record["slot"]), []).append(record)
    outputs = [
        _one_output(slots[slot], found, num_modes, empty_mode_ratio)
        for slot in range(len(slots))
    ]
    if layout["container"] == "list":
        return outputs
    return outputs[0]


def _one_output(
    records: list[dict[str, Any]],
    found: dict[str, dict[str, np.ndarray]],
    num_modes: int,
    empty_mode_ratio: float | None,
) -> DecompositionOutputs:
    parts = []
    for record in records:
        item = found.get(record["uid"])
        if item is None:
            raise RuntimeError(f"missing decomposition for record {record['uid']}")
        left = int(record["left"])
        length = int(record["signal"].shape[-1])
        imfs = item["imfs"][:, left : left + length, :]
        if imfs.shape[-1] != num_modes or imfs.shape[1] != length:
            raise RuntimeError("mode count does not match the model")
        parts.append(
            {
                "signal": record["signal"],
                "imfs": imfs,
                "spectrum": item["spectrum"],
                "mask_logits": item["mask_logits"],
                "mask_probs": item["mask_probs"],
                "trend": record["trend"],
            }
        )
    kind = records[0]["kind"]
    stacked = {
        key: np.stack([part[key] for part in parts], axis=0)
        for key in parts[0]
        if key != "trend"
    }
    trends = [part["trend"] for part in parts]
    trend = None if any(item is None for item in trends) else np.stack(trends, axis=0)
    if len(parts) == 1:
        stacked = {key: value[0] for key, value in stacked.items()}
        if trend is not None:
            trend = trend[0]
    folded, counts = _fold_empty_modes(
        stacked["imfs"], stacked["signal"], empty_mode_ratio
    )
    return DecompositionOutputs(
        signal=_cast(stacked["signal"], kind),
        spectrum=_cast(stacked["spectrum"], kind),
        imfs=_cast(folded, kind),
        trend=None if trend is None else _cast(trend, kind),
        dataframe=records[0]["frame"],
        mask_logits=_cast(stacked["mask_logits"], kind),
        mask_probs=_cast(stacked["mask_probs"], kind),
        num_effective_modes=_cast_counts(counts, kind),
    )


def _check_empty_mode_ratio(value: float | None) -> float | None:
    if value is None:
        return None
    ratio = float(value)
    if not np.isfinite(ratio) or ratio < 0.0:
        raise ValueError("empty_mode_ratio must be a nonnegative finite number or None")
    return ratio


def _fold_empty_modes(
    imfs: np.ndarray,
    signal: np.ndarray,
    threshold: float | None,
) -> tuple[np.ndarray, int | np.ndarray]:
    """Move signal slots that are tiny on every channel into the noise slot.

    ``imfs`` is ``[C, T, K]`` or ``[N, C, T, K]``. A slot is empty when its
    peak-to-peak range is below ``threshold`` times the input range on every
    channel. The returned count is the number of signal slots that remain.
    """

    modes = np.array(imfs, dtype=np.float64, copy=True)
    reference = np.asarray(signal, dtype=np.float64)
    single = modes.ndim == 3
    if single:
        modes = modes[None, ...]
        reference = reference[None, ...]
    if modes.ndim != 4 or reference.ndim != 3 or modes.shape[-1] < 1:
        raise RuntimeError("cannot score empty modes on this decomposition shape")
    signal_slots = int(modes.shape[-1] - 1)
    if threshold is None:
        counts = np.full(modes.shape[0], signal_slots, dtype=np.int64)
        return (modes[0], int(counts[0])) if single else (modes, counts)
    signal_part = modes[..., :signal_slots]
    mode_span = np.max(signal_part, axis=-2) - np.min(signal_part, axis=-2)
    signal_span = np.max(reference, axis=-1) - np.min(reference, axis=-1)
    usable = signal_span > 1e-12
    ratio = np.zeros(mode_span.shape, dtype=np.float64)
    ratio[usable] = mode_span[usable] / signal_span[usable, None]
    empty = np.all(ratio < float(threshold), axis=1)
    for record, slot in zip(*np.nonzero(empty)):
        modes[record, :, :, -1] += modes[record, :, :, int(slot)]
        modes[record, :, :, int(slot)] = 0.0
    counts = np.sum(~empty, axis=1).astype(np.int64)
    if single:
        return modes[0], int(counts[0])
    return modes, counts


def _cast_counts(
    counts: int | np.ndarray, kind: str
) -> int | np.ndarray | torch.Tensor:
    if isinstance(counts, int):
        return counts
    if kind == "torch":
        return torch.from_numpy(np.ascontiguousarray(counts))
    return counts


def _detrend_piece(
    values: np.ndarray,
    method: str | None,
    window: int | None,
    *,
    allowed: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    if method is None:
        return values, None
    name = str(method)
    if name == "moving_average":
        return moving_average_trend(values, window=window)
    if name == "emd":
        if not allowed or int(values.shape[0]) != 1:
            raise ValueError(
                "emd detrending accepts one record of shape [1, T] or [C, T]"
            )
        periodic, trend = emd_trend(values[0])
        return periodic[None, ...], trend[None, ...]
    raise ValueError("detrend must be 'moving_average' or 'emd'")


def _cast(values: np.ndarray, kind: str) -> np.ndarray | torch.Tensor:
    if kind == "torch":
        return torch.from_numpy(np.ascontiguousarray(values))
    return values

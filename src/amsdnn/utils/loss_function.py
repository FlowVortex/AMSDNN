"""Time, mask, order, and noise-spectrum losses for shared Wiener gains."""

from __future__ import annotations

import contextlib
import math

import torch

from amsdnn.outputs import AMSDNNLossOutput


def compute_time_reconstruction_loss(
    predicted_components: torch.Tensor,
    component_targets: torch.Tensor,
    time_valid_mask: torch.Tensor,
    group_ids: torch.Tensor | None,
    *,
    normalization: str = "record_energy",
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Mean record-wise squared error of the seven reconstructed waveforms.

    The numerator and denominator are summed inside each record before the
    ratio. Empty mode slots and the noise slot stay in the sum. Only time
    padding is excluded.

    Arguments
    ----------
    predicted_components
        Reconstructed waveforms. Shape ``[R, 7, N]``.
    component_targets
        Stored components on the same seven slots. Shape ``[R, 7, N]``.
    time_valid_mask
        True on real time samples. Shape ``[R, N]``.
    group_ids
        Record id of each channel row. ``None`` treats every row as its own record.
    normalization
        ``record_energy`` divides by the target energy. ``none`` divides by
        ``7 * channels * length``.
    eps
        Stabilizer added to the target energy.

    Returns
    -------
        A scalar mean over records. It stays connected to ``predicted_components``.
    """

    predicted = predicted_components.float()
    targets = component_targets.float()
    if predicted.shape != targets.shape:
        raise ValueError("predicted and target components must share a shape")
    valid = time_valid_mask.to(device=predicted.device, dtype=predicted.dtype)
    if valid.shape != predicted.shape[:1] + predicted.shape[2:]:
        raise ValueError("time_valid_mask must have shape [R, N]")
    if normalization not in {"record_energy", "none"}:
        raise ValueError("normalization must be record_energy or none")
    ids, groups = _group_index(group_ids, predicted.shape[0], predicted.device)
    if groups == 0:
        return predicted.sum() * 0
    weight = valid[:, None, :]
    error = (predicted - targets).square().mul(weight).sum(dim=(1, 2))
    energy = targets.square().mul(weight).sum(dim=(1, 2))
    numerator = _group_sum(error, ids, groups)
    if normalization == "record_energy":
        denominator = _group_sum(energy, ids, groups) + float(eps)
    else:
        extent = _group_sum(valid.sum(dim=-1), ids, groups)
        denominator = (7.0 * extent).clamp_min(1.0)
    return (numerator / denominator).mean()


def compute_frequency_mask_loss(
    predicted_masks: torch.Tensor,
    mask_targets: torch.Tensor,
    mask_loss_mask: torch.Tensor,
    group_ids: torch.Tensor | None,
) -> torch.Tensor:
    """
    Mean squared error of the shared masks, counted once per record.

    Arguments
    ----------
    predicted_masks
        Predicted masks, possibly repeated across the channels of a record.
        Shape ``[R, 7, F]``.
    mask_targets
        Oracle masks on the same layout.
    mask_loss_mask
        True where a frequency bin is real and the oracle label is reliable.
        Shape ``[R, F]``.
    group_ids
        Record id of each channel row. ``None`` treats every row as its own record.

    Returns
    -------
        A scalar. A batch with no reliable bins returns zero connected to
        ``predicted_masks``.
    """

    predicted = predicted_masks.float()
    targets = mask_targets.float()
    if predicted.shape != targets.shape:
        raise ValueError("predicted and target masks must share a shape")
    reliable = mask_loss_mask.to(device=predicted.device, dtype=torch.bool)
    if reliable.shape != predicted.shape[:1] + predicted.shape[2:]:
        raise ValueError("mask_loss_mask must have shape [R, F]")
    ids, groups = _group_index(group_ids, predicted.shape[0], predicted.device)
    if groups == 0:
        return predicted.sum() * 0
    shared_prediction = _group_mean(predicted, ids, groups)
    shared_target = _group_mean(targets, ids, groups)
    shared_valid = _group_mean(reliable.to(dtype=predicted.dtype), ids, groups) > 0.5
    squared = (shared_prediction - shared_target).square().sum(dim=1)
    numerator = (squared * shared_valid.to(dtype=predicted.dtype)).sum(dim=-1)
    denominator = 7.0 * shared_valid.to(dtype=predicted.dtype).sum(dim=-1).clamp_min(
        1.0
    )
    active = shared_valid.any(dim=-1)
    if not bool(active.any()):
        return predicted.sum() * 0
    return (numerator / denominator)[active].mean()


def compute_order_loss(
    predicted_spectra: torch.Tensor,
    lengths: torch.Tensor,
    frequency_valid_mask: torch.Tensor,
    group_ids: torch.Tensor | None,
    order_pair_mask: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Penalize a later signal mode whose spectral centroid is higher.

    Only slots 0 through 5 are compared. The noise slot is ignored.
    ``order_pair_mask`` has shape ``[G, 5]`` and is not recomputed here.

    Arguments
    ----------
    predicted_spectra
        Complex filtered spectra. Shape ``[R, 7, F]``.
    lengths
        True length of each channel row. Shape ``[R]``.
    frequency_valid_mask
        True on real frequency bins. Shape ``[R, F]``. Kept for the call
        contract; the length selects the bins that enter the centroid.
    group_ids
        Record id of each channel row.
    order_pair_mask
        Which adjacent signal slots are supervised. Shape ``[G, 5]``.
    eps
        Stabilizer for a mode whose predicted energy is zero.

    Returns
    -------
        A scalar mean over records. Records with no supervised pair contribute zero.
    """

    del frequency_valid_mask
    spectra = predicted_spectra[:, :6]
    ids, groups = _group_index(group_ids, spectra.shape[0], spectra.device)
    if groups == 0:
        return spectra.real.sum() * 0
    _energy, centroid = _spectral_centroids(
        spectra, lengths.to(device=spectra.device), ids, groups, eps=eps
    )
    violation = torch.relu(centroid[:, 1:] - centroid[:, :-1]).square()
    pairs = order_pair_mask.to(device=violation.device, dtype=violation.dtype)
    if pairs.shape != violation.shape:
        raise ValueError("order_pair_mask must have shape [G, 5]")
    numerator = (pairs * violation).sum(dim=-1)
    denominator = pairs.sum(dim=-1).clamp_min(1.0)
    return (numerator / denominator).mean()


def compute_power_spectral_density_constraint(
    predicted_spectra: torch.Tensor,
    component_targets: torch.Tensor,
    time_valid_mask: torch.Tensor,
    frequency_valid_mask: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Cosine loss between the batch noise spectrum and a flat white-noise line.

    The line height is the variance of the labeled noise, pooled over every
    valid time sample in the batch. The predicted spectrum is the mean
    periodogram of the last mode slot, also over the whole batch. Padded
    frequency bins are left out. A batch whose labeled noise has no energy
    returns zero.

    Arguments
    ----------
    predicted_spectra
        Complex filtered spectra. Shape ``[R, 7, F]``. Slot ``-1`` is noise.
    component_targets
        Stored waveforms. Shape ``[R, 7, N]``.
    time_valid_mask
        True on real time samples. Shape ``[R, N]``.
    frequency_valid_mask
        True on real frequency bins. Shape ``[R, F]``.
    eps
        Minimum labeled variance. Below this the constraint is skipped.

    Returns
    -------
        ``1 - cosine_similarity`` of the two length-``F`` spectra. The value
        stays connected to ``predicted_spectra``.
    """

    spectra = predicted_spectra[:, -1]
    target = component_targets[:, -1].float()
    time_valid = time_valid_mask.to(device=target.device, dtype=target.dtype)
    if time_valid.shape != target.shape:
        raise ValueError("time_valid_mask must have shape [R, N]")
    count = time_valid.sum()
    if int(spectra.shape[0]) == 0 or float(count.detach()) < 1.0:
        return spectra.real.sum() * 0
    centered = target - (target * time_valid).sum() / count
    variance = (centered.square() * time_valid).sum() / count
    power = spectra.abs().square()
    frequency_valid = frequency_valid_mask.to(device=power.device, dtype=power.dtype)
    if frequency_valid.shape != power.shape:
        raise ValueError("frequency_valid_mask must have shape [R, F]")
    bin_count = frequency_valid.sum(dim=0)
    used = bin_count > 0
    if float(variance.detach()) <= float(eps) or not bool(used.any()):
        return power.sum() * 0
    predicted = (power * frequency_valid).sum(dim=0)[used] / bin_count[used]
    reference = torch.full_like(predicted, variance.detach())
    cosine = torch.nn.functional.cosine_similarity(
        predicted, reference, dim=0, eps=float(eps)
    )
    return 1.0 - cosine


def build_order_pair_mask(
    component_targets: torch.Tensor,
    mask_targets: torch.Tensor,
    mixture_spectrum: torch.Tensor,
    lengths: torch.Tensor,
    time_valid_mask: torch.Tensor,
    group_ids: torch.Tensor | None,
    signal_mode_present: torch.Tensor,
    *,
    eps: float = 1e-8,
    order_energy_rtol: float = 1e-8,
    order_energy_atol: float = 1e-12,
    order_frequency_tolerance: float = 1e-4,
) -> torch.Tensor:
    """
    Choose adjacent signal slots whose true and oracle centroids both fall.

    The mask depends only on the targets and the input spectrum. A reversed
    prediction does not turn a pair off.

    Arguments
    ----------
    component_targets
        Stored waveforms. Shape ``[R, 7, N]``.
    mask_targets
        Oracle masks. Shape ``[R, 7, F]``.
    mixture_spectrum
        Complex mixture spectrum. Shape ``[R, F]``.
    lengths
        True length of each channel row. Shape ``[R]``.
    time_valid_mask
        True on real time samples. Shape ``[R, N]``.
    group_ids
        Record id of each channel row.
    signal_mode_present
        Shape ``[G, 6]``. True where a signal slot exists.
    eps
        Stabilizer used while reading centroids of energetic modes.
    order_energy_rtol
        Relative energy floor, multiplied by the record's target energy.
    order_energy_atol
        Absolute energy floor.
    order_frequency_tolerance
        Minimum drop in normalized centroid between a slot and the next one.

    Returns
    -------
        A boolean tensor of shape ``[G, 5]``.
    """

    with torch.no_grad():
        targets = component_targets.float()
        ids, groups = _group_index(group_ids, targets.shape[0], targets.device)
        present = signal_mode_present.to(device=targets.device, dtype=torch.bool)
        if present.shape != (groups, 6):
            raise ValueError("signal_mode_present must have shape [G, 6]")
        valid = time_valid_mask.to(device=targets.device, dtype=targets.dtype)
        row_energy = targets.square().mul(valid[:, None, :]).sum(dim=(1, 2))
        record_energy = _group_sum(row_energy, ids, groups)
        floor = torch.maximum(
            torch.full_like(record_energy, float(order_energy_atol)),
            float(order_energy_rtol) * record_energy,
        )
        true_spectra = _spectra_from_waveforms(
            targets[:, :6],
            lengths.to(device=targets.device),
            mixture_spectrum.shape[-1],
        )
        oracle_spectra = mask_targets[:, :6].to(
            dtype=mixture_spectrum.dtype
        ) * mixture_spectrum[:, None, :].to(dtype=mixture_spectrum.dtype)
        true_energy, true_center = _spectral_centroids(
            true_spectra, lengths.to(device=targets.device), ids, groups, eps=eps
        )
        oracle_energy, oracle_center = _spectral_centroids(
            oracle_spectra, lengths.to(device=targets.device), ids, groups, eps=eps
        )
        exists = present[:, :-1] & present[:, 1:]
        energetic = (
            (true_energy[:, :-1] > floor[:, None])
            & (true_energy[:, 1:] > floor[:, None])
            & (oracle_energy[:, :-1] > floor[:, None])
            & (oracle_energy[:, 1:] > floor[:, None])
        )
        ordered = (
            true_center[:, :-1] - true_center[:, 1:] > float(order_frequency_tolerance)
        ) & (
            oracle_center[:, :-1] - oracle_center[:, 1:]
            > float(order_frequency_tolerance)
        )
        return exists & energetic & ordered


def compute_loss(
    mask_probs: torch.Tensor,
    mixture_spectrum: torch.Tensor,
    component_targets: torch.Tensor,
    mask_targets: torch.Tensor,
    lengths: torch.Tensor,
    time_valid_mask: torch.Tensor,
    frequency_valid_mask: torch.Tensor,
    mask_loss_mask: torch.Tensor,
    group_ids: torch.Tensor | None,
    signal_mode_present: torch.Tensor,
    *,
    time_loss_weight: float = 1.0,
    mask_loss_weight: float = 0.1,
    order_loss_weight: float = 0.001,
    psd_loss_weight: float = 0.05,
    time_loss_normalization: str = "record_energy",
    loss_eps: float = 1e-8,
    order_energy_rtol: float = 1e-8,
    order_energy_atol: float = 1e-12,
    order_frequency_tolerance: float = 1e-4,
) -> AMSDNNLossOutput:
    """
    Add the time, mask, order, and noise-spectrum terms.

    The filtered spectrum and its inverse transform are computed once.
    ``order_loss_weight == 0`` skips the centroid work and returns a zero
    that still depends on ``mask_probs``. ``psd_loss_weight == 0`` does the
    same for the white-noise spectrum.

    Arguments
    ----------
    mask_probs
        Shared masks after the softmax. Shape ``[R, 7, F]``.
    mixture_spectrum
        Complex mixture spectrum at the original scale. Shape ``[R, F]``.
    component_targets
        Stored waveforms. Shape ``[R, 7, N]``.
    mask_targets
        Oracle masks. Shape ``[R, 7, F]``.
    lengths
        True length of each channel row. Shape ``[R]``.
    time_valid_mask
        True on real time samples. Shape ``[R, N]``.
    frequency_valid_mask
        True on real frequency bins. Shape ``[R, F]``.
    mask_loss_mask
        Reliable oracle bins. Shape ``[R, F]``.
    group_ids
        Record id of each channel row.
    signal_mode_present
        Existing signal slots. Shape ``[G, 6]``.
    time_loss_weight
        Nonnegative multiplier on the time term.
    mask_loss_weight
        Nonnegative multiplier on the mask term.
    order_loss_weight
        Nonnegative multiplier on the order term.
    psd_loss_weight
        Nonnegative multiplier on the white-noise spectrum term.
    time_loss_normalization
        ``record_energy`` or ``none``.
    loss_eps
        Stabilizer used by the time and order terms.
    order_energy_rtol
        Relative energy floor for a supervised order pair.
    order_energy_atol
        Absolute energy floor for a supervised order pair.
    order_frequency_tolerance
        Minimum centroid drop required of both the truth and the oracle.

    Returns
    -------
        Unweighted terms, their weights, the number of supervised pairs,
        and ``total``.
    """

    weights = (
        float(time_loss_weight),
        float(mask_loss_weight),
        float(order_loss_weight),
        float(psd_loss_weight),
    )
    if any(not math.isfinite(weight) or weight < 0.0 for weight in weights):
        raise ValueError("loss weights must be finite and nonnegative")
    if sum(weights) <= 0.0:
        raise ValueError("at least one loss weight must be positive")
    _spectra, waveforms = reconstruct_components(
        mask_probs, mixture_spectrum, lengths, component_targets.shape[-1]
    )
    time_loss = compute_time_reconstruction_loss(
        waveforms,
        component_targets,
        time_valid_mask,
        group_ids,
        normalization=time_loss_normalization,
        eps=loss_eps,
    )
    mask_loss = compute_frequency_mask_loss(
        mask_probs, mask_targets, mask_loss_mask, group_ids
    )
    if weights[2] == 0.0:
        order_loss = mask_probs.float().sum() * 0
        pairs = 0
    else:
        pair_mask = build_order_pair_mask(
            component_targets,
            mask_targets,
            mixture_spectrum,
            lengths,
            time_valid_mask,
            group_ids,
            signal_mode_present,
            eps=loss_eps,
            order_energy_rtol=order_energy_rtol,
            order_energy_atol=order_energy_atol,
            order_frequency_tolerance=order_frequency_tolerance,
        )
        order_loss = compute_order_loss(
            _spectra,
            lengths,
            frequency_valid_mask,
            group_ids,
            pair_mask,
            eps=loss_eps,
        )
        pairs = int(pair_mask.sum().item())
    if weights[3] == 0.0:
        psd_loss = mask_probs.float().sum() * 0
    else:
        psd_loss = compute_power_spectral_density_constraint(
            _spectra,
            component_targets,
            time_valid_mask,
            frequency_valid_mask,
            eps=loss_eps,
        )
    total = (
        weights[0] * time_loss
        + weights[1] * mask_loss
        + weights[2] * order_loss
        + weights[3] * psd_loss
    )
    return AMSDNNLossOutput(
        total=total,
        time_loss=time_loss,
        mask_loss=mask_loss,
        order_loss=order_loss,
        psd_loss=psd_loss,
        time_loss_weight=weights[0],
        mask_loss_weight=weights[1],
        order_loss_weight=weights[2],
        psd_loss_weight=weights[3],
        order_pairs=pairs,
    )


def reconstruct_components(
    mask_probs: torch.Tensor,
    mixture_spectrum: torch.Tensor,
    lengths: torch.Tensor,
    n_pad: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply shared masks and invert each row at its true length.

    Arguments
    ----------
    mask_probs
        Shape ``[R, 7, F]``.
    mixture_spectrum
        Shape ``[R, F]``, complex.
    lengths
        True ``N`` of each row. Shape ``[R]``.
    n_pad
        Time length of the returned waveforms.

    Returns
    -------
        Filtered spectra ``[R, 7, F]`` and waveforms ``[R, 7, n_pad]``.
    """

    device_type = mask_probs.device.type
    autocast = (
        torch.autocast(device_type="cuda", enabled=False)
        if device_type == "cuda"
        else contextlib.nullcontext()
    )
    with autocast:
        probabilities = mask_probs.float()
        spectrum = mixture_spectrum.to(dtype=torch.complex64)
        filtered = probabilities.to(dtype=spectrum.dtype) * spectrum[:, None, :]
        waveforms = torch.zeros(
            probabilities.shape[0],
            probabilities.shape[1],
            int(n_pad),
            dtype=torch.float32,
            device=probabilities.device,
        )
        row_lengths = lengths.to(device=probabilities.device, dtype=torch.long)
        for length in torch.unique(row_lengths).tolist():
            length = int(length)
            chosen = row_lengths == length
            bins = length // 2 + 1
            restored = torch.fft.irfft(
                filtered[chosen, :, :bins].contiguous(),
                n=length,
                dim=-1,
                norm="ortho",
            )
            waveforms[chosen, :, :length] = restored
    return filtered, waveforms


def _group_index(
    group_ids: torch.Tensor | None, rows: int, device: torch.device
) -> tuple[torch.Tensor, int]:
    if group_ids is None:
        return torch.arange(rows, device=device, dtype=torch.long), rows
    ids = group_ids.to(device=device, dtype=torch.long).reshape(-1)
    if int(ids.numel()) != int(rows):
        raise ValueError("group_ids must contain one id per channel row")
    if rows == 0:
        return ids, 0
    if int(ids.min()) < 0:
        raise ValueError("group_ids must be nonnegative")
    count = int(ids.max().item()) + 1
    if int(torch.unique(ids).numel()) != count:
        raise ValueError("group_ids must be a dense range starting at 0")
    return ids, count


def _group_sum(
    values: torch.Tensor, group_ids: torch.Tensor, groups: int
) -> torch.Tensor:
    output = values.new_zeros((groups, *values.shape[1:]))
    if values.numel() == 0:
        return output
    return output.index_add_(0, group_ids, values)


def _group_mean(
    values: torch.Tensor, group_ids: torch.Tensor, groups: int
) -> torch.Tensor:
    totals = _group_sum(values, group_ids, groups)
    ones = torch.ones(values.shape[0], dtype=values.dtype, device=values.device)
    counts = _group_sum(ones, group_ids, groups)
    view = [groups] + [1] * (values.ndim - 1)
    return totals / counts.reshape(view).clamp_min(1.0)


def _spectra_from_waveforms(
    waveforms: torch.Tensor, lengths: torch.Tensor, frequency_bins: int
) -> torch.Tensor:
    """FFT label waveforms on CPU and return spectra on their original device.

    These spectra only decide which order pairs are supervised. They are not
    part of the backward graph, so they do not need a GPU cuFFT plan.
    """

    device = waveforms.device
    waves = waveforms.detach().to(device="cpu", dtype=torch.float32)
    row_lengths = lengths.detach().to(device="cpu", dtype=torch.long)
    output = torch.zeros(
        waves.shape[0],
        waves.shape[1],
        int(frequency_bins),
        dtype=torch.complex64,
    )
    for length in torch.unique(row_lengths).tolist():
        length = int(length)
        chosen = row_lengths == length
        bins = length // 2 + 1
        spectrum = torch.fft.rfft(
            waves[chosen, :, :length].contiguous(),
            n=length,
            dim=-1,
            norm="ortho",
        )
        output[chosen, :, :bins] = spectrum
    return output.to(device=device)


def _spectral_centroids(
    spectra: torch.Tensor,
    lengths: torch.Tensor,
    group_ids: torch.Tensor,
    groups: int,
    *,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    energy = torch.zeros(
        groups, spectra.shape[1], dtype=torch.float32, device=spectra.device
    )
    weighted = torch.zeros_like(energy)
    row_lengths = lengths.to(device=spectra.device, dtype=torch.long)
    for length in torch.unique(row_lengths).tolist():
        length = int(length)
        chosen = torch.nonzero(row_lengths == length, as_tuple=False).flatten()
        bins = length // 2 + 1
        gamma = torch.full((bins,), 2.0, dtype=torch.float32, device=spectra.device)
        gamma[0] = 1.0
        if length % 2 == 0:
            gamma[-1] = 1.0
        frequency = (
            2.0 * torch.arange(bins, device=spectra.device, dtype=torch.float32)
        ) / float(length)
        power = spectra[chosen].abs().square().to(dtype=torch.float32)
        power = power[:, :, :bins] * gamma.view(1, 1, bins)
        bucket = torch.zeros(
            groups, spectra.shape[1], bins, dtype=torch.float32, device=spectra.device
        )
        bucket.index_add_(0, group_ids[chosen], power)
        energy = energy + bucket.sum(dim=-1)
        weighted = weighted + (bucket * frequency.view(1, 1, bins)).sum(dim=-1)
    return energy, weighted / energy.clamp_min(float(eps))

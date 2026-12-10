"""Checks for shared-mask batches, the three losses, and one mask figure."""

from __future__ import annotations

import gc
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from amsdnn.configuration import AMSDNN_PRESETS, AMSDNNConfig, AMSDNNPreTrainingConfig
from amsdnn.datasets import (
    AMSDNNDataset,
    AMSDNNOnlineGenerationDataset,
    MaskRecord,
    collate_mask_records,
    load_parquet_records,
    record_from_disk,
)
from amsdnn.generator.schema import record_row, write_parquet
from amsdnn.generator.errors import ConfigError
from amsdnn.modeling import AMSDNNModel, load_backbone_weights
from amsdnn.trainer import lengths_for_rank
from amsdnn.utils import (
    build_order_pair_mask,
    compute_loss,
    compute_frequency_mask_loss,
    compute_order_loss,
    compute_power_spectral_density_constraint,
    compute_time_reconstruction_loss,
    plot_shared_masks,
    save_shared_mask_pdf,
    release_cufft_plans,
    _spectra_from_waveforms,
)


def _tone(length: int, bin_index: int, channels: int = 1) -> np.ndarray:
    time = np.arange(length, dtype=np.float32)
    wave = np.sin(2.0 * np.pi * float(bin_index) * time / float(length))
    return np.broadcast_to(wave, (channels, length)).copy()


def _row(
    modes: int,
    *,
    channels: int = 1,
    length: int = 32,
    noise: bool = True,
    clear: tuple[int, int] | None = None,
    sample_id: int = 1,
) -> dict:
    components = np.zeros((channels, modes + 1, length), dtype=np.float32)
    for mode in range(modes):
        components[:, mode] = _tone(length, 2 + mode, channels) * (0.4 + 0.1 * mode)
    if noise:
        generator = np.random.RandomState(modes + length)
        components[:, -1] = 0.05 * generator.normal(size=(channels, length)).astype(
            np.float32
        )
    if clear is not None:
        components[clear[0], clear[1]] = 0.0
    mixture = components.sum(axis=1)
    bins = length // 2 + 1
    masks = np.zeros((bins, modes + 1), dtype=np.float32)
    masks[:, :] = 1.0 / float(modes + 1)
    valid = np.ones(bins, dtype=bool)
    families = ["sine"] * modes
    return {
        "sample_id": sample_id,
        "num_modes": modes,
        "sampling_rate": 256.0,
        "mixture": mixture,
        "components": components,
        "masks": masks,
        "mask_valid": valid,
        "metadata": {
            "families": families,
            "noise_present": noise,
            "sampling_rate": 256.0,
        },
    }


class SharedMaskTrainingTest(unittest.TestCase):
    def test_swanlab_upload_retry_notices_stay_off_the_terminal(self):
        """Automatic SwanLab upload-retry notices are filtered, while other warnings remain."""
        from swanlab.sdk.internal.pkg import console

        from amsdnn.trainer import _quiet_swanlab_upload_notices

        printed = []
        original_warning = console.warning
        original_info = console.info

        def warning(*args, **kwargs):
            del kwargs
            printed.append(("warning", args))

        def info(*args, **kwargs):
            del kwargs
            printed.append(("info", args))

        console.warning = warning
        console.info = info
        try:
            _quiet_swanlab_upload_notices()
            console.warning(
                "Upload failed due to network or server issues, retrying automatically."
            )
            console.info("Upload recovered, resuming normally.")
            console.warning("kept warning")
            self.assertEqual(printed, [("warning", ("kept warning",))])
        finally:
            console.warning = original_warning
            console.info = original_info

    def test_noise_moves_to_the_last_slot_for_every_mode_count(self):
        """Noise is moved to the seventh slot for every mode count, and the unused slots stay zero."""
        for modes in (1, 3, 6):
            source = _row(modes, channels=2, length=32, noise=True)
            noise = source["components"][:, -1].copy()
            record = record_from_disk(source)
            self.assertEqual(record.components.shape[1], modes + 1)
            self.assertTrue(np.allclose(record.components, source["components"]))
            batch = collate_mask_records([record], patch_size=8)
            targets = batch["component_targets"].numpy()
            self.assertEqual(targets.shape[1], 7)
            self.assertTrue(
                np.allclose(targets[:, :modes], source["components"][:, :modes])
            )
            self.assertTrue(np.allclose(targets[:, modes:6], 0.0))
            self.assertTrue(np.allclose(targets[:, 6], noise))
            self.assertTrue(bool(record.signal_mode_present[:modes].all()))
            self.assertFalse(record.signal_mode_present[modes:].any())
            self.assertTrue(
                np.allclose(
                    batch["mask_targets"][0, 6].numpy()[: source["masks"].shape[0]],
                    source["masks"][:, -1],
                )
            )

    def test_absent_noise_and_a_private_gap_keep_the_shared_mask(self):
        """Absent noise stays in a zero slot, and a component missing from one channel does not change the shared mask."""
        source = _row(3, channels=2, length=32, noise=False, clear=(1, 0))
        shared = source["masks"].copy()
        record = record_from_disk(source)
        self.assertTrue(np.allclose(record.components[:, -1], 0.0))
        batch = collate_mask_records([record], patch_size=8)
        self.assertTrue(np.allclose(batch["component_targets"][:, 6].numpy(), 0.0))
        self.assertTrue(np.allclose(record.components[1, 0], 0.0))
        self.assertTrue(
            np.allclose(record.components[0, 0], source["components"][0, 0])
        )
        self.assertTrue(np.allclose(record.masks[:, :3], shared[:, :3]))

    def test_parquet_load_keeps_the_original_mode_count(self):
        """Loading Parquet keeps the original mode count, and collation still pads every record to seven slots."""
        first = _row(2, channels=2, length=32, sample_id=4)
        second = _row(5, channels=1, length=32, sample_id=5)
        rows = []
        for row in (first, second):
            generated = {
                "mixture": row["mixture"],
                "components": row["components"],
                "masks": row["masks"],
                "mask_valid": row["mask_valid"],
                "metadata": {
                    "sampling_rate": 256.0,
                    "families": ["sine"] * row["num_modes"],
                    "noise_present": True,
                },
            }
            rows.append(record_row(row["sample_id"], 1, generated))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.parquet"
            write_parquet(rows, path)
            loaded = load_parquet_records(path)
        self.assertEqual([record.num_modes for record in loaded], [2, 5])
        self.assertEqual(loaded[0].components.shape[1], 3)
        self.assertEqual(loaded[1].components.shape[1], 6)
        self.assertTrue(np.allclose(loaded[0].mixture, first["mixture"]))
        batch = collate_mask_records(loaded, patch_size=8)
        self.assertEqual(batch["component_targets"].shape[1], 7)

    def test_more_than_six_modes_is_rejected(self):
        """A record with more than six signal modes is rejected."""
        source = _row(6)
        source["num_modes"] = 7
        source["components"] = np.zeros((1, 8, 32), dtype=np.float32)
        source["masks"] = np.zeros((17, 8), dtype=np.float32)
        source["mixture"] = np.zeros((1, 32), dtype=np.float32)
        with self.assertRaises(ConfigError):
            record_from_disk(source)

    def test_mixed_batch_keeps_groups_and_true_length_spectra(self):
        """A mixed batch keeps group ids apart, and each spectrum uses that record's true length."""
        records = [
            record_from_disk(_row(1, channels=1, length=512, sample_id=10)),
            record_from_disk(_row(2, channels=2, length=528, sample_id=11)),
            record_from_disk(_row(3, channels=32, length=512, sample_id=12)),
        ]
        batch = collate_mask_records(records, patch_size=8)
        self.assertEqual(list(batch["group_ids"].tolist()), [0] + [1, 1] + [2] * 32)
        self.assertEqual(int(batch["lengths"][0]), 512)
        self.assertEqual(int(batch["lengths"][1]), 528)
        self.assertEqual(int(batch["lengths"][-1]), 512)
        self.assertEqual(batch["mixture_spectrum"].dtype, torch.complex64)
        self.assertEqual(batch["mixture_spectrum"].shape[-1] % 8, 0)
        direct = torch.fft.rfft(
            torch.as_tensor(records[1].mixture), n=528, dim=-1, norm="ortho"
        )
        bins = 528 // 2 + 1
        self.assertTrue(
            torch.allclose(
                batch["mixture_spectrum"][1:3, :bins],
                direct.to(torch.complex64),
                atol=1e-5,
            )
        )
        alone = collate_mask_records([records[1]], patch_size=8)
        self.assertTrue(
            torch.allclose(
                batch["mixture_spectrum"][1:3, :bins],
                alone["mixture_spectrum"][:, :bins],
            )
        )
        self.assertGreater(int(batch["time_valid_mask"].shape[-1]), 512)
        self.assertFalse(bool(batch["time_valid_mask"][0, 512]))
        self.assertTrue(bool(batch["frequency_valid_mask"][0, 0]))
        self.assertEqual(int(batch["frequency_valid_mask"][0].sum()), 512 // 2 + 1)

    def test_successive_batches_use_different_lengths(self):
        """Successive training batches each use one length, and that length changes across batches."""
        records = []
        for length in (32, 48, 64):
            for index in range(4):
                records.append(
                    record_from_disk(
                        _row(
                            1, channels=1, length=length, sample_id=length * 10 + index
                        )
                    )
                )
        dataset = AMSDNNDataset(
            records,
            mode="train",
            target_channels_per_batch=2,
            patch_size=8,
            repeat=True,
            seed=0,
        )
        seen = []
        iterator = iter(dataset)
        for _ in range(12):
            batch = next(iterator)
            lengths = {int(value) for value in batch["sample_lengths"].tolist()}
            self.assertEqual(len(lengths), 1)
            self.assertGreaterEqual(int(batch["mixture"].shape[0]), 2)
            seen.append(next(iter(lengths)))
        self.assertGreater(len(set(seen)), 1)

    def test_online_batch_fills_one_length_and_keeps_groups(self):
        """An online batch uses one length, and its group ids are contiguous and do not repeat."""
        dataset = AMSDNNOnlineGenerationDataset(
            target_channels_per_batch=4,
            lengths=(64, 80),
            num_workers=1,
            seed=0,
            repeat=True,
            channel_counts=(1, 2),
            channel_probs=(0.5, 0.5),
        )
        self.assertAlmostEqual(dataset.config_payload["sawtooth_probability"], 0.02)
        self.assertAlmostEqual(dataset.config_payload["triangle_probability"], 0.02)
        iterator = iter(dataset)
        lengths_seen = set()
        try:
            for _ in range(8):
                batch = next(iterator)
                self.assertEqual(batch["mixture"].shape[0], 4)
                sample_lengths = [
                    int(value) for value in batch["sample_lengths"].tolist()
                ]
                self.assertEqual(len(set(sample_lengths)), 1)
                lengths_seen.add(sample_lengths[0])
                ids = [int(value) for value in batch["group_ids"].tolist()]
                seen: list[int] = []
                previous = None
                for value in ids:
                    if value != previous:
                        self.assertNotIn(value, seen)
                        seen.append(value)
                        previous = value
                self.assertEqual(len(seen), len(set(ids)))
                self.assertEqual(len(seen), len(sample_lengths))
        finally:
            dataset.close()
        self.assertGreater(len(lengths_seen), 1)
        finite = AMSDNNOnlineGenerationDataset(
            target_channels_per_batch=4,
            lengths=(64, 80),
            num_workers=1,
            seed=1,
            repeat=False,
            records_per_length=4,
            channel_counts=(1, 2),
            channel_probs=(0.5, 0.5),
        )
        produced = list(finite)
        self.assertEqual(finite.planned_record_count, 8)
        self.assertEqual(len(finite.records), 8)
        self.assertEqual({record.num_samples for record in finite.records}, {64, 80})
        self.assertTrue({record.num_channels for record in finite.records} <= {1, 2})
        for batch in produced:
            self.assertLessEqual(batch["mixture"].shape[0], 4)
            self.assertEqual(len({int(value) for value in batch["sample_lengths"]}), 1)

    def test_lengths_are_striped_across_ranks(self):
        """Lengths are striped across ranks, so the ranks receive disjoint lengths."""
        files = [(length, Path(str(length))) for length in (512, 528, 544, 560, 576)]
        self.assertEqual(
            [item[0] for item in lengths_for_rank(files, 0, 2)],
            [512, 544, 576],
        )
        self.assertEqual(
            [item[0] for item in lengths_for_rank(files, 1, 2)],
            [528, 560],
        )

    def test_mask_loss_is_zero_when_the_prediction_matches_and_groups_are_not_reweighted(
        self,
    ):
        """The mask loss is zero when the prediction matches the labels, and it stays differentiable when no bin is valid."""
        record = record_from_disk(_row(2, channels=4, length=64))
        batch = collate_mask_records([record], patch_size=8)
        loss = compute_frequency_mask_loss(
            batch["mask_targets"],
            batch["mask_targets"],
            batch["mask_loss_mask"],
            batch["group_ids"],
        )
        self.assertLess(float(loss), 1e-6)
        wide = record_from_disk(_row(2, channels=32, length=64, sample_id=2))
        mixed = collate_mask_records([record, wide], patch_size=8)
        mismatch = mixed["mask_targets"].detach().clone()
        mismatch[0, 0, 0] += 0.2
        grouped = compute_frequency_mask_loss(
            mismatch, mixed["mask_targets"], mixed["mask_loss_mask"], mixed["group_ids"]
        )
        self.assertGreater(float(grouped), 0.0)
        blank = mixed["mask_targets"].detach().clone().requires_grad_(True)
        empty = compute_frequency_mask_loss(
            blank,
            mixed["mask_targets"],
            torch.zeros_like(mixed["mask_loss_mask"]),
            mixed["group_ids"],
        )
        self.assertEqual(float(empty.detach()), 0.0)
        empty.backward()

    def test_time_loss_uses_the_stored_components_including_empty_slots(self):
        """The time loss uses every stored component, including empty slots, and changing an empty slot raises the loss."""
        record = record_from_disk(_row(1, channels=2, length=32))
        batch = collate_mask_records([record], patch_size=8)
        perfect = compute_time_reconstruction_loss(
            batch["component_targets"],
            batch["component_targets"],
            batch["time_valid_mask"],
            batch["group_ids"],
        )
        self.assertLess(float(perfect), 1e-8)
        shifted = batch["component_targets"].clone()
        shifted[:, 3] += 0.5
        broken = compute_time_reconstruction_loss(
            shifted,
            batch["component_targets"],
            batch["time_valid_mask"],
            batch["group_ids"],
        )
        self.assertGreater(float(broken), 0.0)

    def test_order_loss_penalizes_a_reversed_prediction_and_ignores_a_reversed_oracle(
        self,
    ):
        """A reversed prediction is penalized, while a reversed oracle does not form a comparable pair."""
        length = 64
        channels = 1
        fast = _tone(length, 8, channels)
        slow = _tone(length, 2, channels)
        components = np.zeros((channels, 3, length), dtype=np.float32)
        components[:, 0] = fast
        components[:, 1] = slow
        record = MaskRecord(
            sample_id=3,
            num_channels=channels,
            num_samples=length,
            num_modes=2,
            sampling_rate=1.0,
            mixture=components.sum(axis=1),
            components=components,
            masks=np.zeros((length // 2 + 1, 3), dtype=np.float32),
            mask_valid=np.ones(length // 2 + 1, dtype=bool),
            signal_mode_present=np.array([True, True, False, False, False, False]),
        )
        record.masks[8, 0] = 1.0
        record.masks[2, 1] = 1.0
        batch = collate_mask_records([record], patch_size=8)
        ordered = build_order_pair_mask(
            batch["component_targets"],
            batch["mask_targets"],
            batch["mixture_spectrum"],
            batch["lengths"],
            batch["time_valid_mask"],
            batch["group_ids"],
            batch["signal_mode_present"],
        )
        self.assertTrue(bool(ordered[0, 0]))
        reversed_masks = torch.zeros_like(batch["mask_targets"])
        reversed_masks[:, 0, 2] = 1.0
        reversed_masks[:, 1, 8] = 1.0
        excluded = build_order_pair_mask(
            batch["component_targets"],
            reversed_masks,
            batch["mixture_spectrum"],
            batch["lengths"],
            batch["time_valid_mask"],
            batch["group_ids"],
            batch["signal_mode_present"],
        )
        self.assertFalse(bool(excluded[0, 0]))
        bins = int(batch["mixture_spectrum"].shape[-1])
        carrier = torch.zeros(1, bins, dtype=torch.complex64)
        carrier[0, 2] = 1.0
        carrier[0, 8] = 1.0
        logits = torch.zeros(1, 7, bins)
        logits[0, 0, 2] = 6.0
        logits[0, 1, 8] = 6.0
        logits.requires_grad_(True)
        probabilities = torch.softmax(logits, dim=1)
        spectra = probabilities.to(torch.complex64) * carrier[:, None, :]
        pairs = torch.zeros(1, 5, dtype=torch.bool)
        pairs[0, 0] = True
        loss = compute_order_loss(
            spectra,
            batch["lengths"],
            batch["frequency_valid_mask"],
            batch["group_ids"],
            pairs,
        )
        self.assertGreater(float(loss.detach()), 0.0)
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertGreater(float(logits.grad.abs().sum()), 0.0)

    def test_zero_inputs_and_missing_pairs_stay_finite(self):
        """Zero inputs and missing pairs keep the total loss finite, and the spectral constraint stays zero."""
        record = record_from_disk(_row(1, channels=1, length=32, noise=False))
        record.components[:] = 0.0
        record.mixture[:] = 0.0
        record.masks[:] = 0.0
        record.mask_valid[:] = False
        record.signal_mode_present[:] = False
        batch = collate_mask_records([record], patch_size=8)
        probabilities = torch.softmax(torch.zeros_like(batch["mask_targets"]), dim=1)
        probabilities.requires_grad_(True)
        loss = compute_loss(
            probabilities,
            batch["mixture_spectrum"],
            batch["component_targets"],
            batch["mask_targets"],
            batch["lengths"],
            batch["time_valid_mask"],
            batch["frequency_valid_mask"],
            batch["mask_loss_mask"],
            batch["group_ids"],
            batch["signal_mode_present"],
        )
        self.assertTrue(torch.isfinite(loss.total))
        loss.total.backward()
        self.assertEqual(loss.order_pairs, 0)
        self.assertEqual(float(loss.psd_loss.detach()), 0.0)

    def test_label_spectra_are_computed_without_a_gpu_plan(self):
        """Label spectra are computed without a prebuilt cuFFT plan and match a direct real FFT."""
        length = 64
        waves = torch.randn(3, 6, length)
        lengths = torch.full((3,), length)
        spectra = _spectra_from_waveforms(waves, lengths, length // 2 + 1)
        direct = torch.fft.rfft(waves, n=length, dim=-1, norm="ortho")
        self.assertEqual(spectra.device, waves.device)
        self.assertTrue(torch.allclose(spectra, direct, atol=1e-5))
        release_cufft_plans()
        if torch.cuda.is_available():
            moved = waves.cuda()
            spectra = _spectra_from_waveforms(moved, lengths, length // 2 + 1)
            self.assertEqual(spectra.device, moved.device)
            self.assertTrue(torch.allclose(spectra.cpu(), direct, atol=1e-5))

    def test_noise_psd_loss_uses_one_batch_spectrum(self):
        """The noise power-spectrum loss uses one spectrum averaged over the batch, and a flat spectrum scores near zero."""
        rows, bins, length = 2, 8, 16
        targets = torch.zeros(rows, 7, length)
        targets[:, -1] = torch.randn(rows, length)
        time_valid = torch.ones(rows, length, dtype=torch.bool)
        frequency_valid = torch.ones(rows, bins, dtype=torch.bool)
        flat = torch.zeros(rows, 7, bins, dtype=torch.complex64)
        flat[:, -1] = 1
        peaked = torch.zeros_like(flat)
        peaked[0, -1] = 1
        peaked[1, -1, 3] = 8
        flat_loss = compute_power_spectral_density_constraint(
            flat, targets, time_valid, frequency_valid
        )
        mixed_loss = compute_power_spectral_density_constraint(
            peaked, targets, time_valid, frequency_valid
        )
        self.assertLess(float(flat_loss), 1e-6)
        self.assertGreater(float(mixed_loss), float(flat_loss))
        power = peaked[:, -1].abs().square()
        batch_psd = power.mean(dim=0)
        variance = targets[:, -1].var(unbiased=False)
        reference = torch.full_like(batch_psd, variance)
        batch_cosine = 1.0 - torch.nn.functional.cosine_similarity(
            batch_psd, reference, dim=0
        )
        row_cosine = torch.stack(
            [
                1.0 - torch.nn.functional.cosine_similarity(row, reference, dim=0)
                for row in power
            ]
        ).mean()
        self.assertAlmostEqual(float(mixed_loss), float(batch_cosine), places=5)
        self.assertGreater(abs(float(mixed_loss) - float(row_cosine)), 1e-4)
        peak = torch.nn.Parameter(torch.tensor(4.0))
        bump = torch.zeros_like(flat.real)
        bump[:, -1, 4] = 1.0
        shaped = torch.complex(flat.real.detach() + bump * peak, flat.imag.detach())
        graded = compute_power_spectral_density_constraint(
            shaped, targets, time_valid, frequency_valid
        )
        graded.backward()
        self.assertIsNotNone(peak.grad)
        self.assertGreater(float(peak.grad.abs()), 0.0)
        probabilities = torch.softmax(torch.zeros(rows, 7, bins), dim=1)
        probabilities.requires_grad_(True)
        total = compute_loss(
            probabilities,
            torch.zeros(rows, bins, dtype=torch.complex64),
            targets,
            torch.zeros(rows, 7, bins),
            torch.full((rows,), length),
            time_valid,
            frequency_valid,
            frequency_valid,
            torch.zeros(rows, dtype=torch.long),
            torch.zeros(1, 6, dtype=torch.bool),
            time_loss_weight=0.0,
            mask_loss_weight=0.0,
            order_loss_weight=0.0,
            psd_loss_weight=0.05,
        )
        self.assertAlmostEqual(
            float(total.total.detach()), 0.05 * float(total.psd_loss.detach()), places=5
        )
        self.assertEqual(total.psd_loss_weight, 0.05)

    def test_presets_keep_the_backbone_and_emit_seven_slots(self):
        """Each preset keeps its backbone widths and layer count, and the output is six signal slots plus one noise slot."""
        expected = {
            "amsdnn-tiny": (256, 384, 32, 8, 4),
            "amsdnn-small": (256, 512, 32, 8, 6),
            "amsdnn-base": (384, 768, 32, 12, 6),
        }
        for name, widths in expected.items():
            config = AMSDNNConfig.from_preset(name)
            self.assertEqual(
                (
                    config.d_model,
                    config.d_ff,
                    config.d_kv,
                    config.num_heads,
                    config.num_layers,
                ),
                widths,
            )
            self.assertEqual(config.input_patch_size, 8)
            self.assertEqual(config.max_signal_modes, 6)
            self.assertEqual(config.num_output_modes, 7)
            self.assertEqual(config.noise_mode_index, 6)
            self.assertEqual(AMSDNN_PRESETS[name]["d_model"], widths[0])
        training = AMSDNNPreTrainingConfig()
        self.assertEqual(
            (
                training.time_loss_weight,
                training.mask_loss_weight,
                training.order_loss_weight,
                training.psd_loss_weight,
            ),
            (1.0, 0.1, 0.001, 0.05),
        )

    def test_forward_backward_save_and_unlabeled_inference(self):
        """Forward, backward, save, and reload all succeed, and channels in one group share a mask."""
        config = AMSDNNConfig(
            num_layers=1, d_model=32, d_ff=64, num_heads=4, d_kv=8, dropout_rate=0.0
        )
        model = AMSDNNModel(config)
        record = record_from_disk(_row(2, channels=2, length=32))
        batch = collate_mask_records([record], patch_size=8)
        features = batch["spectral_features"]
        self.assertEqual(features.shape[1], 3)
        bins = 32 // 2 + 1
        spectrum = batch["mixture_spectrum"][:, :bins]
        self.assertTrue(
            torch.allclose(features[:, 0, :bins], torch.asinh(spectrum.abs()))
        )
        self.assertTrue(torch.allclose(features[:, 1, :bins], spectrum.real))
        self.assertTrue(torch.allclose(features[:, 2, :bins], spectrum.imag))
        self.assertTrue(torch.isnan(features[:, :, bins:]).all())
        self.assertEqual(model.input_embed.hidden_layer.in_features, 8 * 3)
        features = features.masked_fill(
            ~batch["frequency_valid_mask"].unsqueeze(1), float("nan")
        )
        output = model(features, batch["group_ids"])
        self.assertEqual(
            tuple(output.mask_probs.shape), (2, 7, batch["spectral_features"].shape[-1])
        )
        self.assertTrue(
            torch.allclose(output.mask_probs[0], output.mask_probs[1], atol=1e-6)
        )
        self.assertTrue(
            torch.allclose(
                output.mask_probs.sum(dim=1),
                torch.ones_like(output.mask_probs[:, 0]),
                atol=1e-5,
            )
        )
        loss = compute_loss(
            output.mask_probs,
            batch["mixture_spectrum"],
            batch["component_targets"],
            batch["mask_targets"],
            batch["lengths"],
            batch["time_valid_mask"],
            batch["frequency_valid_mask"],
            batch["mask_loss_mask"],
            batch["group_ids"],
            batch["signal_mode_present"],
        )
        loss.total.backward()
        gradient = model.output_proj.output_layer.weight.grad
        self.assertIsNotNone(gradient)
        self.assertGreater(float(gradient.abs().sum()), 0.0)
        unlabeled = model(features, batch["group_ids"])
        self.assertEqual(unlabeled.mask_logits.shape[1], 7)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            model.save_pretrained(directory)
            restored = AMSDNNModel.from_pretrained(directory)
            self.assertEqual(restored.config.num_output_modes, 7)
            state = model.state_dict()
            broken = {key: value.clone() for key, value in state.items()}
            key = next(
                name
                for name, value in state.items()
                if name.startswith("output_proj.") and value.ndim == 2
            )
            broken[key] = torch.zeros(3, 3)
            reset = load_backbone_weights(restored, broken)
            self.assertIn(key, reset)
            encoder = next(name for name in state if name.startswith("encoder."))
            bad = {name: value.clone() for name, value in state.items()}
            bad[encoder] = torch.zeros(1)
            with self.assertRaises(RuntimeError):
                load_backbone_weights(AMSDNNModel(config), bad)
            # safetensors keeps the file mapped until the reloaded model is collected.
            # Windows then refuses to delete it while the temporary directory exits.
            del restored
            gc.collect()

    def test_mask_figure_draws_the_mask_itself(self):
        """The mask figure draws the mask itself, marks invalid bins as NaN, and keeps the vertical axis from 0 to 1."""
        bins = 17
        truth = np.linspace(0.0, 1.0, bins, dtype=np.float64)
        true_masks = np.vstack([truth for _ in range(7)])
        predicted = np.vstack([1.0 - truth for _ in range(7)])
        valid = np.ones(bins, dtype=bool)
        valid[0] = False
        wave = np.sin(np.linspace(0.0, 4.0, 32))[None, None, :]
        waves = np.repeat(wave, 7, axis=0)
        figure = plot_shared_masks(
            true_masks,
            predicted,
            valid,
            true_waveforms=waves,
            predicted_waveforms=waves,
            sampling_rate=256.0,
            length=32,
            title="test  step=1  id=4  N=32  C=1  q=1",
        )
        mask_axis = figure.axes[2]
        drawn = mask_axis.lines[0].get_ydata()
        self.assertTrue(np.isnan(drawn[0]))
        self.assertTrue(np.allclose(drawn[1:], truth[1:]))
        self.assertEqual(mask_axis.get_ylim(), (0.0, 1.0))
        self.assertTrue(mask_axis.xaxis.get_gridlines()[0].get_visible())
        self.assertIn("Hz", figure.axes[2].get_xlabel() or figure.axes[-2].get_xlabel())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "visualizations" / "test" / "1" / "4.pdf"
            path.parent.mkdir(parents=True)
            figure.savefig(path)
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)
        figure.clf()

    def test_mask_pdf_uses_one_page_per_channel(self):
        """A multichannel mask figure draws the requested channel, and the PDF has one page per channel."""
        bins = 17
        truth = np.linspace(0.0, 1.0, bins, dtype=np.float64)
        true_masks = np.vstack([truth for _ in range(7)])
        predicted = np.vstack([1.0 - truth for _ in range(7)])
        valid = np.ones(bins, dtype=bool)
        channels = 3
        samples = 32
        waves = np.zeros((7, channels, samples), dtype=np.float64)
        for channel in range(channels):
            waves[:, channel, :] = float(channel + 1)
        figure = plot_shared_masks(
            true_masks,
            predicted,
            valid,
            true_waveforms=waves,
            predicted_waveforms=waves,
            sampling_rate=256.0,
            length=samples,
            title="test  step=1  id=4  N=32  C=3  q=1",
            channel=1,
        )
        self.assertEqual(len(figure.axes[0].lines), 1)
        self.assertTrue(np.allclose(figure.axes[0].lines[0].get_ydata(), 2.0))
        self.assertIn("通道 2/3", figure._suptitle.get_text())
        figure.clf()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "4.pdf"
            save_shared_mask_pdf(
                path,
                true_masks,
                predicted,
                valid,
                true_waveforms=waves,
                predicted_waveforms=waves,
                sampling_rate=256.0,
                length=samples,
                title="test  step=1  id=4  N=32  C=3  q=1",
            )
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"/Type /Page "), channels)

    def test_cuda_autocast_for_a_non_power_of_two_length(self):
        """A real FFT with CUDA autocast disabled restores a length that is not a power of two."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available; AMP for N=528 was not run")
        length = 528
        wave = torch.randn(1, length, device="cuda")
        with torch.autocast(device_type="cuda", enabled=False):
            spectrum = torch.fft.rfft(wave.float(), n=length, norm="ortho")
            restored = torch.fft.irfft(spectrum, n=length, norm="ortho")
        self.assertEqual(spectrum.dtype, torch.complex64)
        self.assertTrue(torch.allclose(restored, wave.float(), atol=1e-4))

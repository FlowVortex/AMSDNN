import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Tuple

from colorama import Fore, Back, Style

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import gather_object
from torch import nn
from torch import optim
from torch.utils.data import DataLoader, IterableDataset
from tqdm.auto import tqdm
from transformers.modeling_utils import load_state_dict as hf_load_state_dict

from amsdnn.configuration import AMSDNNConfig, AMSDNNPreTrainingConfig
from amsdnn.datasets import (
    AMSDNNDataset,
    AMSDNNOnlineGenerationDataset,
    DatasetMode,
    MaskRecord,
    ONLINE_TEST_LENGTHS,
    ONLINE_TEST_RECORDS_PER_LENGTH,
    collate_mask_records,
)
from amsdnn.generator.errors import ConfigError
from amsdnn.modeling import AMSDNNModel, load_backbone_weights
from amsdnn.utils import (
    RemainingTrainingTime,
    compute_loss,
    count_parameters_text,
    reconstruct_components,
    save_shared_mask_pdf,
    release_cufft_plans,
    seed_worker,
)


GRADIENT_CLIP = 1.0


def _model_inputs(
    batch: dict[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Turn an assembled batch into the three tensors the model consumes.

    Arguments
    ----------
    batch
        One dataset batch. ``spectral_features`` is ``[rows, 3, F]`` with
        magnitude, real, and imaginary channels. ``frequency_valid_mask``
        marks real bins, ``patch_valid_mask`` marks real tokens, and
        ``group_ids`` assigns each row to a record.

    Returns
    -------
        The spectrum with invalid bins replaced by NaN, integer group ids,
        and the patch mask cast to the spectrum dtype.
    """
    spectrum = batch["spectral_features"].to(dtype=torch.float32)
    valid = batch["frequency_valid_mask"].to(dtype=torch.bool).unsqueeze(1)
    spectrum = spectrum.masked_fill(~valid, torch.nan)
    group_ids = batch["group_ids"].to(dtype=torch.long)
    attention_mask = batch["patch_valid_mask"].to(dtype=spectrum.dtype)
    return spectrum, group_ids, attention_mask


def _spread_pairs(pairs: list[tuple[int, int]], limit: int) -> list[tuple[int, int]]:
    """
    Choose visualization keys so channels are covered before extra lengths.

    Arguments
    ----------
    pairs
        ``(channel_count, length)`` keys that appear in the validation set.
    limit
        Maximum number of pairs to keep.

    Returns
    -------
        A subset of ``pairs``. The first pass takes one length from each
        channel count. Later passes alternate short and long lengths.
    """

    by_channel: dict[int, list[int]] = {}
    for channels, length in sorted(pairs):
        by_channel.setdefault(channels, []).append(length)
    ordered: dict[int, list[int]] = {}
    for channels, lengths in by_channel.items():
        left, right = 0, len(lengths) - 1
        mixed: list[int] = []
        while left <= right:
            mixed.append(lengths[left])
            left += 1
            if left <= right:
                mixed.append(lengths[right])
                right -= 1
        ordered[channels] = mixed
    selected: list[tuple[int, int]] = []
    cursors = {channels: 0 for channels in ordered}
    while len(selected) < limit:
        grew = False
        for channels in sorted(ordered):
            cursor = cursors[channels]
            if cursor >= len(ordered[channels]):
                continue
            selected.append((channels, ordered[channels][cursor]))
            cursors[channels] = cursor + 1
            grew = True
            if len(selected) >= limit:
                break
        if not grew:
            break
    return selected


_VISUALIZATION_SAMPLES = 9
_VISUALIZATION_MAX_CHANNELS = 5


def _sample_records(
    records: list[MaskRecord], limit: int, seed: int
) -> list[MaskRecord]:
    """Draw up to ``limit`` records, keeping a few different kinds first."""

    if len(records) <= int(limit):
        return list(records)
    generator = np.random.RandomState(int(seed))
    order = generator.permutation(len(records))
    shuffled = [records[int(index)] for index in order]
    chosen = _example_records(shuffled, min(3, int(limit)))
    seen = {id(record) for record in chosen}
    for record in shuffled:
        if len(chosen) >= int(limit):
            break
        if id(record) not in seen:
            chosen.append(record)
            seen.add(id(record))
    return chosen


def _example_records(records: list[MaskRecord], limit: int) -> list[MaskRecord]:
    """Pick univariate, multivariate, and noisy or trend records."""

    chosen: list[MaskRecord] = []
    seen: set[int] = set()

    def take(predicate) -> None:
        for record in records:
            identity = id(record)
            if identity in seen or not predicate(record):
                continue
            chosen.append(record)
            seen.add(identity)
            return

    take(lambda record: int(record.num_channels) == 1)
    take(lambda record: int(record.num_channels) > 1)
    take(lambda record: bool(record.noise_present or record.has_trend))
    for record in records:
        if len(chosen) >= int(limit):
            break
        if id(record) not in seen:
            chosen.append(record)
            seen.add(id(record))
    return chosen[: int(limit)]


def visualization_indices(
    channel_counts: np.ndarray,
    limit: int = _VISUALIZATION_SAMPLES,
    max_channels: int = _VISUALIZATION_MAX_CHANNELS,
) -> list[int]:
    """
    Choose rows with fewer than ``max_channels`` channels, up to ``limit`` rows.

    Arguments
    ----------
    channel_counts
        ``num_channels`` of each row, in file order.
    limit
        Maximum number of rows to draw. A shorter shard draws every eligible row.
    max_channels
        A row is eligible when its channel count is strictly below this value.

    Returns
    -------
        Row numbers. Eligible channel counts are visited from small to large.
        Inside one count the rows are spread across that count's block.
    """
    groups: dict[int, list[int]] = {}
    for index, count in enumerate(
        np.asarray(channel_counts, dtype=np.int64).reshape(-1)
    ):
        count = int(count)
        if count >= int(max_channels):
            continue
        groups.setdefault(count, []).append(index)
    if not groups:
        return []
    total = sum(len(rows) for rows in groups.values())
    counts = sorted(groups)
    if total <= limit:
        chosen: list[int] = []
        for count in counts:
            chosen.extend(groups[count])
        return chosen
    quota = {count: 0 for count in counts}
    if limit >= len(counts):
        for count in counts:
            quota[count] = 1
        remaining = limit - len(counts)
        while remaining > 0:
            progressed = False
            for count in counts:
                if quota[count] < len(groups[count]) and remaining > 0:
                    quota[count] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                break
    else:
        slots = np.linspace(0, len(counts) - 1, limit)
        for value in slots:
            count = counts[int(round(float(value)))]
            if quota[count] < len(groups[count]):
                quota[count] += 1
        assigned = sum(quota.values())
        for count in counts:
            while quota[count] < len(groups[count]) and assigned < limit:
                quota[count] += 1
                assigned += 1
    chosen = []
    for count in counts:
        rows = groups[count]
        take = min(quota[count], len(rows))
        if take <= 0:
            continue
        if take >= len(rows):
            chosen.extend(rows)
            continue
        positions = np.linspace(0, len(rows) - 1, take)
        picked: list[int] = []
        seen: set[int] = set()
        for position in positions:
            index = rows[int(round(float(position)))]
            if index not in seen:
                seen.add(index)
                picked.append(index)
        if len(picked) < take:
            for index in rows:
                if index not in seen:
                    seen.add(index)
                    picked.append(index)
                if len(picked) == take:
                    break
        chosen.extend(picked)
    return chosen


def _checkpoint_file(path: Path) -> Optional[Path]:
    """
    Find a weight file inside a checkpoint path.

    Arguments
    ----------
    path
        A ``.safetensors`` or ``.bin`` file, or a directory written by
        ``save_pretrained``.

    Returns
    -------
        The weight file, or ``None`` when the directory has no model weights.
    """
    if path.is_file():
        return path
    for name in ("model.safetensors", "pytorch_model.bin"):
        candidate = path / name
        if candidate.is_file():
            return candidate
    return None


_SWANLAB_UPLOAD_NOTICES = (
    "Upload failed due to network or server issues, retrying automatically.",
    "Upload recovered, resuming normally.",
)


def _quiet_swanlab_upload_notices() -> None:
    """Keep SwanLab upload retries off the training progress bar.

    The upload thread still retries. Only the repeating terminal notice is
    dropped. Other SwanLab warnings stay visible.
    """

    from swanlab.sdk.internal.pkg import console

    def _filter(original):
        if getattr(original, "_amsdnn_hides_upload_notices", False):
            return original

        def wrapped(*args, **kwargs):
            text = " ".join(str(arg) for arg in args)
            if any(phrase in text for phrase in _SWANLAB_UPLOAD_NOTICES):
                return None
            return original(*args, **kwargs)

        wrapped._amsdnn_hides_upload_notices = True
        return wrapped

    console.warning = _filter(console.warning)
    console.info = _filter(console.info)


class _EmptyBatches(IterableDataset):
    """Yield nothing. A rank with no assigned test lengths still gets a loader."""

    def __iter__(self):
        return iter(())


def visualization_share(
    indices: list[int],
    rank: int,
    world_size: int,
    limit: int = _VISUALIZATION_SAMPLES,
) -> list[int]:
    """
    Take this process's contiguous share of the drawn rows.

    Each process receives ``limit // world_size`` rows. The first process
    starts at the beginning of ``indices``. A remainder that does not fill
    another share is left undrawn. A share that starts past the end of
    ``indices`` is empty.

    Arguments
    ----------
    indices
        Row numbers already chosen for this length, in draw order.
    rank
        Process index, starting at 0.
    world_size
        Number of processes. Must be positive.
    limit
        Total sample budget shared across the processes.

    Returns
    -------
        The rows this process draws.
    """
    share = int(limit) // int(world_size)
    if share <= 0:
        return []
    start = int(rank) * share
    return list(indices[start : start + share])


def discover_length_files(root: Path) -> list[tuple[int, Path]]:
    """
    List finished per-length shards under a split directory.

    Arguments
    ----------
    root
        ``dataset/masdnn_dataset/train`` or ``dataset/masdnn_dataset/test``.
        Each child is a directory named with the signal length and contains
        ``data.parquet``.

    Returns
    -------
        ``(length, parquet path)`` pairs sorted by length.

    Raises
    ------
    FileNotFoundError
        The directory is missing or has no finished shards.
    """
    if not root.is_dir():
        raise FileNotFoundError(f"No length directory at {root}")
    found: list[tuple[int, Path]] = []
    for item in root.iterdir():
        if not item.is_dir() or not item.name.isdigit():
            continue
        parquet = item / "data.parquet"
        if parquet.is_file():
            found.append((int(item.name), parquet))
    found.sort()
    if not found:
        raise FileNotFoundError(
            f"No finished shards at {root}. Expected <length>/data.parquet."
        )
    return found


def lengths_for_rank(
    files: list[tuple[int, Path]], rank: int, world_size: int
) -> list[tuple[int, Path]]:
    """
    Give each process every ``world_size``-th length, starting at ``rank``.

    Arguments
    ----------
    files
        Length shards sorted by length.
    rank
        Process index, starting at 0.
    world_size
        Number of processes.

    Returns
    -------
        The shards whose position satisfies ``index % world_size == rank``.
        Two processes therefore read 512, 544, 576 and 528, 560, 592.
    """
    return [
        item for index, item in enumerate(files) if index % int(world_size) == int(rank)
    ]


class AMSDNNPreTrainer(object):
    """Pretrain the cut model with Accelerate.

    ``AMSDNNDataset`` already returns one batch, so the DataLoader uses
    ``batch_size=None`` and Accelerate must not split those batches again.
    Lengths are striped across processes before the dataset is built.
    Checkpoints and one PDF per drawn test record are written on the main
    process after each evaluation round. Those PDFs stay on disk.
    """

    def __init__(
        self,
        model_config: AMSDNNConfig,
        training_config: AMSDNNPreTrainingConfig,
        accelerator: Accelerator,
        dataset_dir: str,
        resume_from_checkpoint: Optional[str] = None,
        load_weights_only: bool = False,
        output_dir: str = "checkpoints",
        data_type: str = "equal_length",
        num_workers: int = 0,
        num_test_steps: int = 32,
        longest_lengths: int = 0,
        online: bool = False,
        online_num_workers: int = 1,
        online_records_per_length: int = ONLINE_TEST_RECORDS_PER_LENGTH,
    ) -> None:
        """
        Store the training settings and seed NumPy and PyTorch.

        Arguments
        ----------
        model_config
            Encoder widths, patch size, and depth.
        training_config
            Learning rate, step counts, batch sizes, and the logging backend.
        accelerator
            Accelerate handle used for multi-GPU preparation and reductions.
        dataset_dir
            Root of ``dataset/masdnn_dataset``. Training reads
            ``train/<length>/data.parquet`` and testing reads
            ``test/<length>/data.parquet``.
        resume_from_checkpoint
            Directory or weight file used to warm-start the model. ``None``
            starts from a fresh initialization.
        load_weights_only
            When true, ``resume_from_checkpoint`` supplies model weights only.
            The step counter, optimizer, and learning-rate schedule stay at
            the values of this run.
        output_dir
            Parent directory of ``<run_name>/step-<step>`` checkpoints.
        data_type
            ``equal_length`` keeps one length per batch. ``variable_length``
            mixes lengths.
        num_workers
            DataLoader worker processes. Zero loads batches in the main process.
        num_test_steps
            Offline evaluation walks every test record. Online evaluation
            generates this many batches.
        online
            Generate each batch instead of reading parquet. Each process
            samples lengths on its own.
        online_num_workers
            Generator processes inside one training process.

        Returns
        -------
            None
        """
        seed = int(training_config.random_seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.model_config = model_config
        self.training_config = training_config
        self.accelerator = accelerator
        self.dataset_dir = str(dataset_dir)
        self.resume_from_checkpoint = resume_from_checkpoint
        self.load_weights_only = bool(load_weights_only)
        self.output_dir = str(output_dir)
        self.data_type = data_type
        self.num_workers = int(num_workers)
        self.num_test_steps = int(num_test_steps)
        self.longest_lengths = int(longest_lengths)
        self.online = bool(online)
        self.online_num_workers = int(online_num_workers)
        self.online_records_per_length = int(online_records_per_length)
        if self.online:
            self.num_workers = 0
        self.spectral_feature_kind = "log_amplitude"
        self.test_source = None
        self.test_dataset = None
        self._test_record_count = 0
        self.checkpoint_dir: Optional[Path] = None
        self.model: Optional[nn.Module] = None
        self.optimizer: Optional[optim.Optimizer] = None
        self.scheduler: Optional[optim.lr_scheduler.LRScheduler] = None

    def load_model(self, resume_from_checkpoint: Optional[str] = None) -> nn.Module:
        """
        Create the cut model and optionally load saved weights.

        Arguments
        ----------
        resume_from_checkpoint
            ``save_pretrained`` directory or a single weight file. ``None``
            leaves the new initialization in place.

        Returns
        -------
            The model on the CPU. ``run`` moves it with ``accelerator.prepare``.
        """
        model = AMSDNNModel(config=self.model_config)
        self.load_checkpoint(model, resume_from_checkpoint=resume_from_checkpoint)
        return model

    def load_checkpoint(
        self,
        model: nn.Module,
        resume_from_checkpoint: Optional[str] = None,
        pronounce: bool = True,
    ) -> None:
        """
        Load model parameters for resume or warm-start training.

        A directory is searched for ``model.safetensors`` and then
        ``pytorch_model.bin``. A missing file leaves the current weights unchanged.

        Arguments
        ----------
        model
            Model whose ``state_dict`` is replaced.
        resume_from_checkpoint
            Weight file or ``save_pretrained`` directory. ``None`` does nothing.
        pronounce
            Print the loaded path on the main process when true.

        Returns
        -------
            None
        """

        if not resume_from_checkpoint:
            return
        weights = _checkpoint_file(Path(resume_from_checkpoint))
        if weights is None:
            return
        state = hf_load_state_dict(str(weights))
        reset = load_backbone_weights(model, state)
        if pronounce and self.accelerator.is_main_process:
            print(f"Loaded model weights from {weights}")
            if reset:
                print(
                    "Reset task parameters with a different shape: " + ", ".join(reset)
                )

    def load_optimizer_and_scheduler(
        self,
        params: torch.Tensor,
        learning_rate: Optional[float] = None,
    ) -> Tuple[optim.Optimizer, optim.lr_scheduler.LRScheduler]:
        """
        Build AdamW and a one-cycle learning-rate schedule.

        ``total_steps`` is the number of optimizer steps on each process.
        Under distributed training every process calls ``scheduler.step`` once
        per iteration, so the cycle is not multiplied by the process count.

        Arguments
        ----------
        params
            Trainable parameters, usually ``model.parameters()``.
        learning_rate
            Peak learning rate. The training-config value is used when this
            is ``None``.

        Returns
        -------
            The AdamW optimizer and the ``OneCycleLR`` scheduler.
        """

        learning_rate = (
            self.training_config.learning_rate
            if learning_rate is None
            else learning_rate
        )
        optimizer = optim.AdamW(
            params=params,
            lr=learning_rate,
            betas=(self.training_config.beta1, self.training_config.beta2),
            eps=self.training_config.epsilon,
            weight_decay=self.training_config.weight_decay,
        )
        total_steps = max(int(self.training_config.num_training_steps), 1)
        pct_start = float(self.training_config.num_warmup_steps) / float(total_steps)
        # The first OneCycle phase ends at pct_start * total_steps - 1.
        # Keep that end strictly positive so the initial step does not divide by zero.
        pct_start = min(max(pct_start, 2.0 / total_steps), 0.9)
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer=optimizer,
            max_lr=learning_rate,
            total_steps=total_steps * self.accelerator.num_processes,
            pct_start=pct_start,
            anneal_strategy=self.training_config.anneal_strategy,
        )
        return optimizer, scheduler

    def _online_loader(self, flag: str) -> DataLoader:
        rank = int(self.accelerator.process_index)
        batch_size = (
            self.training_config.train_batch_size
            if flag == "train"
            else self.training_config.test_batch_size
        )
        repeat = flag == "train"
        lengths = None
        if not repeat:
            assigned = lengths_for_rank(
                [(length, Path(str(length))) for length in ONLINE_TEST_LENGTHS],
                rank,
                int(self.accelerator.num_processes),
            )
            lengths = [length for length, _path in assigned]
            if not lengths:
                self._test_record_count = 0
                self.test_dataset = None
                return DataLoader(_EmptyBatches(), batch_size=None)

        # Create the online dataset for online training
        dataset = AMSDNNOnlineGenerationDataset(
            mode=DatasetMode.TRAIN if repeat else DatasetMode.VALIDATION,
            target_channels_per_batch=int(batch_size),
            patch_size=int(self.model_config.input_patch_size),
            repeat=repeat,
            seed=int(self.training_config.random_seed)
            + rank
            + (0 if repeat else 100003),
            lengths=lengths,
            records_per_length=self.online_records_per_length,
            num_workers=self.online_num_workers,
        )
        if flag == "test":
            self.test_dataset = dataset
            self._test_record_count = int(dataset.planned_record_count)
        return DataLoader(
            dataset,
            batch_size=None,
            num_workers=0,
            worker_init_fn=seed_worker,
            pin_memory=torch.cuda.is_available(),
        )

    def load_datasets(self, flag: str, data_type: str = "equal_length") -> DataLoader:
        """
        Load the lengths assigned to this process.

        Length directories are sorted, then process ``r`` of ``W`` reads
        positions ``r, r+W, r+2W, ...``. The whole shard stays on that
        process. ``AMSDNNDataset`` is therefore given ``rank=0`` and
        ``world_size=1`` so it does not split those rows again. The main
        process shows a bar while the parquet footers are read.

        Arguments
        ----------
        flag
            ``train`` reads ``<dataset>/train``. ``test`` reads
            ``<dataset>/test``.
        data_type
            ``equal_length`` uses one length per batch. ``variable_length``
            mixes lengths and pads the frequency axis.

        Returns
        -------
            A DataLoader whose items are already batches. A test call stores
            this process's shard store on ``self.test_source``. A process
            with no test lengths receives an empty loader.

        Raises
        ------
        FileNotFoundError
            The split directory has no ``<length>/data.parquet`` files.
        ConfigError
            This process was given no training lengths.
        """
        assert flag in ("train", "test"), "flag must be either train or test"
        assert data_type in (
            "equal_length",
            "variable_length",
        ), "data_type must be either equal_length or variable_length"
        if self.online:
            return self._online_loader(flag)

        root = Path(self.dataset_dir) / flag
        files = discover_length_files(root)
        if self.longest_lengths > 0:
            files = files[-self.longest_lengths :]
        owned = lengths_for_rank(
            files,
            int(self.accelerator.process_index),
            int(self.accelerator.num_processes),
        )
        if flag == "train" and not owned:
            raise ConfigError(f"rank has no training lengths under {root}")
        if not owned:
            self._test_record_count = 0
            self.test_dataset = None
            return DataLoader(_EmptyBatches(), batch_size=None)
        batch_size = (
            self.training_config.train_batch_size
            if flag == "train"
            else self.training_config.test_batch_size
        )
        rank = int(self.accelerator.process_index)
        dataset = AMSDNNDataset.from_parquet(
            owned,
            mode=DatasetMode.TRAIN if flag == "train" else DatasetMode.VALIDATION,
            target_channels_per_batch=int(batch_size),
            patch_size=int(self.model_config.input_patch_size),
            repeat=flag == "train",
            seed=int(self.training_config.random_seed) + rank,
            progress_position=rank,
            progress_description=f"gpu {rank} {flag}",
        )
        if flag == "test":
            self.test_dataset = dataset
            self._test_record_count = len(dataset.records)
        return DataLoader(
            dataset,
            batch_size=None,
            num_workers=self.num_workers,
            worker_init_fn=seed_worker,
            pin_memory=torch.cuda.is_available(),
        )

    def train_step(self, batch: dict[str, Any]) -> torch.Tensor:
        """
        Run one multi-GPU training step.

        Arguments
        ----------
        batch
            One assembled batch. Its tensors are moved onto this process.

        Returns
        -------
            The classification loss, detached from the graph.
        """

        release_cufft_plans()
        batch = self.on_device(batch)
        self.model.train()
        spectrum, group_ids, attention_mask = _model_inputs(batch)
        self.optimizer.zero_grad(set_to_none=True)
        output = self.model(spectrum, group_ids, attention_mask)
        loss = compute_loss(
            output.mask_probs,
            batch["mixture_spectrum"],
            batch["component_targets"],
            batch["mask_targets"],
            batch["lengths"],
            batch["time_valid_mask"],
            batch["frequency_valid_mask"],
            batch["mask_loss_mask"],
            group_ids,
            batch["signal_mode_present"],
            **self._loss_kwargs(),
        )
        self._remember_loss(loss, int(batch["num_groups"].item()))
        groups = batch["num_groups"].to(device=loss.total.device, dtype=torch.float32)
        gathered = self.accelerator.gather(groups.reshape(1))
        scale = (
            groups * float(self.accelerator.num_processes) / gathered.sum().clamp_min(1)
        )
        self.accelerator.backward(loss.total * scale)
        if self.accelerator.sync_gradients:
            self.accelerator.clip_grad_norm_(self.model.parameters(), GRADIENT_CLIP)
        self.optimizer.step()
        self.scheduler.step()
        return loss.total.detach()

    def test_step(self, batch: dict[str, Any]) -> torch.Tensor:
        """
        Run one multi-GPU evaluation step without updating the weights.

        Arguments
        ----------
        batch
            One assembled batch. Its tensors are moved onto this process.

        Returns
        -------
            The classification loss, detached from the graph.
        """

        release_cufft_plans()
        batch = self.on_device(batch)
        self.model.eval()
        spectrum, group_ids, attention_mask = _model_inputs(batch)
        with torch.no_grad():
            output = self.model(spectrum, group_ids, attention_mask)
            loss = compute_loss(
                output.mask_probs,
                batch["mixture_spectrum"],
                batch["component_targets"],
                batch["mask_targets"],
                batch["lengths"],
                batch["time_valid_mask"],
                batch["frequency_valid_mask"],
                batch["mask_loss_mask"],
                group_ids,
                batch["signal_mode_present"],
                **self._loss_kwargs(),
            )
        self._remember_loss(loss, int(batch["num_groups"].item()))
        return loss.total.detach()

    def on_device(self, batch: dict[str, Any]) -> dict[str, Any]:
        """
        Move batch tensors onto this process.

        The loader yields one finished batch per item, so Accelerate must not
        wrap it. A ``batch_size`` of ``None`` makes that wrapper multiply
        ``None`` by the process count.

        Arguments
        ----------
        batch
            Assembled batch. Tensor values are moved. Other values stay put.

        Returns
        -------
            The same keys, with tensors on ``accelerator.device``.
        """
        device = self.accelerator.device
        return {
            key: (
                value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            )
            for key, value in batch.items()
        }

    def _next_batch(self, iterator, loader):
        """
        Take the next batch, restarting the loader when it is exhausted.

        Arguments
        ----------
        iterator
            Current iterator over the DataLoader.
        loader
            DataLoader used to build a fresh iterator after ``StopIteration``.

        Returns
        -------
            The next batch and the iterator that produced it.
        """
        try:
            return next(iterator), iterator
        except StopIteration:
            iterator = iter(loader)
            return next(iterator), iterator

    def report_parameters(self, model: nn.Module) -> None:
        """
        Print the total and trainable parameter counts on the main process.

        Arguments
        ----------
        model
            The model before it is wrapped for distributed training.

        Returns
        -------
            None
        """
        total = sum(parameter.numel() for parameter in model.parameters())
        trainable = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )

        self.accelerator.print(
            Fore.RED
            + Style.BRIGHT
            + "Model Size: "
            + Style.RESET_ALL
            + f"Total Parameters = {count_parameters_text(total)}, "
            + Fore.GREEN
            + "Trainable Parameters "
            + Style.RESET_ALL
            + f"= {count_parameters_text(trainable)}"
        )

    def _length_label(self, batch: dict[str, Any]) -> tuple[str, list[tuple[str, int]]]:
        """
        Build the per-process length text for the training bar and the logger.

        Arguments
        ----------
        batch
            The batch just read on this process. Every process calls this,
            because the lengths are gathered.

        Returns
        -------
            The bar text, such as ``cuda:0-512, cuda:1-528``, and one
            ``(cuda:0, 512)`` pair for each live process.
        """
        length = int(batch["sample_lengths"].detach().reshape(-1)[0].item())
        packed = torch.tensor(
            [length], device=self.accelerator.device, dtype=torch.int64
        )
        gathered = self.accelerator.gather(packed).reshape(-1).tolist()
        kind = self.accelerator.device.type
        pairs = [(f"{kind}:{rank}", int(value)) for rank, value in enumerate(gathered)]
        label = ", ".join(f"{name}-{value}" for name, value in pairs)
        return label, pairs

    def _loss_kwargs(self) -> dict[str, Any]:
        config = self.training_config
        return {
            "time_loss_weight": float(config.time_loss_weight),
            "mask_loss_weight": float(config.mask_loss_weight),
            "order_loss_weight": float(config.order_loss_weight),
            "psd_loss_weight": float(config.psd_loss_weight),
            "time_loss_normalization": str(config.time_loss_normalization),
            "loss_eps": float(config.loss_eps),
            "order_energy_rtol": float(config.order_energy_rtol),
            "order_energy_atol": float(config.order_energy_atol),
            "order_frequency_tolerance": float(config.order_frequency_tolerance),
        }

    def _remember_loss(self, loss, groups: int) -> None:
        self._last_time_loss = loss.time_loss.detach()
        self._last_mask_loss = loss.mask_loss.detach()
        self._last_order_loss = loss.order_loss.detach()
        self._last_psd_loss = loss.psd_loss.detach()
        self._last_order_pairs = int(loss.order_pairs or 0)
        self._last_groups = int(groups)

    def _reduced_loss(self, loss: torch.Tensor, groups: int | None = None) -> float:
        """
        Average a per-record scalar across processes.

        Ranks with different record counts are weighted by those counts.
        """

        value = loss.detach().reshape(1).float()
        count = torch.tensor(
            [1.0 if groups is None else float(groups)],
            device=value.device,
            dtype=torch.float32,
        )
        values = self.accelerator.gather(value)
        counts = self.accelerator.gather(count)
        return float((values * counts).sum().item() / counts.sum().clamp_min(1).item())

    def _log(self, metrics: dict[str, float], step: int) -> None:
        """
        Send one metric dictionary to the configured logger.

        Arguments
        ----------
        metrics
            Scalar values such as ``train_loss`` and ``learning_rate``.
        step
            Optimizer step used as the log index.

        Returns
        -------
            None. Non-main processes and a disabled logger return immediately.
        """
        if not self.accelerator.is_main_process or not self.training_config.logging:
            return
        if self.training_config.logging == "swanlab":
            import swanlab

            swanlab.log(metrics, step=step)
        elif self.training_config.logging == "wandb":
            import wandb

            wandb.log(metrics, step=step)

    def _init_logging(self) -> None:
        """
        Open a SwanLab or WandB run on the main process.

        A SwanLab key in ``SWANLAB_API_KEY`` logs remotely. An empty key
        keeps the run local.

        Returns
        -------
            None
        """
        if not self.accelerator.is_main_process or not self.training_config.logging:
            return
        config = {
            "learning_rate": self.training_config.learning_rate,
            "train_batch_size": self.training_config.train_batch_size,
            "test_batch_size": self.training_config.test_batch_size,
            "num_training_steps": self.training_config.num_training_steps,
            "num_evaluation_steps": self.training_config.num_evaluation_steps,
            "num_warmup_steps": self.training_config.num_warmup_steps,
            "d_model": self.model_config.d_model,
            "num_layers": self.model_config.num_layers,
        }
        if self.training_config.logging == "swanlab":
            import swanlab

            _quiet_swanlab_upload_notices()
            api_key = os.environ.get("SWANLAB_API_KEY", "").strip()
            kwargs = {
                "project": self.training_config.project_name,
                "experiment_name": self.training_config.run_name,
                "config": config,
            }
            if api_key:
                swanlab.login(api_key=api_key, save=False)
            else:
                kwargs["mode"] = "local"
            swanlab.init(**kwargs)
        elif self.training_config.logging == "wandb":
            import wandb

            wandb.init(
                project=self.training_config.project_name,
                name=self.training_config.run_name,
                config=config,
            )

    def _finish_logging(self) -> None:
        """
        Close the logger opened by ``_init_logging``.

        Returns
        -------
            None
        """
        if not self.accelerator.is_main_process or not self.training_config.logging:
            return
        if self.training_config.logging == "swanlab":
            import swanlab

            swanlab.finish()
        elif self.training_config.logging == "wandb":
            import wandb

            wandb.finish()

    def _resume_step(self) -> int:
        """
        Read the completed step stored beside a checkpoint.

        Returns
        -------
            The integer in ``trainer_state.json``, or 0 when there is no
            resume path, only the weights are loaded, or the file is missing.
        """
        if not self.resume_from_checkpoint or self.load_weights_only:
            return 0
        state_path = Path(self.resume_from_checkpoint) / "trainer_state.json"
        if not state_path.is_file():
            return 0
        return int(json.loads(state_path.read_text(encoding="utf-8"))["step"])

    def save_checkpoint(self, step: int) -> Path:
        """
        Save model weights, the step counter, and the Accelerate state on the main process.

        Arguments
        ----------
        step
            Completed optimizer step. It becomes the directory name ``step-<step>``.

        Returns
        -------
            The checkpoint directory. Only the main process writes it: model
            weights, ``trainer_state.json``, and the optimizer state. The other
            processes wait.
        """
        save_dir = (
            Path(self.output_dir) / self.training_config.run_name / f"step-{step}"
        )
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            save_dir.mkdir(parents=True, exist_ok=True)
            self.accelerator.unwrap_model(self.model).save_pretrained(save_dir)
            state = {"step": int(step)}
            (save_dir / "trainer_state.json").write_text(
                json.dumps(state), encoding="utf-8"
            )
            self.accelerator.save_state(str(save_dir))
        self.accelerator.wait_for_everyone()
        return save_dir

    def _write_mask_figure(
        self, module: nn.Module, record: MaskRecord, split: str, step: int
    ) -> None:
        batch = collate_mask_records(
            [record], patch_size=int(self.model_config.input_patch_size)
        )
        device = next(module.parameters()).device
        moved = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        spectrum, group_ids, attention_mask = _model_inputs(moved)
        output = module(spectrum, group_ids, attention_mask)
        length = int(record.num_samples)
        bins = length // 2 + 1
        _spectra, waveforms = reconstruct_components(
            output.mask_probs,
            moved["mixture_spectrum"],
            moved["lengths"],
            int(moved["component_targets"].shape[-1]),
        )
        truth = moved["mask_targets"][0, :, :bins].detach().float().cpu().numpy()
        predicted = output.mask_probs[0, :, :bins].detach().float().cpu().numpy()
        true_waves = (
            moved["component_targets"][:, :, :length].detach().float().cpu().numpy()
        )
        pred_waves = waveforms[:, :, :length].detach().float().cpu().numpy()
        folder = (
            Path(self.output_dir)
            / self.training_config.run_name
            / "visualizations"
            / split
            / str(step)
            / str(length)
        )
        folder.mkdir(parents=True, exist_ok=True)
        destination = folder / f"{int(record.sample_id)}.pdf"
        save_shared_mask_pdf(
            destination,
            truth,
            predicted,
            np.asarray(record.mask_valid[:bins]),
            true_waveforms=np.transpose(true_waves, (1, 0, 2)),
            predicted_waveforms=np.transpose(pred_waves, (1, 0, 2)),
            sampling_rate=float(record.sampling_rate),
            length=length,
            title=(
                f"{split}  step={step}  id={record.sample_id}  "
                f"N={length}  C={record.num_channels}  q={record.num_modes}"
            ),
        )

    def visualization(self, split: str = "test") -> None:
        """
        Save a few shared-mask figures after an evaluation.

        Only the main process runs the unwrapped model. The other processes
        wait, so a single rank does not enter a distributed forward.

        Returns
        -------
            None. Files land in
            ``<output>/<run_name>/visualizations/<split>/<step>/<length>/<record_id>.pdf``.
            A record with several channels is one multi-page PDF, one page per channel.
        """

        release_cufft_plans()
        dataset = self.test_dataset
        if dataset is not None and dataset.records and self.model is not None:
            step = 0
            if self.checkpoint_dir is not None:
                state_path = Path(self.checkpoint_dir) / "trainer_state.json"
                if state_path.is_file():
                    step = int(
                        json.loads(state_path.read_text(encoding="utf-8"))["step"]
                    )
            limit = int(self.training_config.visualization_records)
            by_length: dict[int, list[MaskRecord]] = defaultdict(list)
            for record in dataset.records:
                by_length[int(record.num_samples)].append(record)
            was_training = bool(self.model.training)
            module = self.accelerator.unwrap_model(self.model)
            module.eval()
            try:
                with torch.no_grad():
                    for length in sorted(by_length):
                        chosen = _sample_records(
                            by_length[length],
                            limit,
                            int(self.training_config.random_seed) + int(length),
                        )
                        for record in chosen:
                            self._write_mask_figure(module, record, split, step)
            finally:
                self.model.train(was_training)
        self.accelerator.wait_for_everyone()

    def run(self) -> None:
        """
        Load data, train, evaluate, and save checkpoints.

        Each training bar lasts ``num_evaluation_steps``. The following bar
        walks this process's test records. After it, the checkpoint and one
        PDF per drawn test record are saved. Loss and learning rate are
        logged from the main process only: the total, the boundary loss, and
        the unweighted cut-count loss. The PDFs are not logged.

        Returns
        -------
            None
        """

        # Each item is already one batch, and each process reads its own
        # lengths. Leave the loaders unprepared so Accelerate does not try to
        # split a batch_size of None across processes.
        model = self.load_model(self.resume_from_checkpoint)
        if self.load_weights_only and self.resume_from_checkpoint:
            self.accelerator.print(
                "Loaded model weights only. The step counter, optimizer, and "
                "learning-rate schedule stay at this run's settings."
            )

        # Report the parameters of the model
        self.report_parameters(model)

        # Load the training and test datasets
        train_loader = self.load_datasets("train", self.data_type)
        test_loader = self.load_datasets("test", self.data_type)

        # Load the optimizer and scheduler
        optimizer, scheduler = self.load_optimizer_and_scheduler(model.parameters())

        # Prepare the model, optimizer, and scheduler for the accelerator
        self.model, self.optimizer, self.scheduler = self.accelerator.prepare(
            model, optimizer, scheduler
        )

        # Load the resume directory
        resume_dir = (
            Path(self.resume_from_checkpoint)
            if self.resume_from_checkpoint and not self.load_weights_only
            else None
        )
        if resume_dir is not None and (resume_dir / "optimizer.bin").is_file():
            self.accelerator.load_state(str(resume_dir))

        # Initialize the logging
        self._init_logging()
        step = self._resume_step()
        total = int(self.training_config.num_training_steps)
        interval = int(self.training_config.num_evaluation_steps)
        train_iter = iter(train_loader)

        # Initialize the remaining training time clock
        main = self.accelerator.is_main_process
        clock = RemainingTrainingTime()

        # Start the training loop
        try:
            while step < total:
                span = min(interval, total - step)
                clock.start()

                # Initialize the progress bar for the training
                progress = tqdm(
                    range(span),
                    disable=not main,
                    desc=f"train {step}",
                    leave=True,
                )

                # Train the model
                for _ in progress:
                    # Get the next batch
                    batch, train_iter = self._next_batch(train_iter, train_loader)
                    # Get the length label and length pairs
                    length_label, length_pairs = self._length_label(batch)

                    # Train the model for one step and get the loss
                    loss = self.train_step(batch)
                    # Update the step
                    step += 1

                    # Get the mean loss
                    groups = int(self._last_groups)
                    mean_loss = self._reduced_loss(loss, groups)
                    mean_time = self._reduced_loss(self._last_time_loss, groups)
                    mean_mask = self._reduced_loss(self._last_mask_loss, groups)
                    mean_order = self._reduced_loss(self._last_order_loss, groups)
                    mean_psd = self._reduced_loss(self._last_psd_loss, groups)
                    learning_rate = self.scheduler.get_last_lr()[0]
                    weights = self._loss_kwargs()
                    if main:
                        progress.set_description(f"[Train {step}  {length_label}]")
                        progress.set_postfix(
                            loss=f"{mean_loss:.4f}",
                            time=f"{mean_time:.4f}",
                            mask=f"{mean_mask:.4f}",
                            order=f"{mean_order:.4f}",
                            psd=f"{mean_psd:.4f}",
                            lr=f"{learning_rate:.3e}",
                        )
                    metrics = {
                        "train/loss": mean_loss,
                        "train/time_loss": mean_time,
                        "train/mask_loss": mean_mask,
                        "train/order_loss": mean_order,
                        "train/psd_loss": mean_psd,
                        "train/time_loss_weighted": mean_time
                        * weights["time_loss_weight"],
                        "train/mask_loss_weighted": mean_mask
                        * weights["mask_loss_weight"],
                        "train/order_loss_weighted": mean_order
                        * weights["order_loss_weight"],
                        "train/psd_loss_weighted": mean_psd
                        * weights["psd_loss_weight"],
                        "train/learning_rate": learning_rate,
                    }
                    for name, value in length_pairs:
                        metrics[f"length/{name}"] = value
                    self._log(metrics, step)

                test_iter = iter(test_loader)
                test_progress = tqdm(
                    total=max(int(self._test_record_count), 0),
                    disable=not main,
                    desc=f"[Test  {step}]",
                    unit="rec",
                    leave=True,
                )
                by_length: dict[int, list[float]] = {}
                try:
                    while True:
                        try:
                            batch = next(test_iter)
                        except StopIteration:
                            break
                        loss = self.test_step(batch)
                        lengths = [
                            int(value)
                            for value in batch["sample_lengths"].detach().cpu().tolist()
                        ]
                        groups = len(lengths)
                        value = float(loss.detach().item())
                        time_loss = float(self._last_time_loss.detach().item())
                        mask_loss = float(self._last_mask_loss.detach().item())
                        order_loss = float(self._last_order_loss.detach().item())
                        psd_loss = float(self._last_psd_loss.detach().item())
                        for length in lengths:
                            slot = by_length.setdefault(
                                length, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                            )
                            slot[0] += value
                            slot[1] += time_loss
                            slot[2] += mask_loss
                            slot[3] += order_loss
                            slot[4] += psd_loss
                            slot[5] += 1.0
                        if main:
                            test_progress.update(groups)
                            test_progress.set_postfix(
                                loss=f"{value:.4f}",
                                time=f"{time_loss:.4f}",
                                mask=f"{mask_loss:.4f}",
                                order=f"{order_loss:.4f}",
                                psd=f"{psd_loss:.4f}",
                            )
                finally:
                    test_progress.close()
                local_stats = [
                    (length, slot[0], slot[1], slot[2], slot[3], slot[4], slot[5])
                    for length, slot in by_length.items()
                ]
                gathered = gather_object(local_stats)
                totals: dict[int, list[float]] = {}
                for (
                    length,
                    loss_sum,
                    time_sum,
                    mask_sum,
                    order_sum,
                    psd_sum,
                    count,
                ) in gathered:
                    slot = totals.setdefault(
                        int(length), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                    )
                    slot[0] += float(loss_sum)
                    slot[1] += float(time_sum)
                    slot[2] += float(mask_sum)
                    slot[3] += float(order_sum)
                    slot[4] += float(psd_sum)
                    slot[5] += float(count)
                counted = sum(slot[5] for slot in totals.values())
                if counted > 0:
                    weights = self._loss_kwargs()
                    metrics = {
                        "test/loss": sum(slot[0] for slot in totals.values()) / counted,
                        "test/time_loss": sum(slot[1] for slot in totals.values())
                        / counted,
                        "test/mask_loss": sum(slot[2] for slot in totals.values())
                        / counted,
                        "test/order_loss": sum(slot[3] for slot in totals.values())
                        / counted,
                        "test/psd_loss": sum(slot[4] for slot in totals.values())
                        / counted,
                    }
                    metrics["test/time_loss_weighted"] = (
                        metrics["test/time_loss"] * weights["time_loss_weight"]
                    )
                    metrics["test/mask_loss_weighted"] = (
                        metrics["test/mask_loss"] * weights["mask_loss_weight"]
                    )
                    metrics["test/order_loss_weighted"] = (
                        metrics["test/order_loss"] * weights["order_loss_weight"]
                    )
                    metrics["test/psd_loss_weighted"] = (
                        metrics["test/psd_loss"] * weights["psd_loss_weight"]
                    )
                    for length in sorted(totals):
                        loss_sum, time_sum, mask_sum, order_sum, psd_sum, count = (
                            totals[length]
                        )
                        metrics[f"test/length-{length}/loss"] = loss_sum / count
                        metrics[f"test/length-{length}/time_loss"] = time_sum / count
                        metrics[f"test/length-{length}/mask_loss"] = mask_sum / count
                        metrics[f"test/length-{length}/order_loss"] = order_sum / count
                        metrics[f"test/length-{length}/psd_loss"] = psd_sum / count
                    self._log(metrics, step)
                    self.accelerator.print(
                        f"step {step}  test_loss {metrics['test/loss']:.4f}  "
                        f"time {metrics['test/time_loss']:.4f}  "
                        f"mask {metrics['test/mask_loss']:.4f}  "
                        f"order {metrics['test/order_loss']:.4f}  "
                        f"psd {metrics['test/psd_loss']:.4f}"
                    )

                # Print the remaining training time for the pre-training of MASDNN
                clock.stop()
                self.accelerator.print(
                    Fore.RED
                    + Style.BRIGHT
                    + clock.report(span, total - step)
                    + Style.RESET_ALL
                )

                # Save the checkpoint and the visualization
                self.checkpoint_dir = self.save_checkpoint(step)
                self.visualization()

        finally:
            # Finish the logging
            self._finish_logging()

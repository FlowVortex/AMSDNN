"""Pieces shared by the experiment scripts.

The helpers here own three jobs that more than one experiment needs: drawing
fixed-length records from the AMSDNN generator, appending one CSV row without
a duplicate configuration, and writing a confusion matrix as a table and a
figure.
"""

from __future__ import annotations

import csv
import os

try:
    import fcntl
except ImportError:  # Windows has no fcntl; the CSV lock is skipped there.
    fcntl = None

from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from amsdnn.generator.config import AMSDNNGeneratorConfig
from amsdnn.generator.generator import AMSDNNDataGenerator

Row = Mapping[str, str]
KeyReader = Callable[[Row], tuple[str, ...] | None]


def iter_generator_records(
    *,
    length: int,
    num_channels: int,
    counts: Sequence[tuple[int, int]],
    seed: int,
    config: AMSDNNGeneratorConfig | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield records from ``AMSDNNDataGenerator``.

    ``counts`` lists ``(num_modes, num_samples)`` pairs. One
    ``RandomState(seed)`` walks the pairs in order. Each record holds
    ``mixture`` with shape ``[channels, time]``, the requested ``num_modes``,
    and the generator ``sampling_rate``.

    Arguments
    ----------
    length
        Number of time samples on every record.
    num_channels
        Number of channels on every record.
    counts
        Mode count and sample count for each block, in draw order.
    seed
        Seed of the single random stream.
    config
        Generator configuration. The packaged defaults are used when omitted.

    Returns
    -------
        An iterator of one dictionary per drawn record.
    """

    generator = AMSDNNDataGenerator(config or AMSDNNGeneratorConfig())
    rng = np.random.RandomState(int(seed))
    for num_modes, num_samples in counts:
        for _sample in range(int(num_samples)):
            sample = generator.generate(
                rng,
                length=int(length),
                num_channels=int(num_channels),
                num_modes=int(num_modes),
            )
            mixture = np.array(sample["mixture"], dtype=np.float64, copy=True)
            label = int(sample["metadata"]["num_modes"])
            if label != int(num_modes):
                raise RuntimeError(
                    f"generator returned {label} modes after a request for {num_modes}"
                )
            if mixture.shape != (int(num_channels), int(length)):
                raise RuntimeError(
                    f"mixture shape {mixture.shape} does not match "
                    f"[{num_channels}, {length}]"
                )
            yield {
                "mixture": mixture,
                "num_modes": label,
                "sampling_rate": float(sample["metadata"]["sampling_rate"]),
                "trend_family": sample["metadata"].get("trend_family"),
            }


def draw_generator_records(
    *,
    length: int,
    num_channels: int,
    counts: Sequence[tuple[int, int]],
    seed: int,
    config: AMSDNNGeneratorConfig | None = None,
) -> list[dict[str, Any]]:
    """Draw every record from ``iter_generator_records`` into one list."""

    return list(
        iter_generator_records(
            length=length,
            num_channels=num_channels,
            counts=counts,
            seed=seed,
            config=config,
        )
    )


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Return the rows of a CSV, or an empty list when the file is missing."""

    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def completed_keys(path: Path, key_from_row: KeyReader) -> set[tuple[str, ...]]:
    """Return the configuration keys already stored in ``path``."""

    found: set[tuple[str, ...]] = set()
    for row in read_csv_rows(path):
        key = key_from_row(row)
        if key is not None:
            found.add(key)
    return found


def append_csv_row(
    path: Path,
    columns: Sequence[str],
    row: Mapping[str, str],
    key: tuple[str, ...] | None,
    key_from_row: KeyReader,
) -> bool:
    """Append one result unless ``key`` was stored while this run was in flight.

    The file lock covers the check and the append. ``False`` means another
    process already recorded the same key. A ``None`` key is always appended.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8", newline="") as handle:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.seek(0)
        existing: list[dict[str, str]] = []
        if handle.read(1):
            handle.seek(0)
            existing = list(csv.DictReader(handle))
        if key is not None and any(key_from_row(item) == key for item in existing):
            return False
        handle.seek(0, os.SEEK_END)
        writer = csv.DictWriter(handle, fieldnames=list(columns), lineterminator="\n")
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in columns})
        handle.flush()
    return True


def write_confusion_counts(
    path: Path,
    counts: np.ndarray,
    true_labels: Sequence[int],
    predicted_labels: Sequence[int],
) -> None:
    """Write a confusion matrix. Rows are true labels and columns are predictions."""

    matrix = np.asarray(counts)
    if matrix.shape != (len(true_labels), len(predicted_labels)):
        raise ValueError(
            f"counts shape {matrix.shape} does not match "
            f"{len(true_labels)} by {len(predicted_labels)}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            ["true_modes", *[str(int(label)) for label in predicted_labels]]
        )
        for label, row in zip(true_labels, matrix):
            writer.writerow([str(int(label)), *[str(int(value)) for value in row]])


def save_confusion_figure(
    path: Path,
    counts: np.ndarray,
    true_labels: Sequence[int],
    predicted_labels: Sequence[int],
    title: str,
) -> None:
    """Draw ``counts`` and save a PNG.

    Each cell shows the sample count and its share of that true class.
    """

    matrix = np.asarray(counts, dtype=np.float64)
    if matrix.shape != (len(true_labels), len(predicted_labels)):
        raise ValueError(
            f"counts shape {matrix.shape} does not match "
            f"{len(true_labels)} by {len(predicted_labels)}"
        )
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    _use_cjk_font(plt)
    figure, axis = plt.subplots(figsize=(8.4, 6.4), constrained_layout=True)
    peak = max(float(matrix.max()) if matrix.size else 0.0, 1.0)
    image = axis.imshow(matrix, cmap="Blues", vmin=0.0, vmax=peak, aspect="equal")
    axis.set_xticks(np.arange(len(predicted_labels)))
    axis.set_yticks(np.arange(len(true_labels)))
    axis.set_xticklabels([str(int(label)) for label in predicted_labels])
    axis.set_yticklabels([str(int(label)) for label in true_labels])
    axis.set_xlabel("预测模态数")
    axis.set_ylabel("真实模态数")
    axis.set_title(title)
    axis.set_xticks(np.arange(-0.5, len(predicted_labels), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(true_labels), 1), minor=True)
    axis.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    axis.tick_params(which="minor", bottom=False, left=False)
    bar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="样本数")
    bar.ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    for row in range(matrix.shape[0]):
        row_total = float(matrix[row].sum())
        for column in range(matrix.shape[1]):
            value = float(matrix[row, column])
            shown = (
                "0" if row_total <= 0.0 else f"{int(value)}\n{value / row_total:.1%}"
            )
            color = _cell_text_color(image, value)
            axis.text(
                column,
                row,
                shown,
                ha="center",
                va="center",
                color=color,
                fontsize=8,
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def _use_cjk_font(pyplot: Any) -> None:
    font_file = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if Path(font_file).is_file():
        from matplotlib import font_manager

        font_manager.fontManager.addfont(font_file)
        pyplot.rcParams["font.family"] = "Noto Sans CJK JP"
    pyplot.rcParams["axes.unicode_minus"] = False


def _cell_text_color(image: Any, value: float) -> str:
    red, green, blue, _alpha = image.cmap(image.norm(value))
    luma = 0.2126 * float(red) + 0.7152 * float(green) + 0.0722 * float(blue)
    if luma < 0.45:
        return "white"
    return "#1c1c1c"

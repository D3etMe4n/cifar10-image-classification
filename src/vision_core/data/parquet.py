"""Polars-based Parquet ingestion, deterministic stratified splitting, and PyTorch Dataset."""

from __future__ import annotations

import io
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from PIL import Image
from torch.utils.data import Dataset


def extract_image_bytes(
    df: pl.DataFrame,
    image_col: str = "img",
    label_col: str = "label",
    id_col: str = "orig_idx",
) -> pl.DataFrame:
    """Normalize HF struct or flat binary image column into a canonical Polars DataFrame."""
    if label_col not in df.columns:
        raise ValueError(f"Missing label column {label_col!r} in DataFrame.")

    if "image_bytes" in df.columns and df.schema["image_bytes"] == pl.Binary:
        img_expr = pl.col("image_bytes")
        drop_cols: list[str] = []
    elif image_col in df.columns:
        dtype = df.schema[image_col]
        if isinstance(dtype, pl.Struct):
            field_names = [field.name for field in dtype.fields]
            if "bytes" not in field_names:
                raise ValueError(
                    f"Struct column {image_col!r} does not contain a 'bytes' field: {field_names}"
                )
            img_expr = pl.col(image_col).struct.field("bytes").cast(pl.Binary).alias("image_bytes")
        elif dtype == pl.Binary:
            img_expr = pl.col(image_col).cast(pl.Binary).alias("image_bytes")
        else:
            raise TypeError(
                f"Unsupported dtype {dtype!r} for image column {image_col!r}; "
                "expected Struct({'bytes': Binary, ...}) or Binary."
            )
        drop_cols = [image_col] if image_col != "image_bytes" else []
    else:
        raise ValueError(f"Missing image column {image_col!r} (and 'image_bytes') in DataFrame.")

    normalized = df.with_columns(
        img_expr,
        pl.col(label_col).cast(pl.Int64).alias(label_col),
    )
    if drop_cols:
        normalized = normalized.drop(drop_cols)

    if id_col not in normalized.columns:
        normalized = normalized.with_row_index(name=id_col).with_columns(
            pl.col(id_col).cast(pl.Int64)
        )
    else:
        normalized = normalized.with_columns(pl.col(id_col).cast(pl.Int64))

    canonical = [id_col, label_col, "image_bytes"]
    extra = [col for col in normalized.columns if col not in canonical]
    return normalized.select([*canonical, *extra])


def load_parquet_files(paths: Sequence[Path | str]) -> pl.DataFrame:
    """Read and vertically concatenate one or more Parquet files using Polars."""
    if not paths:
        raise ValueError("paths must contain at least one Parquet file path.")

    frames: list[pl.DataFrame] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Parquet file not found: {path}")
        frames.append(pl.read_parquet(path))

    if len(frames) == 1:
        return frames[0]
    return pl.concat(frames, how="vertical")


def _allocate_stratified_counts(
    class_counts: Sequence[tuple[int, int]],
    target_total: int,
) -> dict[int, int]:
    """Allocate per-class integer counts via deterministic largest-remainder rounding."""
    total_rows = sum(count for _, count in class_counts)
    if target_total < 0 or target_total > total_rows:
        raise ValueError(f"target_total={target_total} out of bounds [0, {total_rows}].")
    if total_rows == 0 or target_total == 0:
        return {label: 0 for label, _ in class_counts}

    exact_shares = [
        (label, count, count * (target_total / total_rows)) for label, count in class_counts
    ]
    allocations: dict[int, int] = {
        label: min(count, int(math.floor(exact))) for label, count, exact in exact_shares
    }

    remainder = target_total - sum(allocations.values())
    if remainder > 0:
        candidates = [
            (exact - allocations[label], -label, label)
            for label, count, exact in exact_shares
            if allocations[label] < count
        ]
        candidates.sort(reverse=True)
        for _, _, label in candidates[:remainder]:
            allocations[label] += 1

    return allocations


def _select_stratified_indices(
    df: pl.DataFrame,
    target_total: int,
    seed: int,
    label_col: str,
    id_col: str,
) -> tuple[pl.DataFrame, list[int]]:
    """Sort df deterministically and return (sorted_df, selected_row_positions)."""
    sorted_df = df.sort([label_col, id_col])
    counts_df = sorted_df.group_by(label_col, maintain_order=True).len(name="count").sort(label_col)
    class_counts = [(int(row[0]), int(row[1])) for row in counts_df.iter_rows()]
    allocations = _allocate_stratified_counts(class_counts, target_total)

    rng = np.random.default_rng(seed)
    labels_arr = sorted_df[label_col].to_numpy()
    selected_positions: list[int] = []

    start = 0
    for label, count in class_counts:
        end = start + count
        # Verify contiguous block invariant after sorting by (label_col, id_col).
        if int(labels_arr[start]) != label:
            raise RuntimeError("Unexpected label ordering during stratified selection.")
        k = allocations[label]
        perm = rng.permutation(count)
        chosen = np.sort(perm[:k]) + start
        selected_positions.extend(int(pos) for pos in chosen)
        start = end

    return sorted_df, selected_positions


def stratified_train_val_split(
    df: pl.DataFrame,
    val_size: int | float,
    seed: int = 42,
    label_col: str = "label",
    id_col: str = "orig_idx",
) -> pl.DataFrame:
    """Perform a deterministic stratified train/val split and return a manifest DataFrame."""
    if df.is_empty():
        raise ValueError("Cannot split an empty DataFrame.")
    for col in (label_col, id_col):
        if col not in df.columns:
            raise ValueError(f"Missing required column {col!r} in DataFrame.")
    if df[id_col].n_unique() != df.height:
        raise ValueError(f"Column {id_col!r} must contain unique row identifiers.")

    if isinstance(val_size, bool):
        raise TypeError("val_size cannot be a bool; provide int count or float fraction.")
    if isinstance(val_size, float):
        if not (0.0 < val_size < 1.0):
            raise ValueError(f"Float val_size must be in (0.0, 1.0), got {val_size}.")
        total_val = round(df.height * val_size)
    elif isinstance(val_size, int):
        total_val = val_size
    else:
        raise TypeError(f"val_size must be int or float, got {type(val_size).__name__}.")

    if total_val <= 0 or total_val >= df.height:
        raise ValueError(
            f"Resolved val_size={total_val} must be strictly between 0 and {df.height}."
        )

    sorted_df, val_positions = _select_stratified_indices(
        df=df,
        target_total=total_val,
        seed=seed,
        label_col=label_col,
        id_col=id_col,
    )
    split_labels = np.full(sorted_df.height, "train", dtype=object)
    split_labels[val_positions] = "val"

    manifest = sorted_df.select(
        pl.col(id_col).cast(pl.Int64),
        pl.col(label_col).cast(pl.Int64),
    ).with_columns(pl.Series("split", split_labels.tolist(), dtype=pl.String))

    return manifest.sort(id_col)


def stratified_subsample(
    df: pl.DataFrame,
    max_samples: int,
    seed: int = 42,
    label_col: str = "label",
    id_col: str = "orig_idx",
) -> pl.DataFrame:
    """Deterministically subsample up to max_samples rows while preserving class balance."""
    if max_samples < 1:
        raise ValueError(f"max_samples must be >= 1, got {max_samples}.")
    if df.height <= max_samples:
        return df
    for col in (label_col, id_col):
        if col not in df.columns:
            raise ValueError(f"Missing required column {col!r} in DataFrame.")

    sorted_df, chosen_positions = _select_stratified_indices(
        df=df,
        target_total=max_samples,
        seed=seed,
        label_col=label_col,
        id_col=id_col,
    )
    return sorted_df[chosen_positions].sort(id_col)


def save_split_manifest(manifest: pl.DataFrame, path: Path | str) -> Path:
    """Persist a split manifest DataFrame to Parquet."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_parquet(target)
    return target


def load_split_manifest(path: Path | str) -> pl.DataFrame:
    """Load a persisted split manifest Parquet file."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Split manifest not found: {target}")
    return pl.read_parquet(target)


class PolarsImageDataset(Dataset[tuple[Any, int]]):
    """PyTorch Dataset backed by an in-memory Polars DataFrame of encoded image bytes."""

    def __init__(
        self,
        df: pl.DataFrame,
        transform: Callable[[Image.Image], Any] | None = None,
        image_col: str = "image_bytes",
        label_col: str = "label",
        id_col: str = "orig_idx",
    ) -> None:
        for col in (image_col, label_col):
            if col not in df.columns:
                raise ValueError(f"Missing required column {col!r} in dataset DataFrame.")

        self.transform = transform
        self._images: list[bytes] = [bytes(raw) for raw in df[image_col].to_list()]
        self._labels: list[int] = [int(lbl) for lbl in df[label_col].to_list()]
        if id_col in df.columns:
            self._ids: list[int] = [int(idx) for idx in df[id_col].to_list()]
        else:
            self._ids = list(range(len(self._labels)))

    @property
    def labels(self) -> list[int]:
        """Return integer labels aligned with dataset indices."""
        return self._labels

    @property
    def ids(self) -> list[int]:
        """Return original sample IDs aligned with dataset indices."""
        return self._ids

    def __len__(self) -> int:
        return len(self._labels)

    def get_raw_image(self, idx: int) -> Image.Image:
        """Decode and return the sample as an RGB PIL Image without transforms."""
        with Image.open(io.BytesIO(self._images[idx])) as img:
            return img.convert("RGB")

    def get_row_meta(self, idx: int) -> dict[str, Any]:
        """Return dataset index, original sample ID, and integer label."""
        return {
            "idx": idx,
            "orig_idx": self._ids[idx],
            "label": self._labels[idx],
        }

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        image = self.get_raw_image(idx)
        output = self.transform(image) if self.transform is not None else image
        return output, self._labels[idx]

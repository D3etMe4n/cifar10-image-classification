"""Polars-based exploratory data analysis (EDA) summary computation."""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
from PIL import Image


@dataclass(frozen=True)
class EDASummary:
    """Structured Polars tables summarizing split counts, class balance, and pixel stats."""

    split_counts: pl.DataFrame
    class_distribution: pl.DataFrame
    image_stats: pl.DataFrame


def compute_eda_summary(
    splits: dict[str, pl.DataFrame],
    class_names: Sequence[str],
    sample_pixel_limit: int = 1000,
    seed: int = 42,
    image_col: str = "image_bytes",
    label_col: str = "label",
) -> EDASummary:
    """Compute split counts, per-class distribution, and sampled image/pixel statistics."""
    if not splits:
        raise ValueError("splits dictionary must contain at least one split.")
    if not class_names:
        raise ValueError("class_names must be non-empty.")

    split_count_rows: list[dict[str, object]] = []
    class_dist_frames: list[pl.DataFrame] = []

    class_ref = pl.DataFrame(
        {
            "label": list(range(len(class_names))),
            "class_name": list(class_names),
        },
        schema={"label": pl.Int64, "class_name": pl.String},
    )

    for split_name, df in splits.items():
        total = df.height
        split_count_rows.append({"split": split_name, "total_images": total})

        grouped = (
            df.select(pl.col(label_col).cast(pl.Int64).alias("label"))
            .group_by("label")
            .len(name="count")
        )
        dist = (
            class_ref.join(grouped, on="label", how="left")
            .with_columns(
                pl.lit(split_name).alias("split"),
                pl.col("count").fill_null(0).cast(pl.Int64),
            )
            .with_columns(
                (
                    pl.col("count").cast(pl.Float64) / max(1, total) if total > 0 else pl.lit(0.0)
                ).alias("ratio")
            )
            .select(["split", "label", "class_name", "count", "ratio"])
            .sort("label")
        )
        class_dist_frames.append(dist)

    split_counts = pl.DataFrame(
        split_count_rows,
        schema={"split": pl.String, "total_images": pl.Int64},
    )
    class_distribution = pl.concat(class_dist_frames, how="vertical")

    ref_df = splits["train"] if "train" in splits else next(iter(splits.values()))
    if image_col not in ref_df.columns:
        raise ValueError(f"Missing image column {image_col!r} in reference split.")

    n_avail = ref_df.height
    n_sample = min(sample_pixel_limit, n_avail)
    rng = np.random.default_rng(seed)
    sample_indices = np.sort(rng.choice(n_avail, size=n_sample, replace=False)).tolist()

    raw_bytes = ref_df[image_col].to_list()
    widths: set[int] = set()
    heights: set[int] = set()
    modes: set[str] = set()
    dtypes: set[str] = set()
    pixel_min = 255
    pixel_max = 0

    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    total_pixels = 0

    for idx in sample_indices:
        with Image.open(io.BytesIO(bytes(raw_bytes[idx]))) as img:
            modes.add(img.mode)
            rgb = img.convert("RGB")
            arr = np.asarray(rgb)
        h, w, _ = arr.shape
        widths.add(int(w))
        heights.add(int(h))
        dtypes.add(str(arr.dtype))
        pixel_min = min(pixel_min, int(arr.min()))
        pixel_max = max(pixel_max, int(arr.max()))

        arr_float = arr.astype(np.float64) / 255.0
        channel_sum += arr_float.sum(axis=(0, 1))
        channel_sq_sum += (arr_float * arr_float).sum(axis=(0, 1))
        total_pixels += h * w

    if total_pixels > 0:
        mean_rgb = channel_sum / total_pixels
        var_rgb = np.maximum(0.0, (channel_sq_sum / total_pixels) - (mean_rgb * mean_rgb))
        std_rgb = np.sqrt(var_rgb)
    else:
        mean_rgb = np.zeros(3, dtype=np.float64)
        std_rgb = np.zeros(3, dtype=np.float64)
        pixel_min = 0
        pixel_max = 0

    image_stats = pl.DataFrame(
        {
            "sample_count": [n_sample],
            "widths": [sorted(widths)],
            "heights": [sorted(heights)],
            "modes": [sorted(modes)],
            "dtype": [", ".join(sorted(dtypes)) if dtypes else "unknown"],
            "pixel_min": [pixel_min],
            "pixel_max": [pixel_max],
            "mean_rgb": [[round(float(x), 4) for x in mean_rgb]],
            "std_rgb": [[round(float(x), 4) for x in std_rgb]],
        }
    )

    return EDASummary(
        split_counts=split_counts,
        class_distribution=class_distribution,
        image_stats=image_stats,
    )

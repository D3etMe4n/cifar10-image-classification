"""Unit tests for vision_core.data.parquet and vision_core.data.eda."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from PIL import Image
from torchvision import transforms

from tests.conftest import TEST_CLASS_NAMES, build_synthetic_df
from vision_core.data import (
    PolarsImageDataset,
    compute_eda_summary,
    extract_image_bytes,
    load_parquet_files,
    load_split_manifest,
    save_split_manifest,
    stratified_subsample,
    stratified_train_val_split,
)


def test_load_and_extract_image_bytes_struct_and_flat(
    synthetic_parquet_paths: dict[str, Path],
) -> None:
    """Both HF struct and flat Binary Parquet files normalize cleanly."""
    struct_raw = load_parquet_files([synthetic_parquet_paths["struct"]])
    struct_norm = extract_image_bytes(struct_raw)
    assert struct_norm.columns[:3] == ["orig_idx", "label", "image_bytes"]
    assert struct_norm.schema["orig_idx"] == pl.Int64
    assert struct_norm.schema["label"] == pl.Int64
    assert struct_norm.schema["image_bytes"] == pl.Binary
    assert struct_norm.height == 24

    # Re-running extract_image_bytes on already normalized DataFrame stays idempotent.
    struct_again = extract_image_bytes(struct_norm)
    assert struct_again.equals(struct_norm)

    flat_raw = load_parquet_files([synthetic_parquet_paths["flat"]])
    flat_norm = extract_image_bytes(flat_raw)
    assert flat_norm.height == 16
    assert flat_norm.schema["image_bytes"] == pl.Binary

    concat_raw = load_parquet_files(
        [synthetic_parquet_paths["flat"], synthetic_parquet_paths["flat"]]
    )
    assert concat_raw.height == 32


def test_stratified_train_val_split_determinism_and_manifest_roundtrip(tmp_path: Path) -> None:
    """Stratified split yields exact per-class counts, zero overlap, and row-order invariance."""
    df = extract_image_bytes(build_synthetic_df(num_classes=4, samples_per_class=10))

    manifest_int = stratified_train_val_split(df, val_size=8, seed=42)
    manifest_float = stratified_train_val_split(df, val_size=0.2, seed=42)
    assert manifest_int.equals(manifest_float)

    train_ids = set(manifest_int.filter(pl.col("split") == "train")["orig_idx"].to_list())
    val_ids = set(manifest_int.filter(pl.col("split") == "val")["orig_idx"].to_list())
    assert len(train_ids) == 32
    assert len(val_ids) == 8
    assert train_ids.isdisjoint(val_ids)
    assert train_ids | val_ids == set(df["orig_idx"].to_list())

    val_per_class = (
        manifest_int.filter(pl.col("split") == "val")
        .group_by("label")
        .len()
        .sort("label")["len"]
        .to_list()
    )
    assert val_per_class == [2, 2, 2, 2]

    # Row-order invariance: shuffled input produces identical manifest.
    shuffled = df.sample(fraction=1.0, shuffle=True, seed=999)
    manifest_shuffled = stratified_train_val_split(shuffled, val_size=8, seed=42)
    assert manifest_shuffled.equals(manifest_int)

    manifest_path = save_split_manifest(manifest_int, tmp_path / "splits" / "manifest.parquet")
    loaded = load_split_manifest(manifest_path)
    assert loaded.equals(manifest_int)

    with pytest.raises(TypeError, match="bool"):
        stratified_train_val_split(df, val_size=True)
    with pytest.raises(ValueError):
        stratified_train_val_split(df, val_size=0)
    with pytest.raises(ValueError):
        stratified_train_val_split(df, val_size=df.height)


def test_stratified_subsample() -> None:
    """stratified_subsample preserves class proportions deterministically."""
    df = extract_image_bytes(build_synthetic_df(num_classes=4, samples_per_class=10))
    sub_a = stratified_subsample(df, max_samples=12, seed=42)
    sub_b = stratified_subsample(df, max_samples=12, seed=42)
    assert sub_a.equals(sub_b)
    assert sub_a.height == 12
    counts = sub_a.group_by("label").len().sort("label")["len"].to_list()
    assert counts == [3, 3, 3, 3]
    assert stratified_subsample(df, max_samples=100, seed=42).height == 40


def test_polars_image_dataset_rgb_conversion_and_transforms() -> None:
    """PolarsImageDataset decodes grayscale/RGB bytes to RGB and applies transforms."""
    df = extract_image_bytes(
        build_synthetic_df(num_classes=4, samples_per_class=4, include_grayscale=True)
    )
    raw_ds = PolarsImageDataset(df)
    assert len(raw_ds) == 16
    img0, lbl0 = raw_ds[0]
    assert isinstance(img0, Image.Image)
    assert img0.mode == "RGB"
    assert lbl0 == 0
    assert raw_ds.get_row_meta(0) == {"idx": 0, "orig_idx": 0, "label": 0}

    tf = transforms.Compose([transforms.Resize((24, 24)), transforms.ToTensor()])
    tensor_ds = PolarsImageDataset(df, transform=tf)
    tensor_img, _ = tensor_ds[0]
    assert isinstance(tensor_img, torch.Tensor)
    assert tensor_img.shape == (3, 24, 24)


def test_compute_eda_summary() -> None:
    """compute_eda_summary returns accurate split, class distribution, and pixel stats."""
    full_df = extract_image_bytes(
        build_synthetic_df(
            num_classes=4,
            samples_per_class=5,
            size=(16, 16),
            include_grayscale=True,
        )
    )
    manifest = stratified_train_val_split(full_df, val_size=4, seed=42)
    train_df = full_df.join(
        manifest.filter(pl.col("split") == "train").select("orig_idx"),
        on="orig_idx",
        how="inner",
    )
    val_df = full_df.join(
        manifest.filter(pl.col("split") == "val").select("orig_idx"),
        on="orig_idx",
        how="inner",
    )

    summary = compute_eda_summary(
        splits={"train": train_df, "val": val_df},
        class_names=TEST_CLASS_NAMES,
        sample_pixel_limit=10,
        seed=42,
    )
    assert summary.split_counts.to_dicts() == [
        {"split": "train", "total_images": 16},
        {"split": "val", "total_images": 4},
    ]
    assert summary.class_distribution.height == 8
    ratios = summary.class_distribution.filter(pl.col("split") == "val")["ratio"].to_list()
    assert np.allclose(ratios, [0.25, 0.25, 0.25, 0.25])

    stats_row = summary.image_stats.to_dicts()[0]
    assert stats_row["sample_count"] == 10
    assert stats_row["widths"] == [16]
    assert stats_row["heights"] == [16]
    assert stats_row["dtype"] == "uint8"
    assert 0 <= stats_row["pixel_min"] <= stats_row["pixel_max"] <= 255
    assert len(stats_row["mean_rgb"]) == 3
    assert len(stats_row["std_rgb"]) == 3

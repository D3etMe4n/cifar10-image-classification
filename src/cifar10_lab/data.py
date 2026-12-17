"""CIFAR-10 Parquet ingestion from HuggingFace, deterministic splits, and DataLoaders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import polars as pl
import torch
from huggingface_hub import HfApi, hf_hub_download
from torch.utils.data import DataLoader
from torchvision import transforms

from cifar10_lab.config import ExperimentConfig
from cifar10_lab.constants import IMAGENET_MEAN, IMAGENET_STD
from vision_core.data.parquet import (
    PolarsImageDataset,
    extract_image_bytes,
    load_parquet_files,
    load_split_manifest,
    save_split_manifest,
    stratified_subsample,
    stratified_train_val_split,
)
from vision_core.runtime import RuntimeContext, get_dataloader_kwargs


@dataclass(frozen=True)
class CIFAR10DataLoaders:
    """Bundled PyTorch datasets and DataLoaders for Train, Validation, and Test splits."""

    train_dataset: PolarsImageDataset
    val_dataset: PolarsImageDataset
    test_dataset: PolarsImageDataset
    train_loader: DataLoader[Any]
    val_loader: DataLoader[Any]
    test_loader: DataLoader[Any]


def _normalize_cifar10_frame(df: pl.DataFrame) -> pl.DataFrame:
    """Normalize raw Parquet DataFrame into canonical [orig_idx, label, image_bytes] schema."""
    if "image_bytes" in df.columns or "img" in df.columns:
        return extract_image_bytes(df, image_col="img")
    if "image" in df.columns:
        return extract_image_bytes(df, image_col="image")
    raise ValueError(
        f"Expected 'img', 'image', or 'image_bytes' column in CIFAR-10 Parquet, got {df.columns}."
    )


def _atomic_write_parquet(df: pl.DataFrame, target: Path) -> Path:
    """Write a Polars DataFrame to Parquet atomically via a temporary file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".parquet.tmp")
    df.write_parquet(tmp_path)
    tmp_path.replace(target)
    return target


def download_and_cache_cifar10_parquet(
    raw_dir: Path | str,
    repo_id: str = "uoft-cs/cifar10",
    force: bool = False,
) -> tuple[Path, Path]:
    """Download uoft-cs/cifar10 Parquet shards if missing and cache train/test Parquet locally."""
    raw_path = Path(raw_dir)
    train_out = raw_path / "train.parquet"
    test_out = raw_path / "test.parquet"

    if not force and train_out.is_file() and test_out.is_file():
        return train_out, test_out

    api = HfApi()
    repo_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    parquet_files = sorted(f for f in repo_files if f.endswith(".parquet"))

    train_shards = [f for f in parquet_files if PurePosixPath(f).name.startswith("train")]
    test_shards = [f for f in parquet_files if PurePosixPath(f).name.startswith("test")]
    if not train_shards or not test_shards:
        raise RuntimeError(
            f"Could not locate train/test Parquet shards in {repo_id!r}; found: {parquet_files}."
        )

    train_local = [
        Path(hf_hub_download(repo_id=repo_id, filename=fname, repo_type="dataset"))
        for fname in train_shards
    ]
    test_local = [
        Path(hf_hub_download(repo_id=repo_id, filename=fname, repo_type="dataset"))
        for fname in test_shards
    ]

    train_df = _normalize_cifar10_frame(load_parquet_files(train_local))
    test_df = _normalize_cifar10_frame(load_parquet_files(test_local))

    _atomic_write_parquet(train_df, train_out)
    _atomic_write_parquet(test_df, test_out)
    return train_out, test_out


def get_split_manifest_path(cfg: ExperimentConfig) -> Path:
    """Return the canonical stratified split manifest Parquet path for the configured seed."""
    return cfg.paths.splits_dir / f"cifar10_split_seed{cfg.seed}.parquet"


def prepare_cifar10_splits(
    cfg: ExperimentConfig,
    force: bool = False,
) -> dict[str, pl.DataFrame]:
    """Load cached CIFAR-10 Parquet data, build/reuse canonical split, and apply optional caps."""
    train_path, test_path = download_and_cache_cifar10_parquet(
        raw_dir=cfg.paths.raw_data_dir,
        repo_id=cfg.data.repo_id,
        force=force,
    )

    raw_train_df = _normalize_cifar10_frame(pl.read_parquet(train_path))
    test_df = _normalize_cifar10_frame(pl.read_parquet(test_path)).sort("orig_idx")

    manifest_path = get_split_manifest_path(cfg)
    if not force and manifest_path.is_file():
        manifest = load_split_manifest(manifest_path)
        if manifest.height != raw_train_df.height:
            raise ValueError(
                f"Split manifest {manifest_path} has {manifest.height} rows, but "
                f"{train_path} has {raw_train_df.height} rows. Re-run with force=True (--force)."
            )
    else:
        manifest = stratified_train_val_split(
            raw_train_df,
            val_size=cfg.data.val_size,
            seed=cfg.seed,
            label_col="label",
            id_col="orig_idx",
        )
        save_split_manifest(manifest, manifest_path)

    train_ids = manifest.filter(pl.col("split") == "train").select("orig_idx")
    val_ids = manifest.filter(pl.col("split") == "val").select("orig_idx")

    train_df = raw_train_df.join(train_ids, on="orig_idx", how="semi").sort("orig_idx")
    val_df = raw_train_df.join(val_ids, on="orig_idx", how="semi").sort("orig_idx")

    # Apply deterministic stratified subsampling only after loading the canonical split.
    if cfg.data.max_train_samples is not None:
        train_df = stratified_subsample(train_df, cfg.data.max_train_samples, seed=cfg.seed)
    if cfg.data.max_val_samples is not None:
        val_df = stratified_subsample(val_df, cfg.data.max_val_samples, seed=cfg.seed + 1)
    if cfg.data.max_test_samples is not None:
        test_df = stratified_subsample(test_df, cfg.data.max_test_samples, seed=cfg.seed + 2)

    return {"train": train_df, "val": val_df, "test": test_df}


def build_transforms(image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    """Build Train (augmented) and Eval (deterministic) torchvision transform pipelines."""
    if image_size < 16:
        raise ValueError(f"image_size must be >= 16, got {image_size}.")

    crop_padding = max(4, image_size // 8)
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomCrop(image_size, padding=crop_padding, padding_mode="reflect"),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            normalize,
        ]
    )

    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )

    return train_tf, eval_tf


def build_dataloaders(
    splits: dict[str, pl.DataFrame],
    cfg: ExperimentConfig,
    runtime: RuntimeContext,
) -> CIFAR10DataLoaders:
    """Construct PolarsImageDatasets and device-configured PyTorch DataLoaders."""
    train_tf, eval_tf = build_transforms(cfg.data.image_size)

    train_dataset = PolarsImageDataset(splits["train"], transform=train_tf)
    val_dataset = PolarsImageDataset(splits["val"], transform=eval_tf)
    test_dataset = PolarsImageDataset(splits["test"], transform=eval_tf)

    dl_kwargs = get_dataloader_kwargs(runtime.device, num_workers=cfg.data.num_workers)
    train_generator = torch.Generator().manual_seed(cfg.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        generator=train_generator,
        **dl_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        **dl_kwargs,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        **dl_kwargs,
    )

    return CIFAR10DataLoaders(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
    )

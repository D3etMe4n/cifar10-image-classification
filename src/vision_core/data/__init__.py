"""Polars Parquet data ingestion, stratified splitting, and EDA utilities."""

from vision_core.data.eda import EDASummary, compute_eda_summary
from vision_core.data.parquet import (
    PolarsImageDataset,
    extract_image_bytes,
    load_parquet_files,
    load_split_manifest,
    save_split_manifest,
    stratified_subsample,
    stratified_train_val_split,
)

__all__ = [
    "EDASummary",
    "PolarsImageDataset",
    "compute_eda_summary",
    "extract_image_bytes",
    "load_parquet_files",
    "load_split_manifest",
    "save_split_manifest",
    "stratified_subsample",
    "stratified_train_val_split",
]

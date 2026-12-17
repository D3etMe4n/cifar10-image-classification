"""Shared fixtures and synthetic offline Parquet/image generators for vision_core tests."""

from __future__ import annotations

import io
from pathlib import Path

import polars as pl
import pytest
from PIL import Image

from vision_core.runtime import RuntimeContext, build_runtime_context

TEST_CLASS_NAMES = ("class_a", "class_b", "class_c", "class_d")


def make_png_bytes(
    rgb: tuple[int, int, int] = (120, 60, 200),
    size: tuple[int, int] = (16, 16),
    mode: str = "RGB",
) -> bytes:
    """Create deterministic in-memory PNG bytes for synthetic image tests."""
    buf = io.BytesIO()
    if mode == "L":
        gray = int(sum(rgb) / 3)
        img = Image.new("L", size, color=gray)
    else:
        img = Image.new("RGB", size, color=rgb)
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_synthetic_df(
    num_classes: int = 4,
    samples_per_class: int = 6,
    size: tuple[int, int] = (16, 16),
    struct_format: bool = True,
    include_grayscale: bool = False,
) -> pl.DataFrame:
    """Build a synthetic Polars DataFrame mimicking HuggingFace or flat Parquet schemas."""
    palette = [
        (220, 30, 30),
        (30, 200, 40),
        (30, 50, 230),
        (230, 200, 20),
    ]
    img_entries: list[object] = []
    labels: list[int] = []
    row_counter = 0

    for label in range(num_classes):
        base_color = palette[label % len(palette)]
        for sample_idx in range(samples_per_class):
            r = min(255, base_color[0] + sample_idx * 3)
            g = min(255, base_color[1] + sample_idx * 2)
            b = min(255, base_color[2] + sample_idx)
            mode = "L" if (include_grayscale and row_counter % 5 == 0) else "RGB"
            raw = make_png_bytes((r, g, b), size=size, mode=mode)
            if struct_format:
                img_entries.append({"bytes": raw, "path": f"img_{row_counter}.png"})
            else:
                img_entries.append(raw)
            labels.append(label)
            row_counter += 1

    if struct_format:
        return pl.DataFrame(
            {"img": img_entries, "label": labels},
            schema={
                "img": pl.Struct({"bytes": pl.Binary, "path": pl.String}),
                "label": pl.Int64,
            },
        )
    return pl.DataFrame(
        {"img": img_entries, "label": labels},
        schema={"img": pl.Binary, "label": pl.Int64},
    )


@pytest.fixture
def cpu_runtime() -> RuntimeContext:
    """Provide a deterministic CPU RuntimeContext for offline unit tests."""
    return build_runtime_context(device_pref="cpu", seed=42, use_amp=False)


@pytest.fixture
def synthetic_parquet_paths(tmp_path: Path) -> dict[str, Path]:
    """Write synthetic HF-struct and flat-binary Parquet files in tmp_path."""
    struct_df = build_synthetic_df(
        num_classes=4,
        samples_per_class=6,
        struct_format=True,
        include_grayscale=True,
    )
    flat_df = build_synthetic_df(
        num_classes=4,
        samples_per_class=4,
        struct_format=False,
    )
    struct_path = tmp_path / "train_struct.parquet"
    flat_path = tmp_path / "test_flat.parquet"
    struct_df.write_parquet(struct_path)
    flat_df.write_parquet(flat_path)
    return {"struct": struct_path, "flat": flat_path}

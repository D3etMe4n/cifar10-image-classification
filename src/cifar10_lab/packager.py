"""Submission ZIP validation and packaging matching assignment section 9 rules."""

from __future__ import annotations

import re
import unicodedata
import zipfile
from pathlib import Path

ARCHIVE_ROOT = "CIFAR10_Assignment"
REQUIRED_RESULT_FILES: tuple[str, ...] = (
    "metrics.csv",
    "learning_curves.png",
    "confusion_matrices.png",
)


def sanitize_student_name(student_name: str) -> str:
    """Normalize a student name into a filesystem-safe ASCII identifier."""
    # NFKD does not decompose Vietnamese stroke-d (Đ/đ); map explicitly first.
    replaced = student_name.strip().replace("Đ", "D").replace("đ", "d")
    normalized = unicodedata.normalize("NFKD", replaced)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", ascii_only)
    collapsed = re.sub(r"_+", "_", cleaned).strip("_")
    if not collapsed:
        raise ValueError("student_name must contain at least one alphanumeric character.")
    return collapsed


def package_submission(
    student_name: str,
    notebook_path: Path | str = Path("notebooks/CIFAR10_Assignment.ipynb"),
    results_dir: Path | str = Path("results"),
    report_pdf: Path | str = Path("report/report.pdf"),
    output_dir: Path | str = Path("dist"),
    allow_missing_report: bool = False,
) -> Path:
    """Validate mandatory submission files and archive them into CIFAR10_Assignment_<Name>.zip."""
    safe_name = sanitize_student_name(student_name)

    nb_file = Path(notebook_path)
    res_dir = Path(results_dir)
    rep_file = Path(report_pdf)
    out_dir = Path(output_dir)

    candidates: list[tuple[Path, str]] = [
        (nb_file, f"{ARCHIVE_ROOT}/CIFAR10_Assignment.ipynb"),
        *((res_dir / fname, f"{ARCHIVE_ROOT}/results/{fname}") for fname in REQUIRED_RESULT_FILES),
    ]

    missing: list[Path] = [src for src, _ in candidates if not src.is_file()]
    files_to_pack: list[tuple[Path, str]] = [(src, arc) for src, arc in candidates if src.is_file()]

    if rep_file.is_file():
        files_to_pack.append((rep_file, f"{ARCHIVE_ROOT}/report.pdf"))
    elif not allow_missing_report:
        missing.append(rep_file)

    if missing:
        missing_str = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing required submission file(s): {missing_str}")

    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"CIFAR10_Assignment_{safe_name}.zip"

    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src_path, arcname in sorted(files_to_pack, key=lambda item: item[1]):
            zf.write(src_path, arcname=arcname)

    return zip_path

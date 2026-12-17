"""Tests for submission validation, ZIP packaging, and CLI pack command."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cifar10_lab.cli import app
from cifar10_lab.packager import package_submission, sanitize_student_name


def _create_dummy_submission_inputs(base_dir: Path, include_report: bool = True) -> dict[str, Path]:
    notebook = base_dir / "notebooks" / "CIFAR10_Assignment.ipynb"
    results = base_dir / "results"
    report = base_dir / "report" / "report.pdf"
    dist = base_dir / "dist"

    notebook.parent.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)

    notebook.write_text('{"cells": []}', encoding="utf-8")
    (results / "metrics.csv").write_text("model_name,test_accuracy\ncustom_cnn,0.8\n", "utf-8")
    (results / "learning_curves.png").write_bytes(b"PNG-CURVES")
    (results / "confusion_matrices.png").write_bytes(b"PNG-CM")
    if include_report:
        report.write_bytes(b"%PDF-1.4\ndummy")

    return {
        "notebook": notebook,
        "results": results,
        "report": report,
        "dist": dist,
    }


def test_sanitize_student_name() -> None:
    assert sanitize_student_name("NguyenVanA") == "NguyenVanA"
    assert sanitize_student_name("  Nguyễn Văn Đạt  ") == "Nguyen_Van_Dat"
    assert sanitize_student_name("Tran-Minh/Khang 2026!") == "Tran_Minh_Khang_2026"

    with pytest.raises(ValueError, match="alphanumeric"):
        sanitize_student_name("   ---   ")


def test_package_submission_complete_archive(tmp_path: Path) -> None:
    paths = _create_dummy_submission_inputs(tmp_path, include_report=True)
    zip_path = package_submission(
        student_name="NguyenVanA",
        notebook_path=paths["notebook"],
        results_dir=paths["results"],
        report_pdf=paths["report"],
        output_dir=paths["dist"],
    )

    assert zip_path == paths["dist"] / "CIFAR10_Assignment_NguyenVanA.zip"
    assert zip_path.is_file()

    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.namelist() == [
            "CIFAR10_Assignment/CIFAR10_Assignment.ipynb",
            "CIFAR10_Assignment/report.pdf",
            "CIFAR10_Assignment/results/confusion_matrices.png",
            "CIFAR10_Assignment/results/learning_curves.png",
            "CIFAR10_Assignment/results/metrics.csv",
        ]
        assert zf.read("CIFAR10_Assignment/results/learning_curves.png") == b"PNG-CURVES"
        assert zf.read("CIFAR10_Assignment/report.pdf") == b"%PDF-1.4\ndummy"


def test_package_submission_missing_report_behavior(tmp_path: Path) -> None:
    paths = _create_dummy_submission_inputs(tmp_path, include_report=False)

    with pytest.raises(FileNotFoundError, match="report.pdf"):
        package_submission(
            student_name="NguyenVanA",
            notebook_path=paths["notebook"],
            results_dir=paths["results"],
            report_pdf=paths["report"],
            output_dir=paths["dist"],
            allow_missing_report=False,
        )

    zip_path = package_submission(
        student_name="NguyenVanA",
        notebook_path=paths["notebook"],
        results_dir=paths["results"],
        report_pdf=paths["report"],
        output_dir=paths["dist"],
        allow_missing_report=True,
    )
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.namelist() == [
            "CIFAR10_Assignment/CIFAR10_Assignment.ipynb",
            "CIFAR10_Assignment/results/confusion_matrices.png",
            "CIFAR10_Assignment/results/learning_curves.png",
            "CIFAR10_Assignment/results/metrics.csv",
        ]


def test_package_submission_missing_required_files_raises(tmp_path: Path) -> None:
    paths = _create_dummy_submission_inputs(tmp_path, include_report=False)
    (paths["results"] / "metrics.csv").unlink()
    paths["notebook"].unlink()

    with pytest.raises(FileNotFoundError) as exc_info:
        package_submission(
            student_name="NguyenVanA",
            notebook_path=paths["notebook"],
            results_dir=paths["results"],
            report_pdf=paths["report"],
            output_dir=paths["dist"],
            allow_missing_report=True,
        )

    msg = str(exc_info.value)
    assert "CIFAR10_Assignment.ipynb" in msg
    assert "metrics.csv" in msg


def test_cli_pack_success_and_failure(tmp_path: Path) -> None:
    runner = CliRunner()
    paths = _create_dummy_submission_inputs(tmp_path, include_report=True)

    ok_res = runner.invoke(
        app,
        [
            "pack",
            "--name",
            "Nguyễn Văn An",
            "--notebook",
            str(paths["notebook"]),
            "--results-dir",
            str(paths["results"]),
            "--report",
            str(paths["report"]),
            "--output-dir",
            str(paths["dist"]),
        ],
    )
    assert ok_res.exit_code == 0, ok_res.output
    expected_zip = paths["dist"] / "CIFAR10_Assignment_Nguyen_Van_An.zip"
    assert expected_zip.is_file()

    (paths["results"] / "confusion_matrices.png").unlink()
    fail_res = runner.invoke(
        app,
        [
            "pack",
            "--name",
            "NguyenVanAn",
            "--notebook",
            str(paths["notebook"]),
            "--results-dir",
            str(paths["results"]),
            "--report",
            str(paths["report"]),
            "--output-dir",
            str(paths["dist"]),
        ],
    )
    assert fail_res.exit_code == 1
    assert "Error:" in fail_res.output

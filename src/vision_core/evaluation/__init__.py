"""Exact test-set evaluation metrics and error-analysis utilities."""

from vision_core.evaluation.metrics import (
    EvaluationResult,
    evaluate_classifier,
    extract_misclassified,
    top_confused_pairs,
)

__all__ = [
    "EvaluationResult",
    "evaluate_classifier",
    "extract_misclassified",
    "top_confused_pairs",
]

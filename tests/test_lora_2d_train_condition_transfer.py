from __future__ import annotations

from pathlib import Path

from scripts.finetuning import analyze_lora_2d_train_condition_transfer as analysis
from scripts.finetuning import evaluate_lora_2d_transfer as evaluator


def test_complete_transfer_matrix_has_three_lora_training_conditions() -> None:
    keys = [method.key for method in analysis.METHODS]
    assert keys == [
        "raw",
        "lora_train_d0",
        "lora_train_d1",
        "lora_train_d2",
    ]


def test_two_distractor_evaluator_labels_training_condition() -> None:
    assert evaluator.METHOD == "lora_train_d2"
    assert evaluator.METHOD_VERSION == "two-distractor-lora-frozen-transfer-v1"


def test_complete_transfer_analysis_is_pdf_only() -> None:
    source = Path(analysis.__file__).read_text(encoding="utf-8")
    assert ".png" not in source.lower()
    assert source.count(".pdf") == 3

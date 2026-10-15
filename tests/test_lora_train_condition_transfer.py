from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.finetuning import analyze_lora_train_condition_transfer as analysis


def test_holm_adjustment_for_two_primary_model_contrasts() -> None:
    adjusted = analysis.holm_adjusted_pvalues([0.01, 0.04])
    assert adjusted == pytest.approx([0.02, 0.04])


def test_method_summary_reports_directional_errors() -> None:
    rows = [
        {"true_answer": 2, "predicted_answer": 2, "correct": 1},
        {"true_answer": 3, "predicted_answer": 5, "correct": 0},
        {"true_answer": 4, "predicted_answer": 3, "correct": 0},
        {"true_answer": 5, "predicted_answer": None, "correct": 0},
    ]
    indices = np.tile(np.arange(4), (10, 1))
    summary = analysis.summarize_method(rows, indices)
    assert summary["accuracy"] == pytest.approx(0.25)
    assert summary["n_unparsed"] == 1
    assert summary["mae"] == pytest.approx(1.0)
    assert summary["mean_signed_error"] == pytest.approx(1.0 / 3.0)
    assert summary["overcount_fraction"] == pytest.approx(1.0 / 3.0)
    assert summary["undercount_fraction"] == pytest.approx(1.0 / 3.0)
    assert summary["off_by_one_fraction"] == pytest.approx(1.0 / 3.0)


def test_new_transfer_analysis_is_pdf_only() -> None:
    source = Path(analysis.__file__).read_text(encoding="utf-8")
    assert ".png" not in source.lower()
    assert source.count(".pdf") == 3

"""Pairing errors must fail before representation metrics are computed."""
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("representation_analysis",
    Path(__file__).resolve().parents[1]/"scripts/paper_analysis/analyze_representation_similarity.py")
ANALYSIS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYSIS)


def test_comparison_rejects_reordered_examples_and_different_inputs():
    raw = dict(model_tag="test", domain="d0", ids=["a", "b", "c", "d"],
               input_identity="prompt-hash", keys=["block_01"], shape_per_key=[4, 8],
               runtime={"dtype": "BF16"}, condition="raw")
    adapted = {**raw, "condition": "full_lora"}
    ANALYSIS.check_pair(raw, adapted)
    for changed in ({"ids": ["b", "a", "c", "d"]},
                    {"input_identity": "different-template"},
                    {"domain": "d1"}, {"model_tag": "different-base"}):
        with pytest.raises(ValueError, match="mismatch"):
            ANALYSIS.check_pair(raw, {**adapted, **changed})

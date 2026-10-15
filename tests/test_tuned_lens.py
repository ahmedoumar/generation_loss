from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from genloss.tuned_lens import (
    TunedLens,
    TunedLensConfig,
    candidate_ranks,
    forward_kl_from_log_probs,
    rank_metrics,
)


def config() -> TunedLensConfig:
    return TunedLensConfig(
        schema_version="test",
        base_model_id="toy",
        d_model=3,
        num_hidden_layers=2,
    )


def test_tuned_lens_starts_as_identity_logit_lens():
    lens = TunedLens(config(), dtype=torch.float32)
    hidden = torch.randn(4, 3)
    norm = torch.nn.Identity()
    head = torch.nn.Linear(3, 5, bias=False)
    assert torch.equal(lens.transform_hidden(hidden, 0), hidden)
    assert torch.allclose(lens.logits(hidden, 0, final_norm=norm, lm_head=head), head(hidden))
    assert all(torch.count_nonzero(module.weight) == 0 for module in lens.layer_translators)
    assert all(torch.count_nonzero(module.bias) == 0 for module in lens.layer_translators)


def test_tuned_lens_is_full_affine_residual_update():
    lens = TunedLens(config(), dtype=torch.float32)
    with torch.no_grad():
        lens[0].weight.copy_(torch.eye(3))
        lens[0].bias.copy_(torch.tensor([1.0, 2.0, 3.0]))
    hidden = torch.tensor([[2.0, 4.0, 6.0]])
    expected = 2.0 * hidden + torch.tensor([[1.0, 2.0, 3.0]])
    assert torch.equal(lens.transform_hidden(hidden, 0), expected)


def test_forward_kl_matches_definition_and_is_directional():
    teacher_logits = torch.tensor([[2.0, 0.0, -1.0]])
    student_logits = torch.tensor([[0.0, 1.0, -3.0]])
    log_p = torch.log_softmax(teacher_logits, dim=-1)
    log_q = torch.log_softmax(student_logits, dim=-1)
    expected = torch.sum(log_p.exp() * (log_p - log_q))
    observed = forward_kl_from_log_probs(log_p, student_logits)
    reverse = forward_kl_from_log_probs(log_q, teacher_logits)
    assert torch.allclose(observed, expected)
    assert not torch.allclose(observed, reverse)
    assert forward_kl_from_log_probs(log_p, teacher_logits).abs() < 1e-6


def test_rank_metrics_include_top1_top5_and_mrr():
    metrics = rank_metrics([1, 2, 5, 6])
    assert metrics["top1_accuracy"] == 0.25
    assert metrics["top5_accuracy"] == 0.75
    assert math.isclose(metrics["mean_rank"], 3.5)
    assert math.isclose(metrics["mean_reciprocal_rank"], (1 + 1 / 2 + 1 / 5 + 1 / 6) / 4)


def test_candidate_ranks_are_one_indexed_and_stable_on_ties():
    scores = torch.tensor([[0.2, 0.9, 0.1], [1.0, 1.0, 0.0]])
    targets = torch.tensor([0, 1])
    assert candidate_ranks(scores, targets).tolist() == [2, 2]

"""Metrics for latent-to-output gap analysis."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class GapMetrics:
    n: int
    model_accuracy: float
    gt_probe_accuracy: float
    delta_probe_model: float
    expression_gap: float | None = None

    @property
    def generated_accuracy(self) -> float:
        """Compatibility alias for older wording."""

        return self.model_accuracy

    @property
    def probe_accuracy(self) -> float:
        """Compatibility alias for older wording."""

        return self.gt_probe_accuracy

    @property
    def selection_gap(self) -> float:
        """Compatibility alias for the primary delta."""

        return self.delta_probe_model


def accuracy(pairs: Iterable[tuple[int | None, int]]) -> float:
    rows = list(pairs)
    if not rows:
        return 0.0
    return sum(int(pred == gold) for pred, gold in rows) / len(rows)


def compute_gap_metrics(
    *,
    true_answers: list[int],
    generated_answers: list[int | None],
    probe_answers: list[int | None],
    sampled_answer_sets: list[set[int]] | None = None,
) -> GapMetrics:
    """Compute the primary probe-vs-model gap.

    The main metric is:

        delta_probe_model = gt_probe_acc - model_acc

    where model accuracy is the accuracy of the generated/parsed answer and
    gt_probe accuracy is the accuracy of a probe trained to predict the ground
    truth answer from hidden states.
    """

    if not (len(true_answers) == len(generated_answers) == len(probe_answers)):
        raise ValueError("true_answers, generated_answers, and probe_answers must have equal length.")

    model_acc = accuracy(zip(generated_answers, true_answers))
    gt_probe_acc = accuracy(zip(probe_answers, true_answers))
    delta_probe_model = gt_probe_acc - model_acc

    expression_gap = None
    if sampled_answer_sets is not None:
        if len(sampled_answer_sets) != len(true_answers):
            raise ValueError("sampled_answer_sets must match true_answers length.")
        coverage = sum(int(y in answers) for y, answers in zip(true_answers, sampled_answer_sets)) / len(
            true_answers
        )
        expression_gap = gt_probe_acc - coverage

    return GapMetrics(
        n=len(true_answers),
        model_accuracy=model_acc,
        gt_probe_accuracy=gt_probe_acc,
        delta_probe_model=delta_probe_model,
        expression_gap=expression_gap,
    )


def answer_rank(candidate_scores: dict[int, float], answer: int) -> int | None:
    if answer not in candidate_scores:
        return None
    ordered = sorted(candidate_scores.items(), key=lambda item: item[1], reverse=True)
    for rank, (candidate, _score) in enumerate(ordered, start=1):
        if candidate == answer:
            return rank
    return None

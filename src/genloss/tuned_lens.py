"""Faithful affine Tuned Lens components.

The implementation follows AlignmentResearch/tuned-lens: every intermediate
residual stream has a full affine translator, initialized as a zero residual
update, and decoded through the frozen final norm and language-model head.  The
translator therefore starts as the ordinary logit lens and is trained with
forward KL distillation from the model's final distribution.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
from torch import nn


REFERENCE_REPOSITORY = "https://github.com/AlignmentResearch/tuned-lens"
REFERENCE_COMMIT = "abdac0c4de23d9f6d6c8459d576ad203aec15deb"
REFERENCE_PAPER = "https://arxiv.org/abs/2303.08112"


@dataclass(frozen=True)
class TunedLensConfig:
    """Serializable description of an affine residual Tuned Lens."""

    schema_version: str
    base_model_id: str
    d_model: int
    num_hidden_layers: int
    bias: bool = True
    lens_type: str = "linear_tuned_lens"
    parameterization: str = "residual_full_affine_zero_initialized"
    objective: str = "forward_kl_final_distribution"
    reference_repository: str = REFERENCE_REPOSITORY
    reference_commit: str = REFERENCE_COMMIT
    reference_paper: str = REFERENCE_PAPER

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TunedLensConfig":
        fields = cls.__dataclass_fields__
        return cls(**{key: item for key, item in value.items() if key in fields})


class TunedLens(nn.Module):
    """One full affine residual translator for every non-final hidden state.

    As in the reference implementation, ``translator(h)`` is added to ``h``.
    Zero initialization is consequently an identity transform, and weight
    decay regularizes the learned translator back toward the logit lens.
    """

    def __init__(
        self,
        config: TunedLensConfig,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        translators: list[nn.Linear] = []
        for _ in range(config.num_hidden_layers):
            translator = nn.Linear(
                config.d_model,
                config.d_model,
                bias=config.bias,
                dtype=dtype,
                device=device,
            )
            nn.init.zeros_(translator.weight)
            if translator.bias is not None:
                nn.init.zeros_(translator.bias)
            translators.append(translator)
        self.layer_translators = nn.ModuleList(translators)

    def __len__(self) -> int:
        return len(self.layer_translators)

    def __getitem__(self, layer: int) -> nn.Linear:
        return self.layer_translators[layer]

    def transform_hidden(self, hidden: torch.Tensor, layer: int) -> torch.Tensor:
        return hidden + self[layer](hidden)

    def logits(
        self,
        hidden: torch.Tensor,
        layer: int,
        *,
        final_norm: nn.Module,
        lm_head: nn.Module,
    ) -> torch.Tensor:
        return lm_head(final_norm(self.transform_hidden(hidden, layer)))


def forward_kl_from_log_probs(
    teacher_log_probs: torch.Tensor,
    student_logits: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return ``mean KL(teacher || student)`` in float32.

    This is the direction and token-aligned (shift zero) objective used by the
    original Tuned Lens when ``loss=kl``.
    """

    log_p = teacher_log_probs.float()
    log_q = torch.log_softmax(student_logits.float(), dim=-1)
    per_token = torch.sum(log_p.exp() * (log_p - log_q), dim=-1)
    if mask is None:
        return per_token.mean()
    valid = mask.to(device=per_token.device, dtype=torch.bool)
    if valid.shape != per_token.shape:
        raise ValueError(f"Mask shape {tuple(valid.shape)} != token loss shape {tuple(per_token.shape)}")
    if not bool(valid.any()):
        raise ValueError("KL mask selects no tokens")
    return per_token[valid].mean()


def candidate_ranks(scores: torch.Tensor, target_indices: torch.Tensor) -> torch.Tensor:
    """One-indexed ranks with deterministic candidate-index tie breaking."""

    if scores.ndim != 2:
        raise ValueError(f"Expected [examples, candidates] scores, got {tuple(scores.shape)}")
    if target_indices.shape != (scores.shape[0],):
        raise ValueError("Target indices must have one entry per example")
    order = torch.argsort(scores, dim=-1, descending=True, stable=True)
    matches = order == target_indices[:, None]
    return torch.argmax(matches.to(torch.int64), dim=-1) + 1


def rank_metrics(ranks: Sequence[int]) -> dict[str, float]:
    """Summarize ranks among the legal count candidates."""

    tensor = torch.as_tensor(list(ranks), dtype=torch.float64)
    if tensor.numel() == 0:
        return {
            "mean_rank": float("nan"),
            "median_rank": float("nan"),
            "mean_reciprocal_rank": float("nan"),
            "top1_accuracy": float("nan"),
            "top5_accuracy": float("nan"),
        }
    return {
        "mean_rank": float(tensor.mean().item()),
        "median_rank": float(tensor.median().item()),
        "mean_reciprocal_rank": float((1.0 / tensor).mean().item()),
        "top1_accuracy": float((tensor <= 1).double().mean().item()),
        "top5_accuracy": float((tensor <= 5).double().mean().item()),
    }

"""Minimal low-rank adaptation (LoRA) layers for frozen VLM decoders.

The study environment is pinned by ``requirements.lock`` and deliberately does
not depend on an external adapter library. These helpers implement the standard
formulation of Hu et al. (2021): a frozen base projection ``W`` is augmented by
``(alpha / r) * B A`` with ``A`` randomly initialised and ``B`` zeroed, so an
freshly injected adapter is an exact identity with respect to the base model.

Adapter parameters are kept in float32 while the base model stays in its loaded
dtype (bfloat16 here); the low-rank branch is computed in float32 and cast back
before the residual add.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Iterator

import torch
from torch import nn

LORA_VERSION = "genloss-lora-v1"
ATTENTION_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
)
MLP_TARGET_MODULES: tuple[str, ...] = (
    "gate_proj",
    "up_proj",
    "down_proj",
)
DEFAULT_TARGET_MODULES: tuple[str, ...] = ATTENTION_TARGET_MODULES + MLP_TARGET_MODULES
TARGET_MODULE_FAMILIES: dict[str, tuple[str, ...]] = {
    "attention": ATTENTION_TARGET_MODULES,
    "mlp": MLP_TARGET_MODULES,
    "full": DEFAULT_TARGET_MODULES,
}


@dataclass(frozen=True)
class LoRAConfig:
    """One registered adapter configuration."""

    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.05
    target_modules: tuple[str, ...] = field(default=DEFAULT_TARGET_MODULES)

    def __post_init__(self) -> None:
        if self.rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {self.rank}")
        if self.alpha <= 0:
            raise ValueError(f"LoRA alpha must be positive, got {self.alpha}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"LoRA dropout must be in [0, 1), got {self.dropout}")
        if not self.target_modules:
            raise ValueError("LoRA target_modules must not be empty")
        if len(set(self.target_modules)) != len(self.target_modules):
            raise ValueError(f"LoRA target_modules contain duplicates: {self.target_modules}")

    def to_dict(self) -> dict[str, object]:
        return {
            "lora_version": LORA_VERSION,
            "rank": self.rank,
            "alpha": self.alpha,
            "dropout": self.dropout,
            "target_modules": list(self.target_modules),
        }


class LoRALinear(nn.Module):
    """Frozen ``nn.Linear`` plus a trainable rank-``r`` residual branch."""

    def __init__(self, base: nn.Linear, *, rank: int, alpha: float, dropout: float) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.lora_dropout = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()
        self.lora_a = nn.Parameter(torch.empty(self.rank, base.in_features, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, self.rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        dropped = self.lora_dropout(x).to(self.lora_a.dtype)
        delta = torch.nn.functional.linear(
            torch.nn.functional.linear(dropped, self.lora_a),
            self.lora_b,
        )
        return out + (self.scaling * delta).to(out.dtype)

    def extra_repr(self) -> str:  # pragma: no cover - debugging aid
        return f"rank={self.rank}, alpha={self.alpha}, scaling={self.scaling:.4f}"

@dataclass(frozen=True)
class ParameterMatch:
    """Closest integer-rank match between two LoRA component families."""

    reference_rank: int
    candidate_rank: int
    reference_parameters: int
    candidate_parameters: int
    parameter_delta: int
    relative_mismatch: float

    def to_dict(self) -> dict[str, int | float]:
        return {
            "reference_rank": self.reference_rank,
            "candidate_rank": self.candidate_rank,
            "reference_parameters": self.reference_parameters,
            "candidate_parameters": self.candidate_parameters,
            "parameter_delta": self.parameter_delta,
            "relative_mismatch": self.relative_mismatch,
        }



def _iter_named_linears(root: nn.Module, target_modules: Iterable[str]) -> Iterator[tuple[nn.Module, str, str]]:
    wanted = set(target_modules)
    for module_name, module in list(root.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in wanted and isinstance(child, nn.Linear):
                qualified = f"{module_name}.{child_name}" if module_name else child_name
                yield module, child_name, qualified


def inject_lora(root: nn.Module, config: LoRAConfig) -> list[str]:
    """Replace every targeted ``nn.Linear`` under ``root`` with :class:`LoRALinear`.

    Returns the qualified names of the wrapped projections, in traversal order.
    """

    injected: list[str] = []
    for parent, child_name, qualified in _iter_named_linears(root, config.target_modules):
        base = getattr(parent, child_name)
        setattr(
            parent,
            child_name,
            LoRALinear(base, rank=config.rank, alpha=config.alpha, dropout=config.dropout),
        )
        injected.append(qualified)
    if not injected:
        raise ValueError(
            f"No linear layers matched target modules {sorted(config.target_modules)}."
        )
    return injected


def target_modules_for_scope(scope: str) -> tuple[str, ...]:
    """Return the preregistered projection family for a named comparison arm."""

    try:
        return TARGET_MODULE_FAMILIES[scope]
    except KeyError as error:
        raise ValueError(
            f"Unknown LoRA scope {scope!r}; expected one of {sorted(TARGET_MODULE_FAMILIES)}"
        ) from error


def audit_injected_scope(
    injected_modules: Iterable[str],
    expected_targets: Iterable[str],
) -> dict[str, object]:
    """Fail closed if injected projections differ from the declared decoder scope."""

    names = tuple(injected_modules)
    expected = tuple(expected_targets)
    counts = {target: 0 for target in expected}
    unexpected: list[str] = []
    for name in names:
        projection = name.rsplit(".", 1)[-1]
        if projection in counts:
            counts[projection] += 1
        else:
            unexpected.append(name)
    missing = sorted(target for target, count in counts.items() if count == 0)
    nonzero_counts = set(counts.values()) - {0}
    if missing or unexpected or len(nonzero_counts) != 1:
        raise RuntimeError(
            "LoRA scope audit failed: "
            f"missing={missing}, unexpected={unexpected[:4]}, counts={counts}"
        )
    return {
        "target_modules": list(expected),
        "adapted_module_count": len(names),
        "modules_per_projection": counts,
        "decoder_layer_count": next(iter(nonzero_counts)),
    }


def lora_parameter_coefficient(root: nn.Module, target_modules: Iterable[str]) -> int:
    """Return trainable LoRA parameters per unit rank for a decoder scope."""

    matches = list(_iter_named_linears(root, target_modules))
    if not matches:
        raise ValueError(f"No linear layers matched target modules {sorted(target_modules)}")
    return sum(
        int(getattr(parent, child_name).in_features + getattr(parent, child_name).out_features)
        for parent, child_name, _ in matches
    )


def closest_parameter_matched_rank(
    root: nn.Module,
    *,
    reference_rank: int,
    reference_target_modules: Iterable[str],
    candidate_target_modules: Iterable[str],
) -> ParameterMatch:
    """Resolve the nearest positive integer candidate rank to a reference budget."""

    if reference_rank <= 0:
        raise ValueError(f"reference_rank must be positive, got {reference_rank}")
    reference_coefficient = lora_parameter_coefficient(root, reference_target_modules)
    candidate_coefficient = lora_parameter_coefficient(root, candidate_target_modules)
    reference_parameters = reference_rank * reference_coefficient
    ideal_rank = reference_parameters / candidate_coefficient
    candidates = {max(1, math.floor(ideal_rank)), max(1, math.ceil(ideal_rank))}
    candidate_rank = min(
        candidates,
        key=lambda rank: (abs(rank * candidate_coefficient - reference_parameters), rank),
    )
    candidate_parameters = candidate_rank * candidate_coefficient
    delta = candidate_parameters - reference_parameters
    return ParameterMatch(
        reference_rank=reference_rank,
        candidate_rank=candidate_rank,
        reference_parameters=reference_parameters,
        candidate_parameters=candidate_parameters,
        parameter_delta=delta,
        relative_mismatch=abs(delta) / reference_parameters,
    )


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Return the trainable adapter parameters in deterministic name order."""

    return [param for name, param in sorted(model.named_parameters()) if _is_lora_param(name)]


def _is_lora_param(name: str) -> bool:
    return name.endswith(".lora_a") or name.endswith(".lora_b")


def freeze_base_model(model: nn.Module) -> None:
    """Freeze every parameter that is not part of an injected adapter."""

    for name, param in model.named_parameters():
        param.requires_grad_(_is_lora_param(name))


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return only the adapter tensors, detached on CPU."""

    return {
        name: param.detach().to(device="cpu", dtype=torch.float32).clone()
        for name, param in model.named_parameters()
        if _is_lora_param(name)
    }


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Load adapter tensors produced by :func:`lora_state_dict` in place."""

    own = {name: param for name, param in model.named_parameters() if _is_lora_param(name)}
    missing = sorted(set(own) - set(state))
    unexpected = sorted(set(state) - set(own))
    if missing or unexpected:
        raise ValueError(f"Adapter mismatch. missing={missing[:4]} unexpected={unexpected[:4]}")
    with torch.no_grad():
        for name, param in own.items():
            param.copy_(state[name].to(device=param.device, dtype=param.dtype))


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def audit_trainable_parameters(model: nn.Module) -> dict[str, object]:
    """Fail if any non-LoRA parameter remains trainable and return an inventory."""

    trainable = [
        (name, int(parameter.numel()))
        for name, parameter in sorted(model.named_parameters())
        if parameter.requires_grad
    ]
    non_lora = [name for name, _ in trainable if not _is_lora_param(name)]
    if non_lora:
        raise RuntimeError(f"Non-LoRA parameters are trainable: {non_lora[:8]}")
    if not trainable:
        raise RuntimeError("No trainable LoRA parameters were found")
    return {
        "trainable_parameter_count": sum(size for _, size in trainable),
        "trainable_tensor_count": len(trainable),
        "trainable_parameter_names": [name for name, _ in trainable],
    }

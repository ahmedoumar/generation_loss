from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import torch

from genloss.lora import ATTENTION_TARGET_MODULES
from scripts.finetuning import train_lora_counting as lora_trainer


def test_lora_named_scope_and_domain_parser_are_fail_closed(tmp_path: Path):
    args = argparse.Namespace(lora_scope="attention", lora_target_modules=None)
    assert lora_trainer.resolve_lora_targets(args) == ATTENTION_TARGET_MODULES

    conflict = argparse.Namespace(
        lora_scope="attention",
        lora_target_modules=["up_proj"],
    )
    with pytest.raises(ValueError, match="conflict"):
        lora_trainer.resolve_lora_targets(conflict)

    domains = lora_trainer.parse_eval_domains(
        [f"d0={tmp_path / 'd0'}", f"d1={tmp_path / 'd1'}"]
    )
    assert list(domains) == ["d0", "d1"]
    with pytest.raises(ValueError, match="Duplicate"):
        lora_trainer.parse_eval_domains(
            [f"d0={tmp_path / 'first'}", f"d0={tmp_path / 'second'}"]
        )


def test_token_accumulation_normalization_scales_every_gradient():
    first = torch.nn.Parameter(torch.zeros(2))
    second = torch.nn.Parameter(torch.zeros(1))
    first.grad = torch.tensor([6.0, 12.0])
    second.grad = torch.tensor([3.0])
    lora_trainer.normalize_accumulated_gradients([first, second], 3)
    torch.testing.assert_close(first.grad, torch.tensor([2.0, 4.0]))
    torch.testing.assert_close(second.grad, torch.tensor([1.0]))
    with pytest.raises(ValueError, match="supervised tokens"):
        lora_trainer.normalize_accumulated_gradients([first], 0)

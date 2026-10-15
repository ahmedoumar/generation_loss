from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import torch

from genloss.lora import ATTENTION_TARGET_MODULES
from scripts.finetuning import train_lora_counting as lora_trainer
from scripts.finetuning import train_output_layer_counting as head_trainer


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


def test_output_head_fixed_rate_is_distinct_from_legacy_search():
    fixed = argparse.Namespace(fixed_learning_rate=1e-3, learning_rates=None)
    assert head_trainer.resolve_learning_rates(fixed) == ([1e-3], "fixed_predeclared")

    legacy = argparse.Namespace(fixed_learning_rate=None, learning_rates=None)
    assert head_trainer.resolve_learning_rates(legacy) == (
        [1e-3, 1e-2],
        "legacy_validation_search",
    )

    conflict = argparse.Namespace(fixed_learning_rate=1e-3, learning_rates=[1e-2])
    with pytest.raises(ValueError, match="either"):
        head_trainer.resolve_learning_rates(conflict)


def test_output_head_records_every_optimizer_step_and_epoch_validation():
    torch.manual_seed(7)
    initial_weight = torch.randn(3, 2)
    x_train = torch.randn(5, 2)
    y_train = torch.tensor([0, 1, 2, 1, 0])
    x_val = torch.randn(3, 2)
    y_val = torch.tensor([0, 1, 2])

    head, history, events = head_trainer.train_head(
        initial_weight,
        x_train,
        y_train,
        x_val,
        y_val,
        learning_rate=1e-2,
        epochs=2,
        batch_size=2,
        weight_decay=0.0,
        device=torch.device("cpu"),
        seed=42,
    )
    assert isinstance(head, head_trainer.DetachedOutputHead)
    assert len(history) == 2
    train_events = [row for row in events if row["event"] == "train_step"]
    val_events = [row for row in events if row["event"] == "validation"]
    assert [row["step"] for row in train_events] == [1, 2, 3, 4, 5, 6]
    assert train_events[-1]["readout_positions_seen"] == 10
    assert len(val_events) == 2

"""Tests for the counting fine-tuning supervision and the LoRA layers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from genloss.finetuning import (
    LABEL_IGNORE_INDEX,
    CountingExample,
    answer_readout_positions,
    answer_token_ids,
    build_supervised_batch,
    score_responses,
    summarize_records,
)
from genloss.lora import (
    ATTENTION_TARGET_MODULES,
    MLP_TARGET_MODULES,
    LoRAConfig,
    LoRALinear,
    audit_injected_scope,
    audit_trainable_parameters,
    closest_parameter_matched_rank,
    count_trainable_parameters,
    freeze_base_model,
    inject_lora,
    load_lora_state_dict,
    lora_state_dict,
    target_modules_for_scope,
)

IM_END = 99


class StubTokenizer:
    """Digit-per-token tokenizer matching the Qwen behaviour the code relies on."""

    pad_token_id = 0
    eos_token_id = IM_END
    padding_side = "left"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [10 + int(character) for character in text]}

    def convert_tokens_to_ids(self, token):
        return IM_END if token == "<|im_end|>" else -1


class StubProcessor:
    """Left-pads prompts to a fixed length and emits a modality id per token."""

    def __init__(self, prompt_length: int = 6) -> None:
        self.tokenizer = StubTokenizer()
        self.prompt_length = prompt_length

    def apply_chat_template(self, messages, **kwargs):
        batch = len(messages)
        return {
            "input_ids": torch.arange(1, batch * self.prompt_length + 1).reshape(
                batch, self.prompt_length
            ),
            "attention_mask": torch.ones(batch, self.prompt_length, dtype=torch.long),
            "mm_token_type_ids": torch.ones(batch, self.prompt_length, dtype=torch.long),
            "pixel_values": torch.zeros(batch * 4, 3),
        }


def build_messages(image_path, *, question, system_prompt):
    return [{"role": "user", "content": question}]


def make_examples(counts):
    return [
        CountingExample(
            sample_id=f"{index:06d}.png",
            image_path=f"/tmp/{index}.png",
            question="How many red squares are in this image? Answer: ",
            target_count=count,
        )
        for index, count in enumerate(counts)
    ]


def test_answer_token_ids_appends_end_of_turn():
    tokenizer = StubTokenizer()
    assert answer_token_ids(tokenizer, 7) == [17, IM_END]
    assert answer_token_ids(tokenizer, 20) == [12, 10, IM_END]


def test_readout_positions_start_at_the_prompt_final_token():
    answers = [[1, IM_END], [1, 2, IM_END]]
    assert answer_readout_positions(6, answers) == [[5, 6], [5, 6, 7]]


def test_supervised_batch_labels_only_the_answer_span():
    processor = StubProcessor(prompt_length=6)
    examples = make_examples([3, 20])
    batch, answers, prompt_len = build_supervised_batch(
        processor, examples, build_messages=build_messages
    )

    assert prompt_len == 6
    assert answers == [[13, IM_END], [12, 10, IM_END]]
    assert batch["input_ids"].shape == (2, 9)

    labels = batch["labels"]
    # The short answer is supervised on two positions, the long one on three.
    assert (labels != LABEL_IGNORE_INDEX).sum(dim=1).tolist() == [2, 3]
    assert labels[0, :prompt_len].tolist() == [LABEL_IGNORE_INDEX] * prompt_len
    assert labels[0, prompt_len : prompt_len + 2].tolist() == [13, IM_END]
    # The trailing pad of the short answer stays ignored and unattended.
    assert labels[0, -1].item() == LABEL_IGNORE_INDEX
    assert batch["attention_mask"][0].tolist() == [1] * 6 + [1, 1, 0]
    assert batch["attention_mask"][1].tolist() == [1] * 9


def test_supervised_batch_extends_modality_ids_as_text():
    processor = StubProcessor(prompt_length=6)
    batch, _, prompt_len = build_supervised_batch(
        processor, make_examples([3, 20]), build_messages=build_messages
    )
    modality = batch["mm_token_type_ids"]
    assert modality.shape == batch["input_ids"].shape
    assert modality[:, :prompt_len].eq(1).all()
    assert modality[:, prompt_len:].eq(0).all()


def test_supervised_batch_rejects_unhandled_per_token_outputs():
    class ExtraProcessor(StubProcessor):
        def apply_chat_template(self, messages, **kwargs):
            payload = super().apply_chat_template(messages, **kwargs)
            payload["surprise_ids"] = torch.ones(
                len(messages), self.prompt_length, dtype=torch.long
            )
            return payload

    with pytest.raises(ValueError, match="Unhandled per-token"):
        build_supervised_batch(
            ExtraProcessor(), make_examples([3]), build_messages=build_messages
        )


def test_score_and_summarize_use_the_canonical_parser():
    examples = make_examples([4, 7, 11])
    records = score_responses(examples, ["4", "9", "not a number"], answer_min=1, answer_max=20)
    assert [record["correct"] for record in records] == [1, 0, 0]
    assert [record["abs_error"] for record in records] == [0, 2, None]

    summary = summarize_records(records)
    assert summary == {
        "n": 3,
        "n_correct": 1,
        "accuracy": pytest.approx(1 / 3),
        "n_parsed": 2,
        "n_unparsed": 1,
        "mae": pytest.approx(1.0),
    }


def make_tiny_model() -> torch.nn.Module:
    block = torch.nn.Module()
    block.q_proj = torch.nn.Linear(8, 8)
    block.mlp_proj = torch.nn.Linear(8, 8)
    root = torch.nn.Module()
    root.layer = block
    return root


def test_injected_adapter_starts_as_an_exact_identity():
    torch.manual_seed(0)
    model = make_tiny_model()
    inputs = torch.randn(4, 8)
    before = model.layer.q_proj(inputs).clone()

    injected = inject_lora(model, LoRAConfig(rank=4, alpha=8.0, dropout=0.0, target_modules=("q_proj",)))
    assert injected == ["layer.q_proj"]
    assert isinstance(model.layer.q_proj, LoRALinear)
    assert not isinstance(model.layer.mlp_proj, LoRALinear)

    model.eval()
    torch.testing.assert_close(model.layer.q_proj(inputs), before)


def test_freeze_leaves_only_adapter_parameters_trainable():
    model = make_tiny_model()
    inject_lora(model, LoRAConfig(rank=2, alpha=4.0, dropout=0.0, target_modules=("q_proj",)))
    freeze_base_model(model)

    trainable = {name for name, param in model.named_parameters() if param.requires_grad}
    assert trainable == {"layer.q_proj.lora_a", "layer.q_proj.lora_b"}
    assert count_trainable_parameters(model) == 2 * 8 * 2


def test_adapter_state_dict_round_trips():
    torch.manual_seed(0)
    model = make_tiny_model()
    inject_lora(model, LoRAConfig(rank=2, alpha=4.0, dropout=0.0, target_modules=("q_proj",)))
    with torch.no_grad():
        model.layer.q_proj.lora_b.normal_()

    saved = lora_state_dict(model)
    inputs = torch.randn(3, 8)
    model.eval()
    expected = model.layer.q_proj(inputs).clone()

    with torch.no_grad():
        model.layer.q_proj.lora_b.zero_()
    assert not torch.allclose(model.layer.q_proj(inputs), expected)

    load_lora_state_dict(model, saved)
    torch.testing.assert_close(model.layer.q_proj(inputs), expected)


def test_loading_a_mismatched_adapter_is_rejected():
    model = make_tiny_model()
    inject_lora(model, LoRAConfig(rank=2, alpha=4.0, dropout=0.0, target_modules=("q_proj",)))
    with pytest.raises(ValueError, match="Adapter mismatch"):
        load_lora_state_dict(model, {"layer.q_proj.lora_a": torch.zeros(2, 8)})


def test_injection_requires_a_matching_target():
    with pytest.raises(ValueError, match="No linear layers matched"):
        inject_lora(make_tiny_model(), LoRAConfig(target_modules=("absent_proj",)))



def make_component_model() -> torch.nn.Module:
    block = torch.nn.Module()
    for target in ATTENTION_TARGET_MODULES:
        setattr(block, target, torch.nn.Linear(4, 4, bias=False))
    block.gate_proj = torch.nn.Linear(4, 8, bias=False)
    block.up_proj = torch.nn.Linear(4, 8, bias=False)
    block.down_proj = torch.nn.Linear(8, 4, bias=False)
    root = torch.nn.Module()
    root.layer = block
    return root


def test_named_component_scopes_are_disjoint_and_exhaustive():
    assert set(ATTENTION_TARGET_MODULES).isdisjoint(MLP_TARGET_MODULES)
    assert target_modules_for_scope("attention") == ATTENTION_TARGET_MODULES
    assert target_modules_for_scope("mlp") == MLP_TARGET_MODULES
    assert set(target_modules_for_scope("full")) == {
        *ATTENTION_TARGET_MODULES,
        *MLP_TARGET_MODULES,
    }
    with pytest.raises(ValueError, match="Unknown LoRA scope"):
        target_modules_for_scope("vision")


def test_parameter_matching_uses_nearest_integer_rank_with_deterministic_ties():
    match = closest_parameter_matched_rank(
        make_component_model(),
        reference_rank=4,
        reference_target_modules=MLP_TARGET_MODULES,
        candidate_target_modules=ATTENTION_TARGET_MODULES,
    )
    assert match.reference_parameters == 144
    assert match.candidate_rank == 4
    assert match.candidate_parameters == 128
    assert match.parameter_delta == -16
    assert match.relative_mismatch == pytest.approx(16 / 144)


def test_scope_and_trainable_parameter_audits_fail_closed():
    model = make_component_model()
    config = LoRAConfig(
        rank=2,
        alpha=4.0,
        dropout=0.0,
        target_modules=ATTENTION_TARGET_MODULES,
    )
    injected = inject_lora(model, config)
    scope = audit_injected_scope(injected, ATTENTION_TARGET_MODULES)
    assert scope["adapted_module_count"] == 4
    assert scope["decoder_layer_count"] == 1

    freeze_base_model(model)
    trainable = audit_trainable_parameters(model)
    assert trainable["trainable_parameter_count"] == 64

    model.layer.q_proj.base.weight.requires_grad_(True)
    with pytest.raises(RuntimeError, match="Non-LoRA parameters"):
        audit_trainable_parameters(model)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rank": 0},
        {"alpha": 0.0},
        {"dropout": 1.0},
        {"target_modules": ()},
        {"target_modules": ("q_proj", "q_proj")},
    ],
)
def test_lora_configuration_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        LoRAConfig(**kwargs)

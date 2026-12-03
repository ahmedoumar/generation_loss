from types import SimpleNamespace

import pytest

from genloss import models
from genloss.models import build_messages, configure_left_padding, message_builder

SYSTEM = "You are a helpful assistant."
Q = "How many red squares are in this image? Answer: "


def test_padding_is_forced_to_left_and_requires_a_tokenizer():
    tokenizer = SimpleNamespace(padding_side="right")
    processor = SimpleNamespace(tokenizer=tokenizer)
    assert configure_left_padding(processor) is processor and tokenizer.padding_side == "left"
    with pytest.raises(ValueError, match="padding_side"):
        configure_left_padding(SimpleNamespace())


def test_image_first_is_the_exact_message_layout_the_adapters_were_trained_with():
    assert build_messages("img.png", Q, SYSTEM) == [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [{"type": "image", "image": "img.png"}, {"type": "text", "text": Q}]},
    ]


def test_order_variants_move_only_the_question():
    qf = build_messages("img.png", Q, SYSTEM, "question_first")[1]["content"]
    sw = build_messages("img.png", Q, SYSTEM, "sandwich")[1]["content"]
    stem = "How many red squares are in this image?"
    assert qf == [{"type": "text", "text": stem}, {"type": "image", "image": "img.png"}, {"type": "text", "text": "Answer: "}]
    assert sw == [{"type": "text", "text": stem}, {"type": "image", "image": "img.png"}, {"type": "text", "text": Q}]
    with pytest.raises(ValueError, match="Answer"):
        build_messages("img.png", "How many?", SYSTEM, "sandwich")
    with pytest.raises(ValueError):
        message_builder("image_last")
    assert message_builder("sandwich")("img.png", question=Q, system_prompt=SYSTEM)[1]["content"] == sw


def test_loader_forwards_one_revision_to_model_and_processor(monkeypatch):
    calls = {}

    class FakeModel:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls["model"] = (model_id, kwargs)
            return SimpleNamespace()

    class FakeProcessor:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls["processor"] = (model_id, kwargs)
            return SimpleNamespace(tokenizer=SimpleNamespace(padding_side="right"))

    fake = SimpleNamespace(Qwen3VLForConditionalGeneration=FakeModel, AutoProcessor=FakeProcessor)
    monkeypatch.setattr(models, "_transformers", lambda: fake)
    monkeypatch.setattr(models.torch.cuda, "is_available", lambda: False)
    _, processor = models.load_model_and_processor("Qwen/Qwen3-VL-test", "a" * 40)
    assert processor.tokenizer.padding_side == "left"
    assert calls["model"][1]["revision"] == calls["processor"][1]["revision"] == "a" * 40
    assert calls["model"][1]["dtype"] == "auto"
    with pytest.raises(ValueError, match="Unsupported"):
        models.load_model_and_processor("someone/llava", None)

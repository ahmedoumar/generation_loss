from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts.generate_response_and_activation import get_activation_counting as gac
from scripts.generate_response_and_activation.get_activation_counting import (
    configure_qwen_decoder_padding,
)


def test_qwen_decoder_padding_is_forced_to_left():
    tokenizer = SimpleNamespace(padding_side="right")
    processor = SimpleNamespace(tokenizer=tokenizer)

    assert configure_qwen_decoder_padding(processor) is processor
    assert tokenizer.padding_side == "left"


def test_qwen_decoder_padding_requires_a_tokenizer_contract():
    with pytest.raises(ValueError, match="tokenizer.padding_side"):
        configure_qwen_decoder_padding(SimpleNamespace())



def test_qwen_loader_forwards_one_revision_to_model_and_processor(monkeypatch):
    calls = {}

    class FakeModelClass:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls["model"] = (model_id, kwargs)
            return SimpleNamespace()

    class FakeAutoProcessor:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls["processor"] = (model_id, kwargs)
            return SimpleNamespace(tokenizer=SimpleNamespace(padding_side="right"))

    monkeypatch.setattr(gac, "select_qwen_model_class", lambda model_id: FakeModelClass)
    monkeypatch.setattr(gac, "AutoProcessor", FakeAutoProcessor)
    monkeypatch.setattr(gac.torch.cuda, "is_available", lambda: False)

    model, processor = gac.load_qwen_model_and_processor(
        "Qwen/test",
        revision="a" * 40,
    )
    assert model is not None
    assert processor.tokenizer.padding_side == "left"
    assert calls["model"][1]["revision"] == "a" * 40
    assert calls["processor"][1]["revision"] == "a" * 40

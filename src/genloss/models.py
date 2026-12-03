"""Model loading and chat-message construction shared by training, state collection and interventions.

Loading is unchanged from the code that trained the adapters and wrote the state caches: Qwen3-VL through its
conditional-generation class with ``dtype="auto"``, InternVL3.5 (``*-HF`` checkpoints) through native transformers
in BF16. Both expose ``model.model.language_model`` with Qwen-style projection names, and both processors are set
to left padding so the last position of a batch is every prompt's final token.
"""
from __future__ import annotations

from typing import Any

import torch

#: User-turn layouts. All end in the question's "Answer: " suffix, so the prompt-final token and its local context
#: are shared; only where the question sits relative to the image changes.
PROMPT_ORDERS = ("image_first", "question_first", "sandwich")
ANSWER_SUFFIX = " Answer: "


def configure_left_padding(processor: Any) -> Any:
    """Use left padding so batched decoder-only generation is well-defined."""

    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None or not hasattr(tokenizer, "padding_side"):
        raise ValueError("Processor must expose tokenizer.padding_side")
    tokenizer.padding_side = "left"
    if tokenizer.padding_side != "left":
        raise ValueError("Failed to configure the tokenizer for left padding")
    return processor


def _transformers():
    import transformers  # lazy: keeps importing genloss cheap; tests replace this function

    return transformers


def load_model_and_processor(model_id: str, revision: str | None) -> tuple[Any, Any]:
    transformers = _transformers()
    kwargs = {} if revision is None else {"revision": revision}
    device_map = "auto" if torch.cuda.is_available() else None
    if "internvl" in model_id.lower():
        model = transformers.AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map=device_map, **kwargs)
        return model, configure_left_padding(transformers.AutoProcessor.from_pretrained(model_id, **kwargs))
    if "qwen3" not in model_id.lower():
        raise ValueError(f"Unsupported model family: {model_id}")
    model = transformers.Qwen3VLForConditionalGeneration.from_pretrained(
        model_id, dtype="auto", trust_remote_code=True, low_cpu_mem_usage=True, device_map=device_map, **kwargs)
    processor = transformers.AutoProcessor.from_pretrained(model_id, trust_remote_code=True, **kwargs)
    return model, configure_left_padding(processor)


def language_model_root(model: torch.nn.Module) -> torch.nn.Module:
    """Return the decoder stack that adapters are injected into and states are read from."""

    language_model = getattr(getattr(model, "model", None), "language_model", None)
    if language_model is None:
        raise ValueError("Expected a model exposing model.model.language_model.")
    return language_model


def model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_messages(image_path: str, question: str, system_prompt: str, order: str = "image_first") -> list[dict]:
    """System turn plus one user turn with the image and question in the given order.

    image_first     <image> Q Answer:          (the prompt every adapter was trained and evaluated with)
    question_first  Q <image> Answer:
    sandwich        Q <image> Q Answer:        (prompt-final context identical to image_first)
    """
    if order == "image_first":
        content = [{"type": "image", "image": image_path}, {"type": "text", "text": question}]
    else:
        if not question.endswith(ANSWER_SUFFIX):
            raise ValueError(f"expected a question ending in {ANSWER_SUFFIX!r}: {question!r}")
        stem = question[: -len(ANSWER_SUFFIX)]
        tail = {"question_first": ANSWER_SUFFIX.lstrip(), "sandwich": question}[order]
        content = [{"type": "text", "text": stem}, {"type": "image", "image": image_path},
                   {"type": "text", "text": tail}]
    return [{"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": content}]


def message_builder(order: str = "image_first"):
    """build_messages with the keyword signature genloss.finetuning expects."""
    if order not in PROMPT_ORDERS:
        raise ValueError(f"unknown prompt order {order!r}")

    def build(image_path, question=None, system_prompt=None):
        return build_messages(image_path, question, system_prompt, order)
    return build

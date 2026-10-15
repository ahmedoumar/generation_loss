"""Shared supervision, decoding, and scoring utilities for counting fine-tunes.

Everything here is built on the canonical protocol already used by
``scripts/probing/collect_traces.py``: the same system instruction, the same
rendered user message, the same greedy decoding call, and the same versioned
count parser. Fine-tuned models are therefore scored on exactly the estimand
that the raw-model ("generated") numbers report.

Supervision targets are the assistant tokens of the bare-integer answer plus one
end-of-turn token, teacher forced. Counts above nine are multi-token under the
Qwen digit-level tokenizer, so single-token classification is not sufficient.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import torch

from genloss.parsing import parse_count_result
from genloss.prompts import counting_system_prompt, render_counting_prompt

SUPERVISION_VERSION = "counting-answer-teacher-forcing-v1"
LABEL_IGNORE_INDEX = -100
#: Per-token processor outputs whose appended answer span is plain text.
TEXT_TYPE_EXTENDED_KEYS: tuple[str, ...] = ("mm_token_type_ids", "token_type_ids")
HANDLED_PER_TOKEN_KEYS: frozenset[str] = frozenset(
    {"input_ids", "attention_mask", "labels", *TEXT_TYPE_EXTENDED_KEYS}
)


@dataclass(frozen=True)
class CountingExample:
    """One canonical prompt/answer pair from a counting dataset."""

    sample_id: str
    image_path: str
    question: str
    target_count: int


def load_counting_examples(
    data_dir: str | Path,
    *,
    prompt_name: str = "count_answer",
    label_key: str = "count",
) -> dict[str, CountingExample]:
    """Load one dataset's examples keyed by sample id, with rendered prompts."""

    metadata_path = Path(data_dir) / "metadata.jsonl"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"metadata.jsonl not found under {data_dir}")
    examples: dict[str, CountingExample] = {}
    with metadata_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row["id"])
            image_path = row.get("image_path")
            if not image_path:
                image_path = str(Path(data_dir) / "images" / sample_id)
            examples[sample_id] = CountingExample(
                sample_id=sample_id,
                image_path=str(image_path),
                question=render_counting_prompt(prompt_name, row),
                target_count=int(row[label_key]),
            )
    if not examples:
        raise ValueError(f"No examples parsed from {metadata_path}")
    return examples


def split_examples(
    examples: dict[str, CountingExample],
    split_ids: Sequence[str],
) -> list[CountingExample]:
    """Return examples for ``split_ids`` in the split file's recorded order."""

    missing = [sample_id for sample_id in split_ids if sample_id not in examples]
    if missing:
        raise KeyError(f"{len(missing)} split ids are absent from the dataset, e.g. {missing[:3]}")
    return [examples[sample_id] for sample_id in split_ids]


def answer_token_ids(tokenizer: Any, count: int) -> list[int]:
    """Return the supervised assistant tokens for one integer answer."""

    ids = list(tokenizer(str(int(count)), add_special_tokens=False)["input_ids"])
    if not ids:
        raise ValueError(f"Empty tokenization for count {count}")
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if end_id is None or end_id < 0:
        end_id = tokenizer.eos_token_id
    if end_id is None:
        raise ValueError("Tokenizer exposes neither <|im_end|> nor an eos token id")
    return [*ids, int(end_id)]


def build_prompt_inputs(
    processor: Any,
    examples: Sequence[CountingExample],
    *,
    build_messages: Callable[..., list[dict[str, Any]]],
    prompt_name: str = "count_answer",
) -> Any:
    """Tokenize a batch of prompts exactly as canonical trace collection does."""

    system_prompt = counting_system_prompt(prompt_name)
    messages = [
        build_messages(example.image_path, question=example.question, system_prompt=system_prompt)
        for example in examples
    ]
    return processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"padding": True},
    )


def build_supervised_batch(
    processor: Any,
    examples: Sequence[CountingExample],
    *,
    build_messages: Callable[..., list[dict[str, Any]]],
    prompt_name: str = "count_answer",
) -> tuple[dict[str, torch.Tensor], list[list[int]], int]:
    """Return a teacher-forced batch, its answer token ids, and the prompt length.

    Prompts are left padded by the canonical processor configuration; answers are
    appended on the right and padded to the batch maximum. Padded positions carry
    ``attention_mask == 0`` and ``labels == -100``, so both padding sides are inert.
    Per-token modality ids are extended with the text type, because Qwen3-VL
    derives its 3D rope positions from them and would otherwise misalign.
    """

    tokenizer = getattr(processor, "tokenizer", processor)
    inputs = build_prompt_inputs(
        processor,
        examples,
        build_messages=build_messages,
        prompt_name=prompt_name,
    )
    payload = dict(inputs)
    prompt_ids = payload["input_ids"]
    prompt_mask = payload["attention_mask"]
    batch_size, prompt_len = prompt_ids.shape

    answers = [answer_token_ids(tokenizer, example.target_count) for example in examples]
    answer_len = max(len(answer) for answer in answers)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    answer_ids = torch.full((batch_size, answer_len), int(pad_id), dtype=prompt_ids.dtype)
    answer_mask = torch.zeros((batch_size, answer_len), dtype=prompt_mask.dtype)
    labels = torch.full(
        (batch_size, prompt_len + answer_len),
        LABEL_IGNORE_INDEX,
        dtype=torch.long,
    )
    for index, answer in enumerate(answers):
        span = torch.tensor(answer, dtype=prompt_ids.dtype)
        answer_ids[index, : len(answer)] = span
        answer_mask[index, : len(answer)] = 1
        labels[index, prompt_len : prompt_len + len(answer)] = span.to(torch.long)

    payload["input_ids"] = torch.cat([prompt_ids, answer_ids], dim=1)
    payload["attention_mask"] = torch.cat([prompt_mask, answer_mask], dim=1)
    payload["labels"] = labels

    for key in TEXT_TYPE_EXTENDED_KEYS:
        value = payload.get(key)
        if value is None:
            continue
        padding = torch.zeros((batch_size, answer_len), dtype=value.dtype)
        payload[key] = torch.cat([value, padding], dim=1)

    unhandled = [
        key
        for key, value in payload.items()
        if key not in HANDLED_PER_TOKEN_KEYS
        and isinstance(value, torch.Tensor)
        and value.dim() >= 2
        and value.shape[:2] == (batch_size, prompt_len)
    ]
    if unhandled:
        raise ValueError(
            "Unhandled per-token processor outputs would misalign with appended answers: "
            f"{sorted(unhandled)}"
        )
    return payload, answers, prompt_len


def answer_readout_positions(prompt_len: int, answers: Sequence[Sequence[int]]) -> list[list[int]]:
    """Return, per example, the positions whose next token is a supervised answer token.

    Position ``prompt_len - 1`` is the prompt-final token; it predicts the first
    answer token, and each answer token then predicts its successor.
    """

    return [
        [prompt_len - 1 + offset for offset in range(len(answer))]
        for answer in answers
    ]


def move_to_device(payload: dict[str, torch.Tensor], device: Any) -> dict[str, torch.Tensor]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in payload.items()
    }


@torch.no_grad()
def greedy_responses(
    model: Any,
    processor: Any,
    examples: Sequence[CountingExample],
    *,
    build_messages: Callable[..., list[dict[str, Any]]],
    device: Any,
    batch_size: int = 4,
    max_new_tokens: int = 24,
    prompt_name: str = "count_answer",
    progress: Callable[[int, int], None] | None = None,
) -> list[str]:
    """Decode greedily with the canonical generation call used during collection."""

    model.eval()
    responses: list[str] = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        inputs = build_prompt_inputs(
            processor,
            chunk,
            build_messages=build_messages,
            prompt_name=prompt_name,
        ).to(device)
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
        )
        trimmed = [
            output[len(prompt) :]
            for prompt, output in zip(inputs["input_ids"], generated)
        ]
        responses.extend(
            processor.batch_decode(
                trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        )
        if progress is not None:
            progress(min(start + batch_size, len(examples)), len(examples))
    return responses


def score_responses(
    examples: Sequence[CountingExample],
    responses: Sequence[str],
    *,
    answer_min: int | None = 1,
    answer_max: int | None = 20,
) -> list[dict[str, Any]]:
    """Parse responses with the canonical parser and score them per example."""

    if len(examples) != len(responses):
        raise ValueError(f"Response count mismatch: {len(examples)} vs {len(responses)}")
    records: list[dict[str, Any]] = []
    for example, response in zip(examples, responses):
        parsed = parse_count_result(response, low=answer_min, high=answer_max)
        predicted = parsed.value
        records.append(
            {
                "id": example.sample_id,
                "true_answer": example.target_count,
                "predicted_answer": predicted,
                "correct": int(predicted == example.target_count),
                "abs_error": (
                    abs(predicted - example.target_count) if predicted is not None else None
                ),
                "model_response": response,
                "parse_status": parsed.status.value,
                "parse_rule": parsed.rule,
                "parser_version": parsed.parser_version,
            }
        )
    return records


def summarize_records(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Return accuracy, mean absolute error, and parse coverage for one split.

    ``mae`` is computed over parsed predictions only; ``n_unparsed`` reports how
    many responses contributed no numeric value, so the two are read together.
    """

    rows = list(records)
    total = len(rows)
    if total == 0:
        raise ValueError("Cannot summarize an empty record set")
    correct = sum(row["correct"] for row in rows)
    errors = [row["abs_error"] for row in rows if row["abs_error"] is not None]
    return {
        "n": total,
        "n_correct": correct,
        "accuracy": correct / total,
        "n_parsed": len(errors),
        "n_unparsed": total - len(errors),
        "mae": (sum(errors) / len(errors)) if errors else None,
    }

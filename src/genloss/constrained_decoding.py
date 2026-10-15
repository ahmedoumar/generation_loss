"""Finite-string constraints for canonical count generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence


def _flat_token_ids(value: Any) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list) and value and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, list):
        raise TypeError(f"Expected a token-id sequence, got {type(value)!r}")
    return [int(item) for item in value]


def canonical_count_token_sequences(
    tokenizer: object,
    counts: Iterable[int],
) -> tuple[tuple[int, ...], ...]:
    """Tokenize unique canonical count strings such as {17}."""

    encode = getattr(tokenizer, "encode")
    sequences = []
    for count in counts:
        ids = tuple(int(item) for item in encode(f"{{{int(count)}}}", add_special_tokens=False))
        if not ids:
            raise ValueError(f"Canonical count {count} produced no token ids")
        sequences.append(ids)
    unique = tuple(dict.fromkeys(sequences))
    if not unique:
        raise ValueError("At least one finite-answer candidate is required")
    return unique


def terminal_token_ids(
    tokenizer: object,
    eos_token_id: int | Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Resolve one or more legal terminal tokens."""

    value = eos_token_id
    if value is None:
        value = getattr(tokenizer, "eos_token_id", None)
    if value is None:
        raise ValueError("Finite-answer decoding requires an EOS token id")
    if isinstance(value, int):
        return (int(value),)
    terminals = tuple(dict.fromkeys(int(item) for item in value))
    if not terminals:
        raise ValueError("Finite-answer decoding requires a non-empty EOS token-id list")
    return terminals


@dataclass(frozen=True)
class FiniteAnswerConstraint:
    """Callable suitable for Transformers prefix_allowed_tokens_fn."""

    prompt_length: int
    sequences: tuple[tuple[int, ...], ...]
    terminal_ids: tuple[int, ...]

    @property
    def max_answer_tokens(self) -> int:
        return max(len(sequence) for sequence in self.sequences)

    def __call__(self, _batch_id: int, input_ids: Any) -> list[int]:
        ids = _flat_token_ids(input_ids)
        suffix = tuple(ids[self.prompt_length :])
        allowed: set[int] = set()
        complete = False
        for sequence in self.sequences:
            if len(suffix) <= len(sequence) and sequence[: len(suffix)] == suffix:
                if len(suffix) == len(sequence):
                    complete = True
                else:
                    allowed.add(sequence[len(suffix)])
        if complete:
            allowed.update(self.terminal_ids)
        if not allowed:
            allowed.update(self.terminal_ids)
        return sorted(allowed)


@dataclass(frozen=True)
class ValidatedFiniteAnswer:
    """A token-audited finite answer and its legal termination suffix."""

    sequence: tuple[int, ...]
    terminal_id: int
    trailing_ids: tuple[int, ...]


def validate_finite_answer_token_ids(
    generated_ids: Any,
    *,
    sequences: Sequence[Sequence[int]],
    terminal_ids: Sequence[int],
    pad_token_ids: Sequence[int] = (),
) -> ValidatedFiniteAnswer:
    """Require one registered answer followed by a legal terminal token.

    Batched generation may append padding after a row reaches EOS. Such
    padding is accepted only *after* the first legal terminal. A candidate
    without a terminal, an invalid prefix, or any other trailing token is a
    hard error rather than a parser fallback.
    """

    ids = tuple(_flat_token_ids(generated_ids))
    candidates = tuple(tuple(int(token) for token in sequence) for sequence in sequences)
    if not candidates or any(not sequence for sequence in candidates):
        raise ValueError("Finite-answer validation requires nonempty candidate sequences")
    if len(set(candidates)) != len(candidates):
        raise ValueError("Finite-answer candidate token sequences must be unique")
    terminals = tuple(dict.fromkeys(int(token) for token in terminal_ids))
    if not terminals:
        raise ValueError("Finite-answer validation requires at least one terminal token")
    padding = tuple(dict.fromkeys(int(token) for token in pad_token_ids))
    legal_padding = set(padding)

    matches: list[ValidatedFiniteAnswer] = []
    for sequence in candidates:
        if ids[: len(sequence)] != sequence:
            continue
        trailing = ids[len(sequence) :]
        if not trailing or trailing[0] not in terminals:
            continue
        if any(token not in legal_padding for token in trailing[1:]):
            continue
        matches.append(
            ValidatedFiniteAnswer(
                sequence=sequence,
                terminal_id=trailing[0],
                trailing_ids=trailing,
            )
        )
    if len(matches) != 1:
        raise ValueError(
            "Generated token sequence is not exactly one registered finite answer "
            f"followed by legal termination: {list(ids)}"
        )
    return matches[0]


def build_count_constraint(
    tokenizer: object,
    counts: Iterable[int],
    *,
    prompt_length: int,
    eos_token_id: int | Sequence[int] | None = None,
) -> FiniteAnswerConstraint:
    """Build a canonical finite-answer constraint for one padded batch."""

    return FiniteAnswerConstraint(
        prompt_length=int(prompt_length),
        sequences=canonical_count_token_sequences(tokenizer, counts),
        terminal_ids=terminal_token_ids(tokenizer, eos_token_id),
    )

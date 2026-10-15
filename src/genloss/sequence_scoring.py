"""Shared contract for terminal-aware complete-sequence scoring.

A complete count candidate is the likelihood of every decimal-answer token
followed by a generation-stopping event. Qwen accepts more than one EOS token,
so the last event is a categorical union: its log probability is ``logsumexp``
over configured stop-token log probabilities and counts once for mean
normalization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import torch


COMPLETE_SEQUENCE_SCORING_PROTOCOL = "terminal_aware_complete_sequence"
QWEN_CHAT_TEMPLATE_TERMINAL_TOKEN = "<|im_end|>"
QWEN3_VL_REGISTERED_TERMINAL_TOKEN_IDS = (151645, 151643)


def validate_complete_sequence_scorer_protocol(value: Any) -> str:
    """Require the canonical complete-sequence protocol identity."""

    if value != COMPLETE_SEQUENCE_SCORING_PROTOCOL:
        raise ValueError(
            "Complete-sequence scorer protocol mismatch: "
            f"expected={COMPLETE_SEQUENCE_SCORING_PROTOCOL!r}, observed={value!r}"
        )
    return COMPLETE_SEQUENCE_SCORING_PROTOCOL


def normalize_terminal_token_ids(value: Any) -> tuple[int, ...]:
    """Return nonempty, ordered, unique terminal IDs from a config value."""

    if value is None:
        raise ValueError("No terminal token IDs were configured")
    raw_values = value if isinstance(value, (list, tuple, set)) else (value,)
    terminal_ids: list[int] = []
    for raw in raw_values:
        token_id = int(raw)
        if token_id < 0:
            raise ValueError(f"Terminal token IDs must be nonnegative, got {token_id}")
        if token_id not in terminal_ids:
            terminal_ids.append(token_id)
    if not terminal_ids:
        raise ValueError("At least one terminal token ID is required")
    return tuple(terminal_ids)


def _token_id(tokenizer: Any, token: str) -> int:
    converter = getattr(tokenizer, "convert_tokens_to_ids", None)
    token_id = converter(token) if callable(converter) else None
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if token_id is None or int(token_id) < 0 or (
        unk_id is not None and int(token_id) == int(unk_id)
    ):
        encoder = getattr(tokenizer, "encode", None)
        encoded = encoder(token, add_special_tokens=False) if callable(encoder) else []
        if len(encoded) != 1:
            raise ValueError(
                f"Could not resolve canonical terminal token {token!r} to one token ID"
            )
        token_id = encoded[0]
    return int(token_id)


def _token_text(tokenizer: Any, token_id: int) -> str:
    converter = getattr(tokenizer, "convert_ids_to_tokens", None)
    if callable(converter):
        value = converter(int(token_id))
        if value is not None:
            return str(value)
    return f"<token_id:{int(token_id)}>"


@dataclass(frozen=True)
class TerminalTokenPolicy:
    """Authenticated generation-stop policy used by every sequence scorer."""

    terminal_token_ids: tuple[int, ...]
    canonical_terminal_token_id: int
    terminal_tokens: tuple[str, ...]
    source: str
    canonical_terminal_token: str = QWEN_CHAT_TEMPLATE_TERMINAL_TOKEN
    scorer_protocol: str = COMPLETE_SEQUENCE_SCORING_PROTOCOL

    def __post_init__(self) -> None:
        validate_complete_sequence_scorer_protocol(self.scorer_protocol)

    @property
    def canonical_terminal_index(self) -> int:
        return self.terminal_token_ids.index(self.canonical_terminal_token_id)

    def metadata(self) -> dict[str, Any]:
        return {
            "scorer_protocol": self.scorer_protocol,
            "terminal_event_semantics": (
                "logsumexp over all configured model.generate stopping token IDs"
            ),
            "terminal_token_ids": list(self.terminal_token_ids),
            "terminal_tokens": list(self.terminal_tokens),
            "terminal_token_source": self.source,
            "canonical_chat_template_terminal": {
                "token": self.canonical_terminal_token,
                "token_id": self.canonical_terminal_token_id,
            },
            "mean_normalization": (
                "answer-token events plus one terminal event; stop alternatives "
                "do not add denominator events"
            ),
        }


def resolve_terminal_token_policy(
    model: Any,
    tokenizer: Any,
    *,
    canonical_terminal_token: str = QWEN_CHAT_TEMPLATE_TERMINAL_TOKEN,
) -> TerminalTokenPolicy:
    """Resolve the exact stop IDs consumed by ``model.generate``.

    The registered protocol authenticates ``generation_config.eos_token_id``;
    missing or substituted sources fail closed.
    """

    generation_config = getattr(model, "generation_config", None)
    raw_ids = getattr(generation_config, "eos_token_id", None)
    if raw_ids is None:
        raise ValueError(
            "Canonical terminal policy requires model.generation_config.eos_token_id"
        )
    source = "model.generation_config.eos_token_id"
    terminal_ids = normalize_terminal_token_ids(raw_ids)
    canonical_id = _token_id(tokenizer, canonical_terminal_token)
    if canonical_id not in terminal_ids:
        raise ValueError(
            f"Canonical Qwen chat-template terminal {canonical_terminal_token!r} "
            f"(id={canonical_id}) is absent from configured generation stop IDs "
            f"{list(terminal_ids)}"
        )
    if terminal_ids != QWEN3_VL_REGISTERED_TERMINAL_TOKEN_IDS:
        raise ValueError(
            "Frozen Qwen3-VL generation stop IDs changed: "
            f"expected={list(QWEN3_VL_REGISTERED_TERMINAL_TOKEN_IDS)}, "
            f"observed={list(terminal_ids)}"
        )
    return TerminalTokenPolicy(
        terminal_token_ids=terminal_ids,
        canonical_terminal_token_id=canonical_id,
        terminal_tokens=tuple(_token_text(tokenizer, token_id) for token_id in terminal_ids),
        source=source,
        canonical_terminal_token=canonical_terminal_token,
        scorer_protocol=COMPLETE_SEQUENCE_SCORING_PROTOCOL,
    )


def validate_complete_stop_policy_metadata(value: Any) -> dict[str, Any]:
    """Fail closed unless metadata matches the canonical Qwen policy identity."""

    if not isinstance(value, dict):
        raise ValueError("Complete-stop terminal policy metadata is missing")
    expected = {
        "scorer_protocol": COMPLETE_SEQUENCE_SCORING_PROTOCOL,
        "terminal_token_ids": list(QWEN3_VL_REGISTERED_TERMINAL_TOKEN_IDS),
        "terminal_token_source": "model.generation_config.eos_token_id",
        "canonical_chat_template_terminal": {
            "token": QWEN_CHAT_TEMPLATE_TERMINAL_TOKEN,
            "token_id": QWEN3_VL_REGISTERED_TERMINAL_TOKEN_IDS[0],
        },
        "terminal_event_semantics": (
            "logsumexp over all configured model.generate stopping token IDs"
        ),
        "mean_normalization": (
            "answer-token events plus one terminal event; stop alternatives "
            "do not add denominator events"
        ),
    }
    mismatches = {
        field: {"expected": expected_value, "observed": value.get(field)}
        for field, expected_value in expected.items()
        if value.get(field) != expected_value
    }
    if mismatches:
        raise ValueError(f"Complete-stop terminal policy mismatch: {mismatches}")
    return value

def candidate_prefixes(
    candidate_ids: Mapping[int, Sequence[int]],
) -> tuple[tuple[int, ...], ...]:
    """Return all unique nonempty answer prefixes in parent-before-child order."""

    prefixes: set[tuple[int, ...]] = set()
    for candidate, raw_ids in candidate_ids.items():
        ids = tuple(int(token_id) for token_id in raw_ids)
        if not ids:
            raise ValueError(f"Candidate {candidate} produced no answer token IDs")
        if any(token_id < 0 for token_id in ids):
            raise ValueError(
                f"Candidate {candidate} contains a negative token ID: {list(ids)}"
            )
        for length in range(1, len(ids) + 1):
            prefixes.add(ids[:length])
    return tuple(sorted(prefixes, key=lambda prefix: (len(prefix), prefix)))


def scoring_target_token_ids(
    candidate_ids: Mapping[int, Sequence[int]],
    terminal_token_ids: Iterable[int],
) -> tuple[int, ...]:
    """Return the compact target vocabulary needed by a candidate set."""

    targets = {
        int(token_id)
        for ids in candidate_ids.values()
        for token_id in ids
    }
    targets.update(normalize_terminal_token_ids(tuple(terminal_token_ids)))
    return tuple(sorted(targets))


def terminal_event_logprob(
    selected_log_probs: torch.Tensor,
    *,
    target_column_by_token_id: Mapping[int, int],
    terminal_token_ids: Iterable[int],
) -> torch.Tensor:
    """Collapse accepted stop-token alternatives into one terminal event."""

    terminal_ids = normalize_terminal_token_ids(tuple(terminal_token_ids))
    try:
        columns = [int(target_column_by_token_id[token_id]) for token_id in terminal_ids]
    except KeyError as exc:
        raise ValueError(
            f"Terminal token ID {int(exc.args[0])} is absent from scored targets"
        ) from exc
    index = torch.tensor(columns, device=selected_log_probs.device, dtype=torch.long)
    return torch.logsumexp(selected_log_probs.index_select(-1, index), dim=-1)


def complete_sequence_event_count(answer_token_ids: Sequence[int]) -> int:
    """Count answer-token events plus exactly one terminal event."""

    if not answer_token_ids:
        raise ValueError("A complete candidate must contain at least one answer token")
    return len(answer_token_ids) + 1


def candidate_tokenization_metadata(
    *,
    count: int,
    site: str,
    continuation: str,
    answer_token_ids: Sequence[int],
    terminal_policy: TerminalTokenPolicy,
) -> dict[str, Any]:
    """Build the canonical tokenization row with explicit score semantics."""

    answer_ids = [int(token_id) for token_id in answer_token_ids]
    n_events = complete_sequence_event_count(answer_ids)
    return {
        "site": site,
        "count": int(count),
        "continuation": continuation,
        # These fields describe answer-token events only.
        "token_ids": " ".join(map(str, answer_ids)),
        "n_tokens": len(answer_ids),
        "answer_token_ids": " ".join(map(str, answer_ids)),
        "n_answer_tokens": len(answer_ids),
        "terminal_token_ids": " ".join(
            map(str, terminal_policy.terminal_token_ids)
        ),
        "canonical_terminal_token": terminal_policy.canonical_terminal_token,
        "canonical_terminal_token_id": terminal_policy.canonical_terminal_token_id,
        "canonical_complete_token_ids": " ".join(
            map(str, answer_ids + [terminal_policy.canonical_terminal_token_id])
        ),
        "n_scored_events": n_events,
        "scorer_protocol": terminal_policy.scorer_protocol,
    }


CANDIDATE_TOKENIZATION_FIELDS = (
    "site",
    "count",
    "continuation",
    "token_ids",
    "n_tokens",
    "answer_token_ids",
    "n_answer_tokens",
    "terminal_token_ids",
    "canonical_terminal_token",
    "canonical_terminal_token_id",
    "canonical_complete_token_ids",
    "n_scored_events",
    "scorer_protocol",
)

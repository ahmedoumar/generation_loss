"""Pure utilities for the post-hoc canonical LoRA extension.

The extension compares fixed-budget multi-domain presentation orders and
defines model-size-independent contiguous layer thirds for interventions.
Every ordering decision is SHA-256 ranked, avoiding dependence on ambient RNG
state or Python container order.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Mapping, Sequence

from genloss.finetuning import CountingExample

SCHEDULE_NAMES: tuple[str, ...] = (
    "balanced_mixed",
    "curriculum_easy_to_hard",
    "curriculum_hard_to_easy",
)
DOMAIN_ORDER: tuple[str, ...] = ("d0", "d1", "d2")


@dataclass(frozen=True)
class TaggedExample:
    domain: str
    example: CountingExample
    repeat: int


def stable_digest(*parts: object) -> str:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def select_count_balanced_examples(
    examples_by_domain: Mapping[str, Mapping[str, CountingExample]],
    train_ids: Sequence[str],
    *,
    per_count: int,
    seed: int,
) -> dict[str, tuple[CountingExample, ...]]:
    """Select the same number per target count from every training domain."""

    if per_count <= 0:
        raise ValueError("per_count must be positive")
    selected: dict[str, tuple[CountingExample, ...]] = {}
    expected_ids = tuple(str(value) for value in train_ids)
    for domain in DOMAIN_ORDER:
        if domain not in examples_by_domain:
            raise ValueError(f"Missing domain {domain}")
        examples = examples_by_domain[domain]
        missing = [sample_id for sample_id in expected_ids if sample_id not in examples]
        if missing:
            raise ValueError(f"{domain} is missing training IDs, e.g. {missing[:3]}")
        by_count: dict[int, list[CountingExample]] = {}
        for sample_id in expected_ids:
            example = examples[sample_id]
            by_count.setdefault(int(example.target_count), []).append(example)
        if sorted(by_count) != list(range(1, 21)):
            raise ValueError(f"{domain} target-count support is not 1..20")
        domain_selected: list[CountingExample] = []
        for count in range(1, 21):
            candidates = sorted(
                by_count[count],
                key=lambda example: stable_digest(
                    "subset", seed, domain, count, example.sample_id
                ),
            )
            if len(candidates) < per_count:
                raise ValueError(
                    f"{domain} count {count} has {len(candidates)} candidates, "
                    f"needs {per_count}"
                )
            domain_selected.extend(candidates[:per_count])
        if len({example.sample_id for example in domain_selected}) != 20 * per_count:
            raise RuntimeError(f"{domain} selection contains duplicate IDs")
        selected[domain] = tuple(domain_selected)
    return selected


def build_presentation_schedule(
    selected: Mapping[str, Sequence[CountingExample]],
    *,
    schedule_name: str,
    repeats: int,
    seed: int,
) -> tuple[TaggedExample, ...]:
    """Return a fixed presentation order with identical multisets across arms."""

    if schedule_name not in SCHEDULE_NAMES:
        raise ValueError(
            f"Unknown schedule {schedule_name!r}; expected one of {SCHEDULE_NAMES}"
        )
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    for domain in DOMAIN_ORDER:
        if domain not in selected:
            raise ValueError(f"Missing selected examples for {domain}")

    rows: list[TaggedExample] = []
    if schedule_name == "balanced_mixed":
        for repeat in range(repeats):
            block = [
                TaggedExample(domain, example, repeat)
                for domain in DOMAIN_ORDER
                for example in selected[domain]
            ]
            block.sort(
                key=lambda tagged: stable_digest(
                    "schedule",
                    seed,
                    schedule_name,
                    repeat,
                    tagged.domain,
                    tagged.example.sample_id,
                )
            )
            rows.extend(block)
    else:
        domains = (
            DOMAIN_ORDER
            if schedule_name == "curriculum_easy_to_hard"
            else tuple(reversed(DOMAIN_ORDER))
        )
        for domain in domains:
            for repeat in range(repeats):
                block = [
                    TaggedExample(domain, example, repeat)
                    for example in selected[domain]
                ]
                block.sort(
                    key=lambda tagged: stable_digest(
                        "schedule",
                        seed,
                        schedule_name,
                        domain,
                        repeat,
                        tagged.example.sample_id,
                    )
                )
                rows.extend(block)

    expected = repeats * sum(len(selected[domain]) for domain in DOMAIN_ORDER)
    if len(rows) != expected:
        raise RuntimeError(f"Schedule length {len(rows)} != {expected}")
    counts = {
        domain: sum(tagged.domain == domain for tagged in rows)
        for domain in DOMAIN_ORDER
    }
    expected_per_domain = repeats * len(selected[DOMAIN_ORDER[0]])
    if set(counts.values()) != {expected_per_domain}:
        raise RuntimeError(f"Unbalanced schedule counts: {counts}")
    return tuple(rows)


def selection_sha256(
    selected: Mapping[str, Sequence[CountingExample]],
) -> str:
    lines = [
        f"{domain},{example.target_count},{example.sample_id}"
        for domain in DOMAIN_ORDER
        for example in selected[domain]
    ]
    return hashlib.sha256(("\n".join(lines) + "\n").encode("utf-8")).hexdigest()


def schedule_sha256(schedule: Sequence[TaggedExample]) -> str:
    lines = [
        f"{index},{tagged.domain},{tagged.example.target_count},"
        f"{tagged.example.sample_id},{tagged.repeat}"
        for index, tagged in enumerate(schedule)
    ]
    return hashlib.sha256(("\n".join(lines) + "\n").encode("utf-8")).hexdigest()


def contiguous_layer_thirds(layer_indices: Sequence[int]) -> dict[str, tuple[int, ...]]:
    """Partition a consecutive decoder into near-equal early/middle/late thirds."""

    unique = sorted(set(int(value) for value in layer_indices))
    if not unique or unique != list(range(unique[-1] + 1)):
        raise ValueError(f"Layer indices must be consecutive from zero, got {unique}")
    base, remainder = divmod(len(unique), 3)
    sizes = [base + int(index < remainder) for index in range(3)]
    if min(sizes) <= 0:
        raise ValueError("At least three decoder layers are required")
    out: dict[str, tuple[int, ...]] = {}
    start = 0
    for label, size in zip(("early", "middle", "late"), sizes):
        out[label] = tuple(unique[start : start + size])
        start += size
    if tuple(value for group in out.values() for value in group) != tuple(unique):
        raise RuntimeError("Layer-third partition does not cover the decoder")
    return out


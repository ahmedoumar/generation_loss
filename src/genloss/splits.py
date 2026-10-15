"""Split helpers with explicit validation support."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def stratified_train_val_test_split(
    rows: Sequence[dict[str, Any]],
    *,
    label_key: str,
    seed: int,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return stratified train/validation/test splits.

    This keeps selection decisions off the test set. Fractions are applied per
    class, with small classes falling back to deterministic shuffled allocation.
    """

    if train_frac <= 0 or val_frac < 0 or train_frac + val_frac >= 1:
        raise ValueError("Expected train_frac > 0, val_frac >= 0, and train_frac + val_frac < 1.")

    rng = random.Random(seed)
    by_label: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_label[row[label_key]].append(dict(row))

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []

    for label_rows in by_label.values():
        shuffled = list(label_rows)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = max(1, int(round(n * train_frac))) if n >= 3 else max(0, n - 1)
        n_val = int(round(n * val_frac)) if n - n_train >= 2 else 0
        n_train = min(n_train, n)
        n_val = min(n_val, max(0, n - n_train))

        train.extend(shuffled[:n_train])
        val.extend(shuffled[n_train : n_train + n_val])
        test.extend(shuffled[n_train + n_val :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def split_ids_from_rows(
    train: Sequence[dict[str, Any]],
    val: Sequence[dict[str, Any]],
    test: Sequence[dict[str, Any]],
    *,
    id_key: str = "id",
) -> dict[str, list[str]]:
    """Return JSON-serializable split ids from split row lists."""

    return {
        "train": [str(row[id_key]) for row in train],
        "val": [str(row[id_key]) for row in val],
        "test": [str(row[id_key]) for row in test],
    }


def write_split_file(path: str | Path, split_ids: dict[str, Sequence[str]]) -> None:
    """Write ``{"train": [...], "val": [...], "test": [...]}`` split ids."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {name: [str(item) for item in split_ids.get(name, [])] for name in ("train", "val", "test")}
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_split_file(path: str | Path) -> dict[str, list[str]]:
    """Load and validate a canonical split-id file."""

    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected split file object at {path}")
    split_ids: dict[str, list[str]] = {}
    seen: set[str] = set()
    for name in ("train", "val", "test"):
        values = payload.get(name)
        if not isinstance(values, list):
            raise ValueError(f"Split file {path} is missing list field {name!r}")
        ids = [str(value) for value in values]
        if len(set(ids)) != len(ids):
            duplicate_ids = sorted(
                sample_id for sample_id, count in Counter(ids).items()
                if count > 1
            )[:5]
            raise ValueError(
                f"Split file {path} has duplicate ids within split {name!r}: {duplicate_ids}"
            )
        overlap = seen & set(ids)
        if overlap:
            sample = sorted(overlap)[:5]
            raise ValueError(f"Split file {path} has duplicate ids across splits: {sample}")
        seen.update(ids)
        split_ids[name] = ids
    return split_ids


def rows_from_split_ids(
    rows: Sequence[dict[str, Any]],
    split_ids: dict[str, Sequence[str]],
    *,
    id_key: str = "id",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Materialize split rows in the exact order stored in a split-id file."""

    by_id = {str(row[id_key]): dict(row) for row in rows}
    out: list[list[dict[str, Any]]] = []
    for name in ("train", "val", "test"):
        part: list[dict[str, Any]] = []
        missing: list[str] = []
        for sample_id in split_ids[name]:
            row = by_id.get(str(sample_id))
            if row is None:
                missing.append(str(sample_id))
            else:
                part.append(row)
        if missing:
            sample = ", ".join(missing[:5])
            raise KeyError(f"{len(missing)} ids from split {name!r} were not found in rows: {sample}")
        out.append(part)
    return out[0], out[1], out[2]

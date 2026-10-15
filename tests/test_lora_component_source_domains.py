from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str, filename: str):
    path = REPO_ROOT / "scripts" / "finetuning" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LOCALIZATION = load_script(
    "component_localization_source_domains",
    "analyze_lora_component_localization.py",
)
REPRESENTATIONS = load_script(
    "component_representations_source_domains",
    "analyze_lora_component_representations.py",
)


def synthetic_bootstrap_cache() -> dict[tuple[str, int], dict[str, np.ndarray]]:
    cache = {}
    for _, model, _ in LOCALIZATION.MODELS:
        for domain in (0, 1, 2):
            values = {}
            for index, method in enumerate(LOCALIZATION.METHODS):
                observed = np.asarray(
                    [(sample + index + domain) % 3 == 0 for sample in range(12)],
                    dtype=np.float64,
                )
                values[method] = observed
                values[f"{method}__bootstrap"] = np.full(9, observed.mean())
            cache[(model, domain)] = values
    return cache


def test_source_domain_controls_primary_and_transfer_partitions() -> None:
    cache = synthetic_bootstrap_cache()
    primary, secondary = LOCALIZATION.build_primary_and_secondary(
        cache,
        source_domain=1,
    )
    assert len(primary) == 10
    assert set(primary["test_distractor_groups"]) == {1}
    assert len(secondary) == 20
    assert set(secondary["test_distractor_groups"]) == {0, 2}

    degradation = LOCALIZATION.build_transfer_degradation(
        cache,
        source_domain=2,
    )
    assert set(degradation["source_domain"]) == {2}
    assert set(degradation["target_domain"]) == {0, 1}


def test_budget_trigger_reads_selected_source_tree(tmp_path: Path) -> None:
    for _, _, tag in LOCALIZATION.MODELS:
        for family, accuracy in (("attention", 0.6), ("mlp", 0.7)):
            directory = tmp_path / "lora_2d_components" / f"{family}_r16" / tag
            directory.mkdir(parents=True)
            (directory / "summary.json").write_text(
                json.dumps({"selected_val_accuracy": accuracy}),
                encoding="utf-8",
            )
    audit, inputs = LOCALIZATION.build_trigger_audit(
        tmp_path,
        source_domain=2,
    )
    assert len(audit) == 2
    assert audit["budget_matched_sensitivity_triggered"].all()
    assert all("lora_2d_components" in str(path) for path in inputs.values())


def test_representation_inventory_uses_declared_source_train_cell(
    tmp_path: Path,
) -> None:
    payload = {
        "ids": ["a", "b"],
        "true_answer": torch.tensor([1, 2]),
        "shape": [2, 3, 4],
        "split": "placeholder",
        "test_distractor_groups": 0,
        "prompt_final": torch.ones(2, 3, 4),
        "visual_mean": torch.ones(2, 3, 4),
    }
    for _, _, tag in REPRESENTATIONS.MODELS:
        for _, source, variant in REPRESENTATIONS.METHODS:
            for split, domains in (("train", (2,)), ("test", (0, 1, 2))):
                for domain in domains:
                    path = REPRESENTATIONS.path_for(
                        tmp_path,
                        tag,
                        source,
                        variant,
                        split,
                        domain,
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    cell = dict(payload)
                    cell["split"] = split
                    cell["test_distractor_groups"] = domain
                    torch.save(cell, path)

    inventory = REPRESENTATIONS.inventory(tmp_path, source_domain=2)
    train = inventory.loc[inventory["split"] == "train"]
    assert len(train) == len(REPRESENTATIONS.MODELS) * len(
        REPRESENTATIONS.METHODS
    )
    assert set(train["test_distractor_groups"]) == {2}

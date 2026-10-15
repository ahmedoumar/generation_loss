#!/usr/bin/env python3
"""Collect decoder representations for component LoRA localization.

Each process loads one adapter checkpoint. A full adapter yields four
intervention states (raw/all residuals off, full, Attention off, MLP off);
a component adapter yields its independently trained state. For each state,
the script stores prompt-final and visual-token-mean hidden states at every
decoder layer for source-domain train and matched 0D/1D/2D test examples.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
GENERATION_DIR = SCRIPTS_DIR / "generate_response_and_activation"
for candidate in (str(SRC_DIR), str(SCRIPTS_DIR), str(GENERATION_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from genloss.artifacts import (
    dataset_fingerprint,
    fingerprint_id,
    prepare_output_dir,
)
from genloss.finetuning import (
    build_prompt_inputs,
    load_counting_examples,
    move_to_device,
    split_examples,
)
from genloss.lora import (
    LoRAConfig,
    LoRALinear,
    inject_lora,
    load_lora_state_dict,
)
from genloss.manifest import write_manifest

SCHEMA_VERSION = "lora-component-representations-v2-source-domain"
FAMILY_TARGETS = {
    "attention": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
}
FULL_TARGETS = frozenset(
    target for targets in FAMILY_TARGETS.values() for target in targets
)
VARIANTS = {
    "full": (
        ("raw", ("attention", "mlp")),
        ("full_lora", ()),
        ("full_lora_no_attention", ("attention",)),
        ("full_lora_no_mlp", ("mlp",)),
    ),
    "attention": (("attention_only", ()),),
    "mlp": (("mlp_only", ()),),
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def language_model_root(model: torch.nn.Module) -> torch.nn.Module:
    inner = getattr(model, "model", None)
    language_model = getattr(inner, "language_model", None)
    if language_model is None:
        raise ValueError("Expected model.model.language_model on a Qwen3-VL checkpoint.")
    return language_model


def projection_name(module_name: str) -> str:
    return module_name.rsplit(".", 1)[-1]


def collect_lora_modules(model: torch.nn.Module) -> dict[str, LoRALinear]:
    modules = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
    }
    if not modules:
        raise RuntimeError("No LoRA modules found after adapter injection.")
    return modules


def audit_adapter_scope(
    model: torch.nn.Module,
    *,
    adapter_kind: str,
    config: LoRAConfig,
    injected: Sequence[str],
) -> dict[str, Any]:
    expected = (
        FULL_TARGETS
        if adapter_kind == "full"
        else frozenset(FAMILY_TARGETS[adapter_kind])
    )
    if set(config.target_modules) != expected:
        raise ValueError(
            f"{adapter_kind}: configured targets {config.target_modules}, "
            f"expected {sorted(expected)}"
        )
    modules = collect_lora_modules(model)
    if len(modules) != len(injected):
        raise RuntimeError(
            f"Adapter count mismatch: modules={len(modules)}, injected={len(injected)}"
        )
    counts: Counter[str] = Counter()
    forbidden = []
    for name in modules:
        counts[projection_name(name)] += 1
        if "language_model" not in name:
            forbidden.append(name)
        if any(token in name.lower() for token in ("visual", "vision", "lm_head")):
            forbidden.append(name)
    if forbidden:
        raise RuntimeError(f"Forbidden non-decoder adapters: {forbidden[:10]}")
    return {
        "adapter_kind": adapter_kind,
        "target_modules": sorted(expected),
        "module_count": len(modules),
        "module_count_by_projection": dict(sorted(counts.items())),
        "all_modules_under_language_model": True,
        "vision_lora_module_count": 0,
        "lm_head_lora_module_count": 0,
    }


def set_variant(
    modules: dict[str, LoRALinear],
    original_scalings: dict[str, float],
    disabled_families: Sequence[str],
) -> None:
    disabled_targets = {
        target
        for family in disabled_families
        for target in FAMILY_TARGETS[family]
    }
    for name, module in modules.items():
        module.scaling = (
            0.0
            if projection_name(name) in disabled_targets
            else original_scalings[name]
        )


def load_examples(
    *,
    data_dir: Path,
    ids: Sequence[str],
    prompt_name: str,
    label_key: str,
) -> list[Any]:
    examples = split_examples(
        load_counting_examples(
            data_dir,
            prompt_name=prompt_name,
            label_key=label_key,
        ),
        ids,
    )
    if [example.sample_id for example in examples] != list(ids):
        raise ValueError(f"Example order mismatch for {data_dir}")
    return examples


def collect_cell(
    *,
    model: torch.nn.Module,
    processor: Any,
    examples: Sequence[Any],
    build_messages: Any,
    device: Any,
    prompt_name: str,
    batch_size: int,
    image_token_id: int,
) -> dict[str, Any]:
    prompt_chunks = []
    visual_chunks = []
    visual_counts = []
    n_layers = None
    hidden_size = None

    model.eval()
    with torch.inference_mode():
        for start in range(0, len(examples), batch_size):
            chunk = examples[start : start + batch_size]
            inputs = build_prompt_inputs(
                processor,
                chunk,
                build_messages=build_messages,
                prompt_name=prompt_name,
            )
            inputs = move_to_device(dict(inputs), device)
            output = model(
                **inputs,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
            hidden_states = output.hidden_states
            if hidden_states is None:
                raise RuntimeError("Model did not return hidden states.")
            if n_layers is None:
                n_layers = len(hidden_states)
                hidden_size = int(hidden_states[0].shape[-1])
            elif len(hidden_states) != n_layers:
                raise RuntimeError("Hidden-state layer count changed across batches.")

            attention_mask = inputs["attention_mask"].to(dtype=torch.bool)
            positions = torch.arange(
                attention_mask.shape[1],
                device=attention_mask.device,
            ).unsqueeze(0)
            last_indices = torch.where(
                attention_mask,
                positions,
                torch.full_like(positions, -1),
            ).argmax(dim=1)
            image_mask = (
                (inputs["input_ids"] == int(image_token_id))
                & attention_mask
            )
            counts = image_mask.sum(dim=1)
            if torch.any(counts <= 0):
                raise RuntimeError("At least one example has no visual token positions.")

            batch_indices = torch.arange(
                attention_mask.shape[0],
                device=attention_mask.device,
            )
            prompt_layers = []
            visual_layers = []
            visual_mask = image_mask.unsqueeze(-1)
            for hidden in hidden_states:
                prompt_layers.append(hidden[batch_indices, last_indices, :])
                visual_layers.append(
                    (hidden * visual_mask).sum(dim=1)
                    / counts.to(hidden.dtype).unsqueeze(1)
                )
            prompt_chunks.append(
                torch.stack(prompt_layers, dim=1).to(
                    device="cpu",
                    dtype=torch.float16,
                )
            )
            visual_chunks.append(
                torch.stack(visual_layers, dim=1).to(
                    device="cpu",
                    dtype=torch.float16,
                )
            )
            visual_counts.append(counts.to(device="cpu", dtype=torch.int32))
            del output, hidden_states, inputs

            completed = min(start + batch_size, len(examples))
            if completed % max(batch_size, 80) == 0 or completed == len(examples):
                print(
                    f"  collected {completed}/{len(examples)} examples",
                    flush=True,
                )

    prompt_final = torch.cat(prompt_chunks, dim=0)
    visual_mean = torch.cat(visual_chunks, dim=0)
    counts_tensor = torch.cat(visual_counts, dim=0)
    if prompt_final.shape != visual_mean.shape:
        raise RuntimeError("Prompt-final and visual-mean tensor shapes differ.")
    return {
        "schema_version": SCHEMA_VERSION,
        "ids": [example.sample_id for example in examples],
        "true_answer": torch.tensor(
            [example.target_count for example in examples],
            dtype=torch.int16,
        ),
        "prompt_final": prompt_final,
        "visual_mean": visual_mean,
        "visual_token_count": counts_tensor,
        "shape": list(prompt_final.shape),
        "n_decoder_layers_plus_embedding": n_layers,
        "hidden_size": hidden_size,
        "storage_dtype": "float16",
    }


def collect(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    source_domain = int(args.train_distractor_groups)
    output_dir = prepare_output_dir(
        Path(args.output_dir).resolve(),
        overwrite=args.overwrite,
    )
    split_path = Path(args.split_file).resolve()
    split = json.loads(split_path.read_text(encoding="utf-8"))
    train_ids = [str(value) for value in split["train"]]
    test_ids = [str(value) for value in split["test"]]
    if args.max_samples_per_cell is not None:
        train_ids = train_ids[: args.max_samples_per_cell]
        test_ids = test_ids[: args.max_samples_per_cell]

    domain_dirs = {
        0: Path(args.zero_distractor_dir).resolve(),
        1: Path(args.one_distractor_dir).resolve(),
        2: Path(args.two_distractor_dir).resolve(),
    }
    conditions = [
        ("train", source_domain, domain_dirs[source_domain], train_ids),
        *(("test", domain, domain_dirs[domain], test_ids) for domain in (0, 1, 2)),
    ]
    examples_by_cell = {}
    fingerprints = {}
    for split_name, domain, data_dir, ids in conditions:
        examples_by_cell[(split_name, domain)] = load_examples(
            data_dir=data_dir,
            ids=ids,
            prompt_name=args.prompt_name,
            label_key=args.label_key,
        )
        fingerprints[str(domain)] = dataset_fingerprint(data_dir)

    import get_activation_counting as gac
    from counting_vlm_backend import normalize_model_tag

    model, processor = gac.load_qwen_model_and_processor(args.model_id)
    device = gac.get_model_device(model)
    model.config.use_cache = False
    model_tag = normalize_model_tag(args.model_id)

    adapter_path = Path(args.lora_adapter).resolve()
    adapter_payload = torch_load(adapter_path)
    config_payload = adapter_payload["lora_config"]
    config = LoRAConfig(
        rank=int(config_payload["rank"]),
        alpha=float(config_payload["alpha"]),
        dropout=float(config_payload["dropout"]),
        target_modules=tuple(config_payload["target_modules"]),
    )
    injected = inject_lora(language_model_root(model), config)
    load_lora_state_dict(model, adapter_payload["state_dict"])
    model.to(device)
    scope_audit = audit_adapter_scope(
        model,
        adapter_kind=args.adapter_kind,
        config=config,
        injected=injected,
    )
    modules = collect_lora_modules(model)
    original_scalings = {
        name: float(module.scaling) for name, module in modules.items()
    }
    image_token_id = int(model.config.image_token_id)

    outputs: dict[str, Path] = {}
    cell_records = []
    for variant, disabled_families in VARIANTS[args.adapter_kind]:
        set_variant(modules, original_scalings, disabled_families)
        active_modules = sum(
            int(module.scaling != 0.0) for module in modules.values()
        )
        for split_name, domain, data_dir, _ in conditions:
            examples = examples_by_cell[(split_name, domain)]
            print(
                f"{model_tag}: variant={variant}, split={split_name}, "
                f"condition={domain}D, n={len(examples)}",
                flush=True,
            )
            payload = collect_cell(
                model=model,
                processor=processor,
                examples=examples,
                build_messages=gac.build_qwen_messages,
                device=device,
                prompt_name=args.prompt_name,
                batch_size=args.batch_size,
                image_token_id=image_token_id,
            )
            payload.update(
                {
                    "model_id": args.model_id,
                    "model_tag": model_tag,
                    "adapter_kind": args.adapter_kind,
                    "variant": variant,
                    "disabled_families": list(disabled_families),
                    "active_lora_module_count": active_modules,
                    "split": split_name,
                    "train_distractor_groups": source_domain,
                    "test_distractor_groups": domain,
                    "prompt_name": args.prompt_name,
                    "image_token_id": image_token_id,
                    "dataset_fingerprint_id": fingerprint_id(
                        fingerprints[str(domain)]
                    ),
                }
            )
            filename = (
                f"representations__{variant}__{split_name}__d{domain}.pt"
            )
            path = output_dir / filename
            torch.save(
                payload,
                path,
                _use_new_zipfile_serialization=False,
            )
            outputs[filename.replace(".", "_")] = path
            cell_records.append(
                {
                    "variant": variant,
                    "disabled_families": list(disabled_families),
                    "active_lora_module_count": active_modules,
                    "split": split_name,
                    "condition": domain,
                    "n": len(examples),
                    "shape": payload["shape"],
                    "path": str(path),
                }
            )

    set_variant(modules, original_scalings, ())
    summary = {
        "schema_version": SCHEMA_VERSION,
        "model_id": args.model_id,
        "model_tag": model_tag,
        "adapter_kind": args.adapter_kind,
        "train_distractor_groups": source_domain,
        "adapter_selected_epoch": adapter_payload.get("selected_epoch"),
        "lora_config": config.to_dict(),
        "scope_audit": scope_audit,
        "image_token_id": image_token_id,
        "token_summaries": {
            "prompt_final": "final attended prompt token",
            "visual_mean": "mean over input_ids == image_token_id",
        },
        "storage_dtype": "float16",
        "compute_dtype": "model loaded dtype",
        "cells": cell_records,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    outputs["summary_json"] = summary_path
    write_manifest(
        output_dir / "run_manifest.json",
        args=args,
        repo_root=REPO_ROOT,
        inputs={
            "split_file": split_path,
            "zero_distractor_metadata": domain_dirs[0] / "metadata.jsonl",
            "one_distractor_metadata": domain_dirs[1] / "metadata.jsonl",
            "two_distractor_metadata": domain_dirs[2] / "metadata.jsonl",
            "lora_adapter": adapter_path,
            "lora_module": SRC_DIR / "genloss" / "lora.py",
            "protocol": (
                REPO_ROOT
                / "docs/preregistration_amendments/"
                "2026-08-04_one_two_distractor_lora_component_localization.md"
            ),
            "collector": Path(__file__).resolve(),
        },
        outputs=outputs,
        notes=(
            "Every-layer prompt-final and visual-token-mean representations "
            "for component LoRA localization; float16 storage, no generation."
        ),
        extra={"schema_version": SCHEMA_VERSION},
    )
    print(f"Wrote representation cells to {output_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", required=True)
    parser.add_argument(
        "--train_distractor_groups",
        type=int,
        choices=(0, 1, 2),
        default=0,
    )
    parser.add_argument("--lora_adapter", required=True)
    parser.add_argument(
        "--adapter_kind",
        choices=("full", "attention", "mlp"),
        required=True,
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--zero_distractor_dir",
        default="data/color_count_0distractor_1800",
    )
    parser.add_argument(
        "--one_distractor_dir",
        default="data/color_count_1distractor_1800",
    )
    parser.add_argument(
        "--two_distractor_dir",
        default="data/three_color_reference_1800",
    )
    parser.add_argument(
        "--split_file",
        default="data/splits/matched_counting_seed42.json",
    )
    parser.add_argument("--prompt_name", default="count_answer")
    parser.add_argument("--label_key", default="count")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_samples_per_cell", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    collect(parse_args())

#!/usr/bin/env python3
"""Collect paired final-prompt representations from canonical LoRA checkpoints.

The raw reference is an actual bare-model forward. Native BF16 Safetensors
caches contain only one token per example at each decoder block, with input
and final RMSNorm recorded separately. Family knockouts disable adapter
residuals, never the pretrained attention/MLP weights.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"),
               str(ROOT / "scripts/generate_response_and_activation")]
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from safetensors.torch import load_file

from genloss.artifacts import sha256_file, sha256_tree
from genloss.finetuning import build_prompt_inputs, load_counting_examples, split_examples, move_to_device
from genloss.lora import LoRAConfig, LoRALinear, inject_lora, load_lora_state_dict, audit_injected_scope
from genloss.representation_cache import PromptFinalCapture, final_positions, save_cache, validate_cache
from genloss.run_artifacts import write_json_atomic

DEFAULT_PROTOCOL = ROOT / "configs/analysis/canonical_representation_similarity_v1.json"
DEFAULT_OUTPUT = ROOT / "results/canonical_representation_similarity_v1"
METHODS = ["full_r16", "attention_r16", "mlp_r16", "attention_parameter_matched"]
SCHEDULES = ["balanced_mixed", "curriculum_easy_to_hard", "curriculum_hard_to_easy"]
FAMILIES = {
    "attention": {"q_proj", "k_proj", "v_proj", "o_proj"},
    "mlp": {"gate_proj", "up_proj", "down_proj"},
}

def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def cases_for(tag):
    cases = [dict(condition="raw", source_domain="none", method="raw",
                  disabled_family="none", checkpoint=None, group="raw")]
    for domain in ["d0", "d1", "d2"]:
        for method in METHODS:
            path = ROOT / "results/canonical_lora_v1" / tag / domain / method / "seed_42/selected_checkpoint/lora_adapter.pt"
            case = dict(condition=f"canonical/{domain}/{method}", source_domain=domain,
                        method=method, disabled_family="none", checkpoint=str(path), group="canonical")
            cases.append(case)
            if method == "full_r16":
                for family in FAMILIES:
                    cases.append({**case, "condition": case["condition"] + f"_{family}_off",
                                  "disabled_family": family})
    for schedule in SCHEDULES:
        path = ROOT / "results/canonical_lora_extension_v1/training" / tag / schedule / "seed_42/selected_checkpoint/lora_adapter.pt"
        cases.append(dict(condition=f"extension/{schedule}", source_domain=schedule,
                          method="full_r16", disabled_family="none", checkpoint=str(path), group="extension"))
    return cases

def model_spec(parent, size):
    return next(x for x in parent["models"] if x["model_tag"] == f"Qwen3-VL-{size}-Instruct")

def preflight(args):
    protocol = json.loads(args.protocol.read_text())
    parent_path = ROOT / protocol["parent_protocol"]
    parent = json.loads(parent_path.read_text())
    split_path = ROOT / parent["split"]["path"]
    if sha256_file(split_path) != parent["split"]["sha256"]:
        raise ValueError("Canonical split hash mismatch")
    split = json.loads(split_path.read_text())
    ids = list(map(str, split["test"]))
    if len(ids) != 360 or len(set(ids)) != 360:
        raise ValueError("Expected 360 unique held-out test IDs")
    if set(ids) & (set(split["train"]) | set(split["val"])):
        raise ValueError("Test split overlaps train/validation")
    for domain in parent["domains"]:
        if sha256_file(ROOT / domain["data_dir"] / "metadata.jsonl") != domain["metadata_sha256"]:
            raise ValueError(f"Metadata hash mismatch: {domain['name']}")
    snapshots, checkpoint_hashes, summaries = {}, {}, {}
    for size in args.models:
        spec = model_spec(parent, size)
        snapshot = ROOT / ".hf_cache/hub" / ("models--" + spec["model_id"].replace("/", "--")) / "snapshots" / spec["revision"]
        config = json.loads((snapshot/"config.json").read_text())
        index = snapshot/"model.safetensors.index.json"
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
        if any(not (snapshot/s).is_file() for s in shards):
            raise FileNotFoundError(f"Incomplete model snapshot {snapshot}")
        snapshots[size] = dict(path=str(snapshot), revision=spec["revision"],
                               layers=config["text_config"]["num_hidden_layers"],
                               width=config["text_config"]["hidden_size"],
                               config_sha256=sha256_file(snapshot/"config.json"),
                               weights={s:(snapshot/s).stat().st_size for s in shards})
        for case in cases_for(spec["model_tag"]):
            path = case["checkpoint"]
            if path is None or path in checkpoint_hashes:
                continue
            path = Path(path)
            summary_path, manifest_path = path.parent.parent/"summary.json", path.parent.parent/"manifest.json"
            summary = json.loads(summary_path.read_text())
            if summary["model_id"] != spec["model_id"] or summary["resolved_model_revision"] != spec["revision"]:
                raise ValueError(f"Checkpoint model/revision mismatch: {path}")
            manifest = json.loads(manifest_path.read_text())
            checkpoint_record = manifest.get("outputs", {}).get("selected_checkpoint")
            if checkpoint_record and sha256_tree(path.parent) != checkpoint_record["sha256"]:
                raise ValueError(f"Selected checkpoint tree hash mismatch: {path}")
            checkpoint_hashes[str(path)] = sha256_file(path)
            summaries[str(path)] = sha256_file(summary_path)
    source_paths = [Path(__file__), ROOT/"src/genloss/representation_cache.py",
                    ROOT/"src/genloss/lora.py", ROOT/"src/genloss/finetuning.py",
                    ROOT/"src/genloss/prompts.py",
                    ROOT/"scripts/generate_response_and_activation/get_activation_counting.py",
                    ROOT/"scripts/counting_vlm_backend.py"]
    record = dict(protocol=protocol, protocol_sha256=sha256_file(args.protocol),
                  parent_protocol_sha256=sha256_file(parent_path),
                  split_sha256=sha256_file(split_path), test_ids=ids,
                  snapshots=snapshots, checkpoint_hashes=checkpoint_hashes,
                  summary_hashes=summaries,
                  collection_code={str(p.relative_to(ROOT)):sha256_file(p) for p in source_paths})
    return protocol, parent, record

def unwrap(model):
    targets = [(name, module) for name, module in model.named_modules() if isinstance(module, LoRALinear)]
    for name, module in targets:
        parent, child = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), child, module.base)

def install(model, path, spec, case):
    unwrap(model)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["model_id"] != spec["model_id"] or payload["model_revision"] != spec["revision"]:
        raise ValueError("Adapter identity differs from base model")
    if payload["source_domain"] != case["source_domain"]:
        raise ValueError("Adapter source domain differs")
    config = payload["lora_config"]
    cfg = LoRAConfig(rank=config["rank"], alpha=config["alpha"], dropout=config["dropout"],
                     target_modules=tuple(config["target_modules"]))
    injected = inject_lora(model.model.language_model, cfg)
    audit = audit_injected_scope(injected, cfg.target_modules)
    load_lora_state_dict(model, payload["state_dict"])
    model.to("cuda")
    model.eval()
    return audit

def scales(model, disabled):
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            inactive = disabled == "all" or name.rsplit(".", 1)[-1] in FAMILIES.get(disabled, set())
            module.scaling = 0.0 if inactive else module.alpha / module.rank

def hash_inputs(inputs):
    digest = hashlib.sha256()
    for key, tensor in sorted(inputs.items()):
        if isinstance(tensor, torch.Tensor):
            digest.update(key.encode())
            digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
            digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()

def prepare_inputs(processor, parent, ids, batch_size, build_messages):
    result, metadata = {}, {}
    for domain in parent["domains"]:
        examples = split_examples(load_counting_examples(ROOT/domain["data_dir"]), ids)
        batches, records = [], []
        for start in range(0, len(examples), batch_size):
            chunk = examples[start:start+batch_size]
            inputs = dict(build_prompt_inputs(processor, chunk, build_messages=build_messages))
            positions = final_positions(inputs["attention_mask"])
            if not torch.all(positions == inputs["input_ids"].shape[1]-1):
                raise ValueError("Canonical left padding is required")
            final_ids = inputs["input_ids"][torch.arange(len(chunk)), positions]
            batches.append(inputs)
            records.append(dict(ids=[x.sample_id for x in chunk], tensor_sha256=hash_inputs(inputs),
                                final_positions=positions.tolist(), final_token_ids=final_ids.tolist(),
                                prompt_lengths=inputs["attention_mask"].sum(1).tolist(),
                                shape=list(inputs["input_ids"].shape)))
        result[domain["name"]] = batches
        metadata[domain["name"]] = dict(ids=ids, true_answer=[x.target_count for x in examples],
              metadata_sha256=domain["metadata_sha256"], batches=records,
              image_sha256={x.sample_id:sha256_file(x.image_path) for x in examples})
    return result, metadata

def forward(model, capture, inputs, check_hidden=False):
    inputs = move_to_device(inputs, "cuda")
    capture.begin(inputs["attention_mask"])
    if torch.any(inputs["input_ids"][torch.arange(len(capture.positions), device="cuda"),
                                    capture.positions] == model.config.image_token_id):
        raise ValueError("Final prompt position unexpectedly belongs to the image")
    with torch.inference_mode():
        output = model(**inputs, use_cache=False, output_hidden_states=check_hidden,
                       logits_to_keep=1, return_dict=True)
    observed = None
    if check_hidden:
        hs = output.hidden_states
        if hs is None:
            raise ValueError("Hidden-state verification output missing")
        observed = torch.stack([h[torch.arange(len(capture.positions), device=h.device),
                                  capture.positions.to(h.device)] for h in hs]).cpu()
    result = capture.finish()
    first_ids = output.logits[:, -1].argmax(-1).cpu()
    del output, inputs
    if check_hidden:
        expected = torch.cat((result[:1], result[1:-2], result[-1:]), dim=0)
        if observed.shape != expected.shape or not torch.equal(observed, expected):
            raise ValueError(f"Hook/Hugging Face hidden-state mismatch: {observed.shape} vs {expected.shape}")
    return result, first_ids

def collect_model(args, protocol, parent, study, size):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from get_activation_counting import build_qwen_messages, configure_qwen_decoder_padding
    spec = model_spec(parent, size)
    snapshot = study["snapshots"][size]
    tag = spec["model_tag"]
    model_root = args.output/tag
    model_root.mkdir(parents=True, exist_ok=True)
    print(f"Loading {tag} from pinned local snapshot", flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot["path"], dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"":0}, local_files_only=True)
    model.requires_grad_(False)
    model.eval()
    processor = configure_qwen_decoder_padding(AutoProcessor.from_pretrained(snapshot["path"], local_files_only=True))
    batches, input_metadata = prepare_inputs(processor, parent, study["test_ids"],
                                             protocol["batch_size"], build_qwen_messages)
    write_json_atomic(model_root/"inputs.json", input_metadata)
    capture = PromptFinalCapture(model.model.language_model)
    runtime = dict(torch=torch.__version__, transformers=__import__("transformers").__version__,
                   cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                   model_dtype=str(next(model.parameters()).dtype),
                   text_attention=model.model.language_model.config._attn_implementation,
                   vision_attention=model.model.visual.config._attn_implementation)
    identity_base = dict(protocol=protocol, collection_code=study["collection_code"],
                         snapshot=snapshot, runtime=runtime)
    validations = {}
    audit_path = model_root/"validation.json"
    if audit_path.exists():
        validations.update(json.loads(audit_path.read_text()))
    cases = cases_for(tag)
    if args.limit_cases:
        cases = cases[:args.limit_cases]
    current_adapter = None
    all_records = []
    start_model = time.monotonic()
    for ci, case in enumerate(cases):
        checkpoint = case["checkpoint"]
        if checkpoint != current_adapter:
            if checkpoint:
                audit = install(model, checkpoint, spec, case)
                if "disabled_adapter_matches_raw" not in validations:
                    scales(model, "all")
                    actual, _ = forward(model, capture, batches["d0"][0])
                    raw = load_file(str(model_root/"raw/d0.safetensors"))
                    reference = torch.stack([raw[k][:actual.shape[1]] for k in capture.keys])
                    if not torch.equal(actual, reference):
                        raise ValueError("Disabled adapter does not reproduce actual raw model activations")
                    validations["disabled_adapter_matches_raw"] = True
                    validations["disabled_check_max_abs_error"] = float((actual.float()-reference.float()).abs().max())
                    validations["scope_audit"] = audit
                    write_json_atomic(audit_path, validations)
            else:
                unwrap(model)
            current_adapter = checkpoint
        scales(model, case["disabled_family"])
        for domain in protocol["domains"]:
            path = model_root/case["condition"]/(domain+".safetensors")
            identity = digest_json(dict(base=identity_base, case=case, inputs=input_metadata[domain],
                                  checkpoint_sha256=study["checkpoint_hashes"].get(checkpoint)))
            if path.exists() or path.with_suffix(".json").exists():
                record = validate_cache(path, identity)
                print(f"Reuse {tag} {case['condition']} {domain}", flush=True)
            else:
                torch.cuda.reset_peak_memory_stats()
                started = time.monotonic()
                chunks, predictions = [], []
                for bi, inputs in enumerate(batches[domain]):
                    check = case["condition"] == "raw" and bi == 0 and domain == "d0"
                    tensor, first_ids = forward(model, capture, inputs, check_hidden=check)
                    if check:
                        validations["hooks_match_hf_hidden_states"] = True
                        write_json_atomic(audit_path, validations)
                    chunks.append(tensor)
                    predictions += first_ids.tolist()
                    if (bi+1) % 15 == 0:
                        print(f"  {tag} {case['condition']} {domain}: {min((bi+1)*protocol['batch_size'],360)}/360", flush=True)
                stacked = torch.cat(chunks, dim=1)
                tensors = {key:stacked[i].contiguous() for i,key in enumerate(capture.keys)}
                record = save_cache(path, tensors, dict(identity=identity, model_tag=tag, **case,
                         domain=domain, ids=study["test_ids"], input_identity=digest_json(input_metadata[domain]),
                         checkpoint_sha256=study["checkpoint_hashes"].get(checkpoint),
                         first_answer_token_ids=predictions,
                         runtime=runtime, elapsed_seconds=time.monotonic()-started,
                         peak_gpu_memory_bytes=torch.cuda.max_memory_allocated()))
                del stacked, chunks, tensors
                print(f"Saved {tag} {case['condition']} {domain}: {record['elapsed_seconds']:.1f}s, {record['bytes']/2**20:.1f} MiB", flush=True)
            all_records.append(dict(model=tag, condition=case["condition"], domain=domain,
                                    path=str(path.relative_to(args.output)), bytes=record["bytes"],
                                    sha256=record["sha256"], elapsed_seconds=record["elapsed_seconds"]))
            write_json_atomic(model_root/"execution_state.json",
                              dict(status="running", completed=len(all_records), expected=len(cases)*3,
                                   latest=all_records[-1], elapsed_seconds=time.monotonic()-start_model))
    write_json_atomic(model_root/"cache_index.json", dict(caches=all_records))
    write_json_atomic(model_root/"execution_state.json",
                      dict(status="complete" if not args.limit_cases else "partial_grid",
                           completed=len(all_records), expected=len(cases)*3,
                           total_bytes=sum(x["bytes"] for x in all_records),
                           elapsed_seconds=time.monotonic()-start_model))
    capture.close()
    del model, processor, batches, capture
    gc.collect()
    torch.cuda.empty_cache()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--models", nargs="+", choices=["2B", "8B"], default=["2B","8B"])
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--limit_cases", type=int, help="Implementation pilot only; output records partial_grid")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    protocol, parent, study = preflight(args)
    print(f"Validated {len(study['checkpoint_hashes'])} adapters, models={args.models}", flush=True)
    if args.preflight:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    # Per-model input manifests and cache identities are the authority for safe reuse.
    write_json_atomic(args.output/"study.json", study)
    for size in args.models:
        collect_model(args, protocol, parent, study, size)

if __name__ == "__main__":
    main()

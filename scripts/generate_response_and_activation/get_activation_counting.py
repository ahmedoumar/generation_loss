import argparse
import json
import os
import random
import sys
import traceback

# Ensure the parent directory (project root) is on sys.path so that sibling
# modules like counting_vlm_backend are importable when this script is invoked
# as ``python generate_response_and_activation/get_activation_counting.py``.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_SCRIPT_DIR)
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor

from counting_vlm_backend import (
    MODEL_FAMILY_INTERNVL,
    MODEL_FAMILY_QWEN,
    detect_model_family,
    get_model_device,
    load_internvl_model_and_tokenizer,
    normalize_model_tag,
    resolve_counting_image_path,
    run_internvl_chat_with_all_activations,
)

try:
    from transformers import Qwen3VLForConditionalGeneration

    HAS_QWEN3 = True
except ImportError:
    Qwen3VLForConditionalGeneration = None
    HAS_QWEN3 = False

try:
    from transformers import Qwen2_5_VLForConditionalGeneration

    HAS_QWEN2_5 = True
except ImportError:
    Qwen2_5_VLForConditionalGeneration = None
    HAS_QWEN2_5 = False

try:
    from transformers import Qwen2VLForConditionalGeneration

    HAS_QWEN2 = True
except ImportError:
    Qwen2VLForConditionalGeneration = None
    HAS_QWEN2 = False

try:
    from qwen_vl_utils import process_vision_info

    HAS_QWEN_UTILS = True
except ImportError:
    process_vision_info = None
    HAS_QWEN_UTILS = False

SYSTEM_PROMPT = "You are a helpful assistant. Output only the final count in the format {count}."
USER_PROMPT = "How many object(s) are in this image? Answer:"
INTERNVL_QUERY = (
    "<image>\n"
    "How many object(s) are in this image? "
    "Output only the final count in the format {count}."
)


def process_vision_info_fallback(messages):
    images = []
    videos = []
    for message in messages:
        if message.get("role") != "user":
            continue
        content = message.get("content", [])
        if not isinstance(content, list):
            continue
        for item in content:
            if item.get("type") == "image":
                images.append(item.get("image"))
            elif item.get("type") == "video":
                videos.append(item.get("video"))
    return images, videos


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_qwen_model_class(model_id):
    is_qwen3 = "Qwen3" in model_id
    is_qwen2_5 = "Qwen2.5" in model_id
    is_qwen2 = "Qwen2" in model_id and not is_qwen2_5

    if is_qwen3:
        if HAS_QWEN3:
            print("Detected Qwen3 model, using Qwen3VLForConditionalGeneration")
            return Qwen3VLForConditionalGeneration
        print(
            "Detected Qwen3 model but Qwen3VLForConditionalGeneration is unavailable, "
            "falling back to AutoModelForCausalLM"
        )
        return AutoModelForCausalLM

    if is_qwen2_5:
        if HAS_QWEN2_5:
            print("Detected Qwen2.5 model, using Qwen2_5_VLForConditionalGeneration")
            return Qwen2_5_VLForConditionalGeneration
        print(
            "Detected Qwen2.5 model but Qwen2_5_VLForConditionalGeneration is unavailable, "
            "falling back to AutoModelForCausalLM"
        )
        return AutoModelForCausalLM

    if is_qwen2:
        if HAS_QWEN2:
            print("Detected Qwen2 model, using Qwen2VLForConditionalGeneration")
            return Qwen2VLForConditionalGeneration
        print(
            "Detected Qwen2 model but Qwen2VLForConditionalGeneration is unavailable, "
            "falling back to AutoModelForCausalLM"
        )
        return AutoModelForCausalLM

    print("Detected generic Qwen model id, using AutoModelForCausalLM")
    return AutoModelForCausalLM


def build_qwen_messages(image_path, question=None, system_prompt=SYSTEM_PROMPT):
    user_text = question if question else USER_PROMPT
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": system_prompt}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": user_text},
            ],
        },
    ]


def configure_qwen_decoder_padding(processor):
    """Use left padding so batched decoder-only generation is well-defined."""

    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None or not hasattr(tokenizer, "padding_side"):
        raise ValueError("Qwen processor must expose tokenizer.padding_side")
    tokenizer.padding_side = "left"
    if tokenizer.padding_side != "left":
        raise ValueError("Failed to configure Qwen tokenizer for left padding")
    return processor


def load_qwen_model_and_processor(model_id, revision=None):
    model_class = select_qwen_model_class(model_id)
    has_cuda = torch.cuda.is_available()
    load_kwargs = {
        "dtype": "auto",
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
        "device_map": "auto" if has_cuda else None,
    }
    processor_kwargs = {"trust_remote_code": True}
    if revision is not None:
        load_kwargs["revision"] = revision
        processor_kwargs["revision"] = revision
    model = model_class.from_pretrained(model_id, **load_kwargs)
    processor = AutoProcessor.from_pretrained(model_id, **processor_kwargs)
    return model, configure_qwen_decoder_padding(processor)


def collect_qwen_activations(
    model,
    processor,
    metadata,
    data_dir,
    batch_size,
    question_field=None,
    max_new_tokens=128,
    answer_candidates=None,
    system_prompt=SYSTEM_PROMPT,
):
    id_to_hidden = {}
    model_device = get_model_device(model)
    is_qwen3 = "Qwen3" in str(model.__class__.__name__)

    print(f"Processing Qwen samples in batches of {batch_size}...")
    for i in tqdm(range(0, len(metadata), batch_size)):
        batch_items = metadata[i : i + batch_size]

        valid_items = []
        batch_messages = []
        for item in batch_items:
            image_path = resolve_counting_image_path(item, data_dir)
            if image_path is None:
                print(f"[WARN] Could not resolve image path for sample {item.get('id')}. Skipping.")
                continue
            question = item.get(question_field) if question_field else None
            messages = build_qwen_messages(
                image_path,
                question=question,
                system_prompt=system_prompt,
            )
            valid_items.append(item)
            batch_messages.append(messages)

        if not valid_items:
            continue

        try:
            if is_qwen3:
                inputs = processor.apply_chat_template(
                    batch_messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    processor_kwargs={"padding": True},
                )
            else:
                batch_texts = [
                    processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
                    for msg in batch_messages
                ]
                batch_images = []
                batch_videos = []
                for msg in batch_messages:
                    if HAS_QWEN_UTILS:
                        image_inputs, video_inputs = process_vision_info(msg)
                    else:
                        image_inputs, video_inputs = process_vision_info_fallback(msg)
                    if image_inputs:
                        batch_images.extend(image_inputs)
                    if video_inputs:
                        batch_videos.extend(video_inputs)

                if not batch_videos:
                    batch_videos = None

                inputs = processor(
                    text=batch_texts,
                    images=batch_images,
                    videos=batch_videos,
                    padding=True,
                    return_tensors="pt",
                )

            inputs = inputs.to(model_device)

            with torch.no_grad():
                outputs = model(**inputs, output_hidden_states=True)

            last_token_indices = inputs.attention_mask.cumsum(dim=1).argmax(dim=1)
            for b_idx, item in enumerate(valid_items):
                idx = last_token_indices[b_idx]
                sample_layers = tuple(
                    layer[b_idx, idx, :].view(1, 1, -1).cpu().clone()
                    for layer in outputs.hidden_states
                )
                id_to_hidden[item["id"]] = sample_layers

            generation_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "num_beams": 1,
            }
            if answer_candidates is not None:
                from genloss.constrained_decoding import build_count_constraint

                tokenizer = getattr(processor, "tokenizer", processor)
                constraint = build_count_constraint(
                    tokenizer,
                    answer_candidates,
                    prompt_length=int(inputs.input_ids.shape[1]),
                )
                if max_new_tokens < constraint.max_answer_tokens:
                    raise ValueError(
                        "max_new_tokens is too small for the canonical finite-answer candidates: "
                        f"{max_new_tokens} < {constraint.max_answer_tokens}"
                    )
                generation_kwargs["prefix_allowed_tokens_fn"] = constraint

            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    **generation_kwargs,
                )
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            decoded = processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

            for item, text in zip(valid_items, decoded):
                item["model_response"] = text

            del outputs
            del generated_ids
            del inputs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[WARN] Failed batch starting at index {i}: {exc}")
            continue

    return id_to_hidden


def collect_internvl_activations(model, tokenizer, metadata, data_dir, question_field=None, max_new_tokens=128):
    id_to_hidden = {}
    print("Processing InternVL samples one-by-one (batch_size is ignored for this backend)...")

    for item in tqdm(metadata):
        image_path = resolve_counting_image_path(item, data_dir)
        if image_path is None:
            print(f"[WARN] Could not resolve image path for sample {item.get('id')}. Skipping.")
            continue

        try:
            if question_field and item.get(question_field):
                query = "<image>\n" + str(item[question_field])
            else:
                query = INTERNVL_QUERY
            response, sample_layers = run_internvl_chat_with_all_activations(
                model=model,
                tokenizer=tokenizer,
                image_path=image_path,
                query=query,
                max_new_tokens=max_new_tokens,
            )
        except Exception as exc:
            print(f"[WARN] InternVL failed on sample {item.get('id')}: {exc}")
            if os.environ.get("COUNTING_DEBUG_TRACEBACK") == "1":
                print(traceback.format_exc())
            continue

        if sample_layers is None:
            print(
                f"[WARN] Could not capture hidden states for sample {item.get('id')}. "
                "Skipping sample."
            )
            continue

        id_to_hidden[item["id"]] = sample_layers
        item["model_response"] = response

    return id_to_hidden


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_id",
        type=str,
        default="Qwen/Qwen3-VL-2B-Instruct",
        help="HuggingFace model ID",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/sing_col_sing_shape",
        help="Path to data directory",
    )
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="generate_response_and_activation",
        help="Directory to save activations and generated responses",
    )
    parser.add_argument("--max_new_tokens", type=int, default=128, help="Maximum generated tokens")
    parser.add_argument(
        "--question_field",
        type=str,
        default=None,
        help=(
            "Name of a field in metadata.jsonl whose value is the per-sample "
            "question to use (e.g. 'question' for CountBench).  When unset, "
            "the generic USER_PROMPT is used."
        ),
    )
    args = parser.parse_args()

    seed_everything(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    metadata_path = os.path.join(args.data_dir, "metadata.jsonl")
    if not os.path.exists(metadata_path):
        print(f"Error: {metadata_path} not found.")
        return

    with open(metadata_path, "r") as f:
        metadata = [json.loads(line) for line in f]
    max_samples = os.environ.get("COUNTING_DEBUG_MAX_SAMPLES")
    if max_samples:
        metadata = metadata[: int(max_samples)]
    for item in metadata:
        item.setdefault("model_response", "")

    print(f"Loaded {len(metadata)} samples.")

    try:
        model_family = detect_model_family(args.model_id)
    except ValueError as exc:
        print(f"Error: {exc}")
        return

    print(f"Detected model family: {model_family}")
    print(f"Loading model: {args.model_id}")

    try:
        if model_family == MODEL_FAMILY_QWEN:
            model, processor = load_qwen_model_and_processor(args.model_id)
            id_to_hidden = collect_qwen_activations(
                model=model,
                processor=processor,
                metadata=metadata,
                data_dir=args.data_dir,
                batch_size=args.batch_size,
                question_field=args.question_field,
                max_new_tokens=args.max_new_tokens,
            )
        elif model_family == MODEL_FAMILY_INTERNVL:
            model, tokenizer = load_internvl_model_and_tokenizer(args.model_id)
            id_to_hidden = collect_internvl_activations(
                model=model,
                tokenizer=tokenizer,
                metadata=metadata,
                data_dir=args.data_dir,
                question_field=args.question_field,
                max_new_tokens=args.max_new_tokens,
            )
        else:
            print(f"Error: unsupported model family '{model_family}'")
            return
    except Exception as exc:
        print(f"Failed to load or run model: {exc}")
        return

    model_tag = normalize_model_tag(args.model_id)
    dataset_name_slug = os.path.basename(os.path.normpath(args.data_dir))

    output_path = os.path.join(args.output_dir, f"{model_tag}_{dataset_name_slug}_hidden_states.pt")
    torch.save(id_to_hidden, output_path)
    print(f"Saved hidden states ({len(id_to_hidden)} samples) to {output_path}")

    response_path = os.path.join(args.output_dir, f"{model_tag}_{dataset_name_slug}_responses.json")
    with open(response_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved responses to {response_path}")


if __name__ == "__main__":
    main()

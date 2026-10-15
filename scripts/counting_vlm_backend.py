import os
from pathlib import Path

import torch
from PIL import Image

MODEL_FAMILY_QWEN = "qwen"
MODEL_FAMILY_INTERNVL = "internvl"
INTERNVL2_4B_GENERATE_FIX_REVISION = "528e400bbff89b08b9b0032137b6a9ca59dcfa09"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _clean_up_tokenization_text(text):
    if not isinstance(text, str):
        return text
    return (
        text.replace(" .", ".")
        .replace(" ?", "?")
        .replace(" !", "!")
        .replace(" ,", ",")
        .replace(" ' ", "'")
        .replace(" n't", "n't")
        .replace(" 'm", "'m")
        .replace(" 's", "'s")
        .replace(" 've", "'ve")
        .replace(" 're", "'re")
    )


def detect_model_family(model_id):
    lowered = str(model_id).lower()
    if "internvl" in lowered:
        return MODEL_FAMILY_INTERNVL
    if "qwen" in lowered:
        return MODEL_FAMILY_QWEN
    raise ValueError(
        f"Unsupported model_id '{model_id}'. Supported families: Qwen and InternVL."
    )


def normalize_model_tag(model_name_or_id):
    if not isinstance(model_name_or_id, str):
        return str(model_name_or_id)
    value = model_name_or_id.strip()
    if not value:
        return value
    if "/" in value:
        value = value.split("/")[-1]
    return value


def get_model_device(model):
    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_counting_image_path(item, data_dir):
    sample_id = str(item.get("id", "")).strip()
    raw_path = item.get("image_path", "")
    candidates = []

    if isinstance(raw_path, str) and raw_path.strip():
        raw_path = raw_path.strip()
        raw_obj = Path(raw_path)
        candidates.append(raw_obj)
        if not raw_obj.is_absolute():
            candidates.append(Path.cwd() / raw_obj)
            candidates.append((Path.cwd() / ".." / raw_obj).resolve())
        if raw_path.startswith("arithmetic-error-probing/"):
            stripped = raw_path.replace("arithmetic-error-probing/", "", 1)
            candidates.append(Path.cwd() / stripped)
            candidates.append((Path.cwd() / ".." / stripped).resolve())

    if sample_id:
        data_root = Path(data_dir)
        if data_root.is_absolute():
            candidates.append(data_root / "images" / sample_id)
        else:
            candidates.append(Path.cwd() / data_root / "images" / sample_id)
            candidates.append((Path.cwd() / ".." / data_root / "images" / sample_id).resolve())

    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_file():
            return str(candidate.resolve())
    return None


def _build_internvl_transform(input_size):
    try:
        import torchvision.transforms as T
        from torchvision.transforms.functional import InterpolationMode
    except ImportError as exc:
        raise ImportError(
            "InternVL image preprocessing requires torchvision. "
            "Please install torchvision in the current environment."
        ) from exc

    return T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def _find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def _dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=True):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if min_num <= i * j <= max_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    target_aspect_ratio = _find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for idx in range(blocks):
        box = (
            (idx % (target_width // image_size)) * image_size,
            (idx // (target_width // image_size)) * image_size,
            ((idx % (target_width // image_size)) + 1) * image_size,
            ((idx // (target_width // image_size)) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))
    assert len(processed_images) == blocks

    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images


def build_internvl_pixel_values(image_path, input_size=448, max_num=12, device=None, dtype=None):
    image = Image.open(image_path).convert("RGB")
    transform = _build_internvl_transform(input_size=input_size)
    images = _dynamic_preprocess(
        image,
        image_size=input_size,
        use_thumbnail=True,
        max_num=max_num,
    )
    pixel_values = torch.stack([transform(tile) for tile in images])
    if dtype is not None:
        pixel_values = pixel_values.to(dtype=dtype)
    if device is not None:
        pixel_values = pixel_values.to(device)
    return pixel_values


def _from_pretrained_with_dtype(auto_model_cls, model_id, dtype, **kwargs):
    try:
        return auto_model_cls.from_pretrained(model_id, dtype=dtype, **kwargs)
    except TypeError as exc:
        # transformers<5 used torch_dtype instead of dtype.
        if "dtype" not in str(exc):
            raise
        return auto_model_cls.from_pretrained(model_id, torch_dtype=dtype, **kwargs)


def _load_internvl_with_compatible_kwargs(auto_model_cls, model_id, dtype, load_kwargs):
    kwargs = {k: v for k, v in load_kwargs.items() if v is not None}
    try:
        return _from_pretrained_with_dtype(auto_model_cls, model_id, dtype, **kwargs)
    except TypeError as exc:
        # Some InternVL remote-code revisions may not accept these optional args.
        msg = str(exc)
        fallback_kwargs = dict(kwargs)
        removed_any = False
        for key in ("attn_implementation", "use_flash_attn"):
            if key in fallback_kwargs and f"'{key}'" in msg:
                fallback_kwargs.pop(key)
                removed_any = True
        if not removed_any:
            raise
        return _from_pretrained_with_dtype(auto_model_cls, model_id, dtype, **fallback_kwargs)


def _is_retryable_internvl_error(exc):
    message = str(exc).lower()
    return "meta tensor" in message or "all_tied_weights_keys" in message


import contextlib


@contextlib.contextmanager
def _patch_tensor_item_for_meta():
    """Temporarily monkey-patch torch.Tensor.item so that meta tensors
    return a scalar 0 instead of raising.  InternVL2-4B's remote code
    calls .item() during model __init__ which crashes when
    low_cpu_mem_usage=True or device_map='auto' creates meta tensors."""
    _original_item = torch.Tensor.item

    def _safe_item(self):
        if self.is_meta:
            return 0
        return _original_item(self)

    torch.Tensor.item = _safe_item
    try:
        yield
    finally:
        torch.Tensor.item = _original_item


@contextlib.contextmanager
def _patch_tied_weights_keys():
    """Ensure InternVL model instances have ``all_tied_weights_keys``.

    transformers >= 5.0 accesses ``self.all_tied_weights_keys`` (a dict)
    during ``from_pretrained``.  InternVL2-4B's remote ``InternVLChatModel``
    overrides ``__init__`` without calling the newer ``PreTrainedModel.__init__``
    that initialises this attribute, causing an ``AttributeError``.

    We monkey-patch ``PreTrainedModel.__init__`` so that every new instance
    gets ``all_tied_weights_keys = {}`` if the original init didn't set it.
    """
    try:
        from transformers import PreTrainedModel
    except ImportError:
        yield
        return

    _original_init = PreTrainedModel.__init__

    def _patched_init(self, *args, **kwargs):
        _original_init(self, *args, **kwargs)
        if not hasattr(self, "all_tied_weights_keys"):
            self.all_tied_weights_keys = {}

    PreTrainedModel.__init__ = _patched_init
    try:
        yield
    finally:
        PreTrainedModel.__init__ = _original_init


def _ensure_dynamic_cache_seen_tokens():
    """Add compatibility shims to ``DynamicCache`` for older InternVL remote code.

    transformers >= 5.0 changed the cache API in ways that older InternVL
    backends still assume:
    - ``seen_tokens``  → replaced by ``get_seq_length()``
    - ``get_usable_length(new_seq_len, layer_idx)`` → removed
    - ``get_max_length()`` → removed
    - tuple-style indexing like ``past_key_values[0][0]`` is no longer available

    InternVL2-4B's Phi3 path uses the deprecated attributes, while InternVL2-1B
    and InternVL2-2B's InternLM2 path still indexes caches as if they were the
    older tuple-of-tuples format. We add shims for both behaviors here so the
    backend works across InternVL model sizes.
    """
    try:
        from transformers import DynamicCache
    except ImportError:
        return

    if not hasattr(DynamicCache, "seen_tokens"):
        DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())

    if not hasattr(DynamicCache, "get_usable_length"):
        def _get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
            return self.get_seq_length(layer_idx)
        DynamicCache.get_usable_length = _get_usable_length

    if not hasattr(DynamicCache, "get_max_length"):
        DynamicCache.get_max_length = lambda self: None

    if not hasattr(DynamicCache, "__getitem__"):
        def _getitem(self, layer_idx):
            if isinstance(layer_idx, slice):
                return tuple(self)[layer_idx]

            layer = self.layers[layer_idx]
            return (
                layer.keys,
                layer.values,
                getattr(layer, "_sliding_window_tensor", None),
            )

        DynamicCache.__getitem__ = _getitem


def _patch_internvl_phi3_for_transformers5(model):
    """Patch InternVL2-4B's Phi3 language model for transformers >= 5.x.

    transformers 5.x's ``generate()`` no longer calls ``prepare_inputs_for_generation``
    from remote code.  Instead it uses ``_cache_dependant_input_preparation`` which may
    pass ``input_ids`` with ``shape=(batch, 0)`` during cached generation steps.
    The old Phi3 ``forward()`` method breaks because ``seq_length=0`` causes
    ``position_ids.view(-1, 0)`` to fail with mismatching sizes.

    This function:
    1. Deletes the old ``prepare_inputs_for_generation`` (dead code in transformers 5.x).
    2. Wraps ``Phi3ForCausalLM.forward`` to fix zero-length ``input_ids``.
    """
    language_model = getattr(model, "language_model", None)
    if language_model is None:
        return

    cls_name = type(language_model).__name__
    if "Phi3" not in cls_name:
        return

    # 1) Remove old prepare_inputs_for_generation so GenerationMixin's default is used
    lm_cls = type(language_model)
    if "prepare_inputs_for_generation" in lm_cls.__dict__:
        delattr(lm_cls, "prepare_inputs_for_generation")

    # 2) Wrap the CausalLM forward to fix zero-length input_ids
    _original_causal_forward = lm_cls.forward

    import functools

    @functools.wraps(_original_causal_forward)
    def _patched_causal_forward(self, input_ids=None, attention_mask=None,
                                position_ids=None, past_key_values=None,
                                inputs_embeds=None, labels=None, use_cache=None,
                                output_attentions=None, output_hidden_states=None,
                                return_dict=None, **kwargs):
        # Extract cache_position (used by transformers 5.x) but don't pass it
        # to the old Phi3 forward which doesn't accept it.
        cache_position = kwargs.pop("cache_position", None)

        # transformers 5.x may pass input_ids with shape (batch, 0) during cached gen
        if input_ids is not None and input_ids.numel() == 0 and inputs_embeds is None:
            if cache_position is not None:
                batch_size = input_ids.shape[0]
                device = input_ids.device
                # Create a dummy single-token input; the KV cache has the real context.
                # The token value doesn't matter much since cached KV states dominate.
                input_ids = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
                if position_ids is not None and position_ids.numel() > 0:
                    pass  # keep transformers 5.x position_ids
                else:
                    position_ids = cache_position.unsqueeze(0).expand(batch_size, -1)

        return _original_causal_forward(
            self, input_ids=input_ids, attention_mask=attention_mask,
            position_ids=position_ids, past_key_values=past_key_values,
            inputs_embeds=inputs_embeds, labels=labels, use_cache=use_cache,
            output_attentions=output_attentions, output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

    lm_cls.forward = _patched_causal_forward

    # 3) Patch the inner Phi3Model.forward to tolerate seq_length=0
    inner_model = getattr(language_model, "model", None)
    if inner_model is None:
        return

    inner_cls = type(inner_model)
    _original_inner_forward = inner_cls.forward

    @functools.wraps(_original_inner_forward)
    def _patched_inner_forward(self, input_ids=None, attention_mask=None,
                               position_ids=None, past_key_values=None,
                               inputs_embeds=None, use_cache=None,
                               output_attentions=None, output_hidden_states=None,
                               return_dict=None, **kwargs):
        # Strip cache_position — the old Phi3Model.forward doesn't accept it
        cache_position = kwargs.pop("cache_position", None)

        # Fix: when input_ids has shape (batch, 0), create a minimal 1-token input
        if input_ids is not None and input_ids.shape[-1] == 0:
            if past_key_values is not None:
                batch_size = input_ids.shape[0]
                device = input_ids.device
                input_ids = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
                if position_ids is not None and position_ids.numel() > 0:
                    pass
                elif cache_position is not None:
                    position_ids = cache_position.unsqueeze(0).expand(batch_size, -1)

        return _original_inner_forward(
            self, input_ids=input_ids, attention_mask=attention_mask,
            position_ids=position_ids, past_key_values=past_key_values,
            inputs_embeds=inputs_embeds, use_cache=use_cache,
            output_attentions=output_attentions, output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

    inner_cls.forward = _patched_inner_forward


def _patch_internvl_internlm2_for_transformers5(model):
    """Patch InternVL's InternLM2 path for transformers >= 5.x.

    InternVL's remote ``InternVLChatModel.generate`` forwards only
    ``inputs_embeds`` into ``language_model.generate``. With newer
    transformers, the subsequent cached decoding step may then call
    ``prepare_inputs_for_generation`` with ``input_ids=None``, and the old
    InternLM2 code crashes on ``input_ids.shape``.

    We mirror the working 1B/4B compatibility approach:
    - pass both ``input_ids`` and ``inputs_embeds`` into the language model
      so GenerationMixin can track the real token ids across steps;
    - add a narrow fallback in ``prepare_inputs_for_generation`` for stale
      call sites that still omit ``input_ids``.
    """
    language_model = getattr(model, "language_model", None)
    if language_model is None:
        return

    cls_name = type(language_model).__name__
    if "InternLM2" not in cls_name:
        return

    import functools

    model_cls = type(model)
    if not getattr(model_cls.generate, "_codex_internlm2_generate_patch", False):
        _original_generate = model_cls.generate

        @functools.wraps(_original_generate)
        def _patched_generate(
            self,
            pixel_values=None,
            input_ids=None,
            attention_mask=None,
            visual_features=None,
            generation_config=None,
            output_hidden_states=None,
            **generate_kwargs,
        ):
            assert self.img_context_token_id is not None

            text_input_ids = input_ids
            if pixel_values is not None:
                if visual_features is not None:
                    vit_embeds = visual_features
                else:
                    vit_embeds = self.extract_feature(pixel_values)

                input_embeds = self.language_model.get_input_embeddings()(input_ids)
                batch_size, seq_len, hidden_size = input_embeds.shape
                flat_embeds = input_embeds.reshape(batch_size * seq_len, hidden_size)
                flat_input_ids = input_ids.reshape(batch_size * seq_len)
                selected = flat_input_ids == self.img_context_token_id
                assert selected.sum() != 0
                flat_embeds[selected] = vit_embeds.reshape(-1, hidden_size).to(flat_embeds.device)
                input_embeds = flat_embeds.reshape(batch_size, seq_len, hidden_size)
                text_input_ids = input_ids.reshape(batch_size, seq_len)
            else:
                input_embeds = self.language_model.get_input_embeddings()(input_ids)

            return self.language_model.generate(
                input_ids=text_input_ids,
                inputs_embeds=input_embeds,
                attention_mask=attention_mask,
                generation_config=generation_config,
                output_hidden_states=output_hidden_states,
                use_cache=True,
                **generate_kwargs,
            )

        _patched_generate._codex_internlm2_generate_patch = True
        model_cls.generate = _patched_generate

    def _infer_batch_and_device(input_ids=None, attention_mask=None, inputs_embeds=None, past_key_values=None):
        if input_ids is not None:
            return input_ids.shape[0], input_ids.device
        if inputs_embeds is not None:
            return inputs_embeds.shape[0], inputs_embeds.device
        if attention_mask is not None:
            return attention_mask.shape[0], attention_mask.device
        if past_key_values is not None:
            first_past = past_key_values[0][0]
            return first_past.shape[0], first_past.device
        device = getattr(language_model, "device", None)
        if device is None:
            device = next(language_model.parameters()).device
        return 1, device

    lm_cls = type(language_model)
    if hasattr(lm_cls, "_cache_dependant_input_preparation") and not getattr(
        lm_cls._cache_dependant_input_preparation,
        "_codex_internlm2_cache_prep_patch",
        False,
    ):
        _original_cache_prep = lm_cls._cache_dependant_input_preparation

        @functools.wraps(_original_cache_prep)
        def _patched_cache_prep(self, input_ids, inputs_embeds, cache_position):
            if cache_position is None:
                if inputs_embeds is not None:
                    seq_len = inputs_embeds.shape[1]
                    device = inputs_embeds.device
                elif input_ids is not None:
                    seq_len = input_ids.shape[1]
                    device = input_ids.device
                else:
                    seq_len = 0
                    device = getattr(self, "device", None)
                    if device is None:
                        device = next(self.parameters()).device
                cache_position = torch.arange(seq_len, device=device, dtype=torch.long)

            return _original_cache_prep(self, input_ids, inputs_embeds, cache_position)

        _patched_cache_prep._codex_internlm2_cache_prep_patch = True
        lm_cls._cache_dependant_input_preparation = _patched_cache_prep

    if not getattr(lm_cls.forward, "_codex_internlm2_forward_patch", False):
        _original_causal_forward = lm_cls.forward

        @functools.wraps(_original_causal_forward)
        def _patched_causal_forward(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=None,
            labels=None,
            use_cache=None,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=None,
            **kwargs,
        ):
            kwargs.pop("cache_position", None)

            if input_ids is None and inputs_embeds is None:
                batch_size, device = _infer_batch_and_device(
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                )
                seq_len = 1 if past_key_values is not None else 0
                input_ids = torch.zeros(batch_size, seq_len, dtype=torch.long, device=device)
            elif input_ids is not None and input_ids.shape[-1] == 0 and inputs_embeds is None:
                if past_key_values is not None:
                    input_ids = torch.zeros(
                        input_ids.shape[0],
                        1,
                        dtype=input_ids.dtype,
                        device=input_ids.device,
                    )

            return _original_causal_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )

        _patched_causal_forward._codex_internlm2_forward_patch = True
        lm_cls.forward = _patched_causal_forward

    if not getattr(
        lm_cls.prepare_inputs_for_generation,
        "_codex_internlm2_prepare_patch",
        False,
    ):
        _original_prepare = lm_cls.prepare_inputs_for_generation

        @functools.wraps(_original_prepare)
        def _patched_prepare(
            self,
            input_ids,
            past_key_values=None,
            attention_mask=None,
            inputs_embeds=None,
            **kwargs,
        ):
            if past_key_values is not None:
                try:
                    first_past = past_key_values[0][0]
                except Exception:
                    first_past = None
                if first_past is None:
                    past_key_values = None

            if input_ids is None:
                if inputs_embeds is not None:
                    batch_size = inputs_embeds.shape[0]
                    device = inputs_embeds.device
                elif attention_mask is not None:
                    batch_size = attention_mask.shape[0]
                    device = attention_mask.device
                else:
                    batch_size = 1
                    device = getattr(self, "device", None)
                    if device is None:
                        device = next(self.parameters()).device

                seq_len = 1 if past_key_values is not None else 0
                input_ids = torch.zeros(batch_size, seq_len, dtype=torch.long, device=device)
            elif input_ids.shape[-1] == 0 and past_key_values is not None:
                input_ids = torch.zeros(
                    input_ids.shape[0],
                    1,
                    dtype=input_ids.dtype,
                    device=input_ids.device,
                )

            return _original_prepare(
                self,
                input_ids=input_ids,
                past_key_values=past_key_values,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )

        _patched_prepare._codex_internlm2_prepare_patch = True
        lm_cls.prepare_inputs_for_generation = _patched_prepare

    inner_model = getattr(language_model, "model", None)
    if inner_model is None:
        return

    inner_cls = type(inner_model)
    if not getattr(inner_cls.forward, "_codex_internlm2_inner_forward_patch", False):
        _original_inner_forward = inner_cls.forward

        @functools.wraps(_original_inner_forward)
        def _patched_inner_forward(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=None,
            use_cache=None,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=None,
            **kwargs,
        ):
            kwargs.pop("cache_position", None)

            if input_ids is None and inputs_embeds is None:
                batch_size, device = _infer_batch_and_device(
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                )
                seq_len = 1 if past_key_values is not None else 0
                input_ids = torch.zeros(batch_size, seq_len, dtype=torch.long, device=device)
            elif input_ids is not None and input_ids.shape[-1] == 0 and inputs_embeds is None:
                if past_key_values is not None:
                    input_ids = torch.zeros(
                        input_ids.shape[0],
                        1,
                        dtype=input_ids.dtype,
                        device=input_ids.device,
                    )

            return _original_inner_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )

        _patched_inner_forward._codex_internlm2_inner_forward_patch = True
        inner_cls.forward = _patched_inner_forward


def load_internvl_model_and_tokenizer(model_id):
    from transformers import AutoModel, AutoTokenizer

    has_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if has_cuda else torch.float32

    # InternVL2-4B's remote code needed a GenerationMixin fix for transformers>=4.52.
    # Use fixed revision by default, while allowing override via env var.
    revision = None
    if "OpenGVLab/InternVL2-4B" in model_id:
        revision = os.environ.get("INTERNVL2_4B_REVISION", INTERNVL2_4B_GENERATE_FIX_REVISION)

    base_load_kwargs = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
        "device_map": "auto" if has_cuda else None,
        "revision": revision,
        # Avoid flash-attention window-size incompatibilities for InternVL.
        "attn_implementation": "eager",
        "use_flash_attn": False,
    }

    load_attempts = [base_load_kwargs]
    load_attempts.append({**base_load_kwargs, "low_cpu_mem_usage": False})
    if has_cuda:
        load_attempts.append(
            {
                **base_load_kwargs,
                "low_cpu_mem_usage": False,
                "device_map": None,
            }
        )

    model = None
    last_exc = None
    for attempt_idx, attempt_kwargs in enumerate(load_attempts):
        try:
            if attempt_idx > 0:
                print(
                    "Retrying InternVL load with conservative settings "
                    f"(attempt {attempt_idx + 1}/{len(load_attempts)})."
                )
            with _patch_tensor_item_for_meta(), _patch_tied_weights_keys():
                model = _load_internvl_with_compatible_kwargs(
                    AutoModel,
                    model_id,
                    dtype,
                    attempt_kwargs,
                )
            break
        except Exception as exc:
            last_exc = exc
            if not _is_retryable_internvl_error(exc):
                raise

    if model is None:
        raise last_exc

    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        use_fast=False,
        revision=revision,
    )
    if not hasattr(tokenizer, "clean_up_tokenization"):
        tokenizer.clean_up_tokenization = _clean_up_tokenization_text
    ensure_language_model_generate(model)
    _ensure_dynamic_cache_seen_tokens()
    _patch_internvl_phi3_for_transformers5(model)
    _patch_internvl_internlm2_for_transformers5(model)

    # Suppress noisy logging error from transformers' AttentionMaskConverter
    # deprecation warning (bug: logger.warning_once(msg, FutureWarning) with bad formatting).
    import logging
    logging.getLogger("transformers.modeling_attn_mask_utils").setLevel(logging.ERROR)
    return model, tokenizer


def ensure_language_model_generate(model):
    """
    Compatibility shim for transformers>=4.50 where remote-code classes that
    don't inherit GenerationMixin lose `.generate()`.
    """
    language_model = getattr(model, "language_model", None)
    if language_model is None:
        return
    if hasattr(language_model, "generate"):
        return

    try:
        from transformers.generation import GenerationMixin
    except Exception:
        return

    patched_cls = type(
        f"{language_model.__class__.__name__}WithGenerationMixin",
        (language_model.__class__, GenerationMixin),
        {},
    )
    language_model.__class__ = patched_cls

    # Inject a generation_config object (transformers >= 4.45 expects this on GenerationMixin)
    if not hasattr(language_model, "generation_config"):
        from transformers import GenerationConfig
        try:
            language_model.generation_config = GenerationConfig.from_model_config(
                language_model.config
            )
        except Exception:
            # Fallback if from_model_config fails
            language_model.generation_config = GenerationConfig()


def _extract_hidden_tensor(output):
    hidden = output[0] if isinstance(output, tuple) else output
    if hidden is None:
        return None
    if not isinstance(hidden, torch.Tensor):
        return None
    if hidden.dim() == 2:
        hidden = hidden.unsqueeze(0)
    if hidden.dim() < 3:
        return None
    return hidden


def resolve_transformer_layers(model):
    candidates = [
        "model.layers",
        "model.model.layers",
        "language_model.model.layers",
        "language_model.layers",
        "transformer.h",
        "transformer.layers",
        "layers",
    ]
    for candidate in candidates:
        obj = model
        found = True
        for part in candidate.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                found = False
                break
        if found and isinstance(obj, (torch.nn.ModuleList, list, tuple)):
            return obj

    for _, module in model.named_modules():
        if isinstance(module, torch.nn.ModuleList) and len(module) > 0:
            return module
    return None


def resolve_embedding_module(model):
    candidates = [
        "model.embed_tokens",
        "model.model.embed_tokens",
        "language_model.model.embed_tokens",
        "language_model.embed_tokens",
        "embed_tokens",
    ]
    for candidate in candidates:
        obj = model
        found = True
        for part in candidate.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                found = False
                break
        if found and isinstance(obj, torch.nn.Module):
            return obj
    for name, module in model.named_modules():
        if name.endswith("embed_tokens"):
            return module
    return None


def run_internvl_chat(model, tokenizer, image_path, query, max_new_tokens=128):
    model_device = get_model_device(model)
    pixel_dtype = torch.bfloat16 if model_device.type == "cuda" else torch.float32
    pixel_values = build_internvl_pixel_values(
        image_path=image_path,
        device=model_device,
        dtype=pixel_dtype,
    )
    generation_config = {"max_new_tokens": max_new_tokens, "do_sample": False}
    output = model.chat(tokenizer, pixel_values, query, generation_config)
    if isinstance(output, tuple):
        return output[0]
    return output


def run_internvl_chat_with_all_activations(model, tokenizer, image_path, query, max_new_tokens=128):
    layers = resolve_transformer_layers(model)
    if layers is None:
        raise ValueError("Unable to find transformer layers in InternVL model.")

    embedding = resolve_embedding_module(model)
    layer_cache = [None] * len(layers)
    emb_cache = {"value": None}
    handles = []

    def emb_hook(_module, _inputs, output):
        hidden = _extract_hidden_tensor(output)
        if hidden is None or hidden.size(1) <= 1:
            return
        emb_cache["value"] = hidden[:, -1, :].detach().cpu()

    def make_layer_hook(idx):
        def hook_fn(_module, _inputs, output):
            hidden = _extract_hidden_tensor(output)
            if hidden is None or hidden.size(1) <= 1:
                return
            layer_cache[idx] = hidden[:, -1, :].detach().cpu()

        return hook_fn

    if embedding is not None:
        handles.append(embedding.register_forward_hook(emb_hook))
    for idx, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(make_layer_hook(idx)))

    try:
        response = run_internvl_chat(
            model=model,
            tokenizer=tokenizer,
            image_path=image_path,
            query=query,
            max_new_tokens=max_new_tokens,
        )
    finally:
        for handle in handles:
            handle.remove()

    sample_layers = []
    if emb_cache["value"] is not None:
        sample_layers.append(emb_cache["value"][0].view(1, 1, -1).clone())
    else:
        # Keep hidden-state indexing aligned with Qwen (index 0 = embedding output)
        first_layer = next((entry for entry in layer_cache if entry is not None), None)
        if first_layer is not None:
            sample_layers.append(torch.zeros_like(first_layer[0]).view(1, 1, -1))

    for entry in layer_cache:
        if entry is None:
            return response, None
        sample_layers.append(entry[0].view(1, 1, -1).clone())

    if not sample_layers:
        return response, None
    return response, tuple(sample_layers)


def select_activation_from_hidden_states(sample_layers, layer_idx, layer_indexing):
    if sample_layers is None:
        return None
    if layer_indexing == "hidden_state":
        target_idx = layer_idx
    elif layer_indexing == "module":
        target_idx = layer_idx + 1
    else:
        raise ValueError(
            f"Unknown layer_indexing='{layer_indexing}'. Expected 'hidden_state' or 'module'."
        )

    if target_idx < 0 or target_idx >= len(sample_layers):
        return None

    activation = sample_layers[target_idx]
    if not isinstance(activation, torch.Tensor):
        return None
    if activation.dim() == 3:
        return activation.squeeze(1)
    if activation.dim() == 2:
        return activation
    if activation.dim() == 1:
        return activation.unsqueeze(0)
    return None

"""Compact final-prompt-token extraction and authenticated Safetensors caches."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from genloss.artifacts import sha256_file
from genloss.run_artifacts import write_json_atomic


def final_positions(mask: torch.Tensor) -> torch.Tensor:
    if mask.ndim != 2 or not torch.all(mask.bool().any(dim=1)):
        raise ValueError("Every example must have an attended prompt token")
    positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    return positions.masked_fill(~mask.bool(), -1).max(dim=1).values


class PromptFinalCapture:
    """Capture the input, every complete decoder block, and final RMSNorm.

    Only [batch, width] slices survive hooks; entire token sequences are never
    cached. Qwen3-VL's additional DeepStack additions affect visual positions
    only, so they do not change the final text-token measurement point.
    """
    def __init__(self, decoder):
        self.positions = None
        self.states = {}
        self.keys = ["input"] + [f"block_{i+1:02d}" for i in range(len(decoder.layers))] + ["final_norm"]
        self.handles = [decoder.layers[0].register_forward_pre_hook(self._input, with_kwargs=True)]
        for i, layer in enumerate(decoder.layers):
            self.handles.append(layer.register_forward_hook(self._hook(f"block_{i+1:02d}")))
        self.handles.append(decoder.norm.register_forward_hook(self._hook("final_norm")))

    def _save(self, key, tensor):
        if key in self.states:
            raise RuntimeError(f"Repeated capture for {key}")
        pos = self.positions.to(tensor.device)
        self.states[key] = tensor[torch.arange(len(pos), device=tensor.device), pos].detach().clone()

    def _input(self, module, args, kwargs):
        self._save("input", args[0] if args else kwargs["hidden_states"])

    def _hook(self, key):
        def capture(module, inputs, output):
            self._save(key, output[0] if isinstance(output, tuple) else output)
        return capture

    def begin(self, attention_mask):
        self.states.clear()
        self.positions = final_positions(attention_mask)

    def finish(self):
        if set(self.states) != set(self.keys):
            raise RuntimeError(f"Missing or extra capture points: {set(self.keys) ^ set(self.states)}")
        result = torch.stack([self.states[k] for k in self.keys]).cpu()
        self.states.clear()
        if result.dtype != torch.bfloat16 or not torch.isfinite(result).all():
            raise ValueError("Expected finite native BF16 model activations")
        return result

    def close(self):
        for handle in self.handles:
            handle.remove()


def save_cache(path: Path, tensors: dict[str, torch.Tensor], metadata: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.with_suffix('.json').exists():
        raise FileExistsError(path)
    if any(t.dtype != torch.bfloat16 or not torch.isfinite(t).all() for t in tensors.values()):
        raise ValueError("Cache must contain finite BF16 tensors")
    temporary = path.with_suffix('.partial')
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(temporary),
              metadata={"schema": "prompt-final-bf16-v1", "identity": metadata['identity']})
    temporary.replace(path)
    record = {**metadata, "sha256": sha256_file(path), "bytes": path.stat().st_size,
              "keys": list(tensors), "shape_per_key": list(next(iter(tensors.values())).shape),
              "dtype": "BF16", "status": "complete"}
    write_json_atomic(path.with_suffix('.json'), record)
    return record


def validate_cache(path: Path, identity: str | None = None) -> dict:
    record = json.loads(path.with_suffix('.json').read_text())
    if record.get('status') != 'complete' or (identity is not None and record['identity'] != identity):
        raise ValueError(f"Cache identity/status mismatch: {path}")
    if sha256_file(path) != record['sha256']:
        raise ValueError(f"Cache checksum mismatch: {path}")
    with safe_open(str(path), framework='pt', device='cpu') as handle:
        if set(handle.keys()) != set(record['keys']) or handle.metadata()['identity'] != record['identity']:
            raise ValueError(f"Cache header mismatch: {path}")
        for key in handle.keys():
            view = handle.get_slice(key)
            if view.get_shape() != record['shape_per_key'] or view.get_dtype() != 'BF16':
                raise ValueError(f"Cache tensor schema mismatch: {path}:{key}")
    return record

"""Residual-state capture and compact, authenticated state caches.

Capture: PromptFinalCapture keeps the prompt-final token at every site (decoder input, each block output, final
norm); ImageTokenCapture keeps the mean over image-token positions at the same sites. Only [batch, width] slices
survive the hooks; whole token sequences are never stored.

Cache format (schema STATES_SCHEMA): one ``.npz`` per cell holding the BF16 tensor [n_sites, n, width] as two
uint8 byte planes (high bytes = sign/exponent, low bytes = mantissa), deflate-compressed. Splitting the planes is
the standard "shuffle" filter of HDF5/Blosc: lossless, ~37% smaller than raw BF16 here. A JSON sidecar records
the site keys, shape, file sha256, the sha256 of the decoded tensor bytes, and the caller's metadata.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from genloss.artifacts import sha256_file
from genloss.run_artifacts import write_json_atomic

STATES_SCHEMA = "states-bf16-byteplanes-npz-v1"


def final_positions(mask: torch.Tensor) -> torch.Tensor:
    if mask.ndim != 2 or not torch.all(mask.bool().any(dim=1)):
        raise ValueError("Every example must have an attended prompt token")
    positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    return positions.masked_fill(~mask.bool(), -1).max(dim=1).values


class _SiteCapture:
    """Hooks on the decoder input, every block output and the final norm; subclasses reduce each [b, L, w] state."""

    def __init__(self, decoder):
        self.states = {}
        self.keys = ["input"] + [f"block_{i+1:02d}" for i in range(len(decoder.layers))] + ["final_norm"]
        self.handles = [decoder.layers[0].register_forward_pre_hook(self._input, with_kwargs=True)]
        for i, layer in enumerate(decoder.layers):
            self.handles.append(layer.register_forward_hook(self._hook(f"block_{i+1:02d}")))
        self.handles.append(decoder.norm.register_forward_hook(self._hook("final_norm")))

    def _save(self, key, tensor):
        if key in self.states:
            raise RuntimeError(f"Repeated capture for {key}")
        self.states[key] = self.reduce(tensor)

    def _input(self, module, args, kwargs):
        self._save("input", args[0] if args else kwargs["hidden_states"])

    def _hook(self, key):
        def capture(module, inputs, output):
            self._save(key, output[0] if isinstance(output, tuple) else output)
        return capture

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


class PromptFinalCapture(_SiteCapture):
    """The last attended position of every prompt.

    Qwen3-VL's DeepStack additions affect visual positions only, so they do not change this measurement point.
    """

    def begin(self, attention_mask):
        self.states.clear()
        self.positions = final_positions(attention_mask)

    def reduce(self, tensor):
        pos = self.positions.to(tensor.device)
        return tensor[torch.arange(len(pos), device=tensor.device), pos].detach().clone()


class ImageTokenCapture(_SiteCapture):
    """Mean over image-token positions (averaged in float32, stored as BF16).

    Qwen3-VL adds DeepStack features to image positions after blocks 1-3; the block_01-03 means are taken before
    that addition, which shows up from the next site on.
    """

    def begin(self, image_mask):
        if not image_mask.any(1).all():
            raise ValueError("every prompt must contain image tokens")
        self.states.clear()
        self.mask = image_mask

    def reduce(self, tensor):
        w = self.mask.to(tensor.device, torch.float32)
        return ((tensor.float() * w[..., None]).sum(1) / w.sum(1, keepdim=True)).to(torch.bfloat16)


def _tensor_sha256(u16: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(u16).tobytes()).hexdigest()


def save_states(path: Path, states: torch.Tensor, keys: list[str], metadata: dict) -> dict:
    """Write a [n_sites, n, width] BF16 tensor; refuses to overwrite. Returns the sidecar record."""

    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError(f"state caches are .npz files: {path}")
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    if states.dtype != torch.bfloat16 or states.ndim != 3 or len(keys) != states.shape[0]:
        raise ValueError("expected a BF16 [n_sites, n, width] tensor with one key per site")
    if not torch.isfinite(states).all():
        raise ValueError("cache must contain finite values")
    u16 = states.contiguous().view(torch.int16).numpy().view(np.uint16)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(temporary, hi=(u16 >> 8).astype(np.uint8), lo=(u16 & 0xFF).astype(np.uint8))
    temporary.replace(path)
    record = {**metadata, "schema": STATES_SCHEMA, "keys": list(keys), "shape_per_key": list(states.shape[1:]),
              "dtype": "BF16", "sha256": sha256_file(path), "tensor_sha256": _tensor_sha256(u16),
              "bytes": path.stat().st_size, "status": "complete"}
    write_json_atomic(path.with_suffix(".json"), record)
    return record


def _decode(path: Path) -> np.ndarray:
    with np.load(path) as planes:
        return (planes["hi"].astype(np.uint16) << 8) | planes["lo"]


def load_states(path: Path, keys: list[str] | None = None) -> dict[str, np.ndarray]:
    """Site key -> float32 [n, width] (exact: BF16 is the top half of float32)."""

    path = Path(path)
    record = json.loads(path.with_suffix(".json").read_text())
    u16 = _decode(path)
    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
    return {k: f32[i] for i, k in enumerate(record["keys"]) if keys is None or k in keys}


def validate_states(path: Path, identity: str | None = None) -> dict:
    """Check the sidecar, the file checksum and the decoded tensor checksum and shape."""

    path = Path(path)
    record = json.loads(path.with_suffix(".json").read_text())
    if record.get("status") != "complete" or record.get("schema") != STATES_SCHEMA:
        raise ValueError(f"Cache status/schema mismatch: {path}")
    if identity is not None and record["identity"] != identity:
        raise ValueError(f"Cache identity mismatch: {path}")
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"Cache checksum mismatch: {path}")
    u16 = _decode(path)
    if list(u16.shape) != [len(record["keys"]), *record["shape_per_key"]]:
        raise ValueError(f"Cache shape mismatch: {path}")
    if _tensor_sha256(u16) != record["tensor_sha256"]:
        raise ValueError(f"Cache tensor checksum mismatch: {path}")
    return record

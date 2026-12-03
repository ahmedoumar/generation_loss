"""Mechanism follow-ups (contract: configs/finetuning/distractor_load_v1_mechanism.json).

AttentionSwap       eager attention for the text decoder that can record the prefill attention probabilities of chosen
                    layers and inject them into a later pass (attention-pattern swap between two adapters), optionally
                    restricted to some heads (per layer) and some query rows (query_rows: image / text / final).
truncate_lora       keep k singular directions of every adapted matrix's update Delta W = (alpha / r) B A.
behaviour           accuracy, signed error and S_beh (answer ~ t + k, colour partialled) from parsed answers.
predict             greedy answers on a list of examples, optionally with a per-batch callback.
"""
from __future__ import annotations

import re

import numpy as np
import torch

from genloss.finetuning import build_prompt_inputs, greedy_responses, score_responses
from genloss.geometry import ratio, residualizer
from genloss.models import message_builder, model_device

_LAYER = re.compile(r"layers\.(\d+)\.")


# Attention-pattern swap -----------------------------------------------------------------------------------------

_SWAP_NAME = "genloss_swap"
_ACTIVE = {"controller": None}


def _repeat_kv(x, n):
    if n == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None].expand(b, h, n, t, d).reshape(b, h * n, t, d)


def _swap_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    ctrl = _ACTIVE["controller"]
    key = _repeat_kv(key, module.num_key_value_groups)
    value = _repeat_kv(value, module.num_key_value_groups)
    w = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        w = w + attention_mask[:, :, :, : key.shape[-2]]
    probs = torch.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
    if ctrl is not None and query.shape[2] > 1 and module.layer_idx in ctrl.layers:  # prefill pass only
        if ctrl.mode == "capture":
            ctrl.store[module.layer_idx] = probs.detach()
        elif ctrl.mode == "inject":
            donor = ctrl.store[module.layer_idx]
            if donor.shape != probs.shape:
                raise RuntimeError(f"donor pattern {tuple(donor.shape)} != recipient {tuple(probs.shape)}")
            sel = ctrl.selection(module.layer_idx, probs)
            probs = donor if sel is None else torch.where(sel, donor, probs)
    probs = torch.nn.functional.dropout(probs, p=dropout, training=module.training)
    return torch.matmul(probs, value).transpose(1, 2).contiguous(), probs


class AttentionSwap:
    """Routes the text decoder through an eager attention that can capture or inject prefill patterns.

    mode None: plain eager attention (every swap run and its baseline use this same implementation).
    Injection replaces whole patterns by default. heads ({layer: [query-head indices]}) restricts it to those heads
    (layers absent from the dict swap every head); rows (bool [batch, seq], set per batch with set_rows) restricts it
    to those query positions. Each pattern row is a distribution, so any head/row mix is still a valid pattern.
    """

    def __init__(self, decoder):
        from transformers import AttentionInterface, AttentionMaskInterface
        from transformers.masking_utils import eager_mask

        AttentionInterface.register(_SWAP_NAME, _swap_attention)
        AttentionMaskInterface.register(_SWAP_NAME, eager_mask)  # additive float masks, never mask=None + is_causal
        decoder.config._attn_implementation = _SWAP_NAME
        self.mode, self.layers, self.store, self.heads, self.rows = None, set(), {}, None, None
        _ACTIVE["controller"] = self

    def set(self, mode=None, layers=(), heads=None):
        self.mode, self.layers = mode, set(layers)
        self.heads = None if heads is None else {int(k): sorted(v) for k, v in heads.items()}
        if mode != "inject":
            self.store = {}
            self.rows = None

    def set_rows(self, rows=None):
        """Query positions to swap for the next prefill: bool [batch, seq], or None for every position."""
        self.rows = rows

    def selection(self, layer, probs):
        """Bool mask broadcastable to probs [batch, head, query, key] marking entries taken from the donor."""
        heads = None if self.heads is None else self.heads.get(layer)
        rows = getattr(self, "rows", None)
        if heads is None and rows is None:
            return None
        sel = torch.ones(1, 1, 1, 1, dtype=torch.bool, device=probs.device)
        if heads is not None:
            h = torch.zeros(probs.shape[1], dtype=torch.bool, device=probs.device)
            h[list(heads)] = True
            sel = sel & h[None, :, None, None]
        if rows is not None:
            if rows.shape != (probs.shape[0], probs.shape[2]):
                raise RuntimeError(f"row mask {tuple(rows.shape)} != (batch, query) {(probs.shape[0], probs.shape[2])}")
            sel = sel & rows.to(probs.device)[:, None, :, None]
        return sel


# LoRA updates ------------------------------------------------------------------------------------------------------

def lora_layer(name):
    """0-based decoder block of a LoRA tensor name."""
    return int(_LAYER.search(name).group(1))


def lora_svd(a, b, scaling):
    """Delta W = scaling * b @ a as (U, s, V) with Delta W = U diag(s) V^T, via two thin QRs (rank r)."""
    qb, rb = torch.linalg.qr(b.double())
    qa, ra = torch.linalg.qr(a.double().T)
    u, s, vh = torch.linalg.svd(scaling * rb @ ra.T)
    return qb @ u, s, qa @ vh.T


def truncate_lora(state, scaling, k, mode="top", rng=None):
    """Adapter state keeping k singular directions of each matrix's Delta W (top-k or k random ones).

    Returns the new state (same shapes, rank-r tensors padded with zeros) and the kept share of squared singular
    values summed over matrices.
    """
    out, kept, total = dict(state), 0.0, 0.0
    for name in [n for n in state if n.endswith(".lora_a")]:
        prefix = name[: -len(".lora_a")]
        a, b = state[name], state[prefix + ".lora_b"]
        r = a.shape[0]
        U, s, V = lora_svd(a, b, scaling)
        idx = np.arange(k) if mode == "top" else np.sort(rng.choice(r, k, replace=False))
        new_b = torch.zeros_like(b, dtype=torch.float64)
        new_a = torch.zeros_like(a, dtype=torch.float64)
        new_b[:, :k] = U[:, idx] * s[idx] / scaling
        new_a[:k] = V[:, idx].T
        out[prefix + ".lora_b"], out[name] = new_b.to(b.dtype), new_a.to(a.dtype)
        kept += float((s[idx] ** 2).sum())
        total += float((s ** 2).sum())
    return out, kept / total


# Behaviour ---------------------------------------------------------------------------------------------------------

def behaviour(pred, t, k, colour):
    """Accuracy over all images; signed error and S_beh over parsed answers (as in behaviour.csv)."""
    ok = ~np.isnan(pred)
    rec = dict(accuracy=float(np.mean(pred == t)), signed_error=float(np.mean(pred[ok] - t[ok])),
               mae=float(np.mean(np.abs(pred[ok] - t[ok]))), n_unparsed=int((~ok).sum()))
    if k.max() > 0:
        res = residualizer(colour[ok])
        rec["S_beh"], rec["slope_t"], rec["slope_k"] = ratio(res(pred[ok][:, None])[:, 0], res(np.c_[t, k][ok]))
    return rec


def s_beh_boot(pred, t, k, colour, rng, n_boot=1000, ref=None):
    """Bootstrap 95% CI of S_beh, or of S_beh(pred) - S_beh(ref) on the same resampled images (paired)."""
    ok = ~np.isnan(pred) if ref is None else ~np.isnan(pred) & ~np.isnan(ref)
    idx = np.flatnonzero(ok)
    out = []
    for _ in range(n_boot):
        b = rng.choice(idx, len(idx))
        s = behaviour(pred[b], t[b], k[b], colour[b])["S_beh"]
        if ref is not None:
            s -= behaviour(ref[b], t[b], k[b], colour[b])["S_beh"]
        out.append(s)
    return np.percentile(out, [2.5, 97.5])


def predict(model, processor, examples, batch_size=32, before_batch=None, order="image_first"):
    """Parsed greedy answers (NaN if unparsed); before_batch(chunk) runs before each batch is generated."""
    build = message_builder(order)
    preds = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start + batch_size]
        if before_batch is not None:
            before_batch(chunk)
        resp = greedy_responses(model, processor, chunk, build_messages=build, device=model_device(model),
                                batch_size=len(chunk))
        preds += [np.nan if r["predicted_answer"] is None else r["predicted_answer"] for r in score_responses(chunk, resp)]
    return np.array(preds, float)


@torch.no_grad()
def prefill(model, processor, chunk, order="image_first"):
    """One forward pass on the exact inputs greedy_responses builds for this chunk (for pattern capture).

    Returns the input_ids, so callers can build query-row masks for the same batch."""
    inputs = build_prompt_inputs(processor, chunk, build_messages=message_builder(order)).to(model_device(model))
    model(**inputs)
    return inputs["input_ids"]


def query_rows(input_ids, image_token_id, which):
    """Bool [batch, seq] query-row mask: 'image' (image tokens), 'text' (every position after the last image token:
    question, chat template, assistant prefix) or 'final' (the prompt-final position; prompts are left-padded)."""
    is_image = input_ids == image_token_id
    if which == "image":
        return is_image
    pos = torch.arange(input_ids.shape[1], device=input_ids.device).expand_as(input_ids)
    if which == "text":
        last = pos.masked_fill(~is_image, -1).max(1, keepdim=True).values
        if (last < 0).any():
            raise ValueError("a prompt has no image token")
        return pos > last
    if which == "final":
        return pos == input_ids.shape[1] - 1
    raise ValueError(f"unknown row set {which!r}")

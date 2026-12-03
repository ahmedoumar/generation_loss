from __future__ import annotations

import numpy as np
import pytest
import torch

from genloss.mechanism import AttentionSwap, behaviour, lora_layer, query_rows, truncate_lora


def _lora_state(rng, out_dim=12, in_dim=9, r=4):
    return {"m.layers.3.mlp.up_proj.lora_a": torch.tensor(rng.standard_normal((r, in_dim)), dtype=torch.float32),
            "m.layers.3.mlp.up_proj.lora_b": torch.tensor(rng.standard_normal((out_dim, r)), dtype=torch.float32)}


def test_truncation_keeps_full_update_and_best_rank_k():
    rng = np.random.default_rng(0)
    state, scaling = _lora_state(rng), 2.0
    a, b = state["m.layers.3.mlp.up_proj.lora_a"], state["m.layers.3.mlp.up_proj.lora_b"]
    dw = scaling * (b @ a).double()
    full, share = truncate_lora(state, scaling, 4)
    torch.testing.assert_close(scaling * (full["m.layers.3.mlp.up_proj.lora_b"] @ full["m.layers.3.mlp.up_proj.lora_a"]).double(),
                               dw, rtol=1e-4, atol=1e-4)
    assert share == pytest.approx(1.0)
    top, share2 = truncate_lora(state, scaling, 2)
    u, s, vh = torch.linalg.svd(dw)
    best = (u[:, :2] * s[:2]) @ vh[:2]  # Eckart-Young optimum
    torch.testing.assert_close(scaling * (top["m.layers.3.mlp.up_proj.lora_b"] @ top["m.layers.3.mlp.up_proj.lora_a"]).double(),
                               best, rtol=1e-4, atol=1e-4)
    assert share2 == pytest.approx(float((s[:2] ** 2).sum() / (s ** 2).sum()), rel=1e-6)
    rand, share3 = truncate_lora(state, scaling, 2, "random", np.random.default_rng(1))
    assert share3 <= share2 + 1e-9
    assert lora_layer("m.layers.3.mlp.up_proj.lora_a") == 3


def test_attention_swap_eager_matches_reference_and_injects():
    from transformers import Qwen3Config, Qwen3Model

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, attn_implementation="eager")
    model = Qwen3Model(cfg).eval()
    ids = torch.randint(0, 50, (2, 6))
    mask = torch.tensor([[0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
    with torch.no_grad():
        ref = model(input_ids=ids, attention_mask=mask).last_hidden_state
        swap = AttentionSwap(model)
        swap.set(None)
        same = model(input_ids=ids, attention_mask=mask).last_hidden_state
        torch.testing.assert_close(same[mask.bool()], ref[mask.bool()], rtol=1e-5, atol=1e-5)
        swap.set("capture", [1])
        model(input_ids=ids, attention_mask=mask)
        assert set(swap.store) == {1}
        swap.set("inject", [1])  # donor = recipient: injection is an exact identity
        again = model(input_ids=ids, attention_mask=mask).last_hidden_state
        torch.testing.assert_close(again, same)
        swap.store[1] = torch.full_like(swap.store[1], 1 / 6)  # uniform pattern changes the output
        changed = model(input_ids=ids, attention_mask=mask).last_hidden_state
        assert not torch.allclose(changed, same)
        # head- and row-restricted injection equals a manual mix of the two patterns
        layer = model.layers[1].self_attn
        seen = {}
        hook = layer.register_forward_hook(lambda m, a, k, o: seen.__setitem__("probs", o[1]), with_kwargs=True)
        donor = torch.rand_like(swap.store[1])
        donor = donor / donor.sum(-1, keepdim=True)
        swap.set(None)
        model(input_ids=ids, attention_mask=mask)
        own = seen["probs"].clone()
        swap.set("inject", [1], heads={1: [2]})
        swap.store[1] = donor
        rows = torch.zeros(2, 6, dtype=torch.bool)
        rows[:, -2:] = True
        swap.set_rows(rows)
        model(input_ids=ids, attention_mask=mask)
        expect = own.clone()
        expect[:, 2, -2:] = donor[:, 2, -2:]
        torch.testing.assert_close(seen["probs"], expect)
        swap.set_rows(None)
        model(input_ids=ids, attention_mask=mask)
        expect = own.clone()
        expect[:, 2] = donor[:, 2]
        torch.testing.assert_close(seen["probs"], expect)
        swap.set("inject", [0, 1], heads={1: [0]})  # layer 0 absent from heads: all of its heads are swapped
        assert swap.selection(0, own) is None and swap.selection(1, own).shape == (1, 4, 1, 1)
        hook.remove()


def test_query_rows():
    ids = torch.tensor([[0, 5, 9, 9, 9, 3, 4], [5, 1, 9, 9, 2, 3, 4]])  # 0 = pad (left), 9 = image token
    assert query_rows(ids, 9, "image").tolist() == (ids == 9).tolist()
    assert query_rows(ids, 9, "text").tolist() == [[0, 0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 1, 1, 1]]
    assert query_rows(ids, 9, "final")[:, -1].all() and query_rows(ids, 9, "final").sum() == 2
    with pytest.raises(ValueError):
        query_rows(torch.tensor([[1, 2, 3]]), 9, "text")


def test_behaviour_recovers_planted_shortcut():
    rng = np.random.default_rng(0)
    t = rng.integers(1, 21, 400).astype(float)
    k = rng.integers(1, 41, 400).astype(float)
    colour = rng.choice(["red", "blue", "black"], 400)
    pred = np.rint(t + 0.3 * k)
    rec = behaviour(pred, t, k, colour)
    assert rec["S_beh"] == pytest.approx(0.3, abs=0.02)
    pred[0] = np.nan
    assert behaviour(pred, t, k, colour)["n_unparsed"] == 1

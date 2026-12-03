import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from genloss.representation_cache import (ImageTokenCapture, PromptFinalCapture, final_positions, load_states,
                                          save_states, validate_states)


def test_final_positions_handles_left_right_and_internal_padding():
    mask = torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0], [1, 0, 1, 0]])
    assert final_positions(mask).tolist() == [3, 1, 2]
    with pytest.raises(ValueError):
        final_positions(torch.zeros(2, 4))


def test_states_roundtrip_is_bit_exact_including_edge_values(tmp_path):
    x = torch.randn(3, 10, 12).bfloat16()
    x[0, 0, :6] = torch.tensor([0.0, -0.0, 1e-38, -3.0e38, 65504.0, 1e-3]).bfloat16()
    path = tmp_path / "states.npz"
    rec = save_states(path, x, ["block_01", "block_02", "final_norm"], {"identity": "test", "ids": list("abcdefghij")})
    assert rec["shape_per_key"] == [10, 12] and json.loads(path.with_suffix(".json").read_text())["ids"][0] == "a"
    validate_states(path, "test")
    loaded = load_states(path)
    assert list(loaded) == ["block_01", "block_02", "final_norm"]
    for i, k in enumerate(loaded):
        assert loaded[k].dtype == np.float32
        np.testing.assert_array_equal(loaded[k].view(np.uint32), x[i].float().numpy().view(np.uint32))  # sign of -0 too
    assert list(load_states(path, ["final_norm"])) == ["final_norm"]


def test_states_refuse_overwrite_bad_input_and_detect_corruption(tmp_path):
    x = torch.randn(2, 4, 8).bfloat16()
    path = tmp_path / "states.npz"
    save_states(path, x, ["a", "b"], {"identity": "test"})
    with pytest.raises(FileExistsError):
        save_states(path, x, ["a", "b"], {"identity": "test"})
    with pytest.raises(ValueError):
        save_states(tmp_path / "f32.npz", x.float(), ["a", "b"], {"identity": "test"})
    with pytest.raises(ValueError):
        save_states(tmp_path / "keys.npz", x, ["a"], {"identity": "test"})
    with pytest.raises(ValueError, match="identity"):
        validate_states(path, "different")
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1
    path.write_bytes(data)
    with pytest.raises(Exception):
        validate_states(path)


def _decoder():
    class Shift(torch.nn.Module):
        def forward(self, hidden_states):
            return hidden_states + 1
    return SimpleNamespace(layers=torch.nn.ModuleList([Shift(), Shift()]), norm=torch.nn.Identity())


def _run(decoder, x):
    h = x
    for layer in decoder.layers:
        h = layer(hidden_states=h)
    decoder.norm(h)


def test_prompt_final_capture_uses_last_attended_position_at_every_site():
    decoder = _decoder()
    capture = PromptFinalCapture(decoder)
    mask = torch.tensor([[1, 1, 0], [0, 1, 1]])
    x = torch.arange(12).reshape(2, 3, 2).to(torch.bfloat16)
    capture.begin(mask)
    _run(decoder, x)
    actual = capture.finish()
    wanted = x[torch.arange(2), torch.tensor([1, 2])]
    assert capture.keys == ["input", "block_01", "block_02", "final_norm"]
    assert torch.equal(actual[0], wanted)
    assert torch.equal(actual[1], wanted + 1)
    assert torch.equal(actual[2], wanted + 2)
    assert torch.equal(actual[3], actual[2])
    capture.close()
    assert not decoder.layers[0]._forward_pre_hooks
    assert not decoder.layers[1]._forward_hooks


def test_image_token_capture_averages_masked_positions_only():
    decoder = _decoder()
    capture = ImageTokenCapture(decoder)
    x = torch.tensor([[[0.0], [2.0], [4.0], [100.0]], [[1.0], [3.0], [-50.0], [5.0]]]).bfloat16()
    capture.begin(torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool))
    _run(decoder, x)
    out = capture.finish()
    assert out[0, :, 0].tolist() == [2.0, 2.0]   # input: means of {0, 2, 4} and {1, 3}
    assert out[2, :, 0].tolist() == [4.0, 4.0]   # two blocks later
    capture.close()
    with pytest.raises(ValueError, match="image tokens"):
        ImageTokenCapture(decoder).begin(torch.tensor([[1, 0], [0, 0]], dtype=torch.bool))

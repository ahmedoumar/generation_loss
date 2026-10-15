import json

import pytest
import torch

from genloss.representation_cache import final_positions, save_cache, validate_cache


def test_final_positions_handles_left_right_and_internal_padding():
    mask = torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0], [1, 0, 1, 0]])
    assert final_positions(mask).tolist() == [3, 1, 2]
    with pytest.raises(ValueError):
        final_positions(torch.zeros(2, 4))


def test_bf16_roundtrip_and_corruption_detection(tmp_path):
    from safetensors.torch import load_file
    x = torch.randn(10, 12).bfloat16()
    path = tmp_path/'states.safetensors'
    meta = {'identity': 'test-identity', 'ids': [str(i) for i in range(10)]}
    save_cache(path, {'block_01': x, 'final_norm': x * 2}, meta)
    validate_cache(path, 'test-identity')
    assert torch.equal(load_file(str(path))['block_01'], x)
    with pytest.raises(ValueError, match='identity'):
        validate_cache(path, 'different')
    with pytest.raises(FileExistsError):
        save_cache(path, {'block_01': x}, meta)
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match='checksum'):
        validate_cache(path)

def test_capture_uses_same_final_position_and_distinguishes_final_norm():
    from types import SimpleNamespace
    from genloss.representation_cache import PromptFinalCapture

    class Shift(torch.nn.Module):
        def forward(self, hidden_states):
            return hidden_states + 1

    decoder = SimpleNamespace(layers=torch.nn.ModuleList([Shift(), Shift()]),
                              norm=torch.nn.Identity())
    capture = PromptFinalCapture(decoder)
    mask = torch.tensor([[1, 1, 0], [0, 1, 1]])
    x = torch.arange(12).reshape(2, 3, 2).to(torch.bfloat16)
    capture.begin(mask)
    h = x
    for layer in decoder.layers:
        h = layer(hidden_states=h)
    decoder.norm(h)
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

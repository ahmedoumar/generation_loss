import pytest

from genloss.constrained_decoding import (
    build_count_constraint,
    validate_finite_answer_token_ids,
)


class PrefixTokenizer:
    eos_token_id = 99

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return {
            "{1}": [10, 1, 11],
            "{10}": [10, 1, 0, 11],
        }[text]


def test_constraint_uses_only_generated_suffix_after_padded_prompt() -> None:
    constraint = build_count_constraint(PrefixTokenizer(), [1, 10], prompt_length=4)
    prompt = [0, 7, 8, 9]
    assert constraint(0, prompt) == [10]
    assert constraint(1, [*prompt, 10]) == [1]
    assert constraint(0, [*prompt, 10, 1]) == [0, 11]
    assert constraint(0, [*prompt, 10, 1, 11]) == [99]


def test_strict_validation_accepts_candidate_terminal_and_batch_padding() -> None:
    result = validate_finite_answer_token_ids(
        [10, 1, 11, 99, 0, 0],
        sequences=((10, 1, 11), (10, 1, 0, 11)),
        terminal_ids=(99,),
        pad_token_ids=(0,),
    )
    assert result.sequence == (10, 1, 11)
    assert result.terminal_id == 99
    assert result.trailing_ids == (99, 0, 0)


@pytest.mark.parametrize(
    "generated",
    (
        [10, 1, 11],  # missing terminal
        [10, 2, 11, 99],  # unregistered candidate
        [10, 1, 11, 0, 99],  # padding before terminal
        [10, 1, 11, 99, 7],  # illegal trailing token
        [10, 1, 11, 99, 98],  # a second distinct terminal is not padding
    ),
)
def test_strict_validation_rejects_noncanonical_token_rows(generated) -> None:
    with pytest.raises(ValueError, match="not exactly one registered"):
        validate_finite_answer_token_ids(
            generated,
            sequences=((10, 1, 11),),
            terminal_ids=(99, 98),
            pad_token_ids=(0,),
        )


def test_strict_validation_rejects_duplicate_candidate_tokenizations() -> None:
    with pytest.raises(ValueError, match="must be unique"):
        validate_finite_answer_token_ids(
            [10, 1, 11, 99],
            sequences=((10, 1, 11), (10, 1, 11)),
            terminal_ids=(99,),
        )

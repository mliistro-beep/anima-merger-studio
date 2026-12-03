"""The prompt sent to `generate`: the template, the trigger words of the LoRAs and the estimate."""

from anima_merger.preview.request import MAX_TEXT_TOKENS
from anima_merger.viewmodel.preview_prompt import (
    PLACEHOLDER,
    TOKEN_WARNING_SHARE,
    compose_negative,
    compose_prompt,
    estimated_tokens,
    joined_triggers,
    near_token_limit,
)


def test_without_template_and_triggers_the_prompt_is_kept_as_it_is() -> None:
    assert compose_prompt("", "1girl, smile", ()) == "1girl, smile"


def test_the_trigger_words_come_before_the_prompt() -> None:
    assert compose_prompt("", "1girl, smile", ("mychar", "")) == "mychar, 1girl, smile"


def test_the_template_takes_the_prompt_in_its_placeholder() -> None:
    template = f"masterpiece, {PLACEHOLDER}, best quality"

    result = compose_prompt(template, "1girl", ("mychar",))

    assert result == "masterpiece, mychar, 1girl, best quality"


def test_a_template_without_the_placeholder_takes_the_prompt_at_the_end() -> None:
    assert compose_prompt("masterpiece", "1girl", ()) == "masterpiece, 1girl"


def test_empty_parts_leave_no_double_commas() -> None:
    template = f"masterpiece, {PLACEHOLDER}, best quality"

    assert compose_prompt(template, "  ", ()) == "masterpiece, best quality"
    assert compose_prompt(f"{PLACEHOLDER}, best quality", "", ()) == "best quality"
    assert compose_prompt("", "", ()) == ""


def test_the_placeholder_is_replaced_everywhere() -> None:
    assert compose_prompt(f"{PLACEHOLDER} and {PLACEHOLDER}", "cat", ()) == "cat and cat"


def test_the_triggers_of_the_rows_are_joined_once_each_in_order() -> None:
    assert joined_triggers(("a, b", " ", "B,c", "a")) == ("a", "b", "c")


def test_the_negative_uses_its_template_and_never_the_triggers() -> None:
    assert compose_negative(f"lowres, {PLACEHOLDER}", "blurry") == "lowres, blurry"
    assert compose_negative("", "blurry") == "blurry"
    assert compose_negative("lowres", "") == "lowres"


def test_the_estimate_grows_with_the_text_and_warns_near_the_limit() -> None:
    assert estimated_tokens("") == 0
    assert estimated_tokens("abc") == 1
    short = "1girl, smile"
    long_text = "word " * MAX_TEXT_TOKENS

    assert not near_token_limit(short)
    assert near_token_limit(long_text)
    assert 0 < TOKEN_WARNING_SHARE < 1


def test_a_comma_at_the_start_of_the_prompt_is_not_doubled_after_the_trigger_words() -> None:
    assert compose_prompt("", ", smile", ("my",)) == "my, smile"
    assert compose_prompt("", " , , smile", ("my",)) == "my, smile"
    assert compose_prompt("", ",", ("my",)) == "my"


def test_the_text_typed_is_otherwise_kept_as_it_is() -> None:
    assert compose_prompt("", ", a,, b", ()) == ", a,, b"
    assert compose_prompt("", "a,, b,\nc,", ("my",)) == "my, a,, b,\nc,"

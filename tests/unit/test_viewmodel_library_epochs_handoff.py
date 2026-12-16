"""The epochs of a training of the Library handed to the Compatibility page (M5r3b)."""

from pathlib import Path

from anima_merger.core.compat_epochs_request import MAX_EPOCHS, MIN_EPOCHS
from anima_merger.i18n import set_language
from anima_merger.library.model import FileFacts
from anima_merger.viewmodel.library_epochs_handoff import (
    compare_refusal,
    epochs_to_compare,
    replace_epochs_question,
)
from tests.unit.library_index_helpers import facts


def epochs(count: int, *, unreadable: tuple[int, ...] = ()) -> tuple[FileFacts, ...]:
    return tuple(
        facts(
            f"/l/acl/acl-{number:06d}.safetensors",
            epoch=number,
            problem="not a LoRA" if number in unreadable else None,
        )
        for number in range(1, count + 1)
    )


def test_the_readable_epochs_are_compared_in_their_order() -> None:
    files = epochs(4, unreadable=(2,))

    assert epochs_to_compare(files) == (
        Path("/l/acl/acl-000001.safetensors"),
        Path("/l/acl/acl-000003.safetensors"),
        Path("/l/acl/acl-000004.safetensors"),
    )
    assert compare_refusal(files) is None


def test_one_readable_epoch_is_not_enough() -> None:
    refusal = compare_refusal(epochs(2, unreadable=(1,)))

    assert refusal is not None
    assert str(MIN_EPOCHS) in refusal


def test_no_training_has_nothing_to_compare() -> None:
    assert compare_refusal(()) is not None
    assert epochs_to_compare(()) == ()


def test_too_many_epochs_are_refused_with_what_to_do() -> None:
    refusal = compare_refusal(epochs(MAX_EPOCHS + 1))

    assert refusal is not None
    assert str(MAX_EPOCHS) in refusal
    assert "Some files" in refusal


def test_the_largest_comparison_is_allowed() -> None:
    assert compare_refusal(epochs(MAX_EPOCHS)) is None


def test_an_empty_list_is_replaced_without_a_question() -> None:
    new = epochs_to_compare(epochs(3))

    assert replace_epochs_question((), new) == ""
    assert replace_epochs_question(("  ",), new) == ""


def test_the_same_files_are_not_asked_about() -> None:
    new = epochs_to_compare(epochs(3))

    assert replace_epochs_question(tuple(str(path) for path in reversed(new)), new) == ""


def test_other_files_are_replaced_after_a_question_that_counts_them() -> None:
    new = epochs_to_compare(epochs(3))

    question = replace_epochs_question(("/other/a.safetensors", "/other/b.safetensors"), new)

    assert "2" in question and "3" in question
    assert question.endswith("?")


def test_the_texts_are_in_italian() -> None:
    set_language("it")

    refusal = compare_refusal(())
    question = replace_epochs_question(("/x.safetensors",), epochs_to_compare(epochs(2)))

    assert refusal is not None and "epoche" in refusal
    assert "epoche" in question

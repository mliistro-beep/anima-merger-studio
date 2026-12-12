"""The LoRAs handed to the Preview page by the Compatibility and Fix conflict pages."""

import os
from pathlib import Path

import pytest

from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.compat_fix_form import CompatFixForm
from anima_merger.viewmodel.preview_handoff import (
    HandoffSource,
    LoraHandoff,
    fixed_handoff,
    handoff_note,
    lost_loras,
    pair_handoff,
    received,
)

A = BakeLoraRow("/m/a.safetensors", "0.8", "global=0.5", "28")
B = BakeLoraRow("/m/b.safetensors", "0.6")
C = BakeLoraRow("/m/c.safetensors")


def sent(*rows: BakeLoraRow, original: str = "") -> LoraHandoff:
    return LoraHandoff(rows, HandoffSource.COMPAT, original)


def test_the_pair_is_its_two_rows_in_order() -> None:
    assert pair_handoff((A, B, C), 0, 2) == sent(A, C)


@pytest.mark.parametrize("pair", [(0, 3), (-1, 0)])
def test_a_pair_outside_the_rows_is_none(pair: tuple[int, int]) -> None:
    assert pair_handoff((A, B, C), *pair) is None


def test_a_pair_with_a_row_without_a_file_is_none() -> None:
    assert pair_handoff((A, BakeLoraRow(" ")), 0, 1) is None


def test_the_fixed_pair_is_the_reference_and_the_new_lora_at_strength_one() -> None:
    form = CompatFixForm(reference="/m/a.safetensors", fix="/m/b.safetensors", fix_blocks="40")

    handoff = fixed_handoff(form, Path("/m/new.safetensors"))
    rows = handoff.rows

    assert [row.path for row in rows] == ["/m/a.safetensors", "/m/new.safetensors"]
    assert [row.strength for row in rows] == ["", ""]
    assert rows[1].source_blocks == "40"
    assert handoff.original == "/m/b.safetensors" and handoff.source is HandoffSource.FIX


def test_new_files_get_words_proposed_and_only_file_and_strength_pass() -> None:
    got = received((BakeLoraRow(triggers="lost"),), sent(A, B))

    assert got.rows == (BakeLoraRow(A.path, "0.8"), BakeLoraRow(B.path, "0.6"))
    assert got.propose == (0, 1)


def test_a_file_already_in_the_list_keeps_its_words_even_empty() -> None:
    current = (BakeLoraRow(B.path, "1", triggers="bob"), BakeLoraRow(C.path))

    got = received(current, sent(A, B, C))

    assert [row.triggers for row in got.rows] == ["", "bob", ""]
    assert got.rows[1].strength == "0.6"
    assert got.propose == (0,)


def test_the_same_new_file_twice_gets_words_once() -> None:
    got = received((), sent(B, BakeLoraRow(B.path, "0.2")))

    assert [row.strength for row in got.rows] == ["0.6", "0.2"] and got.propose == (0,)


def test_a_relative_path_is_made_absolute() -> None:
    got = received((), sent(BakeLoraRow(" x.safetensors "), B))

    assert got.rows[0].path == os.path.abspath("x.safetensors")


def test_words_still_looked_for_are_proposed_again_unless_typed() -> None:
    current = (BakeLoraRow(B.path), BakeLoraRow(C.path, triggers="typed"))

    got = received(current, sent(B, C), waiting=(0, 1))

    assert [row.triggers for row in got.rows] == ["", "typed"] and got.propose == (0,)


@pytest.mark.parametrize("words", ["mine", ""])
def test_a_fixed_lora_takes_the_words_of_the_lora_before_the_fix(words: str) -> None:
    current = (BakeLoraRow(B.path, triggers=words),)

    got = received(current, sent(A, C, original=B.path))

    assert got.rows[1].triggers == words and got.propose == (0,)


def test_a_fixed_lora_already_there_keeps_its_own_words() -> None:
    current = (BakeLoraRow(B.path, triggers="old"), BakeLoraRow(C.path, triggers="own"))

    assert received(current, sent(A, C, original=B.path)).rows[1].triggers == "own"


def test_a_fixed_lora_gets_words_proposed_without_the_original() -> None:
    assert received((), sent(A, C, original=B.path)).propose == (0, 1)
    waiting = received((BakeLoraRow(B.path),), sent(A, C, original=B.path), waiting=(0,))
    assert waiting.propose == (0, 1)


def test_lost_loras_are_the_other_files_and_the_repeated_rows() -> None:
    current = (A, A, C, BakeLoraRow(" "))

    assert lost_loras(current, (A, B)) == ("c.safetensors", "a.safetensors")
    assert lost_loras((A, B), (B, A)) == ()
    assert lost_loras((A, A), (A, A)) == ()


def test_the_note_names_the_page_and_the_files_with_weights() -> None:
    note = handoff_note(sent(A, B))

    assert "Compatibility page" in note and "Complete the form" in note
    assert "block weights of a.safetensors" in note and "generation" in note
    assert "b.safetensors" not in note


def test_the_note_names_every_file_once() -> None:
    weighted = BakeLoraRow("/m/b.safetensors", weights="global=0.2")

    assert "weights of a.safetensors, b.safetensors are" in handoff_note(sent(A, weighted))
    assert "weights of a.safetensors are" in handoff_note(sent(A, A))


def test_the_note_of_a_fix_names_its_page_and_has_no_warning() -> None:
    note = handoff_note(LoraHandoff((B, C), HandoffSource.FIX, A.path))

    assert "Fix conflict page" in note and "weights" not in note and "generation" not in note


def test_neutral_weights_are_no_warning() -> None:
    assert "weights" not in handoff_note(sent(B, BakeLoraRow(C.path, weights="global=1")))

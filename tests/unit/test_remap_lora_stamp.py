"""M1.7 review: the stamp of a file is only a default for the source, never a limit."""

from pathlib import Path

import pytest

from anima_merger.core.remap_errors import InvalidSourceGeneration, NothingToRemap
from anima_merger.core.remap_stamp import FROM_KEY, TO_KEY
from tests.synthetic import write_lora
from tests.unit.conversion_helpers import stored
from tests.unit.remap_helpers import expected_name, remap
from tests.unit.test_remap_lora_metadata import partial


def stamped(tmp_path: Path, blocks: int, first: int, last: int) -> Path:
    """A real LoRA of `blocks` blocks with a (possibly false) stamp `first` -> `last`."""
    return write_lora(
        tmp_path / "a.safetensors",
        blocks=blocks,
        values="random",
        metadata={FROM_KEY: str(first), TO_KEY: str(last)},
    )


def names_of(source: Path, dest: Path, old: int, new: int) -> bool:
    return list(stored(dest)) == [expected_name(k, old, new) for k in stored(source)]


def test_the_stamp_supplies_the_source_and_the_result_says_so(tmp_path: Path) -> None:
    lora = stamped(tmp_path, 28, 28, 40)
    result, dest = remap(lora, "b.safetensors", 52)
    assert result.source_blocks == 40
    assert names_of(lora, dest, 40, 52)
    text = next(w for w in result.warnings if "Source taken from the remap stamp" in w)
    assert "28 -> 40" in text
    assert "give the source generation yourself" in text


def test_a_source_given_wins_over_the_stamp_and_the_disagreement_is_reported(
    tmp_path: Path,
) -> None:
    lora = stamped(tmp_path, 28, 28, 40)
    result, dest = remap(lora, "b.safetensors", 52, source_blocks=28)
    assert result.source_blocks == 28
    assert names_of(lora, dest, 28, 52)
    text = next(w for w in result.warnings if "disagrees with the remap stamp" in w)
    assert "28 -> 40" in text
    assert not any("Source taken from the remap stamp" in w for w in result.warnings)


def test_a_source_given_may_differ_from_a_stamp_that_would_end_in_nothing_to_do(
    tmp_path: Path,
) -> None:
    lora = stamped(tmp_path, 28, 28, 52)
    result, dest = remap(lora, "b.safetensors", 52, source_blocks=28)
    assert names_of(lora, dest, 28, 52)
    assert any("disagrees with the remap stamp" in w for w in result.warnings)


def test_nothing_to_do_caused_by_the_stamp_says_so_and_how_to_override(tmp_path: Path) -> None:
    lora = stamped(tmp_path, 28, 28, 52)
    with pytest.raises(NothingToRemap) as caught:
        remap(lora, "b.safetensors", 52)
    text = str(caught.value)
    assert "remap stamp" in text
    assert "source_blocks" in text
    assert "28 -> 52" in text


def test_a_stamp_can_never_lower_what_the_blocks_of_the_file_need(tmp_path: Path) -> None:
    lora = stamped(tmp_path, 52, 28, 40)  # the file has blocks past the stamped generation
    with pytest.raises(NothingToRemap) as caught:
        remap(lora, "b.safetensors", 52)  # taken as 52 blocks, not as the stamped 40
    assert "remap stamp" not in str(caught.value)
    with pytest.raises(InvalidSourceGeneration):
        remap(lora, "c.safetensors", 52, source_blocks=40)


ASSUMED_KEY = "anima_merger.remapped_source_assumed"


def metadata_of(path: Path) -> dict[str, str]:
    from anima_merger.core.io import read_header

    return dict(read_header(path).metadata)


def test_a_guessed_source_is_recorded_as_a_guess_and_a_given_one_is_not(tmp_path: Path) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=28)
    _, guessed = remap(lora, "g.safetensors", 40)
    _, given = remap(lora, "k.safetensors", 40, source_blocks=28)
    assert metadata_of(guessed)[ASSUMED_KEY] == "1"
    assert ASSUMED_KEY not in metadata_of(given)


def test_a_later_remap_keeps_saying_the_first_source_was_only_assumed(tmp_path: Path) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=28)
    _, middle = remap(lora, "m.safetensors", 40)
    result, dest = remap(middle, "b.safetensors", 52)
    assert metadata_of(dest)[ASSUMED_KEY] == "1"
    assert any("was only assumed" in w and "28" in w for w in result.warnings)


def test_a_source_given_that_agrees_with_the_stamp_keeps_the_history_and_the_guess(
    tmp_path: Path,
) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=28)
    _, middle = remap(lora, "m.safetensors", 40)
    result, dest = remap(middle, "b.safetensors", 52, source_blocks=40)
    assert metadata_of(dest)[FROM_KEY] == "28"
    assert metadata_of(dest)[ASSUMED_KEY] == "1"
    assert any("was only assumed" in w for w in result.warnings)


def test_a_source_given_against_a_guessed_stamp_ends_the_guess(tmp_path: Path) -> None:
    full = write_lora(tmp_path / "full.safetensors", blocks=28)
    lora = partial(full, tmp_path / "a.safetensors", 5)  # low blocks: 28 is possible after 40
    _, middle = remap(lora, "m.safetensors", 40)
    result, dest = remap(middle, "b.safetensors", 52, source_blocks=28)
    assert ASSUMED_KEY not in metadata_of(dest)
    assert metadata_of(dest)[FROM_KEY] == "28"
    assert not any("was only assumed" in w for w in result.warnings)


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
@pytest.mark.parametrize("how", ["assumed", "given"])
def test_28_to_40_to_52_equals_28_to_52_with_the_guess_flag_too(
    tmp_path: Path, fmt: str, how: str
) -> None:
    lora = write_lora(
        tmp_path / "a.safetensors",
        blocks=28,
        fmt=fmt,  # type: ignore[arg-type]
        values="random",
        seed=6,
        metadata={"ss_note": "n", "sshs_legacy_hash": "00"},
    )
    first = {} if how == "assumed" else {"source_blocks": 28}
    second = {} if how == "assumed" else {"source_blocks": 40}
    _, middle = remap(lora, "m.safetensors", 40, **first)
    _, chained = remap(middle, "c.safetensors", 52, **second)
    _, direct = remap(lora, "d.safetensors", 52, **first)
    assert stored(chained) == stored(direct)
    assert metadata_of(chained) == metadata_of(direct)
    assert (ASSUMED_KEY in metadata_of(chained)) == (how == "assumed")

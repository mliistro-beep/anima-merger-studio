"""The advice for an existing destination: models are never overwritten, a CSV may be."""

import errno
from pathlib import Path
from typing import BinaryIO

import pytest

from anima_merger.core.atomic_file import exists_error
from anima_merger.core.inspect import check_csv_destination
from anima_merger.core.safe_write import SafeWriteError


def test_a_model_file_is_never_offered_for_overwriting(tmp_path: Path) -> None:
    for name in ("m.safetensors", "M.SAFETENSORS"):
        text = str(exists_error(tmp_path / name))
        assert "Choose another name: models are never overwritten" in text
        assert "allow overwriting" not in text


def test_a_csv_keeps_its_wording_because_it_has_an_overwrite_option(tmp_path: Path) -> None:
    (tmp_path / "t.csv").write_text("x")
    with pytest.raises(SafeWriteError, match="Choose another name or allow overwriting it"):
        check_csv_destination(tmp_path / "t.csv", overwrite=False)


NEUTRAL = "Choose another name"
OFFER = "Choose another name or allow overwriting it"


def _text(error: BaseException) -> str:
    return str(error)


def test_the_default_advice_is_neutral_for_every_kind_of_file(tmp_path: Path) -> None:
    for name in ("t.csv", "t.json", "t.safetensors"):
        text = str(exists_error(tmp_path / name))
        assert NEUTRAL in text and "allow overwriting" not in text


def test_the_offer_is_made_only_when_the_caller_says_there_is_an_option(tmp_path: Path) -> None:
    assert OFFER in str(exists_error(tmp_path / "t.csv", overwrite_offered=True))
    assert OFFER in str(exists_error(tmp_path / "t.json", overwrite_offered=True))
    models = str(exists_error(tmp_path / "t.safetensors", overwrite_offered=True))
    assert "models are never overwritten" in models and "allow overwriting" not in models


def test_the_destination_checks_pass_the_choice_on(tmp_path: Path) -> None:
    from anima_merger.core import atomic_file, safe_write

    (tmp_path / "t.csv").write_text("x")
    for module in (atomic_file, safe_write):
        with pytest.raises(SafeWriteError) as neutral:
            module.check_destination(tmp_path / "t.csv", overwrite=False, suffix=".csv")
        assert "allow overwriting" not in str(neutral.value)
        with pytest.raises(SafeWriteError, match=OFFER):
            module.check_destination(
                tmp_path / "t.csv", overwrite=False, suffix=".csv", overwrite_offered=True
            )


def _publish_race(tmp_path: Path, **options: bool) -> SafeWriteError:
    from anima_merger.core.atomic_file import write_atomic

    target = tmp_path / "race.csv"

    def fill(handle: BinaryIO) -> None:
        handle.write(b"data")
        target.write_text("someone else")  # appears after the early check

    with pytest.raises(SafeWriteError) as caught:
        write_atomic(target, fill, overwrite=False, **options)
    return caught.value


def test_the_publish_race_uses_the_choice_too(tmp_path: Path) -> None:
    assert "allow overwriting" not in str(_publish_race(tmp_path))
    offered = tmp_path / "offered"
    offered.mkdir()
    assert OFFER in str(_publish_race(offered, overwrite_offered=True))


def test_the_publish_race_without_hard_links_uses_the_choice_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_links(*args: object, **kwargs: object) -> None:
        raise OSError(errno.EPERM, "no hard links here")

    monkeypatch.setattr("anima_merger.core.atomic_file.os.link", no_links)
    assert NEUTRAL in str(_publish_race(tmp_path))
    offered = tmp_path / "offered"
    offered.mkdir()
    assert OFFER in str(_publish_race(offered, overwrite_offered=True))


def test_the_text_and_table_writers_are_neutral_unless_told_otherwise(tmp_path: Path) -> None:
    from anima_merger.core.safe_write import write_csv_rows, write_text_file

    (tmp_path / "t.csv").write_text("x")
    (tmp_path / "t.txt").write_text("x")
    with pytest.raises(SafeWriteError) as csv_error:
        write_csv_rows([["a"]], tmp_path / "t.csv", overwrite=False, protected=())
    assert NEUTRAL in str(csv_error.value) and "allow overwriting" not in str(csv_error.value)
    with pytest.raises(SafeWriteError) as text_error:
        write_text_file("x", tmp_path / "t.txt", suffix=".txt", overwrite=False)
    assert "allow overwriting" not in str(text_error.value)
    with pytest.raises(SafeWriteError, match=OFFER):
        write_csv_rows(
            [["a"]], tmp_path / "t.csv", overwrite=False, protected=(), overwrite_offered=True
        )
    with pytest.raises(SafeWriteError, match=OFFER):
        write_text_file(
            "x", tmp_path / "t.txt", suffix=".txt", overwrite=False, overwrite_offered=True
        )


def test_the_publish_race_of_the_inspect_csv_offers_its_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.core.inspect import InspectResult
    from anima_merger.core.inspect import write_csv as inspect_write_csv

    dest = tmp_path / "out.csv"
    real = check_csv_destination

    def check_then_race(path: Path, *, overwrite: bool) -> Path:
        checked = real(path, overwrite=overwrite)
        checked.write_text("someone else")
        return checked

    monkeypatch.setattr(
        "anima_merger.core.inspect.csv_export.check_csv_destination", check_then_race
    )
    with pytest.raises(SafeWriteError, match=OFFER):
        inspect_write_csv(InspectResult((), (), (), ()), dest)


def test_the_block_map_tables_are_neutral(tmp_path: Path) -> None:
    from anima_merger.core.blockmap import write_skipped_table

    dest = tmp_path / "skipped.csv"
    write_skipped_table([], dest)
    with pytest.raises(SafeWriteError) as caught:
        write_skipped_table([], dest)
    assert NEUTRAL in str(caught.value) and "allow overwriting" not in str(caught.value)

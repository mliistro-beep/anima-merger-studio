"""What the model picker says about a file, from its header only."""

from pathlib import Path

import pytest

from anima_merger.core.inspect import inspect_file
from anima_merger.core.remap_stamp import FROM_KEY, TO_KEY
from anima_merger.viewmodel.model_summary import (
    ModelPathError,
    check_model_path,
    summarize,
)
from tests.st_files import write_raw, write_safetensors
from tests.synthetic import write_checkpoint, write_lora


def test_a_safetensors_path_is_accepted(tmp_path: Path) -> None:
    path = write_checkpoint(tmp_path / "m.safetensors", blocks=28)

    assert check_model_path(f"  {path}  ") == path


def test_the_extension_check_ignores_case(tmp_path: Path) -> None:
    path = write_checkpoint(tmp_path / "M.SafeTensors", blocks=28)

    assert check_model_path(str(path)) == path


@pytest.mark.parametrize("name", ["m.ckpt", "m.pt", "m.bin", "m.pth"])
def test_pickle_formats_are_refused_with_the_reason(tmp_path: Path, name: str) -> None:
    (tmp_path / name).write_bytes(b"x")

    with pytest.raises(ModelPathError) as raised:
        check_model_path(str(tmp_path / name))

    assert "safetensors" in str(raised.value)
    assert "code" in str(raised.value)


def test_another_extension_is_refused_with_advice(tmp_path: Path) -> None:
    (tmp_path / "m.png").write_bytes(b"x")

    with pytest.raises(ModelPathError, match=r"\.safetensors"):
        check_model_path(str(tmp_path / "m.png"))


@pytest.mark.parametrize("text", ["", "   "])
def test_an_empty_path_is_refused(text: str) -> None:
    with pytest.raises(ModelPathError, match="empty"):
        check_model_path(text)


def test_a_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ModelPathError, match="does not exist"):
        check_model_path(str(tmp_path / "none.safetensors"))


def test_a_folder_named_like_a_model_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "dir.safetensors"
    folder.mkdir()

    with pytest.raises(ModelPathError, match="not a file"):
        check_model_path(str(folder))


def test_a_path_with_a_control_character_is_refused() -> None:
    with pytest.raises(ModelPathError, match="character"):
        check_model_path("a\x00b.safetensors")


@pytest.mark.parametrize(
    ("blocks", "label"), [(28, "Anima 2B"), (40, "Anima-2.9B"), (52, "Anima-3.8B")]
)
def test_a_checkpoint_is_described_with_generation_and_blocks(
    tmp_path: Path, blocks: int, label: str
) -> None:
    report = inspect_file(write_checkpoint(tmp_path / "m.safetensors", blocks=blocks))

    summary = summarize(report, "checkpoint")

    assert summary.ok
    assert summary.block_count == blocks
    assert summary.block_count_exact
    assert "Checkpoint" in summary.text
    assert label in summary.text
    assert f"{blocks} blocks" in summary.text
    assert "BF16" in summary.text


def test_a_lora_is_described_with_a_lower_bound_of_blocks(tmp_path: Path) -> None:
    report = inspect_file(write_lora(tmp_path / "l.safetensors", blocks=28))

    summary = summarize(report, "lora")

    assert summary.ok
    assert summary.block_count == 28
    assert not summary.block_count_exact
    assert "LoRA" in summary.text
    assert "at least 28 blocks" in summary.text
    assert "kohya" in summary.text


def test_a_stamped_lora_says_it_was_already_remapped(tmp_path: Path) -> None:
    plain = write_lora(tmp_path / "l.safetensors", blocks=28)
    stamped = write_lora(
        tmp_path / "s.safetensors",
        blocks=28,
        metadata={FROM_KEY: "28", TO_KEY: "40"},
    )
    broken = write_lora(tmp_path / "b.safetensors", blocks=28, metadata={TO_KEY: "x"})

    texts = [summarize(inspect_file(path), "lora").text for path in (plain, stamped, broken)]

    assert "remapped" not in texts[0] and "remapped" not in texts[2]
    assert texts[1].endswith(", already remapped to 40 blocks by this app")
    assert inspect_file(stamped).lora.remap_stamp_to == 40  # type: ignore[union-attr]


def test_either_kind_is_accepted_when_the_field_takes_any(tmp_path: Path) -> None:
    ck = summarize(inspect_file(write_checkpoint(tmp_path / "m.safetensors", blocks=28)), "any")
    lo = summarize(inspect_file(write_lora(tmp_path / "l.safetensors", blocks=28)), "any")

    assert ck.ok and lo.ok


def test_a_lora_in_a_checkpoint_field_is_refused_with_advice(tmp_path: Path) -> None:
    report = inspect_file(write_lora(tmp_path / "l.safetensors", blocks=28))

    summary = summarize(report, "checkpoint")

    assert not summary.ok
    assert summary.block_count is None
    assert "LoRA" in summary.text and "checkpoint" in summary.text


def test_a_checkpoint_in_a_lora_field_is_refused_with_advice(tmp_path: Path) -> None:
    report = inspect_file(write_checkpoint(tmp_path / "m.safetensors", blocks=28))

    summary = summarize(report, "lora")

    assert not summary.ok
    assert "checkpoint" in summary.text and "LoRA" in summary.text


def test_a_file_that_is_not_safetensors_gets_plain_words(tmp_path: Path) -> None:
    report = inspect_file(write_raw(tmp_path / "x.safetensors", b"not a model"))

    summary = summarize(report, "any")

    assert not summary.ok
    assert summary.block_count is None
    assert "cannot be read" in summary.text
    assert "damaged" in summary.text


def test_another_model_family_is_said_not_to_be_anima(tmp_path: Path) -> None:
    write_safetensors(tmp_path / "o.safetensors", {"foo.weight": ("F32", (2, 2))})
    report = inspect_file(tmp_path / "o.safetensors")

    summary = summarize(report, "any")

    assert not summary.ok
    assert "Anima" in summary.text


def test_an_unsupported_generation_is_explained(tmp_path: Path) -> None:
    path = write_checkpoint(tmp_path / "m.safetensors", blocks=28)
    report = inspect_file(path)
    from dataclasses import replace

    from anima_merger.core.inspect import FileKind

    fake = replace(report, kind=FileKind.UNSUPPORTED_GENERATION, message="needs a newer app")

    summary = summarize(fake, "any")

    assert not summary.ok
    assert "needs a newer app" in summary.text


@pytest.mark.parametrize("kind", ["TEXT_ENCODER", "LORA_REJECTED", "CHECKPOINT_REJECTED"])
def test_every_other_kind_is_refused_with_words(tmp_path: Path, kind: str) -> None:
    from dataclasses import replace

    from anima_merger.core.inspect import FileKind

    report = inspect_file(write_checkpoint(tmp_path / "m.safetensors", blocks=28))
    fake = replace(report, kind=FileKind[kind], message="because")

    summary = summarize(fake, "any")

    assert not summary.ok and summary.text


@pytest.mark.parametrize("kind", ["CHECKPOINT", "LORA"])
def test_a_usable_kind_without_its_detail_is_not_trusted(tmp_path: Path, kind: str) -> None:
    from dataclasses import replace

    from anima_merger.core.inspect import FileKind

    report = inspect_file(write_checkpoint(tmp_path / "m.safetensors", blocks=28))
    fake = replace(report, kind=FileKind[kind], checkpoint=None, lora=None)

    summary = summarize(fake, "any")

    assert not summary.ok and "cannot be used" in summary.text


def test_a_variant_is_named(tmp_path: Path) -> None:
    from tests.unit.arch_helpers import add_connector, tiny_shapes, write_shapes

    shapes = tiny_shapes(52)
    add_connector(shapes)
    write_shapes(tmp_path / "v.safetensors", shapes)

    summary = summarize(inspect_file(tmp_path / "v.safetensors"), "any")

    assert summary.ok and "semantic-connector" in summary.text


def test_a_generation_the_table_does_not_know_is_shown_by_its_name(tmp_path: Path) -> None:
    from dataclasses import replace

    report = inspect_file(write_checkpoint(tmp_path / "m.safetensors", blocks=28))
    assert report.checkpoint is not None
    fake = replace(report, checkpoint=replace(report.checkpoint, block_count=99, generation="x"))

    summary = summarize(fake, "any")

    assert summary.ok and "x" in summary.text and "99 blocks" in summary.text


def test_a_lora_without_blocks_or_with_ranks_that_differ(tmp_path: Path) -> None:
    from dataclasses import replace

    report = inspect_file(write_lora(tmp_path / "l.safetensors", blocks=28))
    assert report.lora is not None
    fake = replace(report, lora=replace(report.lora, min_blocks=None, rank_min=4, rank_max=16))

    summary = summarize(fake, "any")

    assert summary.ok and summary.block_count is None
    assert "rank 4-16" in summary.text and "at least" not in summary.text

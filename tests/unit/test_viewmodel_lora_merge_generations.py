"""The generation a Merge LoRA ends in and each LoRA was made for, as the core decides them."""

from pathlib import Path

import pytest

from anima_merger.core.arch import GENERATIONS, lora_generation
from anima_merger.core.inspect import inspect_file
from anima_merger.core.io import read_header
from anima_merger.core.lora_merge_prepare import prepare_merge
from anima_merger.core.lora_merge_request import LoraMergeRequest, MergeEntry
from anima_merger.core.remap_stamp import FROM_KEY, TO_KEY
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.lora_merge_generations import (
    deciding_number,
    made_for_list,
    target_blocks,
)
from anima_merger.viewmodel.lora_row_checks import lora_floor
from anima_merger.viewmodel.model_summary import FileFacts, file_facts, summarize
from tests.unit.bake_helpers import make_lora
from tests.unit.lora_helpers import header_from, lora_shapes


def facts(count: int | None, stamp: int | None = None) -> FileFacts:
    return FileFacts(True, count, remap_stamp_to=stamp)


def test_an_explicit_generation_wins_over_the_stamp_and_the_file() -> None:
    rows = (BakeLoraRow("a", source_blocks="52"),)

    assert made_for_list(rows, (28,), (facts(28, 40),)) == [52]


def test_an_explicit_generation_below_the_blocks_of_the_file_is_not_used() -> None:
    rows = (BakeLoraRow("a", source_blocks="28"), BakeLoraRow("b", source_blocks="30"))

    # 28 is below the 40 the file holds; "30" is not a generation at all
    assert made_for_list(rows, (40, 28), (facts(40), facts(28))) == [40, 28]


def test_the_stamp_is_used_when_it_holds_the_blocks_else_the_file() -> None:
    rows = (BakeLoraRow("a"), BakeLoraRow("b"), BakeLoraRow("c"))

    assert made_for_list(rows, (28, 40, 28), (facts(28, 40), facts(40, 28), None)) == [40, 40, 28]


def test_a_row_whose_file_is_not_known_has_no_generation() -> None:
    rows = (BakeLoraRow("a"), BakeLoraRow("b"))

    assert made_for_list(rows, (28, None), (facts(28), None)) == [28, None]
    assert target_blocks(made_for_list(rows, (28, None), (facts(28), None))) is None
    assert target_blocks([]) is None


def test_the_target_is_the_largest_and_the_first_such_lora_decides() -> None:
    assert target_blocks([28, 52, 40, 52]) == 52
    assert deciding_number([28, 52, 40, 52], 52) == 2


def test_the_page_decides_like_the_core(tmp_path: Path) -> None:
    small = make_lora(tmp_path, "small.safetensors", blocks=28)
    middle = make_lora(
        tmp_path, "middle.safetensors", blocks=28, metadata={FROM_KEY: "28", TO_KEY: "40"}
    )
    big = make_lora(tmp_path, "big.safetensors", blocks=40)
    entries = tuple(MergeEntry(read_header(path)) for path in (small, middle, big))
    prepared = prepare_merge(LoraMergeRequest(entries))
    rows = tuple(BakeLoraRow(str(path)) for path in (small, middle, big))
    counts = (28, 28, 40)
    found = (facts(28), facts(28, 40), facts(40))

    ours = made_for_list(rows, counts, found)

    assert ours == [item.made_for for item in prepared.loras]
    assert target_blocks(ours) == prepared.target_blocks == 40
    assert set(ours) <= set(GENERATIONS)


def te_only(folder: Path, name: str = "te.safetensors") -> Path:
    shapes = {k: v for k, v in lora_shapes(28, text_encoder=True).items() if "lora_te_" in k}
    return header_from(folder / name, shapes).path


def page_inputs(path: Path) -> tuple[int | None, FileFacts | None]:
    """What the model field gives the page for a file: its smallest generation and its facts."""
    report = inspect_file(str(path))
    return lora_floor(summarize(report, "lora").block_count, file_facts(report)), file_facts(report)


def stamped(folder: Path, name: str, blocks: int, to: int) -> Path:
    return make_lora(folder, name, blocks=blocks, metadata={FROM_KEY: "28", TO_KEY: str(to)})


@pytest.mark.parametrize(
    ("case", "given"),
    [
        ("plain", ("", "")),
        ("given above the floor", ("40", "")),
        ("stamp below the floor", ("", "")),
        ("stamp that disagrees with the given generation", ("52", "")),
        ("text encoder only", ("", "")),
    ],
)
def test_the_page_decides_like_the_core_in_every_case(
    tmp_path: Path, case: str, given: tuple[str, str]
) -> None:
    if case == "stamp below the floor":  # the file holds 52 blocks, the stamp says 40: ignored
        first = stamped(tmp_path, "a.safetensors", 52, 40)
    elif case == "stamp that disagrees with the given generation":
        first = stamped(tmp_path, "a.safetensors", 28, 40)
    elif case == "text encoder only":
        first = te_only(tmp_path)
    else:
        first = make_lora(tmp_path, "a.safetensors", blocks=28)
    second = make_lora(tmp_path, "b.safetensors", blocks=28, seed=3)
    paths = (first, second)
    rows = tuple(
        BakeLoraRow(str(path), source_blocks=text) for path, text in zip(paths, given, strict=True)
    )
    entries = tuple(
        MergeEntry(read_header(path), source_blocks=int(text) if text else None)
        for path, text in zip(paths, given, strict=True)
    )
    core = prepare_merge(LoraMergeRequest(entries))
    inputs = [page_inputs(path) for path in paths]

    ours = made_for_list(rows, [count for count, _ in inputs], [facts for _, facts in inputs])

    assert ours == [item.made_for for item in core.loras]
    assert target_blocks(ours) == core.target_blocks
    assert None not in ours


def test_a_lora_with_only_text_encoder_modules_counts_as_the_base_generation(
    tmp_path: Path,
) -> None:
    count, found = page_inputs(te_only(tmp_path))

    assert found is not None and found.block_count is None  # the header says no block
    assert count == lora_generation().blocks == 28
    assert lora_floor(None, None) is None
    assert lora_floor(None, FileFacts(False, None)) is None  # a checkpoint is not a LoRA
    assert lora_floor(40, None) == 40

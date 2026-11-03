"""block_map_paths: a map for every 28-block LoRA of a folder, a reason for every other file."""

import math
from pathlib import Path

import pytest

from anima_merger.core.blockmap import BlockMapResult, SkipReason, block_map_paths, lora_block_map
from anima_merger.core.inspect import InspectPathError
from anima_merger.core.jobs import Cancelled
from tests.st_files import write_raw
from tests.synthetic import write_checkpoint, write_lora
from tests.unit.blockmap_helpers import MLP, write_const_lora

RUN = "anima_merger.core.blockmap.run"


def make_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "loras"
    folder.mkdir()
    write_const_lora(folder / "b.safetensors", {MLP: 0.5})
    write_const_lora(folder / "a.safetensors", {"blocks.1.self_attn.q_proj": 0.5})
    return folder


def reasons(result: BlockMapResult) -> dict[str, SkipReason]:
    return {s.path.name: s.reason for s in result.skipped}


def test_maps_come_in_path_order_with_their_values(tmp_path: Path) -> None:
    result = block_map_paths([make_folder(tmp_path)])
    assert [m.path.name for m in result.maps] == ["a.safetensors", "b.safetensors"]
    assert all(math.isclose(sum(c.share for c in m.cells.values()), 1.0) for m in result.maps)
    assert result.skipped == ()


def test_every_other_kind_of_file_is_skipped_with_a_reason(tmp_path: Path) -> None:
    folder = make_folder(tmp_path)
    write_checkpoint(folder / "ckpt.safetensors", blocks=28)
    write_lora(folder / "big.safetensors", blocks=60)
    write_raw(folder / "broken.safetensors", b"not safetensors at all")
    write_const_lora(folder / "nan.safetensors", {MLP: 0.5}, nan_in=MLP)
    result = block_map_paths([folder])
    assert [m.path.name for m in result.maps] == ["a.safetensors", "b.safetensors"]
    assert reasons(result) == {
        "big.safetensors": SkipReason.UNSUPPORTED_GENERATION,
        "broken.safetensors": SkipReason.UNREADABLE,
        "ckpt.safetensors": SkipReason.NOT_A_LORA,
        "nan.safetensors": SkipReason.DAMAGED,
    }
    assert [s.path.name for s in result.skipped] == sorted(reasons(result))
    assert all(s.message for s in result.skipped)
    nan = next(s for s in result.skipped if s.path.name == "nan.safetensors")
    assert "NaN" in nan.message


def test_a_lora_of_another_model_and_a_lora_with_a_stray_key_are_told_apart(
    tmp_path: Path,
) -> None:
    from tests.st_files import write_safetensors

    folder = tmp_path / "f"
    folder.mkdir()
    write_safetensors(
        folder / "other.safetensors",
        {
            "lora_unet_foo.alpha": ("F32", ()),
            "lora_unet_foo.lora_down.weight": ("F32", (2, 3)),
            "lora_unet_foo.lora_up.weight": ("F32", (3, 2)),
        },
    )
    write_safetensors(folder / "plain.safetensors", {"x": ("F32", (2,))})
    assert reasons(block_map_paths([folder])) == {
        "other.safetensors": SkipReason.NOT_ANIMA,
        "plain.safetensors": SkipReason.NOT_ANIMA,
    }


def test_a_damaged_lora_is_rejected_not_fatal(tmp_path: Path) -> None:
    from tests.st_files import write_safetensors

    folder = make_folder(tmp_path)
    key = "lora_unet_blocks_0_self_attn_q_proj"
    write_safetensors(
        folder / "half.safetensors",
        {f"{key}.lora_down.weight": ("F32", (2, 8)), f"{key}.alpha": ("F32", ())},
    )
    result = block_map_paths([folder])
    assert reasons(result) == {"half.safetensors": SkipReason.LORA_REJECTED}
    assert len(result.maps) == 2


def test_callbacks_report_each_file_and_each_map(tmp_path: Path) -> None:
    folder = make_folder(tmp_path)
    write_checkpoint(folder / "ckpt.safetensors", blocks=28)
    seen: list[str] = []
    steps: list[tuple[int, int]] = []
    block_map_paths(
        [folder],
        on_map=lambda m: seen.append(m.path.name),
        progress=lambda d, t: steps.append((d, t)),
    )
    assert seen == ["a.safetensors", "b.safetensors"]
    assert steps == [(1, 3), (2, 3), (3, 3)]


def test_cancel_is_asked_before_each_file(tmp_path: Path) -> None:
    folder = make_folder(tmp_path)
    steps: list[int] = []
    with pytest.raises(Cancelled):
        block_map_paths(
            [folder], progress=lambda d, t: steps.append(d), cancel=lambda: len(steps) == 1
        )
    assert steps == [1]


def test_cancel_inside_a_file_propagates(tmp_path: Path) -> None:
    folder = make_folder(tmp_path)
    calls: list[int] = []

    def cancel() -> bool:
        calls.append(1)
        return len(calls) == 5

    with pytest.raises(Cancelled):
        block_map_paths([folder], cancel=cancel)


def test_input_errors_and_scan_leftovers_match_inspect(tmp_path: Path) -> None:
    with pytest.raises(InspectPathError):
        block_map_paths([tmp_path / "missing"])
    folder = make_folder(tmp_path)
    (folder / "loop").symlink_to(folder, target_is_directory=True)
    write_raw(folder / "old.ckpt", b"x")
    result = block_map_paths([folder])
    assert [p.name for p in result.skipped_links] == ["loop"]
    assert [p.name for p in result.ignored] == ["old.ckpt"]
    assert result.unreadable_folders == ()
    assert len(result.maps) == 2


def test_non_recursive_run_ignores_subfolders(tmp_path: Path) -> None:
    folder = make_folder(tmp_path)
    (folder / "sub").mkdir()
    write_const_lora(folder / "sub" / "c.safetensors", {MLP: 0.5})
    assert len(block_map_paths([folder], recursive=False).maps) == 2
    assert len(block_map_paths([folder]).maps) == 3


# --- limits: a huge rank, and a computation that runs out of memory -------------------------


def test_a_lora_with_a_rank_above_the_limit_is_a_rejected_lora(tmp_path: Path) -> None:
    from tests.unit.lora_helpers import altered

    folder = make_folder(tmp_path)
    header = altered(tmp_path, lambda shapes: None, rank=4097)
    header.path.rename(folder / "huge.safetensors")
    result = block_map_paths([folder])
    assert reasons(result) == {"huge.safetensors": SkipReason.LORA_REJECTED}
    assert "4097" in result.skipped[0].message and "4096" in result.skipped[0].message
    assert len(result.maps) == 2


@pytest.mark.parametrize("error", [MemoryError(), RuntimeError("not enough memory")])
def test_running_out_of_memory_skips_the_file_and_the_run_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    folder = make_folder(tmp_path)
    original = lora_block_map

    def fail_for_b(header: object, parsed: object, **kwargs: object) -> object:
        if parsed.path.name == "b.safetensors":  # type: ignore[attr-defined]
            raise error
        return original(header, parsed, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(f"{RUN}.lora_block_map", fail_for_b)
    result = block_map_paths([folder])
    assert [m.path.name for m in result.maps] == ["a.safetensors"]
    (item,) = result.skipped
    assert item.reason is SkipReason.DAMAGED
    assert "more memory than" in item.message and "damaged" in item.message
    assert "run continued" in item.message and "b.safetensors" in item.message


def test_memory_errors_outside_the_computation_are_not_caught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_args: object, **_kw: object) -> None:
        raise MemoryError

    monkeypatch.setattr(f"{RUN}.identify_lora", boom)
    with pytest.raises(MemoryError):
        block_map_paths([make_folder(tmp_path)])


@pytest.mark.parametrize("blocks", [40, 52])
def test_a_larger_lora_is_skipped_because_the_map_covers_28_blocks_only(
    tmp_path: Path, blocks: int
) -> None:
    folder = make_folder(tmp_path)
    write_lora(folder / "big.safetensors", blocks=blocks)
    result = block_map_paths([folder])
    assert [m.path.name for m in result.maps] == ["a.safetensors", "b.safetensors"]
    (skipped,) = result.skipped
    assert skipped.reason is SkipReason.UNSUPPORTED_GENERATION
    text = " ".join(skipped.message.split())
    assert f"at least {blocks} blocks" in text
    assert "only covers 28-block LoRA for now" in text
    assert "cannot be compared directly" in text
    assert "inspect recognizes them" in text


@pytest.mark.parametrize("blocks", [40, 52])
def test_a_larger_checkpoint_is_still_not_a_lora(tmp_path: Path, blocks: int) -> None:
    folder = make_folder(tmp_path)
    write_checkpoint(folder / "ckpt.safetensors", blocks=blocks)
    result = block_map_paths([folder])
    assert reasons(result) == {"ckpt.safetensors": SkipReason.NOT_A_LORA}


def test_a_lora_beyond_every_generation_keeps_the_inspector_message(tmp_path: Path) -> None:
    folder = make_folder(tmp_path)
    write_lora(folder / "huge.safetensors", blocks=60)
    (skipped,) = block_map_paths([folder]).skipped
    assert skipped.reason is SkipReason.UNSUPPORTED_GENERATION
    assert "block 59" in skipped.message and "Anima-3.8B" in skipped.message
    assert "(0 to 51)" in skipped.message
    assert "probably not an Anima LoRA" in skipped.message
    assert "Wait for the support" not in skipped.message


def test_a_28_block_lora_that_stops_parsing_is_reported_as_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rejected verdict on a file that inspect then reads fine becomes a DAMAGED skip.

    That FileChanged is turned into a verdict is proven in test_lora_identify.py.
    """
    from anima_merger.core.io_tensor import FileChanged
    from anima_merger.core.lora_format import RejectedLora

    def changed(*args: object, **kwargs: object) -> RejectedLora:
        return RejectedLora(FileChanged(tmp_path / "a.safetensors"))

    monkeypatch.setattr(f"{RUN}.identify_lora", changed)
    folder = make_folder(tmp_path)
    result = block_map_paths([folder])
    assert {s.reason for s in result.skipped} == {SkipReason.DAMAGED}
    assert all("changed while it was being read" in s.message for s in result.skipped)


def test_a_text_encoder_only_lora_that_stops_parsing_is_reported_as_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No block modules: the size is unknown, and the message must never say 'None blocks'."""
    from anima_merger.core.blockmap.run import _larger_lora

    skipped = _larger_lora(tmp_path / "te.safetensors", None)
    assert skipped.reason is SkipReason.DAMAGED
    assert "None" not in skipped.message
    assert "changed while it was being read" in skipped.message

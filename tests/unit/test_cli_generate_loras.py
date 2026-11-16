"""The LoRAs of `generate`, one at a time."""

from pathlib import Path

import pytest

from anima_merger.cli_generate_loras import describe_lora, inspect_lora, inspect_loras
from anima_merger.cli_lora_groups import LoraGroup
from anima_merger.core.remap_stamp import ASSUMED_KEY, FROM_KEY, TO_KEY
from tests.unit.generate_helpers import lora


def test_a_lora_of_the_generation_of_the_checkpoint_is_usable(tmp_path: Path) -> None:
    plan = inspect_lora(1, LoraGroup(lora(tmp_path, blocks=40), 0.5), 40)

    assert plan.problem is None
    assert (plan.made_for, plan.strength, plan.is_peft) == (40, 0.5, False)
    assert plan.assumed and not plan.from_stamp


def test_the_default_strength_is_one(tmp_path: Path) -> None:
    assert inspect_lora(1, LoraGroup(lora(tmp_path)), 28).strength == 1.0


def test_the_stamp_decides_the_generation_and_is_not_a_guess(tmp_path: Path) -> None:
    path = lora(tmp_path, metadata={FROM_KEY: "28", TO_KEY: "52"})

    plan = inspect_lora(1, LoraGroup(path), 52)

    assert (plan.made_for, plan.assumed, plan.from_stamp) == (52, False, True)
    assert "from the remap stamp of the file" in describe_lora(plan)


def test_a_stamp_that_says_a_guess_does_not_change_the_current_generation(tmp_path: Path) -> None:
    path = lora(tmp_path, metadata={FROM_KEY: "28", TO_KEY: "40", ASSUMED_KEY: "1"})

    assert inspect_lora(1, LoraGroup(path), 40).problem is None


def test_a_peft_lora_is_recognized(tmp_path: Path) -> None:
    plan = inspect_lora(1, LoraGroup(lora(tmp_path, fmt="peft")), 28)

    assert plan.is_peft
    assert plan.notes[0][0] == "INFO"
    assert "PEFT format, renamed in memory" in describe_lora(plan)


def test_the_text_encoder_part_is_a_note(tmp_path: Path) -> None:
    plan = inspect_lora(1, LoraGroup(lora(tmp_path, text_encoder=True)), 28)

    assert [kind for kind, _ in plan.notes] == ["WARN"]


def test_a_lora_of_fewer_blocks_gets_the_ready_remap_line_with_safe_quoting(
    tmp_path: Path,
) -> None:
    path = lora(tmp_path, "it's a lora.safetensors", blocks=28)

    plan = inspect_lora(3, LoraGroup(path), 52)

    assert plan.problem is not None
    assert plan.problem.startswith(
        "LoRA 3 (it's a lora.safetensors) was made for 28 blocks (a guess"
    )
    assert "but the checkpoint has 52 blocks" in plan.problem
    quoted_in = "'" + str(path).replace("'", "'\"'\"'") + "'"
    assert f"anima-merger remap {quoted_in} --blocks 52 --out " in plan.problem
    assert "-52blocks.safetensors" in plan.problem


def test_a_relative_name_that_starts_with_a_dash_is_written_with_a_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lora(tmp_path, "-style.safetensors", blocks=28)
    monkeypatch.chdir(tmp_path)

    plan = inspect_lora(1, LoraGroup(Path("-style.safetensors")), 40)

    assert plan.problem is not None
    assert (
        "remap ./-style.safetensors --blocks 40 --out ./-style-40blocks.safetensors" in plan.problem
    )


def test_a_name_with_unusual_characters_is_not_shown_ready(tmp_path: Path) -> None:
    path = lora(tmp_path, "odd‮name.safetensors", blocks=28)

    plan = inspect_lora(1, LoraGroup(path), 40)

    assert plan.problem is not None
    assert "anima-merger remap LORA --blocks 40 --out NEW.safetensors" in plan.problem
    assert "unusual characters" in plan.problem
    assert "‮" not in plan.problem


def test_a_lora_with_a_stamp_that_says_it_was_made_for_more_blocks_cannot_go_down(
    tmp_path: Path,
) -> None:
    path = lora(tmp_path, blocks=28, metadata={FROM_KEY: "28", TO_KEY: "40"})

    plan = inspect_lora(1, LoraGroup(path), 28)

    assert plan.problem is not None
    assert "was made for 40 blocks." not in plan.problem  # a stamp is not a guess
    assert "A LoRA cannot be moved to fewer blocks" in plan.problem
    assert "(a guess" not in plan.problem


def test_a_file_that_is_not_a_lora_says_why(tmp_path: Path) -> None:
    other = tmp_path / "other.safetensors"
    from tests.unit.generate_helpers import checkpoint  # noqa: PLC0415

    checkpoint(tmp_path, "other.safetensors")

    plan = inspect_lora(2, LoraGroup(other), 28)

    assert plan.problem is not None and plan.problem.startswith("LoRA 2 (other.safetensors): ")
    assert plan.made_for is None


def test_a_missing_file_says_to_check_the_path(tmp_path: Path) -> None:
    plan = inspect_lora(1, LoraGroup(tmp_path / "gone.safetensors", 2.0), 28)

    assert plan.problem is not None and "was not found" in plan.problem
    assert plan.strength == 2.0


def test_a_lora_with_modules_in_blocks_no_generation_has_is_refused(tmp_path: Path) -> None:
    plan = inspect_lora(1, LoraGroup(lora(tmp_path, blocks=60)), 28)

    assert plan.problem is not None and plan.problem.startswith("LoRA 1 (style.safetensors): ")


def test_every_group_is_numbered_from_one(tmp_path: Path) -> None:
    groups = (
        LoraGroup(lora(tmp_path, "a.safetensors")),
        LoraGroup(lora(tmp_path, "b.safetensors")),
    )

    assert [plan.number for plan in inspect_loras(groups, 28)] == [1, 2]


def test_a_lora_plan_lists_the_main_blocks_the_lora_has_weights_in(tmp_path: Path) -> None:
    assert inspect_lora(1, LoraGroup(lora(tmp_path, blocks=40)), 40).blocks == tuple(range(40))
    assert inspect_lora(1, LoraGroup(tmp_path / "missing.safetensors"), 28).blocks == ()


def test_a_lora_that_has_weights_in_only_some_blocks_lists_those(tmp_path: Path) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file

    full = lora(tmp_path, "full.safetensors")
    with safe_open(str(full), "pt") as handle:
        keep = {
            key: handle.get_tensor(key)
            for key in handle.keys()  # noqa: SIM118
            if any(f"_blocks_{n}_" in key for n in (3, 4, 9))
        }
        metadata = handle.metadata()
    partial = tmp_path / "partial.safetensors"
    save_file(keep, str(partial), metadata=metadata)

    assert inspect_lora(1, LoraGroup(partial), 28).blocks == (3, 4, 9)


def test_a_peft_lora_lists_the_same_blocks_as_the_script_scales(tmp_path: Path) -> None:
    from anima_merger.core.io import read_header
    from anima_merger.preview.lora_block_scale import block_of_key
    from anima_merger.preview.lora_keys import kohya_names

    path = lora(tmp_path, fmt="peft")
    names = kohya_names(read_header(path).tensors)
    seen = {block_of_key(names.get(key, key), 28) for key in read_header(path).tensors}

    plan = inspect_lora(1, LoraGroup(path), 28)

    assert plan.blocks == tuple(range(28)) == tuple(sorted(b for b in seen if b is not None))


def test_a_checkpoint_of_an_unknown_generation_leaves_the_blocks_unknown(tmp_path: Path) -> None:
    plan = inspect_lora(1, LoraGroup(lora(tmp_path)), 30)

    assert plan.blocks == () and plan.problem is not None

"""A LoRA with only text encoder modules is usable on the Bake and Merge LoRA pages, as the
commands take it: it counts as the base generation (the smallest one), as in the core."""

from pathlib import Path

from tests.unit.bake_helpers import make_checkpoint
from tests.unit.lora_helpers import header_from, lora_shapes
from tests.unit.lora_merge_helpers import make_lora

from .bake_helpers import bake_page_of
from .bake_helpers import fill as fill_bake
from .conftest import MakeWindow
from .helpers import wait_until
from .lora_merge_helpers import fill as fill_merge
from .lora_merge_helpers import lora_merge_page_of, rows_of
from .merge_helpers import FakeMerge


def te_only(folder: Path) -> Path:
    folder.mkdir(exist_ok=True)
    shapes = {k: v for k, v in lora_shapes(28, text_encoder=True).items() if "lora_te_" in k}
    return header_from(folder / "te.safetensors", shapes).path


def test_the_merge_lora_page_takes_a_text_encoder_only_lora(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    fake = FakeMerge()
    window = make_window(fake)
    window.show()
    page = lora_merge_page_of(window)
    folder = tmp_path / "m"
    te = te_only(folder)
    other = make_lora(folder, "other.safetensors", blocks=40)

    fill_merge(page, [te, other], tmp_path / "out.safetensors")

    assert page.todo_label.text() == ""
    assert page.fields.lora_list.block_counts() == (28, 40)
    assert page.fields.target_blocks() == 40
    page.start_button.click()
    wait_until(lambda: bool(fake.calls))
    assert fake.calls[0].args[2] == f"--lora={te}"
    assert len(rows_of(page)) == 2


def test_the_merge_lora_page_alone_with_a_text_encoder_only_lora_can_run(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    window = make_window(FakeMerge())
    window.show()
    page = lora_merge_page_of(window)

    fill_merge(page, [te_only(tmp_path / "m")], tmp_path / "out.safetensors")

    assert page.todo_label.text() == "" and page.start_button.isEnabled()
    assert page.fields.target_blocks() == 28


def test_the_bake_page_takes_a_text_encoder_only_lora(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    fake = FakeMerge()
    window = make_window(fake)
    window.show()
    page = bake_page_of(window)
    folder = tmp_path / "m"
    te = te_only(folder)
    checkpoint = make_checkpoint(folder, "base.safetensors")

    fill_bake(page, checkpoint, [te], tmp_path / "out.safetensors")

    assert page.todo_label.text() == ""
    assert page.start_button.isEnabled()
    page.start_button.click()
    wait_until(lambda: bool(fake.calls))
    assert fake.calls[0].args[2] == f"--lora={te}"


def test_the_resize_lora_page_takes_a_text_encoder_only_lora_as_the_core_does(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    from .lora_resize_helpers import fill as fill_resize
    from .lora_resize_helpers import lora_resize_page_of
    from .lora_resize_helpers import settle as settle_resize

    fake = FakeMerge()
    window = make_window(fake)
    window.show()
    window.advanced_check.setChecked(True)
    page = lora_resize_page_of(window)
    te = te_only(tmp_path / "m")

    fill_resize(page, te, tmp_path / "out.safetensors", rank="2")

    assert page.todo_label.text() == "" and page.start_button.isEnabled()
    assert page.fields.lora_count() == 28
    page.start_button.click()
    wait_until(lambda: bool(fake.calls))
    assert fake.calls[0].args[-1] == str(te)

    page.fields.no_te_check.setChecked(True)  # nothing would be left to write
    settle_resize(page)
    assert "only a text encoder part" in page.todo_label.text()
    assert not page.start_button.isEnabled()
    page.fields.rank_edit.setText("")
    page.fields.method_combo.select("sv_fro")
    page.fields.param_edit.setText("0.9")
    settle_resize(page)
    assert "only a text encoder part" in page.todo_label.text()  # the command would crash here
    page.fields.no_te_check.setChecked(False)
    page.fields.format_combo.select("peft")
    settle_resize(page)
    assert "has only a text encoder part" in page.todo_label.text()
    assert "kohya" in page.todo_label.text()

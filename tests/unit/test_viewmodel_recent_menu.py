"""What the Recent menu of a model field lists."""

from pathlib import Path

from anima_merger.runtime.recent_files import RecentFiles
from anima_merger.viewmodel.recent_menu import entry_label, missing_files, sections

FILES = RecentFiles(
    checkpoints=(Path("/m/base.safetensors"),),
    loras=(Path("/l/a.safetensors"), Path("/k/a.safetensors")),
)


def test_a_field_lists_only_the_files_it_can_use() -> None:
    assert [part.paths for part in sections(FILES, "checkpoint")] == [FILES.checkpoints]
    assert [part.paths for part in sections(FILES, "lora")] == [FILES.loras]


def test_a_field_for_both_has_a_title_for_each_kind() -> None:
    parts = sections(FILES, "any")

    assert [(part.title, part.paths) for part in parts] == [
        ("Checkpoints", FILES.checkpoints),
        ("LoRAs", FILES.loras),
    ]


def test_a_kind_without_files_has_no_section() -> None:
    assert sections(RecentFiles(loras=FILES.loras), "any")[0].title == "LoRAs"
    assert sections(RecentFiles(), "any") == ()


def test_the_folder_tells_files_with_the_same_name_apart() -> None:
    first, second = (entry_label(path) for path in FILES.loras)

    assert first == "a.safetensors (in l)" and second == "a.safetensors (in k)"
    assert entry_label(Path("/a.safetensors")) == "a.safetensors (in /)"


def test_a_long_name_is_shortened_and_an_ampersand_is_shown() -> None:
    label = entry_label(Path("/l") / ("x" * 200 + ".safetensors"))

    assert len(label) < 100 and label.endswith("(in l)")
    assert entry_label(Path("/l/a&b.safetensors")).startswith("a&&b")  # a menu eats a single one


def test_the_files_that_are_not_there(tmp_path: Path) -> None:
    here = tmp_path / "a.safetensors"
    here.write_bytes(b"x")

    assert missing_files((here, tmp_path / "gone", tmp_path)) == {tmp_path / "gone", tmp_path}

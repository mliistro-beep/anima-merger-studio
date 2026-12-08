"""Finding on disk a model or LoRA a picture or a recipe names: by SHA-256 (certain), by the
short hash of A1111 (certain), or by its name only (probable)."""

from pathlib import Path

from anima_merger.library.named_files import Found, KnownFile, find_named
from anima_merger.preview.png_settings_model import NamedFile


def make(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def test_a_known_sha256_finds_the_file_even_with_another_name(tmp_path: Path) -> None:
    renamed = make(tmp_path / "lib" / "renamed.safetensors")
    known = (KnownFile(renamed, "a" * 64),)

    found = find_named(NamedFile("style.safetensors", sha256="a" * 64), known, ())

    assert found == Found(renamed, "certo", "a" * 64)


def test_the_short_hash_of_a1111_finds_the_file(tmp_path: Path) -> None:
    lora = make(tmp_path / "lib" / "x.safetensors")
    known = (KnownFile(lora, "0123456789" + "f" * 54),)

    found = find_named(NamedFile("other.safetensors", short_hash="0123456789"), known, ())

    assert found == Found(lora, "certo", "0123456789" + "f" * 54)


def test_the_name_alone_is_probable(tmp_path: Path) -> None:
    lora = make(tmp_path / "lib" / "style.safetensors")

    found = find_named(NamedFile("style.safetensors"), (KnownFile(lora, None),), ())

    assert found == Found(lora, "probabile")


def test_a_file_with_the_name_but_another_hash_is_not_taken(tmp_path: Path) -> None:
    lora = make(tmp_path / "lib" / "style.safetensors")

    found = find_named(
        NamedFile("style.safetensors", sha256="a" * 64), (KnownFile(lora, "b" * 64),), ()
    )

    assert found is None


def test_the_folders_are_looked_in_by_name(tmp_path: Path) -> None:
    model = make(tmp_path / "models" / "base.safetensors")

    found = find_named(NamedFile("base.safetensors"), (), (tmp_path / "gone", model.parent))

    assert found == Found(model, "probabile")


def test_a_known_file_that_is_gone_is_not_found(tmp_path: Path) -> None:
    gone = tmp_path / "lib" / "style.safetensors"

    found = find_named(
        NamedFile("style.safetensors", sha256="a" * 64), (KnownFile(gone, "a" * 64),), ()
    )

    assert found is None


def test_nothing_found_is_none(tmp_path: Path) -> None:
    assert find_named(NamedFile("none.safetensors"), (), (tmp_path,)) is None

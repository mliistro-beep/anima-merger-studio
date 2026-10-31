from pathlib import Path

import pytest

from anima_merger.core.io import SafetensorsHeader, read_header
from tests.real_files import (
    ANIMA_MARKER,
    checkpoint_prefix,
    connector_keys,
    count_blocks,
    is_text_encoder,
    lora_spec,
    safetensors_files,
)
from tests.st_files import write_safetensors
from tests.synthetic import PREFIX_AESTHETIC, PREFIX_BASE, write_checkpoint, write_lora
from tests.unit.arch_helpers import add_connector
from tests.unit.arch_helpers import header_of as arch_header


def test_only_files_ending_in_dot_safetensors_any_case_are_listed(tmp_path: Path) -> None:
    tensors = {"a": ("U8", (1,))}
    (tmp_path / "sub" / "deep").mkdir(parents=True)
    wanted = [
        write_safetensors(tmp_path / "a.safetensors", tensors),
        write_safetensors(tmp_path / "sub" / "deep" / "b.safetensors", tensors),
        write_safetensors(tmp_path / "c.SAFETENSORS", tensors),
    ]
    for name in (
        "a.safetensors.part0",
        "a.safetensors.part7",
        "a.safetensors.joining",
        "a.safetensors.tmp",
        "c.SAFETENSORS.part0",
        "d.txt",
    ):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "dir.safetensors").mkdir()
    assert safetensors_files((tmp_path,)) == sorted(wanted)


def test_overlapping_folders_list_each_file_once(tmp_path: Path) -> None:
    path = write_safetensors(tmp_path / "a.safetensors", {"a": ("U8", (1,))})
    assert safetensors_files((tmp_path, tmp_path, path.parent)) == [path]


def test_a_symlinked_folder_is_not_followed_so_its_files_are_not_listed_twice(
    tmp_path: Path,
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    path = write_safetensors(real / "a.safetensors", {"a": ("U8", (1,))})
    linked = tmp_path / "scan"
    linked.mkdir()
    (linked / "link").symlink_to(real, target_is_directory=True)
    (linked / "own.safetensors").symlink_to(path)  # a symlinked file is a file: it is listed
    found = safetensors_files((real, linked))
    assert found == sorted([path, linked / "own.safetensors"])


def test_no_folder_or_no_file_gives_an_empty_list(tmp_path: Path) -> None:
    assert safetensors_files(()) == []
    assert safetensors_files((tmp_path,)) == []


# --- classification of headers by content ---------------------------------------------------


def header_of(path: Path) -> SafetensorsHeader:
    return read_header(path)


@pytest.mark.parametrize("prefix", [PREFIX_BASE, PREFIX_AESTHETIC])
def test_a_checkpoint_is_recognised_by_the_adapter_marker_under_either_prefix(
    tmp_path: Path, prefix: str
) -> None:
    path = write_checkpoint(tmp_path / "c.safetensors", blocks=3, prefix=prefix, pos_embedder=True)
    header = header_of(path)
    assert checkpoint_prefix(header) == prefix
    assert lora_spec(header) is None
    assert count_blocks(header, prefix) == 3


def test_a_big_or_small_file_is_classified_by_content_not_by_size(tmp_path: Path) -> None:
    path = write_safetensors(tmp_path / "x.safetensors", {ANIMA_MARKER: ("U8", (1,))})
    assert checkpoint_prefix(header_of(path)) is None  # the marker needs a known prefix
    path = write_safetensors(tmp_path / "y.safetensors", {PREFIX_BASE + ANIMA_MARKER: ("U8", (1,))})
    assert checkpoint_prefix(header_of(path)) == PREFIX_BASE


def test_other_models_are_neither_checkpoints_nor_loras(tmp_path: Path) -> None:
    path = write_safetensors(
        tmp_path / "o.safetensors",
        {"model.layers.0.weight": ("F32", (2, 2)), "lora": ("F32", (1,))},
    )
    header = header_of(path)
    assert checkpoint_prefix(header) is None
    assert lora_spec(header) is None


def test_a_checkpoint_is_never_taken_for_a_lora(tmp_path: Path) -> None:
    tensors = {
        PREFIX_BASE + ANIMA_MARKER: ("U8", (1,)),
        "lora_unet_x.lora_down.weight": ("U8", (1, 1)),
    }
    header = header_of(write_safetensors(tmp_path / "m.safetensors", tensors))
    assert checkpoint_prefix(header) == PREFIX_BASE
    assert lora_spec(header) is None


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, ("kohya", "standard", False)),
        ({"modules": "with_adaln"}, ("kohya", "with_adaln", False)),
        ({"text_encoder": True}, ("kohya", "standard", True)),
        ({"fmt": "peft"}, ("peft", "standard", False)),
        ({"fmt": "peft", "modules": "with_adaln"}, ("peft", "with_adaln", False)),
    ],
)
def test_lora_spec_reads_format_modules_text_encoder_blocks_rank_and_dtype(
    tmp_path: Path, kwargs: dict[str, object], expected: tuple[str, str, bool]
) -> None:
    path = write_lora(tmp_path / "l.safetensors", blocks=3, rank=1, dtype="F16", **kwargs)  # type: ignore[arg-type]
    spec = lora_spec(header_of(path))
    assert spec is not None
    assert (spec.fmt, spec.modules, spec.text_encoder) == expected
    assert (spec.blocks, spec.rank, spec.dtype) == (3, 1, "F16")


def test_lora_spec_reports_mixed_dtypes_as_such(tmp_path: Path) -> None:
    path = write_lora(tmp_path / "l.safetensors", blocks=1, alpha_dtype="F32")
    spec = lora_spec(header_of(path))
    assert spec is not None
    assert (spec.dtype, spec.alpha_dtype) == ("BF16", "F32")


def test_count_blocks_counts_distinct_main_blocks_only(tmp_path: Path) -> None:
    path = write_checkpoint(tmp_path / "c.safetensors", blocks=5, pos_embedder=False)
    assert count_blocks(header_of(path), PREFIX_BASE) == 5  # llm_adapter.blocks.* not counted


def test_lora_spec_refuses_weights_of_mixed_dtypes(tmp_path: Path) -> None:
    tensors = {
        "diffusion_model.blocks.0.x.lora_A.weight": ("F16", (1, 2)),
        "diffusion_model.blocks.0.x.lora_B.weight": ("F32", (2, 1)),
    }
    header = header_of(write_safetensors(tmp_path / "m.safetensors", tensors))
    with pytest.raises(ValueError, match="dtypes"):
        lora_spec(header)


# --- the Semantic Connector subtree ---------------------------------------------------------


def test_connector_keys_are_the_keys_under_the_connector_prefix(tmp_path: Path) -> None:
    plain = arch_header(tmp_path / "p.safetensors", blocks=28)
    assert connector_keys(plain, PREFIX_BASE) == ()
    with_connector = arch_header(
        tmp_path / "c.safetensors", lambda shapes: add_connector(shapes), blocks=28
    )
    found = connector_keys(with_connector, PREFIX_BASE)
    assert len(found) == 6
    assert all(key.startswith(PREFIX_BASE + "anima_v2_connector.") for key in found)
    # other prefixes and look-alikes are not part of the subtree
    assert connector_keys(with_connector, PREFIX_AESTHETIC) == ()


# --- the text encoder ------------------------------------------------------------------------


def _text_encoder_tensors(layers: int, width: int) -> dict[str, tuple[str, tuple[int, ...]]]:
    tensors: dict[str, tuple[str, tuple[int, ...]]] = {
        "model.embed_tokens.weight": ("BF16", (4, width))
    }
    for n in range(layers):
        tensors[f"model.layers.{n}.mlp.up_proj.weight"] = ("BF16", (2, width))
    return tensors


@pytest.mark.parametrize(
    ("layers", "width", "expected"),
    [(28, 1024, True), (28, 2048, False), (36, 1024, False), (0, 1024, False)],
)
def test_the_text_encoder_is_recognised_by_layers_and_width(
    tmp_path: Path, layers: int, width: int, expected: bool
) -> None:
    path = write_safetensors(tmp_path / "t.safetensors", _text_encoder_tensors(layers, width))
    assert is_text_encoder(header_of(path)) is expected


def test_a_file_without_the_embedding_or_with_a_flat_one_is_not_the_text_encoder(
    tmp_path: Path,
) -> None:
    tensors = _text_encoder_tensors(28, 1024)
    flat: dict[str, tuple[str, tuple[int, ...]]] = {
        **tensors,
        "model.embed_tokens.weight": ("BF16", (1024,)),
    }
    del tensors["model.embed_tokens.weight"]
    for name, content in (("a", tensors), ("b", flat)):
        path = write_safetensors(tmp_path / f"{name}.safetensors", content)
        assert is_text_encoder(header_of(path)) is False

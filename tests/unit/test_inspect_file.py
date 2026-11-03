"""inspect_file: one report per file, whatever is wrong with it."""

import dataclasses
import os
import re
from pathlib import Path

import pytest

from anima_merger.core.arch import GENERATIONS
from anima_merger.core.inspect import FileKind, FileReport, inspect_file
from anima_merger.core.io_tensor import FileChanged
from tests.st_files import write_raw, write_safetensors
from tests.synthetic import (
    PREFIX_AESTHETIC,
    TINY_DIMS,
    lora_layout,
    write_checkpoint,
    write_lora,
)
from tests.unit import inspect_helpers
from tests.unit.arch_helpers import add_connector, tiny_shapes, write_shapes
from tests.unit.lora_helpers import header_from

NAME = "m.safetensors"


def _failed(report: FileReport, kind: FileKind, group: str, error_type: str) -> None:
    assert report.kind is kind
    assert report.group == group
    assert report.error_type == error_type
    assert report.message
    assert report.checkpoint is None
    assert report.lora is None


# --- checkpoints -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prefix", "expected"), [("net.", "net."), (PREFIX_AESTHETIC, PREFIX_AESTHETIC)]
)
def test_a_28_block_checkpoint_is_recognized_with_either_prefix(
    tmp_path: Path, prefix: str, expected: str
) -> None:
    path = write_checkpoint(tmp_path / NAME, blocks=28, prefix=prefix)
    report = inspect_file(path)
    assert report.kind is FileKind.CHECKPOINT
    assert report.group == "checkpoint-28"
    assert report.path == path
    assert report.size_bytes == path.stat().st_size
    assert report.tensor_count == len(tiny_shapes(28))
    assert report.error_type is None and report.message is None and report.lora is None
    detail = report.checkpoint
    assert detail is not None
    assert (detail.block_count, detail.prefix, detail.variant) == (28, expected, None)
    assert detail.generation == "anima-2b"
    assert detail.dtypes == ("BF16",)


@pytest.mark.parametrize(("blocks", "generation"), [(40, "anima-2.9b"), (52, "anima-3.8b")])
def test_a_40_or_52_block_checkpoint_is_usable_like_a_28_block_one(
    tmp_path: Path, blocks: int, generation: str
) -> None:
    report = inspect_file(write_checkpoint(tmp_path / NAME, blocks=blocks))
    assert report.kind is FileKind.CHECKPOINT
    assert report.group == f"checkpoint-{blocks}"
    assert report.error_type is None and report.message is None and report.lora is None
    detail = report.checkpoint
    assert detail is not None
    assert (detail.block_count, detail.generation, detail.variant) == (blocks, generation, None)
    assert detail.prefix == "net."


def test_the_semantic_connector_variant_is_named(tmp_path: Path) -> None:
    shapes = tiny_shapes(52)
    add_connector(shapes)
    write_shapes(tmp_path / NAME, shapes)
    report = inspect_file(tmp_path / NAME)
    assert report.kind is FileKind.CHECKPOINT
    assert report.group == "checkpoint-52-semantic-connector"
    assert report.checkpoint is not None
    assert report.checkpoint.variant == "semantic-connector"
    assert report.checkpoint.generation == "anima-3.8b"


def test_an_unknown_block_count_is_unsupported_without_a_generation(tmp_path: Path) -> None:
    report = inspect_file(write_checkpoint(tmp_path / NAME, blocks=30, pos_embedder=False))
    assert report.kind is FileKind.UNSUPPORTED_GENERATION
    assert report.group == "unsupported-30"
    assert report.checkpoint is not None
    assert report.checkpoint.generation is None


@pytest.mark.parametrize("problem", ["missing", "shape", "prefix"])
def test_a_broken_checkpoint_is_rejected_with_the_message(tmp_path: Path, problem: str) -> None:
    shapes = tiny_shapes(28)
    if problem == "missing":
        del shapes["net.blocks.3.mlp.layer1.weight"]
    elif problem == "shape":
        shapes["net.blocks.3.mlp.layer1.weight"] = (3, 3)
    else:
        shapes["model.diffusion_model.extra.weight"] = (2,)
    write_shapes(tmp_path / NAME, shapes)
    report = inspect_file(tmp_path / NAME)
    error = {"missing": "IncompleteModel", "shape": "InconsistentShapes", "prefix": "MixedPrefixes"}
    _failed(report, FileKind.CHECKPOINT_REJECTED, "checkpoint-rejected", error[problem])
    assert report.size_bytes is not None and report.tensor_count == len(shapes)


# --- LoRAs -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "group", "adaln", "te"),
    [
        ({}, "kohya", False, False),
        ({"modules": "with_adaln"}, "kohya+adaln", True, False),
        ({"text_encoder": True}, "kohya+te", False, True),
        ({"fmt": "peft"}, "peft", False, False),
        ({"fmt": "peft", "modules": "with_adaln"}, "peft+adaln", True, False),
        ({"modules": "with_adaln", "text_encoder": True}, "kohya+adaln+te", True, True),
    ],
)
def test_loras_are_described_by_format_and_features(
    tmp_path: Path, kwargs: dict[str, object], group: str, adaln: bool, te: bool
) -> None:
    path = write_lora(tmp_path / NAME, blocks=28, **kwargs)  # type: ignore[arg-type]
    report = inspect_file(path)
    assert report.kind is FileKind.LORA
    assert report.group == group
    assert report.checkpoint is None and report.error_type is None
    lora = report.lora
    assert lora is not None
    assert lora.file_format == ("peft" if kwargs.get("fmt") == "peft" else "kohya")
    assert lora.has_adaln is adaln
    assert (lora.text_encoder_modules > 0) is te
    assert lora.dit_modules > 0
    assert (lora.rank_min, lora.rank_max) == (2, 2)
    assert not lora.has_extra_modules


def test_module_counts_come_from_the_file(tmp_path: Path) -> None:
    path = write_lora(tmp_path / NAME, blocks=28, text_encoder=True)
    lora = inspect_file(path).lora
    assert lora is not None
    assert lora.dit_modules == len(lora_layout(28)) // 3
    assert lora.text_encoder_modules == 196


def test_scale_is_alpha_over_rank_and_ranks_may_differ_between_modules(tmp_path: Path) -> None:
    shapes = dict(lora_layout(28))
    key = "lora_unet_blocks_0_self_attn_q_proj"
    d = TINY_DIMS.hidden
    shapes[f"{key}.lora_down.weight"] = (4, d)
    shapes[f"{key}.lora_up.weight"] = (d, 4)
    path = header_from(tmp_path / NAME, shapes).path
    lora = inspect_file(path).lora
    assert lora is not None
    assert (lora.rank_min, lora.rank_max) == (2, 4)
    # alphas are 1, 2, 3... in key order (lora_helpers): the first module has alpha 1, rank 4
    assert lora.scale_min == pytest.approx(0.25)
    assert lora.scale_max > 1.0


def test_modules_outside_the_main_blocks_are_flagged(tmp_path: Path) -> None:
    shapes = dict(lora_layout(28))
    t, r = TINY_DIMS.text, 2
    name = "lora_unet_llm_adapter_blocks_0_self_attn_q_proj"
    shapes[f"{name}.alpha"] = ()
    shapes[f"{name}.lora_down.weight"] = (r, t)
    shapes[f"{name}.lora_up.weight"] = (t, r)
    report = inspect_file(header_from(tmp_path / NAME, shapes).path)
    assert report.kind is FileKind.LORA
    assert report.group == "kohya+extra"
    assert report.lora is not None and report.lora.has_extra_modules


def test_the_metadata_alpha_and_its_disagreement_are_reported(tmp_path: Path) -> None:
    path = write_lora(tmp_path / NAME, blocks=28, alpha=1.0, metadata={"ss_network_alpha": "16"})
    lora = inspect_file(path).lora
    assert lora is not None
    assert lora.metadata_alpha == 16.0
    assert lora.metadata_alpha_disagrees
    assert not lora.metadata_alpha_unreadable
    assert (lora.scale_min, lora.scale_max) == (0.5, 0.5)


def test_an_unreadable_metadata_alpha_is_flagged(tmp_path: Path) -> None:
    path = write_lora(tmp_path / NAME, blocks=28, metadata={"ss_network_alpha": "lots"})
    lora = inspect_file(path).lora
    assert lora is not None
    assert lora.metadata_alpha is None and lora.metadata_alpha_unreadable


@pytest.mark.parametrize(
    "keys",
    [
        ["lora_unet_double_blocks_0_img_attn_qkv", "lora_unet_single_blocks_3_linear1"],
        [
            "lora_unet_input_blocks_4_1_proj_in",
            "lora_te1_text_model_encoder_layers_0_mlp_fc1",
            "lora_te2_text_model_encoder_layers_0_mlp_fc1",
            "lora_te_text_model_encoder_layers_0_mlp_fc1",
        ],
    ],
)
def test_a_lora_of_another_model_is_not_anima(tmp_path: Path, keys: list[str]) -> None:
    tensors = {}
    for name in keys:
        tensors[f"{name}.lora_down.weight"] = ("F16", (2, 4))
        tensors[f"{name}.lora_up.weight"] = ("F16", (4, 2))
    path = write_safetensors(tmp_path / NAME, tensors)
    _failed(inspect_file(path), FileKind.NOT_ANIMA, "not-anima", "LoraKeyMismatch")


def test_a_peft_lora_of_another_model_is_not_anima(tmp_path: Path) -> None:
    path = write_safetensors(
        tmp_path / NAME,
        {
            "diffusion_model.double_blocks.0.attn.lora_A.weight": ("F16", (2, 4)),
            "diffusion_model.double_blocks.0.attn.lora_B.weight": ("F16", (4, 2)),
        },
    )
    assert inspect_file(path).kind is FileKind.NOT_ANIMA


def test_a_lora_with_stray_keys_next_to_anima_modules_is_rejected_not_foreign(
    tmp_path: Path,
) -> None:
    shapes = dict(lora_layout(28))
    shapes["lora_unet_double_blocks_0_x.lora_down.weight"] = (2, 4)
    report = inspect_file(header_from(tmp_path / NAME, shapes).path)
    _failed(report, FileKind.LORA_REJECTED, "lora-rejected", "LoraKeyMismatch")


def test_loha_is_rejected_with_its_message(tmp_path: Path) -> None:
    path = write_safetensors(
        tmp_path / NAME,
        {"lora_unet_blocks_0_mlp_layer1.hada_w1_a": ("F16", (2, 2))},
    )
    report = inspect_file(path)
    _failed(report, FileKind.LORA_REJECTED, "lora-rejected", "UnsupportedLoraType")
    assert report.message is not None and "LoHa" in report.message


@pytest.mark.parametrize(("blocks", "known"), [(40, 40), (52, 52), (45, 52)])
def test_a_lora_of_a_larger_generation_is_a_usable_lora_of_that_generation(
    tmp_path: Path, blocks: int, known: int
) -> None:
    report = inspect_file(write_lora(tmp_path / NAME, blocks=blocks))
    assert report.kind is FileKind.LORA
    assert report.group == f"kohya-{known}"
    assert report.error_type is None and report.message is None
    assert report.checkpoint is None
    detail = report.lora
    assert detail is not None
    assert detail.min_blocks == known
    assert detail.min_generation == GENERATIONS[known].name
    assert detail.dit_modules > 0
    assert report.size_bytes == (tmp_path / NAME).stat().st_size


def test_a_28_block_lora_reports_its_generation_and_keeps_its_group(tmp_path: Path) -> None:
    report = inspect_file(write_lora(tmp_path / NAME, blocks=28))
    assert report.group == "kohya"
    assert report.lora is not None
    assert (report.lora.min_blocks, report.lora.min_generation) == (28, "anima-2b")


def test_a_larger_lora_keeps_its_features_in_the_group(tmp_path: Path) -> None:
    path = write_lora(tmp_path / NAME, blocks=40, modules="with_adaln", text_encoder=True)
    report = inspect_file(path)
    assert report.group == "kohya+adaln+te-40"
    assert report.lora is not None and report.lora.text_encoder_modules > 0


def test_a_larger_lora_with_a_broken_module_is_rejected_against_its_generation(
    tmp_path: Path,
) -> None:
    shapes = dict(lora_layout(40))
    shapes["lora_unet_double_blocks_0_x.lora_down.weight"] = (2, 4)
    report = inspect_file(header_from(tmp_path / NAME, shapes).path)
    _failed(report, FileKind.LORA_REJECTED, "lora-rejected", "LoraKeyMismatch")
    assert report.message is not None and "Anima-2.9B" in report.message


def test_a_lora_beyond_every_known_generation_has_an_unknown_block_count(tmp_path: Path) -> None:
    report = inspect_file(write_lora(tmp_path / NAME, blocks=60))
    assert report.error_type == "LoraBlockOutOfRange"
    assert report.message is not None and "block 59" in report.message
    assert report.kind is FileKind.UNSUPPORTED_GENERATION
    assert report.group == "unsupported-lora-unknown"
    assert report.checkpoint is not None
    assert report.checkpoint.block_count is None and report.checkpoint.generation is None


def test_a_lora_that_only_touches_blocks_28_to_39_is_a_40_block_lora(
    tmp_path: Path,
) -> None:
    """The generation is the one of the highest block; a 40-block LoRA that only touches
    blocks under 28 cannot be told from a 28-block one (documented limit)."""
    shapes = {
        key: shape
        for key, shape in lora_layout(40).items()
        if re.search(r"blocks_(?:2[89]|3\d)_", key)
    }
    assert shapes
    report = inspect_file(header_from(tmp_path / NAME, shapes).path)
    assert report.kind is FileKind.LORA
    assert report.group == "kohya-40"


def test_a_40_block_lora_touching_only_the_first_blocks_looks_like_a_28_block_one(
    tmp_path: Path,
) -> None:
    shapes = {key: shape for key, shape in lora_layout(40).items() if re.search(r"blocks_\d_", key)}
    report = inspect_file(header_from(tmp_path / NAME, shapes).path)
    assert report.kind is FileKind.LORA
    assert report.group == "kohya"


def test_a_flux_lora_with_many_blocks_is_still_not_anima(tmp_path: Path) -> None:
    path = write_safetensors(
        tmp_path / NAME,
        {
            "lora_unet_single_blocks_37_linear1.lora_down.weight": ("F16", (2, 4)),
            "lora_unet_single_blocks_37_linear1.lora_up.weight": ("F16", (4, 2)),
        },
    )
    _failed(inspect_file(path), FileKind.NOT_ANIMA, "not-anima", "LoraKeyMismatch")


@pytest.mark.parametrize(
    ("keys", "kind", "group", "error"),
    [
        (
            ["lora_unet_double_blocks_0_img_attn_qkv.hada_w1_a"],
            FileKind.NOT_ANIMA,
            "not-anima",
            "UnsupportedLoraType",
        ),
        (
            ["lora_unet_blocks_0_self_attn_q_proj.hada_w1_a"],
            FileKind.LORA_REJECTED,
            "lora-rejected",
            "UnsupportedLoraType",
        ),
        (
            ["lora_unet_blocks_0_self_attn_q_proj.lokr_w1", "lora_unet_double_blocks_0_x.lokr_w1"],
            FileKind.LORA_REJECTED,
            "lora-rejected",
            "UnsupportedLoraType",
        ),
        (
            [
                "lora_unet_double_blocks_0_x.lora_down.weight",
                "diffusion_model.double_blocks.0.x.lora_A.weight",
            ],
            FileKind.NOT_ANIMA,
            "not-anima",
            "MixedLoraFormats",
        ),
        (
            [
                "lora_unet_blocks_0_self_attn_q_proj.lora_down.weight",
                "diffusion_model.blocks.0.self_attn.k_proj.lora_A.weight",
            ],
            FileKind.LORA_REJECTED,
            "lora-rejected",
            "MixedLoraFormats",
        ),
    ],
)
def test_other_variants_and_mixed_formats_are_foreign_unless_they_have_anima_modules(
    tmp_path: Path, keys: list[str], kind: FileKind, group: str, error: str
) -> None:
    path = write_safetensors(tmp_path / NAME, {key: ("F16", (2, 2)) for key in keys})
    _failed(inspect_file(path), kind, group, error)


def test_a_damaged_pair_is_rejected(tmp_path: Path) -> None:
    shapes = dict(lora_layout(28))
    del shapes["lora_unet_blocks_2_mlp_layer1.lora_up.weight"]
    report = inspect_file(header_from(tmp_path / NAME, shapes).path)
    _failed(report, FileKind.LORA_REJECTED, "lora-rejected", "IncompleteLoraModule")


def test_a_bad_alpha_tensor_is_rejected(tmp_path: Path) -> None:
    shapes = dict(lora_layout(28))
    shapes["lora_unet_blocks_2_mlp_layer1.alpha"] = (3,)
    report = inspect_file(header_from(tmp_path / NAME, shapes).path)
    _failed(report, FileKind.LORA_REJECTED, "lora-rejected", "InvalidLoraAlpha")


@pytest.mark.parametrize("error", [FileChanged(Path("/x")), PermissionError("denied")])
def test_a_file_that_changes_or_cannot_be_read_while_reading_alphas_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    path = write_lora(tmp_path / NAME, blocks=28)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr("anima_merger.core.lora_format.identify.parse_lora", fail)
    report = inspect_file(path)
    _failed(report, FileKind.LORA_REJECTED, "lora-rejected", type(error).__name__)


# --- text encoder and other models -------------------------------------------------------


def test_the_text_encoder_is_recognized(tmp_path: Path) -> None:
    path = inspect_helpers.write_text_encoder(tmp_path / NAME)
    report = inspect_file(path)
    assert report.kind is FileKind.TEXT_ENCODER
    assert report.group == "text-encoder-qwen3-0.6b"
    assert report.tensor_count == 310
    assert report.error_type is None and report.message is None


def test_a_text_encoder_with_the_wrong_shapes_is_not_anima(tmp_path: Path) -> None:
    shapes = inspect_helpers.te_shapes()
    shapes["model.layers.1.mlp.up_proj.weight"] = (19, 14)
    path = inspect_helpers.write_text_encoder(tmp_path / NAME, shapes)
    _failed(inspect_file(path), FileKind.NOT_ANIMA, "not-anima", "NotAnimaModel")


def test_another_model_is_not_anima(tmp_path: Path) -> None:
    path = write_safetensors(tmp_path / NAME, {"model.embed.weight": ("F16", (2, 2))})
    _failed(inspect_file(path), FileKind.NOT_ANIMA, "not-anima", "NotAnimaModel")


def test_a_file_without_tensors_is_not_anima(tmp_path: Path) -> None:
    path = write_safetensors(tmp_path / NAME, {})
    assert inspect_file(path).kind is FileKind.NOT_ANIMA


# --- unreadable files --------------------------------------------------------------------


def test_garbage_is_unreadable(tmp_path: Path) -> None:
    path = write_raw(tmp_path / NAME, b"this is not a model file at all")
    report = inspect_file(path)
    _failed(report, FileKind.UNREADABLE, "unreadable", "SafetensorsHeaderError")
    assert report.size_bytes == 31
    assert report.tensor_count is None


def test_a_missing_file_is_unreadable_without_a_size(tmp_path: Path) -> None:
    report = inspect_file(tmp_path / "nope.safetensors")
    _failed(report, FileKind.UNREADABLE, "unreadable", "FileNotFoundError")
    assert report.size_bytes is None


def test_a_directory_is_unreadable(tmp_path: Path) -> None:
    _failed(inspect_file(tmp_path), FileKind.UNREADABLE, "unreadable", "SafetensorsHeaderError")


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read any file")
def test_a_file_without_read_permission_is_unreadable(tmp_path: Path) -> None:
    path = write_checkpoint(tmp_path / NAME, blocks=28)
    path.chmod(0)
    try:
        report = inspect_file(path)
    finally:
        path.chmod(0o600)
    _failed(report, FileKind.UNREADABLE, "unreadable", "PermissionError")
    assert report.size_bytes == path.stat().st_size


# --- the report itself -------------------------------------------------------------------


def test_the_path_is_made_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_checkpoint(tmp_path / NAME, blocks=28)
    monkeypatch.chdir(tmp_path)
    assert inspect_file(NAME).path == tmp_path / NAME


def test_reports_are_frozen(tmp_path: Path) -> None:
    report = inspect_file(write_lora(tmp_path / NAME, blocks=28))
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.group = "x"  # type: ignore[misc]
    assert report.lora is not None
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.lora.rank_max = 9  # type: ignore[misc]


def test_a_lora_past_block_51_says_the_largest_known_generation_from_the_table(
    tmp_path: Path,
) -> None:
    report = inspect_file(write_lora(tmp_path / NAME, blocks=60))
    top = max(GENERATIONS.values(), key=lambda g: g.blocks)
    assert report.message is not None
    text = " ".join(report.message.split())
    assert "modules in block 59" in text
    assert f"largest known Anima generation is {top.label} with {top.blocks} blocks" in text
    assert f"(0 to {top.blocks - 1})" in text
    assert "probably not an Anima LoRA" in text
    assert "generation this app does not know" in text
    assert "Use a LoRA made for a known generation" in text
    assert "Wait for the support" not in text and "will come" not in text
    assert "cannot use it yet" not in text


def test_a_lora_with_only_text_encoder_modules_does_not_say_a_generation(
    tmp_path: Path,
) -> None:
    shapes = {k: v for k, v in lora_layout(28, text_encoder=True).items() if "lora_te_" in k}
    assert shapes
    report = inspect_file(header_from(tmp_path / NAME, shapes).path)
    assert report.kind is FileKind.LORA
    assert report.lora is not None and report.lora.dit_modules == 0
    assert report.lora.min_blocks is None and report.lora.min_generation is None
    assert report.group == "kohya+te"


def test_a_lora_in_a_known_generation_this_version_cannot_use_keeps_the_parser_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.core.arch import GenerationSpec
    from anima_merger.core.lora_format import identify

    unusable = GenerationSpec("anima-x", 64, "Anima-X", False)
    monkeypatch.setattr(identify, "generation_containing_block", lambda index: unusable)
    report = inspect_file(write_lora(tmp_path / NAME, blocks=60))
    assert report.group == "unsupported-lora-64"
    assert report.checkpoint is not None and report.checkpoint.block_count == 64
    assert report.message is not None and "block 59" in report.message
    assert "largest known" not in report.message

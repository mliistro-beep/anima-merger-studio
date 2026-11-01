"""detect_anima refuses what is not a valid 28-block Anima checkpoint, with a useful message."""

from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from anima_merger.core.arch import (
    GENERATIONS,
    ArchitectureError,
    GenerationSpec,
    IncompleteModel,
    InconsistentShapes,
    LoraNotCheckpoint,
    MixedPrefixes,
    NotAnimaModel,
    UnsupportedGeneration,
    detect_anima,
)
from anima_merger.core.io import read_header
from tests.synthetic import PREFIX_AESTHETIC, write_lora
from tests.unit.arch_helpers import NOT_YET, Shapes, header_of, tiny_shapes, write_shapes

P = "net."
Alter = Callable[[Shapes], None]


def fail(
    path: Path,
    error: type[ArchitectureError],
    alter: Alter | None = None,
    *,
    generations: Mapping[int, GenerationSpec] = GENERATIONS,
    **kw: object,
) -> str:
    """Run detect_anima on a tiny file, expect `error`, check the common parts of the message."""
    header = header_of(path, alter, **kw)  # type: ignore[arg-type]
    with pytest.raises(error) as caught:
        detect_anima(header, generations=generations)
    message = str(caught.value)
    assert isinstance(caught.value, ArchitectureError)
    assert isinstance(caught.value, ValueError)
    assert message.startswith(repr(str(path)) + ": ")
    assert len(message) < 700
    return message


def test_error_classes_share_one_base() -> None:
    for cls in (
        NotAnimaModel,
        LoraNotCheckpoint,
        MixedPrefixes,
        IncompleteModel,
        InconsistentShapes,
        UnsupportedGeneration,
    ):
        assert issubclass(cls, ArchitectureError)
    assert issubclass(ArchitectureError, ValueError)


# --- not Anima -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "keys",
    [
        ["double_blocks.0.img_attn.qkv.weight", "single_blocks.0.linear1.weight"],
        ["model.diffusion_model.input_blocks.0.0.weight", "model.diffusion_model.out.2.bias"],
        [],
    ],
    ids=["flux", "sdxl", "empty"],
)
def test_file_without_the_marker_is_not_anima(tmp_path: Path, keys: list[str]) -> None:
    header = write_shapes(tmp_path / "x.safetensors", {k: (2, 2) for k in keys})
    with pytest.raises(NotAnimaModel) as caught:
        detect_anima(header)
    message = str(caught.value)
    assert repr(str(tmp_path / "x.safetensors")) in message
    assert "not an Anima checkpoint" in message
    assert "llm_adapter" in message
    assert "Choose an Anima checkpoint" in message


def test_cosmos_like_file_without_llm_adapter_is_not_anima(tmp_path: Path) -> None:
    def drop_adapter(shapes: Shapes) -> None:
        for key in [k for k in shapes if "llm_adapter" in k]:
            del shapes[key]

    message = fail(tmp_path / "c.safetensors", NotAnimaModel, drop_adapter)
    assert "Choose an Anima checkpoint" in message


# --- LoRA --------------------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
def test_lora_is_reported_as_lora(tmp_path: Path, fmt: str) -> None:
    path = write_lora(tmp_path / "l.safetensors", blocks=4, fmt=fmt)  # type: ignore[arg-type]
    with pytest.raises(LoraNotCheckpoint) as caught:
        detect_anima(read_header(path))
    message = str(caught.value)
    assert repr(str(path)) in message
    assert "LoRA, not a checkpoint" in message
    assert "LoRA pages" in message


def test_lora_with_only_alpha_or_text_encoder_keys(tmp_path: Path) -> None:
    for name, key in (("a", "something.alpha"), ("t", "lora_te_x.weight")):
        header = write_shapes(tmp_path / f"{name}.safetensors", {key: (2, 2)})
        with pytest.raises(LoraNotCheckpoint):
            detect_anima(header)


# --- prefixes ----------------------------------------------------------------------------------


def test_mixed_prefixes(tmp_path: Path) -> None:
    def mix(shapes: Shapes) -> None:
        shapes[PREFIX_AESTHETIC + "final_layer.linear.weight"] = shapes.pop(
            P + "final_layer.linear.weight"
        )

    message = fail(tmp_path / "m.safetensors", MixedPrefixes, mix)
    assert "more than one prefix" in message
    assert "model.diffusion_model.final_layer.linear.weight" in message
    assert "1 key does not start with" in message
    assert "Re-download" in message


def test_both_markers_is_mixed_prefixes(tmp_path: Path) -> None:
    def both(shapes: Shapes) -> None:
        shapes.update(tiny_shapes(28, prefix=PREFIX_AESTHETIC))

    message = fail(tmp_path / "m.safetensors", MixedPrefixes, both)
    assert "685 keys do not start with" in message


def test_key_without_prefix_is_mixed(tmp_path: Path) -> None:
    def stray(shapes: Shapes) -> None:
        shapes["loose"] = (1,)

    message = fail(tmp_path / "m.safetensors", MixedPrefixes, stray)
    assert "'loose'" in message


def test_half_the_blocks_on_the_other_prefix_is_mixed_not_a_block_count(tmp_path: Path) -> None:
    def move_odd_blocks(shapes: Shapes) -> None:
        for n in range(1, 28, 2):
            for key in [k for k in shapes if k.startswith(f"{P}blocks.{n}.")]:
                shapes[PREFIX_AESTHETIC + key[len(P) :]] = shapes.pop(key)

    message = fail(tmp_path / "m.safetensors", MixedPrefixes, move_odd_blocks)
    assert "more than one prefix" in message
    assert "unknown" not in message
    assert "no known Anima generation" not in message


def test_other_prefix_stray_keys_in_a_later_generation_are_mixed(tmp_path: Path) -> None:
    def stray(shapes: Shapes) -> None:
        shapes[PREFIX_AESTHETIC + "connector.proj.weight"] = (2, 2)

    message = fail(tmp_path / "m.safetensors", MixedPrefixes, stray, blocks=52)
    assert "model.diffusion_model.connector.proj.weight" in message


# --- generations -------------------------------------------------------------------------------


@pytest.mark.parametrize(("blocks", "label"), [(40, "Anima-2.9B"), (52, "Anima-3.8B")])
def test_later_generations_are_recognized_but_unsupported(
    tmp_path: Path, blocks: int, label: str
) -> None:
    path = tmp_path / "g.safetensors"
    message = fail(path, UnsupportedGeneration, blocks=blocks, generations=NOT_YET)
    assert f"{blocks} blocks ({label}) is recognized but not supported yet" in message
    assert "28 blocks" in message


def test_unsupported_error_carries_the_data(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedGeneration) as caught:
        detect_anima(header_of(tmp_path / "g.safetensors", blocks=52), generations=NOT_YET)
    assert caught.value.block_count == 52
    assert caught.value.generation == "anima-3.8b"


def test_unsupported_wins_over_missing_or_extra_keys(tmp_path: Path) -> None:
    def connector(shapes: Shapes) -> None:
        shapes[P + "semantic_attentions.0.q.weight"] = (2, 2)
        shapes[P + "connector.proj.weight"] = (2, 2)
        del shapes[P + "blocks.3.mlp.layer1.weight"]

    message = fail(
        tmp_path / "g.safetensors",
        UnsupportedGeneration,
        connector,
        blocks=52,
        generations=NOT_YET,
    )
    assert "52 blocks" in message


@pytest.mark.parametrize(("blocks", "pos"), [(5, False), (5, True), (41, True), (1, False)])
def test_unknown_block_counts(tmp_path: Path, blocks: int, pos: bool) -> None:
    with pytest.raises(UnsupportedGeneration) as caught:
        detect_anima(header_of(tmp_path / "g.safetensors", blocks=blocks, pos=pos))
    message = str(caught.value)
    assert f"{blocks} blocks" in message
    assert "no known Anima generation" in message
    assert "28, 40, 52" in message
    assert "re-download" in message.lower()
    assert caught.value.block_count == blocks
    assert caught.value.generation is None


def test_missing_last_block_is_an_unknown_count(tmp_path: Path) -> None:
    def cut(shapes: Shapes) -> None:
        for key in [k for k in shapes if k.startswith(P + "blocks.27.")]:
            del shapes[key]

    message = fail(tmp_path / "g.safetensors", UnsupportedGeneration, cut)
    assert "27 blocks" in message


# --- key set -----------------------------------------------------------------------------------


def test_missing_key(tmp_path: Path) -> None:
    def drop(shapes: Shapes) -> None:
        del shapes[P + "blocks.4.mlp.layer1.weight"]

    message = fail(tmp_path / "k.safetensors", IncompleteModel, drop)
    assert "1 tensor missing" in message
    assert "'net.blocks.4.mlp.layer1.weight'" in message
    assert "unexpected" not in message
    assert "Re-download the file: it looks incomplete" in message


def test_extra_key(tmp_path: Path) -> None:
    def add(shapes: Shapes) -> None:
        shapes[P + "blocks.4.mlp.extra.weight"] = (2,)

    message = fail(tmp_path / "k.safetensors", IncompleteModel, add)
    assert "1 unexpected tensor" in message
    assert "'net.blocks.4.mlp.extra.weight'" in message
    assert "missing" not in message


def test_many_problems_are_counted_and_only_a_few_named(tmp_path: Path) -> None:
    def damage(shapes: Shapes) -> None:
        for n in range(10):
            del shapes[f"{P}blocks.{n}.mlp.layer2.weight"]
        shapes[P + "z" * 500] = (1,)

    message = fail(tmp_path / "k.safetensors", IncompleteModel, damage)
    assert "10 tensors missing" in message
    assert message.count("blocks.") <= 4
    assert "1 unexpected" in message
    assert "z" * 100 not in message


def test_removed_block_in_the_middle(tmp_path: Path) -> None:
    def cut(shapes: Shapes) -> None:
        for key in [k for k in shapes if k.startswith(P + "blocks.13.")]:
            del shapes[key]

    message = fail(tmp_path / "k.safetensors", IncompleteModel, cut)
    assert "block 13 is missing" in message
    assert "0 to 27" in message


def test_several_missing_blocks_are_listed_briefly(tmp_path: Path) -> None:
    def cut(shapes: Shapes) -> None:
        for n in (2, 3, 4, 5, 6):
            for key in [k for k in shapes if k.startswith(f"{P}blocks.{n}.")]:
                del shapes[key]

    message = fail(tmp_path / "k.safetensors", IncompleteModel, cut)
    assert "5 blocks are missing" in message
    assert "2, 3, 4" in message
    assert "5, 6" not in message


def test_file_with_the_marker_but_no_blocks(tmp_path: Path) -> None:
    header = write_shapes(
        tmp_path / "k.safetensors", {P + "llm_adapter.blocks.0.cross_attn.q_proj.weight": (2, 2)}
    )
    with pytest.raises(IncompleteModel) as caught:
        detect_anima(header)
    assert "no transformer blocks" in str(caught.value)
    assert "Re-download" in str(caught.value)


def test_non_numeric_block_name_is_an_unexpected_key(tmp_path: Path) -> None:
    def odd(shapes: Shapes) -> None:
        shapes[P + "blocks.final.weight"] = (2,)

    message = fail(tmp_path / "k.safetensors", IncompleteModel, odd)
    assert "'net.blocks.final.weight'" in message


# --- shapes ------------------------------------------------------------------------------------


def test_one_block_with_a_different_shape(tmp_path: Path) -> None:
    def odd(shapes: Shapes) -> None:
        shapes[P + "blocks.9.mlp.layer2.weight"] = (8, 31)

    message = fail(tmp_path / "s.safetensors", InconsistentShapes, odd)
    assert "'net.blocks.9.mlp.layer2.weight' has shape (8, 31) but (8, 32) was expected" in message
    assert "Re-download" in message
    assert "more tensor" not in message


def test_block_zero_different_from_the_others(tmp_path: Path) -> None:
    def odd(shapes: Shapes) -> None:
        shapes[P + "blocks.0.adaln_modulation_self_attn.1.weight"] = (4, 8)

    message = fail(tmp_path / "s.safetensors", InconsistentShapes, odd)
    assert "more tensor(s) differ" in message


def per_block(change: Callable[[int], dict[str, tuple[int, ...]]]) -> Alter:
    def alter(shapes: Shapes) -> None:
        for n in range(28):
            shapes.update({f"{P}blocks.{n}.{k}": v for k, v in change(n).items()})

    return alter


@pytest.mark.parametrize(
    "alter",
    [
        # cross-attention k/v input must be the text dimension (5), not the hidden one
        per_block(
            lambda n: {"cross_attn.k_proj.weight": (8, 8), "cross_attn.v_proj.weight": (8, 8)}
        ),
        # adaLN .2 output must be 3 x hidden
        per_block(lambda n: {"adaln_modulation_mlp.2.weight": (16, 3)}),
        # the MLP must be 4 x hidden
        per_block(lambda n: {"mlp.layer1.weight": (24, 8), "mlp.layer2.weight": (8, 24)}),
        # final adaLN .2 output must be 2 x hidden
        lambda s: s.update({P + "final_layer.adaln_modulation.2.weight": (24, 3)}),
        # the llm_adapter text dimension must agree with the cross-attention
        lambda s: s.update({P + "llm_adapter.out_proj.weight": (6, 6)}),
    ],
    ids=["cross_kv", "adaln", "mlp", "final_adaln", "text_dim"],
)
def test_broken_relations(tmp_path: Path, alter: Alter) -> None:
    message = fail(tmp_path / "s.safetensors", InconsistentShapes, alter)
    assert "was expected" in message
    assert "not supported" in message


def test_wrong_rank_is_reported(tmp_path: Path) -> None:
    def flat(shapes: Shapes) -> None:
        shapes[P + "x_embedder.proj.1.weight"] = (8,)

    message = fail(tmp_path / "s.safetensors", InconsistentShapes, flat)
    assert "'net.x_embedder.proj.1.weight' has shape (8,) but 2 dimensions were expected" in message


def test_all_zero_shapes_are_refused(tmp_path: Path) -> None:
    def zeros(shapes: Shapes) -> None:
        for key, shape in list(shapes.items()):
            shapes[key] = (0,) * len(shape)

    message = fail(tmp_path / "z.safetensors", InconsistentShapes, zeros)
    assert "size 0" in message
    assert "at least 1" in message
    assert "head dimension" in message
    assert "Re-download" in message


def test_a_single_zero_size_is_refused_and_named(tmp_path: Path) -> None:
    def no_vocabulary(shapes: Shapes) -> None:
        text_width = shapes[P + "llm_adapter.embed.weight"][1]
        shapes[P + "llm_adapter.embed.weight"] = (0, text_width)

    message = fail(tmp_path / "z.safetensors", InconsistentShapes, no_vocabulary)
    assert "'net.llm_adapter.embed.weight'" in message
    assert "vocabulary" in message
    assert "size 0" in message


# --- the culprit of many differences -------------------------------------------------------------


def test_a_wrong_defining_tensor_is_named_as_the_source_of_the_sizes(tmp_path: Path) -> None:
    def wrong_embedder(shapes: Shapes) -> None:
        shapes[P + "x_embedder.proj.1.weight"] = (9, 3)  # hidden width 9 instead of 8

    message = fail(tmp_path / "s.safetensors", InconsistentShapes, wrong_embedder)
    assert "more tensor(s) differ" in message
    assert "sizes were taken from 'net.x_embedder.proj.1.weight'" in message
    assert "hidden width" in message
    assert "check it first" in message


def test_a_single_difference_does_not_point_at_a_source(tmp_path: Path) -> None:
    def odd(shapes: Shapes) -> None:
        shapes[P + "blocks.9.mlp.layer2.weight"] = (8, 31)

    message = fail(tmp_path / "s.safetensors", InconsistentShapes, odd)
    assert "sizes were taken" not in message

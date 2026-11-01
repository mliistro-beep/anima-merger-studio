"""The table of generations and the profile built from it: new generations are only data."""

from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.core.arch import (
    GENERATIONS,
    PEFT_DIT_PREFIX,
    ArchProfile,
    IncompleteModel,
    InconsistentShapes,
    TensorSpec,
    UnsupportedGeneration,
    build_profile,
    detect_anima,
)
from anima_merger.core.arch.layout import SIZE_NAMES
from tests.unit.arch_helpers import NOT_YET, header_of

POS = ("seq", "dim_spatial_range", "dim_temporal_range")


def test_table_of_generations() -> None:
    assert list(GENERATIONS) == [28, 40, 52]
    assert [g.name for g in GENERATIONS.values()] == ["anima-2b", "anima-2.9b", "anima-3.8b"]
    assert [g.supported for g in GENERATIONS.values()] == [True, True, True]
    assert [g.blocks for g in GENERATIONS.values()] == [28, 40, 52]
    assert [len(g.extra_tensors) for g in GENERATIONS.values()] == [0, 3, 3]
    with pytest.raises(TypeError):
        GENERATIONS[5] = GENERATIONS[28]  # type: ignore[index]


def test_profile_of_28_blocks() -> None:
    profile = build_profile(GENERATIONS[28])
    assert isinstance(profile, ArchProfile)
    assert profile.name == "anima-2b"
    assert profile.block_count == 28
    assert len(profile.tensors) == 685
    assert profile.tensors["blocks.27.mlp.layer2.weight"].block == 27
    assert build_profile(GENERATIONS[28]) is profile


def test_profile_and_model_have_identity_semantics_and_are_hashable(tmp_path: Path) -> None:
    profile = build_profile(GENERATIONS[28])
    assert hash(profile) == hash(profile)
    assert {profile: 1}[build_profile(GENERATIONS[28])] == 1
    equal_spec = replace(GENERATIONS[28])  # equal by value, a different object
    assert equal_spec is not GENERATIONS[28]
    assert build_profile(equal_spec) is profile
    first = detect_anima(header_of(tmp_path / "a.safetensors"))
    second = detect_anima(header_of(tmp_path / "a.safetensors"))
    assert first.profile is second.profile
    assert hash(first) == hash(first)
    assert first != second  # identity: two results are two objects, never compared by value
    assert len({first, second}) == 2


def test_a_generation_with_extra_tensors_is_only_data(tmp_path: Path) -> None:
    model = detect_anima(header_of(tmp_path / "c.safetensors", blocks=40))
    assert model.block_count == 40
    assert model.generation == "anima-2.9b"
    assert len(model.keys) == 40 * 20 + 7 + 118 + 3
    assert model.profile.preserved_groups == ("llm_adapter", "pos_embedder")
    order = model.profile.block_order
    assert len(order) == 3 + 40 + 1
    assert "pos_embedder" not in order
    for name in POS:
        info = model.keys["net.pos_embedder." + name]
        assert (info.group, info.block, info.component, info.kind) == (
            "pos_embedder",
            None,
            None,
            "buffer",
        )
    assert "net.pos_embedder.seq" in model.preserved_keys
    assert len(model.preserved_keys) == 118 + 3


def test_extra_tensors_are_required_and_checked(tmp_path: Path) -> None:
    def drop(shapes: dict[str, tuple[int, ...]]) -> None:
        del shapes["net.pos_embedder.seq"]

    with pytest.raises(IncompleteModel, match="pos_embedder.seq"):
        detect_anima(header_of(tmp_path / "a.safetensors", drop, blocks=40))

    def flat(shapes: dict[str, tuple[int, ...]]) -> None:
        shapes["net.pos_embedder.seq"] = (3, 3)

    with pytest.raises(InconsistentShapes, match="pos_embedder.seq"):
        detect_anima(header_of(tmp_path / "b.safetensors", flat, blocks=40))


def test_a_table_with_an_unsupported_row_still_refuses_it(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedGeneration):
        detect_anima(header_of(tmp_path / "c.safetensors", blocks=40), generations=NOT_YET)


def test_the_default_table_supports_every_generation() -> None:
    assert all(spec.supported for spec in GENERATIONS.values())


def test_the_lora_target_tables_are_required() -> None:
    profile = build_profile(GENERATIONS[28])
    with pytest.raises(TypeError):
        ArchProfile(  # type: ignore[call-arg]
            generation=profile.generation,
            tensors=profile.tensors,
            block_order=profile.block_order,
            preserved_groups=profile.preserved_groups,
        )


def test_the_peft_dit_prefix_is_one_constant_of_the_architecture() -> None:
    assert PEFT_DIT_PREFIX == "diffusion_model."


def test_a_tensor_spec_gives_its_shape_from_the_sizes() -> None:
    spec = TensorSpec("x.weight", ((3, "C"), (1, "T")), "g", "linear")
    assert spec.expected_shape({"C": 4, "T": 5}) == (12, 5)


def test_size_names_are_read_only() -> None:
    assert SIZE_NAMES["C"] == "hidden width"
    with pytest.raises(TypeError):
        SIZE_NAMES["C"] = "x"  # type: ignore[index]

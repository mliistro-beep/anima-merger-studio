"""The Semantic Connector variant of the 52-block generation (Anima-3.8B v1.1).

The connector subtree is recognized by its prefix and kept opaque: nothing in it is listed in
the profile, merged or remapped, but it is never dropped.
"""

from pathlib import Path

import pytest

from anima_merger.core.arch import (
    GENERATIONS,
    IncompleteModel,
    InconsistentShapes,
    UnsupportedGeneration,
    build_profile,
    detect_anima,
    find_variant,
)
from tests.synthetic import PREFIX_AESTHETIC
from tests.unit.arch_helpers import CONNECTOR_KEYS, NOT_YET, Shapes, add_connector, header_of

P = "net."
SUPPORTED = GENERATIONS


def with_connector(shapes: Shapes) -> None:
    add_connector(shapes, P)


def test_the_table_knows_the_variant_only_for_52_blocks() -> None:
    assert GENERATIONS[28].variants == ()
    assert GENERATIONS[40].variants == ()
    (variant,) = GENERATIONS[52].variants
    assert variant.name == "semantic-connector"
    assert variant.label == "Semantic Connector (Anima-3.8B v1.1)"
    assert "Qwen3.5 4B" in variant.requirements
    (group,) = variant.opaque_groups
    assert (group.name, group.key_prefix) == ("anima_v2_connector", "anima_v2_connector.")


def test_a_52_block_file_without_the_connector_has_no_variant(tmp_path: Path) -> None:
    model = detect_anima(
        header_of(tmp_path / "a.safetensors", blocks=52, pos=True), generations=SUPPORTED
    )
    assert model.variant is None
    assert model.profile.opaque_groups == ()
    assert model.profile.preserved_groups == ("llm_adapter", "pos_embedder")


def test_v1_1_is_detected_with_the_default_table(tmp_path: Path) -> None:
    header = header_of(tmp_path / "v.safetensors", with_connector, blocks=52, pos=True)
    model = detect_anima(header)
    assert model.generation == "anima-3.8b"
    assert model.variant is not None and model.variant.name == "semantic-connector"


def test_v1_1_in_a_table_that_does_not_support_it_has_a_specific_message(tmp_path: Path) -> None:
    header = header_of(tmp_path / "v.safetensors", with_connector, blocks=52, pos=True)
    with pytest.raises(UnsupportedGeneration) as caught:
        detect_anima(header, generations=NOT_YET)
    message = str(caught.value)
    assert (
        "this is an Anima file with the Semantic Connector (Anima-3.8B v1.1), 52 blocks: "
        "it is recognized but not supported yet, and it also needs"
    ) in message
    assert "Qwen3.5 4B text encoder" in message
    assert "dedicated" in message
    assert "not supported yet" in message
    assert "28 blocks" in message
    assert caught.value.block_count == 52
    assert caught.value.generation == "anima-3.8b"
    assert caught.value.variant == "semantic-connector"


def test_plain_unsupported_error_has_no_variant(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedGeneration) as caught:
        detect_anima(
            header_of(tmp_path / "v.safetensors", blocks=52, pos=True), generations=NOT_YET
        )
    assert caught.value.variant is None
    assert "Semantic Connector" not in str(caught.value)


def test_v1_1_validates_fully_when_the_generation_is_supported(tmp_path: Path) -> None:
    header = header_of(tmp_path / "v.safetensors", with_connector, blocks=52, pos=True)
    model = detect_anima(header, generations=SUPPORTED)
    assert model.generation == "anima-3.8b"
    assert model.variant is not None
    assert model.variant.name == "semantic-connector"
    assert len(model.keys) == 52 * 20 + 7 + 118 + 3 + len(CONNECTOR_KEYS)
    assert list(model.keys) == list(header.tensors)
    for key in CONNECTOR_KEYS:
        info = model.keys[P + key]
        assert (info.group, info.block, info.component, info.kind) == (
            "anima_v2_connector",
            None,
            None,
            "opaque",
        )
        assert info.canonical == key
        assert P + key in model.preserved_keys
    assert "anima_v2_connector" in model.profile.preserved_groups
    assert model.profile.opaque_groups == model.variant.opaque_groups
    assert not any(g.startswith("anima_v2") for g in model.profile.block_order)
    assert not any(k.startswith("anima_v2") for k in model.profile.tensors)
    assert len(model.preserved_keys) == 118 + 3 + len(CONNECTOR_KEYS)


def test_the_connector_is_recognized_by_prefix_whatever_it_contains(tmp_path: Path) -> None:
    def odd(shapes: Shapes) -> None:
        shapes[P + "anima_v2_connector.a.b.c.d"] = (1,)
        shapes[P + "anima_v2_connector.new_future_group.w"] = (2, 3, 4, 5)

    model = detect_anima(
        header_of(tmp_path / "v.safetensors", odd, blocks=52, pos=True), generations=SUPPORTED
    )
    assert model.keys[P + "anima_v2_connector.new_future_group.w"].kind == "opaque"


def test_the_normal_keys_are_still_checked_exactly_beside_the_connector(tmp_path: Path) -> None:
    def drop(shapes: Shapes) -> None:
        with_connector(shapes)
        del shapes[P + "blocks.4.mlp.layer1.weight"]

    with pytest.raises(IncompleteModel, match="blocks.4.mlp.layer1.weight"):
        detect_anima(
            header_of(tmp_path / "a.safetensors", drop, blocks=52, pos=True),
            generations=SUPPORTED,
        )

    def wrong(shapes: Shapes) -> None:
        with_connector(shapes)
        shapes[P + "blocks.9.mlp.layer2.weight"] = (8, 31)

    with pytest.raises(InconsistentShapes, match="blocks.9.mlp.layer2.weight"):
        detect_anima(
            header_of(tmp_path / "b.safetensors", wrong, blocks=52, pos=True),
            generations=SUPPORTED,
        )

    def lookalike(shapes: Shapes) -> None:
        with_connector(shapes)
        shapes[P + "anima_v2_connector_extra.w"] = (2,)

    with pytest.raises(IncompleteModel, match="anima_v2_connector_extra"):
        detect_anima(
            header_of(tmp_path / "c.safetensors", lookalike, blocks=52, pos=True),
            generations=SUPPORTED,
        )


@pytest.mark.parametrize("blocks", [28, 40])
def test_a_connector_in_another_generation_is_unexpected_keys(tmp_path: Path, blocks: int) -> None:
    header = header_of(tmp_path / "x.safetensors", with_connector, blocks=blocks)
    with pytest.raises(IncompleteModel) as caught:
        detect_anima(header, generations=SUPPORTED)
    message = str(caught.value)
    assert f"{len(CONNECTOR_KEYS)} unexpected tensors" in message
    assert "anima_v2_connector" in message


def test_the_connector_under_the_other_prefix_is_mixed_prefixes(tmp_path: Path) -> None:
    def other(shapes: Shapes) -> None:
        add_connector(shapes, PREFIX_AESTHETIC)

    from anima_merger.core.arch import MixedPrefixes  # noqa: PLC0415

    with pytest.raises(MixedPrefixes):
        detect_anima(
            header_of(tmp_path / "m.safetensors", other, blocks=52, pos=True),
            generations=SUPPORTED,
        )


def test_build_profile_of_a_variant_is_cached_and_distinct(tmp_path: Path) -> None:
    spec = SUPPORTED[52]
    variant = spec.variants[0]
    plain = build_profile(spec)
    with_variant = build_profile(spec, variant)
    assert with_variant is build_profile(spec, variant)
    assert with_variant is not plain
    assert plain.tensors == with_variant.tensors
    assert plain.variant is None


def test_a_variant_is_found_by_its_name() -> None:
    assert find_variant("semantic-connector") is GENERATIONS[52].variants[0]
    assert find_variant("nope") is None

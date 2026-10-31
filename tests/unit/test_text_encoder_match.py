"""text_encoder_matches: does a set of shapes fit the Qwen3 0.6B layout of Anima's encoder."""

import pytest

from anima_merger.core.arch import (
    QWEN3_0_6B,
    TextEncoderSpec,
    build_text_encoder_profile,
    text_encoder_matches,
)
from tests.unit.inspect_helpers import Shapes, te_shapes


def test_a_file_with_the_layout_and_consistent_shapes_matches() -> None:
    assert text_encoder_matches(te_shapes())


def test_a_missing_tensor_does_not_match() -> None:
    shapes = te_shapes()
    del shapes["model.norm.weight"]
    assert not text_encoder_matches(shapes)


def test_an_extra_tensor_does_not_match() -> None:
    shapes = te_shapes()
    shapes["model.lm_head.weight"] = (3, 15)
    assert not text_encoder_matches(shapes)


def test_a_wrong_rank_does_not_match() -> None:
    shapes = te_shapes()
    shapes["model.norm.weight"] = (15, 1)
    assert not text_encoder_matches(shapes)


def test_a_shape_that_disagrees_with_the_derived_sizes_does_not_match() -> None:
    shapes = te_shapes()
    shapes["model.layers.5.mlp.up_proj.weight"] = (19, 14)
    assert not text_encoder_matches(shapes)


def test_a_size_of_zero_does_not_match() -> None:
    shapes: Shapes = {key: tuple(0 for _ in shape) for key, shape in te_shapes().items()}
    assert not text_encoder_matches(shapes)


def test_the_profile_can_be_given() -> None:
    small = build_text_encoder_profile(TextEncoderSpec("tiny", "Tiny", 1))
    shapes = {k: s for k, s in te_shapes().items() if ".layers." not in k or ".layers.0." in k}
    assert text_encoder_matches(shapes, small)
    assert not text_encoder_matches(shapes, build_text_encoder_profile(QWEN3_0_6B))


@pytest.mark.parametrize("keys", [[], ["model.norm.weight"]])
def test_an_empty_or_tiny_set_does_not_match(keys: list[str]) -> None:
    assert not text_encoder_matches({key: (4,) for key in keys})

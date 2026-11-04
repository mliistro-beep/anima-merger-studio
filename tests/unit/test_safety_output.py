"""What a planned output must keep, and merge weights outside 0-1."""

from pathlib import Path

import pytest

from anima_merger.core.arch import AnimaModel
from anima_merger.core.safety import Code, Reliability, check_merge_weights, check_output_complete
from anima_merger.core.weights import BlockWeights
from tests.unit.safety_helpers import checkpoint
from tests.unit.weights_helpers import BLOCK_COUNTS, profile_of


def canonical_keys(
    blocks: int, tmp_path: Path, *, connector: bool = False
) -> tuple[list[str], AnimaModel]:
    model = checkpoint(tmp_path, blocks, connector=connector).model
    return [info.canonical for info in model.keys.values()], model


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_an_output_with_every_key_is_clean(tmp_path: Path, blocks: int) -> None:
    keys, model = canonical_keys(blocks, tmp_path)
    assert check_output_complete(model.profile, model, keys).findings == ()


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_a_missing_llm_adapter_is_an_error_that_names_keys(tmp_path: Path, blocks: int) -> None:
    keys, model = canonical_keys(blocks, tmp_path)
    planned = [k for k in keys if not k.startswith("llm_adapter.")]
    report = check_output_complete(model.profile, model, planned)
    (found,) = report.errors
    assert found.code is Code.OUTPUT_DROPS_KEYS
    assert found.reliability is Reliability.CERTAIN
    assert "llm_adapter." in found.message
    assert "(for example" in found.message
    with pytest.raises(Exception, match="llm_adapter"):
        report.raise_if_errors()


@pytest.mark.parametrize("blocks", [40, 52])
def test_missing_pos_embedder_buffers_are_an_error(tmp_path: Path, blocks: int) -> None:
    keys, model = canonical_keys(blocks, tmp_path)
    planned = [k for k in keys if not k.startswith("pos_embedder.")]
    (found,) = check_output_complete(model.profile, model, planned).errors
    assert "pos_embedder." in found.message


def test_every_tensor_of_the_output_profile_is_required_not_only_the_preserved(
    tmp_path: Path,
) -> None:
    keys, model = canonical_keys(28, tmp_path)
    planned = [k for k in keys if not k.startswith("blocks.5.")]
    (found,) = check_output_complete(model.profile, model, planned).errors
    assert "blocks.5." in found.message


def test_a_larger_output_from_a_smaller_a_needs_the_tensors_a_does_not_have(
    tmp_path: Path,
) -> None:
    keys, model = canonical_keys(28, tmp_path)
    larger = profile_of(40)
    report = check_output_complete(larger, model, keys)
    (found,) = report.errors
    assert "pos_embedder." in found.message and "blocks.28" in found.message
    complete = list(larger.tensors)
    assert check_output_complete(larger, model, complete).findings == ()
    without_pos = [k for k in complete if not k.startswith("pos_embedder.")]
    assert "pos_embedder." in check_output_complete(larger, model, without_pos).errors[0].message
    without_block = [k for k in complete if not k.startswith("blocks.5.")]
    assert "blocks.5." in check_output_complete(larger, model, without_block).errors[0].message


def test_the_connector_of_model_a_is_required_even_for_a_plain_output_profile(
    tmp_path: Path,
) -> None:
    keys, model = canonical_keys(52, tmp_path, connector=True)
    plain = profile_of(52)
    assert check_output_complete(plain, model, keys).findings == ()
    planned = [k for k in keys if not k.startswith("anima_v2_connector.")]
    (found,) = check_output_complete(plain, model, planned).errors
    assert "anima_v2_connector." in found.message
    larger_a = check_output_complete(model.profile, model, planned)
    assert "anima_v2_connector." in larger_a.errors[0].message


def test_a_connector_that_a_does_not_have_is_not_required(tmp_path: Path) -> None:
    keys, model = canonical_keys(52, tmp_path)
    assert check_output_complete(model.profile, model, keys).findings == ()


def test_planned_keys_may_be_any_collection_including_empty(tmp_path: Path) -> None:
    keys, model = canonical_keys(28, tmp_path)
    assert check_output_complete(model.profile, model, set(keys)).findings == ()
    assert check_output_complete(model.profile, model, ()).errors


def test_weights_inside_0_1_give_no_warning() -> None:
    weights = (
        BlockWeights(profile_of(28)).with_global(0.0).with_block(3, 1.0).with_component("mlp", 0.5)
    )
    assert check_merge_weights(weights).findings == ()


def test_weights_outside_0_1_warn_and_name_where() -> None:
    weights = (
        BlockWeights(profile_of(28))
        .with_block(3, 1.5)
        .with_component("mlp", -0.2)
        .with_range(0, 4, 2.0)
    )
    report = check_merge_weights(weights)
    assert report.errors == ()
    (found,) = report.warnings
    assert found.code is Code.WEIGHTS_OUT_OF_RANGE
    assert found.reliability is Reliability.PROBABLE
    for label in ("blocks.3", "mlp", "blocks 0-4"):
        assert label in found.message
    assert "model A" not in found.message and "model B" not in found.message


def test_a_global_weight_that_every_entry_overrides_is_not_reported() -> None:
    profile = profile_of(28)
    weights = BlockWeights(profile).with_global(5.0)
    assert check_merge_weights(weights).warnings
    for name in profile.block_order:
        weights = weights.with_block(name, 0.5)
    assert check_merge_weights(weights).findings == ()


def test_the_effective_product_is_checked_not_only_the_stored_values() -> None:
    weights = BlockWeights(profile_of(28)).with_block(5, 1.5).with_component("mlp", 1.5)
    (found,) = check_merge_weights(weights, low=0.0, high=2.0).findings
    assert "blocks.5 x mlp" in found.message
    assert check_merge_weights(weights, low=0.0, high=3.0).findings == ()


def test_a_single_tensor_weight_outside_the_range_is_reported() -> None:
    weights = BlockWeights(profile_of(28)).with_tensor("blocks.5.mlp.layer1.weight", 3.0)
    (found,) = check_merge_weights(weights).findings
    assert "blocks.5.mlp.layer1.weight" in found.message


def test_the_list_of_labels_is_short() -> None:
    weights = BlockWeights(profile_of(52))
    for index in range(52):
        weights = weights.with_block(index, 3.0)
    (found,) = check_merge_weights(weights).warnings
    assert "52 values" in found.message
    assert len(found.message) < 500


def test_other_limits_can_be_given() -> None:
    weights = BlockWeights(profile_of(28)).with_block(3, -0.5)
    assert check_merge_weights(weights, low=-1.0, high=1.0).findings == ()

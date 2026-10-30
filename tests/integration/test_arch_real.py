"""detect_anima on the real files: Anima checkpoints are recognized, everything else is refused.

Files are found through ANIMA_MERGER_TEST_MODELS and classified from their headers
(tests/real_files.py); only headers are read. When the variable is set, a kind of file that is
missing is a failure, not a skip.
"""

from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.core.arch import (
    GENERATIONS,
    LoraNotCheckpoint,
    NotAnimaModel,
    UnsupportedGeneration,
    detect_anima,
)
from anima_merger.core.io import SafetensorsHeader
from tests.real_files import (
    checkpoint_prefix,
    connector_keys,
    count_blocks,
    lora_spec,
    real_headers,
)
from tests.synthetic import PREFIX_AESTHETIC, PREFIX_BASE

pytestmark = pytest.mark.integration

GENERATION_NAMES = {40: "anima-2.9b", 52: "anima-3.8b"}
# Every generation marked supported, as M0.7 will do once the profiles are verified.
ALL_SUPPORTED = {blocks: replace(spec, supported=True) for blocks, spec in GENERATIONS.items()}
# Tensors of the real files: (blocks, with the Semantic Connector) -> count.
TENSOR_COUNTS = {(40, False): 928, (52, False): 1168, (52, True): 1358}
CONNECTOR_TENSORS = 190


def anima_headers(dirs: tuple[Path, ...], blocks: int) -> list[tuple[SafetensorsHeader, str]]:
    """(header, prefix) of the real Anima checkpoints with this many main blocks."""
    found = []
    for header in real_headers(dirs):
        prefix = checkpoint_prefix(header)
        if prefix is not None and count_blocks(header, prefix) == blocks:
            found.append((header, prefix))
    return found


def test_28_block_checkpoints_are_recognized(real_models_dirs: tuple[Path, ...]) -> None:
    found = anima_headers(real_models_dirs, 28)
    assert {prefix for _, prefix in found} == {PREFIX_BASE, PREFIX_AESTHETIC}, (
        "need a 28-block file with each prefix"
    )
    for header, prefix in found:
        model = detect_anima(header)
        assert model.prefix == prefix, header.path
        assert model.block_count == 28
        assert model.generation == "anima-2b"
        assert len(model.keys) == len(header.tensors) == 685
        assert model.dtypes == ("BF16",)
        assert len(model.profile.block_order) == 32
        assert model.profile.preserved_groups == ("llm_adapter",)
        assert len(model.preserved_keys) == 118


@pytest.mark.parametrize("blocks", [40, 52])
def test_later_generations_are_recognized_and_refused(
    real_models_dirs: tuple[Path, ...], blocks: int
) -> None:
    found = anima_headers(real_models_dirs, blocks)
    assert found, f"need a real {blocks}-block Anima file"
    for header, _ in found:
        with pytest.raises(UnsupportedGeneration) as caught:
            detect_anima(header)
        assert caught.value.block_count == blocks
        assert caught.value.generation == GENERATION_NAMES[blocks]
        assert f"{blocks} blocks" in str(caught.value)


def test_the_semantic_connector_file_is_named_in_the_refusal(
    real_models_dirs: tuple[Path, ...],
) -> None:
    found = [
        header
        for header, prefix in anima_headers(real_models_dirs, 52)
        if connector_keys(header, prefix)
    ]
    assert found, "need the real Anima-3.8B v1.1 file (with the Semantic Connector)"
    for header in found:
        with pytest.raises(UnsupportedGeneration) as caught:
            detect_anima(header)
        message = str(caught.value)
        assert "Anima-3.8B v1.1" in message
        assert "Qwen3.5 4B text encoder" in message
        assert caught.value.variant == "semantic-connector"
        assert caught.value.generation == "anima-3.8b"


@pytest.mark.parametrize("blocks", [40, 52])
def test_later_generations_validate_fully_once_marked_supported(
    real_models_dirs: tuple[Path, ...], blocks: int
) -> None:
    found = anima_headers(real_models_dirs, blocks)
    assert found, f"need a real {blocks}-block Anima file"
    for header, prefix in found:
        model = detect_anima(header, generations=ALL_SUPPORTED)
        with_connector = bool(connector_keys(header, prefix))
        assert model.prefix == prefix
        assert model.generation == GENERATION_NAMES[blocks]
        assert model.block_count == blocks
        assert len(model.keys) == len(header.tensors) == TENSOR_COUNTS[(blocks, with_connector)]
        assert model.dtypes == ("BF16",)
        assert (model.variant is not None) == with_connector, header.path
        assert len(model.profile.block_order) == 4 + blocks
        pos = [k for k, i in model.keys.items() if i.group == "pos_embedder"]
        assert len(pos) == 3
        assert all(model.keys[k].kind == "buffer" for k in pos)
        opaque = [k for k, i in model.keys.items() if i.kind == "opaque"]
        assert set(opaque) == set(connector_keys(header, prefix))
        assert len(opaque) == (CONNECTOR_TENSORS if with_connector else 0)
        assert all(model.keys[k].group == "anima_v2_connector" for k in opaque)
        preserved = set(model.preserved_keys)
        assert set(opaque) <= preserved
        assert len(preserved) == 118 + 3 + len(opaque)


def test_files_that_are_not_anima_are_refused(real_models_dirs: tuple[Path, ...]) -> None:
    others = [
        h
        for h in real_headers(real_models_dirs)
        if checkpoint_prefix(h) is None and lora_spec(h) is None
    ]
    assert others, "need at least one real file that is neither Anima nor a LoRA"
    for header in others:
        with pytest.raises(NotAnimaModel):
            detect_anima(header)


def test_loras_are_refused_as_checkpoints(real_models_dirs: tuple[Path, ...]) -> None:
    loras = [h for h in real_headers(real_models_dirs) if lora_spec(h) is not None]
    assert loras, "need real LoRA files"
    for header in loras:
        with pytest.raises(LoraNotCheckpoint):
            detect_anima(header)

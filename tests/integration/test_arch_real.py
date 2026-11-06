"""detect_anima on the real files: Anima checkpoints are recognized, everything else is refused.

Files are found through ANIMA_MERGER_TEST_MODELS and classified from their headers
(tests/real_files.py); only headers are read. When the variable is set, a kind of file that is
missing is a failure, not a skip.
"""

from pathlib import Path

import pytest

from anima_merger.core.arch import (
    AnimaModel,
    LoraNotCheckpoint,
    NotAnimaModel,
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
# Tensors of the real files: (blocks, with the Semantic Connector) -> count.
TENSOR_COUNTS = {(40, False): 928, (52, False): 1168, (52, True): 1358}
CONNECTOR_TENSORS = 190
# Real files are stored in BF16, F16 or F32 (community merges).
SUPPORTED_DTYPES = {"BF16", "F16", "F32"}


def assert_real_dtypes(model: AnimaModel, header: SafetensorsHeader) -> None:
    """The reported dtypes are those of the header, supported, and the weights share one."""
    assert model.dtypes == tuple(sorted({t.dtype for t in header.tensors.values()})), header.path
    assert set(model.dtypes) <= SUPPORTED_DTYPES, f"{header.path}: {model.dtypes}"
    weights = {t.dtype for t in header.tensors.values() if len(t.shape) >= 2}
    assert len(weights) == 1, f"{header.path}: weight dtypes {sorted(weights)}"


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
        assert_real_dtypes(model, header)
        assert len(model.profile.block_order) == 32
        assert model.profile.preserved_groups == ("llm_adapter",)
        assert len(model.preserved_keys) == 118


@pytest.mark.parametrize("blocks", [40, 52])
def test_later_generations_are_detected_and_validate_fully(
    real_models_dirs: tuple[Path, ...], blocks: int
) -> None:
    found = anima_headers(real_models_dirs, blocks)
    assert found, f"need a real {blocks}-block Anima file"
    for header, prefix in found:
        model = detect_anima(header)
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


def test_the_three_real_models_have_the_expected_generation_and_variant(
    real_models_dirs: tuple[Path, ...],
) -> None:
    seen = set()
    for blocks in (40, 52):
        for header, _ in anima_headers(real_models_dirs, blocks):
            model = detect_anima(header)
            variant = None if model.variant is None else model.variant.name
            seen.add((model.block_count, model.generation, variant, len(header.tensors)))
    assert seen == {
        (40, "anima-2.9b", None, 928),
        (52, "anima-3.8b", None, 1168),
        (52, "anima-3.8b", "semantic-connector", 1358),
    }


def test_the_semantic_connector_file_names_its_variant(
    real_models_dirs: tuple[Path, ...],
) -> None:
    found = [
        header
        for header, prefix in anima_headers(real_models_dirs, 52)
        if connector_keys(header, prefix)
    ]
    assert found, "need the real Anima-3.8B v1.1 file (with the Semantic Connector)"
    for header in found:
        model = detect_anima(header)
        assert model.variant is not None
        assert model.variant.name == "semantic-connector"
        assert "Qwen3.5 4B text encoder" in model.variant.requirements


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

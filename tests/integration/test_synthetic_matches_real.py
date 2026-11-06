"""The generator, run with the REAL dims, must reproduce the real files: keys, shapes, dtypes.

Real files are found through ANIMA_MERGER_TEST_MODELS and classified by the content of their
header (tests/real_files.py). Only headers are read. When the variable is set, a kind of file
that is missing is a failure, not a skip: a green run must mean that every kind was compared.
"""

from collections import defaultdict
from pathlib import Path

import pytest

from anima_merger.core.io import SafetensorsHeader
from tests.real_files import (
    LoraSpec,
    checkpoint_prefix,
    connector_keys,
    count_blocks,
    lora_key_block,
    lora_spec,
    real_headers,
)
from tests.synthetic import (
    PREFIX_AESTHETIC,
    PREFIX_BASE,
    REAL_DIMS,
    Layout,
    checkpoint_layout,
    lora_layout,
)

pytestmark = pytest.mark.integration

# The (blocks, prefix, kind) triples that must be found and compared among the real checkpoints.
# kind "connector" is Anima-3.8B v1.1: the generator layout plus the opaque Semantic Connector
# subtree (the generator does not produce it yet, M0.7).
PLAIN = "plain"
CONNECTOR = "connector"
EXPECTED_CHECKPOINTS = {
    (28, PREFIX_BASE, PLAIN),
    (28, PREFIX_AESTHETIC, PLAIN),
    (40, PREFIX_BASE, PLAIN),
    (52, PREFIX_BASE, PLAIN),
    (52, PREFIX_BASE, CONNECTOR),
}
# Real files are stored in BF16, F16 or F32 (community merges); the floating-point weights of one
# file share a single dtype, apart from F32 norms mixed into a lower precision file.
CHECKPOINT_DTYPES = ("BF16", "F16", "F32")
# LoRA kinds that must exist among the real files: (format, module set, text encoder).
REQUIRED_LORA_KINDS = (
    ("kohya", "standard", False),
    ("kohya", "with_adaln", False),
    ("kohya", "standard", True),
)


def shapes(header: SafetensorsHeader) -> Layout:
    """The {key: shape} of a header, in file order."""
    return {name: info.shape for name, info in header.tensors.items()}


def explain(real: Layout, generated: Layout) -> str:
    """A short description of how two layouts differ (first few differences only)."""
    missing = sorted(set(real) - set(generated))[:5]
    extra = sorted(set(generated) - set(real))[:5]
    wrong = [k for k in real if k in generated and real[k] != generated[k]][:5]
    return f"missing in generated {missing}, extra in generated {extra}, different shapes {wrong}"


def loras_by_kind(
    dirs: tuple[Path, ...],
) -> dict[tuple[str, str, bool], list[tuple[SafetensorsHeader, LoraSpec]]]:
    """Every real LoRA with its spec, grouped by (format, module set, text encoder)."""
    groups: dict[tuple[str, str, bool], list[tuple[SafetensorsHeader, LoraSpec]]] = defaultdict(
        list
    )
    for header in real_headers(dirs):
        spec = lora_spec(header)
        if spec is not None:
            groups[spec.kind].append((header, spec))
    return groups


def compare_lora(header: SafetensorsHeader, spec: LoraSpec) -> None:
    """Assert keys, shapes and dtypes of one real LoRA against the generator."""
    full = lora_layout(
        spec.highest_block + 1,
        fmt=spec.fmt,
        modules=spec.modules,
        text_encoder=spec.text_encoder,
        dims=REAL_DIMS,
        rank=spec.rank,
    )
    # A LoRA remapped to a larger generation may skip blocks (28 of the 40): the generator makes
    # the dense layout of its generation, so the blocks the file does not touch are left out.
    generated = {
        key: shape
        for key, shape in full.items()
        if (block := lora_key_block(key)) is None or block in spec.block_indices
    }
    # The generator has no llm_adapter modules; the Turbo LoRA does, so they are checked apart.
    all_real = shapes(header)
    real = {key: shape for key, shape in all_real.items() if ".llm_adapter." not in key}
    adapter = {key: shape for key, shape in all_real.items() if key not in real}
    assert real == generated, f"{header.path}: {explain(real, generated)}"
    assert all(len(shape) == 2 for shape in adapter.values()), f"{header.path}: {adapter}"
    assert spec.dtype in ("BF16", "F16", "F32"), f"{header.path}: dtype {spec.dtype}"
    # write_lora stores the alpha in the dtype of the weights unless told otherwise.
    expected_alpha = spec.dtype if spec.fmt == "kohya" else None
    assert spec.alpha_dtype == expected_alpha, f"{header.path}: alpha dtype {spec.alpha_dtype}"


def test_every_real_checkpoint_matches_the_generator(real_models_dirs: tuple[Path, ...]) -> None:
    compared: set[tuple[int, str, str]] = set()
    names: list[str] = []
    for header in real_headers(real_models_dirs):
        prefix = checkpoint_prefix(header)
        if prefix is None:
            continue
        blocks = count_blocks(header, prefix)
        real = shapes(header)
        connector = set(connector_keys(header, prefix))
        outside = {key: shape for key, shape in real.items() if key not in connector}
        generated = checkpoint_layout(blocks, prefix=prefix, dims=REAL_DIMS)
        assert outside == generated, f"{header.path}: {explain(outside, generated)}"
        # Whatever is not in the generator layout is exactly the connector subtree, nothing else.
        assert set(real) - set(generated) == connector, f"{header.path}: unexpected keys"
        kind = CONNECTOR if connector else PLAIN
        dtypes = {t.dtype for t in header.tensors.values()}
        assert dtypes <= set(CHECKPOINT_DTYPES), f"{header.path}: dtypes {sorted(dtypes)}"
        weight_dtypes = {t.dtype for t in header.tensors.values() if len(t.shape) >= 2}
        assert len(weight_dtypes) == 1, f"{header.path}: weight dtypes {sorted(weight_dtypes)}"
        compared.add((blocks, prefix, kind))
        names.append(f"{header.path.name} ({blocks} blocks, {prefix}, {kind})")
    assert compared == EXPECTED_CHECKPOINTS, (
        f"compared (blocks, prefix, kind) triples {sorted(compared)} differ from the expected "
        f"{sorted(EXPECTED_CHECKPOINTS)}; files compared: {names}"
    )


@pytest.mark.parametrize("kind", REQUIRED_LORA_KINDS)
def test_every_real_lora_of_a_required_kind_matches_the_generator(
    real_models_dirs: tuple[Path, ...], kind: tuple[str, str, bool]
) -> None:
    candidates = loras_by_kind(real_models_dirs).get(kind, [])
    if not candidates:
        pytest.fail(f"no real LoRA of kind {kind} found in ANIMA_MERGER_TEST_MODELS")
    for header, spec in candidates:
        compare_lora(header, spec)


def test_every_real_peft_lora_matches_the_generator(real_models_dirs: tuple[Path, ...]) -> None:
    candidates = [
        pair
        for kind, pairs in loras_by_kind(real_models_dirs).items()
        if kind[0] == "peft"
        for pair in pairs
    ]
    if not candidates:
        pytest.fail("no real PEFT LoRA found in ANIMA_MERGER_TEST_MODELS")
    for header, spec in candidates:
        compare_lora(header, spec)


def test_every_other_real_lora_matches_the_generator_too(
    real_models_dirs: tuple[Path, ...],
) -> None:
    """LoRAs outside the required kinds (for example 40 or 52 blocks) are compared as well."""
    for kind, pairs in loras_by_kind(real_models_dirs).items():
        if kind in REQUIRED_LORA_KINDS or kind[0] == "peft":
            continue
        for header, spec in pairs:
            compare_lora(header, spec)

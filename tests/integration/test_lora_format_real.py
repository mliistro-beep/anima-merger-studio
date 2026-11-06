"""parse_lora on the real LoRAs, checked against the real checkpoints and the real Qwen3.

Files are found through ANIMA_MERGER_TEST_MODELS and classified from their headers
(tests/real_files.py); only headers and alpha scalars are read. The expectations come from
lora_spec, an independent classification of the header, never from fixed counts: LoRAs get
added to the collection. When the variable is set, a kind of file that is missing is a failure,
not a skip.
"""

from collections import Counter
from collections.abc import Mapping
from functools import cache
from pathlib import Path

import pytest

from anima_merger.core.arch import (
    ArchProfile,
    LoraTarget,
    TextEncoderProfile,
    build_profile,
    build_text_encoder_profile,
    generation_containing_block,
)
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.lora_format import LoraFormatError, LoraModule, ParsedLora, parse_lora
from tests.real_files import (
    LoraSpec,
    checkpoint_prefix,
    count_blocks,
    is_text_encoder,
    lora_spec,
    real_headers,
)
from tests.synthetic import PREFIX_AESTHETIC, PREFIX_BASE

pytestmark = pytest.mark.integration

TE_PROFILE = build_text_encoder_profile()
DIT_COMPONENTS = {"self_attn", "cross_attn", "mlp"}
COMPONENTS_BY_MODULE_SET = {
    "standard": frozenset(DIT_COMPONENTS),
    "with_adaln": frozenset({*DIT_COMPONENTS, "adaln"}),
}

# Keys of the real files from which the named sizes are read.
HIDDEN_KEY = "blocks.0.self_attn.q_proj.weight"  # (C, C)
CONTEXT_KEY = "blocks.0.cross_attn.k_proj.weight"  # (C, T)
ADALN_KEY = "blocks.0.adaln_modulation_self_attn.1.weight"  # (A, C)
TE_SIZE_KEYS = {  # size -> (key, axis) in the real Qwen3 0.6B header
    "V": ("model.embed_tokens.weight", 0),
    "E": ("model.embed_tokens.weight", 1),
    "Q": ("model.layers.0.self_attn.q_proj.weight", 0),
    "K": ("model.layers.0.self_attn.k_proj.weight", 0),
    "D": ("model.layers.0.self_attn.q_norm.weight", 0),
    "F": ("model.layers.0.mlp.gate_proj.weight", 0),
}


def own_profile(spec: LoraSpec) -> ArchProfile:
    """The profile of the generation the LoRA was made for: the smallest one that holds its blocks.

    The highest block comes from the key names (lora_spec), the generation from the core table.
    """
    generation = generation_containing_block(spec.highest_block)
    assert generation is not None, f"block {spec.highest_block} fits no known generation"
    return build_profile(generation)


@cache
def real_loras(
    dirs: tuple[Path, ...],
) -> tuple[tuple[SafetensorsHeader, LoraSpec, ParsedLora | LoraFormatError], ...]:
    """(header, independent spec, parse result or the error it raised) of every real LoRA."""
    found = []
    for header in real_headers(dirs):
        spec = lora_spec(header)
        if spec is None:
            continue
        try:
            result: ParsedLora | LoraFormatError = parse_lora(header, own_profile(spec))
        except LoraFormatError as error:
            result = error
        found.append((header, spec, result))
    return tuple(found)


def parsed_loras(dirs: tuple[Path, ...]) -> list[tuple[SafetensorsHeader, LoraSpec, ParsedLora]]:
    """The LoRAs that parsed; the test that reports the failures is the first one below."""
    loras = real_loras(dirs)
    assert loras, "need real LoRA files"
    return [(h, s, r) for h, s, r in loras if isinstance(r, ParsedLora)]


def checkpoints_with(dirs: tuple[Path, ...], blocks: int) -> dict[str, SafetensorsHeader]:
    """The real checkpoints with this many blocks by key prefix."""
    found = {}
    for header in real_headers(dirs):
        prefix = checkpoint_prefix(header)
        if prefix is not None and count_blocks(header, prefix) == blocks:
            found[prefix] = header
    if blocks == 28:
        assert set(found) == {PREFIX_BASE, PREFIX_AESTHETIC}, "need a 28-block file per prefix"
    assert found, f"need a real {blocks}-block checkpoint"
    return found


def own_blocks(spec: LoraSpec) -> int:
    """Block count of the generation the LoRA was made for (see own_profile)."""
    return own_profile(spec).generation.blocks


def text_encoder_header(dirs: tuple[Path, ...]) -> SafetensorsHeader:
    found = [h for h in real_headers(dirs) if is_text_encoder(h)]
    assert found, "need the real Qwen3 0.6B text encoder (qwen_3_06b_base.safetensors)"
    return found[0]


def dim(header: SafetensorsHeader, key: str, axis: int) -> int:
    return header.tensors[key].shape[axis]


def shape_problems(
    header: SafetensorsHeader,
    modules: tuple[LoraModule, ...],
    prefix: str,
    against: SafetensorsHeader,
) -> list[str]:
    """Modules whose LoRA shape (out, in) differs from the weight of `against`."""
    problems = []
    for module in modules:
        key = prefix + module.target.weight_key
        weight = against.tensors.get(key)
        got = (
            header.tensors[module.up_key].shape[0],
            header.tensors[module.down_key].shape[1],
        )
        if weight is None or weight.shape != got:
            problems.append(f"{module.target.module}: LoRA {got}, model {weight and weight.shape}")
    return problems


def test_every_real_lora_parses(real_models_dirs: tuple[Path, ...]) -> None:
    loras = real_loras(real_models_dirs)
    assert loras, "need real LoRA files"
    failures = [f"{h.path}: {r}" for h, _, r in loras if isinstance(r, LoraFormatError)]
    assert not failures, f"{len(failures)} of {len(loras)} LoRAs do not parse:\n" + "\n".join(
        failures
    )


def test_the_parse_agrees_with_the_independent_description(
    real_models_dirs: tuple[Path, ...],
) -> None:
    problems = []
    for header, spec, parsed in parsed_loras(real_models_dirs):
        ranks = {m.rank for m in (*parsed.modules, *parsed.text_encoder_modules)}
        found = (
            parsed.file_format,
            parsed.components,
            bool(parsed.text_encoder_modules),
            ranks,
        )
        wanted = (spec.fmt, COMPONENTS_BY_MODULE_SET[spec.modules], spec.text_encoder, {spec.rank})
        if found != wanted:
            problems.append(f"{header.path}: parsed {found}, header says {wanted}")
        if spec.text_encoder and not parsed.text_encoder_sizes:
            problems.append(f"{header.path}: no text encoder sizes")
    assert not problems, "\n".join(problems)


def test_the_modules_cover_every_block_of_the_own_profile(
    real_models_dirs: tuple[Path, ...],
) -> None:
    # Modules outside the blocks are allowed only in llm_adapter: the Turbo LoRA has 60 of them.
    per_block = {"standard": 10, "with_adaln": 16}
    problems = []
    for h, s, p in parsed_loras(real_models_dirs):
        in_blocks = [m for m in p.modules if m.target.block is not None]
        others = [m.target.module for m in p.modules if m.target.block is None]
        # A LoRA of the 28-block generation touches all 28 blocks; one remapped to a larger
        # generation may skip some, so only its own count of touched blocks is checked.
        covers_all = own_blocks(s) != 28 or s.blocks == 28
        if not covers_all or len(in_blocks) != s.blocks * per_block[s.modules]:
            problems.append(f"{h.path}: {len(in_blocks)} modules in blocks, {s.blocks} blocks")
        if any(not name.startswith("llm_adapter.") for name in others):
            problems.append(f"{h.path}: modules outside the blocks and llm_adapter: {others[:3]}")
    assert not problems, "\n".join(problems)


def test_every_kind_of_lora_is_present(real_models_dirs: tuple[Path, ...]) -> None:
    kinds: Counter[str] = Counter()
    for _, spec, parsed in parsed_loras(real_models_dirs):
        kinds[f"{parsed.file_format} {spec.modules}"] += 1
        if parsed.text_encoder_modules:
            kinds["with a text encoder part"] += 1
        sources = {m.alpha_source for m in parsed.modules}
        if parsed.file_format == "peft":
            # The real PEFT files have no alpha tensor: ComfyUI applies scale 1 (alpha = rank).
            has_metadata = parsed.metadata_alpha is not None
            agrees = has_metadata and not parsed.metadata_alpha_disagrees
            kinds["peft alpha from rank, metadata agrees"] += sources == {"rank"} and agrees
            kinds["peft alpha from rank, metadata disagrees"] += (
                sources == {"rank"} and parsed.metadata_alpha_disagrees
            )
            kinds["peft without metadata alpha"] += not has_metadata
        else:
            kinds["kohya alpha from tensors"] += sources == {"tensor"}
    wanted = [
        "kohya standard",
        "kohya with_adaln",
        "peft with_adaln",
        "with a text encoder part",
        "peft alpha from rank, metadata agrees",
        "peft alpha from rank, metadata disagrees",
        "kohya alpha from tensors",
    ]
    missing = [kind for kind in wanted if not kinds[kind]]
    assert not missing, f"no real LoRA of these kinds: {missing}; found {dict(kinds)}"


def test_no_real_lora_has_an_unreadable_metadata_alpha(real_models_dirs: tuple[Path, ...]) -> None:
    bad = [str(h.path) for h, _, p in parsed_loras(real_models_dirs) if p.metadata_alpha_unreadable]
    assert not bad, f"unreadable ss_network_alpha in: {bad}"


def test_every_alpha_is_a_finite_non_negative_number_and_the_scale_follows(
    real_models_dirs: tuple[Path, ...],
) -> None:
    for _, _, parsed in parsed_loras(real_models_dirs):
        for module in (*parsed.modules, *parsed.text_encoder_modules):
            assert module.alpha >= 0
            assert module.scale == module.alpha / module.rank


def test_lora_shapes_match_each_real_checkpoint(real_models_dirs: tuple[Path, ...]) -> None:
    problems = []
    for header, spec, parsed in parsed_loras(real_models_dirs):
        checkpoints = checkpoints_with(real_models_dirs, own_blocks(spec))
        for prefix, checkpoint in checkpoints.items():
            found = shape_problems(header, parsed.modules, prefix, checkpoint)
            problems += [f"{header.path} vs {checkpoint.path}: {p}" for p in found[:3]]
    assert not problems, "\n".join(problems)


def test_text_encoder_shapes_match_the_real_qwen3(real_models_dirs: tuple[Path, ...]) -> None:
    qwen = text_encoder_header(real_models_dirs)
    problems = []
    checked = 0
    for header, _, parsed in parsed_loras(real_models_dirs):
        checked += bool(parsed.text_encoder_modules)
        found = shape_problems(header, parsed.text_encoder_modules, "", qwen)
        problems += [f"{header.path}: {p}" for p in found[:3]]
    assert checked, "need a real LoRA with a text encoder part"
    assert not problems, "\n".join(problems)


def te_sizes(header: SafetensorsHeader) -> Mapping[str, int]:
    return {name: dim(header, key, axis) for name, (key, axis) in TE_SIZE_KEYS.items()}


def test_the_text_encoder_layout_equals_the_real_qwen3(real_models_dirs: tuple[Path, ...]) -> None:
    qwen = text_encoder_header(real_models_dirs)
    assert set(TE_PROFILE.tensors) == set(qwen.tensors)
    sizes = te_sizes(qwen)
    wrong = [
        f"{key}: layout {TE_PROFILE.tensors[key].expected_shape(sizes)}, file {info.shape}"
        for key, info in qwen.tensors.items()
        if TE_PROFILE.tensors[key].expected_shape(sizes) != info.shape
    ]
    assert not wrong, "\n".join(wrong[:10])
    assert qwen.tensors["model.norm.weight"].shape == (sizes["E"],)


def test_the_sizes_of_every_lora_are_the_ones_of_the_real_models(
    real_models_dirs: tuple[Path, ...],
) -> None:
    qwen = te_sizes(text_encoder_header(real_models_dirs))
    problems = []
    for header, spec, parsed in parsed_loras(real_models_dirs):
        checkpoints = checkpoints_with(real_models_dirs, own_blocks(spec))
        for checkpoint in checkpoints.values():
            prefix = checkpoint_prefix(checkpoint) or ""
            hidden = dim(checkpoint, prefix + HIDDEN_KEY, 0)
            context = dim(checkpoint, prefix + CONTEXT_KEY, 1)
            adaln = dim(checkpoint, prefix + ADALN_KEY, 0)
            wanted = {"C": hidden, "T": context}
            if "adaln" in parsed.components:
                wanted["A"] = adaln
            if dict(parsed.sizes) != wanted:
                problems.append(f"{header.path}: sizes {dict(parsed.sizes)}, model {wanted}")
        if parsed.text_encoder_modules:
            used = dict(parsed.text_encoder_sizes)
            if any(qwen[name] != size for name, size in used.items()):
                problems.append(f"{header.path}: text encoder sizes {used}, model {dict(qwen)}")
    assert not problems, "\n".join(problems)


def test_targets_come_from_the_profiles(real_models_dirs: tuple[Path, ...]) -> None:
    """Every parsed module is the profile's own target object, of the right part."""
    targets: dict[str, tuple[Mapping[str, LoraTarget], str]] = {
        "text_encoder": (TE_PROFILE.lora_targets, "text_encoder"),
    }
    for _, spec, parsed in parsed_loras(real_models_dirs):
        targets["dit"] = (own_profile(spec).lora_targets, "dit")
        for module in (*parsed.modules, *parsed.text_encoder_modules):
            table, part = targets[module.target.part]
            assert module.target is table[module.target.module]
            assert module.target.part == part
    assert isinstance(TE_PROFILE, TextEncoderProfile)

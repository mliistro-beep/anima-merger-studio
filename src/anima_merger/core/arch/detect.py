"""Recognize an Anima checkpoint from its safetensors header and validate its structure.

The checks go from the cheapest question to the most detailed one, and each failure is a
specific `ArchitectureError`:

1. which prefix has the Anima marker (none: a LoRA, or not Anima), and that all keys share it;
2. how many main blocks, and what the table of generations says about that number: a generation
   that is known but not supported, or unknown, is reported before any key is compared, because
   a file of a later generation may carry keys the common layout does not know. A variant (an
   opaque subtree such as the Semantic Connector of Anima-3.8B v1.1) is recognized here too, so
   the message can name it;
3. the block numbers have no gap;
4. the key set equals the canonical one of the generation, plus the opaque subtrees of the
   variant, if any (whose keys are accepted whatever they are);
5. shapes: the ranks, then every tensor against the sizes derived from the file itself.

What is checked, and what is not. This is a structural check, not a full validation of a model.

Checked: the exact key set; the rank of every tensor; every size derived from the file is
positive; and these relations between shapes (see layout.py for the named sizes): all
hidden-width projections of a block are C x C; cross-attention k/v are C x T; the MLP is 4C and
back; the adaLN modulation is A x C then 3C x A (2C x A for final_layer); the llm_adapter is T
wide everywhere with a 4T MLP; the norms of a block share one head dimension H, and those of
the llm_adapter another, Ha; each pos_embedder buffer is a vector.

Not checked, because the files themselves leave them free: the number of heads (H against C);
the adapter head dimension against the text width (Ha against T); the x_embedder input (I); the
final_layer output (O); the llm_adapter vocabulary (V); the pos_embedder lengths (S, Ps, Pt).
Dtypes are only reported (`AnimaModel.dtypes`), never required. No tensor data is read, so
values (NaN, zeros, a corrupt payload) are not looked at, and the content of an opaque subtree
is not validated at all.
"""

from collections.abc import Iterable, Mapping
from pathlib import Path
from types import MappingProxyType

from anima_merger.core.arch.errors import (
    IncompleteModel,
    InconsistentShapes,
    LoraNotCheckpoint,
    MixedPrefixes,
    NotAnimaModel,
    UnsupportedGeneration,
)
from anima_merger.core.arch.layout import SIZE_NAMES
from anima_merger.core.arch.lora_names import KOHYA_TE_PREFIX, KOHYA_UNET_PREFIX
from anima_merger.core.arch.model import MARKER_KEY, PREFIXES, AnimaModel, KeyInfo
from anima_merger.core.arch.profile import (
    GENERATIONS,
    ArchProfile,
    GenerationSpec,
    OpaqueGroup,
    VariantSpec,
    build_profile,
)
from anima_merger.core.io import SafetensorsHeader, short_text
from anima_merger.core.messages import count_phrase, message

_LORA_STARTS = (f"{KOHYA_UNET_PREFIX}_", f"{KOHYA_TE_PREFIX}_")
_LORA_PARTS = (".lora_A.", ".lora_B.")
_LORA_END = ".alpha"
_MAX_INDEX_DIGITS = 6  # longer block numbers are never real
_SHOWN_BLOCKS = 3
_REDOWNLOAD = "Re-download the file: it looks incomplete or altered"
_NOT_SUPPORTED = "Re-download the file; if it is a modified Anima architecture, it is not supported"


def detect_anima(
    header: SafetensorsHeader, *, generations: Mapping[int, GenerationSpec] = GENERATIONS
) -> AnimaModel:
    """Recognize and validate an Anima checkpoint; raise an ArchitectureError otherwise.

    `generations` is the table of known generations (the module table by default).
    """
    path = header.path
    prefix = _find_prefix(header)
    _check_single_prefix(path, header, prefix)
    indices = _block_indices(header, prefix)
    spec = _find_generation(path, indices, generations)
    canonical = {key: key[len(prefix) :] for key in header.tensors}
    variant = _find_variant(spec, canonical.values())
    _check_supported(path, spec, variant, generations)
    profile = build_profile(spec, variant)
    opaque = {key: name for key, name in canonical.items() if _opaque_group(profile, name)}
    plain = {key: name for key, name in canonical.items() if key not in opaque}
    _check_block_gaps(path, indices, spec)
    _check_key_set(path, prefix, profile, set(plain.values()))
    shapes = {name: header.tensors[key].shape for key, name in plain.items()}
    _check_shapes(path, prefix, profile, shapes)
    keys = {key: _key_info(key, name, profile) for key, name in canonical.items()}
    return AnimaModel(
        path=path,
        prefix=prefix,
        profile=profile,
        dtypes=tuple(sorted({info.dtype for info in header.tensors.values()})),
        keys=MappingProxyType(keys),
    )


def _is_lora_key(key: str) -> bool:
    return (
        key.startswith(_LORA_STARTS)
        or key.endswith(_LORA_END)
        or _LORA_PARTS[0] in key
        or _LORA_PARTS[1] in key
    )


def _find_prefix(header: SafetensorsHeader) -> str:
    for prefix in PREFIXES:
        if prefix + MARKER_KEY in header.tensors:
            return prefix
    if any(_is_lora_key(key) for key in header.tensors):
        raise LoraNotCheckpoint(
            message(
                header.path,
                "this file is a LoRA, not a checkpoint",
                "Open it in the LoRA pages (apply, merge or analyze it) and choose an Anima "
                "checkpoint here",
            )
        )
    raise NotAnimaModel(
        message(
            header.path,
            f"this is not an Anima checkpoint: the Anima marker key {MARKER_KEY!r} is missing "
            "(a Cosmos-like file without llm_adapter is not Anima either)",
            "Choose an Anima checkpoint (.safetensors) such as Anima base or aesthetic",
        )
    )


def _block_indices(header: SafetensorsHeader, prefix: str) -> frozenset[int]:
    """Numbers of the main blocks (`<prefix>blocks.N.`) that have at least one key."""
    start = prefix + "blocks."
    found: set[int] = set()
    for key in header.tensors:
        if key.startswith(start):
            digits = key[len(start) :].split(".", 1)[0]
            if digits.isascii() and digits.isdigit() and len(digits) <= _MAX_INDEX_DIGITS:
                found.add(int(digits))
    return frozenset(found)


def _find_generation(
    path: Path, indices: frozenset[int], generations: Mapping[int, GenerationSpec]
) -> GenerationSpec:
    """The known generation with this many blocks (the highest block number plus one)."""
    if not indices:
        raise IncompleteModel(
            message(
                path,
                "the file has the Anima marker but no transformer blocks (blocks.N.*)",
                _REDOWNLOAD,
            )
        )
    count = max(indices) + 1
    spec = generations.get(count)
    if spec is None:
        known = ", ".join(str(blocks) for blocks in generations)
        raise UnsupportedGeneration(
            message(
                path,
                f"this Anima file has {count} blocks, which matches no known Anima generation "
                f"({known} blocks)",
                "If the file is truncated or altered, re-download it; otherwise it is a "
                "variant this version does not know. Use a standard Anima checkpoint",
            ),
            block_count=count,
            generation=None,
        )
    return spec


def _find_variant(spec: GenerationSpec, canonical: Iterable[str]) -> VariantSpec | None:
    """The variant of the generation whose opaque groups have at least one key, if any."""
    names = tuple(canonical)
    for variant in spec.variants:
        if any(
            name.startswith(group.key_prefix) for group in variant.opaque_groups for name in names
        ):
            return variant
    return None


def _opaque_group(profile: ArchProfile, canonical: str) -> OpaqueGroup | None:
    return next((g for g in profile.opaque_groups if canonical.startswith(g.key_prefix)), None)


def _check_supported(
    path: Path,
    spec: GenerationSpec,
    variant: VariantSpec | None,
    generations: Mapping[int, GenerationSpec],
) -> None:
    if spec.supported:
        return
    usable = ", ".join(
        f"{s.blocks} blocks ({s.label})" for s in generations.values() if s.supported
    )
    if variant is None:
        problem = (
            f"this is an Anima file, but the Anima generation with {spec.blocks} blocks "
            f"({spec.label}) is recognized but not supported yet"
        )
    else:
        problem = (
            f"this is an Anima file with the {variant.label}, {spec.blocks} blocks: it is "
            f"recognized but not supported yet, and {variant.requirements}"
        )
    raise UnsupportedGeneration(
        message(path, problem, f"Use an Anima checkpoint with {usable} for now"),
        block_count=spec.blocks,
        generation=spec.name,
        variant=None if variant is None else variant.name,
    )


def _check_single_prefix(path: Path, header: SafetensorsHeader, prefix: str) -> None:
    stray = sorted(key for key in header.tensors if not key.startswith(prefix))
    if stray:
        raise MixedPrefixes(
            message(
                path,
                "its keys use more than one prefix: "
                + count_phrase(
                    f"key does not start with {prefix!r}",
                    f"keys do not start with {prefix!r}",
                    stray,
                ),
                "Re-download the file or save it again from the tool that made it: a "
                "checkpoint must use a single prefix",
            )
        )


def _check_block_gaps(path: Path, indices: frozenset[int], spec: GenerationSpec) -> None:
    missing = sorted(set(range(spec.blocks)) - indices)
    if not missing:
        return
    if len(missing) == 1:
        what = f"block {missing[0]} is missing"
    else:
        shown = ", ".join(str(n) for n in missing[:_SHOWN_BLOCKS])
        more = ", ..." if len(missing) > _SHOWN_BLOCKS else ""
        what = f"{len(missing)} blocks are missing ({shown}{more})"
    raise IncompleteModel(
        message(
            path,
            f"{what}; the blocks of {spec.label} are numbered from 0 to {spec.blocks - 1} "
            "without gaps",
            _REDOWNLOAD,
        )
    )


def _check_key_set(path: Path, prefix: str, profile: ArchProfile, found: set[str]) -> None:
    expected = profile.tensors.keys()
    missing = sorted(prefix + key for key in expected - found)
    extra = sorted(prefix + key for key in found - expected)
    if not missing and not extra:
        return
    parts = []
    if missing:
        parts.append(count_phrase("tensor missing", "tensors missing", missing))
    if extra:
        parts.append(count_phrase("unexpected tensor", "unexpected tensors", extra))
    spec = profile.generation
    raise IncompleteModel(
        message(
            path,
            f"the file does not match the {spec.blocks}-block {spec.label} layout: "
            + " and ".join(parts),
            _REDOWNLOAD + ". If it was converted or edited by another tool, use the original "
            "checkpoint",
        )
    )


def _check_shapes(
    path: Path, prefix: str, profile: ArchProfile, shapes: Mapping[str, tuple[int, ...]]
) -> None:
    wrong_rank = [
        (key, shape, f"{len(profile.tensors[key].shape)} dimensions were")
        for key, shape in shapes.items()
        if len(shape) != len(profile.tensors[key].shape)
    ]
    if wrong_rank:
        raise _shape_error(path, prefix, wrong_rank)
    sizes = profile.derive_sizes(shapes)
    _check_sizes_positive(path, prefix, profile, sizes, shapes)
    wrong = [
        (key, shape, f"{expected} was")
        for key, shape in shapes.items()
        if shape != (expected := profile.expected_shape(key, sizes))
    ]
    if wrong:
        raise _shape_error(path, prefix, wrong, _sources_note(prefix, profile, sizes, wrong[0][0]))


def _check_sizes_positive(
    path: Path,
    prefix: str,
    profile: ArchProfile,
    sizes: Mapping[str, int],
    shapes: Mapping[str, tuple[int, ...]],
) -> None:
    sources = profile.size_sources()
    for symbol, size in sizes.items():
        if size <= 0:
            key = sources[symbol]
            raise InconsistentShapes(
                message(
                    path,
                    f"tensor {short_text(prefix + key)} has shape {shapes[key]}, which gives the "
                    f"{SIZE_NAMES[symbol]} a size {size}; every size of an Anima model must be "
                    "at least 1",
                    _NOT_SUPPORTED,
                )
            )


def _sources_note(prefix: str, profile: ArchProfile, sizes: Mapping[str, int], key: str) -> str:
    """Which tensors the sizes used by `key` were taken from: the likely culprit of many errors."""
    sources = profile.size_sources()
    taken = {sym: sources[sym] for _, sym in profile.tensors[key].shape}
    by_tensor: dict[str, list[str]] = {}
    for symbol, source in taken.items():
        by_tensor.setdefault(source, []).append(f"{SIZE_NAMES[symbol]} {sizes[symbol]}")
    parts = [
        f"{short_text(prefix + source)} ({', '.join(what)})" for source, what in by_tensor.items()
    ]
    return (
        "; sizes were taken from "
        + " and ".join(parts)
        + ": if that tensor is wrong, check it first"
    )


def _shape_error(
    path: Path,
    prefix: str,
    wrong: list[tuple[str, tuple[int, ...], str]],
    sources: str = "",
) -> InconsistentShapes:
    key, shape, expected = wrong[0]
    more = f" (and {len(wrong) - 1} more tensor(s) differ{sources})" if len(wrong) > 1 else ""
    return InconsistentShapes(
        message(
            path,
            f"tensor {short_text(prefix + key)} has shape {shape} but {expected} expected{more}",
            _NOT_SUPPORTED,
        )
    )


def _key_info(key: str, canonical: str, profile: ArchProfile) -> KeyInfo:
    group = _opaque_group(profile, canonical)
    if group is not None:
        return KeyInfo(key, canonical, group.name, None, None, "opaque")
    spec = profile.tensors[canonical]
    return KeyInfo(key, canonical, spec.group, spec.block, spec.component, spec.kind)

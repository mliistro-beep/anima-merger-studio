"""Which tensor of model B meets each tensor of model A in a merge across generations.

Model A is the larger one (or the same size): the output has its layout. For every canonical key
of A, `merge_key_map` gives the key B has for it in B's own file (B may use the other prefix), or
None when A's tensor is simply kept. It reads headers that were already read; no tensor data and
no torch.

- An old block of A (a block that exists in B too, at the position the manifest gives) matches the
  tensor of the same name in the block B has there.
- A block inserted in A has no tensor in B. With `new_blocks="keep_a"` (the default, and what the
  other tools do) it is None: A's own values stay. With `new_blocks="from_source"` it matches the
  tensor of the block it was copied from (`BlockManifest.source_of`) and the match is marked
  `from_source`. Effect on Anima: unverified. The blocks were inserted with their output
  projections and adaLN modulations set to zero, so a blend with the copied block may behave
  like neither model; try it on images before relying on it.
- Only blended tensors get a match: the definition of "copied" is the one of `core.weights`
  (buffers such as pos_embedder, and opaque groups such as the Semantic Connector, are copied
  from A and always None). The llm_adapter is not numbered by the manifest: it matches 1:1.
- Keys of B that no key of A matches are in `unused_b_keys`, so a caller can tell the user what
  is left out (for example the Semantic Connector of B). B's pos_embedder buffers are listed
  there too, but that is not lost data: A's own buffers are used in the output. Tell them apart
  with `model_b.keys[key].group`.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, get_args

from anima_merger.core.arch import AnimaModel, CannotRemapDown, manifest_between
from anima_merger.core.remap_errors import UnknownNewBlocksMode
from anima_merger.core.remap_keys import block_key_pairs
from anima_merger.core.weights import BlockWeights

NewBlocks = Literal["keep_a", "from_source"]

NEW_BLOCKS_LABELS: Mapping[str, str] = MappingProxyType(
    {
        "keep_a": "New blocks keep the values of model A (certain: nothing of B is mixed in)",
        "from_source": (
            "New blocks are blended with the block they are a copy of in model B (effect "
            "unverified on Anima, to verify on images: the inserted blocks had their output "
            "projections and adaLN modulations set to zero when they were inserted)"
        ),
    }
)


@dataclass(frozen=True)
class KeyMatch:
    """What meets one tensor of A: the file key in B, or None to keep A's tensor."""

    b_key: str | None
    # True when b_key is the tensor of the block that A's inserted block was copied from. The
    # effect of blending them is unverified on Anima (see the module text).
    from_source: bool = False


@dataclass(frozen=True, eq=False)
class MergeKeyMap:
    """The matches of every canonical key of A, and the keys of B that nothing uses."""

    matches: Mapping[str, KeyMatch]  # canonical key of A -> match, in the order of A's file
    unused_b_keys: tuple[str, ...]  # file keys of B that no key of A matches, in B's order
    new_blocks: NewBlocks  # how the inserted blocks of A were treated

    @property
    def label(self) -> str:
        """The way the new blocks are treated, in words, with its reliability."""
        return NEW_BLOCKS_LABELS[self.new_blocks]


def merge_key_map(
    model_a: AnimaModel, model_b: AnimaModel, *, new_blocks: NewBlocks = "keep_a"
) -> MergeKeyMap:
    """The map from the keys of A to the keys of B; A must have as many blocks as B or more.

    A smaller than B is CannotRemapDown; an unknown `new_blocks` is UnknownNewBlocksMode.
    """
    if new_blocks not in get_args(NewBlocks):
        raise UnknownNewBlocksMode(
            f"{new_blocks!r} is not a way of filling the new blocks: use 'keep_a' (model A's own "
            "values) or 'from_source' (the block they were copied from, unverified on Anima)"
        )
    block_pairs = _block_matches(model_a, model_b, new_blocks)
    probe = BlockWeights(model_a.profile)
    matches: dict[str, KeyMatch] = {}
    for info in model_a.keys.values():
        key = info.canonical
        if probe.is_copied(key):
            matches[key] = KeyMatch(None)
        elif key in block_pairs:
            matches[key] = block_pairs[key]
        else:
            matches[key] = KeyMatch(model_b.file_key(key))  # llm_adapter and the like: 1:1
    used = {match.b_key for match in matches.values()}
    unused = tuple(key for key in model_b.keys if key not in used)
    return MergeKeyMap(MappingProxyType(matches), unused, new_blocks)


def _block_matches(
    model_a: AnimaModel, model_b: AnimaModel, new_blocks: NewBlocks
) -> dict[str, KeyMatch]:
    """The matches of the main-block keys of A."""
    try:
        manifest = manifest_between(model_b.block_count, model_a.block_count)
    except CannotRemapDown as exc:
        raise CannotRemapDown(
            f"model A has {model_a.block_count} blocks and model B has {model_b.block_count}: a "
            "file is never mapped down. Put the larger checkpoint first, as model A"
        ) from exc
    found: dict[str, KeyMatch] = {}
    for pair in block_key_pairs(manifest):
        if not pair.inserted:
            found[pair.dest] = KeyMatch(model_b.file_key(pair.source))
        elif new_blocks == "from_source":
            found[pair.dest] = KeyMatch(model_b.file_key(pair.source), from_source=True)
        else:
            found[pair.dest] = KeyMatch(None)
    return found

"""M1.7 review: hand-checked literal numbers, not computed with the manifests under test.

Sources of the numbers: DOCS/anima-format.md (28 -> 40: insertion 2 copies block 1 and 36 copies
block 24; 40 -> 52: 3 copies 2 and 47 copies 35) and the two JSON files of core/arch/manifests.

Composed 28 -> 52, checked by hand. Block 3 of the 52-block model copies block 2 of the 40-block
one (40 -> 52); position 2 of the 40-block model is an insertion that copies block 1 of the
28-block one (28 -> 40), so block 3 comes from 28-numbering block 1. Block 47 copies block 35 of
the 40-block model; 11 of the 12 insertions of 28 -> 40 (2, 5, 8, 11, 14, 17, 21, 24, 27, 30,
33) sit before position 35, so position 35 is old block 35 - 11 = 24: block 47 comes from block 24.

Positions of old blocks, by hand. 28 -> 40: one insertion (2) is before old block 2, so it lands
at 3; all 12 insertions are before old block 27, so it lands at 27 + 12 = 39. 40 -> 52: the 12
insertions are all before old block 39 (the last one is at 47), so it lands at 51. 28 -> 52: old
block 27 lands at 51; old block 2 lands at 3 in the 40-block numbering and then at 4, because 3
is an insertion of 40 -> 52.
"""

from pathlib import Path

import pytest

from anima_merger.core.arch import PREFIXES, AnimaModel, detect_anima
from anima_merger.core.io import read_header
from anima_merger.core.remap_merge_map import merge_key_map
from anima_merger.core.remap_weights import remap_weights
from anima_merger.core.weights import BlockWeights
from tests.synthetic import LoraFormat, write_checkpoint, write_lora
from tests.unit.conversion_helpers import stored
from tests.unit.remap_helpers import remap
from tests.unit.weights_helpers import profile_of

Q = "self_attn.q_proj"


def lora_key(fmt: str, block: int) -> str:
    """The key of the q_proj down matrix of a block, as the file formats name it."""
    if fmt == "kohya":
        return f"lora_unet_blocks_{block}_self_attn_q_proj.lora_down.weight"
    return f"diffusion_model.blocks.{block}.{Q}.lora_A.weight"


# (source blocks, target blocks, block in the source, block in the output)
MOVES = [
    (28, 40, 0, 0),
    (28, 40, 1, 1),
    (28, 40, 2, 3),
    (28, 40, 27, 39),
    (40, 52, 2, 2),
    (40, 52, 3, 4),
    (40, 52, 39, 51),
    (28, 52, 2, 4),
    (28, 52, 27, 51),
]


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
@pytest.mark.parametrize(("old", "new", "block", "lands"), MOVES)
def test_remap_lora_puts_an_old_block_where_the_hand_check_says(
    tmp_path: Path, fmt: LoraFormat, old: int, new: int, block: int, lands: int
) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=old, fmt=fmt, values="random")
    _, dest = remap(lora, "b.safetensors", new, source_blocks=old)
    names = stored(dest)
    assert lora_key(fmt, lands) in names
    if lands != block:
        # that key now belongs to the block that moved there, so the bytes are the old block's
        assert names[lora_key(fmt, lands)] == stored(lora)[lora_key(fmt, block)]


@pytest.mark.parametrize(
    ("old", "new", "block", "weight_blocks"),
    [
        (28, 40, 1, {1, 2}),  # 2 copies block 1
        (28, 40, 24, {35, 36}),  # 36 copies block 24, which sits at 35
        (40, 52, 2, {2, 3}),  # 3 copies block 2
        (40, 52, 35, {46, 47}),  # 11 insertions (3 to 43) precede it: 35 + 11 = 46; 47 copies it
        (28, 52, 1, {1, 2, 3}),  # block 3 comes from 28-numbering block 1
        (28, 52, 24, {46, 47, 48}),  # block 47 comes from block 24
    ],
)
def test_remap_weights_gives_a_block_value_to_its_place_and_to_its_copies(
    old: int, new: int, block: int, weight_blocks: set[int]
) -> None:
    weights = BlockWeights(profile_of(old), global_weight=0.0).with_block(block, 0.5)
    moved = remap_weights(weights, profile_of(new))
    got = {j for j in range(new) if moved.group_weight(f"blocks.{j}") == 0.5}
    assert got == weight_blocks


def header_model(tmp_path: Path, blocks: int, prefix: str) -> AnimaModel:
    path = write_checkpoint(tmp_path / f"m{blocks}.safetensors", blocks=blocks, prefix=prefix)
    return detect_anima(read_header(path))


@pytest.mark.parametrize(
    ("larger", "small", "new_block", "source_block"),
    [
        (40, 28, 2, 1),
        (40, 28, 36, 24),
        (52, 28, 3, 1),  # composed: 52-block 3 from 28-numbering 1
        (52, 28, 47, 24),  # composed: 52-block 47 from 28-numbering 24
        (52, 40, 3, 2),
        (52, 40, 47, 35),
    ],
)
def test_from_source_matches_an_inserted_block_with_the_block_it_copies(
    tmp_path: Path, larger: int, small: int, new_block: int, source_block: int
) -> None:
    net, diffusion = PREFIXES
    a = header_model(tmp_path, larger, net)
    b = header_model(tmp_path, small, diffusion)
    result = merge_key_map(a, b, new_blocks="from_source")
    match = result.matches[f"blocks.{new_block}.{Q}.weight"]
    assert match.b_key == f"{diffusion}blocks.{source_block}.{Q}.weight"
    assert match.from_source is True


@pytest.mark.parametrize(
    ("larger", "small", "block_a", "block_b"),
    [
        (40, 28, 3, 2),
        (40, 28, 39, 27),
        (52, 40, 4, 3),
        (52, 40, 51, 39),
        (52, 28, 4, 2),
        (52, 28, 51, 27),
    ],
)
def test_old_blocks_are_matched_with_the_block_that_lands_there(
    tmp_path: Path, larger: int, small: int, block_a: int, block_b: int
) -> None:
    net, diffusion = PREFIXES
    a = header_model(tmp_path, larger, net)
    b = header_model(tmp_path, small, diffusion)
    match = merge_key_map(a, b).matches[f"blocks.{block_a}.{Q}.weight"]
    assert match.b_key == f"{diffusion}blocks.{block_b}.{Q}.weight"
    assert match.from_source is False

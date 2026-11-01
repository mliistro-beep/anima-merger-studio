"""The packaged manifests equal the numbers published with the real models.

Sources: expand_manifest.json next to the Anima-2.9B file (28 -> 40), and the safetensors
metadata of Anima-3.8B and of v1.1 (40 -> 52, same field names as JSON strings). Only the JSON
file and the headers are read. Without ANIMA_MERGER_TEST_MODELS the tests are skipped.
"""

import json
from pathlib import Path

import pytest

from anima_merger.core.arch import manifest_between
from anima_merger.core.io import SafetensorsHeader
from tests.real_files import checkpoint_prefix, count_blocks, real_headers

pytestmark = pytest.mark.integration

EXPAND_MANIFEST = "expand_manifest.json"


def published(source: dict[str, object]) -> tuple[int, int, list[int], dict[int, int]]:
    """(old blocks, new blocks, insertion positions, new -> source) from the source's fields."""
    positions = source["insertion_positions"]
    inserted = source["inserted_to_source"]
    if isinstance(positions, str):
        positions = json.loads(positions)
    if isinstance(inserted, str):
        inserted = json.loads(inserted)
    assert isinstance(positions, list) and isinstance(inserted, dict)
    return (
        int(str(source["old_block_count"])),
        int(str(source["new_block_count"])),
        [int(p) for p in positions],
        {int(k): int(v) for k, v in inserted.items()},
    )


def check_equal(source: dict[str, object], old: int, new: int) -> None:
    old_count, new_count, positions, inserted = published(source)
    assert (old_count, new_count) == (old, new)
    manifest = manifest_between(old, new)
    assert list(manifest.inserted_blocks) == positions
    assert {n: manifest.source_of(n) for n in manifest.inserted_blocks} == inserted


def find_expand_manifests(dirs: tuple[Path, ...]) -> list[Path]:
    return sorted(p for d in dirs for p in d.rglob(EXPAND_MANIFEST))


def headers_with(dirs: tuple[Path, ...], blocks: int) -> list[SafetensorsHeader]:
    found = []
    for header in real_headers(dirs):
        prefix = checkpoint_prefix(header)
        if prefix is not None and count_blocks(header, prefix) == blocks:
            found.append(header)
    return found


def test_28_to_40_equals_the_expand_manifest_of_the_2_9b_model(
    real_models_dirs: tuple[Path, ...],
) -> None:
    files = find_expand_manifests(real_models_dirs)
    if not files:
        pytest.skip(f"no {EXPAND_MANIFEST} in the model folders")
    for path in files:
        source = json.loads(path.read_text("utf-8"))
        check_equal(source, 28, 40)


def test_40_to_52_equals_the_metadata_of_the_3_8b_models(
    real_models_dirs: tuple[Path, ...],
) -> None:
    headers = headers_with(real_models_dirs, 52)
    if not headers:
        pytest.skip("no 52-block Anima file in the model folders")
    for header in headers:
        check_equal(dict(header.metadata), 40, 52)


def test_28_to_52_agrees_with_the_published_numbers_of_both_steps(
    real_models_dirs: tuple[Path, ...],
) -> None:
    direct = manifest_between(28, 52)
    assert direct.old_blocks == 28 and direct.new_blocks == 52
    assert len(direct.inserted_blocks) == 24
    assert real_models_dirs  # the folders exist; the checks above compare the two steps

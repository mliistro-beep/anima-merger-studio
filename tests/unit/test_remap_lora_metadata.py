"""M1.7 part A: what the metadata of a remapped LoRA says, and which hashes stay true."""

import hashlib
from pathlib import Path

import pytest

from anima_merger.core.io import read_header
from anima_merger.core.remap_stamp import FROM_KEY, TO_KEY
from anima_merger.core.safety_types import Code
from tests.synthetic import LoraFormat, write_lora
from tests.unit.conversion_helpers import stored
from tests.unit.lora_convert_helpers import rewrite
from tests.unit.remap_helpers import expected_name, remap


def data_hash(path: Path) -> str:
    """SHA-256 of everything after the header: what sd-scripts calls sshs_model_hash."""
    raw = path.read_bytes()
    size = int.from_bytes(raw[:8], "little")
    return hashlib.sha256(raw[8 + size :]).hexdigest()


def metadata_of(path: Path) -> dict[str, str]:
    return dict(read_header(path).metadata)


def lora_with_hashes(path: Path, blocks: int = 28) -> Path:
    plain = write_lora(path.with_name("plain.safetensors"), blocks=blocks, values="random", seed=2)
    hashed = data_hash(plain)
    return rewrite(
        plain,
        path,
        lambda n, d, s, r: (n, d, s, r),
        {
            **metadata_of(plain),
            "sshs_model_hash": hashed,
            "modelspec.hash_sha256": "0x" + hashed,
            "sshs_legacy_hash": "deadbeef",
            "ss_note": "kept",
        },
    )


def test_metadata_is_copied_and_the_remap_is_stamped(tmp_path: Path) -> None:
    lora = lora_with_hashes(tmp_path / "a.safetensors")
    _, dest = remap(lora, "b.safetensors", 40)
    before, after = metadata_of(lora), metadata_of(dest)
    assert after[FROM_KEY] == "28"
    assert after[TO_KEY] == "40"
    assert after["ss_note"] == "kept"
    assert after["ss_network_alpha"] == before["ss_network_alpha"]
    assert after["anima_merger.remapped_source_assumed"] == "1"  # the source was guessed
    stamp_keys = (FROM_KEY, TO_KEY, "anima_merger.remapped_source_assumed")
    assert {k: v for k, v in after.items() if k not in stamp_keys} == {
        k: v for k, v in before.items() if k != "sshs_legacy_hash"
    }


def test_the_legacy_hash_is_removed_because_it_covers_the_header(tmp_path: Path) -> None:
    lora = lora_with_hashes(tmp_path / "a.safetensors")
    _, dest = remap(lora, "b.safetensors", 40)
    assert "sshs_legacy_hash" in metadata_of(lora)
    assert "sshs_legacy_hash" not in metadata_of(dest)


def test_the_data_hashes_are_kept_and_still_true(tmp_path: Path) -> None:
    lora = lora_with_hashes(tmp_path / "a.safetensors")
    _, dest = remap(lora, "b.safetensors", 52)
    after = metadata_of(dest)
    assert data_hash(dest) == data_hash(lora) == after["sshs_model_hash"]
    assert after["modelspec.hash_sha256"] == "0x" + data_hash(dest)


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
def test_remapping_again_keeps_the_first_source_in_the_stamp(
    tmp_path: Path, fmt: LoraFormat
) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=28, fmt=fmt)
    _, middle = remap(lora, "m.safetensors", 40)
    _, dest = remap(middle, "b.safetensors", 52)
    assert (metadata_of(dest)[FROM_KEY], metadata_of(dest)[TO_KEY]) == ("28", "52")


def test_a_damaged_stamp_is_replaced_and_reported(tmp_path: Path) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=28, metadata={FROM_KEY: "x", TO_KEY: "40"})
    result, dest = remap(lora, "b.safetensors", 40)
    assert any("stamp" in w and "unreadable" in w for w in result.warnings)
    assert Code.REMAP_STAMP_UNREADABLE in {finding.code for finding in result.findings}
    assert (metadata_of(dest)[FROM_KEY], metadata_of(dest)[TO_KEY]) == ("28", "40")


def partial(source: Path, dest: Path, last_block: int) -> Path:
    """The same LoRA keeping only the modules of blocks 0 to `last_block`."""

    def keep(name: str, dtype: str, shape: tuple[int, ...], raw: bytes):  # type: ignore[no-untyped-def]
        import re

        found = re.search(r"blocks[._](\d+)[._]", name)
        return (name, dtype, shape, raw) if found and int(found.group(1)) <= last_block else None

    return rewrite(source, dest, keep)


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
def test_the_stamp_tells_a_low_block_lora_its_real_generation(
    tmp_path: Path, fmt: LoraFormat
) -> None:
    full = write_lora(tmp_path / "full.safetensors", blocks=28, fmt=fmt, values="random")
    low = partial(full, tmp_path / "low.safetensors", 5)
    _, middle = remap(low, "mid.safetensors", 40)  # blocks 0-5 land in 0-7: looks like 28 blocks
    result, via = remap(middle, "via.safetensors", 52)
    _, direct = remap(low, "direct.safetensors", 52)
    assert result.source_blocks == 40  # from the stamp, not from the blocks
    assert stored(via) == stored(direct)
    assert metadata_of(via) == metadata_of(direct)


def test_a_source_below_the_stamped_generation_is_not_refused(tmp_path: Path) -> None:
    # The stamp is only a default: the source given wins (see test_remap_lora_stamp.py).
    full = write_lora(tmp_path / "full.safetensors", blocks=28)
    low = partial(full, tmp_path / "low.safetensors", 5)
    _, middle = remap(low, "mid.safetensors", 40)
    result, _ = remap(middle, "b.safetensors", 52, source_blocks=28)
    assert result.source_blocks == 28


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
@pytest.mark.parametrize("modules", ["standard", "with_adaln"])
def test_28_to_40_to_52_equals_28_to_52(tmp_path: Path, fmt: LoraFormat, modules: str) -> None:
    lora = write_lora(
        tmp_path / "a.safetensors",
        blocks=28,
        fmt=fmt,
        modules=modules,  # type: ignore[arg-type]
        text_encoder=fmt == "kohya",
        values="random",
        seed=9,
        dtype="BF16",
        metadata={"ss_note": "n", "sshs_legacy_hash": "00"},
    )
    _, middle = remap(lora, "m.safetensors", 40)
    _, chained = remap(middle, "c.safetensors", 52)
    _, direct = remap(lora, "d.safetensors", 52)

    assert stored(chained) == stored(direct)  # names, order, dtypes, shapes, bytes
    assert list(stored(direct)) == [expected_name(k, 28, 52) for k in stored(lora)]
    assert metadata_of(chained) == metadata_of(direct)
    assert read_header(chained).header_size == read_header(direct).header_size

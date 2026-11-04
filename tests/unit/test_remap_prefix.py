"""M1.7 part B: convert_checkpoint_prefix turns net. into model.diffusion_model. and back."""

import dataclasses
import hashlib
from pathlib import Path

import pytest

from anima_merger.core.arch import PREFIXES, LoraNotCheckpoint, detect_anima
from anima_merger.core.atomic_file import SafeWriteError
from anima_merger.core.io import ScaledFp8File, read_header
from anima_merger.core.jobs import Cancelled
from anima_merger.core.remap_checkpoint import PrefixResult, convert_checkpoint_prefix
from anima_merger.core.remap_errors import NothingToRemap, UnknownPrefix
from tests.st_files import write_safetensors
from tests.synthetic import PREFIX_AESTHETIC, PREFIX_BASE, write_checkpoint, write_lora
from tests.unit.conversion_helpers import names_in_dir, reference_tensors, stored
from tests.unit.remap_helpers import checkpoint_with_connector

NET, DIFFUSION = PREFIXES


def convert(source: Path, name: str, prefix: str, **options: object) -> tuple[PrefixResult, Path]:
    dest = source.parent / name
    result = convert_checkpoint_prefix(
        read_header(source),
        dest,
        prefix,
        protected=[source],
        **options,  # type: ignore[arg-type]
    )
    return result, dest


def swap(key: str, old: str, new: str) -> str:
    assert key.startswith(old)
    return new + key[len(old) :]


@pytest.mark.parametrize("blocks", [28, 40, 52])
@pytest.mark.parametrize(("old", "new"), [(NET, DIFFUSION), (DIFFUSION, NET)])
def test_only_the_prefix_changes(tmp_path: Path, blocks: int, old: str, new: str) -> None:
    source = write_checkpoint(
        tmp_path / "a.safetensors", blocks=blocks, prefix=old, values="random", seed=3
    )
    result, dest = convert(source, "b.safetensors", new)
    before, after = stored(source), stored(dest)
    assert list(after) == [swap(key, old, new) for key in before]
    assert list(after.values()) == list(before.values())
    model = detect_anima(read_header(dest))
    assert model.prefix == new
    assert model.block_count == blocks
    assert (result.source_prefix, result.target_prefix, result.path) == (old, new, dest)
    assert result.warnings == ()


def test_the_semantic_connector_and_the_buffers_are_renamed_with_everything_else(
    tmp_path: Path,
) -> None:
    source = checkpoint_with_connector(tmp_path / "a.safetensors")
    _, dest = convert(source, "b.safetensors", DIFFUSION)
    before, after = stored(source), stored(dest)
    assert {k for k in after if "anima_v2_connector" in k} == {
        swap(k, NET, DIFFUSION) for k in before if "anima_v2_connector" in k
    }
    assert any("pos_embedder" in k for k in after)
    assert list(after.values()) == list(before.values())
    model = detect_anima(read_header(dest))
    assert model.variant is not None
    assert not any(not key.startswith(DIFFUSION) for key in after)


def test_a_round_trip_gives_the_same_tensors_and_metadata_but_the_legacy_hash(
    tmp_path: Path,
) -> None:
    source = checkpoint_with_connector(
        tmp_path / "a.safetensors", metadata={"note": "x", "sshs_legacy_hash": "ab"}
    )
    _, middle = convert(source, "m.safetensors", DIFFUSION)
    _, back = convert(middle, "c.safetensors", NET)
    assert stored(back) == stored(source)
    assert dict(read_header(back).metadata) == {"note": "x"}


def test_metadata_is_kept_the_legacy_hash_goes_and_the_data_hashes_stay_true(
    tmp_path: Path,
) -> None:
    plain = write_checkpoint(tmp_path / "p.safetensors", blocks=28, values="random")
    raw = plain.read_bytes()
    digest = hashlib.sha256(raw[8 + int.from_bytes(raw[:8], "little") :]).hexdigest()
    meta = {"sshs_model_hash": digest, "modelspec.hash_sha256": "0x" + digest, "n": "1"}
    source = write_checkpoint(
        tmp_path / "a.safetensors",
        blocks=28,
        values="random",
        metadata=meta | {"sshs_legacy_hash": "1"},
    )
    _, dest = convert(source, "b.safetensors", DIFFUSION)
    assert dict(read_header(dest).metadata) == meta
    raw = dest.read_bytes()
    assert hashlib.sha256(raw[8 + int.from_bytes(raw[:8], "little") :]).hexdigest() == digest


def test_the_prefix_the_file_has_is_refused_as_nothing_to_do(tmp_path: Path) -> None:
    source = write_checkpoint(tmp_path / "a.safetensors", blocks=28, prefix=PREFIX_AESTHETIC)
    with pytest.raises(NothingToRemap, match="nothing to do"):
        convert(source, "b.safetensors", DIFFUSION)
    assert names_in_dir(tmp_path) == ["a.safetensors"]


@pytest.mark.parametrize("prefix", ["", "net", "unet.", "net.\x00"])
def test_a_prefix_the_app_does_not_write_is_refused(tmp_path: Path, prefix: str) -> None:
    source = write_checkpoint(tmp_path / "a.safetensors", blocks=28)
    with pytest.raises(UnknownPrefix, match="model.diffusion_model."):
        convert(source, "b.safetensors", prefix)
    assert names_in_dir(tmp_path) == ["a.safetensors"]


def test_a_scaled_fp8_file_is_refused_before_anything_else(tmp_path: Path) -> None:
    source = write_safetensors(
        tmp_path / "s.safetensors", {"w": ("F8_E4M3", (2,)), "scaled_fp8": ("U8", (3,))}
    )
    with pytest.raises(ScaledFp8File):
        convert(source, "b.safetensors", DIFFUSION)
    assert names_in_dir(tmp_path) == ["s.safetensors"]


def test_a_lora_is_not_a_checkpoint(tmp_path: Path) -> None:
    source = write_lora(tmp_path / "l.safetensors", blocks=28)
    with pytest.raises(LoraNotCheckpoint):
        convert(source, "b.safetensors", DIFFUSION)
    assert names_in_dir(tmp_path) == ["l.safetensors"]


def test_the_reference_library_reads_the_output_and_the_result_is_immutable(
    tmp_path: Path,
) -> None:
    source = write_checkpoint(tmp_path / "a.safetensors", blocks=28, values="random")
    result, dest = convert(source, "b.safetensors", DIFFUSION)
    assert set(reference_tensors(dest)) == set(stored(dest))
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.warnings = ()  # type: ignore[misc]


def test_jobs_progress_cancel_existing_destination_and_source_failure(tmp_path: Path) -> None:
    source = write_checkpoint(tmp_path / "a.safetensors", blocks=28, values="random")
    calls: list[tuple[int, int]] = []
    _, dest = convert(
        source, "b.safetensors", DIFFUSION, progress=lambda d, t: calls.append((d, t))
    )
    assert calls and calls[-1][0] == calls[-1][1] > 0
    with pytest.raises(Cancelled):
        convert(source, "c.safetensors", DIFFUSION, cancel=lambda: True)
    with pytest.raises(SafeWriteError):
        convert(source, dest.name, DIFFUSION)
    with pytest.raises(SafeWriteError):
        convert_checkpoint_prefix(read_header(source), source, DIFFUSION, protected=[])
    assert names_in_dir(tmp_path) == ["a.safetensors", "b.safetensors"]
    header = read_header(source)
    source.write_bytes(source.read_bytes()[:-50])
    with pytest.raises(Exception, match="changed"):
        convert_checkpoint_prefix(header, tmp_path / "d.safetensors", DIFFUSION, protected=[source])
    assert names_in_dir(tmp_path) == ["a.safetensors", "b.safetensors"]


def test_the_default_prefix_constant_is_the_first_prefix() -> None:
    assert PREFIX_BASE == NET

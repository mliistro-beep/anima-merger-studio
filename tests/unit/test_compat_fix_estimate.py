"""The size of the file a real run writes, worked out from the headers alone."""

from pathlib import Path
from typing import Any

import pytest

from anima_merger.core import compat_fix
from anima_merger.core.compat_fix import check_compat_fix, estimate_compat_fix_bytes
from anima_merger.core.io import read_header
from anima_merger.core.lora_merge_request import MetadataMode
from anima_merger.core.precision import Precision
from tests.st_files import write_safetensors
from tests.unit.compat_cli_helpers import tagged_metadata
from tests.unit.compat_fix_helpers import first_blocks, fix_request, run_fix, tensors_of, two_loras
from tests.unit.compat_helpers import factors_lora, random_fn
from tests.unit.lora_extract_helpers import encode

DTYPES = ("F16", "BF16", "F32")


def retyped(source: Path, name: str, dtypes: tuple[str, ...]) -> Path:
    """A copy of `source` whose tensors are stored in the `dtypes`, one after the other."""
    tensors = {k: v for k, v in tensors_of(source).items() if k != "__metadata__"}
    chosen = {key: dtypes[n % len(dtypes)] for n, key in enumerate(tensors)}
    return write_safetensors(
        source.with_name(name),
        {key: (chosen[key], tuple(t.shape)) for key, t in tensors.items()},
        None,
        data={key: encode(t, chosen[key]) for key, t in tensors.items()},
    )


@pytest.fixture
def forbid_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> object:
        raise AssertionError("a factor was read or a file was hashed")

    monkeypatch.setattr(compat_fix, "fixed_tensors", refuse)
    monkeypatch.setattr(compat_fix, "hash_files", refuse)


def real_size(folder: Path, reference: Path, fix: Path, **options: Any) -> int:
    return run_fix(folder, reference, fix, **options)[1].stat().st_size


def test_the_estimate_of_a_lora_with_mixed_stored_types_is_the_real_size(tmp_path: Path) -> None:
    ref, fix = two_loras(tmp_path, only=first_blocks(3), alpha=4.0)
    mixed = retyped(fix, "mixed.safetensors", DTYPES)
    assert len({info.dtype for info in read_header(mixed).tensors.values()}) == 3
    estimate = estimate_compat_fix_bytes(fix_request(ref, mixed))
    assert estimate == real_size(tmp_path, ref, mixed)


@pytest.mark.parametrize("target", [Precision.FP32, Precision.BF16, Precision.FP16])
def test_the_estimate_of_a_half_precision_lora_converted_is_the_real_size(
    tmp_path: Path, target: Precision
) -> None:
    ref, fix = two_loras(tmp_path, only=first_blocks(3), alpha=4.0)
    half = retyped(fix, "half.safetensors", ("F16",))
    estimate = estimate_compat_fix_bytes(fix_request(ref, half, precision=target))
    assert estimate == real_size(tmp_path, ref, half, precision=target)


@pytest.mark.parametrize("mode", list(MetadataMode))
def test_the_estimate_counts_the_recipe_and_the_metadata_of_every_mode(
    tmp_path: Path, mode: MetadataMode
) -> None:
    meta = tagged_metadata("zed")
    ref = factors_lora(
        tmp_path, "ref.safetensors", random_fn(1), only=first_blocks(3), metadata=meta
    )
    fix = factors_lora(
        tmp_path,
        "fix.safetensors",
        random_fn(2),
        only=first_blocks(3),
        metadata={**meta, "ss_note": "x" * 3000},
    )
    estimate = estimate_compat_fix_bytes(fix_request(ref, fix, metadata=mode))
    assert estimate == real_size(tmp_path, ref, fix, metadata=mode)


def test_the_estimate_is_the_real_size_without_hashes_too(tmp_path: Path) -> None:
    ref, fix = two_loras(tmp_path, only=first_blocks(3))
    estimate = estimate_compat_fix_bytes(fix_request(ref, fix, hash_sources=False))
    assert estimate == real_size(tmp_path, ref, fix, hash_sources=False)


def test_the_estimate_is_what_the_check_reports(tmp_path: Path) -> None:
    ref, fix = two_loras(tmp_path, only=first_blocks(3))
    request = fix_request(ref, fix, metadata=MetadataMode.ALL)
    assert estimate_compat_fix_bytes(request) == check_compat_fix(request).estimated_bytes


def test_the_estimate_reads_no_factor_and_hashes_nothing(
    tmp_path: Path, forbid_reading: None
) -> None:
    ref, fix = two_loras(tmp_path, only=first_blocks(3))
    assert estimate_compat_fix_bytes(fix_request(ref, fix)) > 0


def test_the_estimate_with_a_destination_checks_nothing_on_disk(tmp_path: Path) -> None:
    ref, fix = two_loras(tmp_path, only=first_blocks(3))
    request = fix_request(ref, fix)
    assert estimate_compat_fix_bytes(request, tmp_path / "x.safetensors") == (
        estimate_compat_fix_bytes(request)
    )
    assert not (tmp_path / "x.safetensors").exists()

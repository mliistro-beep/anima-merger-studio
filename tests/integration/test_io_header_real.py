from pathlib import Path

import pytest

from anima_merger.core.io import MAX_HEADER_BYTES, MAX_RANK, MAX_TENSORS, read_header
from tests.real_files import safetensors_files

pytestmark = pytest.mark.integration


def test_every_real_header_parses(real_models_dirs: tuple[Path, ...]) -> None:
    files = safetensors_files(real_models_dirs)
    assert files, "no .safetensors file found in ANIMA_MERGER_TEST_MODELS"
    failures: list[str] = []
    for path in files:
        try:
            header = read_header(path)
        except ValueError as exc:
            failures.append(str(exc))
            continue
        assert header.file_size == path.stat().st_size
        assert all(t.nbytes >= 0 for t in header.tensors.values())
        # The limits must keep a wide margin over what real files need.
        assert header.header_size * 10 <= MAX_HEADER_BYTES, path
        assert len(header.tensors) * 10 <= MAX_TENSORS, path
        # Rank: real files go up to 5 (3D convolutions of vision encoders), so a margin of
        # two dimensions instead of a factor.
        assert all(len(t.shape) + 2 <= MAX_RANK for t in header.tensors.values()), path
    assert not failures, f"{len(failures)} of {len(files)} files failed:\n" + "\n".join(failures)

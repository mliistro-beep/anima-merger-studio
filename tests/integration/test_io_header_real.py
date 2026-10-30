from pathlib import Path

import pytest

from anima_merger.core.io import MAX_HEADER_BYTES, MAX_RANK, MAX_TENSORS, read_header

pytestmark = pytest.mark.integration


def test_every_real_header_parses(real_models_dirs: tuple[Path, ...]) -> None:
    files = sorted({p for d in real_models_dirs for p in d.rglob("*.safetensors") if p.is_file()})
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
        assert all(len(t.shape) * 2 <= MAX_RANK for t in header.tensors.values()), path
    assert not failures, f"{len(failures)} of {len(files)} files failed:\n" + "\n".join(failures)

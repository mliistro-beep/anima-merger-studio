"""The advice for an existing destination: models are never overwritten, a CSV may be."""

from pathlib import Path

import pytest

from anima_merger.core.atomic_file import exists_error
from anima_merger.core.inspect import check_csv_destination
from anima_merger.core.safe_write import SafeWriteError


def test_a_model_file_is_never_offered_for_overwriting(tmp_path: Path) -> None:
    for name in ("m.safetensors", "M.SAFETENSORS"):
        text = str(exists_error(tmp_path / name))
        assert "Choose another name: models are never overwritten" in text
        assert "allow overwriting" not in text


def test_a_csv_keeps_its_wording_because_it_has_an_overwrite_option(tmp_path: Path) -> None:
    (tmp_path / "t.csv").write_text("x")
    with pytest.raises(SafeWriteError, match="Choose another name or allow overwriting it"):
        check_csv_destination(tmp_path / "t.csv", overwrite=False)

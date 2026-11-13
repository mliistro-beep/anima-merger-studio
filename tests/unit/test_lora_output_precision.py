"""The default output precision shared by the LoRA merge and the conflict fix."""

from pathlib import Path

import pytest

from anima_merger.core.lora_merge_errors import UnsupportedStoredType
from anima_merger.core.lora_merge_prepare import prepare_merge
from anima_merger.core.lora_output_precision import stored_precision
from anima_merger.core.precision import Precision
from tests.st_files import write_safetensors
from tests.synthetic import lora_layout
from tests.unit.lora_merge_helpers import entry, make_lora, request_for


def prepared(path: Path):  # type: ignore[no-untyped-def]
    return prepare_merge(request_for([entry(path)])).loras[0]


@pytest.mark.parametrize(
    ("dtype", "want"),
    [("F32", Precision.FP32), ("BF16", Precision.BF16), ("F16", Precision.FP16)],
)
def test_the_default_is_the_type_the_lora_is_stored_in(
    tmp_path: Path, dtype: str, want: Precision
) -> None:
    lora = prepared(make_lora(tmp_path, dtype=dtype))
    assert stored_precision(None, lora, "merge") is want


def test_a_precision_asked_for_wins(tmp_path: Path) -> None:
    lora = prepared(make_lora(tmp_path, dtype="BF16"))
    assert stored_precision(Precision.FP16, lora, "merge") is Precision.FP16


def test_a_type_that_cannot_be_written_back_names_the_operation_and_says_what_to_do(
    tmp_path: Path,
) -> None:
    layout = lora_layout(28, modules="standard")
    wide = write_safetensors(tmp_path / "w.safetensors", {k: ("F64", s) for k, s in layout.items()})
    for operation in ("merge", "fix"):
        with pytest.raises(UnsupportedStoredType, match=f"a type the {operation} cannot") as caught:
            stored_precision(None, prepared(wide), operation)
        assert "F64" in str(caught.value) and "Choose an output precision" in str(caught.value)

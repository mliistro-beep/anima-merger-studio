"""open_tensors on real LoRAs: every tensor of one file per kind comes back as finite float32.

Files are found through ANIMA_MERGER_TEST_MODELS and classified from their headers
(tests/real_files.py). The smallest file of each kind is read, to keep the run short. When the
variable is set, a kind of file that is missing is a failure, not a skip.
"""

from pathlib import Path

import pytest
import torch

from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.io_tensor_data import open_tensors
from tests.real_files import lora_spec, real_headers

pytestmark = pytest.mark.integration

KINDS = ("kohya standard", "kohya with_adaln", "peft")


def kind_of(header: SafetensorsHeader) -> str | None:
    spec = lora_spec(header)
    if spec is None:
        return None
    return "peft" if spec.fmt == "peft" else f"kohya {spec.modules}"


def smallest_of_kind(dirs: tuple[Path, ...], kind: str) -> SafetensorsHeader:
    found = [h for h in real_headers(dirs) if kind_of(h) == kind]
    assert found, f"no real LoRA of kind {kind!r} found in the test folders"
    return min(found, key=lambda h: h.file_size)


@pytest.mark.parametrize("kind", KINDS)
def test_every_tensor_of_a_real_lora_is_read(real_models_dirs: tuple[Path, ...], kind: str) -> None:
    header = smallest_of_kind(real_models_dirs, kind)
    with open_tensors(header) as reader:
        for key, info in header.tensors.items():
            tensor = reader.read(key)
            assert tensor.dtype == torch.float32, key
            assert tuple(tensor.shape) == info.shape, key
            assert bool(torch.isfinite(tensor).all()), key

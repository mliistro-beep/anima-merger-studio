"""M1.7: the errors of the remap operations."""

import pytest

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.remap_errors import (
    CheckpointRemapNotSupported,
    InvalidSourceGeneration,
    KeyCollision,
    LoraNotRemappable,
    NothingToRemap,
    RemapError,
    UnknownNewBlocksMode,
    UnknownPrefix,
)


@pytest.mark.parametrize(
    "error",
    [
        NothingToRemap,
        InvalidSourceGeneration,
        LoraNotRemappable,
        UnknownPrefix,
        CheckpointRemapNotSupported,
        KeyCollision,
        UnknownNewBlocksMode,
    ],
)
def test_every_remap_error_derives_from_the_common_base(error: type[Exception]) -> None:
    assert issubclass(error, RemapError)
    assert issubclass(RemapError, AnimaMergerError)

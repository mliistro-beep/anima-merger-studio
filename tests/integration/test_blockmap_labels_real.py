"""The real labels file of the developer (read only): it validates and covers its folders.

The file is ~/.cache/anima-merger-dev/lora-labels.csv; without it the test is skipped. Only file
names are listed, no model is opened.
"""

import os
from pathlib import Path

import pytest

from anima_merger.core.blockmap import label_for, read_labels
from anima_merger.core.blockmap.labels import LABEL_TYPES
from tests.real_files import safetensors_files

pytestmark = pytest.mark.integration

LABELS_FILE = Path(os.path.expanduser("~/.cache/anima-merger-dev/lora-labels.csv"))


def test_the_real_labels_file_is_valid_and_labels_every_lora_under_its_folders() -> None:
    if not LABELS_FILE.is_file():
        pytest.skip(f"{LABELS_FILE} does not exist")
    labels = read_labels(LABELS_FILE)
    assert labels.rows, "the labels file has no rows"
    assert len(labels.sha256) == 64
    assert {row.type for row in labels.rows} <= set(LABEL_TYPES)
    folders = [row.path for row in labels.rows if row.path.is_dir()]
    assert folders, "none of the labeled folders exists on this machine"
    listed = safetensors_files(tuple(folders))
    assert listed, "the labeled folders hold no .safetensors file"
    unlabeled = [p for p in listed if label_for(labels, p) is None]
    assert unlabeled == []
    for path in listed:
        row = label_for(labels, path)
        assert row is not None and row.path in path.parents

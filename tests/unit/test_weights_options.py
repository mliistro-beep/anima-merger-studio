"""The weights of a merge from the options of the command line (`merge` and `generate`)."""

from pathlib import Path

import pytest

from anima_merger.core.arch import ArchProfile, detect_anima
from anima_merger.core.io import read_header
from anima_merger.core.weights_options import DEFAULT_GLOBAL_WEIGHT, build_weights
from anima_merger.core.weights_presets import preset_weights, random_weights
from anima_merger.core.weights_text import parse_weights
from tests.synthetic import write_checkpoint


@pytest.fixture
def profile(tmp_path: Path) -> ArchProfile:
    return detect_anima(
        read_header(write_checkpoint(tmp_path / "a.safetensors", blocks=28))
    ).profile


def test_the_text_is_parsed(profile: ArchProfile) -> None:
    built = build_weights(profile, weights="global=0.3")
    assert built == parse_weights(profile, "global=0.3")


def test_nothing_given_is_the_automatic_default(profile: ArchProfile) -> None:
    assert build_weights(profile) == parse_weights(profile, DEFAULT_GLOBAL_WEIGHT)


def test_a_preset_takes_its_bounds(profile: ArchProfile) -> None:
    built = build_weights(profile, preset="ramp_up", low=0.2, high=0.8)
    assert built == preset_weights(profile, "ramp_up", low=0.2, high=0.8)


def test_a_random_seed_takes_its_bounds_and_missing_bounds_are_left_to_the_core(
    profile: ArchProfile,
) -> None:
    assert build_weights(profile, random_seed=4, high=0.5) == random_weights(profile, 4, high=0.5)
    assert build_weights(profile, random_seed=4) == random_weights(profile, 4)


def test_the_preset_wins_over_the_random_seed_as_in_merge(profile: ArchProfile) -> None:
    assert build_weights(profile, preset="flat", random_seed=1) == preset_weights(profile, "flat")

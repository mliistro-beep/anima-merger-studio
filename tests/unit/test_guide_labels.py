"""The mapping between the guide labels, the core labels and the text shown to the user."""

import subprocess
import sys
from typing import get_args

import pytest

from anima_merger.core.methods_registry import Reliability as CoreReliability
from anima_merger.guide import (
    Reliability,
    UnknownGuideLanguage,
    available_languages,
    core_reliability,
    from_core_reliability,
    load_guide,
    reliability_text,
)

_LABELS = get_args(Reliability)


def test_every_guide_label_maps_to_a_distinct_core_label() -> None:
    mapped = {label: core_reliability(label) for label in _LABELS}

    assert set(mapped.values()) == set(get_args(CoreReliability))
    assert len(set(mapped.values())) == len(_LABELS)


def test_da_verificare_is_the_core_wording() -> None:
    assert core_reliability("da_verificare") == "da verificare su Anima"
    assert core_reliability("certo") == "certo"
    assert core_reliability("probabile") == "probabile"


@pytest.mark.parametrize("label", _LABELS)
def test_core_label_maps_back(label: Reliability) -> None:
    assert from_core_reliability(core_reliability(label)) == label


@pytest.mark.parametrize("language", available_languages())
def test_every_language_shows_every_label(language: str) -> None:
    for label in _LABELS:
        assert reliability_text(language, label).strip()


def test_italian_and_english_show_the_wording_of_the_command_line() -> None:
    for language in ("it", "en"):
        assert reliability_text(language, "da_verificare") == "da verificare su Anima"
        assert reliability_text(language, "certo") == "certo"
        assert reliability_text(language, "probabile") == "probabile"


def test_a_language_without_texts_is_unknown_not_a_fallback() -> None:
    with pytest.raises(UnknownGuideLanguage, match="'fr'"):
        reliability_text("fr", "certo")


def test_a_guide_shows_its_own_language() -> None:
    assert load_guide("it").label("da_verificare") == "da verificare su Anima"


def test_the_guide_does_not_import_qt() -> None:
    code = (
        "import sys, anima_merger.guide as g; g.load_guide('it'); "
        "raise SystemExit(any(name.startswith(('PySide', 'PyQt')) for name in sys.modules))"
    )

    result = subprocess.run([sys.executable, "-I", "-c", code], check=False)  # noqa: S603

    assert result.returncode == 0

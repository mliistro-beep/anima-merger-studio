"""`or_list`: values read aloud in the language of the app."""

import pytest

from anima_merger.i18n import set_language
from anima_merger.viewmodel.listing import or_list


@pytest.mark.parametrize(
    ("items", "english", "italian"),
    [
        ([], "", ""),
        ([28], "28", "28"),
        ([28, 40], "28 or 40", "28 o 40"),
        ([28, 40, 52], "28, 40 or 52", "28, 40 o 52"),
    ],
)
def test_a_list_is_joined_with_the_word_or_of_the_language(
    items: list[int], english: str, italian: str
) -> None:
    assert or_list(items) == english

    set_language("it")

    assert or_list(items) == italian

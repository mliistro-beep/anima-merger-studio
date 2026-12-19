"""The user manual (DOCS/manual) explains the options each page of the real window shows."""

from pathlib import Path

from anima_merger.guide import load_guide
from anima_merger.guide.manual import MANUAL_LANGUAGES, pages_out_of_date
from anima_merger.ui.manual_keys import page_help_keys
from anima_merger.ui.pages import PAGE_KEYS

from .conftest import MakeWindow

MANUAL = Path(__file__).resolve().parents[2] / "DOCS" / "manual"


def test_the_manual_matches_the_option_cards_of_every_page(make_window: MakeWindow) -> None:
    keys_by_page = page_help_keys(make_window())

    out_of_date = pages_out_of_date(MANUAL, keys_by_page)

    assert not out_of_date, (
        "the manual no longer matches the cards of the window: run "
        "'.venv/bin/python tools/manual.py' and commit the pages it writes: "
        + ", ".join(str(path.relative_to(MANUAL)) for path in out_of_date)
    )


def test_every_page_of_the_window_has_a_page_in_the_manual() -> None:
    for language in MANUAL_LANGUAGES:
        missing = [key for key in PAGE_KEYS if not (MANUAL / language / f"{key}.md").is_file()]

        assert not missing, f"pages missing in DOCS/manual/{language}: {missing}"


def test_the_keys_of_a_page_are_in_the_order_of_its_form(make_window: MakeWindow) -> None:
    keys = page_help_keys(make_window())["merge"]
    guide = load_guide("en")

    options = [key for key in keys if guide.card(key).kind == "option"]

    assert options.index("merge.models") < options.index("merge.method")
    assert options.index("merge.method") < options.index("merge.weights")


def test_the_analysis_page_gives_the_cards_of_its_compare_mode_too(
    make_window: MakeWindow,
) -> None:
    keys = page_help_keys(make_window())["analysis"]

    assert {"analyze.json", "compare.a", "compare.json"} <= set(keys)
    assert len(keys) == len(set(keys))

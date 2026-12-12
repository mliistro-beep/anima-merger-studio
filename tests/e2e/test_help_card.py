"""The ? button and the card it opens."""

from PySide6.QtWidgets import QLabel
from pytestqt.qtbot import QtBot

from anima_merger.guide import load_guide
from anima_merger.guide.present import SECTION_HEADINGS
from anima_merger.ui.widgets.help_card import HelpButton

from .helpers import label_texts


def open_card(qtbot: QtBot, key: str, language: str) -> tuple[HelpButton, list[str]]:
    button = HelpButton(key, lambda: language)
    qtbot.addWidget(button)
    button.show()
    button.click()
    assert button.dialog is not None
    return button, label_texts(button.dialog)


def test_the_button_is_small_and_says_what_it_is_for(qtbot: QtBot) -> None:
    button = HelpButton("merge.method", lambda: "en")
    qtbot.addWidget(button)

    assert button.text() == "?"
    assert button.accessibleName() == "Explain this option"
    assert "explanation" in button.toolTip()


def test_a_click_opens_the_card_in_english(qtbot: QtBot) -> None:
    guide = load_guide("en")
    card = guide.option_card("merge", "method")

    button, texts = open_card(qtbot, "merge.method", "en")

    assert button.dialog is not None and button.dialog.isVisible()
    assert card.title in texts
    assert card.what in texts and card.effect in texts
    assert card.when in texts
    assert guide.label(card.reliability) in texts
    assert SECTION_HEADINGS["en"]["what"] in texts
    button.dialog.close()


def test_a_click_opens_the_card_in_italian(qtbot: QtBot) -> None:
    card = load_guide("it").option_card("merge", "method")

    button, texts = open_card(qtbot, "merge.method", "it")

    assert card.title in texts and card.what in texts
    assert SECTION_HEADINGS["it"]["what"] in texts
    assert button.dialog is not None
    button.dialog.close()


def test_the_values_of_an_option_are_listed_with_their_labels(qtbot: QtBot) -> None:
    guide = load_guide("en")
    card = guide.option_card("merge", "method")
    assert card.values

    button, texts = open_card(qtbot, "merge.method", "en")

    joined = "\n".join(texts)
    for item in card.values:
        assert item.name in joined
        assert item.text in joined
    assert button.dialog is not None
    button.dialog.close()


def test_a_missing_key_shows_a_clear_message_and_does_not_crash(qtbot: QtBot) -> None:
    button, texts = open_card(qtbot, "merge.nothing-like-this", "en")

    assert any("no explanation" in text for text in texts)
    assert button.dialog is not None and button.dialog.isVisible()
    button.dialog.close()


def test_an_unknown_language_shows_a_message(qtbot: QtBot) -> None:
    button, texts = open_card(qtbot, "merge.method", "xx")

    assert any("xx" in text for text in texts)
    assert button.dialog is not None
    button.dialog.close()


def test_the_language_is_read_when_the_card_opens(qtbot: QtBot) -> None:
    language = ["en"]
    button = HelpButton("merge.method", lambda: language[0])
    qtbot.addWidget(button)
    button.click()
    assert button.dialog is not None
    first = label_texts(button.dialog)
    button.dialog.close()

    language[0] = "it"
    button.click()

    assert button.dialog is not None
    assert label_texts(button.dialog) != first
    button.dialog.close()


def test_the_texts_are_plain_not_markup(qtbot: QtBot) -> None:
    button, _ = open_card(qtbot, "merge.method", "en")

    assert button.dialog is not None
    labels = button.dialog.findChildren(QLabel)
    assert labels
    assert all(label.textFormat().name == "PlainText" for label in labels)
    button.dialog.close()


def test_the_dialog_goes_away_when_closed(qtbot: QtBot) -> None:
    button, _ = open_card(qtbot, "merge.method", "en")
    assert button.dialog is not None

    button.dialog.close()
    qtbot.waitUntil(lambda: button.dialog is None)


def test_a_card_deleted_behind_the_buttons_back_does_not_break_the_next_click(
    qtbot: QtBot,
) -> None:
    import shiboken6

    button, _ = open_card(qtbot, "merge.method", "en")
    assert button.dialog is not None

    shiboken6.delete(button.dialog)  # for example its owner window was destroyed
    button.click()

    assert button.dialog is not None and shiboken6.isValid(button.dialog)
    button.dialog.close()


def test_the_card_of_an_option_names_the_option_of_the_command_line(qtbot: QtBot) -> None:
    button, texts = open_card(qtbot, "merge.method", "it")

    assert texts[1] == f"{SECTION_HEADINGS['it']['command_line']}: --method"
    assert button.dialog is not None
    button.dialog.close()


def test_a_limit_card_has_no_command_line(qtbot: QtBot) -> None:
    key = load_guide("en").cards_of("merge", "limit")[0].key

    button, texts = open_card(qtbot, key, "en")

    assert not any(text.startswith(SECTION_HEADINGS["en"]["command_line"]) for text in texts)
    assert button.dialog is not None
    button.dialog.close()

"""The reference part of the user manual, written from the option cards of the guide."""

from pathlib import Path

import pytest

from anima_merger.guide import Card, CardValue, Guide, load_guide
from anima_merger.guide.manual import (
    MANUAL_END,
    MANUAL_LANGUAGES,
    MANUAL_START,
    MODE_TITLES,
    ManualError,
    escape_markdown,
    pages_out_of_date,
    render_options,
    splice_generated,
)
from anima_merger.guide.present import SECTION_HEADINGS


def _option(key: str, title: str, **extra: object) -> Card:
    fields: dict[str, object] = {
        "key": key,
        "kind": "option",
        "title": title,
        "what": f"What {title} does.",
        "effect": f"Effect of {title}.",
        "when": f"When to use {title}.",
        "reliability": "certo",
    }
    fields.update(extra)
    return Card.model_validate(fields)


def _guide(*cards: Card, language: str = "en") -> Guide:
    return Guide(language, {card.key: card for card in cards})


# -- escape_markdown ----------------------------------------------------------------------------


def test_escape_markdown_escapes_the_characters_that_markdown_reads() -> None:
    assert escape_markdown("lora_te_* <b> [x] `c` # a\\b") == (
        "lora\\_te\\_\\* \\<b\\> \\[x\\] \\`c\\` \\# a\\\\b"
    )


def test_escape_markdown_keeps_a_line_break_as_a_hard_break() -> None:
    assert escape_markdown("first\nsecond") == "first\\\nsecond"


def test_escape_markdown_leaves_plain_text_alone() -> None:
    text = "A x (1 - w) + B x w, at w = 0 you get A exactly."

    assert escape_markdown(text) == text


# -- render_options -----------------------------------------------------------------------------


def test_render_options_writes_title_command_line_sections_and_label() -> None:
    guide = load_guide("en")
    card = guide.option_card("merge", "out")

    text = render_options(guide, ("merge.out",))

    assert f"### {escape_markdown(card.title)}\n" in text
    assert "`--out`" in text
    assert f"**{SECTION_HEADINGS['en']['what']}.** {escape_markdown(card.what)}" in text
    assert f"**{SECTION_HEADINGS['en']['effect']}.** {escape_markdown(card.effect)}" in text
    assert f"**{SECTION_HEADINGS['en']['reliability']}.** certo" in text


def test_render_options_lists_each_value_with_its_own_label() -> None:
    guide = load_guide("en")
    card = guide.option_card("merge", "method")
    values = card.values or ()

    text = render_options(guide, ("merge.method",))

    assert f"**{SECTION_HEADINGS['en']['values']}:**" in text
    for value in values:
        line = f"- **{escape_markdown(value.name)}** ({guide.label(value.reliability)}): "
        assert line + escape_markdown(value.text) in text


def test_render_options_skips_the_cards_that_are_not_options() -> None:
    guide = load_guide("en")

    text = render_options(guide, ("merge.limit.largest-first", "merge.out"))

    assert escape_markdown(guide.card("merge.limit.largest-first").title) not in text
    assert escape_markdown(guide.card("merge.out").title) in text


def test_render_options_shows_a_card_once_in_the_order_given() -> None:
    guide = _guide(_option("merge.out", "Output"), _option("merge.models", "Models"))

    text = render_options(guide, ("merge.models", "merge.out", "merge.models"))

    assert text.count("### Models") == 1
    assert text.index("### Models") < text.index("### Output")


def test_render_options_of_no_option_is_empty() -> None:
    guide = load_guide("en")

    assert render_options(guide, ("merge.limit.largest-first",)) == ""
    assert render_options(guide, ()) == ""


def test_render_options_groups_the_cards_of_several_commands_under_their_mode() -> None:
    guide = _guide(
        _option("analyze.file", "File"),
        _option("compare.a", "Checkpoint A"),
        _option("analyze.json", "JSON"),
    )

    text = render_options(guide, ("analyze.file", "compare.a", "analyze.json"))

    one_file = f"### {MODE_TITLES['en']['analyze']}\n"
    compare = f"### {MODE_TITLES['en']['compare']}\n"
    assert text.index(one_file) < text.index("#### File") < text.index("#### JSON")
    assert text.index(compare) < text.index("#### Checkpoint A")
    assert text.index("#### JSON") < text.index(compare)


def test_render_options_uses_the_language_of_the_guide() -> None:
    guide = load_guide("it")

    text = render_options(guide, ("merge.out", "merge.method"))

    assert f"**{SECTION_HEADINGS['it']['what']}.**" in text
    assert f"**{SECTION_HEADINGS['it']['values']}:**" in text


def test_render_options_names_the_mode_in_the_language_of_the_guide() -> None:
    guide = _guide(_option("generate.prompt", "Prompt"), _option("grid.x", "X"), language="it")

    text = render_options(guide, ("generate.prompt", "grid.x"))

    assert f"### {MODE_TITLES['it']['generate']}\n" in text
    assert f"### {MODE_TITLES['it']['grid']}\n" in text


def test_render_options_refuses_a_mode_without_a_title() -> None:
    guide = _guide(_option("merge.out", "Output"), _option("bake.out", "Output"))

    with pytest.raises(ManualError, match="merge"):
        render_options(guide, ("merge.out", "bake.out"))


def test_render_options_refuses_an_unknown_key() -> None:
    guide = _guide(_option("merge.out", "Output"))

    with pytest.raises(ManualError, match="merge.nothing"):
        render_options(guide, ("merge.nothing",))


def test_render_options_escapes_the_texts_of_the_cards() -> None:
    value = CardValue(name="a_b", reliability="probabile", text="uses lora_te_* keys")
    card = _option(
        "merge.method",
        "Method <one>",
        what="lora_te_* only",
        reliability="probabile",
        values=(value,),
    )

    text = render_options(_guide(card), ("merge.method",))

    assert "### Method \\<one\\>" in text
    assert "lora\\_te\\_\\* only" in text
    assert "- **a\\_b** (probabile): uses lora\\_te\\_\\* keys" in text


def test_every_mode_title_exists_in_every_language_of_the_manual() -> None:
    assert set(MODE_TITLES) == {"en", "it"}
    assert set(MODE_TITLES["en"]) == set(MODE_TITLES["it"])


# -- splice_generated ---------------------------------------------------------------------------


def _document(middle: str) -> str:
    return f"# Merge\n\nHand-written.\n\n{MANUAL_START}\n{middle}{MANUAL_END}\n\nAfter.\n"


def test_splice_generated_replaces_only_the_text_between_the_markers() -> None:
    document = _document("old text\n")

    result = splice_generated(document, "### New\n\nnew text\n")

    assert result == _document("\n### New\n\nnew text\n\n")


def test_splice_generated_gives_the_same_document_when_run_twice() -> None:
    once = splice_generated(_document("old\n"), "### New\n")

    assert splice_generated(once, "### New\n") == once


def test_splice_generated_refuses_a_document_without_the_markers() -> None:
    with pytest.raises(ManualError, match="markers"):
        splice_generated("# Merge\n\nNo markers.\n", "### New\n")


def test_splice_generated_refuses_markers_twice_or_in_the_wrong_order() -> None:
    twice = _document("a\n") + _document("b\n")
    reversed_markers = f"{MANUAL_END}\n{MANUAL_START}\n"

    with pytest.raises(ManualError, match="markers"):
        splice_generated(twice, "x\n")
    with pytest.raises(ManualError, match="markers"):
        splice_generated(reversed_markers, "x\n")


# -- pages_out_of_date --------------------------------------------------------------------------


def _write_pages(root: Path, page: str, body: str) -> None:
    for language in MANUAL_LANGUAGES:
        folder = root / language
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{page}.md").write_text(body, encoding="utf-8")


def test_pages_out_of_date_gives_the_new_text_of_each_page_that_changed(tmp_path: Path) -> None:
    _write_pages(tmp_path, "merge", _document("old\n"))

    changed = pages_out_of_date(tmp_path, {"merge": ("merge.out",)})

    assert set(changed) == {tmp_path / language / "merge.md" for language in MANUAL_LANGUAGES}
    english = changed[tmp_path / "en" / "merge.md"]
    expected = render_options(load_guide("en"), ("merge.out",))
    assert english == splice_generated(_document("old\n"), expected)


def test_pages_out_of_date_is_empty_once_the_pages_are_written(tmp_path: Path) -> None:
    _write_pages(tmp_path, "merge", _document("old\n"))
    for path, text in pages_out_of_date(tmp_path, {"merge": ("merge.out",)}).items():
        path.write_text(text, encoding="utf-8")

    assert pages_out_of_date(tmp_path, {"merge": ("merge.out",)}) == {}


def test_pages_out_of_date_skips_a_page_without_options_and_without_markers(
    tmp_path: Path,
) -> None:
    _write_pages(tmp_path, "queue", "# Queue\n\nHand-written only.\n")

    assert pages_out_of_date(tmp_path, {"queue": ("app.limit.queue",)}) == {}


def test_pages_out_of_date_refuses_a_missing_page_file(tmp_path: Path) -> None:
    with pytest.raises(ManualError, match="merge.md"):
        pages_out_of_date(tmp_path, {"merge": ("merge.out",)})


def test_pages_out_of_date_refuses_a_page_with_options_but_no_markers(tmp_path: Path) -> None:
    _write_pages(tmp_path, "merge", "# Merge\n")

    with pytest.raises(ManualError, match="markers"):
        pages_out_of_date(tmp_path, {"merge": ("merge.out",)})

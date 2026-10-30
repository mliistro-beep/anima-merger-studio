"""The helpers that build the messages shown to the user."""

from pathlib import Path

from anima_merger.core.messages import count_phrase, message


def test_message_names_the_path_escaped_then_problem_then_advice() -> None:
    text = message(Path("/a/b'c.safetensors"), "it is broken", "Save it again")
    assert text == '"/a/b\'c.safetensors": it is broken. Save it again'


def test_count_phrase_uses_the_singular_for_one() -> None:
    assert count_phrase("key that matches", "keys that match", ["a"]) == (
        "1 key that matches (for example 'a')"
    )


def test_count_phrase_uses_the_plural_for_other_counts() -> None:
    assert count_phrase("module", "modules", ["a", "b"]) == "2 modules (for example 'a', 'b')"


def test_count_phrase_shows_at_most_three_keys_each_shortened() -> None:
    text = count_phrase("module", "modules", ["a", "b", "c", "d", "x" * 5000])
    assert text.startswith("5 modules (for example 'a', 'b', 'c')")
    long_text = count_phrase("module", "modules", ["x" * 100_000])
    assert len(long_text) < 400
    assert "..." in long_text

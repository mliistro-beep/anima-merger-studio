"""The Advanced values of the Preview form that Simple mode hides but still uses."""

from anima_merger.viewmodel.preview_form import PreviewForm
from anima_merger.viewmodel.preview_hidden import hidden_changes, hidden_note


def test_a_form_with_default_values_hides_nothing() -> None:
    assert hidden_changes(PreviewForm(prompt="x", seed="7")) == ()
    assert hidden_note(PreviewForm()) == ""


def test_each_advanced_value_that_is_set_is_said() -> None:
    form = PreviewForm(
        prompt_template="masterpiece, {PROMPT}",
        negative_template="lowres",
        size_format="custom",
        width="640",
        height="",
        steps="20",
        cfg="5",
        sampler="euler",
        flow_shift="2",
        out="/o/x.png",
        no_hash=True,
    )

    found = hidden_changes(form)

    assert len(found) == 9
    assert any("640 x 1024" in item for item in found)
    assert "Advanced mode" in hidden_note(form)

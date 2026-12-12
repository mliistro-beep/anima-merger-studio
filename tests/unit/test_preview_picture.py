"""The settings of a picture made into the form of the Preview page, Image mode (no Qt)."""

from pathlib import Path

import pytest

from anima_merger.library.named_files import Found, KnownFile
from anima_merger.preview.png_settings_model import (
    NamedFile,
    PictureSettings,
    SettingsLora,
    SettingsMerge,
)
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.preview_form import PreviewForm
from anima_merger.viewmodel.preview_merge import TemporaryMerge
from anima_merger.viewmodel.preview_picture import (
    PictureFound,
    PictureNotUsable,
    find_picture,
    picture_form,
    picture_question,
)
from tests.unit.test_png_settings import _png_with_text


def found(path: str, reliability: str = "certo") -> Found:
    return Found(Path(path), reliability)  # type: ignore[arg-type]


def picture(settings: PictureSettings, **parts: object) -> PictureFound:
    values: dict[str, object] = {
        "path": Path("/pics/cat.png"),
        "settings": settings,
        "checkpoint": None,
        "loras": (),
        "merge_sources": (),
    }
    values.update(parts)
    return PictureFound(**values)  # type: ignore[arg-type]


def test_every_value_said_replaces_the_one_of_the_form() -> None:
    settings = PictureSettings(
        maker="ours",
        prompt="a cat",
        negative="blurry",
        checkpoint=NamedFile("base.safetensors"),
        loras=(SettingsLora(NamedFile("style.safetensors"), 0.75),),
        width=1216,
        height=832,
        steps=30,
        cfg=4.5,
        flow_shift=3.0,
        seed=42,
        sampler="euler",
    )
    current = PreviewForm(
        prompt_template="masterpiece, {prompt}", negative_template="x", out="/out/a.png"
    )

    made = picture_form(
        current,
        picture(
            settings,
            checkpoint=found("/m/base.safetensors"),
            loras=(found("/l/style.safetensors"),),
        ),
    )

    form = made.form
    assert form.checkpoint == "/m/base.safetensors"
    assert (form.prompt, form.negative) == ("a cat", "blurry")
    # the prompt of the picture is the one sent: templates and trigger words are in it already
    assert (form.prompt_template, form.negative_template) == ("", "")
    assert form.loras == (BakeLoraRow("/l/style.safetensors", "0.75"),)
    assert (form.size_format, form.width, form.height) == ("landscape", "", "")
    assert (form.steps, form.cfg, form.flow_shift, form.seed, form.sampler) == (
        "30",
        "4.5",
        "3",
        "42",
        "euler",
    )
    assert form.out == "/out/a.png"  # where to write is not a setting of the picture
    assert form.merge is None
    assert "cat.png" in made.note


def test_a_value_not_said_keeps_the_one_of_the_form() -> None:
    current = PreviewForm(checkpoint="/m/mine.safetensors", steps="20", sampler="er_sde")

    made = picture_form(current, picture(PictureSettings(maker="a1111", prompt="a dog")))

    assert (made.form.checkpoint, made.form.steps, made.form.sampler) == (
        "/m/mine.safetensors",
        "20",
        "er_sde",
    )


def test_an_odd_size_is_a_custom_one() -> None:
    settings = PictureSettings(maker="a1111", prompt="x", width=896, height=1152)

    form = picture_form(PreviewForm(), picture(settings)).form

    assert (form.size_format, form.width, form.height) == ("custom", "896", "1152")


def test_a_checkpoint_not_found_leaves_the_field_empty_with_a_note() -> None:
    settings = PictureSettings(maker="a1111", prompt="x", checkpoint=NamedFile("gone.safetensors"))
    current = PreviewForm(checkpoint="/m/mine.safetensors")

    made = picture_form(current, picture(settings))

    assert made.form.checkpoint == ""
    assert "gone.safetensors" in made.note


def test_loras_not_found_are_left_out_and_named() -> None:
    settings = PictureSettings(
        maker="a1111",
        prompt="x",
        loras=(
            SettingsLora(NamedFile("here.safetensors"), 1.0),
            SettingsLora(NamedFile("gone.safetensors"), 0.5),
        ),
    )

    made = picture_form(
        PreviewForm(), picture(settings, loras=(found("/l/here.safetensors"), None))
    )

    assert [row.path for row in made.form.loras] == ["/l/here.safetensors"]
    assert "gone.safetensors" in made.note


def test_a_file_found_by_its_name_only_is_said_probable() -> None:
    settings = PictureSettings(maker="ours", prompt="x", checkpoint=NamedFile("base.safetensors"))

    made = picture_form(
        PreviewForm(), picture(settings, checkpoint=found("/m/base.safetensors", "probabile"))
    )

    assert made.form.checkpoint == "/m/base.safetensors"
    assert "by their name only" in made.note


def test_the_block_scale_of_a_lora_is_not_carried_and_said() -> None:
    from anima_merger.preview.request import BlockScale

    scale = BlockScale(blocks=(0,), value=0.5)
    settings = PictureSettings(
        maker="ours",
        prompt="x",
        loras=(SettingsLora(NamedFile("style.safetensors"), 1.0, scale),),
    )

    made = picture_form(PreviewForm(), picture(settings, loras=(found("/l/style.safetensors"),)))

    assert "block" in made.note


def test_the_notes_of_the_reading_are_shown() -> None:
    settings = PictureSettings(maker="a1111", prompt="x", notes=("The sampler is not ours.",))

    assert "The sampler is not ours." in picture_form(PreviewForm(), picture(settings)).note


def test_a_merge_with_every_source_found_is_made_again() -> None:
    merge = SettingsMerge(
        sources=(NamedFile("a.safetensors"), NamedFile("b.safetensors")),
        method="weighted_sum",
        preset="flat",
        low=0.2,
        high=0.6,
        new_blocks="keep_a",
    )
    settings = PictureSettings(maker="ours", prompt="x", merge=merge)

    made = picture_form(
        PreviewForm(checkpoint="/m/mine.safetensors"),
        picture(settings, merge_sources=(found("/m/a.safetensors"), found("/m/b.safetensors"))),
    )

    assert made.form.merge is not None
    assert made.form.merge.models == ("/m/a.safetensors", "/m/b.safetensors")
    assert made.form.merge.method == "weighted_sum"
    assert made.form.merge.weights is not None
    assert (made.form.merge.weights.preset, made.form.merge.weights.low) == ("flat", 0.2)


def test_a_merge_with_a_source_missing_leaves_the_model_empty() -> None:
    merge = SettingsMerge(
        sources=(NamedFile("a.safetensors"), NamedFile("gone.safetensors")),
        method="weighted_sum",
        weights="0.5",
    )
    settings = PictureSettings(maker="ours", prompt="x", merge=merge)
    current = PreviewForm(
        checkpoint="/m/mine.safetensors",
        merge=TemporaryMerge(
            models=("/m/x.safetensors", "/m/y.safetensors"), method="add", weights=None
        ),
    )

    made = picture_form(current, picture(settings, merge_sources=(found("/m/a.safetensors"), None)))

    assert (made.form.merge, made.form.checkpoint) == (None, "")
    assert "gone.safetensors" in made.note


def test_a_checkpoint_of_the_picture_takes_the_place_of_a_merge() -> None:
    current = PreviewForm(
        merge=TemporaryMerge(
            models=("/m/x.safetensors", "/m/y.safetensors"), method="add", weights=None
        )
    )
    settings = PictureSettings(maker="ours", prompt="x", checkpoint=NamedFile("base.safetensors"))

    made = picture_form(current, picture(settings, checkpoint=found("/m/base.safetensors")))

    assert (made.form.merge, made.form.checkpoint) == (None, "/m/base.safetensors")


# -- the question ----------------------------------------------------------------------------


def test_no_question_when_nothing_typed_is_lost() -> None:
    settings = PictureSettings(maker="ours", prompt="x")

    assert picture_question(picture_form(PreviewForm(), picture(settings))) is None


def test_a_written_prompt_or_loras_that_would_go_are_asked_about() -> None:
    current = PreviewForm(prompt="my own words", loras=(BakeLoraRow("/l/mine.safetensors", "1"),))
    settings = PictureSettings(maker="ours", prompt="x")

    question = picture_question(picture_form(current, picture(settings)))

    assert question is not None
    assert "mine.safetensors" in question
    assert "prompt" in question


def test_the_same_prompt_is_not_asked_about() -> None:
    current = PreviewForm(prompt="x")
    settings = PictureSettings(maker="ours", prompt="x")

    assert picture_question(picture_form(current, picture(settings))) is None


@pytest.mark.parametrize(
    "current",
    [
        PreviewForm(negative="my own negative"),
        PreviewForm(prompt_template="masterpiece, {prompt}"),
        PreviewForm(negative_template="lowres, {negative}"),
    ],
)
def test_a_written_negative_or_template_that_would_go_is_asked_about(
    current: PreviewForm,
) -> None:
    settings = PictureSettings(maker="ours", prompt="x", negative="bad")

    question = picture_question(picture_form(current, picture(settings)))

    assert question is not None
    assert "you wrote" in question


def test_the_same_negative_is_not_asked_about() -> None:
    current = PreviewForm(prompt="x", negative="bad")
    settings = PictureSettings(maker="ours", prompt="x", negative="bad")

    assert picture_question(picture_form(current, picture(settings))) is None


# -- finding the files -----------------------------------------------------------------------


def test_the_files_the_picture_names_are_looked_for(tmp_path: Path) -> None:
    lora = tmp_path / "lib" / "style_a.safetensors"
    lora.parent.mkdir()
    lora.write_bytes(b"x")
    base = tmp_path / "base.safetensors"
    base.write_bytes(b"x")
    path = tmp_path / "cat.png"
    path.write_bytes(
        _png_with_text("parameters", "a cat <lora:style_a:0.8>\nSteps: 9, Model: base")
    )

    got = find_picture(path, known=(KnownFile(lora, None),), folders=())

    assert got.settings.prompt == "a cat"
    assert got.checkpoint == Found(base, "probabile")
    assert got.loras == (Found(lora, "probabile"),)


@pytest.mark.parametrize("content", [None, b"not a png"])
def test_a_picture_that_cannot_be_used_says_why(tmp_path: Path, content: bytes | None) -> None:
    path = tmp_path / "cat.png"
    if content is not None:
        path.write_bytes(content)

    with pytest.raises(PictureNotUsable, match="cat.png"):
        find_picture(path, known=(), folders=())


def test_a_picture_without_settings_says_so(tmp_path: Path) -> None:
    path = tmp_path / "cat.png"
    path.write_bytes(_png_with_text("comment", "hello"))

    with pytest.raises(PictureNotUsable, match="no settings"):
        find_picture(path, known=(), folders=())

"""The settings of an image read back from its PNG texts: those of this app (certain) and the
`parameters` text of A1111 / Forge (probable)."""

import json
from pathlib import Path

import pytest

from anima_merger.preview.image_metadata import image_metadata, png_texts
from anima_merger.preview.png_settings import (
    NamedFile,
    picture_settings,
    read_picture_settings,
)
from anima_merger.preview.request import BlockScale, GenerationRequest, LoraUse, MergeUse

A1111 = (
    "1girl, smile <lora:style_a:0.8> outdoors <lora:char_b:-1.2>\n"
    "second line\n"
    "Negative prompt: lowres, bad hands\n"
    "Steps: 24, Sampler: Euler, Schedule type: Simple, CFG scale: 4.5, Seed: 1234, "
    "Size: 832x1216, Model hash: abcdef0123, Model: anima_base, "
    'Lora hashes: "style_a: 0123456789, char_b: 9876543210", Version: f2.0'
)


def our_texts(**changes: object) -> dict[str, str]:
    values: dict[str, object] = {
        "checkpoint": Path("/m/base.safetensors"),
        "blocks": 28,
        "prompt": "a cat",
        "negative_prompt": "blurry",
        "loras": (
            LoraUse(
                path=Path("/l/style.safetensors"),
                strength=0.7,
                block_scale=BlockScale(blocks=(0, 1, 2), value=0.5),
            ),
        ),
        "width": 896,
        "height": 1152,
        "steps": 28,
        "cfg": 5.0,
        "flow_shift": 2.5,
        "seed": 99,
        "sampler": "euler",
    }
    values.update(changes)
    request = GenerationRequest.model_validate(values)
    hashes = {"base.safetensors": "b" * 64, "style.safetensors": "c" * 64}
    meta = image_metadata(request, "0.1.0", hashes)
    return png_texts(meta.parameters, meta.settings)


# -- this app -------------------------------------------------------------------------------


def test_the_settings_of_this_app_come_back_whole_and_certain() -> None:
    settings = picture_settings(our_texts())

    assert settings is not None
    assert settings.maker == "ours"
    assert (settings.prompt, settings.negative) == ("a cat", "blurry")
    assert (settings.width, settings.height, settings.steps, settings.seed) == (896, 1152, 28, 99)
    assert (settings.cfg, settings.flow_shift, settings.sampler) == (5.0, 2.5, "euler")
    assert settings.checkpoint == NamedFile("base.safetensors", sha256="b" * 64)
    assert settings.merge is None
    (lora,) = settings.loras
    assert lora.file == NamedFile("style.safetensors", sha256="c" * 64)
    assert lora.strength == 0.7
    assert lora.block_scale == BlockScale(blocks=(0, 1, 2), value=0.5)
    assert settings.notes == ()


def test_a_temporary_merge_comes_back_with_its_sources() -> None:
    merge = MergeUse(
        sources=(Path("/m/a.safetensors"), Path("/m/b.safetensors")),
        method="weighted_sum",
        weights="0.3",
    )
    texts = our_texts(merge=merge, checkpoint=Path("/m/a.safetensors"))

    settings = picture_settings(texts)

    assert settings is not None and settings.merge is not None
    assert settings.checkpoint is None
    assert [s.name for s in settings.merge.sources] == ["a.safetensors", "b.safetensors"]
    assert (settings.merge.method, settings.merge.weights) == ("weighted_sum", "0.3")


def test_values_out_of_range_in_our_text_are_dropped_with_a_note() -> None:
    texts = our_texts()
    data = json.loads(texts["anima_merger_studio"])
    data["request"].update(steps=100_000, cfg="x", sampler="dpm", width=300)
    data["request"]["loras"][0]["strength"] = 99
    texts["anima_merger_studio"] = json.dumps(data)

    settings = picture_settings(texts)

    assert settings is not None
    assert (settings.steps, settings.cfg, settings.sampler, settings.width) == (
        None,
        None,
        None,
        None,
    )
    assert settings.loras == ()
    assert len(settings.notes) >= 4


def test_a_damaged_text_of_this_app_falls_back_to_parameters() -> None:
    settings = picture_settings({"anima_merger_studio": "{not json", "parameters": A1111})

    assert settings is not None
    assert settings.maker == "a1111"


# -- A1111 / Forge ----------------------------------------------------------------------------


def test_the_parameters_of_a1111_give_the_prompt_values_and_loras() -> None:
    settings = picture_settings({"parameters": A1111})

    assert settings is not None
    assert settings.maker == "a1111"
    assert settings.prompt == "1girl, smile outdoors\nsecond line"
    assert settings.negative == "lowres, bad hands"
    assert (settings.steps, settings.cfg, settings.seed) == (24, 4.5, 1234)
    assert (settings.width, settings.height) == (832, 1216)
    assert settings.sampler == "euler"
    assert settings.checkpoint == NamedFile("anima_base.safetensors", short_hash="abcdef0123")
    assert [(lo.file.name, lo.strength, lo.file.short_hash) for lo in settings.loras] == [
        ("style_a.safetensors", 0.8, "0123456789"),
        ("char_b.safetensors", -1.2, "9876543210"),
    ]


@pytest.mark.parametrize("name", ["Euler a", "DPM++ 2M Karras", "UniPC"])
def test_a_sampler_this_app_does_not_have_is_left_to_the_default_with_a_note(name: str) -> None:
    settings = picture_settings({"parameters": f"x\nSteps: 20, Sampler: {name}, Seed: 1"})

    assert settings is not None
    assert settings.sampler is None
    assert any(name in note for note in settings.notes)


def test_parameters_without_a_line_of_values_are_only_a_caption() -> None:
    assert picture_settings({"parameters": "just a prompt"}) is None


def test_parameters_without_a_negative_keep_what_they_have() -> None:
    settings = picture_settings({"parameters": "just a prompt\nSteps: 9"})

    assert settings is not None
    assert settings.prompt == "just a prompt"
    assert (settings.negative, settings.steps, settings.checkpoint) == ("", 9, None)


def test_bad_values_in_parameters_are_dropped_with_a_note() -> None:
    text = "x\nSteps: many, CFG scale: 99, Seed: -4, Size: 10x10 <lora:a:zz>"
    settings = picture_settings({"parameters": text})

    assert settings is not None
    assert (settings.steps, settings.cfg, settings.seed, settings.width) == (None, None, None, None)
    assert len(settings.notes) >= 4


def test_control_characters_and_nul_are_taken_out_of_the_prompt() -> None:
    settings = picture_settings({"parameters": "a\x00b\x1b[31mc\nSteps: 2"})

    assert settings is not None
    assert "\x00" not in settings.prompt
    assert "\x1b" not in settings.prompt


def test_a_lora_name_that_is_a_path_keeps_only_its_file_name() -> None:
    settings = picture_settings({"parameters": "x <lora:../../etc/evil:1>\nSteps: 2"})

    assert settings is not None
    assert [lo.file.name for lo in settings.loras] == ["evil.safetensors"]


def test_texts_of_no_known_program_give_nothing() -> None:
    assert picture_settings({}) is None
    assert picture_settings({"comment": "hello"}) is None
    assert picture_settings({"parameters": "   "}) is None


# -- reading the file -------------------------------------------------------------------------


def test_a_png_file_is_read(tmp_path: Path) -> None:
    path = tmp_path / "a.png"
    path.write_bytes(_png_with_text("parameters", "a cat\nSteps: 9"))

    settings = read_picture_settings(path)

    assert settings is not None
    assert settings.steps == 9


def _png_with_text(key: str, text: str) -> bytes:
    import struct
    import zlib

    def chunk(kind: bytes, body: bytes) -> bytes:
        crc = zlib.crc32(kind + body) & 0xFFFFFFFF
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"tEXt", key.encode("latin-1") + b"\x00" + text.encode("latin-1"))
        + chunk(b"IDAT", zlib.compress(b"\x00\x00"))
        + chunk(b"IEND", b"")
    )

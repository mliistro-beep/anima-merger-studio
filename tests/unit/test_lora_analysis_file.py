"""analyze_lora as a whole: what the file is, Turbo, recipe, variants, errors, laziness."""

import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from anima_merger.core.io import read_header
from anima_merger.core.lora_analysis import analyze_lora
from anima_merger.core.lora_analysis_errors import CheckpointNotLora, LoraNotAnalyzable
from anima_merger.core.lora_format import LoraFormatError
from anima_merger.core.recipe import RECIPE_KEY
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe
from anima_merger.core.safety_types import Code, Reliability
from tests.st_files import write_safetensors
from tests.synthetic import write_checkpoint, write_lora
from tests.unit.lora_analysis_helpers import header_of
from tests.unit.lora_merge_helpers import entry, make_lora, merge

NAME = "lora.safetensors"


def test_the_facts_of_the_file_are_in_the_result(tmp_path: Path) -> None:
    header = header_of(tmp_path, blocks=1, modules="standard")
    analysis = analyze_lora(header, read_weights=False)
    assert analysis.file_name == NAME and analysis.size_bytes == header.file_size
    assert analysis.tensor_count == len(header.tensors) == 30
    assert analysis.parameter_count > 0
    assert [(d.dtype, d.tensors) for d in analysis.dtypes] == [("BF16", 30)]


def test_the_sections_declared_by_the_tool_are_read(tmp_path: Path) -> None:
    metadata = {
        "ss_optimizer": "AdamW",
        "ss_tag_frequency": json.dumps({"5_acl": {"acl": 10}}),
        "ss_dataset_dirs": json.dumps({"5_acl": {"n_repeats": 5, "img_count": 10}}),
    }
    analysis = analyze_lora(header_of(tmp_path, blocks=1, metadata=metadata), read_weights=False)
    assert [s.key for s in analysis.training.training] == ["ss_optimizer"]
    assert analysis.tags.state == "ok"
    assert [c.tag for c in analysis.tags.candidates] == ["acl"]
    assert analysis.tags.candidates[0].matched_in == "folder name"
    assert analysis.metadata.training_total == 3


def test_a_name_with_the_word_turbo_gives_the_sign_and_a_probable_finding(tmp_path: Path) -> None:
    header = header_of(tmp_path, blocks=1, name="Anima-TURBO-lora.safetensors")
    analysis = analyze_lora(header, read_weights=False)
    assert analysis.turbo is not None and analysis.turbo.source == "file name"
    finding = next((f for f in analysis.findings if f.code is Code.TURBO_LORA), None)
    assert finding is not None and finding.reliability is Reliability.PROBABLE


def test_the_word_turbo_in_the_metadata_gives_the_sign(tmp_path: Path) -> None:
    header = header_of(tmp_path, blocks=1, metadata={"ss_output_name": "my_turbo_v2"})
    analysis = analyze_lora(header, read_weights=False)
    assert analysis.turbo is not None
    assert (analysis.turbo.source, analysis.turbo.key) == ("metadata", "ss_output_name")
    assert any(f.code is Code.TURBO_LORA for f in analysis.findings)


def test_no_sign_gives_no_turbo(tmp_path: Path) -> None:
    analysis = analyze_lora(header_of(tmp_path, blocks=1), read_weights=False)
    assert analysis.turbo is None
    assert not any(f.code is Code.TURBO_LORA for f in analysis.findings)


def test_the_recipe_of_this_app_is_read(tmp_path: Path) -> None:
    sources = [entry(make_lora(tmp_path, f"{n}.safetensors", seed=n)) for n in (1, 2)]
    _, merged = merge(tmp_path, sources)
    analysis = analyze_lora(read_header(merged), read_weights=False)
    assert isinstance(analysis.metadata.recipe, LoraMergeRecipe)
    assert analysis.metadata.recipe_problem is None


def test_a_recipe_that_cannot_be_read_is_a_result_not_an_error(tmp_path: Path) -> None:
    header = header_of(tmp_path, blocks=1, metadata={RECIPE_KEY: "{not json"})
    analysis = analyze_lora(header, read_weights=False)
    assert analysis.metadata.recipe is None
    assert analysis.metadata.recipe_problem
    assert analysis.modules


def _loha(
    tmp_path: Path, extra: Mapping[str, tuple[str, tuple[int, ...]]] | None = None, name: str = NAME
) -> Path:
    stem = "lora_unet_blocks_0_self_attn_q_proj"
    tensors = {
        f"{stem}.hada_w1_a": ("F32", (2, 8)),
        f"{stem}.hada_w1_b": ("F32", (8, 2)),
        f"{stem}.hada_w2_a": ("F32", (2, 8)),
        f"{stem}.hada_w2_b": ("F32", (8, 2)),
        f"{stem}.alpha": ("F32", ()),
        **(extra or {}),
    }
    return write_safetensors(tmp_path / name, tensors, {"ss_optimizer": "Lion"})


def test_a_loha_gets_the_header_facts_only_and_a_note(tmp_path: Path) -> None:
    analysis = analyze_lora(read_header(_loha(tmp_path)))
    assert analysis.variants == ("LoHa",) and not analysis.is_plain
    assert analysis.file_format == "kohya"
    assert analysis.modules == () and analysis.groups == () and analysis.ranks is None
    assert analysis.network is None and analysis.weights is None
    assert analysis.anima_modules == 1
    assert analysis.weights_note is not None and "plain" in analysis.weights_note
    assert "LoHa" in analysis.weights_note
    assert analysis.tensor_count == 5
    assert [s.key for s in analysis.training.training] == ["ss_optimizer"]


def test_a_lokr_in_peft_names_is_read_the_same_way(tmp_path: Path) -> None:
    path = write_safetensors(
        tmp_path / NAME,
        {
            "diffusion_model.blocks.0.self_attn.q_proj.lokr_w1": ("F32", (4, 4)),
            "diffusion_model.blocks.0.self_attn.q_proj.lokr_w2": ("F32", (2, 2)),
        },
    )
    analysis = analyze_lora(read_header(path))
    assert analysis.variants == ("LoKr",) and analysis.file_format == "peft"
    assert analysis.anima_modules == 1 and analysis.modules == ()


def test_a_variant_in_a_file_with_text_encoder_keys_counts_only_anima_modules(
    tmp_path: Path,
) -> None:
    extra = {"lora_te_layers_0_mlp_down_proj.lora_down.weight": ("F32", (2, 19))}
    analysis = analyze_lora(read_header(_loha(tmp_path, extra)))
    assert analysis.variants == ("LoHa",) and analysis.anima_modules == 2


@pytest.mark.parametrize("read_weights", [True, False])
def test_a_variant_never_reads_the_weights(tmp_path: Path, read_weights: bool) -> None:
    analysis = analyze_lora(read_header(_loha(tmp_path)), read_weights=read_weights)
    assert analysis.weights is None


def test_a_checkpoint_is_not_a_lora(tmp_path: Path) -> None:
    path = write_checkpoint(tmp_path / "ckpt.safetensors", blocks=28)
    with pytest.raises(LoraNotAnalyzable) as caught:
        analyze_lora(read_header(path))
    assert "ckpt.safetensors" in str(caught.value)
    assert isinstance(caught.value, CheckpointNotLora)
    assert "Anima checkpoint, not a LoRA" in str(caught.value)
    assert "Analyze it as a checkpoint" in str(caught.value)


def test_a_lora_is_not_reported_as_a_checkpoint(tmp_path: Path) -> None:
    path = write_safetensors(
        tmp_path / NAME,
        {"lora_unet_double_blocks_0_img_attn.lora_down.weight": ("F16", (2, 4))},
    )
    with pytest.raises(LoraNotAnalyzable) as caught:
        analyze_lora(read_header(path))
    assert not isinstance(caught.value, CheckpointNotLora)


def test_the_file_name_is_stored_escaped(tmp_path: Path) -> None:
    name = "a\nb\u202e.safetensors"
    analysis = analyze_lora(header_of(tmp_path, blocks=1, name=name), read_weights=False)
    assert analysis.file_name == "a<U+000A>b<U+202E>.safetensors"
    long_name = "n" * 200 + ".safetensors"
    shown = analyze_lora(header_of(tmp_path, blocks=1, name=long_name), read_weights=False)
    assert len(shown.file_name) == 120 and "..." in shown.file_name


@pytest.mark.parametrize("blocks", [40, 52])
@pytest.mark.parametrize("fmt", ["kohya", "peft"])
def test_a_variant_of_a_larger_generation_counts_its_modules(
    tmp_path: Path, blocks: int, fmt: str
) -> None:
    last = blocks - 1
    if fmt == "kohya":
        keys = [f"lora_unet_blocks_{last}_self_attn_q_proj.hada_w1_a"]
    else:
        keys = [f"diffusion_model.blocks.{last}.self_attn.q_proj.lokr_w1"]
    path = write_safetensors(tmp_path / NAME, {key: ("F32", (2, 2)) for key in keys})
    analysis = analyze_lora(read_header(path))
    assert analysis.variants and analysis.anima_modules == 1


def test_a_lora_of_another_model_is_refused_with_advice(tmp_path: Path) -> None:
    path = write_safetensors(
        tmp_path / NAME,
        {"lora_unet_double_blocks_0_img_attn.lora_down.weight": ("F16", (2, 4))},
    )
    with pytest.raises(LoraNotAnalyzable) as caught:
        analyze_lora(read_header(path))
    assert isinstance(caught.value.__cause__, LoraFormatError)
    assert "Anima" in str(caught.value)


def test_a_damaged_module_is_refused_with_the_message_of_the_reader(tmp_path: Path) -> None:
    path = write_safetensors(
        tmp_path / NAME,
        {"lora_unet_blocks_0_self_attn_q_proj.lora_down.weight": ("F32", (2, 8))},
    )
    with pytest.raises(LoraNotAnalyzable) as caught:
        analyze_lora(read_header(path))
    assert "lora_up" in str(caught.value)


def test_a_lora_with_blocks_past_every_generation_is_refused(tmp_path: Path) -> None:
    path = write_lora(tmp_path / NAME, blocks=60)
    with pytest.raises(LoraNotAnalyzable) as caught:
        analyze_lora(read_header(path))
    assert "60" in str(caught.value) or "59" in str(caught.value)


def test_a_file_that_changed_after_its_header_was_read_raises_its_own_error(
    tmp_path: Path,
) -> None:
    from anima_merger.core.io_tensor import FileChanged

    header = header_of(tmp_path, blocks=1)
    header.path.write_bytes(b"short")
    with pytest.raises((FileChanged, OSError)):
        analyze_lora(header, read_weights=False)


def test_a_variant_named_turbo_still_gets_the_sign(tmp_path: Path) -> None:
    path = _loha(tmp_path, name="anima-turbo-loha.safetensors")
    analysis = analyze_lora(read_header(path))
    assert analysis.turbo is not None and analysis.turbo.source == "file name"


@pytest.mark.parametrize("read_weights", [True, False])
@pytest.mark.parametrize("text", ["0001-01-01T00:00:00+14:00", "9999-12-31T23:59:59-14:00"])
def test_extreme_training_dates_never_abort_the_analysis(
    tmp_path: Path, text: str, read_weights: bool
) -> None:
    metadata = {"ss_training_started_at": text, "ss_training_finished_at": text}
    analysis = analyze_lora(
        header_of(tmp_path, blocks=1, metadata=metadata), read_weights=read_weights
    )
    assert analysis.training.times.started is not None
    assert analysis.training.times.started.value is None


def test_a_variant_of_another_model_is_not_an_anima_variant(tmp_path: Path) -> None:
    path = write_safetensors(
        tmp_path / NAME, {"lora_unet_double_blocks_0_img_attn.hada_w1_a": ("F32", (2, 2))}
    )
    with pytest.raises(LoraNotAnalyzable):
        analyze_lora(read_header(path))


def test_a_checkpoint_with_a_structure_problem_is_still_reported_as_a_checkpoint(
    tmp_path: Path,
) -> None:
    from tests.synthetic import checkpoint_layout

    shapes = dict(checkpoint_layout(28))
    shapes["net.unexpected.weight"] = (2, 2)
    path = write_safetensors(tmp_path / NAME, {k: ("BF16", v) for k, v in shapes.items()})
    with pytest.raises(CheckpointNotLora):
        analyze_lora(read_header(path))

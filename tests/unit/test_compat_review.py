"""Review fixes of the compatibility report: names with positions, the lights of the whole
model stored in the pair, and whether a base was given."""

from pathlib import Path

from anima_merger.core.compat_types import Light
from anima_merger.core.compat_verdict import cosine_light, overlap_light, strength_light
from anima_merger.core.io import read_header
from tests.unit.bake_helpers import make_checkpoint
from tests.unit.compat_cli_helpers import collide_in, lora_pair_same
from tests.unit.compat_helpers import factors_lora, only_pair, random_fn, run, run_paths
from tests.unit.lora_merge_helpers import entry


def test_the_reasons_and_the_verdict_name_each_lora_with_its_position(tmp_path: Path) -> None:
    a, b = lora_pair_same(tmp_path)
    pair = only_pair(run_paths(a, b))
    assert pair.reasons
    for reason in pair.reasons:
        assert reason.text.startswith("one.safetensors (LoRA 1) and two.safetensors (LoRA 2): ")
    assert pair.verdict.startswith("one.safetensors (LoRA 1) and two.safetensors (LoRA 2): ")


def test_the_same_file_twice_reads_clearly(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "x.safetensors", random_fn(1))
    report = run_paths(a, a, a)
    texts = [r.text for r in report.reasons if r.pair == (1, 2)]
    assert texts
    assert all(t.startswith("x.safetensors (LoRA 2) and x.safetensors (LoRA 3): ") for t in texts)
    assert any(r.text.startswith("All the LoRAs together: ") for r in report.reasons)


def test_a_pair_red_only_in_some_blocks_has_green_lights_for_the_whole_model(
    tmp_path: Path,
) -> None:
    fn_a, fn_b = collide_in(range(14, 16))
    a = factors_lora(tmp_path, "a.safetensors", fn_a)
    b = factors_lora(tmp_path, "b.safetensors", fn_b)
    pair = only_pair(run_paths(a, b))
    assert pair.light is Light.RED
    assert (pair.total_cosine_light, pair.total_overlap_light, pair.total_strength_light) == (
        Light.GREEN,
        Light.GREEN,
        Light.GREEN,
    )


def test_the_lights_of_the_whole_model_are_the_ones_of_its_measures(tmp_path: Path) -> None:
    a, b = lora_pair_same(tmp_path)
    pair = only_pair(run_paths(a, b))
    total = pair.total
    assert pair.total_cosine_light is cosine_light(total.cosine) is Light.RED
    assert pair.total_overlap_light is overlap_light(total.overlap_adjusted) is Light.RED
    assert pair.total_strength_light is strength_light(total.strength_ratio) is Light.YELLOW


def test_the_report_knows_whether_a_base_was_given(tmp_path: Path) -> None:
    a, b = lora_pair_same(tmp_path)
    assert run_paths(a, b).base_given is False
    base = make_checkpoint(tmp_path, dtype="F32", seed=3)
    assert run([entry(a), entry(b)], base=read_header(base)).base_given is True

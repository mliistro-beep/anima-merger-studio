"""The normal check says when two LoRAs look like epochs of one training."""

from pathlib import Path

from anima_merger.core.compat_types import CompatReport
from anima_merger.core.safety_types import Code, Finding, Reliability
from tests.unit.compat_helpers import factors_lora, random_fn, run_paths


def lora(folder: Path, name: str, seed: int, **metadata: str) -> Path:
    return factors_lora(folder, name, random_fn(seed), metadata=metadata or None)


def hints(report: CompatReport) -> list[Finding]:
    return [f for f in report.findings if f.code is Code.COMPAT_SAME_TRAINING]


def test_the_same_output_name_gives_the_hint(tmp_path: Path) -> None:
    a = lora(tmp_path, "a.safetensors", 1, ss_output_name="run")
    b = lora(tmp_path, "b.safetensors", 2, ss_output_name="run")
    (finding,) = hints(run_paths(a, b))
    assert finding.reliability is Reliability.PROBABLE
    assert "a.safetensors" in finding.message
    assert "b.safetensors" in finding.message
    assert "epochs of the same training" in finding.message
    assert finding.message.endswith(
        "To choose among the epochs of a training, use the epoch comparison: "
        "anima-merger compat --epochs FOLDER"
    )


def test_the_same_session_gives_the_hint(tmp_path: Path) -> None:
    a = lora(tmp_path, "a.safetensors", 1, ss_session_id="7")
    b = lora(tmp_path, "b.safetensors", 2, ss_session_id="7")
    assert len(hints(run_paths(a, b))) == 1


def test_different_trainings_give_no_hint(tmp_path: Path) -> None:
    a = lora(tmp_path, "a.safetensors", 1, ss_output_name="one", ss_session_id="1")
    b = lora(tmp_path, "b.safetensors", 2, ss_output_name="two", ss_session_id="2")
    assert hints(run_paths(a, b)) == []


def test_no_metadata_gives_no_hint(tmp_path: Path) -> None:
    a = lora(tmp_path, "a.safetensors", 1)
    b = lora(tmp_path, "b.safetensors", 2)
    assert hints(run_paths(a, b)) == []


def test_three_loras_two_of_them_from_one_training_give_one_hint_naming_those(
    tmp_path: Path,
) -> None:
    a = lora(tmp_path, "a.safetensors", 1, ss_output_name="run")
    b = lora(tmp_path, "b.safetensors", 2, ss_output_name="run")
    c = lora(tmp_path, "c.safetensors", 3, ss_output_name="other")
    (finding,) = hints(run_paths(a, b, c))
    assert "c.safetensors" not in finding.message

"""The `anima-merger analyze` command, driven through main() on tiny synthetic checkpoints."""

import json
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli_analyze
from anima_merger.cli import main
from tests.st_files import write_safetensors
from tests.synthetic import write_checkpoint, write_lora
from tests.unit.analyze_helpers import write_model
from tests.unit.test_import_rules import loaded_after

NAN = float("nan")
BLOCK3 = "blocks.3.mlp.layer1.weight"


def run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main(["analyze", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def model(tmp_path: Path) -> Path:
    return write_model(tmp_path / "model.safetensors", dtype="BF16")


def test_a_healthy_checkpoint_is_reported_with_exit_0(
    model: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, model)
    assert (code, err) == (0, "")
    assert "model.safetensors" in out and "685 tensors" in out
    assert "Anima 2B" in out and "28 blocks" in out and "key prefix: net." in out
    assert "BF16" in out
    assert "blocks" in out and "llm_adapter" in out
    assert "Integrity: no problem found" in out
    assert "blocks.0" in out and "blocks.27" in out and "final_layer" in out


def test_header_only_reads_no_weights_and_does_not_load_torch(
    model: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, model, "--header-only")
    assert code == 0
    assert "Integrity" not in out and "blocks.0 " not in out
    assert "not read" in out and "--header-only" in out
    loaded = loaded_after(
        f"from anima_merger.cli import main; main(['analyze', {str(model)!r}, '--header-only'])"
    )
    assert "torch" not in loaded
    helped = loaded_after("from anima_merger.cli import main; main(['analyze', '--help'])")
    assert "torch" not in helped


def test_problems_in_the_weights_are_results_with_exit_0_and_a_clear_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def fill(key: str, shape: tuple[int, ...]) -> float:
        if key == BLOCK3:
            return NAN
        return 0.0 if key == "t_embedding_norm.weight" else 1.0

    path = write_model(tmp_path / "bad.safetensors", fill=fill)
    code, out, err = run(capsys, path)
    assert (code, err) == (0, "")
    assert "Integrity: PROBLEMS FOUND" in out
    assert "1 tensor with NaN or infinite values" in out and "net." + BLOCK3 in out
    assert "exit code is still 0" in out
    assert "1 tensor with all values zero" in out and "net.t_embedding_norm.weight" in out
    assert "normal" in out  # zero tensors can be legitimate


def test_mixed_float_types_are_information_not_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_model(tmp_path / "m.safetensors", dtype="BF16", dtypes={BLOCK3: "F32"})
    code, out, _ = run(capsys, path)
    assert code == 0
    line = next(x for x in out.splitlines() if "Mixed float types" in x)
    assert "information" in line and "not an error" in line
    assert "Integrity: no problem found" in out


def test_metadata_is_shown_as_stated_by_the_file_and_escaped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_model(
        tmp_path / "m.safetensors",
        metadata={"merge_type": "weighted_sum", "ss_lr": "1e-4", "note": "a\x1b[2Jb"},
    )
    code, out, _ = run(capsys, path, "--header-only")
    assert code == 0
    assert "stated by the file, not verified" in out
    assert "merge_type: weighted_sum" in out and "ss_lr: 1e-4" in out
    assert "\x1b" not in out and "a<U+001B>[2Jb" in out


def test_the_recipe_of_this_app_is_shown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.unit.merge_helpers import ckpt, merge

    _, dest = merge(tmp_path, [ckpt(tmp_path, "a.safetensors"), ckpt(tmp_path, "b.safetensors")])
    code, out, _ = run(capsys, dest, "--header-only")
    assert code == 0
    assert "Recipe of this app" in out and "weighted_sum" in out and "a.safetensors" in out


def test_a_rejected_checkpoint_explains_itself_and_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_model(tmp_path / "m.safetensors", drop={BLOCK3})
    code, out, err = run(capsys, path)
    assert code == 1
    assert "Not analysed" in out and "28 blocks" in out
    assert "1 key missing" in out and "net." + BLOCK3 in out
    assert err.startswith("anima-merger: error: ") and "missing" in err
    assert "Integrity" not in out


def test_a_lora_is_pointed_to_inspect_and_blockmap(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lora = write_lora(tmp_path / "lora.safetensors", blocks=28)
    code, out, err = run(capsys, lora)
    assert (code, out) == (1, "")
    assert "LoRA" in err and "anima-merger inspect" in err and "anima-merger blockmap" in err
    assert "not available yet" in err


def test_another_kind_of_file_is_named_from_the_inspect_classification(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = write_safetensors(tmp_path / "other.safetensors", {"w": ("F32", (2,))})
    code, out, err = run(capsys, other)
    assert (code, out) == (1, "")
    assert "not an Anima checkpoint" in err and "anima-merger inspect" in err


def test_a_missing_file_and_a_scaled_fp8_file_are_plain_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(capsys, tmp_path / "missing.safetensors")
    assert code == 1 and "was not found" in err
    scaled = write_model(
        tmp_path / "s.safetensors", add={"blocks.0.self_attn.q_proj.scale_weight": (1,)}
    )
    code, _, err = run(capsys, scaled)
    assert code == 1 and "fp8 scaled" in err and "Traceback" not in err


def test_json_and_csv_are_written_as_new_files(
    model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_json, out_csv = tmp_path / "r.json", tmp_path / "r.csv"
    code, out, err = run(capsys, model, "--json", out_json, "--csv", out_csv)
    assert (code, err) == (0, "")
    assert f"Written: {out_json}" in out and f"Written: {out_csv}" in out
    assert json.loads(out_json.read_text(encoding="utf-8"))["schema_version"] == 1
    assert out_csv.read_text(encoding="utf-8").startswith("file,row_type,name")


def test_an_existing_destination_stops_the_command_before_any_work(
    model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    existing = tmp_path / "r.json"
    existing.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(cli_analyze, "analyze_checkpoint", _boom)
    code, out, err = run(capsys, model, "--json", existing)
    assert (code, out) == (1, "") and "already exists" in err
    assert "Choose another name" in err and "allow overwriting" not in err  # no such option here
    assert existing.read_text(encoding="utf-8") == "keep"


def _boom(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("the work must not start")


def test_a_destination_with_the_wrong_suffix_is_refused_and_nothing_is_created(
    model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(capsys, model, "--json", tmp_path / "r.txt")
    assert code == 1 and ".json" in err
    wrong = tmp_path / "table.json"  # a CSV needs a .csv name
    code, out, err = run(capsys, model, "--csv", wrong)
    assert (code, out) == (1, "") and ".csv" in err
    assert not wrong.exists() and not (tmp_path / "r.txt").exists()


def test_ctrl_c_is_exit_130_and_nothing_is_written(
    model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_analyze, "analyze_checkpoint", interrupted)
    dest = tmp_path / "r.json"
    code, out, err = run(capsys, model, "--json", dest)
    assert code == 130 and out == ""
    assert "Analysis cancelled; nothing was written" in err
    assert not dest.exists()


def test_the_names_are_shown_safely(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = write_checkpoint(tmp_path / "a‮b.safetensors", blocks=28)
    code, out, _ = run(capsys, path, "--header-only")
    assert code == 0 and "‮" not in out and "a\\u202eb.safetensors" in out


def test_a_rejected_file_with_only_extra_keys_lists_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_model(tmp_path / "m.safetensors", add={"junk.a": (1,), "junk.b": (1,)})
    code, out, _ = run(capsys, path)
    assert code == 1
    assert "2 keys that the layout does not have" in out and "net.junk.a" in out
    assert "missing from the layout" not in out


def test_a_recipe_that_cannot_be_read_and_a_long_metadata_list_are_shown_plainly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from anima_merger.core.recipe import RECIPE_KEY

    metadata = {f"k{n:03d}": "v" for n in range(60)} | {RECIPE_KEY: "{broken"}
    path = write_model(tmp_path / "m.safetensors", metadata=metadata)
    code, out, _ = run(capsys, path, "--header-only")
    assert code == 0
    assert "Recipe of this app that could not be read" in out
    assert "... and 10 more" in out


def test_a_value_too_large_for_float32_has_its_own_plain_line_and_is_not_called_damage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_model(
        tmp_path / "wide.safetensors",
        dtype="F64",
        fill=lambda key, shape: 1e300 if key == BLOCK3 else 1.0,
    )
    code, out, err = run(capsys, path)
    assert (code, err) == (0, "")
    line = next(x for x in out.splitlines() if "too large" in x)
    assert "1 tensor" in line and "net." + BLOCK3 in line
    assert "float32" in line and "not necessarily damaged" in line
    assert "PROBLEMS FOUND" not in out and "with NaN or infinite values" not in out
    assert "Integrity: no NaN or infinite values" in out


def test_a_count_of_one_is_written_in_the_singular(
    model: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, model)
    assert code == 0
    assert "1 tensors" not in out
    assert any(line.split()[:3] == ["x_embedder", "1", "tensor"] for line in out.splitlines())


@pytest.mark.parametrize("failure", ["unreadable tensor", "file changed"])
def test_a_failure_while_reading_the_weights_is_not_given_the_pickle_hint(
    model: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    from anima_merger.core.io_tensor import FileChanged
    from anima_merger.core.io_tensor_data import TensorReadError

    def failing(*args: Any, **kwargs: Any) -> Any:
        if failure == "file changed":
            raise FileChanged(model)
        raise TensorReadError(model, "there is not enough memory to read a tensor. Close programs")

    monkeypatch.setattr(cli_analyze, "analyze_checkpoint", failing)
    code, out, err = run(capsys, model)
    assert (code, out) == (1, "")
    assert ".ckpt" not in err and "never loaded" not in err
    assert err.startswith("anima-merger: error: ")


def test_a_bad_header_still_gets_the_hint_about_safetensors_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(b"\x01\x00")
    code, _, err = run(capsys, bad)
    assert code == 1 and ".safetensors files are read" in err

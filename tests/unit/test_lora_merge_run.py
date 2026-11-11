"""Running a LoRA merge: files, check, cancel, progress, sources, destinations, metadata, recipe."""

import json
import os
from pathlib import Path
from typing import Any

import pytest

from anima_merger.cli import main
from anima_merger.core.atomic_file import SafeWriteError
from anima_merger.core.io import read_header
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.jobs import Cancelled
from anima_merger.core.lora_merge import check_lora_merge, merge_loras
from anima_merger.core.lora_merge_errors import LoraNotMergeable, NothingToMerge
from anima_merger.core.lora_merge_result import LoraMergeResult
from anima_merger.core.recipe import RECIPE_KEY, read_any_recipe
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe
from anima_merger.core.safety_types import Code, Level, Reliability
from tests.unit.conversion_helpers import names_in_dir, reference_tensors
from tests.unit.lora_merge_helpers import entry, make_lora, merge, request_for
from tests.unit.test_lora_apply_check import _adapter_lora


def test_the_result_names_the_file_and_has_no_partial_left(tmp_path: Path) -> None:
    a = make_lora(tmp_path)
    result, out = merge(tmp_path, [entry(a)])
    assert isinstance(result, LoraMergeResult)
    assert result.path == out
    assert not [n for n in names_in_dir(tmp_path) if n.endswith(".partial")]
    assert read_header(out).tensors


def test_the_sources_are_never_changed(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors")
    b = make_lora(tmp_path, "b.safetensors", seed=2, rank=3)
    before = (a.read_bytes(), b.read_bytes())
    merge(tmp_path, [entry(a), entry(b)])
    merge(tmp_path, [entry(a), entry(b)], name="svd.safetensors", mode="svd", rank=3)
    assert (a.read_bytes(), b.read_bytes()) == before


@pytest.mark.parametrize("options", [{}, {"mode": "svd", "rank": 3}])
def test_progress_ends_at_the_total_and_never_goes_back(
    tmp_path: Path, options: dict[str, Any]
) -> None:
    a = make_lora(tmp_path, "a.safetensors")
    b = make_lora(tmp_path, "b.safetensors", seed=2, rank=3)
    calls: list[tuple[int, int]] = []
    merge(tmp_path, [entry(a), entry(b)], progress=lambda d, t: calls.append((d, t)), **options)
    assert calls and calls[-1][0] == calls[-1][1]
    assert len({total for _, total in calls}) == 1
    assert [d for d, _ in calls] == sorted(d for d, _ in calls)


@pytest.mark.parametrize("options", [{}, {"mode": "svd", "rank": 3}])
def test_cancel_in_the_middle_leaves_nothing(tmp_path: Path, options: dict[str, Any]) -> None:
    a = make_lora(tmp_path, "a.safetensors")
    b = make_lora(tmp_path, "b.safetensors", seed=2, rank=3)
    seen = {"calls": 0}

    def cancel() -> bool:
        seen["calls"] += 1
        return seen["calls"] > 40

    before = set(names_in_dir(tmp_path))
    with pytest.raises(Cancelled):
        merge(tmp_path, [entry(a), entry(b)], cancel=cancel, **options)
    assert set(names_in_dir(tmp_path)) == before


def test_cancel_while_hashing_or_measuring_leaves_nothing(tmp_path: Path) -> None:
    a = make_lora(tmp_path)
    before = set(names_in_dir(tmp_path))
    with pytest.raises(Cancelled):
        merge(tmp_path, [entry(a)], cancel=lambda: True)
    with pytest.raises(Cancelled):
        merge(tmp_path, [entry(a)], cancel=lambda: True, mode="svd", rank=2, hash_sources=False)
    assert set(names_in_dir(tmp_path)) == before


def test_cancel_before_the_energy_pass_ends_publishes_nothing(tmp_path: Path) -> None:
    a = make_lora(tmp_path)
    count = {"n": 0}

    def cancel() -> bool:
        count["n"] += 1
        return count["n"] == 3  # hashing is done: this is inside the energy pass

    before = set(names_in_dir(tmp_path))
    with pytest.raises(Cancelled):
        merge(tmp_path, [entry(a)], cancel=cancel, mode="svd", rank=1, hash_sources=False)
    assert set(names_in_dir(tmp_path)) == before


def test_a_source_that_changes_during_the_run_publishes_nothing(tmp_path: Path) -> None:
    a = make_lora(tmp_path)
    touched = {"done": False}

    def progress(done: int, total: int) -> None:
        if not touched["done"] and done > total // 2:
            touched["done"] = True
            info = a.stat()
            os.utime(a, ns=(info.st_atime_ns, info.st_mtime_ns + 5_000_000_000))

    before = set(names_in_dir(tmp_path))
    with pytest.raises(FileChanged):
        merge(tmp_path, [entry(a)], progress=progress)
    assert touched["done"]
    assert set(names_in_dir(tmp_path)) == before


def test_a_source_cut_after_its_header_was_read_is_refused(tmp_path: Path) -> None:
    a = make_lora(tmp_path)
    request = request_for([entry(a)])
    a.write_bytes(a.read_bytes()[:-8])
    with pytest.raises(LoraNotMergeable, match="changed while it was being read"):
        merge_loras(request, tmp_path / "out.safetensors", protected=[])


def test_the_destination_cannot_be_a_source_or_protected(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors")
    b = make_lora(tmp_path, "b.safetensors", seed=2)
    keep = tmp_path / "keep.safetensors"
    keep.write_bytes(b"keep")
    before = (a.read_bytes(), b.read_bytes())
    for name in ("a.safetensors", "b.safetensors"):
        with pytest.raises(SafeWriteError, match="input"):
            merge(tmp_path, [entry(a), entry(b)], name=name)
    with pytest.raises(SafeWriteError):
        merge(tmp_path, [entry(a)], name="keep.safetensors", protected=[keep])
    assert keep.read_bytes() == b"keep" and (a.read_bytes(), b.read_bytes()) == before


def test_an_existing_destination_is_never_overwritten(tmp_path: Path) -> None:
    a = make_lora(tmp_path)
    (tmp_path / "out.safetensors").write_bytes(b"old")
    with pytest.raises(SafeWriteError):
        merge(tmp_path, [entry(a)])
    assert (tmp_path / "out.safetensors").read_bytes() == b"old"


def test_a_destination_that_is_not_a_safetensors_name_is_refused(tmp_path: Path) -> None:
    a = make_lora(tmp_path)
    with pytest.raises(SafeWriteError):
        merge(tmp_path, [entry(a)], name="out.bin")


def test_nothing_to_write_is_an_error_before_any_file(tmp_path: Path) -> None:
    a = make_lora(tmp_path)
    before = set(names_in_dir(tmp_path))
    with pytest.raises(NothingToMerge):
        merge(tmp_path, [entry(a, 0.0)])
    assert set(names_in_dir(tmp_path)) == before


def test_the_recipe_is_stored_and_read_back_with_hashes_and_energy(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors", blocks=28)
    b = make_lora(tmp_path, "b.safetensors", blocks=40, seed=2, rank=3)
    result, out = merge(tmp_path, [entry(a, 0.5), entry(b, -1.0)], mode="svd", rank=2)
    stored = read_any_recipe(read_header(out))
    assert isinstance(stored, LoraMergeRecipe) and stored == result.recipe
    assert stored.schema_version == 3 and stored.operation == "lora_merge"
    assert [lora.file_name for lora in stored.loras] == ["a.safetensors", "b.safetensors"]
    assert all(lora.sha256 is not None and len(lora.sha256) == 64 for lora in stored.loras)
    assert [lora.strength for lora in stored.loras] == [0.5, -1.0]
    assert (stored.target_blocks, stored.mode, stored.rank) == (40, "svd", 2)
    assert stored.energy_kept is not None and 0 < stored.energy_kept < 1
    assert stored.loras[0].weights["block_count"] == 40
    assert (stored.metadata, stored.file_format, stored.precision) == ("merged", "kohya", "keep")
    assert str(tmp_path) not in read_header(out).metadata[RECIPE_KEY]  # file names only


def test_hashing_can_be_turned_off(tmp_path: Path) -> None:
    a = make_lora(tmp_path)
    result, _ = merge(tmp_path, [entry(a)], hash_sources=False)
    assert result.recipe.loras[0].sha256 is None


def test_the_recipe_command_shows_the_merge(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = make_lora(tmp_path, "a.safetensors", blocks=28)
    b = make_lora(tmp_path, "b.safetensors", blocks=40, seed=2)
    _, out = merge(tmp_path, [entry(a, 0.5), entry(b)], mode="svd", rank=2)
    assert main(["recipe", str(out)]) == 0
    text = capsys.readouterr().out
    assert "Operation: lora merge" in text and "40 blocks" in text
    assert "LoRA 1: a.safetensors  strength 0.5  made for 28 blocks, remapped to 40" in text
    assert "svd to rank 2; energy kept" in text and "recipe schema 3" in text
    assert "Weights:" in text


def test_the_metadata_options(tmp_path: Path) -> None:
    tags = json.dumps({"set": {"cat": 2}})
    a = make_lora(
        tmp_path,
        "a.safetensors",
        metadata={"ss_tag_frequency": tags, "modelspec.title": "A", "sshs_model_hash": "x"},
    )
    b = make_lora(tmp_path, "b.safetensors", seed=2, metadata={"ss_tag_frequency": tags})
    meta = {}
    for option in ("merged", "minimal", "first", "all"):
        _, out = merge(
            tmp_path, [entry(a), entry(b)], name=f"{option}.safetensors", metadata=option
        )
        meta[option] = dict(read_header(out).metadata)
    assert json.loads(meta["merged"]["ss_tag_frequency"]) == {"set": {"cat": 4}}
    assert meta["merged"]["ss_network_dim"] == "4"
    assert "ss_tag_frequency" not in meta["minimal"]
    assert meta["first"]["modelspec.title"] == "A" and "sshs_model_hash" not in meta["first"]
    assert meta["all"]["lora1.modelspec.title"] == "A" and "ss_network_dim" not in meta["all"]
    for item in meta.values():
        assert item[RECIPE_KEY].startswith("{")


def test_the_rank_is_not_stated_when_the_modules_differ(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors")
    b = make_lora(tmp_path, "b.safetensors", modules="with_adaln", rank=3, seed=2)
    _, out = merge(tmp_path, [entry(a), entry(b)])
    assert "ss_network_dim" not in read_header(out).metadata


def test_untrusted_metadata_does_not_break_the_merge_and_is_reported(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors", metadata={"ss_tag_frequency": "{not json"})
    b = make_lora(
        tmp_path,
        "b.safetensors",
        seed=2,
        metadata={"ss_tag_frequency": '{"s": {"t": "x"}}', "ss_base_model_version": "x\x00y"},
    )
    result, out = merge(tmp_path, [entry(a), entry(b)])
    metadata = read_header(out).metadata
    assert "ss_tag_frequency" not in metadata and "ss_base_model_version" not in metadata
    assert any("could not be read" in text for text in result.warnings)


def test_the_source_remap_stamp_is_never_copied(tmp_path: Path) -> None:
    a = make_lora(
        tmp_path,
        "a.safetensors",
        metadata={
            "anima_merger.remapped_from_blocks": "28",
            "anima_merger.remapped_to_blocks": "40",
        },
    )
    for option in ("merged", "first", "all"):
        _, out = merge(tmp_path, [entry(a)], name=f"{option}.safetensors", metadata=option)
        assert [k for k in read_header(out).metadata if k.startswith("anima_merger.")] == [
            RECIPE_KEY
        ]


def test_check_creates_no_file_and_reports_the_size_of_the_output(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors", blocks=28)
    b = make_lora(tmp_path, "b.safetensors", blocks=40, seed=2, rank=3, text_encoder=True)
    before = set(names_in_dir(tmp_path))
    check = check_lora_merge(request_for([entry(a), entry(b)]), tmp_path / "out.safetensors")
    assert set(names_in_dir(tmp_path)) == before
    assert not check.report.has_errors
    codes = {finding.code for finding in check.report.warnings}
    assert {Code.LORA_WILL_BE_REMAPPED, Code.MERGE_TEXT_ENCODER_UNVERIFIED} <= codes
    assert check.target_blocks == 40
    assert (check.stats.modules, check.stats.text_encoder_modules) == (400 + 196, 196)
    assert (check.stats.min_rank, check.stats.max_rank) == (3, 5)
    result, out = merge(tmp_path, [entry(a), entry(b)])
    assert read_header(out).file_size == check.estimated_bytes  # data, header and metadata
    assert check.recipe.energy_kept is None and result.stats == check.stats


@pytest.mark.parametrize("options", [{"hash_sources": False}, {}, {"mode": "svd", "rank": 2}])
def test_the_estimate_covers_the_header_the_metadata_and_the_hashes_to_come(
    tmp_path: Path, options: dict[str, Any]
) -> None:
    a = make_lora(tmp_path, "a.safetensors")
    b = make_lora(tmp_path, "b.safetensors", seed=2, rank=3, metadata={"ss_tag_frequency": "{}"})
    estimate = check_lora_merge(request_for([entry(a), entry(b)], **options)).estimated_bytes
    _, out = merge(tmp_path, [entry(a), entry(b)], **options)
    header = read_header(out)
    data = header.file_size - 8 - header.header_size
    assert estimate > data + 8  # the header is counted
    assert 0 <= estimate - header.file_size <= 16  # and not much more than the real file


def test_check_reports_a_destination_that_cannot_be_used(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors")
    for dest in (a, tmp_path / "x.bin"):
        check = check_lora_merge(request_for([entry(a)]), dest)
        (error,) = check.report.errors
        assert error.code is Code.DESTINATION_REFUSED and error.level is Level.ERROR


def test_check_reports_unfinished_files_beside_the_destination(tmp_path: Path) -> None:
    a = make_lora(tmp_path)
    (tmp_path / "out.safetensors.0123456789abcdef.partial").write_bytes(b"x")
    check = check_lora_merge(request_for([entry(a)]), tmp_path / "out.safetensors")
    assert Code.LEFTOVER_PARTIALS in {f.code for f in check.report.warnings}


def test_the_text_encoder_warning_is_to_verify_on_anima(tmp_path: Path) -> None:
    a = make_lora(tmp_path, text_encoder=True)
    check = check_lora_merge(request_for([entry(a)]))
    (finding,) = [f for f in check.report.warnings if f.code is Code.MERGE_TEXT_ENCODER_UNVERIFIED]
    assert finding.reliability is Reliability.TO_VERIFY
    assert "196 modules" in finding.message and "leave the text encoder" in finding.message


def test_modules_outside_the_main_blocks_are_merged_and_reported(tmp_path: Path) -> None:
    lora = _adapter_lora(tmp_path / "adapter.safetensors")
    result, out = merge(tmp_path, [entry(lora)])
    assert any("llm_adapter" in text for text in result.warnings)
    assert result.stats.modules == 2
    assert any("llm_adapter_out_proj" in key for key in reference_tensors(out))


def test_a_name_the_recipe_stores_in_another_form_is_reported(tmp_path: Path) -> None:
    odd = make_lora(tmp_path, "a​b.safetensors")
    check = check_lora_merge(request_for([entry(odd)]))
    assert Code.RECORDED_NAME_DIFFERS in {f.code for f in check.report.warnings}


def heavy_metadata(path_dir: Path, name: str, seed: int = 1) -> Path:
    from anima_merger.core.lora_merge_metadata import MAX_METADATA_BYTES

    note = "\U0001f600" * (MAX_METADATA_BYTES // 12 + 10)  # twelve characters each in the header
    return make_lora(path_dir, name, seed=seed, metadata={"note": note})


def test_metadata_that_would_not_fit_fails_in_check_and_before_any_hashing_or_energy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.core.lora_merge_errors import MetadataTooLarge

    a = heavy_metadata(tmp_path, "a.safetensors")
    with pytest.raises(MetadataTooLarge):
        check_lora_merge(request_for([entry(a)], metadata="all"))

    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("work started before the metadata was checked")

    monkeypatch.setattr("anima_merger.core.lora_merge.hash_files", forbidden)
    monkeypatch.setattr("anima_merger.core.lora_merge.measure_energy", forbidden)
    before = set(names_in_dir(tmp_path))
    for options in ({"metadata": "all"}, {"metadata": "first", "mode": "svd", "rank": 2}):
        with pytest.raises(MetadataTooLarge):
            merge(tmp_path, [entry(a)], **options)
    assert set(names_in_dir(tmp_path)) == before


def test_the_metadata_is_built_once_per_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.core.lora_merge_metadata import build_metadata as real

    calls: list[int] = []

    def spy(*args: object, **kwargs: object) -> object:
        calls.append(1)
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("anima_merger.core.lora_merge.build_metadata", spy)
    a = make_lora(tmp_path, "a.safetensors", metadata={"ss_tag_frequency": '{"s": {"t": 1}}'})
    result, out = merge(tmp_path, [entry(a)], mode="svd", rank=1)
    assert len(calls) == 1
    stored = read_header(out).metadata
    assert stored[RECIPE_KEY] == result.recipe.to_json()  # the final recipe, with energy
    assert result.recipe.energy_kept is not None and result.recipe.loras[0].sha256
    check_lora_merge(request_for([entry(a)]))
    assert len(calls) == 2


@pytest.mark.parametrize("include", [True, False])
def test_the_text_encoder_finding_names_each_file_once_in_plain_words(
    tmp_path: Path, include: bool
) -> None:
    a = make_lora(tmp_path, "a.safetensors", text_encoder=True)
    b = make_lora(tmp_path, "b.safetensors", text_encoder=True, seed=2)
    codes = {Code.MERGE_TEXT_ENCODER_UNVERIFIED, Code.LORA_HAS_TEXT_ENCODER}
    one = check_lora_merge(request_for([entry(a)], include_text_encoder=include))
    (finding,) = [f for f in one.report.warnings if f.code in codes]
    assert finding.message.startswith(f"{str(a)!r}: this LoRA has a text encoder part (196 modules")
    assert finding.message.count(str(a)) == 1 and "for example" not in finding.message
    two = check_lora_merge(request_for([entry(a), entry(b)], include_text_encoder=include))
    found = [f for f in two.report.warnings if f.code in codes]
    assert len(found) == 2
    for finding, path in zip(found, (a, b), strict=True):
        assert finding.message.startswith(f"{str(path)!r}: this LoRA has")
        assert finding.message.count(str(path)) == 1

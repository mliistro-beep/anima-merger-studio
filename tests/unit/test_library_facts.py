"""read_file_facts: what one LoRA header says, for the Library (no tensor data but the alphas)."""

import json
import os
import struct
from pathlib import Path

from anima_merger.library.facts import read_file_facts
from anima_merger.library.model import READER_VERSION
from tests.synthetic.writers import write_lora
from tests.unit.cli_analyze_lora_helpers import make_loha
from tests.unit.library_helpers import make_epoch


def test_a_kohya_epoch_gives_its_training_tags_and_shape(tmp_path: Path) -> None:
    path = make_epoch(
        tmp_path / "run", "acl", 3, rank=4, metadata={"ss_resolution": "(1024, 1024)"}
    )

    facts = read_file_facts(path)

    stat = path.stat()
    assert facts.path == path and facts.size == stat.st_size and facts.mtime_ns == stat.st_mtime_ns
    assert facts.reader == READER_VERSION and facts.problem is None
    assert facts.run_name == "acl" and facts.epoch == 3 and facts.suffix == 3
    assert facts.steps == 300 and facts.title == "ACL"
    assert facts.blocks == 28 and facts.blocks_how == "guess"
    assert facts.file_format == "kohya" and facts.variants == ()
    assert facts.rank_min == facts.rank_max == 4
    assert facts.alpha_min == facts.alpha_max == 2.0
    assert facts.modules > 0 and facts.text_encoder is False
    assert facts.triggers == ("acl",)
    assert [(tag.tag, tag.count) for tag in facts.tags] == [
        ("1girl", 20),
        ("acl", 20),
        ("smile", 10),
    ]
    assert facts.images == 20
    groups = {(s.group, s.key): s.value for s in facts.settings}
    assert groups[("training", "ss_optimizer")] == "AdamW8bit"
    assert groups[("training", "ss_epoch")] == "3"
    assert groups[("tool", "modelspec.title")] == "ACL"
    assert groups[("dataset", "resolution")] == "1024x1024"
    assert facts.sha256 is None


def test_without_output_name_the_run_is_the_file_name_without_the_epoch(tmp_path: Path) -> None:
    path = write_lora(tmp_path / "my-style-000002.safetensors", blocks=28, fmt="peft")

    facts = read_file_facts(path)

    assert facts.run_name == "my-style" and facts.suffix == 2 and facts.epoch is None
    assert facts.file_format == "peft" and facts.triggers == () and facts.tags == ()
    assert facts.images is None and facts.title is None


def test_a_text_encoder_part_is_noticed(tmp_path: Path) -> None:
    path = write_lora(tmp_path / "te.safetensors", blocks=28, text_encoder=True)
    assert read_file_facts(path).text_encoder is True


def test_a_variant_is_named_and_has_no_ranks(tmp_path: Path) -> None:
    facts = read_file_facts(make_loha(tmp_path))
    assert facts.variants and facts.problem is None
    assert facts.rank_min is None and facts.run_name == "loha"


def test_a_file_that_is_not_a_lora_is_kept_with_its_problem(tmp_path: Path) -> None:
    path = tmp_path / "broken-000001.safetensors"
    path.write_bytes(b"\x10\x00\x00\x00\x00\x00\x00\x00not json at all!")

    facts = read_file_facts(path)

    assert facts.problem is not None and "broken-000001.safetensors" in facts.problem
    assert facts.run_name == "broken" and facts.suffix == 1 and facts.modules == 0


def test_a_hostile_output_name_is_not_used_and_the_file_name_names_the_run(
    tmp_path: Path,
) -> None:
    path = make_epoch(tmp_path, "x", 1, metadata={"ss_output_name": "evil\u202ename"})
    assert read_file_facts(path).run_name == "x"


def test_the_stat_is_taken_before_the_header_is_read(tmp_path: Path) -> None:
    path = make_epoch(tmp_path, "acl", 1)
    os.utime(path, ns=(1_000_000_000, 2_000_000_000))
    assert read_file_facts(path).mtime_ns == 2_000_000_000


def test_a_file_made_by_this_app_is_its_own_entry_not_an_epoch(tmp_path: Path) -> None:
    path = make_epoch(
        tmp_path,
        "acl",
        2,
        metadata={"anima_merger.remapped_to_blocks": "40"},
    ).rename(tmp_path / "acl_remap40.safetensors")

    facts = read_file_facts(path)

    assert facts.made_by_app is True and facts.run_name == "acl_remap40"
    assert read_file_facts(make_epoch(tmp_path, "acl", 1)).made_by_app is False


def test_an_alpha_that_is_not_a_finite_number_makes_the_file_unreadable(tmp_path: Path) -> None:
    path = write_lora(tmp_path / "nan.safetensors", blocks=28, rank=4, alpha_dtype="F32")
    with path.open("r+b") as handle:  # every alpha tensor becomes NaN, as in a damaged file
        size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(size))
        for key, entry in header.items():
            if key.endswith(".alpha"):
                handle.seek(8 + size + entry["data_offsets"][0])
                handle.write(struct.pack("<f", float("nan")))

    facts = read_file_facts(path)

    assert facts.problem is not None and "damaged" in facts.problem
    assert facts.alpha_min is None and facts.alpha_max is None  # nothing JSON cannot hold

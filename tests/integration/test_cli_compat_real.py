"""`anima-merger compat` on real LoRAs (read only), against the calibration study.

Files come from ANIMA_MERGER_TEST_MODELS (a test is skipped when a file is not there), like in
`test_compat_real.py`. acl against ngl (same subject, different images) is the pair of the study:
cosine 0.083, green. Two epochs of one LoRA (blb epoch 4 against the final one) are a conflict:
red, with a lower-strength suggestion. Run it under a memory cap.
"""

import csv
import json
import re
from pathlib import Path

import pytest

from anima_merger.cli import main
from tests.integration.test_compat_real import ACL, BLB, BLB_EPOCH_4, NGL, STUDY_ACL_NGL
from tests.real_files import real_headers
from tests.unit.compat_cli_helpers import cells, section

pytestmark = pytest.mark.integration

STRENGTH = re.compile(r"--strength (\d+(?:\.\d+)?)")
LORA_OF = re.compile(r"for LoRA (\d) \(")


def real_path(dirs: tuple[Path, ...], name: str) -> Path:
    found = {h.path.name: h.path for h in real_headers(dirs)}
    if name not in found:
        pytest.skip(f"the real file {name} is not in the test folders")
    return found[name]


def test_acl_and_ngl_are_green_with_the_cosine_of_the_study_and_files_are_written(
    real_models_dirs: tuple[Path, ...], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    acl, ngl = real_path(real_models_dirs, ACL), real_path(real_models_dirs, NGL)
    json_dest, csv_dest = tmp_path / "acl_ngl.json", tmp_path / "acl_ngl.csv"
    argv = [
        "compat", "--lora", str(acl), "--lora", str(ngl),
        "--json", str(json_dest), "--csv", str(csv_dest),
    ]  # fmt: skip

    assert main(argv) == 0
    captured = capsys.readouterr()
    out = captured.out
    assert captured.err == ""

    assert section(out, "Overall light:")[0].startswith("Overall light: green")
    row = next(line for line in section(out, "Pairs:") if line.lstrip().startswith("1 + 2"))
    assert cells(row)[1] == f"+{STUDY_ACL_NGL:.3f}"
    assert cells(row)[-1] == "green"
    assert len([line for line in section(out, "Blocks of") if re.match(r"\s+\d+\s", line)]) == 28
    assert section(out, "Reminder")[0] == "Reminder:"
    assert f"Written: {json_dest} (" in out and f"CSV written: {csv_dest} (" in out

    document = json.loads(json_dest.read_text(encoding="utf-8"))
    assert document["kind"] == "compat" and document["light"] == "green"
    assert document["pairs"][0]["total"]["cosine"] == pytest.approx(STUDY_ACL_NGL, abs=0.005)
    assert document["pairs"][0]["total"]["modules"] == 280
    assert str(acl.parent) not in json_dest.read_text(encoding="utf-8")

    with csv_dest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    total = next(r for r in rows if r["scope"] == "total")
    assert float(total["cosine"]) == pytest.approx(STUDY_ACL_NGL, abs=0.005)
    assert total["cosine_light"] == "green"
    assert sum(1 for r in rows if r["scope"] == "block") == 28


def test_two_epochs_of_the_same_lora_are_red_with_a_lower_strength_suggestion(
    real_models_dirs: tuple[Path, ...], capsys: pytest.CaptureFixture[str]
) -> None:
    epoch, final = real_path(real_models_dirs, BLB_EPOCH_4), real_path(real_models_dirs, BLB)
    assert main(["compat", "--lora", str(epoch), "--lora", str(final)]) == 0
    out = capsys.readouterr().out

    assert section(out, "Overall light:")[0].startswith("Overall light: red")
    row = next(line for line in section(out, "Pairs:") if line.lstrip().startswith("1 + 2"))
    assert float(cells(row)[1]) > 0.5 and cells(row)[-1] == "red"
    suggestions = "\n".join(section(out, "Suggestions"))
    assert "[probabile]" in suggestions
    found = STRENGTH.search(suggestions)
    assert found is not None
    strength = float(found.group(1))
    assert 0.0 < strength < 1.0
    target = LORA_OF.search(suggestions)
    assert target is not None
    before = float(cells(row)[5])

    # the suggestion, typed as printed, lowers the strength of the sum
    paths = [str(epoch), str(final)]
    argv = []
    for number, path in enumerate(paths, start=1):
        argv += ["--lora", path] + (
            ["--strength", found.group(1)] if number == int(target[1]) else []
        )
    assert main(["compat", *argv]) == 0
    again = next(
        line
        for line in section(capsys.readouterr().out, "Pairs:")
        if line.lstrip().startswith("1 + 2")
    )
    assert float(cells(again)[5]) < before

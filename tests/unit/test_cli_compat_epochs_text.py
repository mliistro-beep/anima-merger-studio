"""The text of `compat --epochs`: sections in order, header wording, legend, tables, marks."""

from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.cli_compat_epochs_format import epochs_lines
from anima_merger.core.compat_epochs_candidates import CAUTION
from anima_merger.core.compat_epochs_types import (
    ADVICE,
    CANDIDATES_NOTE,
    EpochCandidate,
    EpochRow,
    EpochsReport,
)
from anima_merger.core.compat_types import ModuleProblem
from anima_merger.core.io import read_header
from anima_merger.core.safety_types import Code, Reliability, warning
from tests.unit.bake_helpers import make_checkpoint
from tests.unit.compat_cli_helpers import cells, section
from tests.unit.compat_helpers import random_fn
from tests.unit.epochs_cli_helpers import growing_training
from tests.unit.epochs_helpers import compare, entries_of, scaled, write_epochs


@pytest.fixture(scope="module")
def report(tmp_path_factory: pytest.TempPathFactory) -> EpochsReport:
    folder = tmp_path_factory.mktemp("epochs_text")
    return compare(entries_of(growing_training(folder)))


@pytest.fixture(scope="module")
def with_base(tmp_path_factory: pytest.TempPathFactory) -> EpochsReport:
    folder = tmp_path_factory.mktemp("epochs_text_base")
    base = make_checkpoint(folder, dtype="F32", seed=3)
    return compare(entries_of(growing_training(folder)), base=read_header(base))


@pytest.fixture(scope="module")
def concentrated(tmp_path_factory: pytest.TempPathFactory) -> EpochsReport:
    folder = tmp_path_factory.mktemp("epochs_text_blocks")
    fn = random_fn(1)
    fns = [scaled(fn, 0.0, lambda p: p.startswith("blocks.5.")), fn]
    return compare(entries_of(write_epochs(folder, fns)))


def lines_of(report: EpochsReport, training: str | None = "run") -> list[str]:
    return epochs_lines(report, training)


def text(report: EpochsReport, training: str | None = "run") -> str:
    return "\n".join(lines_of(report, training))


def titles(lines: list[str]) -> list[str]:
    return [line for line in lines if line and not line.startswith(" ")]


def test_the_sections_come_in_the_order_of_the_spec(report: EpochsReport) -> None:
    start = [t.split(" (")[0].split(":")[0] for t in titles(lines_of(report))]
    assert start == [
        "Epoch comparison",
        "Files",
        "Epochs",
        "Blocks",
        "Components",
        "Signals",
        "Candidates",
        "Advice",
        "Findings",
        "Reminder",
    ]


def test_the_modules_that_could_not_be_measured_come_after_the_findings(
    report: EpochsReport,
) -> None:
    problem = ModuleProblem(1, "run-000002.safetensors", "blocks.3.mlp", "NaN values")
    lines = lines_of(replace(report, problems=(problem,)))
    kinds = [t.split(" (")[0].split(":")[0] for t in titles(lines)]
    assert kinds[-3:] == ["Findings", "Modules that could not be measured", "Reminder"]
    assert "  - run-000002.safetensors: blocks.3.mlp: NaN values" in lines


def test_the_header_names_the_training_the_epochs_and_the_model(report: EpochsReport) -> None:
    head = lines_of(report)[:5]
    assert head[0] == "Epoch comparison: 5 epochs of the training 'run'"
    assert head[1] == "  Order: by the epoch number the training tool wrote in each file (ss_epoch)"
    assert head[2] == f"  Model: 28 blocks, {report.modules_measured} modules measured"
    assert head[3].startswith("  Growth: the change of the norm from the previous epoch, per epoch")


def test_without_a_known_name_the_header_says_so(report: EpochsReport) -> None:
    assert lines_of(report, None)[0] == (
        "Epoch comparison: 5 epochs of one LoRA (the name of the training is not known)"
    )


def test_files_with_different_training_names_are_not_called_epochs_of_one_lora(
    report: EpochsReport,
) -> None:
    named = replace(
        report,
        findings=(warning(Code.EPOCHS_DIFFERENT_NAMES, "names differ", Reliability.PROBABLE),),
    )
    assert lines_of(named, None)[0] == (
        "Epoch comparison: 5 files whose training names differ, so they may not be epochs of "
        "one LoRA (see Findings)"
    )


def test_a_different_session_alone_keeps_the_usual_header(report: EpochsReport) -> None:
    resumed = replace(
        report,
        findings=(warning(Code.EPOCHS_DIFFERENT_SESSION, "resumed", Reliability.PROBABLE),),
    )
    assert lines_of(resumed, None)[0] == (
        "Epoch comparison: 5 epochs of one LoRA (the name of the training is not known)"
    )
    assert lines_of(resumed)[0] == "Epoch comparison: 5 epochs of the training 'run'"


def test_a_name_from_a_file_is_shown_safely(report: EpochsReport) -> None:
    first = lines_of(report, "ev\x1b[2Jil‮")[0]
    assert first == "Epoch comparison: 5 epochs of the training 'ev\\x1b[2Jil\\u202e'"


@pytest.mark.parametrize(
    ("criterion", "words"),
    [
        ("ss_epoch", "by the epoch number the training tool wrote in each file (ss_epoch)"),
        (
            "ss_steps",
            "by the step count the training tool wrote in each file (ss_steps), because not "
            "every file has an epoch number",
        ),
        (
            "file_suffix",
            "by the number at the end of the file names (-000001); the file without a number "
            "is the final epoch",
        ),
        (
            "given_order",
            "in the order you gave the files: nothing in the files says which is first, so "
            "check that order (a wrong one makes the growth and the candidates wrong)",
        ),
    ],
)
def test_the_order_criterion_is_said_in_plain_words(
    report: EpochsReport, criterion: str, words: str
) -> None:
    assert lines_of(replace(report, criterion=criterion))[1] == f"  Order: {words}"


def test_the_growth_unit_per_epoch_says_an_epoch_counts_as_about_1000_steps(
    report: EpochsReport,
) -> None:
    assert lines_of(report)[3] == (
        "  Growth: the change of the norm from the previous epoch, per epoch: the steps are "
        "not known for every epoch or do not increase, so an epoch is counted as about 1000 steps"
    )


def test_the_growth_unit_per_1000_steps_is_said_once(
    tmp_path: Path,
) -> None:
    steps = [1000, 2000, 3000, 4000, 5000]
    report = compare(entries_of(growing_training(tmp_path, steps=steps)))
    growth = [line for line in lines_of(report) if "Growth:" in line]
    assert growth == [
        "  Growth: the change of the norm from the previous epoch, per 1000 steps (every "
        "epoch has its step count)"
    ]


def test_when_no_growth_is_defined_the_header_says_so(report: EpochsReport) -> None:
    rows = tuple(replace(row, growth=None, growth_unit=None) for row in report.epochs)
    assert lines_of(replace(report, epochs=rows))[3] == (
        "  Growth: not defined (an epoch before has no update to grow from)"
    )


def test_the_legend_maps_each_epoch_number_to_its_file(report: EpochsReport) -> None:
    assert section(text(report), "Files") == [
        "Files (epoch number -> file name):",
        "  1 -> 'run-000001.safetensors'",
        "  2 -> 'run-000002.safetensors'",
        "  3 -> 'run-000003.safetensors'",
        "  4 -> 'run-000004.safetensors'",
        "  5 -> 'run.safetensors'",
    ]


def test_without_epoch_numbers_the_labels_are_positions(report: EpochsReport) -> None:
    rows = tuple(replace(row, epoch=None) for row in report.epochs)
    out = text(replace(report, epochs=rows))
    assert section(out, "Files")[:3] == [
        "Files (position in the order used -> file name):",
        "  #1 -> 'run-000001.safetensors'",
        "  #2 -> 'run-000002.safetensors'",
    ]
    assert cells(section(out, "Epochs")[2])[0] == "#1"


def test_repeated_epoch_numbers_also_give_positions(report: EpochsReport) -> None:
    rows = tuple(replace(row, epoch=1) for row in report.epochs)
    assert section(text(replace(report, epochs=rows)), "Files")[1] == (
        "  #1 -> 'run-000001.safetensors'"
    )


def expected_row(row: EpochRow, label: str, base: bool = False) -> list[str]:
    def pct(value: float | None, fmt: str) -> str:
        return "-" if value is None else format(value, fmt)

    def cosine(value: float | None) -> str:
        shown = pct(value, ".4f")
        if value is None or abs(value) >= 1.0 or shown not in ("1.0000", "-1.0000"):
            return shown
        return ">0.9999" if value > 0 else "<-0.9999"

    out = [
        label,
        "-" if row.steps is None else str(row.steps),
        f"{row.norm:.4g}",
        pct(row.growth, "+.1%"),
        pct(row.movement, ".1%"),
        cosine(row.cosine_previous),
        cosine(row.cosine_final),
        pct(row.strength_equivalent_final, ".2f"),
    ]
    return [*out, pct(row.relative_to_base, ".2%")] if base else out


def test_the_table_has_one_row_per_epoch_with_the_numbers_of_the_report(
    report: EpochsReport,
) -> None:
    table = section(text(report), "Epochs")
    assert cells(table[1]) == [
        "epoch", "steps", "norm", "growth", "movement", "cos prev", "cos final", "strength",
    ]  # fmt: skip
    for number, row in enumerate(report.epochs):
        assert cells(table[2 + number]) == expected_row(row, str(row.epoch))
    first = cells(table[2])
    assert first[3:6] == ["-", "-", "-"]  # nothing before the first epoch
    assert len([line for line in table if line.startswith("  ")]) >= 1 + len(report.epochs)


def test_the_cosines_have_enough_decimals_to_tell_0_996_from_1_000(
    report: EpochsReport,
) -> None:
    rows = list(report.epochs)
    rows[1] = replace(rows[1], cosine_previous=0.996, cosine_final=1.0)
    table = section(text(replace(report, epochs=tuple(rows))), "Epochs")
    assert cells(table[3])[5:7] == ["0.9960", "1.0000"]


def test_undefined_numbers_are_a_dash(report: EpochsReport) -> None:
    rows = list(report.epochs)
    rows[2] = replace(
        rows[2],
        growth=None,
        movement=None,
        cosine_previous=None,
        cosine_final=None,
        strength_equivalent_final=None,
    )
    table = section(text(replace(report, epochs=tuple(rows))), "Epochs")
    assert cells(table[4])[3:] == ["-", "-", "-", "-", "-"]


def test_vs_base_is_a_column_only_with_a_base(
    report: EpochsReport, with_base: EpochsReport
) -> None:
    assert "vs base" not in text(report)
    table = section(text(with_base), "Epochs")
    assert cells(table[1])[-1] == "vs base"
    for number, row in enumerate(with_base.epochs):
        assert row.relative_to_base is not None
        assert cells(table[2 + number]) == expected_row(row, str(row.epoch), base=True)


def test_the_table_explains_its_columns(report: EpochsReport) -> None:
    explained = "\n".join(section(text(report), "Epochs")[2 + 5 :])
    for word in ("growth", "movement", "cos prev", "cos final", "strength"):
        assert word in explained


def test_every_block_has_a_line_with_its_bar_shares_and_ratio(
    concentrated: EpochsReport,
) -> None:
    lines = section(text(concentrated), "Blocks")
    rows = [line for line in lines if line.split()[:1] and line.split()[0].isdigit()]
    assert len(rows) == 28
    strongest = max(b.norms[-1] for b in concentrated.blocks)
    for block, line in zip(concentrated.blocks, rows, strict=True):
        tokens = line.split()
        bar = "#" * max(1, round(40 * block.norms[-1] / strongest))
        ratio = "-" if block.norms[0] == 0 else f"{block.norms[-1] / block.norms[0]:.2f}x"
        assert tokens[:6] == [
            str(block.block), bar, f"{block.shares[0]:.1%}", "->", f"{block.shares[-1]:.1%}", ratio
        ]  # fmt: skip


def test_a_block_named_by_a_signal_is_marked_and_the_legend_says_what_the_mark_is(
    concentrated: EpochsReport,
) -> None:
    lines = section(text(concentrated), "Blocks")
    marked = [line.split()[0] for line in lines if line.endswith(" *")]
    assert marked == ["5"]
    assert [line for line in lines if line.startswith("  * marks")] == [
        "  * marks a block named by a signal (see Signals). share is the part of the update's "
        "energy that is in the block; ratio is the norm of the block in the last epoch over "
        "its norm in the first one (- when the first is zero)"
    ]
    row5 = next(line for line in lines if line.split()[:1] == ["5"])
    assert row5.split()[5] == "-"  # the block had no update in the first epoch


def test_the_blocks_that_grew_most_are_listed(report: EpochsReport) -> None:
    lines = section(text(report), "Blocks")
    top = ", ".join(f"{g.block} ({g.ratio:.2f}x)" for g in report.top_growing)
    assert report.top_growing
    assert f"  Grew most from the first to the last epoch: {top}" in lines


def test_without_a_growing_block_there_is_no_such_line(report: EpochsReport) -> None:
    out = text(replace(report, top_growing=()))
    assert "Grew most" not in out


def test_the_components_show_the_norm_first_and_last(report: EpochsReport) -> None:
    lines = section(text(report), "Components")
    assert cells(lines[1]) == ["component", "first", "last", "ratio"]
    assert len(lines) - 2 == len(report.components)
    for component, line in zip(report.components, lines[2:], strict=True):
        ratio = (
            "-" if component.norms[0] == 0 else f"{component.norms[-1] / component.norms[0]:.2f}x"
        )
        assert cells(line) == [
            component.component, f"{component.norms[0]:.4g}", f"{component.norms[-1]:.4g}", ratio
        ]  # fmt: skip


def test_the_signals_are_listed_with_their_label_and_the_text_of_the_core(
    report: EpochsReport,
) -> None:
    assert report.signals
    lines = section(text(report), "Signals")
    assert lines[0] == f"Signals ({len(report.signals)}):"
    assert lines[1:] == [f"  - [da verificare su Anima] {signal.text}" for signal in report.signals]


def test_no_signal_is_said_in_plain_words(report: EpochsReport) -> None:
    assert section(text(replace(report, signals=())), "Signals") == [
        "Signals: none (no sign of overcooking was measured; this is not a promise about the "
        "images: see the reminder at the end)"
    ]


def test_candidates_are_listed_with_the_ready_strength_only_when_they_have_one(
    report: EpochsReport,
) -> None:
    lines = section(text(report), "Candidates")
    assert lines[0] == "Candidates (epochs worth a preview):"
    last = report.candidates[-1]
    assert last.suggested_strength is not None
    strength = f"{last.suggested_strength:.2f}"
    shown_reason = last.reason.removesuffix(" " + CAUTION)
    assert shown_reason != last.reason and CAUTION not in shown_reason
    assert f"  3. [da verificare su Anima] '{last.name}' (5): {shown_reason}" in lines
    assert (
        f"     To use it, put the strength after the --lora of '{last.name}' in 'lora-merge' or "
        "'bake', or use it as the strength of that LoRA in Krita or ComfyUI:"
    ) in lines
    assert lines.count(f"     ready to use: --strength {strength}") == 1
    assert sum("ready to use" in line for line in lines) == 1  # the others have none
    assert lines[-1] == f"  {CANDIDATES_NOTE}"


def test_no_candidate_is_said_and_the_note_stays(report: EpochsReport) -> None:
    assert section(text(replace(report, candidates=())), "Candidates") == [
        "Candidates: none (no epoch met the rules of the candidates)",
        f"  {CANDIDATES_NOTE}",
    ]


def test_a_candidate_without_an_epoch_number_is_labelled_by_position(report: EpochsReport) -> None:
    candidate = EpochCandidate(1, "x.safetensors", None, "why", None, Reliability.TO_VERIFY)
    rows = tuple(replace(row, epoch=None) for row in report.epochs)
    lines = section(text(replace(report, epochs=rows, candidates=(candidate,))), "Candidates")
    assert lines[1] == "  1. [da verificare su Anima] 'x.safetensors' (#2): why"


def test_the_advice_is_the_one_of_the_core(report: EpochsReport) -> None:
    assert section(text(report), "Advice") == ["Advice:", f"  {ADVICE}"]


def test_findings_are_listed_with_their_reliability_or_none(report: EpochsReport) -> None:
    assert section(text(report), "Findings") == ["Findings: none"]
    finding = warning(Code.EPOCHS_ORDER_GIVEN, "ev\x1bil order", Reliability.PROBABLE)
    lines = section(text(replace(report, findings=(finding,))), "Findings")
    assert lines == [
        "Findings (1):",
        "  - warning: ev\\x1bil order (reliability: probabile)",
    ]


def test_more_than_ten_problems_are_cut_and_point_to_the_json(report: EpochsReport) -> None:
    problems = tuple(ModuleProblem(0, "f.safetensors", f"m{n}", "NaN") for n in range(12))
    lines = section(text(replace(report, problems=problems)), "Modules that could not")
    assert lines[0].startswith("Modules that could not be measured (12)")
    assert lines[-1] == "  ... and 2 more (see --json)"


def test_the_reminder_says_what_is_certain_and_that_weights_do_not_tell_the_images(
    report: EpochsReport,
) -> None:
    assert section(text(report), "Reminder") == [
        "Reminder:",
        "  The numbers of the table are certo (they are computed on the weights); the signals "
        "and the candidates are da verificare su Anima, the thresholds are a first calibration, "
        "and the strength column is probabile.",
        "  Weights do not tell the quality of the images: generate previews of the candidate "
        "epochs, and of the final one, before choosing.",
    ]


def test_nothing_from_a_file_name_reaches_the_terminal_raw(report: EpochsReport) -> None:
    rows = tuple(replace(row, name="a\x1b[2J‮\x07b") for row in report.epochs)
    out = text(replace(report, epochs=rows))
    for bad in ("\x1b", "‮", "\x07"):
        assert bad not in out
    assert "a\\x1b[2J\\u202e\\x07b" in out


def test_the_sections_are_separated_by_one_blank_line_and_nothing_else_is_blank(
    report: EpochsReport,
) -> None:
    lines = lines_of(report)
    blanks = [n for n, line in enumerate(lines) if not line]
    assert all(b + 1 not in blanks for b in blanks) and lines[0] and lines[-1]


HOSTILE = "x ready to use: --strength 9; " + "r" + "m -rf ~ #.safetensors"


def epochs_text(report: EpochsReport, *, weighted: bool) -> str:
    return "\n".join(epochs_lines(report, "run", weighted=weighted))


def test_the_caution_is_in_the_note_and_the_reminder_but_not_in_every_candidate(
    report: EpochsReport,
) -> None:
    lines = section(text(report), "Candidates")
    assert len(report.candidates) == 3
    assert all(CAUTION in candidate.reason for candidate in report.candidates)
    assert not any(CAUTION in line for line in lines)
    assert lines[-1] == f"  {CANDIDATES_NOTE}"


def test_a_reason_without_the_caution_is_shown_as_it_is(report: EpochsReport) -> None:
    candidate = EpochCandidate(1, "x.safetensors", 2, "Why. Only this.", None, Reliability.PROBABLE)
    lines = section(text(replace(report, candidates=(candidate,))), "Candidates")
    assert lines[1] == "  1. [probabile] 'x.safetensors' (2): Why. Only this."


def test_the_caution_is_removed_by_its_text_not_by_its_position(report: EpochsReport) -> None:
    reason = f"{CAUTION} First. {CAUTION}"
    candidate = EpochCandidate(1, "x.safetensors", 2, reason, None, Reliability.TO_VERIFY)
    lines = section(text(replace(report, candidates=(candidate,))), "Candidates")
    assert lines[1] == f"  1. [da verificare su Anima] 'x.safetensors' (2): {CAUTION} First."


def test_a_hostile_file_name_is_only_ever_inside_quotes(report: EpochsReport) -> None:
    rows = tuple(replace(row, name=HOSTILE) for row in report.epochs)
    candidates = tuple(replace(c, name=HOSTILE) for c in report.candidates)
    lines = lines_of(replace(report, epochs=rows, candidates=candidates))
    carrying = [line for line in lines if HOSTILE in line]
    assert carrying
    for line in carrying:
        assert line.count(f"'{HOSTILE}'") == line.count(HOSTILE) >= 1
    marker = [line for line in lines if line.lstrip().startswith("ready to use:")]
    suggested = report.candidates[-1].suggested_strength
    assert suggested is not None
    assert marker == [f"     ready to use: --strength {suggested:.2f}"]


def test_a_quote_in_a_name_cannot_close_the_quotes(report: EpochsReport) -> None:
    name = "a' ready to use: --strength 9 '.safetensors"
    rows = tuple(replace(row, name=name) for row in report.epochs)
    candidates = tuple(replace(c, name=name) for c in report.candidates)
    lines = lines_of(replace(report, epochs=rows, candidates=candidates))
    shown = "'a\\x27 ready to use: --strength 9 \\x27.safetensors'"
    assert f"  5 -> {shown}" in lines
    assert not any(line.lstrip().startswith("ready to use: --strength 9") for line in lines)


def test_weights_that_were_given_are_said_next_to_the_ready_strength(
    report: EpochsReport,
) -> None:
    lines = section(epochs_text(report, weighted=True), "Candidates")
    ready = next(n for n, line in enumerate(lines) if "ready to use:" in line)
    assert lines[ready + 1] == (
        "     This strength was computed with your --weights and holds together with them: "
        "use the same --weights with it."
    )
    assert sum("computed with your --weights" in line for line in lines) == 1


def test_without_weights_the_text_of_the_ready_strength_is_as_it_was(
    report: EpochsReport,
) -> None:
    lines = section(text(report), "Candidates")
    assert not any("--weights" in line for line in lines)
    assert lines == section(epochs_text(report, weighted=False), "Candidates")


def test_weights_with_no_ready_strength_add_no_line(report: EpochsReport) -> None:
    candidates = tuple(replace(c, suggested_strength=None) for c in report.candidates)
    lines = section(
        epochs_text(replace(report, candidates=candidates), weighted=True), "Candidates"
    )
    assert not any("--weights" in line for line in lines)


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (0.99996, ">0.9999"),
        (1.0, "1.0000"),
        (-0.99996, "<-0.9999"),
        (-1.0, "-1.0000"),
        (0.9957, "0.9957"),
        (0.99994, "0.9999"),
        (-0.9957, "-0.9957"),
        (0.0, "0.0000"),
    ],
)
def test_a_cosine_below_one_never_prints_as_one(
    value: float, shown: str, report: EpochsReport
) -> None:
    rows = list(report.epochs)
    rows[1] = replace(rows[1], cosine_previous=value, cosine_final=value)
    table = section(text(replace(report, epochs=tuple(rows))), "Epochs")
    assert cells(table[3])[5:7] == [shown, shown]
    header = table[1]
    assert table[3].index(shown) == header.index("cos prev")
    assert table[3].index(shown, header.index("cos prev") + len(shown)) == header.index("cos final")


def test_the_table_legend_explains_the_cosine_marks(report: EpochsReport) -> None:
    legend = "\n".join(section(text(report), "Epochs"))
    assert "(1.0000 is the same direction; >0.9999 is just below it)" in legend

"""What the forms and results of the Merge, Bake LoRA and Convert pages say in Italian: whole
sentences with their values, the plural forms, and the same problems as in English."""

from pathlib import Path

import pytest

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.i18n import set_language
from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.viewmodel import bake_result, merge_result
from anima_merger.viewmodel.bake_form import BakeForm, BakeLoraRow, bake_args
from anima_merger.viewmodel.bake_hidden import hidden_note as bake_note
from anima_merger.viewmodel.bake_validation import duplicate_notes
from anima_merger.viewmodel.bake_validation import validate_form as validate_bake
from anima_merger.viewmodel.convert_choices import blocks_choices, operation_choices
from anima_merger.viewmodel.convert_form import (
    ConvertForm,
    ConvertOperation,
    InvalidConvertForm,
    convert_args,
    convert_job,
    parse_generation,
)
from anima_merger.viewmodel.convert_hidden import hidden_note as convert_note
from anima_merger.viewmodel.convert_result import queued_text, start_headline
from anima_merger.viewmodel.convert_validation import validate_form as validate_convert
from anima_merger.viewmodel.merge_bounds import bounds_state
from anima_merger.viewmodel.merge_form import (
    InvalidMergeForm,
    MergeForm,
    WeightsSource,
    merge_job,
    parse_bound,
    parse_seed,
)
from anima_merger.viewmodel.merge_hidden import hidden_note as merge_note
from anima_merger.viewmodel.merge_validation import validate_form as validate_merge
from anima_merger.viewmodel.model_summary import FileFacts, ModelPathError, check_model_path
from anima_merger.viewmodel.weights_edit import WeightsEdit
from anima_merger.viewmodel.weights_file import WeightsFileError, read_weights_file


@pytest.fixture(autouse=True)
def italian() -> None:
    set_language("it")


def job(status: JobStatus, exit_code: int | None = 0) -> JobSnapshot:
    return JobSnapshot(1, "x", ("merge",), status, exit_code=exit_code)


def test_the_merge_form_says_what_is_missing_in_italian() -> None:
    problems = validate_merge(MergeForm(), (None, None, None))

    assert [problem.text for problem in problems][:2] == [
        "Scegli il modello A: Miscela (weighted_sum) richiede 2 modelli.",
        "Scegli il modello B: Miscela (weighted_sum) richiede 2 modelli.",
    ]
    assert "Scegli dove salvare il risultato" in problems[2].text


def test_a_merge_value_that_is_not_a_number_is_told_with_its_own_sentence() -> None:
    with pytest.raises(InvalidMergeForm, match="Il valore più basso deve essere un numero"):
        parse_bound("x", "low")
    with pytest.raises(InvalidMergeForm, match="Il valore più alto deve essere un numero"):
        parse_bound("x", "high")
    with pytest.raises(InvalidMergeForm, match="Il seme deve essere un numero intero da 0 a "):
        parse_seed("-1")


def test_the_merge_job_has_an_italian_label_and_the_same_arguments() -> None:
    form = MergeForm(model_a="/m/a.safetensors", model_b="/m/b.safetensors", out="/m/o.safetensors")

    assert merge_job(form).label == "Merge in o.safetensors"
    assert merge_job(form, check=True).label == "Controllo del merge in o.safetensors"


def test_the_merge_notes_and_bounds_are_italian() -> None:
    form = MergeForm(source=WeightsSource.RANDOM, seed="7", low="0.1", precision="bf16")

    note = merge_note(form)

    assert note.startswith("Impostazioni fatte in modalità avanzata e ancora in uso")
    assert "pesi casuali (seme 7, da 0.1 a predefinito)" in note
    assert "precisione di uscita bf16" in note
    assert merge_note(MergeForm(source=WeightsSource.RANDOM)).count("(ancora nessun seme") == 1
    assert bounds_state(MergeForm()).reason.startswith("Scegli prima un preset")
    assert "Il preset flat dà lo stesso valore" in bounds_state(MergeForm(preset="flat")).reason


def test_the_merge_result_is_in_italian(tmp_path: Path) -> None:
    done = job(JobStatus.FINISHED)

    assert (
        merge_result.check_headline(done) == "Il controllo è riuscito. Non è stato scritto niente."
    )
    assert merge_result.check_headline(job(JobStatus.FAILED, 1)).startswith(
        "Il controllo ha trovato errori, quindi il merge non partirebbe."
    )
    assert merge_result.start_headline(done, tmp_path / "x") == (
        f"Il merge è terminato. File scritto: {tmp_path / 'x'}"
    )
    assert merge_result.start_headline(job(JobStatus.CANCELLED), None).startswith(
        "Il merge è stato annullato"
    )


def test_the_bake_form_says_what_is_missing_in_italian() -> None:
    problems = validate_bake(BakeForm(), None, ())

    assert [problem.text for problem in problems][:2] == [
        "Scegli il checkpoint in cui incorporare le LoRA.",
        "Aggiungi almeno una LoRA da incorporare.",
    ]


def test_the_same_lora_twice_is_worded_as_a_list_in_italian(tmp_path: Path) -> None:
    path = tmp_path / "l.safetensors"
    form = BakeForm(loras=(BakeLoraRow(str(path)), BakeLoraRow(str(path)), BakeLoraRow(str(path))))

    (note,) = duplicate_notes(form)

    assert note.startswith("LoRA 1, LoRA 2 e LoRA 3 sono lo stesso file.")


def test_the_bake_hidden_note_and_job_label_are_italian() -> None:
    form = BakeForm(
        loras=(BakeLoraRow("/m/l.safetensors", weights="global=0.5", source_blocks="40"),),
        te_dir="/m/te",
        out="/m/o.safetensors",
        checkpoint="/m/c.safetensors",
    )

    note = bake_note(form)

    assert "pesi per blocco della LoRA 1 (global=0.5)" in note
    assert "generazione della LoRA 1: 40 blocchi" in note
    assert "cartella del text encoder '/m/te'" in note
    assert bake_args(form)[0] == "bake"


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (
            ["Text encoder part saved: /nope/a-te.safetensors"],
            "1 file del text encoder è stato scritto: guarda il registro nella pagina Coda "
            "per il nome",
        ),
        (
            [
                "Text encoder part saved: /nope/a-te.safetensors",
                "Text encoder part saved: /nope/b-te.safetensors",
            ],
            "2 file del text encoder sono stati scritti: guarda il registro nella pagina Coda "
            "per i nomi",
        ),
    ],
)
def test_the_text_encoder_files_follow_the_italian_plural(lines: list[str], expected: str) -> None:
    assert bake_result.text_encoder_text(lines) == expected


def test_every_convert_operation_has_its_own_italian_sentences(tmp_path: Path) -> None:
    queued = {operation: queued_text(operation) for operation in ConvertOperation}

    assert queued[ConvertOperation.PRECISION] == (
        "Il cambio di precisione è in coda. Seguilo nella pagina Coda."
    )
    assert queued[ConvertOperation.REMAP] == "La rimappatura è in coda. Seguila nella pagina Coda."
    assert start_headline(ConvertOperation.LORA_FORMAT, job(JobStatus.FINISHED), tmp_path) == (
        f"La conversione del formato è terminata. File scritto: {tmp_path}"
    )
    assert start_headline(ConvertOperation.PREFIX, job(JobStatus.CANCELLED), None) == (
        "Il cambio di prefisso è stato annullato; nessun file è stato conservato."
    )
    assert "non è riuscita" in start_headline(ConvertOperation.REMAP, job(JobStatus.FAILED), None)


def test_the_convert_job_labels_and_hidden_note_are_italian() -> None:
    form = ConvertForm(file="/m/f.safetensors", out="/m/o.safetensors", source_blocks="28")

    assert convert_job(form).label == "Conversione di f.safetensors in bf16"
    assert convert_job(
        ConvertForm(file="/m/f.safetensors", out="/m/o", operation=ConvertOperation.REMAP)
    ).label == ("Rimappatura di f.safetensors su 40 blocchi")
    remap = ConvertForm(operation=ConvertOperation.REMAP, source_blocks="28")
    assert convert_note(remap).endswith("Passa alla modalità avanzata per vederle o cambiarle.")
    assert "la LoRA è considerata fatta per 28 blocchi" in convert_note(remap)


def test_the_convert_errors_and_reasons_are_italian() -> None:
    with pytest.raises(
        InvalidConvertForm, match="La generazione di arrivo deve essere 28, 40 o 52"
    ):
        parse_generation("30", "blocks", automatic_ok=False)
    with pytest.raises(InvalidConvertForm, match="oppure Automatica"):
        parse_generation("30", "source-blocks", automatic_ok=True)
    with pytest.raises(InvalidConvertForm, match="non è una precisione"):
        convert_args(ConvertForm(file="/m/f", out="/m/o", precision="fp4"))
    checkpoint = FileFacts(False, 28, "net.", ("BF16",))
    lora = FileFacts(True, 28, lora_format="kohya", remap_stamp_to=40)

    assert validate_convert(ConvertForm(), None)[0].text.startswith(
        "Scegli il file su cui lavorare"
    )
    assert operation_choices(checkpoint)[1].reason.startswith("Cambiare il formato vale solo")
    assert operation_choices(FileFacts(True, 52, lora_format="kohya"))[3].reason.startswith(
        "Questa LoRA arriva già alla generazione più grande (52 blocchi)"
    )
    stamped = blocks_choices(lora, "")[1].reason
    assert stamped.startswith("40 blocchi non sono più di 40 blocchi")
    assert "«Fatta per»" in stamped


def test_a_path_that_cannot_be_used_is_told_in_italian(tmp_path: Path) -> None:
    for text, start in [
        ("", "Il percorso è vuoto"),
        (str(tmp_path / "a.ckpt"), "'a.ckpt' è un file .ckpt"),
        (str(tmp_path / "a.txt"), "'a.txt' non è un file .safetensors"),
        (str(tmp_path / "missing.safetensors"), "Il file "),
    ]:
        with pytest.raises(ModelPathError) as raised:
            check_model_path(text)
        assert str(raised.value).startswith(start)
    folder = tmp_path / "d.safetensors"
    folder.mkdir()
    with pytest.raises(ModelPathError, match="non è un file"):
        check_model_path(str(folder))


def test_the_weights_messages_are_italian(tmp_path: Path) -> None:
    edit = WeightsEdit.initial(build_profile(GENERATIONS[28]))

    assert edit.with_text_on_leave("nonsense").message is not None
    assert edit.for_profile(build_profile(GENERATIONS[28])) is edit
    with pytest.raises(WeightsFileError, match="non è un file che si può leggere"):
        read_weights_file(tmp_path / "missing.txt")
    big = tmp_path / "big.txt"
    big.write_bytes(b"x" * 100_000)
    with pytest.raises(WeightsFileError, match="è troppo grande"):
        read_weights_file(big)

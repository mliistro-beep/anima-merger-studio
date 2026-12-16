"""The pages in Italian: the labels, the buttons, a problem in the form, and the exact arguments
Check and Start send to the child, the same as in English."""

from dataclasses import dataclass
from pathlib import Path

import pytest
from PySide6.QtWidgets import QLabel, QWidget

from anima_merger.i18n import set_language
from anima_merger.ui.main_window import MainWindow
from anima_merger.viewmodel.convert_form import ConvertOperation

from .bake_helpers import bake_page_of, rows_of
from .bake_helpers import fill as fill_bake
from .bake_helpers import make_files as make_bake_files
from .bake_helpers import settle as settle_bake
from .conftest import MakeWindow
from .convert_helpers import choose, convert_page_of
from .convert_helpers import fill as fill_convert
from .convert_helpers import make_files as make_convert_files
from .convert_helpers import settle as settle_convert
from .helpers import wait_until
from .lora_merge_helpers import fill as fill_lora_merge
from .lora_merge_helpers import lora_merge_page_of, rows_of_lora_merge
from .lora_merge_helpers import make_files as make_lora_merge_files
from .lora_merge_helpers import settle as settle_lora_merge
from .lora_resize_helpers import fill as fill_resize
from .lora_resize_helpers import lora_resize_page_of, make_source
from .lora_resize_helpers import settle as settle_resize
from .merge_helpers import FakeMerge, fill, page_of, settle, tiny


def texts_of(widget: QWidget) -> list[str]:
    return [label.text() for label in widget.findChildren(QLabel)]


def italian_window(make_window: MakeWindow) -> tuple[MainWindow, FakeMerge]:
    set_language("it")
    fake = FakeMerge()
    window = make_window(fake)
    window.show()
    return window, fake


@dataclass(frozen=True)
class Run:
    """What the child received in one language, and the words the page showed."""

    check_args: tuple[str, ...]
    start_args: tuple[str, ...]
    check_headline: str
    start_result: str


# -- Merge ---------------------------------------------------------------------------------


@pytest.fixture
def merge_files(tmp_path: Path) -> tuple[Path, Path, Path]:
    folder = tmp_path / "models"
    folder.mkdir()
    return (
        tiny(folder, "a.safetensors", seed=1),
        tiny(folder, "b.safetensors", seed=2),
        (tmp_path / "result.safetensors"),
    )


def run_merge(make_window: MakeWindow, language: str, files: tuple[Path, Path, Path]) -> Run:
    set_language(language)
    fake = FakeMerge()
    window = make_window(fake)
    window.show()
    page = page_of(window)
    a, b, out = files
    fill(page, a, b, out)
    page.check_button.click()
    wait_until(lambda: len(fake.calls) == 1 and not page.tracker.is_busy())
    headline = page.check_headline_label.text()
    page.start_button.click()
    wait_until(lambda: len(fake.calls) == 2 and not page.tracker.is_busy())
    result = page.result_label.text()
    out.unlink()  # the same output path in the next language
    return Run(fake.calls[0].args, fake.calls[1].args, headline, result)


def test_the_merge_page_in_italian_has_italian_labels_and_buttons(make_window: MakeWindow) -> None:
    window, _fake = italian_window(make_window)
    page = page_of(window)
    fields = page.fields
    shown = texts_of(page)

    for expected in ("Merge", "Modello A", "Modello B", "Metodo", "Preset", "File di uscita"):
        assert expected in shown
    assert (page.check_button.text(), page.start_button.text()) == ("Controlla", "Avvia")
    assert page.load_button.text() == "Carica la ricetta..."
    assert page.show_recipe_button.text() == "Mostra la ricetta"
    assert fields.method_combo.accessibleName() == "Metodo"
    assert fields.method_combo.itemText(0) == "Miscela (weighted_sum)"
    assert fields.preset_combo.itemText(0) == "Nessun preset"
    assert fields.output.browse_button.text() == "Sfoglia..."
    assert "Affidabilità" in fields.method_words_label.text()
    assert "Richiede 2 modelli." in fields.method_words_label.text()
    assert fields.preset_combo.itemData(1, 3).startswith("Lo stesso valore ovunque")


def test_the_merge_page_in_italian_tells_what_is_missing(
    make_window: MakeWindow, merge_files: tuple[Path, Path, Path]
) -> None:
    window, _fake = italian_window(make_window)
    page = page_of(window)
    settle(page)

    text = page.todo_label.text()

    assert text.startswith("Prima di poter controllare o avviare:")
    assert "Scegli il modello A: Miscela (weighted_sum) richiede 2 modelli." in text
    assert "Scegli dove salvare il risultato: un nuovo file .safetensors." in text
    assert not page.start_button.isEnabled()
    assert page.start_button.toolTip() == "Prima correggi quello che dice l'elenco qui sopra."


def test_the_merge_page_in_italian_sends_the_same_arguments_as_in_english(
    make_window: MakeWindow, merge_files: tuple[Path, Path, Path]
) -> None:
    english = run_merge(make_window, "en", merge_files)
    italian = run_merge(make_window, "it", merge_files)

    assert italian.check_args == english.check_args
    assert italian.start_args == english.start_args
    assert "--check" in italian.check_args and "--check" not in italian.start_args
    assert english.check_headline == "The check passed. Nothing was written."
    assert italian.check_headline == "Il controllo è riuscito. Non è stato scritto niente."
    assert italian.start_result.startswith("Il merge è terminato. File scritto: ")


# -- Bake LoRA -------------------------------------------------------------------------------


def run_bake(
    make_window: MakeWindow, language: str, files: tuple[Path, list[Path]], out: Path
) -> Run:
    set_language(language)
    fake = FakeMerge()
    window = make_window(fake)
    window.show()
    page = bake_page_of(window)
    fill_bake(page, files[0], files[1], out)
    rows_of(page)[0].strength_edit.setText("0.8")
    settle_bake(page)
    page.check_button.click()
    wait_until(lambda: len(fake.calls) == 1 and not page.tracker.is_busy())
    headline = page.check_headline_label.text()
    page.start_button.click()
    wait_until(lambda: len(fake.calls) == 2 and not page.tracker.is_busy())
    result = page.result_label.text()
    out.unlink()
    return Run(fake.calls[0].args, fake.calls[1].args, headline, result)


def test_the_bake_page_in_italian_has_italian_labels_and_buttons(make_window: MakeWindow) -> None:
    window, _fake = italian_window(make_window)
    page = bake_page_of(window)
    row = rows_of(page)[0]
    shown = texts_of(page)

    for expected in ("Bake LoRA", "Checkpoint", "LoRA", "LoRA 1", "Forza", "File di uscita"):
        assert expected in shown
    assert (page.check_button.text(), page.start_button.text()) == ("Controlla", "Avvia")
    assert page.load_button.text() == "Carica la ricetta..."
    assert page.fields.lora_list.add_button.text() == "Aggiungi LoRA"
    assert (row.up_button.text(), row.down_button.text(), row.remove_button.text()) == (
        "Su",
        "Giù",
        "Rimuovi",
    )
    assert row.weights_button.text() == "Pesi..."
    assert row.source_combo.itemText(0) == "Automatica"
    assert row.source_combo.itemText(1) == "28 blocchi"
    assert page.fields.lora_list.count_label.text() == "1 di 25 LoRA, applicate in quest'ordine."


def test_the_bake_page_in_italian_tells_what_is_missing(make_window: MakeWindow) -> None:
    window, _fake = italian_window(make_window)
    page = bake_page_of(window)
    settle_bake(page)

    text = page.todo_label.text()

    assert "Scegli il checkpoint in cui incorporare le LoRA." in text
    assert "Scegli il file della LoRA 1, oppure rimuovi la riga." in text
    assert not page.check_button.isEnabled()
    assert page.check_button.toolTip() == "Prima correggi quello che dice l'elenco qui sopra."


def test_the_bake_page_in_italian_sends_the_same_arguments_as_in_english(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    files = make_bake_files(tmp_path / "models")
    out = tmp_path / "baked.safetensors"

    english = run_bake(make_window, "en", files, out)
    italian = run_bake(make_window, "it", files, out)

    assert italian.check_args == english.check_args
    assert italian.start_args == english.start_args
    assert "--strength=0.8" in italian.start_args
    assert italian.check_headline == "Il controllo è riuscito. Non è stato scritto niente."
    assert italian.start_result.startswith("Il bake è terminato. File scritto: ")


# -- Merge LoRA ------------------------------------------------------------------------------


def run_lora_merge(make_window: MakeWindow, language: str, files: list[Path], out: Path) -> Run:
    set_language(language)
    fake = FakeMerge()
    window = make_window(fake)
    window.show()
    page = lora_merge_page_of(window)
    fill_lora_merge(page, files, out)
    rows_of_lora_merge(page)[0].strength_edit.setText("0.4")
    page.fields.mode_combo.select("svd")
    page.fields.rank_edit.setText("32")
    settle_lora_merge(page)
    page.check_button.click()
    wait_until(lambda: len(fake.calls) == 1 and not page.tracker.is_busy())
    headline = page.check_headline_label.text()
    page.start_button.click()
    wait_until(lambda: len(fake.calls) == 2 and not page.tracker.is_busy())
    result = page.result_label.text()
    out.unlink()
    return Run(fake.calls[0].args, fake.calls[1].args, headline, result)


def test_the_lora_merge_page_in_italian_has_italian_labels_and_buttons(
    make_window: MakeWindow,
) -> None:
    window, _fake = italian_window(make_window)
    page = lora_merge_page_of(window)
    fields = page.fields
    row = rows_of_lora_merge(page)[0]
    shown = texts_of(page)

    for expected in ("Merge LoRA", "LoRA", "LoRA 1", "Forza", "Modalità", "Rank", "File di uscita"):
        assert expected in shown
    assert (page.check_button.text(), page.start_button.text()) == ("Controlla", "Avvia")
    assert page.load_button.text() == "Carica la ricetta..."
    assert page.show_recipe_button.text() == "Mostra la ricetta"
    assert fields.mode_combo.itemText(0) == "Concat (affiancate, non si perde niente)"
    assert fields.mode_combo.itemText(1) == "SVD (riduci a un rank)"
    assert "Concat mette i rank" in fields.mode_words_label.text()
    assert "Affidabilità: certo, sui pesi." in fields.mode_words_label.text()
    assert fields.no_te_check.text() == "Lascia fuori la parte text encoder"
    assert fields.lora_list.add_button.text() == "Aggiungi LoRA"
    assert (row.up_button.text(), row.down_button.text(), row.remove_button.text()) == (
        "Su",
        "Giù",
        "Rimuovi",
    )
    assert row.weights_button.text() == "Pesi..."
    assert fields.lora_list.count_label.text() == "2 di 26 LoRA; i loro aggiornamenti si sommano."


def test_the_lora_merge_page_in_italian_tells_what_is_missing(make_window: MakeWindow) -> None:
    window, _fake = italian_window(make_window)
    page = lora_merge_page_of(window)
    settle_lora_merge(page)

    text = page.todo_label.text()
    page.fields.mode_combo.select("svd")
    settle_lora_merge(page)

    assert "Scegli il file della LoRA 1, oppure rimuovi la riga." in text
    assert "Scegli dove salvare il risultato: un nuovo file .safetensors." in text
    assert "La modalità svd ha bisogno di un rank." in page.todo_label.text()
    assert page.check_button.toolTip() == "Prima correggi quello che dice l'elenco qui sopra."


def test_the_lora_merge_page_in_italian_names_the_lora_that_decides_the_generation(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    from anima_merger.viewmodel.bake_form import BakeLoraRow
    from tests.unit.lora_merge_helpers import make_lora

    window, _fake = italian_window(make_window)
    page = lora_merge_page_of(window)
    folder = tmp_path / "gens"
    folder.mkdir()
    small = make_lora(folder, "small.safetensors", blocks=28, seed=1)
    big = make_lora(folder, "big.safetensors", blocks=40, seed=2)
    page.fields.lora_list.set_rows(
        [BakeLoraRow(str(small), weights=",".join(["1"] * 32)), BakeLoraRow(str(big))]
    )
    settle_lora_merge(page)

    assert "Il merge finisce in 40 blocchi a causa della LoRA 2" in page.todo_label.text()
    assert "Le LoRA sono fatte per generazioni diverse" in page.fields.generation_label.text()


def test_the_lora_merge_page_in_italian_sends_the_same_arguments_as_in_english(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    files = make_lora_merge_files(tmp_path / "models")
    out = tmp_path / "merged.safetensors"

    english = run_lora_merge(make_window, "en", files, out)
    italian = run_lora_merge(make_window, "it", files, out)

    assert italian.check_args == english.check_args
    assert italian.start_args == english.start_args
    assert "--mode=svd" in italian.start_args and "--check" in italian.check_args
    assert italian.check_headline == "Il controllo è riuscito. Non è stato scritto niente."
    assert italian.start_result.startswith("Il merge di LoRA è terminato. File scritto: ")


SOURCE_OF = {
    ConvertOperation.PRECISION: "ckpt",
    ConvertOperation.LORA_FORMAT: "kohya",
    ConvertOperation.PREFIX: "ckpt",
    ConvertOperation.REMAP: "kohya",
}


# -- Convert ---------------------------------------------------------------------------------


def run_convert(
    make_window: MakeWindow, language: str, source: Path, out: Path, operation: ConvertOperation
) -> tuple[tuple[str, ...], str]:
    set_language(language)
    fake = FakeMerge()
    window = make_window(fake)
    window.show()
    page = convert_page_of(window)
    fill_convert(page, source, out)
    page.fields.prefix_combo.select("model.diffusion_model.")  # the other one than the file's
    choose(page, operation)
    page.start_button.click()
    wait_until(lambda: len(fake.calls) == 1 and not page.tracker.is_busy())
    result = page.result_label.text()
    out.unlink()
    return fake.calls[0].args, result


def test_the_convert_page_in_italian_has_italian_labels_and_buttons(
    make_window: MakeWindow,
) -> None:
    window, _fake = italian_window(make_window)
    page = convert_page_of(window)
    fields = page.fields
    shown = texts_of(page)

    for expected in ("Converti e rimappa", "File", "Operazione", "Precisione", "File di uscita"):
        assert expected in shown
    assert page.start_button.text() == "Avvia"
    labels = [fields.operation_combo.itemText(i) for i in range(fields.operation_combo.count())]
    assert labels == [
        "Cambia la precisione",
        "Cambia il formato della LoRA",
        "Cambia il prefisso delle chiavi",
        "Rimappa una LoRA su una generazione più grande",
    ]
    assert fields.blocks_combo.itemText(0) == "28 blocchi"
    assert fields.source_combo.itemText(0) == "Automatica"
    assert fields.output.browse_button.text() == "Sfoglia..."


def test_the_convert_page_in_italian_tells_what_is_missing_and_why(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    window, _fake = italian_window(make_window)
    page = convert_page_of(window)
    settle_convert(page)

    assert page.todo_label.text().startswith("Prima di poter avviare:")
    assert "Scegli il file su cui lavorare: un checkpoint o una LoRA." in page.todo_label.text()

    files = make_convert_files(tmp_path / "models")
    fill_convert(page, files["ckpt"], tmp_path / "converted.safetensors")

    note = page.fields.reasons_label.text()
    assert note.startswith("Non disponibile per questo file:")
    assert "- Cambia il formato della LoRA: Cambiare il formato vale solo per i file LoRA" in note
    assert "- Rimappa una LoRA su una generazione più grande: Un checkpoint non si rimappa" in note


@pytest.mark.parametrize("operation", list(ConvertOperation))
def test_the_convert_page_in_italian_sends_the_same_arguments_as_in_english(
    make_window: MakeWindow, tmp_path: Path, operation: ConvertOperation
) -> None:
    files = make_convert_files(tmp_path / "models")
    source = files[SOURCE_OF[operation]]
    out = tmp_path / "converted.safetensors"

    english_args, english_result = run_convert(make_window, "en", source, out, operation)
    italian_args, italian_result = run_convert(make_window, "it", source, out, operation)

    assert italian_args == english_args
    assert english_result.endswith(f"File written: {out}")
    assert italian_result.endswith(f"File scritto: {out}")
    assert italian_result != english_result


# -- Resize LoRA -----------------------------------------------------------------------------


def run_lora_resize(make_window: MakeWindow, language: str, source: Path, out: Path) -> Run:
    set_language(language)
    fake = FakeMerge()
    window = make_window(fake)
    window.show()
    window.advanced_check.setChecked(True)
    page = lora_resize_page_of(window)
    fill_resize(page, source, out, rank="")
    page.fields.method_combo.select("sv_fro")
    page.fields.param_edit.setText("0.95")
    page.fields.csv.set_path(str(out.with_suffix(".csv")))
    settle_resize(page)
    page.check_button.click()
    wait_until(lambda: len(fake.calls) == 1 and not page.tracker.is_busy())
    headline = page.check_headline_label.text()
    page.start_button.click()
    wait_until(lambda: len(fake.calls) == 2 and not page.tracker.is_busy())
    result = page.result_label.text()
    out.unlink()
    return Run(fake.calls[0].args, fake.calls[1].args, headline, result)


def test_the_resize_page_in_italian_has_italian_labels_and_buttons(
    make_window: MakeWindow,
) -> None:
    window, _fake = italian_window(make_window)
    window.advanced_check.setChecked(True)
    page = lora_resize_page_of(window)
    fields = page.fields
    shown = texts_of(page)

    for expected in (
        "Resize LoRA",
        "LoRA da ridimensionare",
        "Rank",
        "Metodo del rank",
        "Numero del metodo",
        "Fatta per",
        "File della tabella (CSV)",
        "File di uscita",
    ):
        assert expected in shown
    assert (page.check_button.text(), page.start_button.text()) == ("Controlla", "Avvia")
    assert page.show_recipe_button.text() == "Mostra la ricetta"
    assert fields.no_te_check.text() == "Lascia fuori la parte text encoder"
    assert fields.no_hash_check.text() == "Non calcolare l'impronta del file di partenza"
    assert fields.source_combo.itemText(0) == "Automatica"
    assert fields.source_combo.itemText(1) == "28 blocchi"
    assert "Ogni modulo riceve questo rank" in fields.rank_words_label.text()
    assert "Affidabilità: certo." in fields.rank_words_label.text()
    fields.method_combo.select("sv_fro")
    assert "Il rank è il massimo che un modulo può avere" in fields.rank_words_label.text()
    assert fields.rank_edit.placeholderText() == "Facoltativo: il massimo che un modulo può avere"
    assert "Ci mette di più" in page._run_buttons[0].ready_tip


def test_the_resize_page_in_italian_tells_what_is_missing(make_window: MakeWindow) -> None:
    window, _fake = italian_window(make_window)
    page = lora_resize_page_of(window)
    settle_resize(page)

    text = page.todo_label.text()

    assert "Scegli la LoRA da ridimensionare." in text
    assert "Il metodo fixed ha bisogno di un rank." in text
    assert "Scegli dove salvare il risultato: un nuovo file .safetensors." in text
    assert page.check_button.toolTip() == "Prima correggi quello che dice l'elenco qui sopra."


def test_the_resize_page_in_italian_sends_the_same_arguments_as_in_english(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    source = make_source(tmp_path / "models")
    out = tmp_path / "small.safetensors"

    english = run_lora_resize(make_window, "en", source, out)
    italian = run_lora_resize(make_window, "it", source, out)

    assert italian.check_args == english.check_args
    assert italian.start_args == english.start_args
    assert "--rank-method=sv_fro" in italian.start_args and "--check" in italian.check_args
    assert not any(arg.startswith("--csv=") for arg in italian.check_args)
    assert any(arg.startswith("--csv=") for arg in italian.start_args)
    assert italian.check_headline == "Il controllo è riuscito. Non è stata scritta nessuna LoRA."
    assert italian.start_result.startswith(
        "Il ridimensionamento della LoRA è terminato. File scritto: "
    )


def test_the_resize_page_in_italian_says_a_recipe_is_not_its_own(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    from tests.unit.lora_merge_helpers import entry, merge

    source = make_source(tmp_path / "models")
    merged = merge(tmp_path, [entry(source), entry(source)], name="lm.safetensors")[1]
    window, _fake = italian_window(make_window)
    page = lora_resize_page_of(window)

    page.load_recipe(str(merged))
    wait_until(lambda: "non è quella di un ridimensionamento" in page.recipe_label.text())

    assert "Apri la pagina che ha creato il file." in page.recipe_label.text()


def test_the_merge_and_bake_pages_in_italian_name_the_resize_in_their_refusal(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    from tests.unit.lora_resize_helpers import fixed, resize

    from .bake_helpers import bake_page_of

    source = make_source(tmp_path / "models")
    made = tmp_path / "made"
    made.mkdir()
    real = resize(made, source, fixed(2))[1]
    window, _fake = italian_window(make_window)
    merge_page = page_of(window)
    merge_page.load_recipe(str(real))
    wait_until(lambda: "non è quella di un merge di checkpoint" in merge_page.recipe_label.text())
    bake_page = bake_page_of(window)
    bake_page.load_recipe(str(real))
    wait_until(lambda: "non è quella di un bake" in bake_page.recipe_label.text())

    for label in (merge_page.recipe_label, bake_page.recipe_label):
        assert "un ridimensionamento di LoRA" in label.text()
        assert "Apri la pagina che ha creato il file." in label.text()


def test_the_resize_page_in_italian_tells_where_the_hidden_fields_are(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    source = make_source(tmp_path / "models")
    window, _fake = italian_window(make_window)
    page = lora_resize_page_of(window)
    fill_resize(page, source, tmp_path / "small.safetensors", rank="2")
    page.fields.csv.set_path(str(tmp_path / "table.txt"))
    page.fields.source_combo.select("52")
    settle_resize(page)

    text = page.todo_label.text()
    note = page.fields.hidden_note.text()

    assert "File della tabella (CSV), nella modalità avanzata" in text
    assert "una tabella dei moduli viene scritta in 'table.txt'" in note
    assert "la generazione per cui la LoRA è stata fatta: 52 blocchi" in note
    assert not page.start_button.isEnabled()


def test_the_sidebar_in_italian_names_remap_and_tells_what_convert_does(
    make_window: MakeWindow,
) -> None:
    window, _fake = italian_window(make_window)
    titles = [window.sidebar.button(row).text() for row in range(window.sidebar.count())]
    entry = window.sidebar.button(titles.index("Converti e rimappa"))

    assert entry.toolTip() == (
        "Cambia la precisione, il formato o il prefisso di un file, oppure rimappa una LoRA su "
        "una generazione più grande (per esempio da 28 a 40 blocchi, il 2.9B)."
    )

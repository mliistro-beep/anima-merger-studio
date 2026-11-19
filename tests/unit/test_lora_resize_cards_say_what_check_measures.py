"""The check of `lora-resize` reads the factors and reports the energy, and `--csv` goes with it:
the cards must say so (read from the real command), the opposite of the Merge LoRA check."""

from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.core.lora_format import MAX_LORA_RANK
from anima_merger.guide import available_languages, load_guide
from tests.unit.lora_merge_helpers import make_lora

CHECKED = {
    "en": {"factors": "reads the factors", "energy": "energy", "longer": "takes longer"},
    "it": {"factors": "legge i fattori", "energy": "energia", "longer": "ci mette di più"},
}


def run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str]:
    code = main(["lora-resize", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out + captured.err


@pytest.fixture
def source(tmp_path: Path) -> Path:
    return make_lora(tmp_path, "src.safetensors", rank=4, seed=1)


def test_the_check_of_a_fixed_rank_reads_the_factors_and_reports_the_energy(
    tmp_path: Path, source: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "small.safetensors"

    code, checked = run(capsys, source, "--out", out, "--rank", "2", "--check")

    assert code == 0 and not out.exists()
    assert "Energy kept: " in checked and "Modules that keep the least energy" in checked
    assert "Ranks after: " in checked and "Size: " in checked


def test_the_real_run_reports_the_energy_too(
    tmp_path: Path, source: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, real = run(capsys, source, "--out", tmp_path / "r.safetensors", "--rank", "2")

    assert code == 0 and "Energy kept: " in real


def test_the_command_would_write_the_table_in_a_check_so_the_page_never_sends_it(
    tmp_path: Path, source: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Why the page leaves `--csv` out of a check: the command writes the table after the scan,
    and the name is then taken for the start."""
    out, table = tmp_path / "small.safetensors", tmp_path / "table.csv"

    code, checked = run(capsys, source, "--out", out, "--rank", "2", "--check", "--csv", table)
    again, refused = run(capsys, source, "--out", out, "--rank", "2", "--csv", table)

    assert code == 0 and table.is_file() and not out.exists()
    assert again != 0 and "already exists" in refused and not out.exists()


@pytest.mark.parametrize("language", available_languages())
def test_the_check_rank_and_method_cards_say_the_check_reads_the_factors(language: str) -> None:
    guide = load_guide(language)
    words = CHECKED[language]
    check = guide.card("lora-resize.check")
    text = " ".join([check.what, check.effect, check.when or ""])

    assert words["factors"] in text.lower() and words["energy"] in text.lower()
    assert words["longer"] in text.lower()
    for key in ("lora-resize.rank", "lora-resize.rank-method"):
        effect = guide.card(key).effect.lower()
        assert words["factors"] in effect and words["energy"] in effect, key
    assert str(MAX_LORA_RANK) in guide.card("lora-resize.rank").effect


@pytest.mark.parametrize("language", available_languages())
def test_no_resize_card_says_the_check_does_not_read_the_factors(language: str) -> None:
    guide = load_guide(language)
    for key in guide.card_keys():
        if not key.startswith("lora-resize."):
            continue
        card = guide.card(key)
        text = " ".join([card.what, card.effect, card.when or "", card.details or ""]).lower()
        for wrong in (
            "check does not read",
            "check does not measure",
            "controlla non legge",
            "controlla non misura",
        ):
            assert wrong not in text, (key, wrong)


@pytest.mark.parametrize("language", available_languages())
def test_the_cards_say_the_table_is_written_by_start_and_check_writes_nothing(
    language: str,
) -> None:
    guide = load_guide(language)
    csv = guide.card("lora-resize.csv").effect.lower()
    check = guide.card("lora-resize.check").effect.lower()
    rank = guide.card("lora-resize.rank").effect.lower()

    if language == "en":
        assert "start writes the table" in csv and "check never writes it" in csv
        assert "the name is taken" not in csv and "check writes the table" not in csv
        assert "writes nothing, not even the table file" in check
        assert "repeat the check with another rank" in check
        assert "repeat it with another rank" in rank
    else:
        assert "la scrive avvia" in csv and "controlla non la scrive mai" in csv
        assert "il nome è occupato" not in csv and "controlla scrive la tabella" not in csv
        assert "non scrive niente, nemmeno il file della tabella" in check
        assert "ripetere il controllo con un altro rank" in check
        assert "ripeterlo con un altro rank" in rank


@pytest.mark.parametrize("language", available_languages())
def test_only_the_help_of_the_command_calls_a_value_usual_or_most_used(language: str) -> None:
    guide = load_guide(language)
    wording = ("most used", "usual", "più usat", "usuale")
    found: list[str] = []
    for key in guide.card_keys():
        if not key.startswith("lora-resize."):
            continue
        card = guide.card(key)
        parts = {
            f"{key}.what": card.what,
            f"{key}.effect": card.effect,
            f"{key}.when": card.when or "",
            **{f"{key}.value.{v.name}": v.text for v in card.values or ()},
        }
        found.extend(
            name for name, text in parts.items() if any(w in text.lower() for w in wording)
        )

    assert sorted(found) == [
        "lora-resize.format.effect",  # kohya: "the usual format of trainers" (the help says it)
        "lora-resize.rank-method.value.sv_fro",  # 0.9 to 0.95 (the help says it)
        "lora-resize.rank-param.when",  # the same, for sv_fro only
    ]

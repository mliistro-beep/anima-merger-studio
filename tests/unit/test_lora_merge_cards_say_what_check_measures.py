"""Check does not measure what SVD loses: the cards must not say it does, and the command shows
the energy only when the job runs (read from the real command)."""

from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.guide import available_languages, load_guide
from tests.unit.lora_merge_helpers import make_lora


def run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str]:
    code = main(["lora-merge", *(str(a) for a in argv)])
    return code, capsys.readouterr().out


def test_check_of_an_svd_merge_has_no_energy_line_and_the_real_run_has_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = make_lora(tmp_path, "a.safetensors", rank=2, seed=1)
    b = make_lora(tmp_path, "b.safetensors", rank=3, seed=2)
    args = ("--mode", "svd", "--rank", "2", "--lora", a, "--lora", b)

    code, checked = run(capsys, "--out", tmp_path / "c.safetensors", "--check", *args)
    real_code, real = run(capsys, "--out", tmp_path / "r.safetensors", *args)

    assert code == 0 and "nergy" not in checked
    assert real_code == 0 and "Energy kept: " in real


@pytest.mark.parametrize("language", available_languages())
def test_no_card_says_check_reports_the_energy(language: str) -> None:
    guide = load_guide(language)
    for key in guide.card_keys():
        if not key.startswith("lora-merge."):
            continue
        card = guide.card(key)
        text = " ".join([card.what, card.effect, card.when or "", card.details or ""])
        if key in ("lora-merge.check", "lora-merge.rank-method"):
            assert "nergy" not in text and "nergia" not in text, key
        assert "il controllo dice quanto" not in text and "the check says how much" not in text


def test_the_mode_and_rank_cards_say_it_is_seen_only_when_the_job_ends() -> None:
    english, italian = load_guide("en"), load_guide("it")

    assert "Check does not measure it" in english.card("lora-merge.mode").effect
    assert "Controlla non lo misura" in italian.card("lora-merge.mode").effect
    assert "(when the job ends, the result says how much)" in english.card("lora-merge.rank").effect
    assert "(a lavoro finito il risultato dice quanto)" in italian.card("lora-merge.rank").effect
    assert "only when the job ends" in (english.card("lora-merge.rank").when or "")
    assert "solo quando il lavoro finisce" in (italian.card("lora-merge.rank").when or "")

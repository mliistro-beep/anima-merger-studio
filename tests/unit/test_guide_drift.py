"""The cards follow the code: names, labels and numbers come from the same constants."""

import re
from collections import Counter
from pathlib import Path

import pytest

from anima_merger.bootstrap.hardware import MIN_FREE_BYTES
from anima_merger.cli import main
from anima_merger.cli_blocks_parser import DEFAULT_GROUPS, VALUE_LIMIT
from anima_merger.cli_extract_parser import DEFAULT_RANK as EXTRACT_DEFAULT_RANK
from anima_merger.core.arch import GENERATIONS
from anima_merger.core.compat_fix_thresholds import LOW_REMAINING, MAX_FIX_RANK, PAPER_SOFT_AMOUNT
from anima_merger.core.lora_format import MAX_LORA_RANK
from anima_merger.core.methods_registry import METHODS
from anima_merger.core.precision import FP8_MAX, Precision
from anima_merger.core.source_limits import MAX_BAKE_LORAS, MAX_MERGE_LORAS, MAX_RANDOM_SEED
from anima_merger.core.weights_presets import PRESETS
from anima_merger.guide import Card, available_languages, from_core_reliability, load_guide
from anima_merger.guide.card import weakest
from anima_merger.jobs.display import human_size
from anima_merger.preview.blocks_scores import CHANGED_THRESHOLD
from anima_merger.preview.explore_seeds import DEFAULT_COUNT
from anima_merger.preview.grid_axes import MAX_CELLS
from anima_merger.preview.grid_estimate import MERGE_LOAD_SECONDS
from anima_merger.preview.grid_sheet_job import TILE_SIDE
from anima_merger.preview.request import MAX_LORAS as GENERATE_MAX_LORAS
from anima_merger.preview.request import MAX_SEED, MAX_TEXT_TOKENS
from anima_merger.runtime.model_catalog import CATALOG
from anima_merger.runtime.paths import IMAGES_FOLDER_NAME, RuntimePaths
from anima_merger.viewmodel.images_folder import MAX_COUNTED
from anima_merger.viewmodel.preview_blocks_form import MAX_GROUPS
from anima_merger.viewmodel.preview_explore_form import MAX_EXPLORE_MODELS
from anima_merger.viewmodel.preview_form import MAX_PAGE_LORAS
from anima_merger.viewmodel.preview_formats import FORMATS
from anima_merger.viewmodel.preview_grid_form import MAX_RANDOM_SEEDS
from anima_merger.viewmodel.preview_prompt import CHARS_PER_TOKEN, PLACEHOLDER

_NUMBER = re.compile(r"\d+")
_OPTION_TOKEN = re.compile(r"--[a-z][a-z0-9-]*")
_PRECISIONS = {precision.value for precision in Precision}
_NEW_BLOCKS = {"keep_a", "from_source"}

# The label of every card: the weakest claim on it (certo > probabile > da_verificare).
EXPECTED_LABELS = {
    "merge.out": "certo",
    "merge.models": "certo",
    "merge.method": "da_verificare",
    "merge.weights": "da_verificare",
    "merge.preset": "da_verificare",
    "merge.random-seed": "certo",
    "merge.low": "certo",
    "merge.high": "certo",
    "merge.precision": "da_verificare",
    "merge.keep-prefix": "probabile",
    "merge.new-blocks": "da_verificare",
    "merge.no-hash": "certo",
    "merge.check": "certo",
    "merge.limit.largest-first": "certo",
    "merge.limit.method-weighted-sum": "certo",
    "merge.limit.method-add-difference": "probabile",
    "merge.limit.method-slerp": "da_verificare",
    "merge.limit.method-model-stock": "da_verificare",
    "merge.limit.method-cosine-a": "da_verificare",
    "merge.limit.method-cosine-b": "da_verificare",
    "merge.limit.no-preset": "certo",
    "merge.limit.preview": "probabile",
    "merge.limit.exit-codes": "certo",
    "bake.out": "certo",
    "bake.checkpoint": "certo",
    "bake.lora": "da_verificare",
    "bake.strength": "certo",
    "bake.weights": "da_verificare",
    "bake.source-blocks": "da_verificare",
    "bake.precision": "da_verificare",
    "bake.keep-prefix": "probabile",
    "bake.no-hash": "certo",
    "bake.te-dir": "certo",
    "bake.check": "certo",
    "bake.limit.lora-list": "certo",
    "bake.limit.exit-codes": "certo",
    "lora-merge.out": "certo",
    "lora-merge.lora": "probabile",
    "lora-merge.strength": "certo",
    "lora-merge.weights": "da_verificare",
    "lora-merge.source-blocks": "da_verificare",
    "lora-merge.mode": "da_verificare",
    "lora-merge.rank": "certo",
    "lora-merge.rank-method": "da_verificare",
    "lora-merge.rank-param": "probabile",
    "lora-merge.no-te": "da_verificare",
    "lora-merge.metadata": "certo",
    "lora-merge.format": "certo",
    "lora-merge.precision": "da_verificare",
    "lora-merge.no-hash": "certo",
    "lora-merge.check": "certo",
    "lora-merge.limit.lora-list": "certo",
    "lora-merge.limit.exit-codes": "certo",
    "lora-resize.lora": "certo",
    "lora-resize.out": "certo",
    "lora-resize.rank": "certo",
    "lora-resize.rank-method": "da_verificare",
    "lora-resize.rank-param": "probabile",
    "lora-resize.source-blocks": "probabile",
    "lora-resize.no-te": "da_verificare",
    "lora-resize.metadata": "certo",
    "lora-resize.format": "certo",
    "lora-resize.precision": "da_verificare",
    "lora-resize.no-hash": "certo",
    "lora-resize.csv": "certo",
    "lora-resize.check": "da_verificare",
    "lora-resize.limit.rank-above-file": "certo",
    "lora-resize.limit.exit-codes": "certo",
    "extract.base": "certo",
    "extract.tuned": "certo",
    "extract.limit.order": "certo",
    "extract.out": "certo",
    "extract.rank": "probabile",
    "extract.limit.not-a-lora": "da_verificare",
    "extract.rank-method": "da_verificare",
    "extract.rank-param": "probabile",
    "extract.include": "da_verificare",
    "extract.format": "certo",
    "extract.precision": "da_verificare",
    "extract.no-hash": "certo",
    "extract.csv": "certo",
    "extract.check": "certo",
    "extract.limit.exit-codes": "certo",
    "extract.limit.result": "probabile",
    "analyze.limit.modes": "certo",
    "analyze.file": "da_verificare",
    "analyze.header-only": "certo",
    "analyze.source-blocks": "da_verificare",
    "analyze.json": "certo",
    "analyze.csv": "certo",
    "analyze.heatmap": "da_verificare",
    "compare.a": "certo",
    "compare.b": "da_verificare",
    "compare.json": "certo",
    "compare.csv": "certo",
    "compare.heatmap": "da_verificare",
    "compat.lora": "da_verificare",
    "compat.strength": "certo",
    "compat.weights": "da_verificare",
    "compat.source-blocks": "da_verificare",
    "compat.base": "probabile",
    "compat.all-pairs": "certo",
    "compat.epochs": "da_verificare",
    "compat.json": "certo",
    "compat.csv": "certo",
    "compat.heatmap": "da_verificare",
    "compat.limit.lora-list": "certo",
    "compat.limit.suggestions": "da_verificare",
    "compat.limit.uses": "da_verificare",
    "compat.limit.modes": "certo",
    "compat.limit.epochs-files": "probabile",
    "compat.limit.epochs-options": "certo",
    "compat.limit.epochs-result": "da_verificare",
    "compat.limit.epochs-map": "da_verificare",
    "compat.limit.preview": "da_verificare",
    "compat.limit.exit-codes": "certo",
    "convert.limit.operation": "da_verificare",
    "convert.out": "certo",
    "convert.file": "certo",
    "convert.precision": "da_verificare",
    "convert.format": "certo",
    "convert.prefix": "probabile",
    "remap.out": "certo",
    "remap.file": "certo",
    "remap.blocks": "da_verificare",
    "remap.source-blocks": "da_verificare",
    "compat-fix.keep": "certo",
    "compat-fix.fix": "certo",
    "compat-fix.out": "certo",
    "compat-fix.amount": "da_verificare",
    "compat-fix.side": "da_verificare",
    "compat-fix.directions": "da_verificare",
    "compat-fix.blocks": "certo",
    "compat-fix.keep-source-blocks": "probabile",
    "compat-fix.fix-source-blocks": "probabile",
    "compat-fix.precision": "da_verificare",
    "compat-fix.metadata": "certo",
    "compat-fix.no-hash": "certo",
    "compat-fix.json": "certo",
    "compat-fix.check": "da_verificare",
    "compat-fix.limit.strength-one": "da_verificare",
    "compat-fix.limit.check-again": "da_verificare",
    "compat-fix.limit.preview": "da_verificare",
    "compat-fix.limit.exit-codes": "certo",
    "setup.check": "certo",
    "setup.data-dir": "certo",
    "setup.reinstall-app": "certo",
    "setup.limit.window": "certo",
    "setup.limit.images-folder": "certo",
    "models.action": "certo",
    "models.limit.hash-check": "certo",
    "models.limit.download": "certo",
    "library.action": "certo",
    "history.action": "certo",
    "history.limit.files": "certo",
    "history.limit.remove": "certo",
    "history.limit.again": "certo",
    "history.limit.added": "probabile",
    "generate.limit.from-png": "probabile",
    "generate.limit.memory": "da_verificare",
    "generate.limit.connector": "certo",
    "generate.limit.speed": "probabile",
    "generate.limit.metadata": "certo",
    "generate.limit.exit-codes": "certo",
    "library.limit.reliability": "da_verificare",
    "library.limit.moved-files": "certo",
    "library.limit.app-files": "certo",
    "library.limit.names": "certo",
    "library.limit.folders": "certo",
    "library.limit.copies": "certo",
    "library.limit.type": "certo",
    "library.limit.triggers": "probabile",
    "library.limit.tags-note": "certo",
    "library.limit.only-this-file": "certo",
    "library.limit.chosen": "certo",
    "library.limit.waiting": "certo",
    "library.limit.send": "certo",
    "library.limit.trash": "certo",
    "library.limit.trash-sources": "probabile",
    "library.limit.pictures": "certo",
    "library.limit.cover": "certo",
    "library.limit.civitai": "certo",
    "library.limit.civitai-info": "certo",
    "library.limit.civitai-images": "certo",
    "library.warning.civitai-adult": "certo",
    "license.full": "certo",
    "app.limit.notice": "certo",
    "app.limit.about": "certo",
    "generate.model": "probabile",
    "generate.merge": "probabile",
    "generate.method": "da_verificare",
    "generate.weights": "da_verificare",
    "generate.preset": "da_verificare",
    "generate.random-seed": "certo",
    "generate.low": "certo",
    "generate.high": "certo",
    "generate.new-blocks": "da_verificare",
    "generate.prompt": "probabile",
    "generate.negative": "probabile",
    "generate.lora": "certo",
    "generate.strength": "certo",
    "generate.width": "probabile",
    "generate.height": "probabile",
    "generate.steps": "probabile",
    "generate.cfg": "probabile",
    "generate.seed": "probabile",
    "generate.sampler": "probabile",
    "generate.flow-shift": "da_verificare",
    "generate.out": "certo",
    "generate.no-hash": "certo",
    "generate.check": "certo",
    "generate.limit.lora-list": "certo",
    "generate.limit.triggers": "probabile",
    "generate.limit.prompt-template": "certo",
    "generate.limit.size-format": "probabile",
    "generate.limit.token-limit": "probabile",
    "generate.limit.text-encoder-part": "probabile",
    "generate.limit.remembered": "certo",
    "grid.model": "certo",
    "grid.merge": "probabile",
    "grid.method": "da_verificare",
    "grid.weights": "da_verificare",
    "grid.preset": "da_verificare",
    "grid.random-seed": "certo",
    "grid.low": "certo",
    "grid.high": "certo",
    "grid.new-blocks": "da_verificare",
    "grid.prompt": "probabile",
    "grid.negative": "probabile",
    "grid.lora": "certo",
    "grid.strength": "certo",
    "grid.width": "probabile",
    "grid.height": "probabile",
    "grid.steps": "probabile",
    "grid.cfg": "probabile",
    "grid.seed": "probabile",
    "grid.sampler": "probabile",
    "grid.flow-shift": "da_verificare",
    "grid.no-hash": "certo",
    "grid.check": "certo",
    "grid.x": "certo",
    "grid.y": "certo",
    "grid.z": "certo",
    "grid.out": "certo",
    "grid.scale-blocks": "da_verificare",
    "grid.scale-lora": "certo",
    "grid.queue": "certo",
    "grid.limit.modes": "certo",
    "grid.limit.cells": "certo",
    "grid.limit.sheet": "probabile",
    "grid.limit.resume": "certo",
    "grid.limit.memory": "certo",
    "grid.limit.exit-codes": "certo",
    "blocks.model": "certo",
    "blocks.prompt": "probabile",
    "blocks.negative": "probabile",
    "blocks.lora": "certo",
    "blocks.strength": "certo",
    "blocks.width": "probabile",
    "blocks.height": "probabile",
    "blocks.steps": "probabile",
    "blocks.cfg": "probabile",
    "blocks.seed": "probabile",
    "blocks.sampler": "probabile",
    "blocks.flow-shift": "da_verificare",
    "blocks.no-hash": "certo",
    "blocks.check": "certo",
    "blocks.value": "da_verificare",
    "blocks.groups": "certo",
    "blocks.blocks": "certo",
    "blocks.out": "certo",
    "blocks.limit.analysed": "certo",
    "blocks.limit.cells": "certo",
    "blocks.limit.ranking": "da_verificare",
    "blocks.limit.sheet": "probabile",
    "blocks.limit.resume": "certo",
    "explore.merge": "certo",
    "explore.method": "da_verificare",
    "explore.low": "probabile",
    "explore.high": "probabile",
    "explore.count": "probabile",
    "explore.explore-seed": "certo",
    "explore.new-blocks": "da_verificare",
    "explore.weights": "certo",
    "explore.preset": "certo",
    "explore.random-seed": "certo",
    "explore.prompt": "probabile",
    "explore.negative": "probabile",
    "explore.lora": "certo",
    "explore.strength": "certo",
    "explore.width": "probabile",
    "explore.height": "probabile",
    "explore.steps": "probabile",
    "explore.cfg": "probabile",
    "explore.seed": "probabile",
    "explore.sampler": "probabile",
    "explore.flow-shift": "da_verificare",
    "explore.no-hash": "certo",
    "explore.check": "certo",
    "explore.out": "certo",
    "explore.limit.cells": "certo",
    "explore.limit.save": "da_verificare",
    "explore.limit.sheet": "probabile",
    "explore.limit.resume": "certo",
    # the cards of the groups of errors (guide/error_groups.py)
    "errors.error.file-format": "certo",
    "errors.error.file-damaged": "probabile",
    "errors.error.not-anima": "certo",
    "errors.error.lora-format": "certo",
    "errors.error.models-differ": "certo",
    "errors.error.remap": "certo",
    "errors.error.weights": "certo",
    "errors.error.merge": "probabile",
    "errors.error.bake": "certo",
    "errors.error.lora-merge": "certo",
    "errors.error.extract": "certo",
    "errors.error.compat": "certo",
    "errors.error.block-map": "certo",
    "errors.error.compat-fix": "probabile",
    "errors.error.precision": "certo",
    "errors.error.recipe": "certo",
    "errors.error.writing": "probabile",
    "errors.error.safety-check": "certo",
    "errors.error.preview": "probabile",
    "errors.error.setup": "probabile",
    "errors.error.library-history": "probabile",
    "inspect.paths": "certo",
    "inspect.csv": "certo",
    "inspect.overwrite": "certo",
    "inspect.no-recursive": "certo",
    "inspect.summary-only": "certo",
    "inspect.limit.groups": "probabile",
    "inspect.limit.columns": "certo",
    "inspect.limit.alpha": "certo",
    "inspect.limit.not-read": "certo",
    "inspect.limit.csv": "certo",
    "inspect.limit.exit-codes": "certo",
    "blockmap.paths": "probabile",
    "blockmap.labels": "certo",
    "blockmap.out": "certo",
    "blockmap.hash": "certo",
    "blockmap.no-recursive": "certo",
    "blockmap.limit.summary": "probabile",
    "blockmap.limit.labels-file": "certo",
    "blockmap.limit.labels-line": "certo",
    "blockmap.limit.units": "certo",
    "blockmap.limit.statistics": "da_verificare",
    "blockmap.limit.tables": "certo",
    "blockmap.limit.info": "certo",
    "blockmap.limit.skipped": "certo",
    "blockmap.limit.generation": "probabile",
    "blockmap.limit.rank": "certo",
    "blockmap.limit.meaning": "probabile",
    "blockmap.limit.exit-codes": "certo",
    "recipe.file": "certo",
    "recipe.limit.reading": "certo",
    "gui.limit.start": "certo",
    "anima.limit.metadata": "certo",
    "anima.limit.generations": "probabile",
    "anima.limit.blocks": "da_verificare",
    "anima.limit.kept-keys": "probabile",
    "anima.limit.semantic-connector": "probabile",
    "app.limit.help-card": "certo",
    "app.limit.modes": "certo",
    "app.limit.recipe": "certo",
    "app.limit.queue": "certo",
    "app.limit.graphics-card": "certo",
    "app.limit.settings-file": "certo",
    "app.limit.language": "certo",
    "app.limit.events": "certo",
    "setup.limit.data-folder": "probabile",
    "setup.limit.old-data": "probabile",
    "setup.limit.uninstall": "probabile",
    "setup.limit.menu": "probabile",
    "setup.limit.output-folders": "certo",
    "setup.limit.recent-files": "certo",
    "anima.limit.saved-presets": "certo",
    "setup.limit.install": "certo",
    "setup.limit.safety": "certo",
    "setup.limit.computer": "certo",
    "models.limit.states": "certo",
}


def _texts(card: Card) -> str:
    values = [part for item in card.values or () for part in (item.name, item.text)]
    return " ".join(
        [card.title, card.what, card.effect, card.when or "", card.details or "", *values]
    )


def _value_names(language: str, key: str) -> list[str]:
    return [item.name for item in load_guide(language).card(key).values or ()]


@pytest.mark.parametrize("language", available_languages())
def test_every_card_has_the_label_of_its_weakest_claim(language: str) -> None:
    guide = load_guide(language)

    labels = {key: guide.card(key).reliability for key in guide.card_keys()}
    # the cards of the findings follow the core: test_guide_checks.py
    assert {key: label for key, label in labels.items() if not key.startswith("checks.")} == (
        EXPECTED_LABELS
    )


@pytest.mark.parametrize("language", available_languages())
def test_no_card_is_stronger_than_its_values(language: str) -> None:
    guide = load_guide(language)
    for key in guide.card_keys():
        card = guide.card(key)
        labels = [item.reliability for item in card.values or ()]
        assert weakest(card.reliability, *labels) == card.reliability, key


@pytest.mark.parametrize("language", available_languages())
def test_every_method_is_a_value_with_the_label_of_the_registry(language: str) -> None:
    card = load_guide(language).card("merge.method")

    by_name = {item.name: item for item in card.values or ()}
    assert set(by_name) == set(METHODS)
    for name, info in METHODS.items():
        assert by_name[name].reliability == from_core_reliability(info.reliability), name


@pytest.mark.parametrize("language", available_languages())
def test_model_stock_value_gives_the_model_count_of_the_registry(language: str) -> None:
    card = load_guide(language).card("merge.method")
    text = next(item.text for item in card.values or () if item.name == "model_stock")

    assert str(METHODS["model_stock"].min_inputs) in text


@pytest.mark.parametrize("language", available_languages())
def test_every_preset_is_a_value(language: str) -> None:
    assert set(_value_names(language, "merge.preset")) == set(PRESETS)


@pytest.mark.parametrize("language", available_languages())
def test_precision_values_are_real_precisions(language: str) -> None:
    assert set(_value_names(language, "merge.precision")) == _PRECISIONS | {"keep"}
    assert set(_value_names(language, "bake.precision")) == _PRECISIONS | {"keep"}
    lora = set(_value_names(language, "lora-merge.precision"))
    assert lora == (_PRECISIONS | {"keep"}) - {"fp8"}
    resize = set(_value_names(language, "lora-resize.precision"))
    assert resize == lora
    assert set(_value_names(language, "extract.precision")) == lora
    convert = set(_value_names(language, "convert.precision"))
    assert convert and convert <= _PRECISIONS


@pytest.mark.parametrize("language", available_languages())
def test_new_blocks_values_are_the_real_modes(language: str) -> None:
    assert set(_value_names(language, "merge.new-blocks")) == _NEW_BLOCKS


def test_italian_and_english_agree_on_values_digits_and_options() -> None:
    italian, english = load_guide("it"), load_guide("en")
    for key in italian.card_keys():
        it_card, en_card = italian.card(key), english.card(key)
        assert [(v.name, v.reliability) for v in it_card.values or ()] == [
            (v.name, v.reliability) for v in en_card.values or ()
        ], key
        assert Counter(_NUMBER.findall(_texts(it_card))) == Counter(
            _NUMBER.findall(_texts(en_card))
        ), key
        assert Counter(_OPTION_TOKEN.findall(_texts(it_card))) == Counter(
            _OPTION_TOKEN.findall(_texts(en_card))
        ), key


@pytest.mark.parametrize("language", available_languages())
def test_numbers_of_the_code_appear_in_the_texts(language: str) -> None:
    guide = load_guide(language)

    for key in ("merge.precision", "convert.precision"):
        assert str(int(FP8_MAX)) in _texts(guide.card(key))
    assert str(MAX_RANDOM_SEED) in guide.card("merge.random-seed").effect
    assert str(MAX_BAKE_LORAS) in guide.card("bake.lora").effect
    assert str(MAX_MERGE_LORAS) in guide.card("lora-merge.lora").what
    assert str(MAX_MERGE_LORAS) in guide.card("lora-merge.limit.lora-list").what
    assert str(MAX_LORA_RANK) in guide.card("lora-merge.rank").effect
    assert str(MAX_LORA_RANK) in guide.card("lora-resize.rank").effect
    assert str(MAX_LORA_RANK) in guide.card("extract.rank").effect
    assert str(EXTRACT_DEFAULT_RANK) in guide.card("extract.rank").effect
    assert str(MAX_FIX_RANK) in guide.card("compat-fix.directions").what
    assert f"{LOW_REMAINING:.0%}" in guide.card("compat-fix.fix").effect
    assert f"{PAPER_SOFT_AMOUNT:.2f}" in guide.card("compat-fix.amount").effect
    assert f"{MIN_FREE_BYTES // 10**9} GB" in guide.card("setup.data-dir").effect
    for model in CATALOG:
        assert human_size(model.size) in guide.card("models.action").what
    assert str(MAX_PAGE_LORAS) in guide.card("generate.limit.lora-list").what
    assert str(MAX_PAGE_LORAS) in guide.card("generate.lora").what
    assert str(GENERATE_MAX_LORAS) in guide.card("generate.lora").what
    assert str(MAX_TEXT_TOKENS) in guide.card("generate.limit.token-limit").what
    assert str(CHARS_PER_TOKEN) in guide.card("generate.limit.token-limit").effect
    assert str(MAX_SEED) in guide.card("generate.seed").what
    for item in FORMATS:
        assert f"{item.width} x {item.height}" in guide.card("generate.limit.size-format").what
    assert PLACEHOLDER in guide.card("generate.limit.prompt-template").what
    assert str(MAX_CELLS) in guide.card("grid.limit.cells").what
    assert str(MAX_RANDOM_SEEDS) in guide.card("grid.x").what
    assert str(TILE_SIDE) in guide.card("grid.limit.sheet").what
    assert str(MERGE_LOAD_SECONDS) in guide.card("grid.merge").effect
    assert str(MAX_PAGE_LORAS) in guide.card("grid.lora").what
    assert str(GENERATE_MAX_LORAS) in guide.card("grid.lora").what
    assert str(MAX_GROUPS) in guide.card("blocks.groups").what
    assert str(DEFAULT_GROUPS) in guide.card("blocks.groups").what
    assert str(MAX_CELLS) in guide.card("blocks.limit.cells").what
    assert str(CHANGED_THRESHOLD) in guide.card("blocks.limit.ranking").what
    assert f"{VALUE_LIMIT:g}" in guide.card("blocks.value").what
    assert str(MAX_EXPLORE_MODELS) in guide.card("explore.merge").what
    assert str(DEFAULT_COUNT) in guide.card("explore.count").what
    assert str(MAX_CELLS) in guide.card("explore.count").what
    assert str(MERGE_LOAD_SECONDS) in guide.card("explore.count").effect
    for blocks in GENERATIONS:
        assert str(blocks) in guide.card("lora-resize.source-blocks").what
    for blocks in GENERATIONS:
        assert str(blocks) in guide.card("remap.blocks").what
    for blocks in GENERATIONS:
        assert str(blocks) in guide.card("analyze.source-blocks").what
        assert str(blocks) in guide.card("compare.a").effect


@pytest.mark.parametrize("language", available_languages())
def test_the_fp8_limit_is_quoted_only_as_the_code_has_it(language: str) -> None:
    guide = load_guide(language)
    for key in guide.card_keys():
        for number in _NUMBER.findall(_texts(guide.card(key))):
            if number.startswith("44"):
                assert number == str(int(FP8_MAX)), key


@pytest.mark.parametrize("language", available_languages())
def test_every_method_has_a_plain_words_card_with_the_label_of_the_registry(language: str) -> None:
    guide = load_guide(language)
    for name, info in METHODS.items():
        card = guide.card(f"merge.limit.method-{name.replace('_', '-')}")
        assert card.reliability == from_core_reliability(info.reliability), name


@pytest.mark.parametrize("language", available_languages())
def test_the_images_folder_cards_use_the_name_and_the_limit_of_the_code(language: str) -> None:
    guide = load_guide(language)
    card = guide.card("setup.limit.images-folder")

    # r9a: started by the launcher the images stay in `generated` of the data folder of the app
    default = RuntimePaths(Path("/app/data")).default_images_dir.name
    assert default in card.what
    assert str(MAX_COUNTED) in card.effect
    for key in ("generate.out", "grid.out", "blocks.out", "explore.out"):
        assert default in guide.card(key).what


@pytest.mark.parametrize("command", ["generate", "grid", "blocks", "explore"])
def test_the_help_of_the_terminal_names_the_default_folder_of_the_images(
    command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([command, "--help"]) == 0

    text = " ".join(capsys.readouterr().out.split())
    assert IMAGES_FOLDER_NAME in text
    assert "else in the 'generated' folder" not in text


def test_the_info_file_card_gives_the_size_limit_of_the_code() -> None:
    from anima_merger.library.civitai_info import MAX_INFO_BYTES

    mib = MAX_INFO_BYTES // (1024 * 1024)
    for language in available_languages():
        card = load_guide(language).card("library.limit.civitai-info")
        assert f"{mib} MB" in card.effect


def test_the_civitai_images_card_gives_the_numbers_of_the_code() -> None:
    from anima_merger.library.civitai_images import IMAGES_PER_FILE, MAX_IMAGE_BYTES, SIZED_WIDTH

    mib = MAX_IMAGE_BYTES // (1024 * 1024)
    for language in available_languages():
        card = load_guide(language).card("library.limit.civitai-images")
        assert f"{IMAGES_PER_FILE} " in card.what and f"{mib} MB" in card.effect
        assert f"{SIZED_WIDTH} pixel" in card.effect

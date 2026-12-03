"""The arguments the Preview page writes for a temporary merge are read by the real parser of
`generate` and `grid`, with the checks the command makes before it runs."""

import argparse
from pathlib import Path

import pytest

from anima_merger.cli import build_parsers
from anima_merger.cli_parsers import check_operation_args
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.merge_form import MergeForm, WeightsSource
from anima_merger.viewmodel.preview_form import PreviewForm, generate_args
from anima_merger.viewmodel.preview_grid_form import GridAxisRow, GridForm, grid_args
from anima_merger.viewmodel.preview_merge import temporary_merge

TWO = ("/m/a.safetensors", "/m/b.safetensors")
THREE = (*TWO, "/m/c.safetensors")


def parsed(args: tuple[str, ...]) -> argparse.Namespace:
    """The arguments as the command reads them; a usage error fails the test."""
    root, *_, operations = build_parsers()
    namespace = root.parse_args(list(args))
    check_operation_args(namespace, operations)
    return namespace


def base(models: tuple[str, ...] = TWO, /, **values: object) -> PreviewForm:
    roles = dict(zip(("model_a", "model_b", "model_c"), models, strict=False))
    merge = temporary_merge(MergeForm(**roles, **values))  # type: ignore[arg-type]
    return PreviewForm(prompt="1girl", merge=merge)


def test_a_flat_preset_with_a_high_bound() -> None:
    args = parsed(generate_args(base(preset="flat", high="0.5")))

    assert args.merge == [Path(m) for m in TWO] and args.preset == "flat" and args.high == 0.5


def test_random_weights_with_their_bounds() -> None:
    form = base(source=WeightsSource.RANDOM, seed="7", low="0.2", high="0.8")

    args = parsed(generate_args(form))

    assert (args.random_seed, args.low, args.high) == (7, 0.2, 0.8)


def test_a_merge_with_a_lora() -> None:
    form = base(source=WeightsSource.MANUAL, weights_text="global=0.5")
    form = PreviewForm(
        prompt=form.prompt, merge=form.merge, loras=(BakeLoraRow("/l/x.safetensors"),)
    )

    args = parsed(generate_args(form))

    assert args.weights == "global=0.5" and args.lora_groups


def test_an_automatic_method_with_three_models() -> None:
    args = parsed(generate_args(base(THREE, method="model_stock")))

    assert args.method == "model_stock" and len(args.merge) == 3


@pytest.mark.parametrize(
    ("values", "axis"),
    [
        ({"preset": "flat"}, GridAxisRow("preset", "flat,ramp_up")),
        ({"method": "cosine_a"}, GridAxisRow("weight", "0.3,0.7")),
        ({"preset": "flat"}, GridAxisRow("method", "weighted_sum,slerp")),
        ({"preset": "ramp_up", "low": "0.2"}, GridAxisRow("weight", "0.3,0.7")),
        ({"preset": "flat", "low": "0.2"}, GridAxisRow("preset", "flat,ramp_up")),
        ({"method": "cosine_a"}, GridAxisRow("method", "cosine_a,cosine_b")),
    ],
)
def test_the_grid_axes_of_a_merge(values: dict[str, object], axis: GridAxisRow) -> None:
    args = parsed(grid_args(base(**values), GridForm(axis), Path("/g/grid")))

    assert [(a.name, a.values) for a in args.axes] == [(axis.name, tuple(axis.values.split(",")))]

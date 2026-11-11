"""module_delta and read_factors: the update one LoRA module makes to a checkpoint weight."""

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from anima_merger.core.arch import AnimaModel
from anima_merger.core.blockmap import delta_energy
from anima_merger.core.io import read_header
from anima_merger.core.io_tensor_data import open_tensors
from anima_merger.core.lora_delta import module_delta, module_delta_for, read_factors
from anima_merger.core.lora_delta_errors import (
    InvalidDeltaValue,
    InvalidLoraFactors,
    LoraFileMismatch,
)
from anima_merger.core.lora_format import ParsedLora, parse_lora
from tests.st_files import write_safetensors
from tests.synthetic import write_lora
from tests.unit.conversion_helpers import stored
from tests.unit.lora_convert_helpers import convert
from tests.unit.lora_delta_helpers import checkpoint, lora, source


def factors(rank: int = 3, out: int = 5, inn: int = 7, seed: int = 0) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(seed)
    return (
        torch.randn(rank, inn, generator=generator),
        torch.randn(out, rank, generator=generator),
    )


def test_the_delta_is_up_times_down_times_scale_and_weight() -> None:
    down, up = factors()
    expected = (up.double() @ down.double()) * 0.5 * 0.75
    delta = module_delta(down, up, 0.5, 0.75)
    assert delta.dtype == torch.float32
    assert delta.shape == (5, 7)
    assert torch.allclose(delta.double(), expected, rtol=1e-5, atol=1e-6)


def test_weight_zero_gives_only_zeros() -> None:
    down, up = factors()
    assert not module_delta(down, up, 1.0, 0.0).any()


def test_weight_minus_one_is_exactly_the_negation_of_weight_one() -> None:
    down, up = factors()
    assert torch.equal(module_delta(down, up, 0.5, -1.0), -module_delta(down, up, 0.5, 1.0))


def test_alpha_equal_to_rank_means_scale_one() -> None:
    down, up = factors(rank=4)
    scale = 4.0 / 4
    assert torch.equal(module_delta(down, up, scale, 1.0), module_delta(down, up, 1.0, 1.0))


def test_a_zero_scale_gives_zeros() -> None:
    down, up = factors()
    assert not module_delta(down, up, 0.0, 1.0).any()


def test_the_inputs_are_not_changed() -> None:
    down, up = factors()
    down_before, up_before = down.clone(), up.clone()
    module_delta(down, up, 1.0, 2.0)
    assert torch.equal(down, down_before)
    assert torch.equal(up, up_before)


def test_the_squared_norm_matches_the_block_map_energy() -> None:
    down, up = factors(rank=4, out=16, inn=9, seed=5)
    delta = module_delta(down, up, 0.75, 1.0)
    squared = float((delta.double() ** 2).sum())
    assert math.isclose(squared, delta_energy(down, up, 0.75), rel_tol=1e-5)


@pytest.mark.parametrize(
    ("down", "up", "scale", "weight", "word"),
    [
        (torch.ones(4), torch.ones(3, 4), 1.0, 1.0, "matrices"),
        (torch.ones(2, 4), torch.ones(3), 1.0, 1.0, "matrices"),
        (torch.ones(2, 4), torch.ones(3, 3), 1.0, 1.0, "rank"),
    ],
)
def test_factors_that_do_not_fit_raise_the_typed_error(
    down: torch.Tensor, up: torch.Tensor, scale: float, weight: float, word: str
) -> None:
    with pytest.raises(InvalidLoraFactors, match=word) as error:
        module_delta(down, up, scale, weight)
    assert "Save or download it again" in str(error.value)


@pytest.mark.parametrize(
    ("scale", "weight", "word"),
    [
        (-1.0, 1.0, "scale"),
        (math.nan, 1.0, "scale"),
        (math.inf, 1.0, "scale"),
        (1.0, math.nan, "weight"),
        (1.0, math.inf, "weight"),
    ],
)
def test_bad_numbers_raise_the_typed_error(scale: float, weight: float, word: str) -> None:
    down, up = factors()
    with pytest.raises(InvalidDeltaValue, match=word):
        module_delta(down, up, scale, weight)


def test_a_result_that_overflows_float32_is_refused() -> None:
    down, up = torch.full((1, 2), 1e20), torch.full((2, 1), 1e20)
    with pytest.raises(InvalidDeltaValue, match="too large") as error:
        module_delta(down, up, 1.0, 1.0)
    assert "very large strength or block weight" in str(error.value)
    assert "Only if" in str(error.value) and "damaged" in str(error.value)


# --- read_factors ------------------------------------------------------------------------


def test_read_factors_gives_float32_down_and_up_of_the_right_shape(tmp_path: Path) -> None:
    _, model = checkpoint(tmp_path)
    header, parsed = lora(tmp_path, model, rank=4)
    module = parsed.modules[0]
    with open_tensors(header) as reader:
        down, up = read_factors(reader, source(header, parsed, model), module)
    assert down.dtype == up.dtype == torch.float32
    assert down.shape[0] == up.shape[1] == 4


def test_the_same_lora_as_kohya_and_as_peft_gives_the_same_delta(tmp_path: Path) -> None:
    _, model = checkpoint(tmp_path)
    path = write_lora(
        tmp_path / "k.safetensors", blocks=28, fmt="kohya", values="random", seed=3,
        dtype="F32", rank=4, alpha=2.0,
    )  # fmt: skip
    _, peft_path = convert(path, "p.safetensors", "peft")
    deltas = {}
    for name, file in (("kohya", path), ("peft", peft_path)):
        header = read_header(file)
        parsed = parse_lora(header, model.profile)
        item = source(header, parsed, model)
        with open_tensors(header) as reader:
            deltas[name] = {
                m.target.weight_key: module_delta(*read_factors(reader, item, m), m.scale, 1.0)
                for m in parsed.modules
            }
    assert deltas["kohya"].keys() == deltas["peft"].keys()
    for key, delta in deltas["kohya"].items():
        assert torch.allclose(delta, deltas["peft"][key], rtol=1e-4, atol=1e-6), key


def damaged(tmp_path: Path, which: str) -> tuple[ParsedLora, Path, AnimaModel]:
    """A LoRA whose first module has the down (or up) tensor stored with a wrong shape."""
    _, model = checkpoint(tmp_path)
    _, parsed = lora(tmp_path, model, rank=4)
    module = parsed.modules[0]
    key = module.down_key if which == "down" else module.up_key
    tensors = stored(parsed.path)
    out = {}
    data = {}
    for name, (dtype, shape, raw) in tensors.items():
        if name == key:
            shape = (shape[0] * shape[1],) if which == "down" else (shape[1], shape[0])
        out[name] = (dtype, shape)
        data[name] = raw
    path = write_safetensors(tmp_path / "bad.safetensors", out, None, data=data)
    return replace(parsed, path=path), path, model


@pytest.mark.parametrize("which", ["down", "up"])
def test_read_factors_refuses_a_damaged_shape(tmp_path: Path, which: str) -> None:
    parsed, path, model = damaged(tmp_path, which)
    header = read_header(path)
    with open_tensors(header) as reader, pytest.raises(InvalidLoraFactors) as error:
        read_factors(reader, source(header, parsed, model), parsed.modules[0])
    assert str(path) in str(error.value)
    assert "Save or download it again" in str(error.value)


def test_read_factors_refuses_a_reader_open_on_another_file(tmp_path: Path) -> None:
    _, model = checkpoint(tmp_path)
    header_a, parsed_a = lora(tmp_path, model, name="a")
    header_b, _ = lora(tmp_path, model, name="b")
    with open_tensors(header_b) as reader, pytest.raises(LoraFileMismatch) as error:
        read_factors(reader, source(header_a, parsed_a, model), parsed_a.modules[0])
    assert str(header_a.path) in str(error.value)
    assert str(header_b.path) in str(error.value)


def test_module_delta_for_uses_alpha_over_rank_not_alpha(tmp_path: Path) -> None:
    _, model = checkpoint(tmp_path)
    header, parsed = lora(tmp_path, model, rank=4, alpha=1.0, dtype="F32")
    module = parsed.modules[0]
    assert module.scale == 0.25
    with open_tensors(header) as reader:
        down, up = read_factors(reader, source(header, parsed, model), module)
    expected = (up.double() @ down.double()) * 0.25 * 2.0
    delta = module_delta_for(module, down, up, 2.0)
    assert torch.allclose(delta.double(), expected, rtol=1e-5, atol=1e-7)
    assert not torch.allclose(delta.double(), expected * 4, rtol=1e-3)


def test_module_delta_for_refuses_factors_of_another_rank(tmp_path: Path) -> None:
    _, model = checkpoint(tmp_path)
    _, parsed = lora(tmp_path, model, rank=4)
    with pytest.raises(InvalidLoraFactors, match="rank 4"):
        module_delta_for(parsed.modules[0], torch.ones(3, 8), torch.ones(8, 3), 1.0)

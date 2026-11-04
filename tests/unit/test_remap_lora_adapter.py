"""M1.7 review: a module of llm_adapter.blocks.N in a LoRA is not a main block and stays as is.

Block 3 on purpose: a main block 3 moves to 4 in 28 -> 40, so a wrong rename would show.
"""

from pathlib import Path

import pytest

from anima_merger.core.io import read_header
from tests.st_files import DTYPE_SIZES, write_safetensors
from tests.synthetic import TINY_DIMS, LoraFormat, write_lora
from tests.unit.conversion_helpers import stored
from tests.unit.remap_helpers import expected_name, identified, remap


def with_adapter_module(source: Path, dest: Path, fmt: LoraFormat) -> tuple[Path, list[str]]:
    """The LoRA plus a rank-2 module on llm_adapter.blocks.3.self_attn.q_proj."""
    text, rank = TINY_DIMS.text, 2
    base = (
        "lora_unet_llm_adapter_blocks_3_self_attn_q_proj"
        if fmt == "kohya"
        else "diffusion_model.llm_adapter.blocks.3.self_attn.q_proj"
    )
    down, up = (
        (f"{base}.lora_down.weight", f"{base}.lora_up.weight")
        if fmt == "kohya"
        else (f"{base}.lora_A.weight", f"{base}.lora_B.weight")
    )
    tensors = {k: (i.dtype, i.shape) for k, i in read_header(source).tensors.items()}
    data = {k: raw for k, (_, _, raw) in stored(source).items()}
    tensors[down], tensors[up] = ("BF16", (rank, text)), ("BF16", (text, rank))
    data[down] = bytes(rank * text * DTYPE_SIZES["BF16"])
    data[up] = bytes(rank * text * DTYPE_SIZES["BF16"])
    extra = [down, up]
    if fmt == "kohya":
        tensors[f"{base}.alpha"] = ("BF16", ())
        data[f"{base}.alpha"] = bytes(DTYPE_SIZES["BF16"])
        extra.append(f"{base}.alpha")
    path = write_safetensors(dest, tensors, dict(read_header(source).metadata), data=data)
    return path, extra


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
def test_an_llm_adapter_block_module_keeps_its_name_while_the_main_blocks_move(
    tmp_path: Path, fmt: LoraFormat
) -> None:
    plain = write_lora(tmp_path / "plain.safetensors", blocks=28, fmt=fmt, values="random")
    source, extra = with_adapter_module(plain, tmp_path / "a.safetensors", fmt)
    assert any(m.target.group == "llm_adapter" for m in identified(source).parsed.modules)

    _, dest = remap(source, "b.safetensors", 40)

    names = stored(dest)
    assert all(key in names for key in extra)  # same names, same place
    assert list(names) == [expected_name(k, 28, 40) for k in stored(source)]
    assert [names[key] for key in extra] == [stored(source)[key] for key in extra]
    assert any(m.target.group == "llm_adapter" for m in identified(dest).parsed.modules)

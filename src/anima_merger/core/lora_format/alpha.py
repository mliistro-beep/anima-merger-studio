"""The alpha of each module, read the way ComfyUI reads it.

ComfyUI (comfy/lora.py) reads `<module>.alpha` when the file has it and takes None otherwise;
comfy/weight_adapter/lora.py then scales the update by alpha / rank, or by 1.0 without an
alpha. So the alpha is the value of the tensor, 0 included (scale 0), and the rank when there
is no tensor (scale 1); the format of the file (kohya or PEFT) does not matter. The
`ss_network_alpha` of the metadata is never read by it: here it is only reported, as
information, so the app can warn when it disagrees with what is applied. (sd-scripts' own
training constructor treats an alpha of 0 as "the rank", but the files it saves hold the real
value.) The metadata text is validated by hand: the package has no runtime dependency yet, and
one number needs no schema library.
"""

import math
import re
from collections.abc import Iterable, Mapping

from anima_merger.core.io import SafetensorsHeader, short_text
from anima_merger.core.io_tensor import ScalarReadError, read_scalars
from anima_merger.core.lora_format.errors import InvalidLoraAlpha
from anima_merger.core.lora_format.keys import ModuleKeys
from anima_merger.core.lora_format.model import AlphaSource
from anima_merger.core.messages import message

ALPHA_METADATA_KEY = "ss_network_alpha"
# No real LoRA has an alpha near this: a bigger one means the file is damaged, and it keeps the
# scale (alpha / rank) far from overflowing in the math that comes later.
MAX_ALPHA = 1e6
_MAX_ALPHA_CHARS = 32  # enough for any float; stops a long text before it is converted
# A plain ASCII decimal: digits, an optional dot with digits, an optional exponent. float() alone
# also takes "1_0", non-ASCII digits, signs, spaces, "inf" and "nan".
_PLAIN_DECIMAL = re.compile(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")


def metadata_alpha(metadata: Mapping[str, str]) -> tuple[float | None, bool]:
    """(the alpha written in the metadata, whether the text could not be read).

    (None, False) when there is none, (None, True) when the text is not a plain number.
    """
    text = metadata.get(ALPHA_METADATA_KEY)
    if text is None:
        return None, False
    if len(text) <= _MAX_ALPHA_CHARS and _PLAIN_DECIMAL.fullmatch(text):
        value = float(text)
        if math.isfinite(value):
            return value, False
    return None, True


def read_alphas(header: SafetensorsHeader, keys: Iterable[str]) -> Mapping[str, float]:
    """The values of the alpha tensors `keys`, read in one pass and checked.

    InvalidLoraAlpha for a tensor that cannot be read as a number, a negative alpha or one
    above MAX_ALPHA. The alpha 0 is valid.
    """
    try:
        values = read_scalars(header, keys)
    except ScalarReadError as exc:
        raise InvalidLoraAlpha(
            message(
                header.path,
                f"an alpha of this LoRA cannot be read: {exc.problem}",
                "The file is damaged or was not made by a LoRA training tool. "
                "Download or save it again",
            )
        ) from exc
    for key, value in values.items():
        if value < 0:
            raise InvalidLoraAlpha(
                message(
                    header.path,
                    f"the alpha {short_text(key)} is negative ({value})",
                    "An alpha below 0 makes no sense. Use the LoRA as the training tool saved it",
                )
            )
        if value > MAX_ALPHA:
            raise InvalidLoraAlpha(
                message(
                    header.path,
                    f"the alpha {short_text(key)} is {value:.10g}, above {int(MAX_ALPHA)}; "
                    "no real LoRA has an alpha that large, so the file is damaged",
                    "Download or save the LoRA again",
                )
            )
    return values


def resolve_alpha(
    keys: ModuleKeys, rank: int, alphas: Mapping[str, float]
) -> tuple[float, AlphaSource]:
    """The alpha of one module and where it came from: its tensor, or the rank without one."""
    if keys.alpha is None:
        return float(rank), "rank"
    return alphas[keys.alpha], "tensor"

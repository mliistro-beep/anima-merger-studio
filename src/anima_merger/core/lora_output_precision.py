"""The output precision a LoRA operation uses when the user did not choose one (shared by
`lora-merge` and the conflict fix).

The default is the type the factors of the first LoRA are stored in (the type of the `up` matrix
of its first module); a LoRA whose matrices are stored in another type (float64, for example)
needs the user to choose one. A file with matrices of mixed types (some modules fp16, others
bf16) gets the type of that first one for all of them: the others are converted when written.
"""

from typing import Final

from anima_merger.core.lora_merge_errors import UnsupportedStoredType
from anima_merger.core.lora_merge_prepare import PreparedMergeLora
from anima_merger.core.messages import message
from anima_merger.core.precision import Precision

STORED_PRECISIONS: Final = {
    precision.dtype_name: precision
    for precision in (Precision.FP32, Precision.BF16, Precision.FP16)
}


def stored_precision(
    requested: Precision | None, lora: PreparedMergeLora, operation: str
) -> Precision:
    """`requested`, else the precision `lora` is stored in. `operation` names what cannot write the
    type back in the error (`UnsupportedStoredType`), which says to choose a precision."""
    if requested is not None:
        return requested
    parsed = lora.source.parsed
    module = (*parsed.modules, *parsed.text_encoder_modules)[0]
    dtype = lora.entry.header.tensors[module.up_key].dtype
    if dtype not in STORED_PRECISIONS:
        raise UnsupportedStoredType(
            message(
                lora.entry.header.path,
                f"the factors of this LoRA are stored as {dtype}, a type the {operation} cannot "
                "write back",
                "Choose an output precision (fp32, bf16 or fp16)",
            )
        )
    return STORED_PRECISIONS[dtype]

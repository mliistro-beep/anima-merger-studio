"""The parts of `ss_network_args` that say which kind of network was trained.

sd-scripts writes the `--network_args` of a training as one text: JSON in recent versions, the
text of a Python dict in older ones (`{'algo': 'locon', 'conv_dim': 4}`). LyCORIS puts there the
algorithm (`algo`: locon, loha, lokr...), the rank and alpha of the convolution layers
(`conv_dim`, `conv_alpha`) and DoRA (`dora_wd`). Each known part becomes its own setting
`ss_network_args.<part>`, in a fixed order; the whole text is still shown as it is.

The text is untrusted: it is parsed only when it is at most `MAX_ARGS_CHARS` long, as JSON or as
a Python literal (`ast.literal_eval` evaluates no code), and anything else gives no parts. A part
whose value is not plain text, a whole number, a decimal or a truth value is "not readable".
Reliability: declared by the training tool (probable).
"""

import ast
import json
from collections.abc import Mapping
from typing import Final

from anima_merger.core.lora_setting import Kind, Setting, read_setting

NETWORK_ARGS_KEY: Final = "ss_network_args"
MAX_ARGS_CHARS: Final = 4096
KNOWN_PARTS: Final = ("algo", "conv_dim", "conv_alpha", "dora_wd")


def _parsed(raw: str) -> object:
    if len(raw) > MAX_ARGS_CHARS:
        return None
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        pass
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None


def _part(key: str, value: object) -> Setting:
    kind: Kind
    if isinstance(value, bool):
        return Setting(key, str(value))
    if isinstance(value, int):
        text, kind = str(value), "int"
    elif isinstance(value, float):
        text, kind = repr(value), "float"
    elif isinstance(value, str):
        text, kind = value, "text"
    else:
        return Setting(key, None)
    read = read_setting({key: text}, key, kind)
    return read if read is not None else Setting(key, None)


def network_args_settings(metadata: Mapping[str, str]) -> tuple[Setting, ...]:
    """One setting per known part of `ss_network_args`; none when it is missing or unreadable."""
    raw = metadata.get(NETWORK_ARGS_KEY)
    if raw is None:
        return ()
    args = _parsed(raw)
    if not isinstance(args, dict):
        return ()
    return tuple(
        _part(f"{NETWORK_ARGS_KEY}.{name}", args[name]) for name in KNOWN_PARTS if name in args
    )

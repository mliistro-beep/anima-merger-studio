"""The trigger words the Preview page proposes for a LoRA (no Qt).

They are the "likely triggers" of its training metadata (`core.compat_prompt.likely_triggers`): a
tag found in almost every caption that also appears in the name of the file, of the output or of
a dataset folder. That is a guess (probabile): nothing in a file says which tag the author meant,
and a LoRA can have none. The page fills the field only while it is empty and the user can change
it. Only the header is read.
"""

from pathlib import Path

from anima_merger.core.compat_prompt import likely_triggers
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import read_header
from anima_merger.viewmodel.preview_prompt import SEPARATOR


def suggested_triggers(path: str) -> tuple[str, ...]:
    """The likely trigger words of the LoRA at `path`; none when the file cannot be read."""
    if not path.strip():
        return ()
    try:
        header = read_header(Path(path.strip()))
    except (AnimaMergerError, OSError):
        return ()
    return likely_triggers(header)


def triggers_text(words: tuple[str, ...]) -> str:
    """The words as the field shows them."""
    return SEPARATOR.join(words)

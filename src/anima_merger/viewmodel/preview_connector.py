"""Whether a checkpoint of the Preview page has the Semantic Connector (no Qt).

The header is read here, off the window's thread with the rest of the form check, because the
models of a temporary merge, of a grid axis and of Explore are only paths in the form. A file
that cannot be read gives nothing: the field and Check already say what is wrong with it.
"""

from pathlib import Path

from anima_merger.core.arch import detect_anima
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import read_header
from anima_merger.preview.connector import ConnectorNotSupported, refuse_connector
from anima_merger.viewmodel.form_checks import capital


def connector_problem(path: str) -> str | None:
    """Why the previews refuse the checkpoint at `path` for its connector, else None."""
    try:
        refuse_connector(detect_anima(read_header(Path(path.strip()))))
    except ConnectorNotSupported as problem:
        return capital(problem.reason)
    except (AnimaMergerError, OSError):
        return None
    return None

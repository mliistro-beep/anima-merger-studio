"""The `anima-merger models` command: the model files the previews need, linked where they are.

The command reads the files the user points to and remembers them in the settings file; it
writes a model file only with `download`, which the user must ask for. torch is never loaded.
"""

import argparse
import os
import sys
from pathlib import Path

from anima_merger.cli import EXIT_BAD_INPUT, EXIT_OK, clear_progress, print_error, print_lines
from anima_merger.cli_models_format import (
    CANCELLED,
    DOWNLOAD_CANCELLED,
    NO_LINKS,
    ModelLine,
    already_linked_line,
    download_start_line,
    downloaded_line,
    downloaded_not_linked_advice,
    linked_line,
    not_linked_line,
    status_lines,
    unknown_link_lines,
    unlinked_line,
    verified_line,
    verify_failed_advice,
)
from anima_merger.cli_run import byte_progress, failure_text, guarded
from anima_merger.cli_setup_format import place_lines
from anima_merger.core.errors import AnimaMergerError
from anima_merger.runtime import model_catalog
from anima_merger.runtime.data_dir import (
    DATA_DIR_ENV,
    check_data_dir,
    chosen_data_dir,
    default_data_dir,
    settings_file,
)
from anima_merger.runtime.data_dir_access import prepare_data_dir
from anima_merger.runtime.model_catalog import CatalogModel, catalog_model
from anima_merger.runtime.model_check import (
    ModelState,
    file_facts,
    model_state,
    verify_model_file,
)
from anima_merger.runtime.model_download import download_model, source_url
from anima_merger.runtime.model_search import find_candidates, search_roots
from anima_merger.runtime.paths import RuntimePaths
from anima_merger.runtime.settings import (
    LinkedModel,
    Settings,
    load_settings,
    save_settings,
    with_linked_model,
    without_linked_model,
)

_PLATFORM = sys.platform


def _settings_path() -> Path:
    return settings_file(_PLATFORM, os.environ, Path.home())


def _checked(model: CatalogModel, path: Path) -> LinkedModel:
    """The link for the file at `path` once its content is checked, with progress on a terminal."""
    try:
        return verify_model_file(
            model, path, progress=byte_progress(sys.stderr, f"Checking {model.key}")
        )
    finally:
        clear_progress(sys.stderr)


def _data_dir(settings: Settings) -> Path:
    default = default_data_dir(_PLATFORM, os.environ, Path.home())
    return check_data_dir(chosen_data_dir(os.environ, settings.data_dir, default))


def _show() -> int:
    settings_path = _settings_path()
    settings = load_settings(settings_path)
    data_dir = _data_dir(settings)
    roots = search_roots(RuntimePaths(data_dir), _PLATFORM, os.environ, Path.home())
    lines = []
    for model in model_catalog.CATALOG:
        link = settings.linked_model(model.key)
        facts = None if link is None else file_facts(link.path)
        state = model_state(model, link, facts)
        found = () if state is ModelState.READY else find_candidates(model, roots)
        lines.append(ModelLine(model, state, link, found))
    if os.environ.get(DATA_DIR_ENV):
        source = f"from the variable {DATA_DIR_ENV}"
    else:
        source = "from the settings file" if settings.data_dir is not None else "the default"
    print_lines(place_lines(settings_path, data_dir, source))
    known = {model.key for model in model_catalog.CATALOG}
    print_lines(status_lines(lines))
    print_lines(unknown_link_lines([m for m in settings.linked_models if m.key not in known]))
    return EXIT_OK


def _link(name: str, file: str) -> int:
    model = catalog_model(name, model_catalog.CATALOG)
    settings_path = _settings_path()
    load_settings(settings_path)  # settings that cannot be used: said before the long check
    link = _checked(model, Path(file))
    # Read again: the check takes a while, and the settings may have been changed meanwhile.
    save_settings(settings_path, with_linked_model(load_settings(settings_path), link))
    print_lines([linked_line(model, link)])
    return EXIT_OK


def _label(name: str) -> str:
    """The name to show for the model `name`: its label, or the key itself for a link left by
    another version of the app."""
    known = [model.label for model in model_catalog.CATALOG if model.key == name]
    return known[0] if known else name


def _unlink(name: str) -> int:
    settings_path = _settings_path()
    settings = load_settings(settings_path)
    link = settings.linked_model(name)
    if link is None:
        model = catalog_model(name, model_catalog.CATALOG)  # a name that means nothing: error
        print_lines([not_linked_line(model.label)])
        return EXIT_OK
    save_settings(settings_path, without_linked_model(settings, name))
    print_lines([unlinked_line(_label(name), link)])
    return EXIT_OK


def _verify() -> int:
    settings_path = _settings_path()
    settings = load_settings(settings_path)
    linked = [
        (model, link)
        for model in model_catalog.CATALOG
        if (link := settings.linked_model(model.key)) is not None
    ]
    if not linked:
        print_lines([NO_LINKS])
        return EXIT_OK
    confirmed: list[LinkedModel] = []
    failed = False
    for model, link in linked:
        try:
            fresh = _checked(model, link.path)
        except (AnimaMergerError, OSError) as exc:
            print_error(
                f"{failure_text(exc).rstrip('.')}. {verify_failed_advice(model)}", error=exc
            )
            failed = True
            continue
        confirmed.append(fresh)
        print_lines([verified_line(model, fresh)])
    _save_confirmed(settings_path, confirmed)
    return EXIT_BAD_INPUT if failed else EXIT_OK


def _save_confirmed(settings_path: Path, confirmed: list[LinkedModel]) -> None:
    """Save the new modification time of the files that were touched but have the same content.

    The settings are read again (the check takes a while), and a link that was removed or
    pointed elsewhere meanwhile is left as it is now.
    """
    current = load_settings(settings_path)
    updated: Settings = current
    for fresh in confirmed:
        now = current.linked_model(fresh.key)
        if now is not None and now.path == fresh.path:
            updated = with_linked_model(updated, fresh)
    if updated != current:
        save_settings(settings_path, updated)


def _download(name: str) -> int:
    model = catalog_model(name, model_catalog.CATALOG)
    settings_path = _settings_path()
    settings = load_settings(settings_path)
    link = settings.linked_model(model.key)
    facts = None if link is None else file_facts(link.path)
    if link is not None and model_state(model, link, facts) is ModelState.READY:
        print_lines([already_linked_line(model, link)])
        return EXIT_OK
    url = source_url(model)
    paths = RuntimePaths(_data_dir(settings))
    print_lines(prepare_data_dir(paths), stderr=True)
    print_lines([download_start_line(model, url, paths.models_dir)])
    try:
        fresh = download_model(
            model,
            url,
            paths.models_dir,
            progress=byte_progress(sys.stderr, f"Downloading {model.key}"),
            check_progress=byte_progress(sys.stderr, f"Checking {model.key}"),
        )
    finally:
        clear_progress(sys.stderr)
    # Read again: the download takes a while, and the settings may have been changed meanwhile.
    try:
        save_settings(settings_path, with_linked_model(load_settings(settings_path), fresh))
    except (AnimaMergerError, OSError) as exc:  # the file is there: say how to use it
        print_error(
            f"{failure_text(exc).rstrip('.')}. {downloaded_not_linked_advice(model, fresh)}",
            error=exc,
        )
        return EXIT_BAD_INPUT
    print_lines([downloaded_line(model, fresh)])
    return EXIT_OK


def _models(args: argparse.Namespace) -> int:
    if args.action == "download":
        return _download(args.name)
    if args.action == "link":
        return _link(args.name, args.file)
    if args.action == "unlink":
        return _unlink(args.name)
    if args.action == "verify":
        return _verify()
    return _show()


def run_models(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    cancelled = DOWNLOAD_CANCELLED if args.action == "download" else CANCELLED
    return guarded(lambda: _models(args), cancelled=cancelled)

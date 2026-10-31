"""inspect_paths: inspect every model file under the given files and folders."""

import os
from collections.abc import Iterable

from anima_merger.core.inspect.classify import inspect_file
from anima_merger.core.inspect.report import InspectResult, ReportFn
from anima_merger.core.inspect.scan import scan_inputs
from anima_merger.core.jobs import CancelFn, Cancelled, ProgressFn


def inspect_paths(
    paths: Iterable[str | os.PathLike[str]],
    *,
    recursive: bool = True,
    on_report: ReportFn | None = None,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> InspectResult:
    """One report per `.safetensors` file, in path order, plus what the scan left out.

    A bad input path raises InspectPathError before anything is scanned. `on_report(report)` is
    called with each report as soon as it is made (for a GUI that fills a list while the run
    goes on), then `progress(done, total)`; `cancel()` is asked before each file: when it
    returns True, `Cancelled` is raised. A file that cannot be read never stops the run, it
    gets a report.
    """
    scan = scan_inputs(paths, recursive=recursive)
    total = len(scan.files)
    reports = []
    for done, path in enumerate(scan.files, start=1):
        if cancel is not None and cancel():
            raise Cancelled
        report = inspect_file(path)
        reports.append(report)
        if on_report is not None:
            on_report(report)
        if progress is not None:
            progress(done, total)
    return InspectResult(
        reports=tuple(reports),
        skipped_links=scan.skipped_links,
        ignored=scan.ignored,
        unreadable_folders=scan.unreadable_folders,
    )

"""Running `anima-merger` commands as background jobs, with no Qt.

The app (and a future TUI) runs each long operation as a child process of the command line with
`--events` and reads its JSON events: `events` parses them, `spec` builds the command, `runner`
runs one job and `queue` keeps the jobs in order. `core/jobs.py` is another thing: the progress
and cancel callbacks of the operations themselves.
"""

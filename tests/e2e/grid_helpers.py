"""Helpers of the Grid and Blocks mode tests: children that stand in for `grid` and `blocks`.

The child speaks the `--events` protocol like the real command and never loads torch: with
`--check` it prints a summary line; else it makes the `--out` folder with a `grid.json`, writes
one tiny PNG per cell (skipping the cells already there, as a resumed grid does), then the
sheets (`sheet.jpg`, or one `sheet_zNN.jpg` per Z value) and the `Grid written` line. With
`fail_once` the first run stops with exit 1 after one cell, as a grid that failed half way; with
`fail_early` every run stops before the folder is made, as a grid refused by its own checks.
"""

from anima_merger.preview.blocks_scores import CSV_HEADER
from anima_merger.ui.preview_page import PreviewPage
from anima_merger.viewmodel.preview_grid_form import GridAxisRow, GridForm
from anima_merger.viewmodel.preview_grid_memory import BLOCKS_MODE, EXPLORE_MODE, GRID_MODE

from . import fakes
from .preview_helpers import PNG_1X1, settle

_CHILD = """
args = sys.argv[1:]
options = dict(arg.split("=", 1) for arg in args if arg.startswith("--") and "=" in arg)
if "--check" in args:
    ev(type="line", stream="out", text="Grid: 2 cells (2)")
    ev(type="exit", code=0)
    sys.exit(0)
flags = [flag for flag in ("--x", "--y", "--z") if flag in options]
axes = [options[flag].split("=", 1)[1].split(",") for flag in flags]
out = options["--out"]
if FAIL_EARLY:
    ev(type="line", stream="out", text="The checkpoint cannot be read")
    ev(type="exit", code=1)
    sys.exit(1)
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "grid.json"), "w").write("{}")
cells = [[]]
for values in axes:
    cells = [cell + [n] for cell in cells for n in range(1, len(values) + 1)]
names = ["cell_" + "-".join("%02d" % n for n in cell) + ".png" for cell in cells]
marker = os.path.join(out, "failed-once")
for done, name in enumerate(names, start=1):
    path = os.path.join(out, name)
    if not os.path.exists(path):
        open(path, "wb").write(PNG)
    ev(type="progress", phase="Cells", done=done, total=len(names), unit="items")
    time.sleep(DELAY)
    if FAIL_ONCE and not os.path.exists(marker):
        open(marker, "w").write("x")
        text = "The GPU memory ran out. 1 of %d cells are written" % len(names)
        ev(type="line", stream="out", text=text)
        ev(type="exit", code=1)
        sys.exit(1)
sheets = ["sheet.jpg"]
if len(axes) == 3:
    sheets = ["sheet_z%02d.jpg" % n for n in range(1, len(axes[2]) + 1)]
for sheet in sheets:
    open(os.path.join(out, sheet), "wb").write(PNG)
ev(type="line", stream="out", text="Grid written: " + out + " (%d cells)" % len(names))
ev(type="exit", code=0)
"""


def grid_child(*, delay: float = 0.02, fail_once: bool = False, fail_early: bool = False) -> object:
    """The `run` of the worker: the fake `grid` (`fail_early`: it stops before its folder)."""
    header = (
        f"DELAY = {delay}\nFAIL_ONCE = {fail_once}\nFAIL_EARLY = {fail_early}\n"
        f"PNG = bytes.fromhex({PNG_1X1.hex()!r})\n"
    )
    return fakes.run_script(fakes.PREAMBLE + header + _CHILD)


def grid_mode(page: PreviewPage, form: GridForm) -> None:
    """Switch the page to Grid mode and show the axes `form`."""
    page.mode_bar.buttons[GRID_MODE].click()
    page.grid_fields.set_grid(form)
    settle(page)


def seeds(values: str) -> GridForm:
    return GridForm(x=GridAxisRow("seed", values))


_BLOCKS_CHILD = """
args = sys.argv[1:]
options = dict(arg.split("=", 1) for arg in args if arg.startswith("--") and "=" in arg)
if "--check" in args:
    ev(type="line", stream="out", text="Block analysis: 6 cells")
    ev(type="exit", code=0)
    sys.exit(0)
out = options["--out"]
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "grid.json"), "w").write("{}")
tried = len(options["--blocks"].split(",")) if "--blocks" in options else int(options["--groups"])
count = tried + 2
for n in range(1, count + 1):
    open(os.path.join(out, "cell_%02d.png" % n), "wb").write(PNG)
    ev(type="progress", phase="Cells", done=n, total=count, unit="items")
    time.sleep(DELAY)
rows = [HEADER, "1,ref,,,0.000,0.00,"]
for n in range(tried):
    share = "%.4f" % ((n + 1) / (tried + 1))
    rows.append("%d,blocks %d @0,%d,0,1.000,5.00,%s" % (n + 2, n, n, share))
rows.append("%d,off,,,9.000,50.00,1.0000" % count)
open(os.path.join(out, "blocks.csv"), "w").write("\\n".join(rows) + "\\n")
open(os.path.join(out, "sheet.jpg"), "wb").write(PNG)
ev(type="line", stream="out", text="Grid written: " + out)
ev(type="exit", code=0)
"""


def blocks_child(*, delay: float = 0.02) -> object:
    """The `run` of the worker: the fake `blocks` (cells, a table where the last group has the
    largest share, the sheet)."""
    header = f"DELAY = {delay}\nHEADER = {CSV_HEADER!r}\nPNG = bytes.fromhex({PNG_1X1.hex()!r})\n"
    return fakes.run_script(fakes.PREAMBLE + header + _BLOCKS_CHILD)


def blocks_mode(page: PreviewPage) -> None:
    page.mode_bar.buttons[BLOCKS_MODE].click()
    settle(page)


_EXPLORE_CHILD = """
args = sys.argv[1:]
options = dict(arg.split("=", 1) for arg in args if arg.startswith("--") and "=" in arg)
if "--check" in args:
    ev(type="line", stream="out", text="Exploration: " + options.get("--count", "8") + " merges")
    ev(type="exit", code=0)
    sys.exit(0)
out = options["--out"]
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "grid.json"), "w").write("{}")
count = int(options["--count"])
for n in range(1, count + 1):
    open(os.path.join(out, "cell_%02d.png" % n), "wb").write(PNG)
    ev(type="progress", phase="Cells", done=n, total=count, unit="items")
open(os.path.join(out, "sheet.jpg"), "wb").write(PNG)
ev(type="line", stream="out", text="Grid written: " + out)
ev(type="exit", code=0)
"""


def explore_child() -> object:
    """The `run` of the worker: the fake `explore` (cells and a sheet)."""
    header = f"PNG = bytes.fromhex({PNG_1X1.hex()!r})\n"
    return fakes.run_script(fakes.PREAMBLE + header + _EXPLORE_CHILD)


def explore_mode(page: PreviewPage, models: tuple[str, ...] = ()) -> None:
    page.mode_bar.buttons[EXPLORE_MODE].click()
    if models:
        page.explore_fields.models.set_paths(models)
        page.explore_fields.models.changed.emit()
    settle(page)

"""Screenshots of the app for the README and the manual (M5f3). A development tool: not part of
the installed app.

Usage, from the folder of the app, with the development venv and a graphical session:

    .venv/bin/python tools/screenshots.py [--demo demo] [--out DOCS/images] [shot ...]

It opens the real window, fills the pages with real files and saves each page with `grab()` at a
fixed size. The files are reached through links with plain names in `<demo>/models` (the real
files are only read); the settings, the Library and the History of the run live in `<demo>` too
(XDG_CONFIG_HOME and XDG_DATA_HOME), so the user's own setup is never touched. Outputs go to
`<demo>/output`. The default `<demo>` is `demo/` in the folder of the app, ignored by git: it holds
links to the user's model files and the outputs, and stays private.

The previews need the runtime: `venv` and `sd-scripts` of `data/` are copied into the demo data
folder as hard links (same disk needed; the app refuses a runtime that is a symbolic link), the
markers as real files, and the linked text encoder and VAE are taken from `data/config`. The copy
is made once: after a runtime update, delete `<demo>` first. The steps `covers` and `preview`
generate images on the GPU: check `nvidia-smi` first and run the script under a memory cap
(`systemd-run --user --scope -p MemoryMax=... -p MemorySwapMax=...`). The shots leave out the
folders of the user's models: Runtime shows only its first box, Preview only the grid.
"""

import argparse
import os
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

WIDTH, HEIGHT = 1440, 900
GUIDE_SIZE = (760, 860)
RUNTIME_MARGIN = 3  # pixels kept under the Runtime box
KRITA = Path.home() / ".local/share/krita/ai_diffusion/server/models"
# Plain name in the demo folder -> the real file (read only).
LINKS: dict[str, Path] = {
    "checkpoints/anima_base_v10.safetensors": KRITA / "diffusion_models/anima_baseV10.safetensors",
    "checkpoints/anima_aesthetic_v11.safetensors": KRITA
    / "diffusion_models/anima_aestheticV11.safetensors",
    "loras/watercolor_inks/watercolor_inks.safetensors": KRITA
    / "loras/_anima/WatercolorInks/WatercolorInksAnima.safetensors",
    "loras/western_illustration/western_illustration_v2.safetensors": KRITA
    / "loras/_anima/illustra/WesternIllustration.v2.Illustra.safetensors",
    "loras/fantasy_detailer/fantasy_detailer.safetensors": KRITA
    / "loras/_anima/hkboost/AnimaFantasyDetailer.safetensors",
    "loras/fantastyle/fantastyle_v2.safetensors": KRITA
    / "loras/_anima/fantastyle/80FantaStyleAnimaV2LYCO.safetensors",
}
TIMEOUT_S = 120.0
GENERATION_TIMEOUT_S = 1800.0
APP_FOLDER = Path(__file__).resolve().parent.parent
REAL_DATA = APP_FOLDER / "data"
# Folders of the installed runtime, copied into the demo data folder: the app refuses a data
# folder whose runtime is a symbolic link, so the large ones are copied as hard links (no space
# used; nothing writes into them) and the markers as small real files.
HARD_LINKED = ("venv", "sd-scripts")
COPIED = ("markers",)
LORAS = "models/loras"
WATERCOLOR = f"{LORAS}/watercolor_inks/watercolor_inks.safetensors"
WESTERN = f"{LORAS}/western_illustration/western_illustration_v2.safetensors"
DETAILER = f"{LORAS}/fantasy_detailer/fantasy_detailer.safetensors"
FANTASTYLE = f"{LORAS}/fantastyle/fantastyle_v2.safetensors"
BASE = "models/checkpoints/anima_base_v10.safetensors"
AESTHETIC = "models/checkpoints/anima_aesthetic_v11.safetensors"
# One picture per LoRA, so that the Library shows covers: (prompt, LoRA).
COVERS = (
    ("a lighthouse on a rocky cliff at sunset, waves, dramatic sky", WATERCOLOR),
    ("a girl reading a book in an old library, warm light, cozy", WESTERN),
    ("a fantasy castle on a mountain, clouds, morning light", DETAILER),
    ("a cat sitting on a windowsill, rain outside, soft colors", FANTASTYLE),
)


def prepare_demo(demo: Path) -> None:
    """The links of the demo folder, made again on every run."""
    for name, target in LINKS.items():
        if not target.is_file():
            raise SystemExit(f"Missing model file: {target}")
        link = demo / "models" / name
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            link.unlink()
        link.symlink_to(target)
    (demo / "output").mkdir(parents=True, exist_ok=True)
    data = demo / "share" / "anima-merger-studio"
    data.mkdir(parents=True, exist_ok=True)
    models = data / "models"  # an earlier run left a link here
    if models.is_symlink():
        models.unlink()
    models.mkdir(exist_ok=True)
    for item in (*HARD_LINKED, *COPIED):
        target = data / item
        if target.is_symlink():
            target.unlink()
        elif target.is_dir() and not any(target.iterdir()):
            target.rmdir()
        if not target.exists():
            copy = os.link if item in HARD_LINKED else shutil.copy2
            shutil.copytree(REAL_DATA / item, target, symlinks=True, copy_function=copy)


def set_environment(demo: Path) -> None:
    """Settings, Library and History of the run in the demo folder, the interface in English."""
    os.environ.pop("ANIMA_MERGER_HOME", None)
    os.environ.pop("ANIMA_MERGER_DATA_DIR", None)
    os.environ["XDG_CONFIG_HOME"] = str(demo / "config")
    os.environ["XDG_DATA_HOME"] = str(demo / "share")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Screenshots of the app.")
    parser.add_argument("--demo", type=Path, default=APP_FOLDER / "demo")
    parser.add_argument("--out", type=Path, default=Path("DOCS/images"))
    parser.add_argument("shots", nargs="*")
    args = parser.parse_args(argv)
    demo = args.demo.expanduser().resolve()
    prepare_demo(demo)
    set_environment(demo)
    return _run(demo, args.out.resolve(), args.shots)


def _run(demo: Path, out: Path, wanted: list[str]) -> int:
    # Imported only now: the environment above decides where the app keeps its files.
    from PySide6.QtWidgets import QApplication

    from anima_merger.main import create_application, create_window
    from anima_merger.runtime.data_dir import settings_file
    from anima_merger.runtime.settings import Settings, load_settings, save_settings
    from anima_merger.ui.language_setup import setup_language

    settings_path = settings_file(sys.platform, os.environ, Path.home())
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    real = load_settings(REAL_DATA / "config" / "settings.json")
    save_settings(
        settings_path,
        Settings(
            explanation_language="en",
            linked_models=real.linked_models,
            images_dir=demo / "output" / "images",
            library_dirs=(demo / "models" / "loras",),
            checkpoint_output_dir=demo / "output",
            lora_output_dir=demo / "output",
            accepted_notice=1,
        ),
    )
    app = create_application()
    setup_language(app, settings_path, "en_US")
    window = create_window()
    window.resize(WIDTH, HEIGHT)
    window.show()
    _wait(lambda: True, 1.0)
    out.mkdir(parents=True, exist_ok=True)
    # Each step returns the widget to save, or None for a step that only prepares (covers).
    shots: dict[str, Callable[[Any, Path], Any]] = {
        "merge": shot_merge,
        "analysis": shot_analysis,
        "compatibility": shot_compatibility,
        "fix-conflict": shot_fix_conflict,
        "bake": shot_bake,
        "resize": shot_resize,
        "remap": shot_remap,
        "covers": make_covers,
        "preview": shot_preview,
        "library": shot_library,
        "history": shot_history,
        "guide": shot_guide,
        "runtime": shot_runtime,
    }
    for name in wanted or list(shots):
        widget = shots[name](window, demo)
        if widget is None:
            continue
        _wait(lambda: True, 0.5)
        path = out / f"{name}.png"
        # A step may return (widget, picture) to save only a part of the widget.
        widget, picture = widget if isinstance(widget, tuple) else (widget, widget.grab())
        picture.save(str(path), "PNG", 9)
        print(f"Saved {path}", flush=True)  # noqa: T201 - a development tool
        if widget is not window:
            widget.close()
    window.close()
    QApplication.processEvents()
    return 0


def _wait(
    condition: Callable[[], bool], at_least_s: float = 0.0, timeout_s: float = TIMEOUT_S
) -> None:
    """Process events until `condition` holds, and for at least `at_least_s`."""
    from PySide6.QtWidgets import QApplication

    start = time.monotonic()
    while time.monotonic() - start < at_least_s or not condition():
        QApplication.processEvents()
        time.sleep(0.02)
        if time.monotonic() - start > timeout_s:
            raise SystemExit("Timed out waiting for the window")


def _settle(page: Any) -> None:
    """The files of the page read and its form checked."""
    pickers = page.fields.pickers() if hasattr(page.fields, "pickers") else [page.fields.file]
    _wait(lambda: not any(p.is_reading() for p in pickers))
    _wait(lambda: not page.is_checking_form(), 0.5)


def _run_job(page: Any, button: Any, timeout_s: float = TIMEOUT_S) -> None:
    """Click Check or Start of an operation page and wait for the job to end."""
    _settle(page)
    if not button.isEnabled():
        raise SystemExit(f"{button.text()} is disabled: {page.todo_label.text()}")
    button.click()
    _wait(lambda: page.tracker.is_busy(), 0.0, 10.0)
    _wait(lambda: not page.tracker.is_busy(), 1.0, timeout_s)


def _page(window: Any, key: str) -> Any:
    window.show_page(key)
    return window.stack.currentWidget()


def shot_merge(window: Any, demo: Path) -> Any:
    from anima_merger.viewmodel.merge_form import WeightsSource

    window.advanced_check.setChecked(True)
    page = _page(window, "merge")
    fields = page.fields
    fields.pickers[0].set_path(str(demo / BASE))
    fields.pickers[1].set_path(str(demo / AESTHETIC))
    _wait(lambda: not any(p.is_reading() for p in fields.pickers))
    fields.source_combo.setCurrentIndex(fields.source_combo.findData(WeightsSource.MANUAL.value))
    fields.weights.set_text("global=0.3, blocks.8-19=0.7")
    fields.output.set_path(str(demo / "output" / "anima_base_aesthetic_mid.safetensors"))
    _wait(lambda: not page.is_checking_form(), 1.0)
    return window


def shot_analysis(window: Any, demo: Path) -> Any:
    page = _page(window, "analysis")
    fields = page.fields
    fields.file.set_path(str(demo / WATERCOLOR))
    _wait(lambda: not any(p.is_reading() for p in fields.pickers()))
    _wait(lambda: not page.is_checking_form())
    page.run_button.click()
    _wait(lambda: not page.is_running(), 1.0)
    return window


def _scroll_to_end(widget: Any) -> None:
    """Scroll every area around `widget` to its end, where the results are."""
    from PySide6.QtWidgets import QScrollArea

    _wait(lambda: True, 0.3)  # the layout of the result first
    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, QScrollArea):
            bar = parent.verticalScrollBar()
            bar.setValue(bar.maximum())
        parent = parent.parentWidget()
    _wait(lambda: True, 0.3)


def _scroll_above(widget: Any) -> None:
    """Scroll the area around `widget` so that `widget` starts just below what shows."""
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QScrollArea

    _wait(lambda: True, 0.3)
    area = widget.parentWidget()
    while area is not None and not isinstance(area, QScrollArea):
        area = area.parentWidget()
    if area is None:
        raise SystemExit("No scroll area around the widget")
    top = widget.mapTo(area.widget(), QPoint(0, 0)).y()
    area.verticalScrollBar().setValue(max(0, top - area.viewport().height()))
    _wait(lambda: True, 0.3)


def shot_compatibility(window: Any, demo: Path) -> Any:
    page = _page(window, "compatibility")
    rows = page.fields.lora_list.row_widgets()
    for row, name in zip(rows, (WATERCOLOR, WESTERN), strict=True):
        row.picker.set_path(str(demo / name))
    _wait(lambda: not page.fields.is_reading())
    _wait(lambda: not page.is_checking_form(), 0.5)
    page.run_button.click()
    _wait(lambda: not page.is_running(), 1.0)
    _scroll_to_end(page.report_view)
    return window


def shot_fix_conflict(window: Any, demo: Path) -> Any:
    page = _page(window, "compat-fix")
    page.fields.reference.set_path(str(demo / WATERCOLOR))
    page.fields.fix.set_path(str(demo / WESTERN))
    page.fields.output.set_path(str(demo / "output" / "western_without_watercolor.safetensors"))
    _run_job(page, page.check_button)
    return window


def shot_bake(window: Any, demo: Path) -> Any:
    from anima_merger.viewmodel.bake_form import BakeLoraRow

    page = _page(window, "bake")
    page.fields.checkpoint.set_path(str(demo / BASE))
    page.fields.lora_list.set_rows([BakeLoraRow(str(demo / WATERCOLOR))])
    page.fields.output.set_path(str(demo / "output" / "anima_base_watercolor.safetensors"))
    _run_job(page, page.check_button)
    return window


def shot_resize(window: Any, demo: Path) -> Any:
    page = _page(window, "lora-resize")
    page.fields.lora.set_path(str(demo / WATERCOLOR))
    page.fields.rank_edit.setText("16")
    page.fields.output.set_path(str(demo / "output" / "watercolor_inks_rank16.safetensors"))
    _run_job(page, page.start_button, 600.0)
    return window


def shot_remap(window: Any, demo: Path) -> Any:
    from anima_merger.viewmodel.convert_form import ConvertOperation

    page = _page(window, "convert")
    fields = page.fields
    fields.file.set_path(str(demo / WATERCOLOR))
    _wait(lambda: not fields.file.is_reading())
    fields.operation_combo.setCurrentIndex(
        fields.operation_combo.findData(ConvertOperation.REMAP.value)
    )
    fields.blocks_combo.select("40")
    fields.output.set_path(str(demo / "output" / "watercolor_inks_40_blocks.safetensors"))
    _run_job(page, page.start_button, 600.0)
    return window


def _preview_ready(page: Any) -> None:
    _wait(lambda: not page.is_reading_readiness())
    _wait(lambda: not page.fields.is_reading())
    _wait(lambda: not page.is_checking_form(), 0.5)


def _generate(page: Any) -> None:
    _preview_ready(page)
    if not page.start_button.isEnabled():
        raise SystemExit(f"Start is disabled: {page.todo_label.text()}")
    page.start_button.click()
    _wait(lambda: page.tracker.is_busy(), 0.0, 10.0)
    _wait(lambda: not page.tracker.is_busy(), 1.0, GENERATION_TIMEOUT_S)


def _preview_form(page: Any, demo: Path, prompt: str, lora: str) -> None:
    fields = page.fields
    fields.checkpoint.set_path(str(demo / BASE))
    fields.prompt_edit.setPlainText(prompt)
    fields.lora_list.set_rows([])
    fields.lora_list.add_row()
    fields.lora_list.row_widgets()[-1].picker.set_path(str(demo / lora))


def make_covers(window: Any, demo: Path) -> None:
    from anima_merger.viewmodel.preview_grid_memory import IMAGE_MODE

    page = _page(window, "preview")
    page.set_mode(IMAGE_MODE)
    for prompt, lora in COVERS:
        _preview_form(page, demo, prompt, lora)
        _generate(page)
        print(f"Generated: {prompt}", flush=True)  # noqa: T201


def shot_preview(window: Any, demo: Path) -> Any:
    from anima_merger.viewmodel.preview_grid_form import GridAxisRow, GridForm
    from anima_merger.viewmodel.preview_grid_memory import GRID_MODE

    page = _page(window, "preview")
    page.set_mode(GRID_MODE)
    prompt, lora = COVERS[0]
    _preview_form(page, demo, prompt, lora)
    page.grid_fields.set_grid(
        GridForm(x=GridAxisRow("strength1", "0, 0.5, 1"), y=GridAxisRow("seed", "1, 2"))
    )
    _generate(page)
    _scroll_above(page.details_view)  # its lines name the folders of the user's models
    return window


def shot_library(window: Any, demo: Path) -> Any:
    page = _page(window, "library")

    def idle() -> bool:
        return not page.is_scanning() and not page._reader.is_running()

    _wait(idle, 1.0)
    page.scan()
    _wait(idle, 1.0)
    if page.table.rowCount():
        page.table.selectRow(0)
    _wait(idle, 1.0)
    return window


def shot_history(window: Any, demo: Path) -> Any:
    page = _page(window, "history")
    page.refresh()
    _wait(lambda: not page.is_busy(), 1.0)
    if page.table.rowCount():
        page.table.selectRow(0)
    _wait(lambda: not page.is_busy(), 1.0)
    return window


def shot_guide(window: Any, demo: Path) -> Any:
    from anima_merger.ui.widgets.help_card import HelpButton

    page = _page(window, "merge")
    buttons = [b for b in page.findChildren(HelpButton) if b.key() == "merge.method"]
    if not buttons:
        raise SystemExit("No help button for merge.method")
    buttons[0].open_card()
    dialog = buttons[0].dialog
    dialog.resize(*GUIDE_SIZE)
    _wait(lambda: dialog.isVisible(), 0.5)
    return dialog


def shot_runtime(window: Any, demo: Path) -> Any:
    from PySide6.QtCore import QPoint, QRect
    from PySide6.QtWidgets import QGroupBox

    dialog = window.open_runtime_dialog()
    dialog.show()
    _wait(lambda: not dialog.is_busy(), 1.0)
    # Only the Runtime box: the boxes of the models below show where the user keeps them.
    (box,) = [b for b in dialog.findChildren(QGroupBox) if b.title() == "Runtime"]
    bottom = box.mapTo(dialog, QPoint(0, box.height())).y() + RUNTIME_MARGIN
    return dialog, dialog.grab(QRect(0, 0, dialog.width(), bottom))


if __name__ == "__main__":
    raise SystemExit(main())

"""The groups of errors the app can stop with, each explained by one guide card (M4.10c).

An error is any `AnimaMergerError`. Its group is found by walking its classes from the most
specific one up: the first class named in `GROUP_OF` gives the group, so a new subclass falls into
the group of its parent. The classes are named as text (`module.Class`), so this module imports
none of them and the guide stays below the core, the CLI and the pages. The card of a group is
`errors.error.<group>`; `tests/unit/test_error_groups.py` checks that every class reaches a group
or is in `NO_CARD`, and that every name below is a real class.
"""

from anima_merger.guide.topics import ERRORS

_PACKAGE = "anima_merger."

# group -> the classes (module.Class, under anima_merger) that start it
_GROUPS: dict[str, tuple[str, ...]] = {
    "file-format": (
        "core.io.SafetensorsHeaderError",
        "core.hashing.HashError",
        "core.inspect.scan.InspectPathError",
        "viewmodel.model_summary.ModelPathError",
    ),
    "file-damaged": (
        "core.io_tensor.FileChanged",
        "core.io_tensor_data.TensorReadError",
    ),
    "not-anima": (
        "core.arch.errors.ArchitectureError",
        "core.lora_analysis_errors.LoraNotAnalyzable",
        "viewmodel.analysis_run.AnalysisRefused",
        "core.precision.UnsupportedSource",
    ),
    "lora-format": (
        "core.lora_format.errors.LoraFormatError",
        "core.lora_delta_errors.LoraDeltaError",
        "core.lora_apply_errors.LoraNotUsable",
        "core.lora_merge_errors.LoraNotMergeable",
        "core.remap_errors.LoraNotRemappable",
        "core.lora_te_plan.TeNotALora",
        "cli_lora_entries.LoraInputError",
        "cli_generate_errors.LoraRefused",
    ),
    "models-differ": (
        "core.lora_delta_errors.LoraTargetMismatch",
        "core.lora_extract_errors.ExtractGenerationsDiffer",
        "core.lora_extract_errors.ExtractShapesDiffer",
        "core.compat_fix_errors.FixGenerationsDiffer",
        "core.compat_errors.BaseCheckpointMismatch",
        "core.lora_merge_errors.LoraSizesDiffer",
        "core.methods_errors.ShapeMismatch",
        "core.arch.errors.CannotRemapDown",
    ),
    "remap": (
        "core.remap_errors.RemapError",
        "core.arch.errors.ManifestError",
    ),
    "weights": (
        "core.weights_errors.WeightsError",
        "viewmodel.weights_file.WeightsFileError",
        "runtime.weight_presets.WeightPresetError",
        "preview.block_ranges.BlockListError",
        "preview.lora_block_scale.BlockScaleError",
    ),
    "merge": (
        "core.merge_errors.MergeError",
        "core.methods_errors.MethodError",
        "preview.merge_job.MergeJobError",
        "preview.merge_source.MergeSourceError",
    ),
    "bake": ("core.lora_apply_errors.BakeError",),
    "lora-merge": (
        "core.lora_merge_errors.LoraMergeError",
        "cli_lora_resize.LoraResizeInputError",
        "viewmodel.rank_numbers.InvalidRankValue",
    ),
    "extract": ("core.lora_extract_errors.LoraExtractError",),
    "compat": ("core.compat_errors.CompatError",),
    "block-map": ("core.blockmap.errors.BlockMapError",),
    "compat-fix": ("core.compat_fix_errors.CompatFixError",),
    "precision": ("core.precision.PrecisionError",),
    "recipe": (
        "core.recipe.RecipeError",
        "viewmodel.merge_recipe.RecipeLoadError",
        "viewmodel.preview_picture.PictureNotUsable",
    ),
    "writing": (
        "core.atomic_file.SafeWriteError",
        "core.io_write.SafetensorsPlanError",
        "core.io_write.TensorStreamError",
        "core.lora_te_plan.TeSplitError",
        "cli_generate_output.ImagesFolderNotMakeable",
        "preview.output_name.ImageNameError",
        "preview.grid_folder.GridFolderError",
        "preview.grid_sheet_files.SheetError",
        "preview.blocks_files.BlocksFileError",
    ),
    "safety-check": ("core.safety_types.SafetyCheckFailed",),
    "preview": (
        "cli_generate_errors.PreviewNotReady",
        "cli_generate_errors.GenerationFailed",
        "preview.run_process.ChildStartError",
        "preview.request.GenerationRequestError",
        "preview.connector.ConnectorNotSupported",
        "preview.grid_axes.AxisError",
        "preview.grid_lock.GridLockError",
        "preview.grid_queue.QueueError",
        "preview.blocks_scores.ScoreError",
        "viewmodel.preview_blocks_result.BlocksTableError",
    ),
    "setup": (
        "bootstrap.runner.InstallError",
        "runtime.model_download.ModelDownloadError",
        "runtime.model_check.ModelFileError",
        "runtime.model_catalog.UnknownModel",
        "runtime.data_dir.DataDirError",
        "bootstrap.old_data.OldDataError",
        "bootstrap.uninstall.UninstallError",
        "bootstrap.menu_entry.MenuEntryError",
        "runtime.settings.SettingsError",
        "runtime.recent_files.RecentFilesError",
        "viewmodel.output_folders.OutputFolderRefused",
    ),
    "library-history": (
        "library.index_file.LibraryIndexError",
        "library.edit.NotInLibrary",
        "library.civitai_client.CivitaiError",
        "library.civitai_parse.CivitaiAnswerError",
        "history.journal.HistoryJournalError",
        "history.search.UnknownHistoryId",
        "history.search.AmbiguousHistoryId",
        "history.add_file.FileNotAddable",
        "viewmodel.library_edit.LibraryFormError",
        "viewmodel.library_folders.FolderRefused",
    ),
}

# Errors with no card, and why: the page shows a form value's error under its field; the others
# are faults of the app itself (its texts, its jobs), or a reason told in place of a result.
NO_CARD: frozenset[str] = frozenset(
    {
        # a value of a form: the page says it under the field, before anything runs
        "viewmodel.bake_form.InvalidBakeForm",
        "viewmodel.compat_fix_form.InvalidCompatFixForm",
        "viewmodel.convert_form.InvalidConvertForm",
        "viewmodel.lora_extract_form.InvalidLoraExtractForm",
        "viewmodel.lora_merge_form.InvalidLoraMergeForm",
        "viewmodel.lora_resize_form.InvalidLoraResizeForm",
        "viewmodel.merge_form.InvalidMergeForm",
        "viewmodel.preview_form.InvalidPreviewForm",
        "viewmodel.lora_choices.InvalidChoice",
        # the app's own texts and parts: a fault to report (or a job file written by hand), not
        # something a page lets the user cause
        "guide.errors.GuideError",
        "i18n.errors.I18nError",
        "jobs.spec.InvalidJobSpec",
        "jobs.queue.JobQueueError",
        "viewmodel.modes.DuplicateField",
        "viewmodel.modes.InvalidFieldKey",
        "ui.job_worker.WorkerClosed",  # a job given while the window closes
        # why there is no heat map: told in place of the map
        "heatmap.errors.HeatmapError",
    }
)

GROUP_OF: dict[str, str] = {
    _PACKAGE + name: group for group, names in _GROUPS.items() for name in names
}
GROUPS: tuple[str, ...] = tuple(_GROUPS)


def _name(kind: type) -> str:
    return f"{kind.__module__}.{kind.__qualname__}"


def error_group(error: BaseException) -> str | None:
    """The group of `error`, or None when it has no card (`NO_CARD`, or not an error of the
    app)."""
    return group_of(type(error))


def group_of(kind: type[BaseException]) -> str | None:
    """The group of the errors of class `kind`. Its classes are walked in method resolution
    order and the first one named in `GROUP_OF` or `NO_CARD` decides (none has both kinds of
    parents today)."""
    for base in kind.__mro__:
        name = _name(base)
        if name in GROUP_OF:
            return GROUP_OF[name]
        if name.removeprefix(_PACKAGE) in NO_CARD:
            return None
    return None


def error_key(group: str) -> str:
    """The key of the card of a group."""
    return f"{ERRORS}.error.{group}"

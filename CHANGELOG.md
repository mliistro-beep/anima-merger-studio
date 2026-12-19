# Changelog

All notable changes to Anima Merger Studio are written here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-19

The first public release.

### Added

- **Operations on checkpoints and LoRAs**, each with weights per block for the 28, 40 or 52 blocks
  of Anima 2B, 2.9B and 3.8B:
  [merge checkpoints](DOCS/manual/en/merge.md) (blend, add difference, slerp, automatic cosine and
  Model Stock), [bake LoRAs into a checkpoint](DOCS/manual/en/bake.md),
  [merge LoRAs](DOCS/manual/en/lora-merge.md), [resize a LoRA](DOCS/manual/en/lora-resize.md),
  [extract a LoRA](DOCS/manual/en/extract.md) from two checkpoints, and
  [convert and remap](DOCS/manual/en/convert.md): precision, LoRA format, key prefix, and LoRAs
  moved from 28 blocks to 40 or 52.
- **Checks**: [analysis](DOCS/manual/en/analysis.md) of a checkpoint or a LoRA and comparison of
  two checkpoints, with heat maps per block; [compatibility](DOCS/manual/en/compatibility.md) of
  2 to 8 LoRAs, or of the epochs of one training; [fix a conflict](DOCS/manual/en/compat-fix.md)
  between two LoRAs.
- **[Previews](DOCS/manual/en/preview.md)**: images, XYZ grids, the blocks of a LoRA that matter
  for an image, and random merges, on an NVIDIA graphics card; images keep their settings.
- **[LoRA Library](DOCS/manual/en/library.md)**: trainings, epochs, trigger words, tags, pictures
  and your own notes; Civitai lookups by hash, off until you turn them on.
- **[History](DOCS/manual/en/history.md)** of every job, and recipes stored in every file the app
  writes, to load the settings back.
- **An explanation card for every option, warning and error**, with a reliability label: certo,
  probabile or da verificare su Anima.
- **Window in English or Italian**, Simple and Advanced mode, presets and recent files.
- **[Command line](DOCS/manual/en/command-line.md)**: every operation of the window from a terminal.
- **Safe files**: models are read only as `.safetensors`, source files are never changed, and an
  output is published only when it is complete.
- **Self-installing runtime** in the `data` folder beside the launcher, which goes on from where
  it stopped; an entry in the menu of the applications (`--add-to-menu`) and a complete removal
  (`--uninstall`).
- A [user manual](DOCS/manual/en/index.md) in English and Italian.

### Known limits

- Linux (x86_64) only. Windows and macOS have not been tried.
- What each block does in Anima images has not been measured yet (the block map with the
  Effective Block Analyzer comes after 0.1). The heat maps show measures of the weights, and the
  cards about blocks say "da verificare su Anima".
- Remapping a LoRA to a larger generation uses an exact mapping, but which generation an old LoRA
  was made for is often a guess, and its effect on the larger model is to verify with a preview.
- The previews do not use the Semantic Connector of Anima-3.8B v1.1.
- Only plain low-rank LoRAs are read: LoHa, LoKr, DoRA and OFT are not supported.

### Known defects

Minor defects, left for a version after 0.1. Those marked *(not reproduced)* were found in a
review of the code and have not been seen in use yet.

- **History**: the detail of an entry does not refresh after Resume; very long command lines are
  shortened in the History, and Copy and Resume then offer the shortened form; the order of the
  list can differ from the Started column *(not reproduced)*.
- **Preview**: with the same LoRA in two rows, the Blocks mode always analyses the first one; the
  weights of a temporary merge are only checked when the job starts, not in the form; the titles of
  some grids name Resume when it is not offered *(not reproduced)*.
- **Window and jobs**: a job may keep running if the app is ended from outside (SIGTERM, SIGHUP);
  the window position, last page and mode are not saved when the app is stopped with Ctrl+C; the
  log of a very long job is kept whole in memory *(not reproduced)*.
- **LoRA Library**: in Italian, "Look up" and "Search" are both shown as "Cerca"; with "Only this
  file" the trigger words of the training are not shown *(the second not reproduced)*.
- **Convert and remap** does not say why a file is "made for" a given generation; in
  **Compatibility**, typing the folder of the epochs starts a new reading at each key press
  *(not reproduced)*.
- **Settings**: with two copies of the app open, the recent files and the weight presets saved
  at the same moment can lose one entry *(not reproduced)*.
- A LoHa or LoKr that touches only blocks past 27 is called "not Anima" instead of "a generation
  this version cannot use".
- A file name with bytes that are not UTF-8 is written in two different forms in the terminal and
  in the CSV tables.

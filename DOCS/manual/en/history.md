# History

Find what you made before and bring back its settings.

[User manual](index.md)

![The History page with an entry selected](../../images/history.png)

## What it is for

Every job the app runs is written in the History: the command, when it ran, how it ended,
the files it read (with their hashes) and the files it wrote, with the first picture for a
preview. You find a merge of last month, see how it was made, and run it again with a change.

## Finding and reusing a job, step by step

1. Type in the search field (a file name, part of a path, a hash, an error), or filter by
   command, outcome or origin.
2. Select an entry to see its detail.
3. **Load into the page** opens the page of that operation with the same settings. For an
   image, **Use in the Preview** puts its settings back in the Preview page.
4. Copy the command line to run the same job in a terminal.

**Add files** puts in the History files that this app made but that are not in it (for
example, files made on another computer): their recipe is read from the file.
**Remove from the History** takes entries off the list; no model or image is deleted.

## Options

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### History

*Command line:* `argument ACTION`

**What it does.** The History lists the operations the app ran, from the window or from the terminal (merge, bake, lora-merge, lora-resize, extract, convert, remap, compat, compat-fix, analyze, compare, blockmap, generate, grid, blocks, explore): command line, folder, start time, duration, outcome (finished, failed, cancelled), last error, files written and models read.

**Typical effect.** Each operation records itself when it ends, so nothing has to be done. The History only reads and lists: it never moves, changes or deletes a file, and the files may have been moved or deleted since. It is kept in history.jsonl in the data folder, private to you (it holds full paths, never put in the files the app shares); the newest 10,000 entries are kept (fewer only if they are very big: the file stays under about 48 MB). Without an action the command shows the newest 20 entries.

**When to use it.** Find again how a model or an image was made, which models a run read, why a run failed, or where its files went.

**Details.** The command line, outcome, times and files written are certain. The SHA-256 of a model read is taken from the recipe stored in the file written: certain for that file; without such a file (a failed run, a preview, an analysis), or when two models read have the same file name, it says 'not known'. A check (the Check button) and the commands that only show or set things up are not recorded. If the History file cannot be written the operation still runs and a warning says so.

**Reliability.** certo

**Values:**

- **list** (certo): The entries, newest first, one per line: short id, local time, outcome, command, duration, first file written or the error. On the page they are all listed, with the Search box and the Outcome, Command and Origin filters.
- **search** (certo): The entries that hold TEXT (case ignored) in the command line, a path, a hash or the error: for example the name of a model, to see every run that read or wrote it.
- **show** (certo): Everything about one entry: the whole command line, the folder, the files written with their size, the models read with their SHA-256 when known, and the error. The first characters of the id (at least 4) are enough when only one entry starts with them.
- **add** (certo): Adds files made before the History, or by other programs: a .safetensors with a recipe of this app (the operation and the models of its recipe), or a .png with the settings of this app (certain) or the parameters of A1111 / Forge (probable). No command runs: the entry is marked "added", its time is the one of the file and its duration is not known. The models it names are found by SHA-256 (certain) or by name (probable) in the LoRA Library and beside the file; one not found is left out. A file already in the History is not added twice; a .safetensors without a recipe of this app is refused, with the reason.

<!-- end of the generated options -->

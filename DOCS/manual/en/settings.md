# Settings

Folders, graphics card and language.

[User manual](index.md)

## What it is for

The Settings page has four tabs:

- **General**: the data folder, the folder of the generated images, the graphics card used by
  the previews (when the computer has more than one) and the language of the window (Italian or
  English).
- **Preview models**: the text encoder and the VAE the previews use, and their state.
  **Runtime and models...** links or downloads them (see [Runtime and models](runtime.md)).
- **Folders and recent files**: where the Browse button starts for new checkpoints and new
  LoRAs, and **Clear the recent files** (it empties the list; no file is deleted).
- **Library and Civitai**: whether the [LoRA Library](library.md) may ask Civitai about your
  files, which Civitai sites, and the highest level of the images it may download. The adult
  levels stay hidden unless you unlock them.

Press **Save** after a change; **Reload** puts back what is saved.

## Options

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### Data folder

*Command line:* `--data-dir`

**What it does.** Uses this folder for the Python environment of the app, sd-scripts and the downloaded models, and saves it in the settings file.

**Typical effect.** The folder must be a full path that other users cannot write to; the installation of torch stops before it starts if the disk has less than 12 GB free. It cannot be given while the variable ANIMA\_MERGER\_DATA\_DIR is set, because the variable would win. The folder is saved only after it passed every check. The Settings page has the same field, which takes effect the next time the app starts.

**When to use it.** When the default folder is on a disk without room. Choose a local disk: the environment alone takes about 6 GB.

**Reliability.** certo

<!-- end of the generated options -->

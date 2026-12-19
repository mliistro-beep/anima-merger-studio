# User manual

[Italiano](../it/index.md) · [README](../../../README.md)

Anima Merger Studio merges, bakes, converts and checks checkpoints and LoRAs of the Anima image
model, with weights per block. This manual shows what each page is for and how to use it, step
by step. Below the steps, each page lists its options with the text of their cards in the app.

## Install and start

You need Linux (x86\_64) with Python 3.12 or newer and git:

```bash
git clone https://github.com/mliistro-beep/anima-merger-studio.git
cd anima-merger-studio
python3 launcher.py
```

The first start installs what the app needs (a Python environment with torch and sd-scripts,
about 7 GB) in the `data` folder beside the launcher; if it is stopped, the next start goes on
from where it was. Everything the app writes stays in `data`: settings, caches, generated
images, the Library and the History. `python3 launcher.py --add-to-menu` adds the app to the
menu of the applications; `python3 launcher.py --uninstall` removes the app and `data`, and
leaves your own model, LoRA, image and output folders alone.

## How the window works

- **Pages.** The sidebar groups them: *Models* (operations that write a file), *Checks*
  (they read and measure), *Archive* (your LoRAs, what you made, the jobs).
- **Simple and Advanced mode.** The app starts in simple mode, with only the options most
  people need. Tick **Advanced mode** at the bottom right for every option. Switching never
  loses what you typed.
- **The ? buttons.** Every option, warning and error has a card: what it does, its likely
  effect, when to use it, and a reliability label.
- **Check and Start.** **Check** tries the whole job without writing anything and lists what
  to fix. **Start** runs it in the [Queue](queue.md).
- **Your files are safe.** Source files are only read, never changed. An output is written
  under a temporary name ending in `.partial` and renamed only when it is complete; a cancelled
  or failed job leaves nothing half-written. Only `.safetensors` files are read.
- **Recipes.** Every file the app writes stores how it was made (sources with their hashes,
  method, weights, app version). **Load recipe...** puts those settings back into the page.

## The reliability labels

![The card of the merge method](../../images/guide.png)

- **certo**: measured or exact (for example, a weight of 0 gives model A unchanged).
- **probabile**: well founded, not measured on Anima.
- **da verificare su Anima**: a reasonable guess that nobody has checked on Anima images yet.

The labels stay in Italian in every language.

## Pages

Models:

- [Merge](merge.md): merge checkpoints with weights per block.
- [Bake LoRA](bake.md): write LoRAs into a checkpoint.
- [Merge LoRA](lora-merge.md): join several LoRAs into one.
- [Resize LoRA](lora-resize.md): lower the rank of a LoRA.
- [Extract LoRA](extract.md): a LoRA from the difference between two checkpoints.
- [Convert and remap](convert.md): precision, format, prefix; LoRAs to a larger generation.

Checks:

- [Analysis](analysis.md): look inside a file, or compare two checkpoints.
- [Compatibility](compatibility.md): do LoRAs fight each other?
- [Fix conflict](compat-fix.md): write a LoRA again without what it shares with another.
- [Preview](preview.md): images, grids, block analysis, random merges.

Archive:

- [LoRA Library](library.md): your LoRAs with their trigger words, tags and pictures.
- [History](history.md): what you made, and its settings.
- [Queue](queue.md): the jobs and their log.
- [Settings](settings.md): folders, graphics card, language, Civitai.

Also:

- [Runtime and models](runtime.md): what the previews need.
- [Problems and what to do](problems.md): the common errors in plain words.
- [Command line](command-line.md): the same operations from a terminal.

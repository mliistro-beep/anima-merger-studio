# Anima Merger Studio

[Italiano](README.it.md)

A desktop app to merge, bake, convert and check checkpoints and LoRAs of the Anima image model,
with weights per block, and a plain explanation of every option that says how far it is known
to work.

![The Analysis page: the energy of a LoRA block by block, with the report and its reliability labels](DOCS/images/analysis.png)

License: GPL-3.0-or-later. Platform: Linux (x86_64). Python 3.12 or newer.

## What you can do

| | |
| --- | --- |
| **Merge checkpoints with weights per block.** Blend, add a difference, slerp, Model Stock and more, with a weight for each of the 28, 40 or 52 blocks, typed as text or set box by box. Presets, and your own saved presets.<br><br>![Merge](DOCS/images/merge.png) | **See whether LoRAs fight each other.** A light per pair, and heat maps of where two LoRAs put their energy and where they push the same directions. A conflict can be fixed by writing the LoRA again without the part it shares with the other.<br><br>![Compatibility](DOCS/images/compatibility.png) |
| **Preview the effect.** Images and XYZ grids generated with your checkpoint and LoRAs: strength, seed, steps, sampler and more on the axes. The images keep their settings.<br><br>![Preview grid](DOCS/images/preview.png) | **Keep your LoRAs in order.** The Library scans your folders and shows trigger words, tags, training data, epochs, pictures and, if you want, the Civitai page of each file. Copies of the same file are listed once.<br><br>![LoRA Library](DOCS/images/library.png) |
| **Find what you made before.** The History lists every job with its command, files and pictures, and brings its settings back into the page. Every file the app writes keeps its recipe.<br><br>![History](DOCS/images/history.png) | **Move a LoRA to a newer generation.** Remap a LoRA from 28 blocks (Anima 2B) to 40 (2.9B) or 52 (3.8B), and change the precision, format or key prefix of a file.<br><br>![Remap](DOCS/images/remap.png) |

Also: bake one or more LoRAs into a checkpoint, merge LoRAs into one, resize a LoRA to a lower
rank, extract a LoRA from the difference between two checkpoints, compare two checkpoints. Every
operation also runs from the terminal (`anima-merger --help`).

## Honest by design

Every option, warning and error has a card that says what it does, its likely effect, when to use
it, and a reliability label:

- **certo**: measured or exact (for example, a weight of 0 gives model A unchanged);
- **probabile**: well founded, not measured on Anima;
- **da verificare su Anima**: a reasonable guess that nobody has checked on Anima images yet.

The labels stay in Italian in every language. The app never presents a guess as a fact.

<img src="DOCS/images/guide.png" alt="The card of the merge method, with a label for each method" width="560">

## Requirements

- Linux x86_64, with Python 3.12 or newer (with `venv`) and git.
- About 7 GB of free disk space for the runtime the app installs (a Python environment with torch
  and sd-scripts), plus 1.5 GB for the text encoder and the VAE of the previews.
- Your Anima checkpoints and LoRAs, as `.safetensors` files. Other formats (`.ckpt`, `.pt`,
  `.bin`) are never loaded.
- For the previews only: an NVIDIA graphics card with a driver of the 580 series or newer
  (CUDA 13; tested with 595), and about 5.3 GB of video memory, or 1.3 GB with the low-memory
  profile and 6.4 GB of RAM. Merges, bakes, conversions and analyses run on the processor.

No account is needed. Civitai lookups in the Library are off until you turn them on.

## Install and start

```bash
git clone https://github.com/mliistro-beep/anima-merger-studio.git
cd anima-merger-studio
python3 launcher.py
```

The first start installs the runtime in `data/` beside the launcher (several GB, it takes a
while); if it is stopped, the next start goes on from where it was. Later starts open the app
directly. Everything the app writes (settings, caches, generated images, Library, History) stays
in `data/`.

- `python3 launcher.py --add-to-menu`: add the app to the menu of the applications.
- `python3 launcher.py --uninstall`: remove the app and everything it wrote. Your own LoRA, model,
  image and output folders are left alone.

## First steps

1. Pick a page in the sidebar: Merge, Bake LoRA, Analysis, Compatibility, Preview, LoRA Library...
2. Press **?** beside any option to read its card. The app starts in simple mode; tick
   **Advanced mode** at the bottom for every option.
3. For the previews, open **Runtime and models...** on the Preview page: it downloads the text
   encoder and the VAE from the Anima page on Hugging Face, or uses the files you already have.
4. **Check** tries a job without writing anything; **Start** runs it. Outputs are written to a
   temporary file and renamed only when the job is complete: your source files are never changed.

The [user manual](DOCS/manual/en/index.md) shows every page step by step, with all its options.

## Known limits

- Tested on Linux only. Windows and macOS are not supported yet.
- The maps between generations (28, 40 and 52 blocks) come from the metadata of the Anima 2.9B and
  3.8B models: the mapping is exact, but which generation an old LoRA was made for is often a
  guess, and the effect on images is to verify.
- What each block does in Anima images is not known: the app shows measures, not promises.
- The list of known defects is in the [CHANGELOG](CHANGELOG.md).

## License

Anima Merger Studio is free software under the GNU General Public License, version 3 or later
([LICENSE](LICENSE)). The Anima models have their own non-commercial license and are not part of
this repository. The licenses of the libraries and data the app uses are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## For developers

Setup, tests and checks: [DOCS/CONTRIBUTING.md](DOCS/CONTRIBUTING.md). The design is in
[PLAN.md](PLAN.md) and the progress in [DOCS/milestones.md](DOCS/milestones.md) (both in Italian).

Author: Mauro Liistro.

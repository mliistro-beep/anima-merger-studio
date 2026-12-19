# Third-party notices

Anima Merger Studio is licensed under GPL-3.0-or-later (see `LICENSE`). It builds on the work of
others, which keeps its own license. The same text is shown by Information, tab Credits, and by
`anima-merger license`.

## Code that this app follows or reuses

### kohya-ss/sd-scripts

- Project: https://github.com/kohya-ss/sd-scripts
- License: Apache License 2.0
- Downloaded by the app at commit `690ea7f96c23182352ec63def76d431c6120bd2f` into its data
  folder (not part of this repository); the previews and grids load the models through it
  (`src/anima_merger/runtime_scripts/`).
- File `networks/resize_lora.py` at that commit: the formulas of the dynamic rank rules
  `sv_ratio`, `sv_cumulative` and `sv_fro`, the cap at the requested rank and rank 1 for a module
  with no update (largest singular value at or under 1e-6), re-implemented in
  `src/anima_merger/core/lora_rank_rules.py`, not copied.

### ComfyUI

- Project: https://github.com/Comfy-Org/ComfyUI
- License: GNU General Public License v3.0
- Used in: `src/anima_merger/preview/samplers.py`
- What: the ER-SDE sampler, ported from `comfy/k_diffusion/sampling.py` (`sample_er_sde`), and
  the way ComfyUI makes the noise of a seed and the first sigma, so that a seed gives the image
  ComfyUI gives.

### Anima LoRA Studio

- Project: Anima LoRA Studio, by the same author
- License: GPL-3.0-or-later
- Used in: the generation script `src/anima_merger/runtime_scripts/generate.py`, the memory
  profiles and the commands of the previews (`src/anima_merger/preview/`), the catalogue of the
  models the app downloads, the reading of the metadata of the LoRAs and of the PNG images.

### Kneedle

- Paper: V. Satopaa, J. Albrecht, D. Irwin, B. Raghavan, "Finding a 'Kneedle' in a Haystack:
  Detecting Knee Points in System Behavior", 31st International Conference on Distributed
  Computing Systems Workshops (ICDCSW), 2011.
- Used in: `src/anima_merger/core/lora_rank_rules.py` (rule `sv_knee`)
- What: the knee of a curve as the point farthest from the diagonal, applied here to the
  cumulative energy of the singular values of each module. The name `sv_knee` comes from
  ComfyUI-KJNodes, whose formula is not used.

## Models the app works on (not part of this repository)

| Model | Used for | License |
| --- | --- | --- |
| Anima (https://huggingface.co/circlestone-labs/Anima), by CircleStone Labs | the DiT models the app merges, analyses and generates with; the user provides them or the app downloads them | CircleStone Labs Non-Commercial License v1.2, and the NVIDIA Open Model License (Anima is a derivative of NVIDIA Cosmos-Predict2-2B-Text2Image; Built on NVIDIA Cosmos) |
| Qwen3 0.6B Base (https://huggingface.co/Qwen/Qwen3-0.6B-Base), by the Qwen team | text encoder of the previews (file from the Anima repository) | Apache-2.0 |
| Qwen-Image VAE (https://huggingface.co/Qwen/Qwen-Image), by the Qwen team | VAE of the previews (file from the Anima repository) | Apache-2.0 |

The Anima models and what is made from them (merges, LoRAs, extracted or converted models) may be
used only for non-commercial purposes, unless CircleStone Labs grants a license; the generated
images are not bound by that limit. Read the license before sharing a model made with this app:
https://huggingface.co/circlestone-labs/Anima/blob/main/LICENSE.md. Licenses read on the pages
of the models on 2026-12-16.

### Block maps between generations

The two files in `src/anima_merger/core/arch/manifests/` say where the blocks of one generation
of Anima go in the next one (which new block each old block becomes); the app uses them to remap
LoRAs and checkpoints. They are lists of block numbers taken from the models below, not their
weights.

| File | Taken from | License of that model |
| --- | --- | --- |
| `anima_28_to_40.json` | `expand_manifest.json` of Anima 2.9B (https://huggingface.co/Gazingstars123/Anima-2.9B), by Gazingstars123 | CircleStone Labs Non-Commercial License (the license of Anima, as its page states) |
| `anima_40_to_52.json` | the metadata of Anima 3.8B (https://huggingface.co/lylogummy/Anima-3.8B), by lylogummy | no license of its own: its page asks to follow the licenses of Anima and of Anima 2.9B |

Licenses read on the pages of the models on 2026-12-18.

## Civitai

When the user turns it on, the app asks Civitai (civitai.com, civitai.red) for the data of a
LoRA by its SHA-256 and downloads a few of its images. The data and the images belong to their
authors and to the terms of Civitai; the app keeps them only on the computer of the user and
never shares them. Anima Merger Studio is not made by Civitai nor endorsed by it.

## Python libraries

Licenses read from the metadata of the installed packages on 2026-12-16. The versions the app
installs into its environment, every package included, are listed in
`src/anima_merger/bootstrap/runtime-constraints.txt`.

Installed with the app:

| Package | License |
| --- | --- |
| PySide6, PySide6-Essentials, PySide6-Addons, shiboken6 (Qt for Python; Qt 6) | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only (used here under the LGPL-3.0) |
| torch (PyTorch) | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib (as its metadata lists them, for its parts) |
| numpy | BSD-3-Clause, with 0BSD, MIT, Zlib and CC0-1.0 for bundled parts |
| pydantic, pydantic-core, annotated-types, typing-inspection | MIT |
| typing-extensions | PSF-2.0 |

Installed by the app into its own environment, with sd-scripts and its requirements:

| Package | License |
| --- | --- |
| torchvision | BSD |
| pillow | MIT-CMU |
| accelerate, transformers, diffusers, huggingface-hub, safetensors, tensorboard | Apache-2.0 |
| ftfy, opencv-python, schedulefree, pytorch-optimizer, prodigy-plus-schedule-free, sentencepiece | Apache-2.0 |
| einops, bitsandbytes, lion-pytorch, prodigyopt, toml, imagesize, rich | MIT |
| voluptuous | BSD-3-Clause |

# Command line

The same operations from a terminal.

[User manual](index.md)

Every operation of the window also runs from a terminal, with the same checks and the same
safety: the window itself runs its jobs this way. From the folder of the app:

```bash
data/venv/bin/anima-merger --help
data/venv/bin/anima-merger merge --help
```

`python3 launcher.py COMMAND ...` works too, and installs the runtime first if it is missing.

| Command | What it does |
| --- | --- |
| `merge` | merge two or more checkpoints, with weights per block |
| `bake` | apply one or more LoRAs into a checkpoint |
| `lora-merge` | merge several LoRAs into one |
| `lora-resize` | lower the rank of a LoRA |
| `extract` | extract a LoRA from the difference between two checkpoints |
| `convert` | change the precision, the LoRA format or the prefix of a file |
| `remap` | move a LoRA to a larger generation |
| `analyze`, `compare` | look inside a file; compare two checkpoints |
| `inspect` | say what each model file is, from its header |
| `blockmap` | show where each LoRA changes the model, by block and part |
| `compat`, `compat-fix` | check LoRAs used together; fix a conflict |
| `recipe` | show the recipe stored in a file made by the app |
| `generate`, `grid`, `blocks`, `explore` | the previews |
| `setup`, `models` | install the runtime; link or download the preview models |
| `library`, `history` | the LoRA Library and the History |
| `license` | the license, the notice and the credits |
| `gui` | open the window |

`anima-merger COMMAND --help` lists the options of a command; the options are the same as the
fields of the page, and their cards are in the pages of this manual (*Command line* under each
option).

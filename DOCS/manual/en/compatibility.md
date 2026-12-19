# Compatibility

Check whether LoRA fight each other, and send a pair to Fix conflict.

[User manual](index.md)

![The Compatibility page with the heat maps of a pair](../../images/compatibility.png)

## What it is for

Two LoRAs that push the same directions in the same blocks can spoil each other when they are
used together. This page measures that from the weights alone, before you generate anything.
The second mode, **Epochs of one LoRA**, compares the epochs of one training: which ones are
worth a preview and which show signs of overcooking.

## A typical check, step by step

1. Keep **LoRAs used together** and add 2 to 8 LoRAs to **LoRA to check**, each with the
   **Strength** you would use.
2. Press **Check**. The report gives a light per pair: green (they hardly touch each other),
   yellow, red (they push the same directions).
3. **Heat maps of the pair**: choose a pair to see, block by block, which LoRA has more energy
   and where the two overlap more than chance would give.
4. Then, as you need: **Use in Merge LoRA** (merge them), **Try in the Preview** (look at
   images with both), or **Fix conflict** for a red pair.

The numbers are exact measures of the weights (certo); whether an overlap spoils the images is
not known (da verificare su Anima). A preview is the final test.

## Options

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### LoRA to check

*Command line:* `--lora`

**What it does.** A LoRA you plan to use together with the others of the list: in a merge, or loaded together in Krita or ComfyUI. The check takes 2 to 8 LoRAs; each has its own Strength, Block weights and Made for.

**Typical effect.** Every pair is measured from the weights alone, without generating an image: the cosine (do the two LoRAs push the same weights the same way?), the overlap above chance (do they use the same directions?) and the strength of their sum, over the whole model, per block, per part of a block and in the modules that read the prompt. Each measure gets a light, green, yellow or red. The numbers are certo; what a light means for the images is to verify on Anima, and the limits of the lights are a first calibration. The LoRAs are only read, and nothing is written unless you save the result. It takes a few seconds per pair (probabile).

**When to use it.** Before you merge LoRAs or load them together: a red light says where and why they may collide, and the suggestions say what to try.

**Reliability.** da verificare su Anima

### Strength

*Command line:* `--strength`

**What it does.** How strongly the LoRA of the row will be used (default 1).

**Typical effect.** The check measures the LoRAs as a merge with these strengths would combine them, so a lower strength makes the sum smaller. A negative strength subtracts the LoRA and turns a cosine of +1 into -1. A number is written with a point (0.8).

**When to use it.** Give the strengths you plan to use: in a merge, or as the strengths of the LoRAs in Krita or ComfyUI.

**Reliability.** certo

### Block weights of the LoRA

*Command line:* `--weights`

**What it does.** How strongly each block of the transformer takes the LoRA of the row. The button Weights... opens the editor (Advanced mode).

**Typical effect.** The check measures the LoRAs with these weights applied, as a merge would. The weights of every LoRA are written for the generation the LoRAs are measured on (28, 40 or 52 blocks): the largest generation among them. A text that fits only the generation of its own LoRA is refused, and the message says which LoRA decided the generation. The button waits until every LoRA of the list has been read.

**When to use it.** Give the block weights you plan to use. What each block does on Anima is not verified.

**Reliability.** da verificare su Anima

### Generation of the LoRA

*Command line:* `--source-blocks`

**What it does.** Which generation of Anima (28, 40 or 52 blocks) the LoRA of the row was made for (Advanced mode, field Made for).

**Typical effect.** If you leave Automatic, the stamp left by the remap of this app is used; if there is none, the smallest generation that holds the blocks of the file, which is a guess and the report says so (probabile). The LoRAs are measured on the largest generation among them; a LoRA made for fewer blocks is moved there in memory with the mapping of the Convert and remap page: the mapping is certain, but how well such a LoRA works on the larger model is to verify on Anima.

**When to use it.** Choose it if you know which generation a LoRA was made for, especially if it only touches the first blocks.

**Reliability.** da verificare su Anima

### Base checkpoint

*Command line:* `--base`

**What it does.** Optional: the Anima checkpoint the LoRAs will be used on, of the same generation as the LoRAs.

**Typical effect.** With it the report also says how large the sum of the updates is against the weights it changes, for example 'the sum changes the weights it touches by 1.0%'. Only the tensors that some LoRA touches count, not the whole checkpoint, so the number is larger than the change of the whole model; it has no light yet. It reads those tensors of the checkpoint: about 20 seconds on a fast disk with the file in cache, longer on a slow disk (probabile). A checkpoint of another generation, or without the shapes the LoRAs change, is refused.

**When to use it.** Give it when you want to know how much the LoRAs together change the model; leave it empty for a quicker check.

**Reliability.** probabile

### Epochs of one LoRA

*Command line:* `--epochs`

**What it does.** The epochs of one training to compare: in the page the mode Epochs of one LoRA, one folder (up to 200 files) or 2 to 30 files; the same on the command line.

**Typical effect.** It answers, from the weights alone, how the LoRA changes from epoch to epoch, which epochs are worth a preview and whether the last ones show a sign of being overcooked. A sign or a candidate is a result, not an error. The numbers are certo; what they mean for the images is to verify on Anima.

**When to use it.** After a training, to choose the epochs to try with a test image instead of trying them all. Give the folder the training saved its epochs in, or pick some of them.

**Reliability.** da verificare su Anima

### Heat maps of the pair

*Command line:* `--heatmap`

**What it does.** Two maps of the pair chosen in the list (the worst pair first): the energy of each LoRA per block, and the overlap above chance per block.

**Typical effect.** The first map compares where the two LoRAs put their energy: each block is the share of the first LoRA minus the share of the second, in percentage points of each one's own energy, so a positive block is where the first is stronger. The second map is the overlap above chance, from 0 to 1, only in the blocks where both LoRAs have a real share of their energy: the others are not judged by the report either and show no data. Hover a cell to read its value. The numbers are certo; whether a high overlap spoils the images, and what each block does on Anima, is to verify on Anima.

**When to use it.** Look at the blocks where the overlap is high: that is where the two LoRAs most likely compete, and where the block weights of a suggestion keep one of them out.

**Details.** In the terminal the table of the worst pair has a bar per block: + where the two LoRAs push the same way, - where they push opposite ways. In its light column G, Y and R are green, yellow and red, and . marks a block where a LoRA has a small share of its energy, which is not judged.

**Reliability.** da verificare su Anima

### Save JSON

*Command line:* `--json`

**What it does.** Saves the whole report as a JSON file, for a program or for a later comparison: the check of the LoRAs, or the comparison of the epochs (a document of its own kind, compat\_epochs).

**Typical effect.** The file is written from the result already computed: nothing is read again. It must be a new file ending in .json, in a folder that exists; nothing is ever overwritten. The document has a schema\_version (now 1), no date and no folder names, only file names, so it can be shared. A number that is not defined is null.

**When to use it.** Use it to keep the measures of a combination, or to compare them with your own scripts.

**Reliability.** certo

### Save CSV

*Command line:* `--csv`

**What it does.** Saves the measures as a table: for the LoRAs one row per pair and scope (total, block, component, prompt, text encoder), with the numbers and the lights; for the epochs one row per epoch and scope (total, block, component).

**Typical effect.** The table is written from the result already computed. It must be a new file ending in .csv, in a folder that exists; nothing is ever overwritten.

**When to use it.** Use it to sort or chart the measures in a spreadsheet.

**Reliability.** certo

<!-- end of the generated options -->

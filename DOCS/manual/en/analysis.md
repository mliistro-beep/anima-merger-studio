# Analysis

Look inside a checkpoint or a LoRA, or compare two checkpoints.

[User manual](index.md)

![The Analysis page with the energy of a LoRA block by block](../../images/analysis.png)

## What it is for

- **One file**: what a checkpoint or LoRA is (generation, precision, rank, metadata, trigger
  words and tags of the training), whether its values are sound, and where its weight lies,
  block by block.
- **Compare two checkpoints**: how far apart two models are, block by block. It shows, for
  example, which blocks a fine-tune changed most.

## A typical analysis, step by step

1. Choose **One file** and pick the file in **File to analyze**.
2. Press **Analyze**. The report appears in the page with a heat map per block; nothing is
   written.
3. **Save JSON...** or **Save CSV...** keeps the numbers for a spreadsheet or a script.

The heat map shows measures of the weights. What a block does in the images is not known, so
read it as "where the file changes the model", not as "what it changes". The **Analyze**
button of the [LoRA Library](library.md) opens the chosen LoRA here.

## Options

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### One file

#### File to analyze

*Command line:* `argument FILE`

**What it does.** The checkpoint or the LoRA to look inside.

**Typical effect.** The file is only read. The page finds from its header whether it is a checkpoint or a LoRA; anything else (a text encoder, a VAE, a model of another family) is refused with what it is. For a checkpoint: size, parameters, the generation (28, 40 or 52 blocks), the key prefix, the storage types, the metadata, an integrity check (NaN, infinite values, tensors all zeros) and the norm of the weights of each block. For a LoRA: format, generation, rank, alpha and scale of the modules, the norm and the share of the energy of each block, the effective rank, the training settings, the tags and the trigger candidates the file declares. The rank, the norms and the shares are measured on the weights (certo); what the training tool wrote in the metadata is shown as it is (probabile: a tool can write anything). Every tensor is read once, one at a time, so memory stays low; a 4 GB checkpoint takes about half a minute, a LoRA a few seconds.

**When to use it.** Use it to see what a file really is before you merge it, bake it or share it, and whether it is damaged. A norm alone is not good or bad: compare blocks of the same file, or the same block of related files (da verificare su Anima).

**Details.** For a LoRA the effective rank is how many ranks hold 90% and 95% of the update (certo; how far you can lower it without harm to the images is da verificare su Anima). Read it per group: in the Turbo LoRA the blocks have a median of 19, the adaLN 1 to 2. Modules with no update are listed. The trigger candidates are tags found in almost every caption, 'probable trigger' when they also appear in the output name, the file or the folder: a tag that is always there can be only a common description, such as photo. Of a LoHa or LoKr only the header is read. The text encoder part is counted apart.

**Reliability.** da verificare su Anima

#### Header only

*Command line:* `--header-only`

**What it does.** Reads only the header of the file, not the weights (Advanced mode).

**Typical effect.** It is instant, but there is no integrity check, no norm, no share of the energy and no effective rank, and so no heat map: the report says that the weights were not read. The structure, the metadata and, for a LoRA, the ranks are still there, because they come from the header.

**When to use it.** Use it for a quick look at a large file, or at many files one after the other.

**Reliability.** certo

#### Made for

*Command line:* `--source-blocks`

**What it does.** Which generation of Anima (28, 40 or 52 blocks) the LoRA was made for, if you know it (Advanced mode, LoRAs only).

**Typical effect.** Automatic uses the stamp of an earlier remap of this app, if the file has one, else the smallest generation that holds the blocks of the file. That is a guess: a LoRA made for a larger model that touches only low blocks looks the same (da verificare su Anima). The report says how the generation was decided. A generation below what the file holds is switched off in the list, with the reason. For a checkpoint the field must stay on Automatic: a checkpoint has no generation to choose.

**When to use it.** Choose it when you know which model the LoRA was trained on and it only touches the first blocks.

**Reliability.** da verificare su Anima

#### Heat map

*Command line:* `--heatmap`

**What it does.** The result drawn per block, under the report: blocks as columns, parts as rows, a colour per level.

**Typical effect.** For a checkpoint, the norm of the weights of each block; for a LoRA, the share of the energy of the update in each block, whole and per component (self\_attn, cross\_attn, mlp, adaln). Point at a cell to read its exact value. The scale is open, from 0 to the largest value, so the colours compare the blocks of this file only. The numbers are measured on the weights (certo); what they say about the images is not known: the map says where, not what it changes (da verificare su Anima). With Header only there is no map, and a line says why.

**When to use it.** Use it to see at a glance which blocks a LoRA touches most, then compare with images.

**Details.** The colours are chosen to be read also by who does not tell red from green. ·· is a block without data, not zero; in a map of one measure, lighter or taller is larger. In the terminal, without colours, with NO\_COLOR set or when the output goes to a file, the map uses the characters ▁ to █; long names are cut with an ellipsis, and the map wraps to the width in COLUMNS. compare and compat draw the same kind of map. The comparison of epochs on the Compatibility page draws a map of its own, one row per epoch; in the terminal it has none.

**Reliability.** da verificare su Anima

#### Save JSON

*Command line:* `--json`

**What it does.** Saves the result shown as a JSON file, for a program or for a later comparison.

**Typical effect.** The file is written from the result already computed: nothing is read again. It must be a new file ending in .json, in a folder that exists; nothing is ever overwritten. The document has a schema\_version (now 1), no date and no folder names, so the same files always give the same JSON. A number that cannot be defined is null.

**When to use it.** Use it to keep the numbers of a file, or to compare files with your own scripts.

**Reliability.** certo

#### Save CSV

*Command line:* `--csv`

**What it does.** Saves the result shown as a CSV table, for a spreadsheet.

**Typical effect.** The file is written from the result already computed: nothing is read again. It must be a new file ending in .csv, in a folder that exists; nothing is ever overwritten. For a LoRA there is one row per module (module, group, block, component, rank, alpha, scale, norm, energy, effective\_rank\_90, effective\_rank\_95); for a checkpoint or a comparison, one row per thing measured. Numbers have 6 significant digits; a number that is not known is an empty cell. A text that a spreadsheet could read as a formula gets a leading quote.

**When to use it.** Use it to sort the modules or the blocks of a file in a spreadsheet.

**Reliability.** certo

### Compare two checkpoints

#### Checkpoint A

*Command line:* `argument A`

**What it does.** The first of the two checkpoints to compare.

**Typical effect.** The file is only read. The larger model is taken as A, as in a merge, and the distance is measured against it: if you give the smaller one here, the two are swapped and the report says so. Models of 28, 40 and 52 blocks can be compared: the blocks meet by the same map a merge uses, and the blocks that only A has are listed as not compared, never hidden. A LoRA is refused: two LoRAs are compared on the Compatibility page.

**When to use it.** Choose the model you start from, for example the base model.

**Reliability.** certo

#### Checkpoint B

*Command line:* `argument B`

**What it does.** The second of the two checkpoints to compare.

**Typical effect.** The file is only read, one pair of tensors at a time, so memory stays low; two 4 GB checkpoints take about 45 seconds. For each block the report gives the delta norm (the length of the difference A - B), the relative distance (the delta norm over the norm of A, in percent: 0% is the same weights) and the cosine (from 1, the same direction, to -1). Two fine-tunes of the same base are usually very close to 1 (probabile, measured on a few pairs), so look at how far it is from 1. Identical tensors are those with the same type and the same stored bits: identical does not mean untrained, only that the two files hold the same numbers there. The blocks and the parts outside them (x\_embedder, t\_embedder, llm\_adapter, final\_layer) have separate totals, because one tensor of the llm\_adapter is far larger than any block tensor. A tensor with NaN or infinite values stops the comparison: analyze that file first.

**When to use it.** Use it to see where two models differ, then choose the block weights of a merge. A small distance does not prove that the images will look alike: test the merge (da verificare su Anima).

**Reliability.** da verificare su Anima

#### Heat map

*Command line:* `--heatmap`

**What it does.** The comparison drawn per block, under the report: how far apart A and B are, whole and per component.

**Typical effect.** Each cell is the relative distance of a block or of a component, in percent of the norm of A. Point at a cell to read its exact value. The scale is open, from 0 to the largest distance. The numbers are measured on the weights (certo); a large distance says where the two models differ, not what changes in the images (da verificare su Anima).

**When to use it.** Use it to see at a glance which blocks changed most between two models.

**Reliability.** da verificare su Anima

#### Save JSON

*Command line:* `--json`

**What it does.** Saves the comparison shown as a JSON file.

**Typical effect.** The file is written from the result already computed: nothing is read again. It must be a new file ending in .json, in a folder that exists; nothing is ever overwritten. The document has a schema\_version (now 1), no date and no folder names. A number that cannot be defined (a cosine when one side is all zeros) is null.

**When to use it.** Use it to keep the distances of a pair, or to read them with your own scripts.

**Reliability.** certo

#### Save CSV

*Command line:* `--csv`

**What it does.** Saves the comparison shown as a CSV table, for a spreadsheet.

**Typical effect.** The file is written from the result already computed: nothing is read again. It must be a new file ending in .csv, in a folder that exists; nothing is ever overwritten. It is a long table, one row per thing measured; a number that cannot be defined is an empty cell, and a text that a spreadsheet could read as a formula gets a leading quote.

**When to use it.** Use it to sort the blocks by distance in a spreadsheet.

**Reliability.** certo

<!-- end of the generated options -->

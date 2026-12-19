# Merge

Merge two or more checkpoints into one, with weights per block.

[User manual](index.md)

![The Merge page with two checkpoints and weights per block](../../images/merge.png)

## What it is for

Use it to blend two models (a base and a style model, for example), to add what a fine-tune
learned over its base to another model, or to let some blocks come from one model and other
blocks from the other. The sources are only read: the result is a new file.

## A typical merge, step by step

1. **Model A** and **Model B**: press **Browse...** (or **Recent**) and choose the two
   checkpoints. The line under each path says what the file is, for example
   *Checkpoint, Anima 2B, 28 blocks, BF16*. If the models have different numbers of blocks,
   put the largest one first, as A.
2. **Method**: keep *Blend (weighted\_sum)*. A weight of 0 gives A unchanged, 1 gives B.
3. **Weights**: choose *By block: boxes and text*. Type the weights as text, for example
   `global=0.3, blocks.8-19=0.7` (30% of B everywhere, 70% in blocks 8 to 19), or set the boxes
   one by one, or pick a **Preset** and press **Apply preset**. **Save as preset...** keeps your
   weights for next time.
4. **Output file**: choose where to save the new `.safetensors` file.
5. Press **Check**: it tries the whole job without writing anything and lists what to fix.
   Then press **Start**. The job runs in the [Queue](queue.md); the file is written under a
   temporary `.partial` name and gets its real name only when it is complete.

**Try in the Preview** opens the [Preview](preview.md) page with this merge as a temporary
merge: images are made from it in memory, before you write a large file. **Load recipe...** reads the settings
back from a file this app made, so you can change one value and merge again.

The other methods (add difference, slerp, the automatic cosine and Model Stock methods) and
every option are explained below and on the **?** cards of the page.

## Options

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### Models

*Command line:* `argument MODEL`

**What it does.** The checkpoints to combine, in the order of their roles: A first, then B, then C or the others, as the method says.

**Typical effect.** The order you give is the order of the roles. A also decides the layout and, by default, the type the result is stored in.

**When to use it.** Put the largest model (the one with the most blocks) first, as A. The number of models depends on the method: 2 for weighted\_sum, slerp, cosine\_a and cosine\_b; 3 for add\_difference; at least 3 for model\_stock. A wrong number for the method stops the command with exit code 2.

**Reliability.** certo

### Method

*Command line:* `--method`

**What it does.** The way the models are combined.

**Typical effect.** It changes the formula that turns the values of the models into the values of the result. Nobody has measured how merges of Anima look in images: the label of each method says how far it is known.

**When to use it.** The default is weighted\_sum, the plain and predictable way to mix two models. For weighted\_sum, add\_difference and slerp the weights are required; for the automatic methods (cosine and Model Stock) the default is global=1, the full automatic result.

**Reliability.** da verificare su Anima

**Values:**

- **weighted\_sum** (certo): Each value is A x (1 - w) + B x w; at w = 0 you get A exactly and at w = 1 you get B exactly. It is the plain, predictable way to mix two models.
- **add\_difference** (probabile): A + (B - C) x w: it takes what B learned on top of its base C and adds it to A (for example C = base, B = a fine-tune, A = another model). At w = 0 you get A. It needs three models of the same family and its effect on Anima images is unverified.
- **slerp** (da verificare su Anima): Moves from A to B along an arc instead of a straight line. On two close models it gives nearly the same as the weighted sum (measured on base v1.0 and aesthetic v1.1: a difference of about 0.001%). The effect on images is unverified. If a tensor is zero, or A and B are almost the same or exactly opposite, the weighted sum is used for that tensor.
- **model\_stock** (da verificare su Anima): Averages two or more fine-tunes and moves the reference model (the anchor) only as far as they agree with each other: if they point in different directions the anchor is kept. It needs the anchor and at least two other models, that is at least 3 models in all. At w = 0 you get the anchor. Described in a paper (arXiv 2403.19522) that tested other models: the effect on Anima images is unverified.
- **cosine\_a** (da verificare su Anima): Compares every tensor of A and B in a first pass. The tensors that are alike stay as in A, the most different ones are taken from B. At w = 0 you get A. The claim that this gives better results is unverified on Anima.
- **cosine\_b** (da verificare su Anima): Like cosine\_a with the roles turned round: the tensors that are alike are taken from B, the most different ones stay as in A. At w = 0 you get A. The claim that this gives better results is unverified on Anima.

### Weights (text)

*Command line:* `--weights`

**What it does.** The weights of the merge, written as text: how much each block takes from the second model.

**Typical effect.** The named form lists only what you want to change, for example global=0.5, blocks.0-13=0.2, blocks.14-27=0.8 (for a 28-block model). global is the weight of everything; blocks.A-B is a range of blocks (both ends included); blocks.12 is one block and wins over its range. The groups (x\_embedder, t\_embedder, llm\_adapter, final\_layer) follow global unless you set them. The components (self\_attn, cross\_attn, adaln, mlp) multiply the weight of their tensors: block 5 at 0.6 with mlp=0.5 gives 0.3 for the mlp of block 5. The key of one tensor, without the file prefix, sets that tensor alone. Negative numbers are accepted.

**When to use it.** It is required for weighted\_sum, add\_difference and slerp, because a silent default would be a guess. With weighted\_sum a weight of 0 gives A unchanged and 1 gives B. Before working, the command prints the weights back in the named form: read that line, it catches a misread value. What each block does in Anima images is not verified.

**Details.** Instead of the named form you can give a plain list: one number per block or group, in the order of the sliders (for example 0.5,0.5,0.3,...). Numbers use a point as the decimal separator (0.5, not 0,5).\
Choose one way in How the weights are given: by block, a preset or random. The limit of -10 to 10 holds also for the product of a block and a component. A list that looks like decimals written with a comma, such as 0,1,0,1, is refused: write 0.0,1.0. The presets set llm\_adapter apart from the cross-attention.

**Reliability.** da verificare su Anima

### Weights preset

*Command line:* `--preset`

**What it does.** A ready-made shape of weights that depends only on the position of the blocks.

**Typical effect.** It gives each block a weight from a curve over their position, from the first to the last, the same for 28, 40 and 52 blocks. Lower value and Upper value set the value at the bottom and at the top of the shape (default 0 and 1). The presets use only the position: what each block does on Anima is not verified, so no preset claims a meaning.

**When to use it.** Use it to quickly try a distribution of weights without writing it by hand. Choose one way in How the weights are given: by block, a preset or random.

**Reliability.** da verificare su Anima

**Values:**

- **flat** (da verificare su Anima): The same value everywhere: the Upper value; the Lower value is not used.
- **initial\_blocks** (da verificare su Anima): High on the first third of the blocks, low on the rest.
- **central\_blocks** (da verificare su Anima): High on the middle third of the blocks, low on the rest.
- **final\_blocks** (da verificare su Anima): High on the last third of the blocks, low on the rest.
- **ramp\_up** (da verificare su Anima): Rises in a straight line from low at the first block to high at the last.
- **ramp\_down** (da verificare su Anima): Falls in a straight line from high at the first block to low at the last.

### Seed of random weights

*Command line:* `--random-seed`

**What it does.** Random but repeatable weights, made from a whole number.

**Typical effect.** The same seed, the same bounds (Lower value and Upper value, default 0 and 1) and the same model layout always give the same weights, and the seed is saved in the recipe. The seed is a whole number from 0 to 9223372036854775807.

**When to use it.** It is an exploration tool, not a recipe for a good model: use it to try many combinations and to be able to redo the one you liked. Choose one way in How the weights are given: by block, a preset or random.

**Reliability.** certo

### Lower value

*Command line:* `--low`

**What it does.** The lowest value of the weights with a preset or random weights.

**Typical effect.** It sets the weight at the bottom of the preset shape or the minimum of the random weights. The default is 0.

**When to use it.** It counts only with a preset or random weights. It is not used with the flat preset, whose value everywhere is the Upper value.

**Details.** A lower value above the upper one is refused.

**Reliability.** certo

### Upper value

*Command line:* `--high`

**What it does.** The highest value of the weights with a preset or random weights.

**Typical effect.** It sets the weight at the top of the preset shape or the maximum of the random weights. The default is 1. With the flat preset it is the value of every block.

**When to use it.** It counts only with a preset or random weights.

**Reliability.** certo

### Output precision

*Command line:* `--precision`

**What it does.** The type of numbers the result is stored in.

**Typical effect.** Changes the type every tensor of the result is stored in: a smaller type makes the file smaller but can lose detail (see each choice). A few tensors (buffers, the Semantic Connector) are copied from A with their own type, and a warning says so.

**When to use it.** Leave keep unless you have a reason. Choose a smaller type only to reduce the file.

**Reliability.** da verificare su Anima

**Values:**

- **keep** (certo): Default: every tensor keeps the type it has in A.
- **fp32** (certo): Converts the result to fp32.
- **bf16** (certo): Converts the result to bf16.
- **fp16** (certo): Converts the result to fp16; it refuses a value it cannot hold, naming the tensor.
- **fp8** (da verificare su Anima): (F8\_E4M3) Makes the file much smaller but loses detail: on a real checkpoint 10% of the values became zero and the relative error was 2.7%; a value above 448 in magnitude is refused. The effect on images is unverified.

### Keep the prefix of A

*Command line:* `--keep-prefix`

**What it does.** Keeps the prefix of the tensor names of A instead of writing net.

**Typical effect.** Without this option the result uses the prefix net. (the one of the base v1.0 files). With it, the prefix of A is kept, for example model.diffusion\_model., the one of the aesthetic v1.1 files. Both prefixes loaded in the tools that were checked.

**When to use it.** Use it if the program you will use the file with expects the prefix of A. Otherwise leave the default.

**Reliability.** probabile

### New blocks

*Command line:* `--new-blocks`

**What it does.** What the blocks that only A has receive, when A has more blocks than another model.

**Typical effect.** Decides whether the blocks that only A has stay as they are or are blended with a block of the other model.

**When to use it.** It only matters when A has more blocks than another model (for example A with 40 blocks and B with 28). Leave keep\_a if you do not know why to change it.

**Reliability.** da verificare su Anima

**Values:**

- **keep\_a** (certo): Default: leaves those blocks as they are in A, nothing is mixed in.
- **from\_source** (da verificare su Anima): Blends them with the block they were copied from in the other model.

### No file hashes

*Command line:* `--no-hash`

**What it does.** Does not compute the SHA-256 hash of the source files.

**Typical effect.** The merge is faster: normally the hash of each source is computed for the recipe, which reads every source file once more and is slow on large files. With this option the recipe records no hash.

**When to use it.** Use it only if you do not need to prove later which exact files were used: without hashes you no longer can.

**Reliability.** certo

### Output file

*Command line:* `--out`

**What it does.** The new file the result of the merge is written to.

**Typical effect.** The file must not exist: nothing is ever overwritten, and your source files are only read. The name must end in .safetensors and the folder must exist. The program first writes a file ending in .partial beside the destination and renames it only when everything is written, so a file with the final name is always complete.

**When to use it.** Always choose a new name. A .partial file left on disk is the leftover of a run that was killed (for example a power cut): it only takes space, and it is safe to delete when no other run is writing to that folder. While the field is empty, Browse... opens in the folder of model A (with no such file yet, where the system window was last).

**Details.** The metadata of A are not copied: the result is a new model, with its own recipe. The SHA-256 of the sources added about 20 seconds for two models of 4 GB where it was measured; a slower disk takes longer.

**Reliability.** certo

### Checks only

*Command line:* `--check`

**What it does.** Runs all the safety checks and stops, without creating anything.

**Typical effect.** It shows what was understood and what was found. The Output file is still required, so that destination problems are reported too: a file that already exists, a name that does not end in .safetensors, a destination that is one of the sources, a folder that cannot be written (an early check: the real write has the last word) or .partial leftovers beside it. The check writes nothing.

**When to use it.** Use it before a long merge, to find the problems right away.

**Details.** On the page the result shows the estimate and the free space on the disk. While the list above the buttons names a problem, Check and Start stay off, and the line next to them says how many things there are to fix (or the other reason: a file or a recipe being read, the form being checked).

**Reliability.** certo

<!-- end of the generated options -->

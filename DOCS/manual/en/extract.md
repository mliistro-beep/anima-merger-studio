# Extract LoRA

Make a LoRA from the difference between two checkpoints.

[User manual](index.md)

## What it is for

When a fine-tuned checkpoint was made from a base you also have, the difference between the
two can be stored as a LoRA: a small file that brings the fine-tune to the base, with a strength
you can change.

## A typical extraction, step by step

1. **Base checkpoint**: the model the fine-tune started from.
2. **Tuned checkpoint**: the fine-tuned model. Both must be of the same generation.
3. **Rank**: a higher rank keeps more of the difference and makes a larger file.
4. **Output file**, then **Check** and **Start**.

A LoRA extracted from two checkpoints that were not base and fine-tune of each other is valid,
but its effect is hard to predict. The table file (Advanced mode) says how much of the
difference each module kept.

## Options

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### Base checkpoint

*Command line:* `--base`

**What it does.** The model you start from: the LoRA is what must be added to it to get the tuned checkpoint.

**Typical effect.** The file is only read, never changed. It must be a .safetensors checkpoint of Anima; a LoRA or another kind of file is refused, and the line under the field says why. The page reads the header when you choose it, so you see how many blocks it has. Base and tuned must be of the same generation (the same number of blocks) and must be two different files; a different key prefix is fine.

**When to use it.** Choose the model the training or the merge started from, for example the base model of Anima. The order matters: see the line under the tuned checkpoint.

**Reliability.** certo

### Tuned checkpoint

*Command line:* `--tuned`

**What it does.** The model trained or merged from the base: the LoRA brings the base towards it.

**Typical effect.** The file is only read, never changed. It must be a .safetensors checkpoint of the same generation as the base, with the same shapes. For every module the extraction takes the difference tuned minus base and keeps an approximation of it that the rank can hold. A small module gets the best one possible (no other matrix of that rank is closer); a large one gets a fast randomized one, which can keep a little less: on pure noise, the hardest case, about 90% of what the best would keep. The numbers reported are those of the file written. A module that is exactly the same in both files has nothing to extract: it is left out of the LoRA and counted.

**When to use it.** Choose the model whose change you want as a LoRA, for example a fine-tune or a checkpoint you baked a LoRA into.

**Reliability.** certo

### Rank

*Command line:* `--rank`

**What it does.** The rank of the extracted LoRA: the same for every module with the fixed method, the most a module may get with the other methods.

**Typical effect.** A whole number from 1 to 4096; if you leave it empty, 32. A module never goes above its own size. A higher rank keeps more of the difference and gives a larger file. With sv\_ratio or sv\_fro the rank is only the most a module may get: left at 32, the rule cannot go above 32, so raise it (for example 128). Check reads the headers only, so it tells you the size at most but not how much of the difference is kept: the energy kept is in the result of Start.

**When to use it.** Start with the default and look at the energy kept in the result. For a model made by baking a LoRA into the base, the rank of that LoRA is enough. For a full fine-tune see the limit card on the line under the rank.

**Details.** At full rank, an extraction followed by a bake gives back the tuned model. A LoRA baked into a bf16 checkpoint comes back within the bf16 rounding of the bake, which weighs more in the modules where the LoRA changes the weight little (probabile, measured on one pair). With the fixed method the recipe does not record the energy kept: it is in the result.

**Reliability.** probabile

### Rank method

*Command line:* `--rank-method`

**What it does.** How the rank of each module is chosen (Advanced mode).

**Typical effect.** fixed (the default) gives every module the Rank. sv\_ratio and sv\_fro look at the singular values of each module, how much of its difference each direction holds, and give each module the rank it needs, with the Rank as the most it may get. sv\_cumulative and sv\_knee are in the list but switched off: they need every singular value of a module, and an extraction at a low rank never has them. To use them, extract at a high rank (for example 128) and then use the Resize LoRA page with that rule, which computes it exactly (certo). How well each method works on Anima is to verify; the ranks they give follow from the weights.

**When to use it.** Leave fixed unless you want each module to get only what it needs. With sv\_ratio or sv\_fro, raise the Rank, or they cannot go above 32.

**Reliability.** da verificare su Anima

**Values:**

- **fixed** (certo): The same rank for every module (the Rank, 32 if empty), and no number.
- **sv\_ratio** (probabile): Keeps the singular values larger than the first one divided by the number (above 1).
- **sv\_fro** (probabile): Keeps the fewest values whose squares reach the number squared of the sum of all the squares (above 0, up to 1), as in kohya: 0.95 keeps 90.25% of the energy.

### Number of the method

*Command line:* `--rank-param`

**What it does.** The number the chosen rank method needs (Advanced mode).

**Typical effect.** sv\_ratio needs a number above 1, sv\_fro above 0 and at most 1 (certo). With the fixed method there is no number: the field is switched off, and what you wrote stays there but is not sent. A number outside its range is refused and the message says the range. A number is written with a point (0.95).

**When to use it.** For sv\_fro, try values between 0.9 and 0.95 (probabile, from the guides written for kohya).

**Reliability.** probabile

### Groups

*Command line:* `--include`

**What it does.** More groups of modules to extract besides attention and MLP, which are always included (Advanced mode).

**Typical effect.** adaLN adds the modulation modules of every block; llm\_adapter adds the modules of the adapter between the text encoder and the transformer. Each one makes the file larger. Whether Krita and the other programs apply those parts of a LoRA for Anima is to verify on Anima: a program that ignores them gives the same images as without them.

**When to use it.** Leave them off unless the tuned model changed those parts and your program uses them.

**Reliability.** da verificare su Anima

### Format

*Command line:* `--format`

**What it does.** The format of the extracted LoRA file (Advanced mode).

**Typical effect.** kohya (the default) is the format most trainers write, with the alpha; peft is the other one. Both carry the same update (certo).

**When to use it.** Leave kohya unless the program you will use wants PEFT.

**Reliability.** certo

### Precision

*Command line:* `--precision`

**What it does.** The type of numbers the extracted LoRA is stored in (Advanced mode).

**Typical effect.** keep (the default) uses the widest type the tuned checkpoint stores its weights in; fp32, bf16 and fp16 convert it. There is no fp8: the values of a LoRA are too small for it (certo). The math is done in float32: rounding to bf16 or fp16 adds its own loss, and what it does to the images is to verify on Anima.

**When to use it.** Leave keep unless you want a smaller file.

**Reliability.** da verificare su Anima

**Values:**

- **keep** (certo): Default: the widest type of the weights of the tuned checkpoint.
- **fp32** (certo): Converts the result to fp32.
- **bf16** (da verificare su Anima): Converts the result to bf16; the rounding can change small values, and its effect on images is unverified.
- **fp16** (da verificare su Anima): Converts the result to fp16; the rounding can change small values, and its effect on images is unverified.

### Do not compute the hash of the checkpoints

*Command line:* `--no-hash`

**What it does.** Does not compute the SHA-256 hash of the two checkpoints (Advanced mode).

**Typical effect.** The run is faster: normally the hash of both checkpoints is computed for the recipe, which reads them once more, a full extra read of two large files. With this option the recipe records no hash, and loading the recipe later cannot prove that the files found are the same.

**When to use it.** Use it only if you do not need to prove later which exact files were used.

**Reliability.** certo

### Table file (CSV)

*Command line:* `--csv`

**What it does.** A table with one row per module of the LoRA: its group, its block, its rank, the energy kept and how much it changed (Advanced mode, optional).

**Typical effect.** The columns are module, group (attn\_mlp, adaln, llm\_adapter), block (empty for a module outside the blocks), rank, energy\_kept (from 0 to 1) and relative\_change (the size of the difference over the size of the base weight). It must be a new file ending in .csv, in a folder that exists, and not the output file: the form checks it, and the command checks it again before any work, and never overwrites a file. Start writes the table after the LoRA; Check never writes it, because the table needs the weights. If the table cannot be written then, the LoRA stays, complete and usable, and the message says so.

**When to use it.** Use it to see, in a spreadsheet, which blocks changed most and which modules lose the most.

**Details.** To get the table after it could not be written, extract again with a new name.

**Reliability.** certo

### Output file

*Command line:* `--out`

**What it does.** The new LoRA the extraction is written to.

**Typical effect.** The file must not exist: nothing is ever overwritten, and the two checkpoints are only read. The name must end in .safetensors, the folder must exist and the name cannot be the one of a checkpoint. The program first writes a file ending in .partial beside the destination and renames it only when everything is written, so a file with the final name is always complete. Before writing, it compares the largest size the result can have with the free space of the folder and stops if it does not fit.

**When to use it.** Always choose a new name. A .partial file left on disk is the leftover of a run that was killed (for example a power cut): it only takes space, and it is safe to delete when no other run is writing to that folder.

**Reliability.** certo

### Check

*Command line:* `--check`

**What it does.** Reads the headers of the two checkpoints, prints what the extraction would do and stops: no LoRA is created (the Check button).

**Typical effect.** It is quick, because no weight is read. It shows what was understood, the errors and warnings found, with the reliability label of each warning, the modules that would be extracted, the ranks, the size of the file at most and the disk space needed against the free one. It cannot tell the energy kept, the identical modules or the change of each block: those need the weights, and the result of Start shows them. A real run needs no check first. It writes nothing, not even the table file. The space estimate does not count the overhead of the file system: leave some margin.

**When to use it.** Use it to see that the two checkpoints fit together and that the disk has room before you start the extraction, which reads both files whole and takes a few minutes.

**Reliability.** certo

<!-- end of the generated options -->

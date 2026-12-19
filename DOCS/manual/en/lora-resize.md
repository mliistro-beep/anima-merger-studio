# Resize LoRA

Lower the rank of a LoRA to get a smaller file.

[User manual](index.md)

![The Resize LoRA page](../../images/resize.png)

## What it is for

A LoRA trained at a high rank is often larger than it needs to be. Resizing writes it again
at a lower rank: a smaller file that keeps most of the effect. The table of the result says,
module by module, how much of the LoRA was kept.

## A typical resize, step by step

1. **LoRA to resize**: choose the file. The line under it shows its rank.
2. **Rank**: the new rank, for example 16 or 32. In Advanced mode a **Rank method** can choose
   the rank module by module instead, from how much of each module it keeps.
3. **Output file**, then **Check** and **Start**.

Compare the result with the original in the [Preview](preview.md) page (a grid with the two
LoRAs) before you delete anything.

## Options

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### LoRA to resize

*Command line:* `argument LORA`

**What it does.** The LoRA whose rank you want to lower.

**Typical effect.** The file is only read, never changed: the result is a new file. It must be a .safetensors LoRA made for Anima, in the kohya or PEFT format; a checkpoint or another kind of file is refused, and the line under the field says why. The page reads the header of the file when you choose it, so you see its format, its rank and at least how many blocks it holds. A LoRA that has only a text encoder part (no module of the transformer) is accepted too, as the command takes it: it counts as the base generation.

**When to use it.** Choose the LoRA you want lighter and keep the original: a lower rank loses what it cannot hold, and nothing brings that back.

**Reliability.** certo

### Rank

*Command line:* `--rank`

**What it does.** The rank of the resized LoRA: the same for every module with the fixed method, the most a module may get with the other methods.

**Typical effect.** A whole number from 1 to 4096. With the fixed method, the default, every module gets this rank and the field is required: without it the form tells you to type one. With another rank method the field is optional and is only the most a module may get; if you leave it empty, the largest rank in the file is the most. A module never goes above its own rank: asking for more than a module has is not an error, the module keeps its rank and loses nothing, and the check says how many modules were in that case. A lower rank gives a smaller file and keeps less of the update; Check reads the factors, so it tells you how much is kept (the energy, in total and for the weakest modules) before anything is written. Check writes nothing, not even the table file, so you can repeat it with another rank as often as you like.

**When to use it.** Type the rank you want, for example 16, and run Check: change the rank and run it again until the size and the energy kept suit you. At the rank the LoRA already has, or above it, you get the LoRA back up to float rounding (certo), a good way to see that nothing else changes. Compare the result with the original LoRA before you rely on it.

**Reliability.** certo

### Rank method

*Command line:* `--rank-method`

**What it does.** How the rank of each module is chosen (Advanced mode).

**Typical effect.** fixed (the default) gives every module the Rank. The other methods look at the singular values of each module, how much of its update each direction holds, and give each module the rank it needs, with the Rank as the most it may get: a module that needs little gets little. The check of this page reads the factors (unlike the Merge LoRA page), so it shows the exact ranks, the size of the file and the energy kept. A module with no update to keep gets rank 1 with these methods; with fixed it stays at that rank. How well each method works on Anima is to verify; the ranks they give follow from the weights.

**When to use it.** Leave fixed unless you want a smaller file without a rank that is too high for the simple modules. On one real LoRA of rank 32, fixed 16 kept 88% of the energy and sv\_fro 0.95 kept 91%, with a slightly smaller file (probabile, one LoRA): try your own LoRAs with Check before you decide. The methods need a number (see Number of the method).

**Details.** On a real LoRA, sv\_fro 0.95 changed the look visibly, a more 3D and plastic rendering, though it kept almost all the energy: compare with the original before you throw it away (probabile, one LoRA).

**Reliability.** da verificare su Anima

**Values:**

- **fixed** (certo): The same rank for every module (needs the Rank and no number); a module that has less keeps its own.
- **sv\_ratio** (probabile): Keeps the singular values larger than the first one divided by the number (above 1; 2 keeps the values at least half as large as the largest one).
- **sv\_cumulative** (probabile): Keeps the fewest values whose sum reaches the share you give (above 0, up to 1) of the sum of all of them.
- **sv\_fro** (probabile): Keeps the fewest values whose squares reach the number squared of the sum of all the squares (above 0, up to 1). It is the rule of the same name in kohya, so the guides written for it apply: 0.95 keeps 90.25% of the energy, and values around 0.9 to 0.95 are the most used (probabile).
- **sv\_knee** (probabile): Finds the knee of the cumulative energy curve of the module and multiplies it by the number (above 0; 1 is the knee itself, 0.5 half of it, 2 twice). It is a heuristic that adapts to the shape of each module, with no promise on the images. On a flat curve it gives 1, and only the number raises it.

### Number of the method

*Command line:* `--rank-param`

**What it does.** The number the chosen rank method needs (Advanced mode).

**Typical effect.** sv\_ratio needs a number above 1, sv\_cumulative and sv\_fro above 0 and at most 1, sv\_knee above 0 (certo). With the fixed method there is no number: the field is switched off, and what you wrote stays there but is not sent. A number outside its range is refused and the message says the range. A number is written with a point (0.95); a text too long to be a number is refused.

**When to use it.** For sv\_fro, try values between 0.9 and 0.95, the most used (probabile). The numbers the command gives as examples for the other methods (0.95 for sv\_cumulative, 2 for sv\_ratio, 1 for sv\_knee) are examples only, with no guarantee on the images.

**Reliability.** probabile

### Made for

*Command line:* `--source-blocks`

**What it does.** Which generation of Anima (28, 40 or 52 blocks) the LoRA was made for (Advanced mode).

**Typical effect.** If you leave Automatic, the stamp left by the remap of this app is used; if there is none, the smallest generation that holds the blocks of the file, which is a guess and the check says so (probabile). The generation is the one the check and the recipe of the result report. A generation below what the file holds is refused: the form switches those items off, says why when you point at them, and never changes what you chose on its own, even if you change the LoRA afterwards; it tells you what is wrong instead.

**When to use it.** Choose it if you know which generation the LoRA was made for, especially if it only touches the first blocks: then the generation does not depend on the guess.

**Reliability.** probabile

### Leave the text encoder part out

*Command line:* `--no-te`

**What it does.** Leaves the text encoder part of the LoRA (its lora\_te\_\* modules) out of the result (Advanced mode).

**Typical effect.** Without it the text encoder part is resized with the same rule as the rest. Whether Krita or another program applies a text encoder part for Anima is to verify on Anima, and the check warns about it. With the option, the result has none, and a warning says that the LoRA had one. The PEFT format cannot hold a text encoder part: PEFT with a LoRA that has one needs this option, or the kohya format, and the form tells you before you run. A LoRA that has only a text encoder part cannot leave it out: nothing would be left to write, and the form says so.

**When to use it.** Use it if you are not sure that your program uses a text encoder part, or you want the PEFT format, and keep the original LoRA for the text encoder.

**Reliability.** da verificare su Anima

### Metadata

*Command line:* `--metadata`

**What it does.** What the metadata of the resized LoRA holds besides the recipe (Advanced mode).

**Typical effect.** The recipe is always saved (see it with Show recipe). first (the default) copies the metadata of the LoRA without the hashes, ss\_network\_args and the old rank and alpha, which would no longer be true; rank and alpha are written again if every module ends with the same rank. merged is not a copy: it holds the recipe, rank and alpha when every module has the same rank, the base model version and the network module when they are plain text, and the tag frequencies. minimal is the same without the tags. all keeps the metadata of the LoRA under the prefix lora1., plus the recipe. first and all copy the texts as they are, without checking what they say; entries with control characters or too long are skipped, with a warning. Metadata that is too large is refused.

**When to use it.** Leave first unless you want one of the others. merged is the safest choice when you do not trust the metadata of the source, because it copies no free text. If the metadata is too large, use minimal.

**Reliability.** certo

### Format

*Command line:* `--format`

**What it does.** The format of the resized LoRA file (Advanced mode).

**Typical effect.** kohya (the default) is the usual format of trainers, with the alpha; peft is the other one. Both carry the same update (certo). The PEFT format cannot hold a text encoder part: with a LoRA that has one, the form asks you to leave that part out or to choose kohya, and the command refuses the resize if you do not.

**When to use it.** Leave kohya unless the program you will use wants PEFT.

**Reliability.** certo

### Precision

*Command line:* `--precision`

**What it does.** The type of numbers the resized LoRA is stored in (Advanced mode).

**Typical effect.** keep (the default) uses the type of the factors of the LoRA; fp32, bf16 and fp16 convert it. There is no fp8: the values of a LoRA are too small for it (certo, measured on a real LoRA: about 14% of the values became zero). The energy kept is measured on the float32 factors, before the rounding: rounding to bf16 or fp16 adds its own loss on top of the one of the lower rank, and what it does to the images is to verify on Anima.

**When to use it.** Leave keep unless you have a reason, for example a smaller file with fp16 or bf16.

**Reliability.** da verificare su Anima

**Values:**

- **keep** (certo): Default: the type of the factors of the LoRA.
- **fp32** (certo): Converts the result to fp32.
- **bf16** (da verificare su Anima): Converts the result to bf16; the rounding can change small values, and its effect on images is unverified.
- **fp16** (da verificare su Anima): Converts the result to fp16; the rounding can change small values, and its effect on images is unverified.

### Do not compute the hash of the source

*Command line:* `--no-hash`

**What it does.** Does not compute the SHA-256 hash of the LoRA (Advanced mode).

**Typical effect.** The run is faster: normally the hash of the LoRA is computed for the recipe, which reads the file once more. With this option the recipe records no hash.

**When to use it.** Use it only if you do not need to prove later which exact file was used.

**Reliability.** certo

### Table file (CSV)

*Command line:* `--csv`

**What it does.** A table with one row per module: its old rank, its new rank and the energy kept (Advanced mode, optional).

**Typical effect.** The columns are module, part (dit for the transformer, te for the text encoder), old\_rank, new\_rank and energy\_kept (the share kept, from 0 to 1; empty when it is not known). It must be a new file ending in .csv, in a folder that exists, and not the output file: the form checks it, and the command checks it again before any work, and never overwrites a file. Start writes the table after the LoRA; Check never writes it. If the table cannot be written then, the LoRA stays, complete and usable, and the message says so. Names that a spreadsheet could read as a formula get a leading quote.

**When to use it.** Use it to see which modules lose the most, in a spreadsheet, before you decide on a rank.

**Reliability.** certo

### Output file

*Command line:* `--out`

**What it does.** The new LoRA the resize is written to.

**Typical effect.** The file must not exist: nothing is ever overwritten, and your source LoRA is only read. The name must end in .safetensors, the folder must exist and the name cannot be the one of the LoRA itself. The program first writes a file ending in .partial beside the destination and renames it only when everything is written, so a file with the final name is always complete. Before writing, it compares the largest size the result can have with the free space of the folder and stops if it does not fit.

**When to use it.** Always choose a new name. A .partial file left on disk is the leftover of a run that was killed (for example a power cut): it only takes space, and it is safe to delete when no other run is writing to that folder. While the field is empty, Browse... opens in the folder of the LoRA to resize (with no such file yet, where the system window was last).

**Reliability.** certo

### Check

*Command line:* `--check`

**What it does.** Reads the factors of the LoRA, prints what the resize would give and stops: no LoRA is created (the Check button).

**Typical effect.** Unlike the Check of the other pages, this one reads the factors, so it takes longer (the time grows with the size of the file). It shows what was understood, the errors and warnings found, with the reliability label of each warning, the exact ranks before and after, the size of the file and the energy kept, in total and for the weakest modules, and the disk space needed against the free one. A real run needs no check first: it reads the factors itself before it writes. The output file is still needed, so a destination problem is reported too. If it finds errors, the check says so above the text; warnings do not make it fail. It writes nothing, not even the table file: Start writes that, so you can repeat the check with another rank as often as you like. The space estimate does not count the overhead of the file system: leave some margin.

**When to use it.** Use it to try a rank or a rank method before you write the LoRA: the numbers it gives are measured on the weights, so they are certain, and what the loss does to the images is to verify on Anima.

**Reliability.** da verificare su Anima

<!-- end of the generated options -->

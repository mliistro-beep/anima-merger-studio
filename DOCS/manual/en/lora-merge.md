# Merge LoRA

Combine several LoRA into a single LoRA file.

[User manual](index.md)

## What it is for

Joins two or more LoRAs into one file, each with its own strength and, if you want, its own
weights per block. Use it to keep a combination you always load together, or to make a smaller
LoRA out of several.

## A typical LoRA merge, step by step

1. **Add LoRA** for each LoRA and give each a **Strength**.
2. **Mode**: *concat* keeps every LoRA as it is, side by side: exact, but the file grows with
   each LoRA. *svd* computes a new LoRA of the **Rank** you choose: a smaller file, close to
   the sum but not equal to it.
3. **Output file**, then **Check** and **Start**.

Before merging, the [Compatibility](compatibility.md) page tells you whether the LoRAs push
the same directions and may fight each other. Its **Use in Merge LoRA** button fills this page
with the LoRAs it checked.

## Options

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### LoRA to merge

*Command line:* `--lora`

**What it does.** A LoRA to put into the merged LoRA. At least one is needed and up to 26 fit in one merge; each has its own Strength, Block weights and Made for.

**Typical effect.** The merged LoRA holds the sum of the updates of all the LoRAs, each with its own strength and block weights, so the order of the list does not change the sum (certo, on the weights). The order still matters in two places, which use the first LoRA of the list: the metadata mode first, and the precision keep (the type of the factors of the first LoRA). With one single LoRA you change its strength, invert it or zero some blocks. The same file may be in the list twice (for example with different block weights): the check only reminds you. All the LoRAs must have been made for the same Anima model: modules with other sizes in two LoRAs are refused by the check.

**When to use it.** Use it to join a style and a character into one file, or to prepare a LoRA you will load as a single one. Strength 1 for two LoRAs is like loading both at full strength (certo, on the weights). 0.5 and 0.5 is not the average you may expect: it halves most of what each LoRA has of its own, because two LoRAs, even of the same subject, change the model in almost unrelated directions (probabile, a study of two LoRAs of the same subject); in a first test 0.4 and 0.4 gave good results (probabile, a single test: try your own LoRAs).

**Reliability.** probabile

### Strength

*Command line:* `--strength`

**What it does.** How strongly the LoRA of the row is used (default 1).

**Typical effect.** 0 gives nothing of it, 0.5 is half of it, more than 1 exaggerates it and a negative number subtracts it. A number is written with a point (0.8). The alpha / rank of the file is multiplied into the strength (for example rank 32 and alpha 16 give 0.5), as ComfyUI does, so the result is what you would see loading the LoRA there. If every strength is 0, or every block weight is 0, nothing is left to merge and Check refuses it; the form tells you when every strength is 0. The text encoder part of the LoRA, if it has one, takes the strength alone: the block weights belong to the transformer.

**When to use it.** Lower it to give less room to one LoRA when you join several; use a negative value to subtract a LoRA. It applies to the row it is in.

**Details.** A value beyond the range of float32 in the result usually comes from a huge strength or huge block weights; only otherwise from a damaged file.

**Reliability.** certo

### Block weights of the LoRA

*Command line:* `--weights`

**What it does.** How strongly each block of the transformer takes the LoRA of the row. The button Weights... opens the editor (Advanced mode).

**Typical effect.** It is written as text (global=0.5, blocks.0-13=0.2) or as a plain list, like the weights of the Merge page. The default is global=1: every block fully. A block with weight 0 gets nothing from that LoRA. There is no checkpoint on this page, so the weights of every LoRA are written for the generation the merge ends in (28, 40 or 52 blocks): the largest generation among the LoRAs. A text that fits only the generation of its own LoRA is refused, and the message says which LoRA decided the generation. The button waits until every LoRA of the list has been read, because only then is that generation known.

**When to use it.** Lower the blocks where you do not want the effect of a LoRA. What each block does on Anima is not verified.

**Reliability.** da verificare su Anima

### Generation of the LoRA

*Command line:* `--source-blocks`

**What it does.** Which generation of Anima (28, 40 or 52 blocks) the LoRA of the row was made for (Advanced mode, field Made for).

**Typical effect.** If you leave Automatic, the stamp left by the remap of this app is used; if there is none, the smallest generation that holds the blocks of the file, which is a guess and the check says so (probabile). The merge ends in the largest generation among the LoRAs; a LoRA made for fewer blocks is moved there in memory with the mapping of the Convert and remap page: the mapping is certain, but how well such a LoRA works on the larger model is to verify on Anima. A generation below what the file holds is refused, and the message says what to choose.

**When to use it.** Choose it if you know which generation a LoRA was made for, especially if it only touches the first blocks: then the result, and the generation the weights are written for, do not depend on the guess.

**Reliability.** da verificare su Anima

### Mode

*Command line:* `--mode`

**What it does.** How the LoRAs are combined: Concat keeps everything, SVD makes the merged LoRA smaller.

**Typical effect.** Concat puts the ranks of the LoRAs side by side: nothing is lost, and the rank of a module is the sum of the ranks (the merge is refused if that is above 4096; use SVD or merge fewer LoRAs). SVD reduces the sum to the rank you give and loses what the smaller parts hold. When the job ends, the result says how much of the update remains, in total and per module, and warns below 90% in a module. Check does not measure it.

**When to use it.** Leave Concat if you want nothing lost, and choose SVD when you want a smaller file or a lower rank.

**Details.** How the result of either mode looks in Krita or another program is to verify on Anima; the measure of what SVD keeps (given when the job ends) is certain, what the loss does to the images is not. In Concat the file weighs about the sum of the LoRAs and works as loading them together at the same strengths (certo on the weights; in a real test in Krita the subject stayed stable). With SVD the result also names the 5 modules that keep the least energy. Two LoRAs of the same subject change the model in almost different directions (cosine 0.08), so the average 0.5 + 0.5 halves almost all that each has of its own, while 1 + 1 is the same as loading both at full strength; in one test 0.4 + 0.4 gave good results (probabile).

**Reliability.** da verificare su Anima

**Values:**

- **Concat** (certo): Puts the ranks side by side: it behaves like loading the LoRAs together with the same strengths (certo, on the weights). The file is about as large as the sum of the LoRAs.
- **SVD** (da verificare su Anima): Reduces the sum to the rank you choose and loses the smaller parts. The measure of what is kept is certain; what the loss does to the images is to verify on Anima.

### Rank

*Command line:* `--rank`

**What it does.** The rank of the merged LoRA. It is asked for only with the SVD mode, and there it is required.

**Typical effect.** A whole number from 1 to 4096. A lower rank gives a smaller file and keeps less of the update (when the job ends, the result says how much). It is never guessed: SVD without a rank is refused, and so is a rank with Concat (the field is switched off then, and what you wrote stays there). With a rank method other than fixed, the rank is the most a module may get.

**When to use it.** Type the rank you want the merged LoRA to have, for example 32. Check does not measure how much SVD loses: it is seen only when the job ends. So keep a high rank to avoid losing detail, and compare the result with the source LoRAs.

**Reliability.** certo

### Rank method

*Command line:* `--rank-method`

**What it does.** How the rank of each module is chosen with the SVD mode (Advanced mode).

**Typical effect.** fixed (the default) gives every module the Rank. The other methods look at the singular values of each module and give it the rank it calls for, with the Rank as the most it may get: a module that needs little gets little. The ranks are told as minimum, median and maximum; Check does not read the factors, so with a method it shows the largest possible ranks and size, and the real run is smaller. An empty module, with no update to keep, gets rank 1. How well each method keeps the images on Anima is to verify; the ranks they give follow from the weights.

**When to use it.** Leave fixed unless you want a smaller file without a rank that is too high for the simple modules. The methods need a number (see Number of the method).

**Reliability.** da verificare su Anima

**Values:**

- **fixed** (certo): Every module gets the Rank (or less, when the module cannot hold that much).
- **sv\_ratio** (probabile): Keeps the singular values larger than the first one divided by the number (above 1; 2 is only the example of the command, with no guarantee on the images).
- **sv\_cumulative** (probabile): Keeps the fewest values whose sum reaches the share you give of the sum of all of them (above 0, up to 1; 0.95 is only the example of the command, with no guarantee on the images).
- **sv\_fro** (probabile): The same on the squares: the squares of the kept values reach the share squared of all of them, so the number is the share of the size of the update that is kept (above 0, up to 1; 0.9 to 0.95 are the most used, probabile).
- **sv\_knee** (probabile): Finds the knee of the cumulative energy curve of the module and multiplies it by the number (above 0; 1 is the knee itself, the example of the command, with no guarantee on the images). It is a heuristic that adapts to the shape of each module, with no promise on the images.

### Number of the rank method

*Command line:* `--rank-param`

**What it does.** The number the chosen rank method needs (Advanced mode, field Number of the method).

**Typical effect.** sv\_ratio needs a number above 1, sv\_cumulative and sv\_fro above 0 and at most 1, sv\_knee above 0 (certo). With the fixed method there is no number: the field is switched off and nothing is sent. A number outside its range is refused and the message says the range. A number is written with a point (0.95).

**When to use it.** Only 0.9 to 0.95 for sv\_fro is known to be the most used (probabile). The numbers the command gives as examples for the other methods (0.95 for sv\_cumulative, 2 for sv\_ratio, 1 for sv\_knee) are examples only, with no guarantee on the images.

**Reliability.** probabile

### Leave the text encoder part out

*Command line:* `--no-te`

**What it does.** Leaves the text encoder part of the LoRAs (their lora\_te\_\* modules) out of the result (Advanced mode).

**Typical effect.** Without it the text encoder part is merged like the rest, with the strength of each LoRA alone (the block weights belong to the transformer). Whether Krita or another program applies a text encoder part for Anima is to verify on Anima, and the check warns about it. With the option, the merged LoRA has none, and a warning names each LoRA that had one. The PEFT format cannot hold a text encoder part: PEFT with a LoRA that has one needs this option, or the kohya format.

**When to use it.** Use it if you are not sure that your program uses a text encoder part, or you want the PEFT format, and keep the original LoRAs for the text encoder.

**Reliability.** da verificare su Anima

### Metadata

*Command line:* `--metadata`

**What it does.** What the metadata of the merged LoRA holds besides the recipe (Advanced mode).

**Typical effect.** The recipe is always saved (see it with Show recipe). merged (the default) keeps the training keys all the LoRAs agree on and adds the tags up; a warning names the keys left out because they differ. minimal is the same without the tags. first copies the metadata of the first LoRA without the hash, rank, alpha and network arguments, which would no longer be true. all keeps the metadata of every LoRA under lora1., lora2., and so on. first and all copy the texts as they are, without checking what they say; entries with control characters or too long are skipped, with a warning. Metadata that is too large is refused.

**When to use it.** Leave merged unless you want one of the others. If the metadata is too large, use merged or minimal.

**Reliability.** certo

### Format

*Command line:* `--format`

**What it does.** The format of the merged LoRA file (Advanced mode).

**Typical effect.** kohya (the default) is the usual format of trainers, with the alpha; peft is the other one. Both carry the same update (certo). The PEFT format cannot hold a text encoder part: with a LoRA that has one, the form asks you to leave that part out or to choose kohya, and the command refuses the merge if you do not.

**When to use it.** Leave kohya unless the program you will use wants PEFT.

**Reliability.** certo

### Precision

*Command line:* `--precision`

**What it does.** The type of numbers the merged LoRA is stored in (Advanced mode).

**Typical effect.** keep (the default) uses the type of the factors of the first LoRA; fp32, bf16 and fp16 convert it. There is no fp8: the values of a LoRA are too small for it (certo, measured on a real LoRA: about 14% of the values became zero). Rounding to bf16 or fp16 adds its own loss on top of the one of SVD; what it does to the images is to verify on Anima.

**When to use it.** Leave keep unless you have a reason, for example a smaller file with fp16 or bf16.

**Reliability.** da verificare su Anima

**Values:**

- **keep** (certo): Default: the type of the factors of the first LoRA.
- **fp32** (certo): Converts the result to fp32.
- **bf16** (da verificare su Anima): Converts the result to bf16; the rounding can change small values, and its effect on images is unverified.
- **fp16** (da verificare su Anima): Converts the result to fp16; the rounding can change small values, and its effect on images is unverified.

### Do not compute the hashes of the sources

*Command line:* `--no-hash`

**What it does.** Does not compute the SHA-256 hash of the LoRAs (Advanced mode).

**Typical effect.** The run is faster: normally the hash of every LoRA is computed for the recipe, which reads every file once more. With this option the recipe records no hash.

**When to use it.** Use it only if you do not need to prove later which exact files were used.

**Reliability.** certo

### Output file

*Command line:* `--out`

**What it does.** The new LoRA the merge is written to.

**Typical effect.** The file must not exist: nothing is ever overwritten, and your source LoRAs are only read. The name must end in .safetensors and the folder must exist. The program first writes a file ending in .partial beside the destination and renames it only when everything is written, so a file with the final name is always complete. Before writing, it compares the size of the result with the free space of the folder and stops if it does not fit.

**When to use it.** Always choose a new name. A .partial file left on disk is the leftover of a run that was killed (for example a power cut): it only takes space, and it is safe to delete when no other run is writing to that folder. While the field is empty, Browse... opens in the folder of the first LoRA of the list (with no such file yet, where the system window was last).

**Reliability.** certo

### Checks only

*Command line:* `--check`

**What it does.** Runs all the checks and stops, without creating anything (the Check button).

**Typical effect.** It prints what was understood (the generation each LoRA was made for and the one the merge ends in) and what was found, with the reliability label of each warning, and the disk space needed against the free one. The output file is still needed, so a destination problem is reported too. If it finds errors, the check says so above the text; warnings do not make it fail. The space estimate does not count the file headers or the overhead of the file system: leave some margin. With a rank method the ranks and the size shown are the largest possible.

**When to use it.** Use it before a long run, to find a size, space or file problem right away.

**Reliability.** certo

<!-- end of the generated options -->

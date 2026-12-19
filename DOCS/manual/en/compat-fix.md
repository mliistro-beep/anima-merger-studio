# Fix conflict

Write a LoRA again without the part it has in common with another one.

[User manual](index.md)

![The Fix conflict page](../../images/fix-conflict.png)

## What it is for

When the [Compatibility](compatibility.md) page shows two LoRAs pushing the same directions,
this page writes one of them again without the directions it shares with the other. The other
LoRA, the reference, is not changed.

## A typical fix, step by step

1. **Reference (kept as it is)**: the LoRA whose effect must stay whole.
2. **LoRA to fix**: the LoRA to write again. (The **Fix conflict** button of the Compatibility
   page fills both.)
3. **Amount**: 1 takes out the whole shared part; a smaller value, such as 0.5, takes out
   half of it.
4. **Output file**, then **Check** and **Start**.
5. **Check the pair again** opens Compatibility with the reference and the fixed LoRA, to see
   the overlap that is left.

A fixed LoRA loses part of its own effect too. Try it in the [Preview](preview.md) with the
reference before you rely on it.

## Options

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### Reference (kept as it is)

*Command line:* `--keep`

**What it does.** The LoRA that stays as it is: the fix removes from the other LoRA the part it has in common with this one.

**Typical effect.** The file is only read, never changed. It must be a .safetensors LoRA made for Anima, of the same generation as the LoRA to fix: the fix does not remap, so a LoRA of 28 blocks and one of 40 are refused, and the form says so. Only the directions of its update count, not its strength: the fix gives the same result whatever strength you later use the reference at.

**When to use it.** Choose the LoRA whose look matters most to you, for example the character, and fix the other one, for example the style. From the Compatibility page, the Fix conflict button of a suggestion fills it for you.

**Reliability.** certo

### LoRA to fix

*Command line:* `--fix`

**What it does.** The LoRA that is written again as a new file, without the part of its update that lies along the update of the reference.

**Typical effect.** The file is only read: the result is the output file. Rank, alpha, shapes and names of every module stay those of this LoRA; in a corrected module only one of its two matrices changes. It must be a different file from the reference, with a different content: the same file twice leaves nothing to remove and is refused by the form; a copy of it is found by the hashes, so Start refuses it, but not with Do not compute the hash of the sources. Two epochs of one training are mostly the same thing, so almost nothing of the fixed one would remain: the check warns when less than 40% of it remains.

**When to use it.** Choose the LoRA you are ready to change. Keep the original: the fixed LoRA is a new file and nothing is overwritten.

**Details.** Refused, with what to do: a module of rank above 1024 that must be measured (lower it with the Resize LoRA page); a result with values that do not fit fp16 (write it in fp32 or bf16). Nothing is written in either case.

**Reliability.** certo

### Amount

*Command line:* `--amount`

**What it does.** How much of the common part is removed, from 0 (nothing) to 1 (all of it, the default).

**Typical effect.** With 1, the side output and every direction, the cosine of the pair and its overlap in the corrected modules go to about 0 (certo: it follows from the math, up to the rounding of the output type). A smaller number removes only that share of the common part, so the LoRA to fix changes less and the conflict is only reduced. 0.33 is the soft projection of the paper (NP-LoRA, arXiv 2511.11051), which tuned it on SDXL with subject and style LoRAs of rank 8: whether 0.33 or 1 is better for Anima is to verify. On one real pair (a character and a second LoRA of the same subject, cosine 0.083 before the fix) the amount 1 gave cleaner and sharper images than the pair as it was, at strengths 1 and 0.5 (da verificare su Anima: one pair only).

**When to use it.** Start with 1, run Check to see how much of the LoRA to fix remains, then generate a test image with both LoRAs. Try 0.33 if the fixed LoRA lost too much of its own look.

**Details.** In a real test the fix took away the artifacts of the conflict (blur, dirt, deformations) but not the overload of two LoRAs of the same subject at full strength: for that, lower the strengths (da verificare su Anima, one pair).

**Reliability.** da verificare su Anima

### Side

*Command line:* `--side`

**What it does.** Which side of each module is corrected (Advanced mode).

**Typical effect.** output (the default) removes the part of the update that writes into the same output directions as the reference, and changes only the up matrices. input removes the part along the input directions, as in the paper, and changes only the down matrices. LoRAs trained from the same starting point (for example the same seed) share most of their input directions, and the input side then erases much of an unrelated LoRA: on a few real LoRAs trained with the same seed the output side kept 92-96% of the update where the input side kept 33-38% (probabile: a few files). The input side aims at the cosine; the overlap the Compatibility page reports can go either way.

**When to use it.** Leave output unless you want to follow the paper exactly and your LoRAs were trained from different starting points.

**Reliability.** da verificare su Anima

**Values:**

- **output** (probabile): Default: changes the up matrices; keeps most of an unrelated LoRA trained with the same seed (measured on a few files).
- **input** (da verificare su Anima): As in the paper: changes the down matrices; with LoRAs trained from the same seed it can erase much of the LoRA to fix.

### Directions

*Command line:* `--directions`

**What it does.** How many of the strongest directions of the reference are removed in each module (Advanced mode): empty for all of them, or a whole number from 1 to 1024.

**Typical effect.** Each module of the reference writes along a few directions, the strongest first. With all of them the whole common part goes; with a number such as 4 only the part along its 4 strongest directions goes, so the LoRA to fix is touched less and less of the conflict is removed. A module that has fewer directions than the number loses all of its own. The numbers of the check are measured (certo); which number is best for the images is to verify on Anima.

**When to use it.** Leave it empty. Try a small number if the fixed LoRA lost too much and the conflict seems to sit in the strongest directions only.

**Reliability.** da verificare su Anima

### Blocks to correct

*Command line:* `--blocks`

**What it does.** Correct only some blocks of the transformer (Advanced mode): block numbers and inclusive ranges separated by commas, for example 0-13,20. Empty corrects every block.

**Typical effect.** Only the modules of those blocks are corrected; every other module is copied as it is (converted if the output precision is different). The cosine and the overlap of the whole pair then do not go to 0, because the copied blocks keep what they have in common with the reference (certo: it follows from the construction); the report says so, and its table per block shows the corrected blocks going down. A block the generation of the LoRAs does not have (for example 30 with 28 blocks) is refused.

**When to use it.** Use it when the Compatibility page shows the two LoRAs colliding in a few blocks only, for example 14-18: the rest of the LoRA to fix stays untouched.

**Reliability.** certo

### Reference made for

*Command line:* `--keep-source-blocks`

**What it does.** The generation the reference was made for, if you know it (Advanced mode): Automatic, 28, 40 or 52 blocks.

**Typical effect.** With Automatic, the stamp left by an earlier remap is used, else the smallest generation that holds the blocks of the file, which is a guess and is said so in the check (probabile). The two LoRAs must be of the same generation: the fix does not remap. The generations below what the blocks of the file need are switched off in the list, with the reason as a tooltip.

**When to use it.** Leave Automatic unless the form says that the two LoRAs are of two generations and you know that the guess is wrong, for example a LoRA made for 40 blocks that has modules only in the first 28.

**Reliability.** probabile

### LoRA to fix made for

*Command line:* `--fix-source-blocks`

**What it does.** The generation the LoRA to fix was made for, if you know it (Advanced mode): Automatic, 28, 40 or 52 blocks.

**Typical effect.** As for the reference: with Automatic, the stamp of an earlier remap, else the smallest generation that holds the blocks of the file (a guess, said in the check). The two LoRAs must be of the same generation. If they truly are of two generations, remap one of them first with the Convert and remap page.

**When to use it.** Leave Automatic unless the guess is wrong.

**Reliability.** probabile

### Precision

*Command line:* `--precision`

**What it does.** The type of numbers the fixed LoRA is stored in (Advanced mode).

**Typical effect.** keep (the default) uses the type of the LoRA to fix; fp32, bf16 and fp16 convert it. There is no fp8: the values of a LoRA are too small for it. The math is done in float32; bf16 and fp16 then round the corrected numbers, so the cosine after the fix may not be exactly 0: the check warns when it is not, and fp32 keeps it at 0. What the rounding does to the images is to verify on Anima.

**When to use it.** Leave keep unless you have a reason. Choose fp32 if the check warns that the rounding left part of the conflict.

**Reliability.** da verificare su Anima

**Values:**

- **keep** (certo): Default: the type of the LoRA to fix.
- **fp32** (certo): Converts the result to fp32; the cosine after the fix stays at 0.
- **bf16** (da verificare su Anima): Converts the result to bf16; the rounding can leave a small part of the conflict, and its effect on images is unverified.
- **fp16** (da verificare su Anima): Converts the result to fp16; the rounding can leave a small part of the conflict, and its effect on images is unverified.

### Metadata

*Command line:* `--metadata`

**What it does.** What the metadata of the fixed LoRA holds besides the recipe (Advanced mode).

**Typical effect.** The recipe is always saved (see it with Show recipe). first (the default) copies the metadata of the LoRA to fix without the hashes, ss\_network\_args and the rank and alpha entries, which the fix does not vouch for. merged is not a copy: it holds the recipe, the base model version and the network module when they are plain text, and the tag frequencies. minimal is the same without the tags. all keeps the metadata of both LoRAs under the prefixes lora1. and lora2., plus the recipe. first and all copy the texts as they are, without checking what they say; entries with control characters or too long are skipped, with a warning. Metadata that is too large is refused.

**When to use it.** Leave first unless you want one of the others. merged is the safest choice when you do not trust the metadata of the sources, because it copies no free text. If the metadata is too large, use minimal.

**Reliability.** certo

### Do not compute the hash of the sources

*Command line:* `--no-hash`

**What it does.** Does not compute the SHA-256 hash of the two LoRAs (Advanced mode).

**Typical effect.** The run is faster: normally the hash of both LoRAs is computed for the recipe, which reads the files once more. With this option the recipe records no hashes, and two different files with the same content are not found out.

**When to use it.** Use it only if you do not need to prove later which exact files were used.

**Reliability.** certo

### JSON report

*Command line:* `--json`

**What it does.** Also writes the full report and the recipe as a JSON file (Advanced mode, optional).

**Typical effect.** It must be a new file ending in .json, in a folder that exists, and not the output file: the form checks it, and the command checks it again before any work, and never overwrites a file. A problem of this field stops only Start: Check never writes the report, so it can still run. Start writes it after the LoRA; Check never writes it, so you can repeat the check as often as you like. If the JSON cannot be written then, the LoRA stays, complete and usable, and the message says so.

**When to use it.** Use it to keep the numbers of the fix (before and after, for the whole model, each block and each component) for a later comparison or a spreadsheet.

**Reliability.** certo

### Output file

*Command line:* `--out`

**What it does.** The new LoRA the fix is written to.

**Typical effect.** The file must not exist: nothing is ever overwritten, and your two LoRAs are only read. The name must end in .safetensors, the folder must exist and the name cannot be the one of either LoRA. The program first writes a file ending in .partial beside the destination and renames it only when everything is written, so a file with the final name is always complete. Before writing, it works out the exact size of the result from the headers of the two files and stops if the folder has not enough free space. The recipe is saved inside the file: Load recipe puts it back in the form.

**When to use it.** Always choose a new name, for example the name of the LoRA to fix with -fixed at the end. A .partial file left on disk is the leftover of a run that was killed: it is safe to delete when no other run is writing to that folder. While the field is empty, Browse... opens in the folder of the LoRA to fix (with no such file yet, where the system window was last).

**Reliability.** certo

### Check

*Command line:* `--check`

**What it does.** Reads the factors of both LoRAs, computes the fix and prints its report, then stops: no LoRA is created (the Check button).

**Typical effect.** Unlike the Check of most pages, this one reads the factors, so it takes longer (the time grows with the size of the files). It shows what was understood, the errors and warnings found, with the reliability label of each warning, and the report: before and after, for the whole model, for each block and for each component, the cosine, the overlap of the output directions above chance and the share of the LoRA to fix that remains, with the modules corrected and copied, the exact size of the file and the disk space. A real run needs no check first: it computes and writes in one pass. The check does not compute the hashes, so for two different files with the same content it passes (the report says that little remains) while Start refuses them, unless Do not compute the hash of the sources is ticked. It writes nothing, not even the JSON report.

**When to use it.** Use it to see how much of the conflict goes and how much of the LoRA to fix remains before you write it: the numbers are measured on the weights, so they are certain; what the fix does to the images is to verify on Anima.

**Reliability.** da verificare su Anima

<!-- end of the generated options -->

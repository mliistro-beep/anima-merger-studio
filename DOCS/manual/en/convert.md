# Convert and remap

Change the precision, format or prefix of a file, or remap a LoRA to a larger generation (for example from 28 to 40 blocks, the 2.9B).

[User manual](index.md)

![The Convert and remap page, remapping a LoRA from 28 to 40 blocks](../../images/remap.png)

## What it is for

- **Change the precision**: for example from fp32 to bf16, to halve the size of a file.
- **Change the LoRA format** or **Change the key prefix**: for a tool that wants a LoRA
  written another way.
- **Remap a LoRA to a larger generation**: use a LoRA made for Anima 2B (28 blocks) on the
  2.9B (40 blocks) or the 3.8B (52 blocks). The mapping comes from the metadata of the Anima
  models; how well the LoRA works on the larger model is to verify with a preview.

## A typical remap, step by step

1. **File to convert**: choose the LoRA.
2. **Operation**: *Remap a LoRA to a larger generation*.
3. **Target generation**: 40 or 52 blocks.
4. **Output file**, then **Start**.

The choices that do not fit the file are greyed out; **Show why** lists the reasons. In the
[LoRA Library](library.md), the **Remap...** button opens this page with the chosen LoRA.

## Options

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### Convert

#### File to convert

*Command line:* `argument FILE`

**What it does.** The checkpoint or LoRA to convert (it is only read).

**Typical effect.** The source file is never changed: the result goes to a new file (Output file). What changes depends on the Operation you choose: New precision, New LoRA format (a LoRA) or New key prefix (a checkpoint).

**When to use it.** The page does one change at a time: choose it in Operation. Under the fields a line says how many choices the file cannot take; Show why opens the reason of each, which is also the tooltip of the item that is off.

**Reliability.** certo

#### Change the precision

*Command line:* `--precision`

**What it does.** Rewrites every float tensor in another type of numbers (a checkpoint or a LoRA).

**Typical effect.** Rewrites all the floating-point tensors in another type (checkpoint or LoRA). ComfyUI 'fp8 scaled' files are refused. Tensors that are not floats are copied as they are. A warning tells how many values became zero.

**When to use it.** Choose a smaller type to reduce the file. The page does one change at a time: choose it in Operation.

**Details.** Measured on the weights (certo; the effect on the images is da verificare su Anima): fp32 doubles the file without improving a model already in bf16; bf16 and fp16 change anima\_baseV10 very little (in fp16, 7945 of 2.09 billion values become zero, under 0.0004%); fp8 halves the file of bf16 but sets about 10% of the values to zero, with an error of 2.7%, and is allowed only for checkpoints, with a warning; on a LoRA it would set 14% to zero with an error of 6.5%, so it is refused: use fp16 or bf16. The text encoder and models that are not Anima are not converted. The detection of a ComfyUI fp8 scaled file is a check in good faith, not a guarantee.

**Reliability.** da verificare su Anima

**Values:**

- **bf16** (certo): Halves the size of an fp32 file; it keeps the range of the values but has fewer digits.
- **fp16** (certo): Halves the size of an fp32 file; it refuses a value it cannot hold, naming the tensor.
- **fp8** (da verificare su Anima): (F8\_E4M3) Only for checkpoints, never for a LoRA, because its values are small (on a real LoRA about 14% of the values became zero). On a checkpoint it loses detail too (10% of the values became zero, 2.7% relative error); a value above 448 in magnitude is refused. The effect on images is unverified.

#### Change the LoRA format

*Command line:* `--format`

**What it does.** Converts a LoRA between the two formats: kohya and peft.

**Typical effect.** The effect of the LoRA is the same (certo): the tensors are only renamed. From kohya to PEFT the strength (alpha / rank) is multiplied into the up matrices, because PEFT files have no alpha, so the numbers inside change a little by rounding in the stored type. A LoRA with a text encoder part cannot go to PEFT (the part would be lost) and is refused.

**When to use it.** Use it when the program you will use wants the other format. The page does one change at a time: choose it in Operation.

**Reliability.** certo

#### Change the prefix

*Command line:* `--prefix`

**What it does.** Renames the tensor names of a checkpoint with the chosen prefix (net. or model.diffusion\_model.).

**Typical effect.** Only names change: the bytes of every tensor stay the same (certo). net. is the prefix of the base v1.0 files and model.diffusion\_model. the one of the aesthetic v1.1 files; both loaded in the tools that were checked (probabile). Choosing the prefix the file already has is refused, as there is nothing to do.

**When to use it.** Use it when the program you will use expects the other prefix. The page does one change at a time: choose it in Operation.

**Details.** Both prefixes are fine, but a file holds one only: a checkpoint whose names mix the two is refused.

**Reliability.** probabile

#### Output file

*Command line:* `--out`

**What it does.** The new file the result of the conversion is written to.

**Typical effect.** The file must not exist: nothing is ever overwritten, and the source file is only read. The name must end in .safetensors and the folder must exist. The program first writes a file ending in .partial beside the destination and renames it only when everything is written, so a file with the final name is always complete. The metadata of the source is kept, except the hashes that stop being true.

**When to use it.** Always choose a new name. A .partial file left on disk is the leftover of a run that was killed (for example a power cut): it only takes space, and it is safe to delete when no other run is writing to that folder. While the field is empty, Browse... opens in the folder of the file to convert (with no such file yet, where the system window was last).

**Reliability.** certo

### Remap

#### Target generation

*Command line:* `--blocks`

**What it does.** The generation of Anima to move the LoRA to, as a number of blocks (28, 40 or 52).

**Typical effect.** It renames the blocks of the modules of the LoRA, so it can be used with the larger model. Only names change: every tensor is copied as it is. The mapping between generations is certain. It must be larger than the source generation, never smaller. The other metadata (ss\_network\_\*, modelspec.\*) is kept as the training tool wrote it and is not updated.

**When to use it.** Use it to use with a model that has more blocks a LoRA made for a smaller one. How well a remapped LoRA works on the larger model is to verify on Anima. A checkpoint is not expanded on its own: its new blocks would only be copies of old ones, and a model with copies is not a real larger model. For a checkpoint, merge it with a larger model instead, with the larger one first as model A.

**Reliability.** da verificare su Anima

#### Source generation

*Command line:* `--source-blocks`

**What it does.** Which generation of Anima (28, 40 or 52 blocks) the LoRA was made for, if you know it.

**Typical effect.** It always wins. If you leave it out, the command uses the stamp this app wrote in the file when the LoRA was remapped before, and else the smallest generation that holds the blocks of the file: that is only the minimum, a guess, because the file does not say. The command prints the source it used and every warning about it.

**When to use it.** Give it if you know it. A LoRA made for a larger generation that only touches the first blocks looks like a smaller one: with the wrong source the blocks land in the wrong places.

**Reliability.** da verificare su Anima

<!-- end of the generated options -->

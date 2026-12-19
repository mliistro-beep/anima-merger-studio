# Bake LoRA

Apply one or more LoRA into a checkpoint.

[User manual](index.md)

![The Bake LoRA page](../../images/bake.png)

## What it is for

Baking writes the effect of one or more LoRAs into the weights of a checkpoint, so the result
works without loading the LoRAs. It is useful to share a single file, to use the LoRA in a tool
that cannot load it, or to merge the result further on the [Merge](merge.md) page.

## A typical bake, step by step

1. **Checkpoint**: choose the base model.
2. **Add LoRA** for each LoRA to bake in (they are applied in the order of the list; **Up** and
   **Down** change it). Give each one a **Strength**: 1 is the strength the LoRA was trained
   for, 0.5 half of it. **Weights...** sets a strength per block, if you want one.
3. **Output file**: the new checkpoint.
4. **Check**, then **Start**. The job runs in the [Queue](queue.md).

A LoRA made for an older generation of Anima (fewer blocks) can be baked into a larger
checkpoint: **Generation of the LoRA** (Advanced mode) says which one it was made for. Before
baking, a quick [Preview](preview.md) with the LoRA at the strength you want tells you whether
it is the effect you expect.

## Options

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### Checkpoint

*Command line:* `argument CHECKPOINT`

**What it does.** The checkpoint to bake the LoRAs into (it is only read).

**Typical effect.** The file is only read: the result is written to a new file (Output file). A checkpoint holds only the transformer, so the text encoder part of a LoRA cannot go into it (see Text encoder folder).

**When to use it.** Every LoRA of the list is applied to this checkpoint, in the order of the list.

**Reliability.** certo

### LoRA to bake in

*Command line:* `--lora`

**What it does.** A LoRA to bake into the checkpoint, so its style or character becomes part of the model.

**Typical effect.** For every weight the LoRA touches, the new file holds W + strength x block weight x (alpha / rank) x (up @ down): the same formula ComfyUI uses (certo). The math is done in float32 and rounded once to the output type. Up to 25 LoRAs can be baked in one run: they are applied in the order given and their updates add up. The same file may be given twice (for example with different block weights): a warning reminds you.

**When to use it.** Use it when you do not want to load any LoRA when you generate. Each LoRA of the list has its own fields: Strength, Block weights of the LoRA and Generation of the LoRA.

**Details.** A baked model is close to, but not bit-identical with, the same LoRA applied when the model is loaded: the runtime adds the update in its own precision and order (probabile; the difference is below the rounding of bf16 or fp16, to verify on Anima). A baked LoRA cannot be removed or adjusted afterwards: keep the original checkpoint and the LoRA. A bake is worth it for a model to share, or for LoRAs you always use together. A negative strength subtracts the effect of a LoRA, for example the style a character LoRA carries along: the arithmetic is certain, the effect on the images is da verificare su Anima. In real tests the baked model gave images equal to or better than the same LoRA loaded (probabile: three LoRAs, one model), and the trigger words of the LoRA are still needed with the baked model (probabile).

**Reliability.** da verificare su Anima

### Strength of the LoRA

*Command line:* `--strength`

**What it does.** How strongly the LoRA before the option is applied (default 1).

**Typical effect.** 0 changes nothing, 0.5 is half of the LoRA, more than 1 exaggerates it and a negative number subtracts it. The alpha / rank of the file is multiplied into the strength (for example rank 32 and alpha 16 give 0.5), as ComfyUI does: the result is what you would see loading the LoRA there.

**When to use it.** Raise it above 1 only if you want to exaggerate the LoRA; use a negative value to subtract it. It applies only to the LoRA of its row.

**Details.** If the file holds an alpha tensor it is used, even 0, which means strength 0; without one the scale is 1. The alpha written in the metadata of the training changes nothing.

**Reliability.** certo

### Block weights of the LoRA

*Command line:* `--weights`

**What it does.** How strongly each block of the transformer takes the LoRA before the option.

**Typical effect.** It is written as text (global=0.5, blocks.0-13=0.2; a point is the decimal separator) or as a plain list, exactly like the weights of the Merge page. The default is global=1: every block fully. A block with weight 0 gets nothing from that LoRA (its factors are not even read).

**When to use it.** Lower the blocks where you do not want the effect of the LoRA. What each block does on Anima is not verified.

**Reliability.** da verificare su Anima

### Generation of the LoRA

*Command line:* `--source-blocks`

**What it does.** Which generation of Anima (28, 40 or 52 blocks) the LoRA before the option was made for.

**Typical effect.** If you do not give it, the stamp left by 'remap' is used; if there is none, the smallest generation that holds the blocks of the file, which is a guess and the summary says so (probabile). A LoRA made for fewer blocks than the checkpoint is moved in memory with the mapping of 'remap': the mapping is certain, but how well such a LoRA works on the larger model is to verify on Anima. A LoRA made for more blocks than the checkpoint is refused.

**When to use it.** Give it if you know which generation the LoRA was made for, especially if it only touches the first blocks: then the result does not depend on the guess.

**Reliability.** da verificare su Anima

### Output precision

*Command line:* `--precision`

**What it does.** The type of numbers the checkpoint is stored in.

**Typical effect.** Changes the type every tensor of the checkpoint is stored in. Rounding to bf16 or fp16 can swallow a small update: the summary prints the mean and the worst loss of the updates, an estimate of the numbers and not of the images. It is the same rounding ComfyUI and Krita do when they load a LoRA onto a bf16 model (probabile), so it is not a defect of the bake.

**When to use it.** Leave keep unless you have a reason. The summary tells how much is lost: it is information, not an invitation to change the type.

**Details.** Measured on the LoRA blb: in bf16 the part of an update smaller than the resolution of a weight is lost, 12% on average. fp32 helps only programs that run the model in fp32, such as ComfyUI with --fp32-unet; otherwise it doubles the file. Saving the bake in fp32 does not change the images in ComfyUI and Krita, which load Anima in bf16: the two files compared were equal to the bit after rounding (certo for those files; that the two programs load in bf16 is probabile); it only doubles the file.

**Reliability.** da verificare su Anima

**Values:**

- **keep** (certo): Default: every tensor keeps the type it has in the checkpoint.
- **fp32** (certo): Converts the result to fp32.
- **bf16** (certo): Converts the result to bf16; it can swallow a small update of the LoRA (see the summary).
- **fp16** (certo): Converts the result to fp16; it can swallow a small update of the LoRA (see the summary).
- **fp8** (da verificare su Anima): It loses detail and its effect on images is unverified.

### Keep the prefix of the checkpoint

*Command line:* `--keep-prefix`

**What it does.** Keeps the prefix of the tensor names of the checkpoint instead of writing net.

**Typical effect.** Without this option the result uses the prefix net. With it, the prefix of the checkpoint is kept (for example model.diffusion\_model.). The prefix net. is the one of the base v1.0 files and model.diffusion\_model. the one of the aesthetic v1.1 files; both loaded in the tools that were checked (probabile).

**When to use it.** Use it if the program you will use the file with expects the prefix of the checkpoint. Otherwise leave the default.

**Reliability.** probabile

### No file hashes

*Command line:* `--no-hash`

**What it does.** Does not compute the SHA-256 hash of the source files.

**Typical effect.** The run is faster: normally the hash of the checkpoint and of every LoRA is computed for the recipe, which reads every file once more. With this option the recipe records no hash.

**When to use it.** Use it only if you do not need to prove later which exact files were used.

**Reliability.** certo

### Folder for the text encoder part

*Command line:* `--te-dir`

**What it does.** A folder where the text encoder part of each LoRA is saved separately.

**Typical effect.** A checkpoint holds only the transformer, so the text encoder part of a LoRA (its lora\_te\_\* modules) cannot go into it and, with this field empty, is left out with a warning. With a folder here, for every LoRA that has such a part the app also writes FOLDER/\<name of the LoRA\>-te.safetensors, with only that part, copied exactly as it is (certo). The strength is NOT applied to it: you choose it when you load that file as a LoRA in the program that runs the text encoder. The folder must exist; existing files are never overwritten; two LoRAs whose names would give the same file are refused before anything is written.

**When to use it.** Use it if a LoRA also has a text encoder part and you want to keep it. These files are written before the checkpoint and removed again if the bake fails or is cancelled before the checkpoint is published. If it stops after that, both stay and the message says so.

**Reliability.** certo

### Output file

*Command line:* `--out`

**What it does.** The new checkpoint the result is written to.

**Typical effect.** The file must not exist: nothing is ever overwritten, and your source files are only read. The name must end in .safetensors and the folder must exist. The program first writes a file ending in .partial beside the destination and renames it only when everything is written, so a file with the final name is always complete.

**When to use it.** Always choose a new name. A .partial file left on disk is the leftover of a run that was killed (for example a power cut): it only takes space, and it is safe to delete when no other run is writing to that folder. While the field is empty, Browse... opens in the folder of the checkpoint (with no such file yet, where the system window was last).

**Reliability.** certo

### Checks only

*Command line:* `--check`

**What it does.** Runs all the checks and stops, without creating anything.

**Typical effect.** It shows what was understood and what was found, and the disk space needed against the free one. The Output file is still required, so a destination problem is reported too. The check writes nothing. The space estimate does not count the file headers or the overhead of the file system: leave some margin.

**When to use it.** Use it before a long run, to find a space or file problem right away.

**Reliability.** certo

<!-- end of the generated options -->

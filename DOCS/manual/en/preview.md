# Preview

Generate sample images and grids to see what a change does.

[User manual](index.md)

![The Preview page with a grid: the strength of a LoRA on the columns, the seed on the rows](../../images/preview.png)

## What it is for

The other pages measure the weights; this page shows images. It makes one image, a grid of
images, a block analysis of a LoRA, or a set of random merges, with your checkpoint and LoRAs.
Every image keeps its settings, and the [History](history.md) can bring them back.

Before the first image, open **Runtime and models...** (see [Runtime and models](runtime.md)):
the preview needs the text encoder and the VAE of Anima, and a graphics card.

## A first image, step by step

1. Choose the **Image** mode.
2. **Checkpoint**: the model. Add LoRAs if you want: their trigger words go before the prompt.
3. **Prompt**: what the image should show, for example `1girl, smile`.
4. **Check** says what would be used and how much memory it needs; **Start** makes the image.
   It appears in the page and is saved in the images folder shown at the top.

## The other modes

- **Grid**: up to three axes. For example the strength of a LoRA on **X** (0, 0.5, 1) and the
  seed on **Y** (1, 2) give the six images above. Other axes: steps, CFG, sampler, checkpoints,
  words of the prompt, the scale of some blocks.
- **Blocks**: which blocks of a LoRA matter for an image. It makes one image per group of
  blocks changed and ranks the groups by how much the image changes.
- **Explore**: a number of merges of your checkpoints with random weights per block, one image
  each. **Save this merge** sends the weights of an image you like to the [Merge](merge.md)
  page.

A long grid can be stopped; **Resume the grid** goes on from the images already made.

## Options

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### Image

#### Checkpoint

*Command line:* `--model`

**What it does.** The Anima checkpoint that makes the image (.safetensors, only read).

**Typical effect.** Its block count (28, 40 or 52) is read from the file, and each LoRA must be made for the same generation. The text encoder and the VAE are not in the checkpoint: they are the two models of Runtime and models. A checkpoint with the Semantic Connector (Anima-3.8B v1.1) is refused: it needs a text encoder the previews do not use. Anima-3.8B without the connector works, but it is also made for Qwen3.5 4B, which the app does not use: elsewhere, with that text encoder, it may follow the prompt better (probabile).

**When to use it.** Choose the checkpoint you want to see, for example the one you just merged or baked.

**Details.** Only names that end in .safetensors in lowercase are taken: rename a file that ends in .SAFETENSORS, since sd-scripts would open other names with the pickle loader. A name such as x-00001-of-00002.safetensors is refused, also as the first model of a temporary merge, since sd-scripts would take it for a part of a split model and load the other files too: rename the file.

**Reliability.** probabile

#### Temporary merge

*Command line:* `--merge`

**What it does.** Instead of a checkpoint, two or more checkpoints merged in memory while the model loads; the merged model is not saved.

**Typical effect.** It lets you see a merge without writing a file of 4 GB or more first. It takes 16 to 27 seconds more with two checkpoints of 28 blocks, and about 50 with one of 52 and one of 40 (few measures: probabile). With the standard memory profile it needs no more RAM than one model; with the lighter profiles it does. On the Preview page it comes from the Merge page (Try in the Preview) and is shown in the place of the Checkpoint field, with Use a checkpoint to go back; in the terminal two checkpoints take the place of the model.

**When to use it.** Use it to try a merge, then save the one you like with the Merge page.

**Details.** When the free RAM is enough for the image but not for the merge, nothing starts and the message says so: save the merge with the Merge page, then choose the saved file as the checkpoint. In the one real test the image of the temporary merge was the same, pixel for pixel, as the one made from the saved file (probabile: one test, two checkpoints of 28 blocks); if the merge could not be applied, the run stops with an error instead of making an image of the first model alone (certo). When the memory of the graphics card runs out and a lighter profile is tried, the merge is made again from the start. In the PNG the model is 'temporary merge of A + B', and the JSON of the app holds the file names of the sources with their SHA-256 (unless the hashes are skipped), the method and the weights: enough to make the merge again.

**Reliability.** probabile

#### Prompt

*Command line:* `--prompt`

**What it does.** What the image should show, up to 4000 characters.

**Typical effect.** Anima reads tag prompts well (for example: 1girl, smile, outdoors). The prompt that is really sent is shown under the fields: the trigger words of the LoRAs come first, and the prompt template, if you wrote one, goes around it.

**When to use it.** Always. Keep the most important words at the start.

**Reliability.** probabile

#### Negative prompt

*Command line:* `--negative`

**What it does.** What to keep out of the image (optional), up to 4000 characters.

**Typical effect.** The image is pushed away from these words as much as the CFG says; at a CFG of 1 the negative prompt does not count (probabile).

**When to use it.** Add what keeps coming out and you do not want, for example: lowres, blurry.

**Reliability.** probabile

#### Seed

*Command line:* `--seed`

**What it does.** The starting noise of the image: a whole number from 0 to 4294967295; empty means 42. Random seed puts a new one in the field.

**Typical effect.** The same seed with the same choices and files gives the same image on the same computer with the same memory profile (probabile); another seed gives another image. The noise is the one of ComfyUI: with the same model, text, size, steps, CFG, sampler and flow shift (in ComfyUI the simple scheduler) you get the image of ComfyUI and Krita, with small differences in the details; with ER-SDE a detail can change visibly, such as the expression, while Euler is closest (probabile: measured once per sampler, at 25 and 30 steps, on an NVIDIA card). ER-SDE images made with a version of the app older than this noise come out different with the same seed; Euler ones change little.

**When to use it.** Keep the seed when you compare a change (a strength, a LoRA, a merge); change it to see other images.

**Reliability.** probabile

#### Width

*Command line:* `--width`

**What it does.** The width of the image in pixels: a multiple of 32 from 256 to 4096 (Advanced mode, with the Custom size).

**Typical effect.** Larger images take more time and memory; the image is never made smaller to fit. Far from one megapixel Anima composes worse (probabile).

**When to use it.** Use one of the ready-made sizes unless you need another shape.

**Reliability.** probabile

#### Height

*Command line:* `--height`

**What it does.** The height of the image in pixels: a multiple of 32 from 256 to 4096 (Advanced mode, with the Custom size).

**Typical effect.** As for the width: larger takes more time and memory, and far from one megapixel Anima composes worse (probabile).

**When to use it.** Use one of the ready-made sizes unless you need another shape.

**Reliability.** probabile

#### Steps

*Command line:* `--steps`

**What it does.** How many times the image is refined, from 1 to 200; empty means 30.

**Typical effect.** More steps cost time in proportion and give less and less after about 30 (probabile).

**When to use it.** Lower it for quick tries, raise it a little for a final image.

**Reliability.** probabile

#### CFG

*Command line:* `--cfg`

**What it does.** How closely the image follows the prompt against the negative prompt, from 0 to 30; empty means 6.5.

**Typical effect.** Higher values follow the prompt more and can burn the colors; at 1 the negative prompt does not count and the image takes half the time (probabile).

**When to use it.** Raise it when the prompt is ignored, lower it when colors are too strong.

**Reliability.** probabile

#### Sampler

*Command line:* `--sampler`

**What it does.** How the noise is taken away at each step.

**Typical effect.** The image changes a little from one sampler to the other with the same seed.

**When to use it.** Keep the default. To compare with ComfyUI or Krita use the same sampler in both programs.

**Reliability.** probabile

**Values:**

- **er\_sde** (probabile): The default: it adds a little noise at each step and usually gives more detail. The noise is drawn on the graphics card, as in ComfyUI: on a card of another kind the same seed may give another image.
- **euler** (probabile): The simplest: it adds no noise during the steps, so it depends less on the graphics card; slightly softer images.

#### Flow shift

*Command line:* `--flow-shift`

**What it does.** How the noise is spread over the steps, above 0 and up to 20; empty means 3, the value Anima is used with.

**Typical effect.** Its effect on Anima images has not been measured.

**When to use it.** Change it only to experiment.

**Reliability.** da verificare su Anima

#### Image file

*Command line:* `--out`

**What it does.** The PNG to write (Advanced mode). Empty: the app names it MODEL\_sSEED\_DATE-TIME.png in the folder of the images of the settings, else in the default one (generated, in the data folder inside the folder of the app).

**Typical effect.** The file must be new: nothing is ever written over a file that exists. The image is written to a .partial file first and renamed when it is complete; a run that is cancelled removes its unfinished image.

**When to use it.** Leave it empty unless you want a name of your own. With a name of your own, Again with another seed stays off after the image: the file exists by then, and each new image needs a new name.

**Details.** When the name the app chooses is taken, -2, -3 and so on are added before .png. If a file with the name of the image appears while the image is being made, the finished image is neither deleted nor written over that file: it stays as NAME.png.partial and the message says where; rename it to a .png name to keep it.

**Reliability.** certo

#### Do not compute the hashes

*Command line:* `--no-hash`

**What it does.** Skips the SHA-256 of the checkpoint and of the LoRAs, written in the metadata of the image.

**Typical effect.** The image starts sooner, since the files are not read once more, and its metadata holds no hashes. The image itself is the same.

**When to use it.** Use it for many quick tries; leave it off for an image you keep.

**Reliability.** certo

#### Check

*Command line:* `--check`

**What it does.** Shows what would be used and stops: the checkpoint and its blocks, each LoRA, the text encoder and the VAE, the size and the values, and the memory profile for the memory free now.

**Typical effect.** Nothing is hashed, written or started. The memory is the free memory now: another program may take it before you start. If something is missing it says what to do.

**When to use it.** Before the first image, or when an image fails.

**Reliability.** certo

### Grid

#### X: what changes along the columns

*Command line:* `--x`

**What it does.** What changes from one column to the next, and its values separated by commas, such as the seed 1,2,3. Each combination of the values of X, Y and Z is one image. Random seeds puts up to 20 different seeds in the values.

**Typical effect.** The names are: seed, steps, CFG, sampler, prompt (search and replace: the first value must be in the prompt, and each image has that text replaced by its value), and the strength of each LoRA; in Advanced mode also flow shift, checkpoint (files chosen with Add checkpoints...; a path with a comma cannot be used, since the command reads a comma as the end of a value) and the scale of some blocks; with a temporary merge the checkpoint axis gives way to the weight (the global weight of the merge), the method and the preset of the merge. The weight axis takes the place of every weight of the merge: the weights of the Merge page are not used in that grid, and the page says so; the preset axis replaces a preset, not written or random weights, keeps the lower and upper value of the Merge page and cannot go with the weight axis; a method axis needs methods that take the models of the merge. A change of seed, steps, CFG, sampler, flow shift or prompt costs no model load; a change of strength, checkpoint, scale, weight, method or preset costs one load per value, except the scale 1, which is the LoRA as it is.

**When to use it.** Start with X alone, for example four random seeds, then add Y to compare two things at once.

**Details.** A value cannot be given twice on an axis, not even written in another way, such as 4 and 4.0, and a comma cannot be inside a value. Values outside the limits of an image are refused before the start, with the name of the value.

**Reliability.** certo

#### Y: what changes along the rows

*Command line:* `--y`

**What it does.** What changes from one row to the next, with its values, as for X. Not used leaves it out.

**Typical effect.** The images are the combinations of X and Y: three values on X and four on Y make 12 images.

**When to use it.** To see how two things work together, such as the strength of a LoRA against the CFG.

**Reliability.** certo

#### Z: one sheet for each value

*Command line:* `--z`

**What it does.** A third thing that changes, with its values, as for X. Y must be used before Z.

**Typical effect.** Each value of Z gets a sheet of its own, with the X and Y of that value.

**When to use it.** Rarely: three axes multiply the images quickly.

**Reliability.** certo

#### Blocks of the scale axis

*Command line:* `--scale-blocks`

**What it does.** With the scale axis: the blocks of the LoRA it scales, as blocks and ranges such as 12-15 or 8-11,16-19. The whole list is one selection, scaled together; the values of the axis are the scales, such as 0,0.5,1.

**Typical effect.** Only the main blocks of the transformer are scaled: the other parts of the LoRA stay at full strength, so 0 does not remove the whole LoRA. What the command does is certain; how much a scaled block changes a real Anima image is da verificare su Anima.

**When to use it.** To see what some blocks of a LoRA do, comparing them at 0, half and full strength.

**Details.** At most 256 items, with blocks from 0 to 255. Refused before the start, each with what to do: the scale axis together with the checkpoint axis, since the blocks of a LoRA depend on the model; blocks past the end of the model or where the LoRA has no weights, since the image would be the same as the unscaled one; the same LoRA given twice; a strength of 0 on the LoRA scaled.

**Reliability.** da verificare su Anima

#### LoRA of the scale axis

*Command line:* `--scale-lora`

**What it does.** Which LoRA of the list the scale axis scales, counting from 1.

**Typical effect.** The other LoRAs stay as they are in every image.

**When to use it.** Choose the LoRA you study.

**Reliability.** certo

#### Check

*Command line:* `--check`

**What it does.** Shows the axes, the number of images, the model loads, an estimate of the time, the folder and the memory profile, then stops.

**Typical effect.** Nothing is hashed, written or started. The estimate is not a promise: another card or memory profile changes it.

**When to use it.** Before a large grid, to see how long it may take.

**Reliability.** certo

### Blocks

#### Groups

*Command line:* `--groups`

**What it does.** In how many runs of consecutive blocks the blocks the LoRA has weights in are split, as even as possible, one image each (default 4, at most 98).

**Typical effect.** More groups say more precisely where the LoRA works, but each group is one more image, and each image loads the model again.

**When to use it.** Start with 4; then split the group that matters most with a list of blocks in Advanced mode.

**Reliability.** certo

#### Value

*Command line:* `--value`

**What it does.** What the blocks of each group are multiplied by, from -10 to 10: 0 removes them (the default), 0.5 halves them, a negative value subtracts them. 1 would change nothing and is refused.

**Typical effect.** It multiplies the lora\_up weights of those blocks, which is like a strength of their own for them in the way sd-scripts applies a LoRA (probabile; the match with other programs is da verificare su Anima).

**When to use it.** Keep 0 to see what each group does; try 0.5 to see a softer change.

**Reliability.** da verificare su Anima

#### Blocks to try

*Command line:* `--blocks`

**What it does.** Instead of the groups (Advanced mode): your own blocks, as blocks and ranges such as 0-10,18-27; each item makes one image.

**Typical effect.** Blocks of an item the LoRA has no weights in are left out; an item with none of them, or past the last block, is refused before anything starts. Only the main blocks of the transformer are scaled: the other parts of the LoRA stay at full strength.

**When to use it.** After a first analysis with groups, to look closer at the group that mattered.

**Reliability.** certo

#### Check

*Command line:* `--check`

**What it does.** Shows the groups of blocks, the number of images, the model loads, an estimate of the time, the folder and the memory profile, then stops.

**Typical effect.** Nothing is hashed, written or started. The estimate is not a promise.

**When to use it.** Before the analysis, to see the groups and how long it may take.

**Reliability.** certo

### Explore

#### Checkpoints to merge

*Command line:* `--merge`

**What it does.** The checkpoints merged in every try, in the order of their roles (A first), chosen with Add checkpoints...: 2 or 3 on the page, as many as the Merge page holds. The Checkpoint field of the form is not used in this mode.

**Typical effect.** Each try merges them in memory with its own random weights and makes one image; nothing is saved until you save the merge you like on the Merge page.

**When to use it.** Add the checkpoints you want to mix, the one you start from first.

**Reliability.** certo

#### Method of the merge

*Command line:* `--method`

**What it does.** How the checkpoints are combined: the methods of the Merge page (three in Simple mode, all in Advanced mode).

**Typical effect.** With the automatic methods (Model Stock, cosine) the random weights scale the automatic result of each block (probabile). What each method does on Anima is da verificare su Anima: see the cards of the Merge page.

**When to use it.** Keep weighted\_sum to start: it is the easiest to read.

**Reliability.** da verificare su Anima

#### Lowest weight

*Command line:* `--low`

**What it does.** The lowest weight a block can get, from -10 to 10 (default 0). For weighted\_sum it is the share of the second model in that block.

**Typical effect.** Between 0 and 1 is the usual range; outside it the merge goes beyond the models, and the image often breaks (probabile).

**When to use it.** Raise it, for example to 0.3, to keep some of the second model in every block.

**Reliability.** probabile

#### Highest weight

*Command line:* `--high`

**What it does.** The highest weight a block can get, from -10 to 10 (default 1), not below the lowest.

**Typical effect.** Between 0 and 1 is the usual range; outside it the merge goes beyond the models, and the image often breaks (probabile).

**When to use it.** Lower it, for example to 0.7, to keep some of the first model in every block.

**Reliability.** probabile

#### Tries

*Command line:* `--count`

**What it does.** How many merges are tried, one image each: from 1 to 100 (default 8).

**Typical effect.** Each try makes its merge and loads the model again, about 40 s for the merge and 10 s for the load on an RTX 3060, then the steps (probabile). 8 to 12 is a good first try.

**When to use it.** Start with 8; repeat with a new explore seed for more.

**Reliability.** probabile

#### Explore seed

*Command line:* `--explore-seed`

**What it does.** The number the random weights of every try come from. New seed puts a new one in the field; an empty field gets one at Start, which stays in the field.

**Typical effect.** The same explore seed with the same checkpoints, method, bounds and tries gives the same merges, so a run can be repeated; a larger number of tries keeps the first ones. It is not the seed of the images: that is the Seed field.

**When to use it.** Keep it to repeat or resume a run; press New seed to try other merges.

**Reliability.** certo

#### Blocks only the larger model has

*Command line:* `--new-blocks`

**What it does.** With checkpoints of different generations (Advanced mode): keep\_a keeps the values of A, from\_source blends them with the block they were copied from.

**Typical effect.** The same as on the Merge page; from\_source is da verificare su Anima.

**When to use it.** Keep keep\_a unless you merge generations.

**Reliability.** da verificare su Anima

#### Check

*Command line:* `--check`

**What it does.** Shows the merges, the explore seed, the number of images, the model loads, an estimate of the time, the folder and the memory profile, then stops.

**Typical effect.** Nothing is hashed, written or started. The estimate is not a promise.

**When to use it.** Before a long exploration, to see how long it may take.

**Reliability.** certo

<!-- end of the generated options -->

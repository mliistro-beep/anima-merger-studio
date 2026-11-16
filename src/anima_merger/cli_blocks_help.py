"""The help of `blocks`: plain words, with the reliability label of each claim (certo / probabile /
da verificare su Anima). Only strings: building the help never loads torch."""

BLOCKS_SUMMARY = "find which blocks of a LoRA matter: one image with each group of blocks changed"

_TEXT = """\
Find which blocks of a LoRA matter for an image. With one seed and one prompt it makes: a
reference image (the LoRA at its strength on every block), one image for each group of blocks in
which the LoRA is scaled to a value (--value, default 0: those blocks are removed), and one image
with the LoRA off. Comparing them shows where the LoRA does its work: if removing a group of blocks
changes the image as much as removing the whole LoRA, that group carries the effect; if the image
does not change, the group does little for this prompt (probabile: it depends on the prompt and
the seed, so try a few of each; da verificare su Anima which blocks carry style and which carry
content, as that is not settled for this model).

The images are made like those of 'anima-merger grid' (it is a grid with one row), in the folder
given with --out: cell_NN.png, grid.json, a lock, resume and a sheet.jpg that labels each cell
('ref', 'blocks 0-6 @0', ..., 'off'). Every option of 'anima-merger generate' that makes sense
here is accepted (--model, --prompt, --negative, --lora and --strength, --width, --height,
--steps, --cfg, --seed, --sampler, --flow-shift, --no-hash, --check); read 'anima-merger generate
--help' for each. There is no --merge: the analysis works on one checkpoint.

The LoRA. The first --lora is the one analysed, at its --strength (the reference uses it as it
is). Any other --lora is kept, at its own strength, in every cell, also the one with the analysed
LoRA off (certo). The LoRA must be made for the generation of the checkpoint, as in 'generate'.

--value V. The multiplier applied to the chosen blocks, between -10 and 10. The effective strength
of those blocks is strength x V: 0 removes them, 0.5 halves them, 1 changes nothing, a negative
value subtracts them. It is applied by multiplying the 'lora_up' weights of the blocks, which is
the same as a strength of its own for them in the way sd-scripts applies a LoRA (probabile; the
numbers are checked, but the match with other programs is da verificare su Anima).

Which blocks. Only the main blocks of the transformer (numbered from 0) are scaled. The other
parts of the model that a LoRA can have weights in (the adapter, the embedders and the final
layer) are never scaled and stay at the full strength in every cell, so a cell at value 0 is not
the same as the LoRA off: 'off' removes the whole LoRA, those parts too (certo for what the
command does; da verificare su Anima how much those parts matter).

--groups N. The blocks the LoRA has weights in are split into N runs of consecutive blocks, as even
as possible (default 4), one cell each. The number of blocks comes from the files, not from a
fixed list (certo). N cannot be more than the blocks the LoRA has weights in.

--blocks LIST. Instead of groups: your own blocks, such as 0-10,18-27 or 3,5-7. Each item makes
one cell. Blocks of an item that the LoRA has no weights in are left out of that cell; an item
with none of them, or past the last block of the model, is refused before anything starts,
because the cell would be the same as the reference (certo).

Cost. Each cell loads the model again, because the LoRA is fused into the weights while it loads
(certo). The command prints the number of loads and an estimate of the time before it starts, like
'grid'. At most 100 cells in all, counting the reference and the LoRA off.

Safety. If the scale cannot be applied (for example the LoRA has no weights in a chosen block) the
run stops with an error: it never gives you the unscaled image as if it were the scaled one
(certo). Nothing is overwritten, and --check shows the plan without starting anything.

Scores. When every cell is written the command compares each cell with the reference, pixel by
pixel on the three colour channels (0 to 255), and writes:
  - diff_NN.png, one for each cell but the reference: the difference from the reference in
    grey, amplified 4 times (black is no difference, white is a difference of 64 or more);
  - blocks.csv: for each cell its number, label, blocks, value, mean_diff (the mean absolute
    difference), changed_pct (the percentage of pixels where a channel differs by more than 8,
    which leaves out the small noise) and share_of_effect (a fraction: 1 is the whole effect);
  - on the sheet, under each cell, its difference image and its scores (a row of more than 4
    cells is wrapped into rows of 4);
  - in the terminal, the groups ranked by the share of the effect of the LoRA that each makes.
The share is the mean difference of the cell over the mean difference of the LoRA off, both from
the reference: 100% means that scaling those blocks changes the image as much as removing the
whole LoRA, 10% means a tenth of it. It is not known when the LoRA off is the same image as the
reference (the LoRA changed nothing here); the groups are then not ranked (certo for the
arithmetic; probabile as a guide to which blocks matter, since it is one seed and one prompt, and
the differences of two images are not the same as how good they look; da verificare su Anima
what each group of blocks does). The differences need Pillow, which the runtime has.

Run the same command on a folder whose cells are all written and nothing is generated and no
model is loaded: the scores, the difference images, blocks.csv and the sheet are made again from
the cells. Only files that this app made are replaced; a file of yours with one of these names
is kept and the command says so (certo).
"""

BLOCKS_EXIT_CODES = """\
exit codes:
  0    every cell was written (also when all of them were already there); with --check, the
       cells could be made
  1    an input, a model, the folder or the runtime is not valid, the memory is not enough, or
       the generation failed; the cells already written stay and the message says how to resume
  2    wrong command line (no --lora, --groups with --blocks, a value outside its limits, a list
       of blocks that is not written as 0-10,18-27, more than 100 cells, more groups than the
       LoRA has blocks)
  130  cancelled (Ctrl+C, a closed terminal or a 'kill'); the written cells stay
  141  the program reading the output (for example 'head') closed it early
"""


def blocks_description() -> str:
    return _TEXT

"""The help of `explore`: plain words, with the reliability label of each claim (certo / probabile /
da verificare su Anima). Only strings: building the help never loads torch."""

EXPLORE_SUMMARY = "roll the dice: N merges with random weights per block, one image each"

_TEXT = """\
Roll the dice on the weights of a merge. You give the checkpoints (--merge A B ...), a prompt and
how many tries (--count, default 8). The command makes that many temporary merges, each with its
own random weight for every block of the transformer, and one image from each, all with the same
prompt and the same image seed (--seed). You look at the sheet, keep the merge you like, and the
command prints the line that saves exactly that merge to a file. Nothing is saved until you run
that line (certo).

It is a way to look around, not to be exact: the random weights are drawn between --low and --high
(default 0 and 1) with the same algorithm as 'anima-merger merge --random-seed N --low X --high X'
(certo), so the merge that is saved is the one that was previewed. The same prompt and image seed
in every cell mean that what differs between two images is the weights (probabile: one image per
merge says little about the merge in general, so try another --seed with the ones you like before
you trust it).

The images are made like those of 'anima-merger grid' (it is a grid with one row), in the folder
given with --out: cell_NN.png, grid.json, a lock, resume and a sheet.jpg that labels each cell
with its weight seed ('wseed 12345'; a row of more than 4 cells is wrapped). Every option of
'anima-merger generate --merge' that makes sense here is accepted (--prompt, --negative, --lora and
--strength, --width, --height, --steps, --cfg, --seed, --sampler, --flow-shift, --new-blocks,
--no-hash, --check); read 'anima-merger generate --help' for each. --method is that of
'anima-merger merge' (default weighted_sum); with the automatic methods the random weights scale
the automatic result of each block (probabile). --weights, --preset and --random-seed are not
accepted: they fix the weights, and here each cell draws its own.

Reproducibility. Every cell has a weight seed, the number in its label. The weight seeds come
from the explore seed: --explore-seed S (default: a new random one, printed at the start so you
can repeat the run). The seeds are drawn with Python's random.Random(S) (never the global
generator): randrange(1000000) one after the other, skipping a value already drawn. The same S
gives the same seeds, so the same merges; a larger --count with the same S keeps the first ones
(certo). The same merge, prompt, image seed, LoRAs and sizes give the same image on the same
machine; another card or program version can change it a little (probabile).

How to keep a result. When every cell is written, the command prints, for each cell, the exact
'anima-merger merge ...' line that saves its merge (with --random-seed N --low X --high X and the
precision the preview used), with a file name you can change (--out), and writes the same lines to
explore.txt in the folder. The paths are quoted so you can paste them in a shell. Run the line of
the cell you like; the saved model is the merge of that image (certo for the weights; the image
you get from the saved file can differ slightly from the preview if you load it at another
precision, da verificare su Anima).

--low X, --high X. The lowest and the highest weight a block can get (defaults 0 and 1). What a
weight means depends on the method (for weighted_sum it is the share of the second model in that
block; see 'anima-merger merge --help'). Between 0 and 1 is the usual range; outside it the merge
goes beyond the models, and the image often breaks (probabile). --low cannot be above --high, and
both must be between -10 and 10 like any weight of 'merge'.

Cost. Each cell loads the model again and makes the merge while it loads, because its weights
differ: about 40 s for the merge and 10 s for the load on an RTX 3060, then the steps of the image
(probabile; your card and the memory profile change it). The command prints the number of loads
and an estimate before it starts, like 'grid'. At most 100 cells; 8 to 12 is a good first try.

Resume. Run the same command with the same --explore-seed and the same --count and --out on a
folder that has some cells: the written ones are skipped. A different explore seed, count, prompt,
method, bounds or file is a different run and is refused (nothing is overwritten): a finished run
cannot be extended with a larger --count, so use a new --out for more tries (the first weight seeds
are the same, certo). Ctrl+C stops it and keeps the written cells.
On a folder whose cells are all written no model is loaded: the sheet and explore.txt are made
again, and only files that this app made are replaced (certo). --check shows the plan without
starting anything.
"""

EXPLORE_EXIT_CODES = """\
exit codes:
  0    every cell was written (also when all of them were already there); with --check, the
       cells could be made
  1    an input, a model, the folder or the runtime is not valid, the memory is not enough, or
       the generation failed; the cells already written stay and the message says how to resume
  2    wrong command line (fewer than two models, --count outside 1 to 100, --low above --high
       or outside the limits of a weight, --weights, --preset or --random-seed given)
  130  cancelled (Ctrl+C, a closed terminal or a 'kill'); the written cells stay
  141  the program reading the output (for example 'head') closed it early
"""


def explore_description() -> str:
    return _TEXT

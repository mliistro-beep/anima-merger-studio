"""The help of `grid`: plain words, with the reliability label of each claim (certo / probabile /
da verificare su Anima). Only strings: building the help never loads torch."""

GRID_SUMMARY = "make a grid of images, one cell for each combination of values of up to three axes"

_TEXT = """\
Make a grid of images: the same picture made again and again while one, two or three things
change, so that you can compare the results side by side. Each image (a cell) is a PNG in a folder
and holds in its own metadata everything needed to make it again with 'anima-merger generate'
(certo). The base options are those of 'anima-merger generate' (--model or --merge, --prompt,
--negative, --lora and --strength, --width, --height, --steps, --cfg, --seed, --sampler,
--flow-shift, --no-hash, --check); read 'anima-merger generate --help' for what each one means.
The sheet image with the axis labels and the queue of several grids are not here yet (they come
later); for now the result is the folder of the cells and its grid.json.

The axes. --x, --y and --z each give one axis as NAME=VALUE1,VALUE2,... The cells are all the
combinations: two axes of 3 and 4 values make 12 images. Give --x first, then --y, then --z.
Values are separated by commas, so a value that holds a comma is not supported (a prompt text with
a comma cannot be a value). Each axis has at least one value, a value is not repeated, the same
name cannot be on two axes, and a grid has at most 100 cells: the error says how many it would
have. The names:
  seed         the starting noise, whole numbers from 0: the same prompt with other noise.
  steps        sampling steps, 1 to 200: shows where more steps stop helping (probabile).
  cfg          how closely the prompt is followed, 0 to 30.
  sampler      er_sde or euler.
  flow_shift   how the noise is spread over the steps, above 0 to 20 (da verificare su Anima).
  prompt       search and replace, as in AUTOMATIC1111 'Prompt S/R': the FIRST value must be in
               --prompt, and every cell is the prompt with that text replaced by its value (the
               first value gives the prompt as written). Example: --prompt "a red dress"
               --x prompt=red,blue,green. If the first value is not in the prompt, nothing starts.
  strengthN    the strength of the N-th --lora, counting from 1: strength1=0.4,0.8,1.2 changes
               the first one. There must be at least N --lora. The usual way to find how much of a
               LoRA is too much.
  weight       with --merge only: the global weight of the merge, as plain numbers like
               weight=0.3,0.5,0.7; each one becomes --weights global=VALUE. It replaces
               --weights, --preset and --random-seed, which must not be given.
  method       with --merge only: the merge method (the values are checked against the number of
               models given, as 'merge' does).
  preset       with --merge only: the shape of the weights over the blocks (not with --weights or
               --random-seed).
  model        with --model only: a list of checkpoint files, each checked like --model, and the
               LoRAs are checked against each one.
Values outside the limits of 'generate' are refused before anything starts, naming the value.

What it costs, and how the time is saved (probabile). One run makes the whole grid in a single
process: the text encoder reads all the distinct prompts once, then the cells that need the same
model (the same checkpoint or merge, with the same LoRAs and strengths: sd-scripts fuses the LoRAs
into the weights while it loads) are made one after the other with the model loaded once. A
change of seed, steps, cfg, sampler, flow shift or prompt costs no reload; a change of a strength,
a weight, a method, a preset or a model costs one load per value. Before starting the command
prints the axes, the number of cells, the number of model loads and an ESTIMATE of the time, from
about 10 seconds per load and 2 seconds per step at 1024x1024 on an RTX 3060, scaled by the pixels;
a merge adds about 40 seconds to each load (probabile; another card or a lighter memory profile
change it). The estimate is not a promise.

Memory. The memory profile is chosen once, for the heaviest cell (the largest image, the model with
most blocks, with the merge if there is one), and is used for the whole grid; the latents of the
cells wait on the CPU and are counted in the RAM. If the GPU memory runs out the script goes to the
next, lighter profile for the rest of the work and redoes only the cells not yet written
(see 'generate' for the profiles).

The folder. --out DIR is the folder of the grid. Without it a new folder grid_MODEL_DATE-TIME is
made in the folder of the images of the settings, else in the 'generated' folder of the data
folder. Cells are named cell_X-Y[-Z].png with the position on each axis from 01, for example
cell_01-03.png, and the same definition always gives the same names. grid.json holds the
definition (file names, never folders), the model files (resolved path, size and time of each) and
the list of the cells with their values. An image is
never written over a file that exists (certo).

Resume. Run the same command with --out on the folder of a grid that stopped, and the cells whose
PNG is already there are skipped and the rest are made. Without --out the default folder is new
each time, so nothing would be resumed: the message of a stopped run then gives the folder to pass
with --out. A folder with another definition, or whose model files are not the same files any
more (another path, size or time), is refused, with the advice to choose another folder or to put
the same file back; nothing in it is changed. An image is written after its group of cells is
sampled, so if the run stops while a group is being sampled the cells of that group, not yet
written, are lost and made again at the next run; the written ones stay. Ctrl+C (a closed terminal
or a 'kill' too) stops the script, removes the unfinished image of this run (never a finished
one) and exits with 130; the message says how many cells are done and how to resume. A cell that
stays as NAME.png.partial because its name was taken
meanwhile is kept, never deleted, and the message says where.

--check shows the axes, the number of cells, the loads, the estimate, the folder (new or
resumed, with how many cells are done) and the memory profile for the heaviest cell, then stops:
nothing is hashed, written or started. The exit code says whether the grid could be made.
"""

GRID_EXIT_CODES = """\
exit codes:
  0    every cell was written (also when all of them were already there); with --check, the
       grid could be made
  1    an input, a model, the folder or the runtime is not valid, the memory is not enough, or
       the generation failed; the cells already written stay, the message says how many and
       how to resume (the same command with --out FOLDER; the folder is named when it was the
       default one, which is new each time)
  2    wrong command line (an axis that is not written as NAME=VALUES, a name that is unknown or
       given twice, more than 100 cells, an axis that needs --merge or --model, a prompt that
       does not hold the first value of a prompt axis), or a value outside its limits
  130  cancelled (Ctrl+C, a closed terminal or a 'kill'); the written cells stay and the same
       command with --out resumes
  141  the program reading the output (for example 'head') closed it early
"""


def grid_description() -> str:
    return _TEXT

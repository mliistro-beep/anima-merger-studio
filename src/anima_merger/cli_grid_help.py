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
At the end it also makes a summary sheet, and several grids can be run from a file (--queue, at
the end of this text).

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
  scale        the scale of some blocks of one LoRA: scale=0,0.5,1 gives each of those blocks that
               value (0 removes them, 0.5 halves them, 1 leaves them as they are, a negative value
               subtracts them), numbers from -10 to 10. It needs --scale-blocks (below), and it
               cannot be used with a model axis. See 'The scale of some blocks'.
Values outside the limits of 'generate' are refused before anything starts, naming the value.

The scale of some blocks. A LoRA has one strength for the whole file; the scale axis lets you
change it for some blocks only, to see what those blocks do. Two fixed options go with the axis:
--scale-blocks LIST says which blocks, written like the --blocks of 'anima-merger blocks' (blocks
and ranges such as 12-15 or 8-11,16-19), but the whole list is ONE selection that is scaled
together, not one cell for each item; --scale-lora N says which --lora is scaled, counting from 1
(default 1, the first). Example: --x scale=0,0.5,1 --scale-blocks 12-15 --y strength1=0.8,1 makes
the first LoRA at 0, half and the full strength on blocks 12 to 15, each at two strengths. Only
the main blocks of the transformer are scaled: the other parts a LoRA can have weights in (the
adapter, the embedders and the final layer) stay at the full strength in every cell, so a value
of 0 does not remove the whole LoRA (certo for what the command does; da verificare su Anima how
much those parts matter). The label of a column says the blocks really scaled (the
blocks of the list the LoRA has weights in) and the value, for example 'blocks 12-15 x0.5'; the
same is in the metadata of each image (certo). A value of exactly 1 is the LoRA as it is, the
reference column: that cell has no scale at all and loads the model like any unscaled cell. Each
other value is one model load. Errors, before anything starts: the axis without --scale-blocks or
the reverse, a --scale-lora that is not one of the --lora, blocks past the end of the model or
blocks the LoRA has no weights in (it would be the same image as the unscaled one), the LoRA given
twice, a strength of 0 on the scaled LoRA (it is not applied, so there is nothing to scale), and
the scale axis with a model axis (the blocks a LoRA has weights in depend on the model). It can be
used with --merge and the weight, method and preset axes. Whether the scale gives the same image
as a LoRA made with that strength on those blocks is checked by the script, which stops with an
error when it cannot apply the scale (probabile); how a scaled block changes a real Anima image
is da verificare su Anima.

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
made in the folder of the images of the settings, else in the folder
'generated' of the data folder, inside the folder of the app when it is started with
launcher.py or when the variable ANIMA_MERGER_DATA_DIR is set ('Anima Merger Studio' among your
pictures for a development install).
Cells are named cell_X-Y[-Z].png with the position on each axis from 01, for example
cell_01-03.png, and the same definition always gives the same names. grid.json holds the
definition (file names, never folders), the model files (resolved path, size and time of each) and
the list of the cells with their values. An image is
never written over a file that exists (certo). While a run works in the folder it holds a file
grid.lock (its PID and host name), so a second run on the same folder is refused at once instead
of making the same cells again: wait for the first or stop it (certo); a lock left by a run that
died is replaced, and a lock that cannot be read is refused with the file named, so remove it if no
other run is active.

Resume. Run the same command with --out on the folder of a grid that stopped, and the cells whose
PNG is already there are skipped and the rest are made. Without --out the default folder is new
each time, so nothing would be resumed: the message of a stopped run then gives the folder to pass
with --out. A folder with another definition, or whose model files are not the same files any
more (another path, size or time), is refused, with the advice to choose another folder or to put
the same file back; nothing in it is changed. So is a folder that still misses
images and was begun with an older version of the app, which drew another noise (the same seed
gives another image now). An image is written after its group of cells is
sampled, so if the run stops while a group is being sampled the cells of that group, not yet
written, are lost and made again at the next run; the written ones stay. Ctrl+C (a closed terminal
or a 'kill' too) stops the script, removes the unfinished image of this run (never a finished
one) and exits with 130; the message says how many cells are done and how to resume. A cell that
stays as NAME.png.partial because its name was taken
meanwhile is kept, never deleted, and the message says where.

The sheet. When every cell is written the command makes one picture that shows them all, in the
folder of the grid, so you can compare the results at a glance. It is a JPEG, sheet.jpg (quality
90, certo), with each cell shrunk to 512 pixels on its longer side. The x values go across the
columns and the y values down the rows, each labelled 'name = value' (a model shows its file name);
a line above them gives the base values that are not on an axis: the model, the seed, the steps,
the cfg, the sampler and the size. A sheet with only an x axis (no y axis) is wrapped at 4
columns: the next cells go on a new row of the picture, each part with its own labels over its
cells, so that a long list of values stays readable (this is also how the sheet of 'blocks'
looks). A text too long for its place ends with '...'. With a z axis
there is one sheet for each z value, sheet_z01.jpg, sheet_z02.jpg and so on (the numbers are
padded like those of the cells), and each says its z value in its header. A cell that is not in
the folder, or cannot be read, is a grey box that says 'missing' (or 'unreadable'). The sheet is
drawn by the runtime (Pillow, which is part of it): the font is Pillow's built-in one, so the
letters are small and plain (probabile that you will want a larger picture for a presentation: the
cells themselves are full size). It is written as sheet.jpg.partial and given its name when it is
complete, and the command replaces only a sheet this app made before: a file of yours called
sheet.jpg (or a folder, or a link) is never replaced, and the message says to move it.

To build the sheet again, run the same command on the folder of a grid whose cells are all written
(the same --out and values). The command then builds the sheet again without loading any model:
it only draws it, in a few seconds (certo, it does not need the GPU), and prints the path of each
sheet after the 'Grid written' line. If the cells are written but the sheet failed (for example
the disk was full), the message says so and the same command builds it.

--check shows the axes, the number of cells, the loads, the estimate, the folder (new or
resumed, with how many cells are done) and the memory profile for the heaviest cell, then stops:
nothing is hashed, written or started. The exit code says whether the grid could be made.

The queue. 'grid --queue FILE [FILE ...]' runs one grid after the other from files, for work you
leave running (for example overnight). Each line of a file is one grid, written as the options of
this command without the words 'anima-merger grid', split as a shell splits it (quotes group
words). Blank lines and # comments are ignored (a # outside quotes starts a comment). Every line
needs its own --out folder. Example:

  # my two grids
  --model /models/anima.safetensors --prompt "a red cat" --x seed=1,2,3 --out /grids/seeds
  --merge /m/a.safetensors /m/b.safetensors --prompt "a cat" --x weight=0.3,0.5 --out /grids/mix

Limits: at most 50 grids in all the files given, and a file of at most 1 MiB, a plain text file
in UTF-8 (a link or a folder is refused; a line with a control or invisible character is refused).
Only --check and --no-hash can be given with --queue (the rest is in the lines; --no-hash applies
to all of them).

Before anything starts every line is read and planned with the checks of --check: any problem is
listed with the name of the file and the number of the line, and nothing is run. The command prints
a short line for each grid, and the estimated time of the whole queue (probabile, the sum of the
estimates of the grids). With --check it stops there. Then the grids run one at a time, in order,
each as a grid of its own (the same cells, the same sheet). A grid that fails does not stop the
next one. At the end a list says for each grid: done, incomplete (some cells are written) or failed
(none is). Ctrl+C stops the whole queue: the written cells stay, and the same command resumes it,
because a grid that is already complete is skipped at once (its sheet is built again only if it is
missing). Two lines cannot share a folder.

"""

GRID_EXIT_CODES = """\
exit codes:
  0    every cell was written (also when all of them were already there); with --check, the
       grid could be made
  1    an input, a model, the folder or the runtime is not valid, the memory is not enough, or
       the generation failed; the cells already written stay, the message says how many and
       how to resume (the same command with --out FOLDER; the folder is named when it was the
       default one, which is new each time). With --queue: a line has a problem the checks
       found (nothing was started), or at least one grid is not complete (the list at the end
       says which, and the others were still run)
  2    wrong command line (an axis that is not written as NAME=VALUES, a name that is unknown or
       given twice, more than 100 cells, an axis that needs --merge or --model, a prompt that
       does not hold the first value of a prompt axis), or a value outside its limits; with
       --queue also a queue file or a line of it that cannot be used (it names the file and the
       line)
  130  cancelled (Ctrl+C, a closed terminal or a 'kill'); the written cells stay and the same
       command with --out resumes (with --queue, the whole queue is stopped and the same
       command resumes it)
  141  the program reading the output (for example 'head') closed it early
"""


def grid_description() -> str:
    return _TEXT

"""The help of `generate`: plain words, with the reliability label of each claim (certo /
probabile / da verificare su Anima). Only strings and the method table of `merge`: building the
help never loads torch."""

from anima_merger.cli_help import methods_block

GENERATE_SUMMARY = "make one image with a checkpoint (and LoRAs), fitted to the free GPU memory"

_TEXT = """\
Make one image with an Anima checkpoint and, if you want, LoRAs, and save it as a PNG. The
checkpoint is the one you give with --model, or a temporary merge of checkpoints (see below) given
with --merge instead of --model; the text encoder and the VAE are the two files
linked or downloaded with 'anima-merger models'. Your files are only read, and the image is
never written over a file that exists (certo).

A checkpoint with the Semantic Connector (Anima-3.8B v1.1) is refused, as --model or as model A of
--merge: it also needs the Qwen3.5 4B text encoder, which this command does not load (certo). Use
Anima-3.8B without the connector here, or ComfyUI or Forge with the extension for Anima-3.8B.

Before the first image the runtime must be installed ('anima-merger setup') and the two models
ready ('anima-merger models'): if not, the command stops at once and says which command to run.
The runtime keeps its own copy of the app; at the same version a change made to the source of the
app is not noticed, so after changing it run 'anima-merger setup --reinstall-app'.

Temporary merge (--merge A B [C ...], used instead of --model; exactly one of the two is
required). The checkpoints are merged in memory while the model loads, one tensor at a time, and
the image is made with the result. Use it to try a merge, a method or the weights of a block
without writing a file of 4 GB or more first. The merged model is not saved (certo): if you like
the image, the command prints the ready 'anima-merger merge ... --out MERGED.safetensors' line
that makes the same model as a file (before the image and again after it); change MERGED to a
name of your choice. The merge is the one of 'anima-merger merge', with the same options and
meanings (--method, --weights or --preset or --random-seed, --low, --high, --new-blocks; they
need --merge and are a usage error without it). There is no --precision, --prefix or merge --out:
the model is loaded in bf16 anyway, and --out is the image. The same checks as 'merge' run before
anything starts: an error stops the run (exit 1) and a warning is printed with its label; model A,
the first, must be the one with the most blocks, and the LoRAs are checked against the block
count of A. Your checkpoints are only read, and the command stops with a message if one of them
changes while it loads. The image of a merge made this way was the same, pixel for pixel, as the
image made from the saved file, in the one test made on two checkpoints of 28 blocks (probabile).
  Cost. It takes 16 to 27 seconds more with two checkpoints of 28 blocks, and about 50 with one of
  52 and one of 40 (few measures: probabile). With the standard memory profile it needs no more
  RAM than one model; the lighter profiles keep the model in RAM and need about 1 GB more at 28
  blocks, in proportion for more blocks (da verificare su Anima). The cosine methods read
  the sources once more, which takes longer. --check shows the RAM with the merge. If the free
  RAM is enough for the image but not for the merge, the command stops before starting and prints
  the ready 'anima-merger merge' line: save the model, then run generate with --model on the new
  file.
  Methods, as in 'merge' (the label says how far each is known):
{methods}
  The metadata of the image says 'temporary merge of A + B' as its model (file names only, never
  folders), and its JSON holds the sources with their SHA-256 (unless --no-hash), the method, the
  weights, --low and --high, --new-blocks and the seed of the weights: enough to make the merge
  again (certo). While the model loads the progress shows 'merge N/M' on a terminal.

The values. Defaults are 1024x1024, 30 steps, CFG 6.5, sampler er_sde, seed 42, flow shift 3.
The same seed with the same values and files gives the same image on the same machine with the
same memory profile (probabile): the profile depends on the memory that is free, and another
profile or another machine can change the details. The noise is the one of ComfyUI: the same model,
text, size, steps, CFG, sampler and flow shift (there with the 'simple' scheduler) give the image
of ComfyUI and Krita with small differences in the details; with er_sde a detail can change
visibly, such as the expression, while euler is closest (probabile: measured once per sampler at
25 and 30 steps on an NVIDIA card). ER-SDE images made with a version older than this noise come out
different with the same seed; Euler ones change little.
  --width, --height   multiples of 32 from 256 to 4096. Larger images take more time and memory;
                      the image is never made smaller to fit.
  --steps             how many times the image is refined, 1 to 200. More steps cost time
                      linearly and give diminishing returns after about 30 (probabile).
  --cfg               how closely the image follows the prompt against the negative prompt, 0
                      to 30. High values follow the prompt more and can burn colors; at 1 the
                      negative prompt does not count and the image takes half the time
                      (probabile).
  --flow-shift        how the noise is spread over the steps, above 0 to 20; 3 is what Anima is
                      used with. Change it only to experiment (da verificare su Anima).
  --seed              a whole number from 0 to 4294967295: the starting noise.
  --sampler           er_sde (default) adds a little noise at each step and usually gives more
                      detail; euler is the simplest, adds no noise during the steps (so it depends
                      less on the graphics card) and is slightly softer (probabile).
  --prompt, --negative  up to 4000 characters each. A text that starts with a dash must be
                      written with an equals sign: --prompt=-text.

LoRAs. Repeat --lora FILE for each LoRA (up to 16, names ending in .safetensors, in lowercase:
a file called X.SAFETENSORS is refused, rename it); --strength S after it sets how strongly it is
applied (default 1, from -10 to 10; negative subtracts it). A LoRA must
be made for the same generation as the checkpoint (28, 40 or 52 blocks, read from the files).
One made for fewer blocks is refused before anything starts, and the message gives the ready
'anima-merger remap' line to make a copy for the checkpoint; one made for more blocks than the
checkpoint cannot be moved down, use a checkpoint of its generation. If the file does not say
which generation it was made for, the smallest one that holds its blocks is used and the command
says so: that is a guess (probabile). A LoRA in PEFT format is accepted and renamed in memory
(certo). The text encoder part of a LoRA is not applied, and the command says so (certo).

Memory. The command reads the free GPU memory and the available RAM right before it starts and
chooses how to load the models, from the fastest: standard (every model fits the GPU one after
the other), block_swap (blocks of the model are kept in RAM and the VAE works in tiles: slower,
much less GPU memory) and low_vram (also the text encoder runs on the CPU). If the GPU memory runs
out during the image the next, lighter profile is tried, without making the image smaller. The
lighter profiles use more RAM: if the RAM is not enough they are not tried, because a computer
that runs out of RAM freezes instead of giving an error. The figures are measured with 28 blocks
(certo). With the standard profile those for 40 and 52 blocks have measures behind them, and the
RAM is about 4 GB for every model (probabile); for the lighter profiles they are only in
proportion, never measured for 52 blocks (da verificare su Anima).
The graphics card is the one in the settings (gpu_index), else the first.
The GPU must be free: close Krita, ComfyUI and other programs that hold GPU memory. If no
usable GPU is found (nvidia-smi is missing, or it does not list the card of gpu_index) the
command warns you: the image would be made on the CPU, which is very slow, hours (probabile);
that no GPU was found is certo. Check the GPU driver and the gpu_index in the settings.

Time. About 85 to 152 seconds per image of 1024x1024 with 30 steps, the hashes of the files
included, measured on an RTX 3060 (probabile; the slowest was Anima-2.9B, 40 blocks); a lighter
profile, a larger image and more steps take longer. The first line of
progress is the step count. Ctrl+C (also a closed terminal or a 'kill') stops the script, removes
the unfinished image it was writing and exits with 130. An image that was already complete stays,
and the message says so. If the image was finished but a file with its name appeared meanwhile,
the image is never deleted nor written over that file: it stays as NAME.png.partial, and the
message says where; rename it to a .png name of your choice to keep it, or run again with another
--out (certo).

Where it goes. With --out FILE (a new .png in an existing folder) the image is written there.
Without it, in the folder of the images of the settings, else in the folder
'generated' of the data folder, inside the folder of the app when it is started with
launcher.py or when the variable ANIMA_MERGER_DATA_DIR is set ('Anima Merger Studio' among your
pictures for a development install),
as MODEL_sSEED_YYYYMMDD-HHMMSS.png; if that name exists, -2, -3 and so on are added.

Metadata. The PNG holds the values in the format that Civitai and image viewers read, and a JSON
of the app to make the image again. Only file names are saved, never folders (certo). It also
holds the SHA-256 of the checkpoint and of every LoRA, which reads those files once more before
the start: --no-hash skips it (faster, and the image says no hash). The SHA-256 in the PNG are
those of the files when they were hashed, just before the generation.

--check shows what would be used and stops: the checkpoint (or the merge) and its blocks, each
LoRA and whether it fits, the text encoder and the VAE, and the memory profile that would be
chosen with the memory free now, with its estimate. It writes nothing, hashes nothing and starts
nothing; the exit code says whether the image could be made (the estimate is not a promise:
another program may take memory before you start).
"""

GENERATE_EXIT_CODES = """\
exit codes:
  0    the image was written; with --check, an image could be made
  1    an input, a model or the destination is not valid, the runtime is not installed, the
       memory is not enough (for a merge, the ready 'merge' line is shown), a check of the merge
       found an error, a source changed during the merge, or the generation failed; a finished
       image that could not take its name stays as NAME.png.partial and the message says where
  2    wrong command line (both or neither of --model and --merge, an option of the merge
       without --merge, the wrong number of models for the method), or a value outside its
       limits (the message says which and what to use)
  130  cancelled (Ctrl+C, a closed terminal or a 'kill'); an image already complete stays and
       the message says so
  141  the program reading the output (for example 'head') closed it early
"""


def generate_description() -> str:
    return _TEXT.format(methods=methods_block())

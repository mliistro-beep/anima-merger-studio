"""The help of `bake`: plain words, with the reliability label of each claim (certo / probabile /
da verificare su Anima). Only strings; building the help never loads torch."""

from anima_merger.cli_help import OUTPUT_RULES
from anima_merger.core.source_limits import MAX_BAKE_LORAS

_TEXT = """\
Bake one or more LoRAs into a checkpoint and write the result as a new checkpoint, so the style
or character of the LoRA is part of the model and no LoRA has to be loaded when you generate. For
every weight the LoRA touches, the new file holds W + strength x block weight x (alpha / rank) x
(up @ down): the formula ComfyUI uses (certo). The math is done in float32 and rounded once to the
output type. The tensors are processed one at a time, so memory stays low.

Options of one LoRA. Every --lora FILE opens a group, and --strength, --weights and
--source-blocks apply to the most recent --lora, until the next one. An option before the first
--lora, or given twice for the same LoRA, is refused with exit code 2.
  --strength S        how strongly the LoRA is applied (default 1). 0 changes nothing, 0.5 is half
                      of the LoRA, more than 1 exaggerates it and a negative number subtracts it.
  --weights TEXT      how strongly each block of the transformer takes the LoRA, as text
                      (global=0.5, blocks.0-13=0.2; a point is the decimal separator) or as a
                      plain list, exactly like 'merge --weights'. Default global=1. A block with
                      weight 0 gets nothing from that LoRA (its factors are not even read). What
                      each block does on Anima is not verified (da verificare su Anima).
  --source-blocks N   the generation the LoRA was made for, as a block count (28, 40 or 52), if
                      you know it. Otherwise the stamp left by 'remap' is used, else the smallest
                      generation that holds the blocks of the file, which is a guess and is said
                      so in the summary (probabile). A LoRA made for fewer blocks than the
                      checkpoint is moved in memory with the mapping of 'remap' (the mapping is
                      certo; how well such a LoRA works on the larger model is da verificare su
                      Anima). A LoRA made for more blocks than the checkpoint is refused.
Up to {max_loras} LoRAs can be baked in one run; they are applied in the order given and their
updates add up. The same file may be given twice (for example with different block weights): a
warning reminds you.

Precision (--precision, default keep). keep leaves each tensor in the type stored in the
checkpoint; fp32, bf16, fp16 or fp8 convert the result. Rounding to bf16 or fp16 can swallow a
small update: the summary prints the mean and the worst loss of the updates to rounding (an
estimate of the numbers, not of the images). It is the same rounding ComfyUI and Krita do when
they load a LoRA onto a bf16 model (probabile), so it is not a defect of the bake. fp8 loses
detail and its effect on images is unverified (da verificare su Anima).

Prefix (--keep-prefix). The result uses the key prefix net. unless you ask to keep the prefix of
the checkpoint (for example model.diffusion_model.).

Hash (--no-hash). By default the SHA-256 of the checkpoint and of every LoRA is computed for the
recipe, which reads every file once more. --no-hash skips it: the recipe then records no hash.

Text encoder (--te-dir DIR). A checkpoint holds only the transformer, so the text encoder part of
a LoRA (its lora_te_* modules) cannot go into it, and without this option it is left out (a
warning says so). With --te-dir, for every LoRA that has such a part the command also writes
DIR/<name of the LoRA>-te.safetensors, with only that part, copied exactly as it is (certo). The
strength is NOT applied to it: you choose it when you load that file as a LoRA in the program that
runs the text encoder. DIR must exist; existing files are never overwritten; two LoRAs whose names
would give the same file are refused before anything is written. These files are written before
the checkpoint and removed again if the bake fails or is cancelled before the checkpoint is
published (only the files this run wrote), so such a run leaves nothing. If it stops after the
checkpoint was published, both stay and the message says so.

Disk space. Before any hashing or writing (also in a real run) the command compares the tensor
data of the result plus the text encoder files with the free space of the folder of --out and of
--te-dir (added together when both are on the same disk) and stops with exit code 1 if it does not
fit. The estimate does not count the file headers or the overhead of the file system, so leave
some margin.

Check (--check). Runs all the checks, prints what was understood and what was found, and the disk
space needed against the free one, then stops: it creates nothing. --out is still
required, so a destination problem is reported too. Exit code 0 if there is no error, 1 otherwise.

Findings. An error stops the command (exit code 1). A warning is printed with its reliability
label and the work goes on: the decision is yours. The recipe (checkpoint, LoRAs with strength and
weights, options, app version) is saved inside the output: see it with 'anima-merger recipe FILE'.

A baked model is close to, but not bit-identical with, the same LoRA applied when the model is
loaded: the runtime adds the update in its own precision and order (probabile; the difference
is below the rounding of bf16 or fp16, da verificare su Anima).

Examples.
  One LoRA at full strength:
    anima-merger bake anima.safetensors --out anima-style.safetensors --lora style.safetensors
  Two LoRAs, each with its own strength and weights:
    anima-merger bake anima.safetensors --out mix.safetensors \\
        --lora style.safetensors --strength 0.8 --weights "global=1, blocks.0-9=0.5" \\
        --lora character.safetensors --strength 0.6

{output_rules}"""

BAKE_EXIT_CODES = """\
exit codes:
  0    the checkpoint was written; with --check, no error was found (warnings do not change the
       code)
  1    an input file, a value or a destination is not valid, or a check found an error; nothing
       is written, and a bake that fails midway leaves no output file
  2    wrong command line (for example --strength before the first --lora, an option given twice
       for the same LoRA, no LoRA, too many LoRAs)
  130  cancelled with Ctrl+C; the unfinished files are removed
  141  the program reading the output (for example 'head') closed it early; the files may
       already be written, so look before running again
"""


def bake_description() -> str:
    """The long help of `bake`, with the LoRA limit and the output rules filled in."""
    return _TEXT.format(max_loras=MAX_BAKE_LORAS, output_rules=OUTPUT_RULES)

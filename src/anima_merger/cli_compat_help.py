"""The help of `compat`: plain words, with the reliability label of each claim (certo / probabile /
da verificare su Anima). Only strings and the thresholds of the traffic light (a module without
torch); building the help never loads torch."""

from anima_merger.cli_compat_epochs_help import epochs_help_section
from anima_merger.cli_lora_groups import COMPAT_LORA_LIMIT
from anima_merger.core.compat_verdict import (
    COSINE_RED_ABOVE,
    COSINE_YELLOW_FROM,
    FIX_MAX_COSINE,
    OVERLAP_RED_ABOVE,
    OVERLAP_YELLOW_FROM,
    STRENGTH_RED_ABOVE,
    STRENGTH_YELLOW_FROM,
)

_TEXT = """\
Check what happens when 2 to {max_loras} LoRAs are used together, in a merge or only loaded
together at generation time (Krita or ComfyUI), from their weights alone, without generating an
image; it takes a few seconds per pair. The LoRAs (and the base checkpoint) are only read, and
nothing is written unless you ask for a file with --json or --csv. Every light is a result: the
command exits with 0 and tells you where and why the LoRAs may collide.

Options of one LoRA. Every --lora FILE opens a group, and --strength, --weights and
--source-blocks apply to the most recent --lora, until the next one, exactly as in 'lora-merge'.
An option before the first --lora, or given twice for the same LoRA, is refused with exit code 2.
  --strength S        how strongly the LoRA will be used (default 1; negative subtracts it,
                      which turns a cosine of +1 into -1).
  --weights TEXT      block weights of the LoRA, as text (global=0.5, blocks.0-13=0.2) or a
                      plain list. The check measures the LoRAs as a merge with these strengths
                      and weights would combine them. Default global=1.
  --source-blocks N   the generation the LoRA was made for (28, 40 or 52 blocks), if you know
                      it. Otherwise the stamp of the file, else the smallest generation that
                      holds its blocks (a guess, said in the findings; probabile).

What is measured, for every pair, in the whole model, in each block, in each part of a block
(self_attn, cross_attn, mlp, adaln) and in the modules that read the prompt. The numbers are
certo (they are computed on the weights); what they mean for the images is da verificare su Anima.
  cosine     do the two LoRAs push the same weights the same way? Near +1 they change the same
             weights in the same direction: their effects add up twice (saturated colors, burnt
             strokes are possible). Near -1 they push opposite ways and may cancel each other:
             one of them fades, or artifacts appear. Near 0 they use the weights independently.
             (The number is certo; the effect on the images is da verificare su Anima.)
  overlap    do they use the same directions of the weights? Near 1 one of them tends to
             dominate and the subject or the style may deform. It is shown raw, as 'adjusted'
             (the part above chance) and with the chance level, because in a small module even
             unrelated directions overlap a lot: the lights use the value above chance. (The number
             is certo; the effect on the images is da verificare su Anima.)
  strength   the size of the sum of the two updates over the strongest of the two alone. About
             1.4 is what independent LoRAs of the same size give; near 2 they add up twice;
             above that the images may be spoiled even by compatible LoRAs. (The number is certo;
             the effect on the images is da verificare su Anima.)

The lights. A pair is judged over the whole model and in the blocks where both LoRAs have a real
share of their energy (a block where one of them has a small share is not judged: its letter is
'.'; the share needed is half of the even share of a block). Cosine: yellow from
{cos_yellow:g} and red above {cos_red:g} (in size, positive or negative). Overlap above chance:
yellow from {ov_yellow:g}, red above {ov_red:g}. Strength: yellow from {st_yellow:g}, red above
{st_red:g}. With 3 or more LoRAs the sum of all of them is judged as well, with the strength
limits multiplied by sqrt(N / 2), so that independent LoRAs stay green however many they are.
These thresholds are a first calibration on LoRAs of Anima and are da verificare su Anima (they
will be tuned with generated images). A low cosine does not mean the LoRAs are of different
concepts: two LoRAs of the same subject, trained on different images, had a cosine of 0.08.

Real examples (probabile: measured on LoRAs of Anima, a few cases). Two LoRAs of the same
subject trained on different images (acl and ngl): cosine 0.08, overlap and strength low, green.
At the other end, two epochs of the same LoRA: cosine 0.97, overlap above chance 0.9, red, with
the advice to lower one of them. Two LoRAs of different subjects: cosine about 0.02, green.

Reading the text. In order: the overall light with the reasons; one line per LoRA (strength,
generation, share of its change in the modules that read the prompt, in adaLN, likely trigger
words); the table of the pairs; the map of the blocks of the worst pair; the sum of all the LoRAs
(3 or more); the base (with --base); suggestions; findings; modules that could not be measured;
a reminder. Trigger words are read from the training metadata and are probabile at most.

Using the suggestions. Each suggestion has its reliability label and, when it can, a ready option.
'--strength 0.89' is the strength to give to that LoRA: after its --lora in 'lora-merge' or
'bake', or as the strength of the LoRA in Krita or ComfyUI (the sum is measured: certo; that the
images improve is probabile). '--weights "..."' is the block weights that keep that LoRA out of
the blocks where the two collide. It is written for the generation the LoRAs end in (the line
says 'written for N blocks' when that is not the generation of the LoRA), and applies after that
LoRA's --lora in lora-merge, or in bake when the checkpoint has N blocks (da verificare su Anima).
A suggestion to use distinct trigger words has no option. Always generate a
test image with the combination before trusting it.

The conflict fix. When two LoRAs collide, a suggestion offers one line, 'anima-merger compat-fix
--keep A --fix B --out NEW.safetensors': it writes a new LoRA (B again, without the part of its
update that lies along A) and leaves both files as they are. Replace NEW.safetensors with a real
--out name, a new file: an existing file is never overwritten. It always proposes to fix the
second LoRA of the pair and to keep the first; to keep the second and fix the first, swap --keep
and --fix. The strengths and block weights you gave to compat are not carried into the line: the
fix works on the LoRAs as they are, and you still apply strengths and weights when you use the
result; the --source-blocks you gave are carried. With three or more LoRAs each line fixes one
pair, and the fixed LoRAs may still collide with each other: measure again. It is not offered for
LoRAs made for different generations (remap one first), nor for nearly identical LoRAs (a total
cosine above {fix_max}, such as two epochs of one training: almost nothing of the fixed LoRA would
remain). The fix makes the cosine and the overlap of the pair go to about 0 in the corrected
modules with its default settings, by construction (its own report measures it); that the images
improve is da verificare su Anima. If a file name has unusual characters the line is not shown
ready and a note says so: type the names by hand. See 'anima-merger compat-fix --help'.

Different generations. As in 'lora-merge', the LoRAs are put on the largest generation among them
(28, 40 or 52 blocks); a smaller one is moved in memory with the mapping of 'remap', and a
finding says so. Block weights must be written for that generation, not for the one of the LoRA.
LoRAs made for models of other sizes cannot be compared (error).

Base checkpoint (--base). With an Anima checkpoint of the same generation as the LoRAs, the sum of
the updates is also compared with the weights it changes: 'the sum changes the weights it touches
by 1.0%'. Only the tensors that some LoRA touches count, not the whole checkpoint, so the number
is larger than the change of the whole model; it has no light yet. It reads the touched
tensors of the checkpoint: about 20 seconds measured on a fast disk with the file in cache, longer
on a slow or cold disk (probabile). The progress is shown on the error stream. The checkpoint
must have the shapes the LoRAs change (otherwise it is refused, exit code 1).

Blocks (--all-pairs). By default the map of the blocks is printed for the worst pair only (the
worst light, then the one furthest from the red limits). With --all-pairs it is printed for
every pair.

Files (--json, --csv). --json FILE writes the whole report (schema_version 1; no date and no
folder name, only file names, so it can be shared; numbers that are not defined are null). --csv
FILE writes one row per pair and scope (total, block, component, prompt, text_encoder) with the
numbers and the lights. Both are new files: a name that already exists, or one that does not end
in .json or .csv, is refused before any work is done: a file is never overwritten.

Errors you may meet, and what to do. Fewer than 2 LoRAs or more than {max_loras}: the pairs grow
with the square of the number, so check them in smaller groups. LoRAs made for different model
sizes cannot be compared: use LoRAs of the same Anima model. A --base of another generation or
with other shapes: use the checkpoint the LoRAs were trained on, or leave --base out. A file that
is not a .safetensors one, or is damaged: only .safetensors files are read. A module with NaN
values or numbers too large to measure is not an error: it is listed and left out of the sums.

Examples.
  Two LoRAs at the strengths you plan to use:
    anima-merger compat --lora style.safetensors --strength 0.6 --lora character.safetensors
  Four LoRAs, with the base and a report to keep:
    anima-merger compat --lora a.safetensors --lora b.safetensors --lora c.safetensors \\
        --lora d.safetensors --base anima.safetensors --json report.json --csv report.csv

Cancelling with Ctrl+C is safe: no file is written.
"""

_EXIT_CODES = """\
exit codes:
  0    the check was done: any light (green, yellow or red) is a result, not an error; the
       same for an epoch comparison (--epochs): signs and candidates are results
  1    a LoRA or the base cannot be used (a file that cannot be read, LoRAs made for different
       model sizes, a base of another generation, a weights text that does not fit; with
       --epochs also files that are not epochs of one training, the same epoch twice, a folder
       with no epochs or with several trainings) or a destination is not valid; nothing is
       written
  2    wrong command line (fewer than 2 LoRAs, more than {limit}, --strength before the first
       --lora, an option given twice for the same LoRA; with --epochs: together with --lora or
       --all-pairs, a folder mixed with files, two folders, one file, more than 30 files)
  130  cancelled with Ctrl+C; nothing is written
  141  the program reading the output (for example 'head') closed it early; a --json or --csv
       file may already be written, so look before running again
"""


def compat_description() -> str:
    """The long help of `compat`, with the limits and the thresholds filled in, and the section
    of `--epochs` after it."""
    normal = _TEXT.format(
        max_loras=COMPAT_LORA_LIMIT,
        cos_yellow=COSINE_YELLOW_FROM,
        cos_red=COSINE_RED_ABOVE,
        ov_yellow=OVERLAP_YELLOW_FROM,
        ov_red=OVERLAP_RED_ABOVE,
        st_yellow=STRENGTH_YELLOW_FROM,
        st_red=STRENGTH_RED_ABOVE,
        fix_max=FIX_MAX_COSINE,
    )
    return f"{normal}\n{epochs_help_section()}"


def compat_exit_codes() -> str:
    """The exit codes of `compat`, with the limit filled in."""
    return _EXIT_CODES.format(limit=COMPAT_LORA_LIMIT)

"""The help of `compat-fix`: plain words, with the reliability label of each claim (certo /
probabile / da verificare su Anima). Only strings and the numbers of `core.compat_fix_thresholds`;
building the help never loads torch."""

from anima_merger.cli_help import OUTPUT_RULES
from anima_merger.core.compat_fix_thresholds import (
    LOW_REMAINING,
    MAX_FIX_RANK,
    PAPER_SOFT_AMOUNT,
    SAME_SEED_MEASURE,
)
from anima_merger.core.compat_verdict import FIX_MAX_COSINE

_TEXT = """\
Fix the conflict between two LoRAs. When two LoRAs written into the same directions of the model
fight each other (compat shows a high cosine or overlap), this command keeps one of them as it is
(--keep, the reference) and writes the other (--fix) again as a new file, without the part of its
update that lies along the update of the reference. The method is a projection (NP-LoRA, arXiv
2511.11051). Rank, alpha, shapes and names of every module are those of the LoRA you fix; only one
of its two matrices changes in a corrected module. The math is done in float32, one module at a
time, so memory stays low. Both LoRAs are only read: no source is ever overwritten.

When to use it. After 'anima-merger compat' says that two LoRAs collide (a yellow or red light for
the cosine or the overlap) and you want to use both. It does not help two LoRAs that do not
collide, and it cannot help two epochs of one training: they are mostly the same thing, and almost
nothing of the fixed one remains (a warning says so under {low:.0%}). For the same reason compat
does not offer this fix when the total cosine of the pair is above {fix_max} (a first calibration,
da verificare su Anima); this command runs for any pair. The two LoRAs must be of one
generation (28, 40 or 52 blocks): there is no remap here. Remap one first with 'anima-merger
remap'.

Side (--side, default output).
  output  removes the part of the update that writes into the same OUTPUT directions as the
          reference, and changes only the up matrices. It is the default because LoRAs trained from
          the same starting point (for example the same seed) share most of their input directions
          and the input side then erases much of an unrelated LoRA: {same_seed}. That is a
          measure on a few files (probabile).
  input   removes the part along the INPUT directions, as in the paper, and changes only the down
          matrices. It aims at the cosine; the overlap that compat reports can go either way.
With the output side, the full amount and every direction, the overlap of the pair in the corrected
modules goes to about 0 and the cosine of the pair goes to 0 (certo: it follows from the math, up
to the rounding of the output type).

Amount (--amount, default 1). From 0 to 1: how much of the common part is removed. 1 removes all of
it, 0 changes nothing, {soft:.2f} is the soft projection of the paper. The paper tuned its value
for SDXL with subject and style LoRAs of rank 8, so whether {soft:.2f} or 1 is better for Anima is
da verificare su Anima.

Directions (--directions, default all). How many of the strongest directions of the reference are
removed in each module: all, or a number from 1 to {max_dirs}. Fewer directions touch the LoRA less
and remove less of the conflict.

Blocks (--blocks, default every block). Numbers and inclusive ranges separated by commas, for
example 0-13,20: only the modules of those blocks are corrected, everything else is copied as it
is. The cosine and the overlap of the whole pair then do NOT go to 0, because the copied blocks keep
what they have in common with the reference (certo: it follows from the construction); the report
says so, and its table per block shows the corrected blocks going down.

What is certain and what is not. Every number in the report (cosine, overlap, strength, and the
share of the fixed LoRA that remains) is measured on the weights of the file that is written, after
the rounding to its type: certo. That the fixed LoRA gives better images is da verificare su
Anima. The limits that turn a number into a warning are judgements (da verificare su Anima). After
the fix, measure the pair again with 'anima-merger compat' (the reference and the new file) and
generate a test image with both LoRAs before you trust the result.

The report. Before and after, for the whole model, for each block and for each component:
the cosine (the part of the two updates that points the same way, 0 is none), the overlap of the
output directions above chance (the number compat uses for its light) and the share of the fixed
LoRA that remains. It also counts the modules corrected, copied (with the reason) and left out for a
problem, and lists the warnings with their reliability label.

Check (--check). Reads the factors of both LoRAs (the time grows with the size of the files),
computes everything and prints the same report, with the exact size of the file, then stops: it
creates nothing. --out is still required, so a destination problem is reported too. A real run
needs no --check first: it computes and writes in one pass. Exit code 0 if there is no error, 1
otherwise. --check does not compute the hash of the files, so for two different files with
identical content it says 'Check passed' (the report says that little remains), while the real run
refuses them (same content, nothing to remove): do not read the check as a promise that the run
will not fail.

JSON (--json FILE). Also writes the full report and the recipe as a JSON file: a new file ending in
.json, checked before any work, never overwritten, also with --check. In a real run it is written
after the LoRA; if it cannot be written the LoRA stays and the message says so (exit code 1).

Metadata (--metadata, default first). The recipe is always saved: see it with 'anima-merger recipe
FILE'. Besides it:
  first    the metadata of the LoRA to fix copied as it is, without the hashes, ss_network_args and
           the rank and alpha entries, which the fix does not vouch for
  merged   not a copy: the recipe, the base model version and the network module when they are
           plain text, and the tag frequencies
  minimal  as merged, without the tags
  all      the metadata of both LoRAs under the prefixes lora1. and lora2., plus the recipe
first and all copy the texts as they are and do not check what they say; entries with control
characters or too long are skipped, with a warning. merged is the safest choice when you do not
trust the metadata of the sources, because it copies no free text.

Precision (--precision, default keep). keep stores the result in the type of the LoRA to fix; fp32,
bf16 or fp16 convert it. There is no fp8: the values of a LoRA are too small for it. bf16 and fp16
round the corrected numbers, and the cosine after the fix may then not be exactly 0: a warning says
so, and fp32 keeps it at 0.

Generation (--keep-source-blocks, --fix-source-blocks). The generation each LoRA was made for, if
you know it. Without it the stamp left by 'remap' is used, else the smallest generation that holds
the blocks of the file, which is a guess and is said so in the summary (probabile).

Hash (--no-hash). By default the SHA-256 of both LoRAs is computed for the recipe, which reads the
files once more. --no-hash skips it: the recipe then has no hashes (and two files with the same
content are not found).

Disk space. Before any writing the command works out the exact size of the result from the headers
of the two files (the type and shape of every tensor, the recipe and the metadata; no factor is
read, so it costs almost nothing and the run stays one pass) and compares it with the free space
of the folder of --out; it stops with exit code 1 if it does not fit. --check prints the same
size. The free space is read at that moment: another program may fill the disk before the writing
ends.

Errors you may meet, and what to do. The two LoRAs of different generations: remap one first.
Blocks that the generation does not have: choose blocks below its number of blocks. The same file
twice, or two files with the same content: choose two different LoRAs. Nothing to correct (the
reference has no update where both LoRAs have modules): check that --keep is the LoRA you meant.
A module of rank above {max_dirs}: it is not a normal LoRA. Destination that already exists, or is
one of the sources: choose a new name. JSON that already exists or does not end in .json: choose a
new name. Metadata too large: use --metadata minimal. An error stops the command before anything is
created; a warning is printed with its reliability label and the work goes on: the decision is
yours.

Examples.
  Fix the second LoRA against the first, and see the numbers first:
    anima-merger compat-fix --keep character.safetensors --fix style.safetensors \\
        --out style-fixed.safetensors --check
    anima-merger compat-fix --keep character.safetensors --fix style.safetensors \\
        --out style-fixed.safetensors
  The soft projection of the paper, in fp32, with the report in a file:
    anima-merger compat-fix --keep a.safetensors --fix b.safetensors --out b-soft.safetensors \\
        --amount {soft:.2f} --precision fp32 --json b-soft.json
  Correct only the blocks where the two collide:
    anima-merger compat-fix --keep a.safetensors --fix b.safetensors --out b-part.safetensors \\
        --blocks 14-18

{output_rules}"""

COMPAT_FIX_EXIT_CODES = """\
exit codes:
  0    the LoRA was written (also with warnings); with --check, no error was found
  1    a LoRA, a value, the destination or the JSON is not valid, there is nothing to correct, or
       a check found an error; nothing is written, and a fix that fails midway leaves no output
       file. If only the JSON cannot be written after the LoRA, the LoRA stays and the message
       says so
  2    wrong command line (for example a missing --keep, --fix or --out, an amount outside 0 to 1)
  130  cancelled with Ctrl+C; the unfinished file is removed. If it comes after the LoRA was
       written (while the report is printed or the JSON is written), the LoRA stays complete and
       the message says where it is and whether the JSON was written
  141  the program reading the output (for example 'head') closed it early; the file may
       already be written (the message says so when it is), so look before running again
"""


def compat_fix_description() -> str:
    """The long help of `compat-fix`, with the limits and the output rules filled in."""
    return _TEXT.format(
        output_rules=OUTPUT_RULES,
        max_dirs=MAX_FIX_RANK,
        soft=PAPER_SOFT_AMOUNT,
        same_seed=SAME_SEED_MEASURE,
        low=LOW_REMAINING,
        fix_max=FIX_MAX_COSINE,
    )

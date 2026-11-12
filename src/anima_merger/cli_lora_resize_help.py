"""The help of `lora-resize`: plain words, with the reliability label of each claim (certo /
probabile / da verificare su Anima). Only strings; building the help never loads torch."""

from anima_merger.cli_help import OUTPUT_RULES
from anima_merger.core.lora_format import MAX_LORA_RANK

_TEXT = """\
Make a LoRA smaller: lower its rank, module by module, to get a lighter file. The rank you ask for
is a maximum: a module never goes above its own rank, so a module of rank 8 stays at 8 when you ask
for 16. For every module the command keeps the best approximation of its update that the new rank
can hold (certo: no other matrix of that rank is closer). The math is done in float32 and the
tensors are processed one at a time, so memory stays low. Your LoRA is only read.

Rank (--rank, --rank-method, --rank-param). With the default method, fixed, --rank N (1 to
{max_rank}) gives the same rank to every module. The other methods look at the singular values of
each module (how much of its update each direction holds) and give each module the rank it needs,
at most --rank (without --rank, the largest rank in the file is the maximum, since no module can go
above its own). They need --rank-param X. How well each rule works on Anima is da verificare su
Anima; the ranks they give are certo, they follow from the weights.
  fixed          the same rank for all (--rank, no parameter); an empty module stays at that
                 rank.
  sv_ratio X     keeps the singular values larger than the first one divided by X (X above 1; 2
                 keeps the values at least half as large as the largest).
  sv_cumulative X
                 keeps the fewest values whose sum reaches the share X (above 0, up to 1) of the
                 sum of all of them.
  sv_fro X       keeps the fewest values whose squares reach X squared of the sum of all the
                 squares (above 0, up to 1). It is the rule of the same name in kohya, so the
                 guides written for it apply: 0.95 keeps 90.25% of the energy, and values
                 around 0.9-0.95 are the most used (probabile).
  sv_knee X      finds the knee of the cumulative energy curve of the module and multiplies it
                 by X (above 0; 1 is the knee itself, 0.5 half of it, 2 twice). It is a
                 heuristic that adapts to the shape of each module, with no promise on the
                 images (probabile). On a flat curve it gives 1, and only X raises it. With any
                 rule but fixed, an empty module (no update to keep) gets rank 1.

Energy kept. For every module, and in total, the command measures the share of the squared size
of the update that the new rank holds (100% means nothing was lost). The 5 modules that keep least
are listed, and a module under 90% gives a warning. The measure is certo; what the loss does to
the images is da verificare su Anima. It is measured on the float32 factors; rounding to bf16 or
fp16 adds its own loss on top.

An example from a real LoRA of rank 32 (probabile, one LoRA): fixed 16 kept 88% of the energy and
sv_fro 0.95 kept 91%, with a slightly smaller file, because it puts the rank where it is needed
and not the same everywhere. Try your own LoRAs with --check before you decide.

Full rank. Resizing at full rank (the rank the LoRA already has, or more) gives the LoRA back, up
to float rounding (certo): a good way to see that nothing else changes.

Check (--check). Reads the factors of the LoRA (the time grows with the size of the file) and
prints the exact ranks, the size of the file and the energy the resize would give, with the
warnings, then stops: it creates nothing and changes nothing. A real run needs no --check first: it
reads the factors itself before it writes. --out is still required, so a destination problem is
reported too. Exit code 0 if there is no error, 1 otherwise.

CSV (--csv FILE). Writes one row per module, with the columns module, part (dit for the
transformer, te for the text encoder), old_rank, new_rank and energy_kept (the share kept, from 0
to 1, with 6 significant digits; empty when it is not known). It must be a new file ending in
.csv: it is checked before any work, and an existing file is never overwritten. With --check it
is written after the scan; in a real run, after the LoRA. If the CSV cannot be written after the
LoRA was published, the LoRA stays and the message says so (exit code 1). Names that a
spreadsheet could read as a formula get a leading quote.

Metadata (--metadata, default first). The recipe is always saved: see it with 'anima-merger
recipe FILE'. Besides it:
  first    the metadata of the LoRA copied as it is, without the hashes, ss_network_args and the old
           rank and alpha, which would no longer be true; rank and alpha are written again if
           every module ends with the same rank
  merged   not a copy: the recipe, rank and alpha when every module has the same rank, the base
           model version and the network module when they are plain text, and the tag
           frequencies
  minimal  as merged, without the tags
  all      the metadata of the LoRA under the prefix lora1., plus the recipe
first and all copy the texts as they are and do not check what they say; entries with control
characters or too long are skipped, with a warning. merged is the safest choice when you do not
trust the metadata of the source, because it copies no free text.

Format (--format, default kohya): kohya (the usual format of trainers, with the alpha) or peft.
Both carry the same update (certo). Precision (--precision, default keep): keep stores the result
in the type of the factors of the LoRA; fp32, bf16 or fp16 convert it. There is no fp8: the values
of a LoRA are too small for it (certo, measured on a real LoRA: about 14% of the values became
zero).

Generation (--source-blocks). As in the other LoRA commands: the generation you say, else the
stamp left by 'remap', else the smallest generation that holds the blocks of the file, which is a
guess and is said so in the summary (probabile).

Text encoder (--no-te). The text encoder part of the LoRA (modules lora_te_*) is resized with the
same rule as the rest. Whether Krita or another program applies a text encoder part for Anima is
da verificare su Anima, and a warning says so. --no-te leaves it out. The PEFT format cannot hold
it: PEFT with a text encoder part and no --no-te is refused (exit code 1); add --no-te or choose
kohya.

Hash (--no-hash). By default the SHA-256 of the LoRA is computed for the recipe, which reads the
file once more. --no-hash skips it: the recipe then records no hash.

Disk space. Before any writing the command compares the largest size the result can have with the
free space of the folder of --out and stops with exit code 1 if it does not fit (it does not count
the overhead of the file system: leave some margin). With a rule that follows the singular values
the real file is usually smaller than that estimate.

Errors you may meet, and what to do. fixed without --rank: add --rank N, or choose a method with
--rank-method and --rank-param. --rank-param with fixed, or outside the range of its method: see
the list above. Destination that already exists, or is the LoRA itself: choose a new name. CSV that
already exists or does not end in .csv: choose a new name. PEFT with a text encoder part: --no-te
or kohya. Metadata too large: use --metadata minimal. An error stops the command before anything
is created; a warning is printed with its reliability label and the work goes on: the decision is
yours.

Examples.
  A fixed rank of 16:
    anima-merger lora-resize style.safetensors --out style16.safetensors --rank 16
  The rank that keeps 95% of the norm of each module, at most 32, and a table of what changed:
    anima-merger lora-resize style.safetensors --out style95.safetensors --rank 32 \\
        --rank-method sv_fro --rank-param 0.95 --csv style95.csv
  See what a rule would give, without writing the LoRA:
    anima-merger lora-resize style.safetensors --out style95.safetensors \\
        --rank-method sv_fro --rank-param 0.95 --check

{output_rules}"""

LORA_RESIZE_EXIT_CODES = """\
exit codes:
  0    the LoRA was written; with --check, no error was found (warnings do not change the code)
  1    the LoRA, a value, the destination or the CSV is not valid, or a check found an error;
       nothing is written, and a resize that fails midway leaves no output file. If only the CSV
       cannot be written after the LoRA, the LoRA stays and the message says so
  2    wrong command line (for example fixed without --rank, a dynamic method without
       --rank-param, --rank-param with fixed or out of its range)
  130  cancelled with Ctrl+C; the unfinished file is removed
  141  the program reading the output (for example 'head') closed it early; the file may
       already be written, so look before running again
"""


def lora_resize_description() -> str:
    """The long help of `lora-resize`, with the limits and the output rules filled in."""
    return _TEXT.format(output_rules=OUTPUT_RULES, max_rank=MAX_LORA_RANK)

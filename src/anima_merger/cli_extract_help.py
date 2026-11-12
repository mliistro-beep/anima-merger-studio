"""The help of `extract`: plain words, with the reliability label of each claim (certo /
probabile / da verificare su Anima). Only strings; building the help never loads torch."""

from anima_merger.cli_extract_parser import DEFAULT_RANK
from anima_merger.cli_help import OUTPUT_RULES
from anima_merger.core.lora_format import MAX_LORA_RANK

_TEXT = """\
Extract a LoRA from two checkpoints: --base is the model you start from (A) and --tuned the model
trained or merged from it (B). For every module the command takes the difference B minus A and
keeps the best approximation of it that the rank can hold (certo: no other matrix of that rank is
closer). Added to the base, the LoRA brings it towards the tuned model. The order matters: with
the two swapped you silently get the opposite LoRA, which is why they are named options and not
positionals. Both checkpoints are only read. The math is done in float32 and the weights are
read one module at a time.

Rank (--rank, --rank-method, --rank-param). By default the method is fixed and --rank N (1 to
{max_rank}, default {default_rank}) is the rank of every module. sv_ratio and sv_fro give each
module the rank it needs, at most --rank (the maximum; raise it when you use them, for example
--rank 128, or they cannot go above {default_rank}). They need --rank-param X. How well each rule
works on Anima is da verificare su Anima; the ranks they give are certo, they follow from the
weights.
  fixed          the same rank for all (--rank, no parameter).
  sv_ratio X     keeps the singular values larger than the first one divided by X (X above 1).
  sv_fro X       keeps the fewest values whose squares reach X squared of the sum of all the
                 squares (above 0, up to 1), as in kohya: 0.95 keeps 90.25% of the energy
                 (probabile for Anima).
sv_cumulative and sv_knee are refused (exit code 2): they need every singular value of a module,
and an extraction at a low rank never has them. Extract at a high rank (for example --rank 128)
and then use lora-resize with that rule, which computes it exactly (certo).

A fine-tune is not always a LoRA. A full training changes the weights in many directions, and a
low rank holds only part of that. Measured on a real pair, the base against the aesthetic model:
rank 32 kept 17% of the difference and sv_fro 0.95 with a maximum of 128 kept 32% (certo, the
measure; what it does to the images is da verificare su Anima). A model made by baking a LoRA
is different: it is recovered well.

A LoRA baked into a bf16 checkpoint is recovered up to the bf16 rounding of the bake, which
weighs more where the LoRA changes the weight little (probabile, measured on one pair).

Large modules. A large module is decomposed with a randomized SVD, much faster than the exact one
and almost as good. On a flat difference (spread over many directions) it can keep less than the
best possible: about 90% of the best share in the worst case (probabile). Small modules are solved
exactly.

Identical modules. A module whose weight is exactly the same in both checkpoints has nothing to
extract: it is left out of the LoRA and counted. No threshold is used: the smallest difference is
extracted.

What must match. The two checkpoints must be of the same generation (same number of blocks) and
have the same shapes; a different file prefix is fine. The same file twice is an error (exit code
1, nothing is read): there is no difference to extract.

Energy kept. For every module, and in total, the share of the squared size of the difference
that the rank holds (100% means nothing was lost). The 5 modules that keep least, and the 5
blocks that changed most and least (the size of the difference relative to the base weight), are
listed. The measure is certo; what the loss does to the images is da verificare su Anima. With a
fixed rank the energy is shown in the result but the recipe does not record it; with sv_ratio
or sv_fro it is in the recipe.

Groups (--include). Attention and MLP modules of every block are always included. --include adds
adaln (the adaLN modulation modules of every block) and/or llm_adapter, as a comma separated list.
Whether programs apply those parts of a LoRA for Anima is da verificare su Anima.

Format (--format, default kohya): kohya (the usual format of trainers, with alpha) or peft. Both
carry the same update (certo).

Precision (--precision, default keep): keep stores the result in the widest type the tuned
checkpoint stores its weights in; fp32, bf16 or fp16 convert it. There is no fp8: the values of a
LoRA are too small for it (certo).

Hash (--no-hash). By default the SHA-256 of both checkpoints is computed for the recipe, which
reads them once more, a full extra read. --no-hash skips it: the recipe then records no hash.

Memory and time. Both checkpoints are read whole. Memory stayed under 1 GB (about 650 MB measured,
probabile) on two 4 GB checkpoints. The time was about 2 minutes on CPU for two 4 GB checkpoints
at rank 32, hashes included (probabile, one pair); it grows with the size of the files.

Check (--check). Reads the headers only: it prints the findings, the candidate modules, the size
and the disk space, then stops. It creates nothing and reads no weight. The size is at most about
the number shown: it is exact for a fixed rank when no module is identical, smaller otherwise. A
real run needs no --check first. --out is still required.

CSV (--csv FILE). Writes one row per module of the LoRA, with the columns module, group (attn_mlp,
adaln, llm_adapter), block (empty for a module outside the blocks), rank, energy_kept (from 0 to
1) and relative_change (the size of the difference over the size of the base weight); numbers
have 6 significant digits. It must be a new file ending in .csv: it is checked before any work and
never overwritten. It needs the weights, so not with --check. It is written after the LoRA; if it
cannot be written the LoRA stays and the message says so (exit code 1).

Errors you may meet, and what to do. --base or --tuned missing: both are required. sv_cumulative
or sv_knee: extract at a high rank (--rank 128) and use lora-resize. --rank-param with fixed, or
outside the range of its method: see the list above. Different generations or shapes: use two
checkpoints of the same model size. Destination that already exists, or is one of the
checkpoints: choose a new name. CSV that already exists or does not end in .csv: choose a new
name. Not enough disk space: free some or choose another folder. An error stops the command before
anything is created; a warning is printed with its reliability label and the work goes on.

Examples.
  A rank 32 LoRA from a base and a tuned model:
    anima-merger extract --base base.safetensors --tuned tuned.safetensors --out diff.safetensors
  A rank that follows each module, at most 128, with the table:
    anima-merger extract --base base.safetensors --tuned tuned.safetensors \\
        --out diff.safetensors --rank 128 --rank-method sv_fro --rank-param 0.95 --csv diff.csv
  Look before working:
    anima-merger extract --base base.safetensors --tuned tuned.safetensors \\
        --out diff.safetensors --check

{output_rules}"""

EXTRACT_EXIT_CODES = """\
exit codes:
  0    the LoRA was written; with --check, no error was found (warnings do not change the code)
  1    a checkpoint, a value, the destination or the CSV is not valid, the two files are the
       same or do not fit each other, or the disk is full; nothing is written, and a run that
       fails midway leaves no output file. If only the CSV cannot be written after the LoRA, the
       LoRA stays and the message says so
  2    wrong command line (for example --csv with --check, sv_cumulative or sv_knee, a bad
       --include, --rank-param with fixed or out of its range)
  130  cancelled with Ctrl+C; the unfinished file is removed
  141  the program reading the output (for example 'head') closed it early; the file may
       already be written, so look before running again
"""


def extract_description() -> str:
    """The long help of `extract`, with the limits and the output rules filled in."""
    return _TEXT.format(
        output_rules=OUTPUT_RULES, max_rank=MAX_LORA_RANK, default_rank=DEFAULT_RANK
    )
